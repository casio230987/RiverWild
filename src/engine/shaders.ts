/**
 * WebGL2 GLSL3 shader suite for RIVERWILD:
 * 1. Procedural Tropical Sky & Clouds
 * 2. High-Detail World-Space Triplanar PBR Terrain (Rock Strata, Mossy Forest Floor,
 *    River Cobbles, Distant Canopy Micro-Bump, Shadows, Aerial Perspective & Horizon Dissolution)
 * 3. Alpha-Tested Instanced Botanical Foliage & Bark (Crown AO, Wind Sway, Backlighting & Dithered LOD Fade)
 * 4. Flowing River Water (Near-Field Refraction, Depth Absorption, Foam, Fresnel, Ultra SSR & Horizon Dissolution)
 * 5. Depth-Aware Volumetric Single-Scattering God Rays (Reduced-Res Raymarcher)
 * 6. Bilateral Depth-Aware Upsample, Subtle Bloom & ACES Filmic Composite
 */

import * as THREE from 'three';
import type { TerrainTextureSet } from '../world/terrainTextures';
import {
  DEFAULT_DOF_ENABLED,
  DEFAULT_DOF_INTENSITY,
  DOF_MAX_FOCUS_DIST,
  DOF_MIN_FOCUS_DIST,
} from './dofMath';

export type ToneMode = 'crysis' | 'natural' | 'raw';

export const GOD_RAY_MIN = 0.2;
export const GOD_RAY_MAX = 5.0;
export const GOD_RAY_STEP = 0.1;
export const DEFAULT_GOD_RAY_INTENSITY = 1.0;

export function clampGodRayIntensity(intensity: number): number {
  if (!Number.isFinite(intensity)) return DEFAULT_GOD_RAY_INTENSITY;
  const clamped = Math.min(GOD_RAY_MAX, Math.max(GOD_RAY_MIN, intensity));
  return Math.round(clamped * 10) / 10;
}

export function toneModeToUniform(mode: ToneMode): number {
  if (mode === 'natural') return 1;
  if (mode === 'raw') return 2;
  return 0;
}

const GLSL_NOISE_AND_SKY = /* glsl */ `
const float PI = 3.14159265359;

float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

// Interleaved gradient noise for artifact-free dither fade & volumetric jitter
float ign(vec2 pixelPos) {
  vec3 magic = vec3(0.06711056, 0.00583715, 52.9829189);
  return fract(magic.z * fract(dot(pixelPos, magic.xy)));
}

float vnoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  float a = hash12(i);
  float b = hash12(i + vec2(1.0, 0.0));
  float c = hash12(i + vec2(0.0, 1.0));
  float d = hash12(i + vec2(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbmNoise(vec2 p) {
  float v = 0.0;
  float a = 0.5;
  mat2 rot = mat2(0.8, 0.6, -0.6, 0.8);
  for (int i = 0; i < 4; i++) {
    v += a * vnoise(p);
    p = rot * p * 2.03 + vec2(17.1, 31.7);
    a *= 0.5;
  }
  return v;
}

// C2-continuous quintic periodic value noise (zero wrap seams, zero grid-line normal creases)
float pnoise(vec2 p, vec2 period) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  vec2 i0 = mod(i, period);
  vec2 i1 = mod(i + 1.0, period);
  float a = hash12(i0);
  float b = hash12(vec2(i1.x, i0.y));
  float c = hash12(vec2(i0.x, i1.y));
  float d = hash12(i1);
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float pfbm(vec2 p, vec2 period) {
  float v = 0.0;
  float a = 0.52;
  float freq = 1.0;
  for (int i = 0; i < 3; i++) {
    v += a * pnoise(p * freq + vec2(float(i) * 13.0, float(i) * 29.0), period * freq);
    freq *= 2.0;
    a *= 0.48;
  }
  return v;
}

// Analytical tropical sky used consistently by sky dome, aerial fog, horizon dissolution & river reflections.
// sunDiscAmount = 1.0 ONLY for unobstructed sky dome (0.0 on solid mountains so the sun never bleeds through rock!).
vec3 evalTropicalSky(vec3 dir, vec3 sunDir, float sunDiscAmount, float mieScale) {
  vec3 d = normalize(dir);
  float elev = clamp(d.y, -0.15, 1.0);
  float horizonT = pow(max(1.0 - max(elev, 0.0), 1e-5), 3.2);

  // Fresh sunlit tropical sky: crisp azure zenith -> clear lively sky blue -> soft blue-mist horizon
  vec3 zenithCol = vec3(0.09, 0.35, 0.78);
  vec3 midSkyCol = vec3(0.24, 0.56, 0.88);
  vec3 horizonCol = vec3(0.58, 0.75, 0.88);

  vec3 col = mix(zenithCol, midSkyCol, smoothstep(0.68, 0.14, max(elev, 0.0)));
  col = mix(col, horizonCol, horizonT);

  // Warm sunlit golden-cream Mie haze & crisp natural-sized sun disc (strictly gated by occlusion!)
  float sunCos = max(dot(d, sunDir), 1e-5);
  vec3 sunTint = vec3(1.04, 0.95, 0.80);
  col += sunTint * pow(sunCos, 7.0) * (0.13 + 0.18 * horizonT) * mieScale;
  col += vec3(1.08, 0.99, 0.85) * (pow(sunCos, 42.0) * 0.15 + pow(sunCos, 240.0) * 0.34) * mieScale;
  if (sunDiscAmount > 0.001) {
    col += vec3(2.2, 2.0, 1.6) * smoothstep(0.99978, 0.99993, sunCos) * 2.1 * sunDiscAmount;
  }

  if (d.y < 0.0) {
    col = mix(col, vec3(0.32, 0.48, 0.58), smoothstep(0.0, -0.22, d.y));
  }
  return col;
}

// Layered tropical aerial perspective + seamless radial horizon dissolution into the sky dome.
// sunExposure (0 = in mountain shadow, 1 = sunlit) suppresses forward solar glare through blocking mountains.
vec3 applyAerialAndHorizon(
  vec3 baseColor,
  vec3 relPos,
  vec3 camPos,
  vec3 sunDir,
  float dist,
  float horizonStart,
  float horizonEnd,
  float chunkFade,
  float sunExposure
) {
  vec3 viewDir = normalize(relPos - camPos);

  // 1) Crisp layered mountain depth separation across 0.25 km -> 3.0 km (preserves vivid foreground/midground contrast)
  float fogDist = max(0.0, dist - 260.0);
  float heightAtten = exp(-max(0.0, relPos.y - 16.0) * 0.0042);
  float aerialFactor = 1.0 - exp(-fogDist * (0.00019 + 0.00022 * heightAtten));
  aerialFactor = clamp(aerialFactor, 0.0, 0.60);

  // Never paint the sun disc onto solid mountains, and keep Mie haze restrained on occluded silhouettes
  float mieScale = mix(0.12, 0.42, clamp(sunExposure, 0.0, 1.0));
  vec3 skyExact = evalTropicalSky(viewDir, sunDir, 0.0, mix(0.18, 0.50, clamp(sunExposure, 0.0, 1.0)));
  vec3 aerialCol = evalTropicalSky(vec3(viewDir.x, max(viewDir.y, 0.055), viewDir.z), sunDir, 0.0, mieScale);
  aerialCol = mix(aerialCol, vec3(0.26, 0.47, 0.69), 0.46);

  vec3 col = mix(baseColor, aerialCol, aerialFactor);

  // 2) Seamless radial horizon mist dissolution well inside the outermost macro chunk ring
  float hLinear = clamp((dist - horizonStart) / max(100.0, horizonEnd - horizonStart), 0.0, 1.0);
  float horizonDissolve = smoothstep(0.0, 1.0, hLinear);
  horizonDissolve = pow(max(horizonDissolve, 1e-5), 1.35);

  // Smooth non-dithered mist emergence when a new distant chunk streams in (zero depth holes!)
  float birthDissolve = 1.0 - smoothstep(0.0, 1.0, clamp(chunkFade, 0.0, 1.0));
  float finalSkyMix = clamp(max(horizonDissolve, birthDissolve), 0.0, 1.0);

  return mix(col, skyExact, finalSkyMix);
}
`;

const GLSL_SHADOW_SAMPLE = /* glsl */ `
uniform sampler2D uSunShadowMap;
uniform mat4 uSunShadowMatrix;
uniform float uShadowMapSize;
uniform sampler2D uMountainShadowMap;
uniform mat4 uMountainShadowMatrix;
uniform float uMountainShadowMapSize;

float sampleNearShadowPCF(vec3 relWorldPos, vec3 worldNormal, vec3 sunDir) {
  vec3 biasedPos = relWorldPos + worldNormal * 0.45 + sunDir * 0.35;
  vec4 shadowClip = uSunShadowMatrix * vec4(biasedPos, 1.0);
  vec3 sc = shadowClip.xyz / shadowClip.w;
  sc = sc * 0.5 + 0.5;

  if (sc.x <= 0.005 || sc.x >= 0.995 || sc.y <= 0.005 || sc.y >= 0.995 || sc.z <= 0.0 || sc.z >= 1.0) {
    return 1.0;
  }

  float texel = 1.0 / max(uShadowMapSize, 256.0);
  float bias = 0.0012 + 0.0020 * (1.0 - max(dot(worldNormal, sunDir), 0.0));
  float shadow = 0.0;

  shadow += (sc.z - bias <= texture(uSunShadowMap, sc.xy).r) ? 1.0 : 0.0;
  shadow += (sc.z - bias <= texture(uSunShadowMap, sc.xy + vec2(texel, texel * 0.5)).r) ? 1.0 : 0.0;
  shadow += (sc.z - bias <= texture(uSunShadowMap, sc.xy + vec2(-texel, -texel * 0.5)).r) ? 1.0 : 0.0;
  shadow += (sc.z - bias <= texture(uSunShadowMap, sc.xy + vec2(-texel * 0.5, texel)).r) ? 1.0 : 0.0;
  shadow += (sc.z - bias <= texture(uSunShadowMap, sc.xy + vec2(texel * 0.5, -texel)).r) ? 1.0 : 0.0;
  shadow *= 0.2;

  vec2 edgeDist = min(sc.xy, 1.0 - sc.xy);
  float edgeFade = smoothstep(0.01, 0.1, min(edgeDist.x, edgeDist.y));
  return mix(1.0, shadow, edgeFade);
}

// Broad mountain-scale terrain occlusion (+/-1.75 km) so tall ridges cast real shadows across valleys, rivers, trees & far slopes
float sampleMountainShadowPCF(vec3 relWorldPos, vec3 worldNormal, vec3 sunDir) {
  float NdotL = max(dot(worldNormal, sunDir), 0.0);
  float worldTexel = 3500.0 / max(uMountainShadowMapSize, 256.0);
  vec3 biasedPos = relWorldPos + worldNormal * (worldTexel * 1.45) + sunDir * (worldTexel * 0.65);
  vec4 shadowClip = uMountainShadowMatrix * vec4(biasedPos, 1.0);
  vec3 sc = shadowClip.xyz / shadowClip.w;
  sc = sc * 0.5 + 0.5;

  if (sc.x <= 0.005 || sc.x >= 0.995 || sc.y <= 0.005 || sc.y >= 0.995 || sc.z <= 0.0 || sc.z >= 1.0) {
    return 1.0;
  }

  float texel = 1.0 / max(uMountainShadowMapSize, 256.0);
  float bias = (worldTexel * 1.15 / 3850.0) + 0.0022 * (1.0 - NdotL);
  float shadow = 0.0;

  shadow += (sc.z - bias <= texture(uMountainShadowMap, sc.xy + vec2(-0.5, -0.5) * texel).r) ? 1.0 : 0.0;
  shadow += (sc.z - bias <= texture(uMountainShadowMap, sc.xy + vec2( 0.5, -0.5) * texel).r) ? 1.0 : 0.0;
  shadow += (sc.z - bias <= texture(uMountainShadowMap, sc.xy + vec2(-0.5,  0.5) * texel).r) ? 1.0 : 0.0;
  shadow += (sc.z - bias <= texture(uMountainShadowMap, sc.xy + vec2( 0.5,  0.5) * texel).r) ? 1.0 : 0.0;
  shadow *= 0.25;

  vec2 edgeDist = min(sc.xy, 1.0 - sc.xy);
  float edgeFade = smoothstep(0.01, 0.08, min(edgeDist.x, edgeDist.y));
  return mix(1.0, shadow, edgeFade);
}

// Returns vec2(nearCanopyAndLocalShadow, broadMountainShadow)
vec2 sampleSunAndMountainShadow(vec3 relWorldPos, vec3 worldNormal, vec3 sunDir) {
  float mShadow = sampleMountainShadowPCF(relWorldPos, worldNormal, sunDir);
  // Early-out near PCF when already completely occluded by a mountain
  if (mShadow <= 0.005) {
    return vec2(0.0, 0.0);
  }
  float nShadow = sampleNearShadowPCF(relWorldPos, worldNormal, sunDir);
  return vec2(nShadow, mShadow);
}
`;

export interface SharedLightingUniforms {
  uTime: { value: number };
  uSunDir: { value: THREE.Vector3 };
  uSunColor: { value: THREE.Color };
  uSkyColor: { value: THREE.Color };
  uGroundFillColor: { value: THREE.Color };
  uWorldOrigin: { value: THREE.Vector3 };
  uSunShadowMap: { value: THREE.Texture | null };
  uSunShadowMatrix: { value: THREE.Matrix4 };
  uShadowMapSize: { value: number };
  uMountainShadowMap: { value: THREE.Texture | null };
  uMountainShadowMatrix: { value: THREE.Matrix4 };
  uMountainShadowMapSize: { value: number };
  uHorizonFadeStart: { value: number };
  uHorizonFadeEnd: { value: number };
  uDetailFadeDist: { value: number };
  uMacroMinDist: { value: number };
}

export function createSharedLightingUniforms(): SharedLightingUniforms {
  return {
    uTime: { value: 0 },
    // Mid-morning Crysis tropical sun (~35 deg elevation from upper-left) illuminating river cobbles, boulders & grassy banks
    uSunDir: { value: new THREE.Vector3(-0.56, 0.58, -0.59).normalize() },
    uSunColor: { value: new THREE.Color(1.04, 0.94, 0.78) },
    uSkyColor: { value: new THREE.Color(0.34, 0.58, 0.84) },
    uGroundFillColor: { value: new THREE.Color(0.14, 0.19, 0.11) },
    uWorldOrigin: { value: new THREE.Vector3(0, 0, 0) },
    uSunShadowMap: { value: null },
    uSunShadowMatrix: { value: new THREE.Matrix4() },
    uShadowMapSize: { value: 2048 },
    uMountainShadowMap: { value: null },
    uMountainShadowMatrix: { value: new THREE.Matrix4() },
    uMountainShadowMapSize: { value: 1024 },
    uHorizonFadeStart: { value: 2500 },
    uHorizonFadeEnd: { value: 3800 },
    uDetailFadeDist: { value: 780 },
    uMacroMinDist: { value: 0 },
  };
}

/**
 * 1. Sky Dome ShaderMaterial
 */
export function createSkyMaterial(shared: SharedLightingUniforms): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    side: THREE.BackSide,
    depthWrite: false,
    depthTest: true,
    uniforms: {
      uTime: shared.uTime,
      uSunDir: shared.uSunDir,
    },
    vertexShader: /* glsl */ `
      out vec3 vDir;
      void main() {
        vDir = position;
        vec4 mvPos = viewMatrix * vec4(position + cameraPosition, 1.0);
        vec4 clip = projectionMatrix * mvPos;
        gl_Position = clip.xyww;
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;
      uniform float uTime;
      uniform vec3 uSunDir;
      in vec3 vDir;
      out vec4 fragColor;
      ${GLSL_NOISE_AND_SKY}

      void main() {
        vec3 dir = normalize(vDir);
        vec3 col = evalTropicalSky(dir, uSunDir, 1.0, 1.0);

        // Soft drifting tropical cumulus wisps above the horizon (fade out before mountain horizon line)
        if (dir.y > 0.04) {
          vec2 cloudUv = dir.xz / (dir.y + 0.18) * 1.15 + vec2(uTime * 0.006, -uTime * 0.004);
          float c1 = fbmNoise(cloudUv * 1.4);
          float c2 = fbmNoise(cloudUv * 3.1 + vec2(c1 * 0.8));
          float cloudMask = smoothstep(0.48, 0.82, c1 * 0.65 + c2 * 0.45);
          cloudMask *= smoothstep(0.05, 0.24, dir.y) * smoothstep(0.95, 0.35, dir.y);

          float sunForward = pow(max(dot(dir, uSunDir), 0.0), 4.0);
          vec3 cloudLit = mix(vec3(0.92, 0.94, 0.97), vec3(1.08, 0.96, 0.82), 0.45 + 0.55 * sunForward);
          vec3 cloudShade = vec3(0.48, 0.57, 0.68);
          float shadeGrad = smoothstep(0.3, 0.8, c2);
          vec3 cloudCol = mix(cloudShade, cloudLit, shadeGrad);
          col = mix(col, cloudCol, cloudMask * 0.65);
        }

        fragColor = vec4(col, 1.0);
      }
    `,
  });
}

/**
 * 2. High-Detail Procedural PBR World-Space Triplanar Terrain Material
 */
export function createTerrainMaterial(
  shared: SharedLightingUniforms,
  terrainTextures: TerrainTextureSet,
  isMacro = false,
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    polygonOffset: isMacro,
    polygonOffsetFactor: isMacro ? 2 : 0,
    polygonOffsetUnits: isMacro ? 2 : 0,
    uniforms: {
      uTime: shared.uTime,
      uSunDir: shared.uSunDir,
      uSunColor: shared.uSunColor,
      uSkyColor: shared.uSkyColor,
      uGroundFillColor: shared.uGroundFillColor,
      uWorldOrigin: shared.uWorldOrigin,
      uSunShadowMap: shared.uSunShadowMap,
      uSunShadowMatrix: shared.uSunShadowMatrix,
      uShadowMapSize: shared.uShadowMapSize,
      uMountainShadowMap: shared.uMountainShadowMap,
      uMountainShadowMatrix: shared.uMountainShadowMatrix,
      uMountainShadowMapSize: shared.uMountainShadowMapSize,
      uHorizonFadeStart: shared.uHorizonFadeStart,
      uHorizonFadeEnd: shared.uHorizonFadeEnd,
      uDetailFadeDist: shared.uDetailFadeDist,
      uMacroMinDist: shared.uMacroMinDist,
      uIsMacro: { value: isMacro ? 1.0 : 0.0 },
      uRockAlbedo: { value: terrainTextures.rockAlbedo },
      uRockNormal: { value: terrainTextures.rockNormal },
      uForestAlbedo: { value: terrainTextures.forestAlbedo },
      uForestNormal: { value: terrainTextures.forestNormal },
      uGravelAlbedo: { value: terrainTextures.gravelAlbedo },
      uGravelNormal: { value: terrainTextures.gravelNormal },
      uChunkFade: { value: 1.0 },
    },
    vertexShader: /* glsl */ `
      in vec4 aBiome; // moisture, gravelMask, canopyPotential, aboveWater

      out vec3 vRelPos;
      out vec3 vNormal;
      out vec4 vBiome;

      void main() {
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vRelPos = worldPos.xyz;
        vNormal = normalize(mat3(modelMatrix) * normal);
        vBiome = aBiome;
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;

      uniform float uTime;
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      uniform vec3 uSkyColor;
      uniform vec3 uGroundFillColor;
      uniform vec3 uWorldOrigin;
      uniform float uHorizonFadeStart;
      uniform float uHorizonFadeEnd;
      uniform float uDetailFadeDist;
      uniform float uMacroMinDist;
      uniform float uIsMacro;
      uniform float uChunkFade;

      uniform sampler2D uRockAlbedo;
      uniform sampler2D uRockNormal;
      uniform sampler2D uForestAlbedo;
      uniform sampler2D uForestNormal;
      uniform sampler2D uGravelAlbedo;
      uniform sampler2D uGravelNormal;

      in vec3 vRelPos;
      in vec3 vNormal;
      in vec4 vBiome;

      out vec4 fragColor;

      ${GLSL_NOISE_AND_SKY}
      ${GLSL_SHADOW_SAMPLE}

      const mat2 ROT_ANTI_TILE = mat2(0.8192, -0.5736, 0.5736, 0.8192);

      // Decode tangent-space normal map [0..1] -> [-1..1]
      vec3 unpackNormal(vec3 enc) {
        return enc * 2.0 - 1.0;
      }

      vec2 hash22(vec2 p) {
        vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
        p3 += dot(p3, p3.yzx + 33.33);
        return fract((p3.xx + p3.yz) * p3.zy);
      }

      // Fast 2-octave fbm for karst domain warping & bedding strata (2x faster than 4-octave fbmNoise)
      float fbm2(vec2 p) {
        return vnoise(p) * 0.67 + vnoise(mat2(0.8, 0.6, -0.6, 0.8) * p * 2.03 + vec2(17.1, 31.7)) * 0.33;
      }

      // Single-pass Voronoi rock-column evaluator: returns vec3(f2-f1 border dist, cellHeightRand, cellTiltRand)
      vec3 voronoiRockCells(vec2 x) {
        vec2 n = floor(x);
        vec2 f = fract(x);

        float d1 = 8.0;
        float d2 = 8.0;
        vec2 bestId = vec2(0.5);

        for (int j = -1; j <= 1; j++) {
          for (int i = -1; i <= 1; i++) {
            vec2 g = vec2(float(i), float(j));
            vec2 o = hash22(n + g);
            vec2 r = g + (0.14 + 0.72 * o) - f;
            float d = dot(r, r);
            if (d < d1) {
              d2 = d1;
              d1 = d;
              bestId = o;
            } else if (d < d2) {
              d2 = d;
            }
          }
        }

        return vec3(sqrt(d2) - sqrt(d1), bestId.x, bestId.y);
      }

      // Lightweight rock flute + ledge + crag height evaluator at pre-warped coordinates q
      // Returns vec4(detailHeight, strataRaw, strataPhase, troughAO)
      vec4 evalKarstDetailAtQ(vec2 q) {
        float finA = 1.0 - abs(vnoise(vec2(q.x * 0.12, q.y * 0.024)) * 2.0 - 1.0);
        float finB = 1.0 - abs(vnoise(vec2(q.x * 0.28 + 13.7, q.y * 0.055 + 5.2)) * 2.0 - 1.0);
        float vertFlutes = pow(finA, 1.35) * 0.58 + pow(finB, 1.45) * 0.42;

        float strataRaw = fbm2(vec2(q.x * 0.068, q.y * 0.19 + q.x * 0.036));
        float strataPhase = fract(strataRaw * 6.0);
        float strataStep = floor(strataRaw * 6.0) / 6.0 + smoothstep(0.10, 0.88, strataPhase) / 6.0;
        float ledgeNotch = smoothstep(0.0, 0.12, strataPhase) * smoothstep(0.0, 0.10, 1.0 - strataPhase);

        float cragMid = 1.0 - abs(vnoise(q * vec2(0.45, 0.38)) * 2.0 - 1.0);
        float cragFine = vnoise(q * vec2(0.85, 0.80));
        float rockCrag = pow(cragMid, 1.25) * 0.52 + cragFine * 0.48;

        float detailH = (vertFlutes * 0.36 + strataStep * 0.32 + rockCrag * 0.32) * (0.76 + 0.24 * ledgeNotch);
        float troughAO = smoothstep(0.12, 0.62, vertFlutes * 0.55 + rockCrag * 0.45) * (0.58 + 0.42 * ledgeNotch);
        return vec4(detailH, strataRaw, ledgeNotch, troughAO);
      }

      // Evaluates karst column/cleft/crag surface + optional finite-diff 2D gradient in one pass (reuses q & Voronoi)
      // outVals = vec4(karstHeight, creviceOcclusion, blockVar, tiltHint)
      void evalKarstPlaneFast(vec2 uv, bool computeGrad, float eps, out vec4 outVals, out vec2 outGrad) {
        vec2 wBroad = vec2(
          fbm2(uv * vec2(0.040, 0.020)) - 0.5,
          fbm2(uv * vec2(0.036, 0.026) + vec2(7.3, 11.1)) - 0.5
        ) * 5.8;
        vec2 wCrag = vec2(
          fbm2(uv * vec2(0.24, 0.16)) - 0.5,
          fbm2(uv * vec2(0.22, 0.18) + vec2(5.7, 9.4)) - 0.5
        ) * 2.8;
        vec2 q = uv + wBroad + wCrag;

        vec3 vCol = voronoiRockCells(q * vec2(0.082, 0.017));
        float colCleft = smoothstep(0.0, 0.095, vCol.x);
        float colScale = (0.48 + 0.52 * (0.45 + 0.55 * vCol.y)) * (0.28 + 0.72 * colCleft);

        vec4 d0 = evalKarstDetailAtQ(q);
        float karstHeight = d0.x * colScale;
        float chasm = colCleft * (0.34 + 0.66 * d0.w);
        float blockVar = vCol.y * 0.52 + d0.y * 0.48;
        float tiltHint = (vCol.z - 0.5) * 0.75;
        outVals = vec4(karstHeight, chasm, blockVar, tiltHint);

        if (computeGrad) {
          float hDu = evalKarstDetailAtQ(q + vec2(eps, 0.0)).x * colScale;
          float hDv = evalKarstDetailAtQ(q + vec2(0.0, eps)).x * colScale;
          outGrad = vec2(karstHeight - hDu, karstHeight - hDv) * 3.4 + vec2(tiltHint * 0.25, 0.0);
        } else {
          outGrad = vec2(tiltHint * 0.20, 0.0);
        }
      }

      // 3-scale anti-tiled world-space triplanar PBR + optimized karst column & crag relief
      void sampleTriplanarRockPBR(
        vec3 absPos,
        vec3 wrappedPos,
        vec3 worldN,
        float fineMix,
        float dist,
        out vec3 outAlbedo,
        out vec3 outNormal,
        out float outCavity,
        out float outBlockVar
      ) {
        vec3 w = pow(abs(worldN), vec3(4.5));
        w /= max(w.x + w.y + w.z, 0.0001);
        vec3 axisSign = sign(worldN + vec3(1e-5));

        float gw1 = fbm2(wrappedPos.xz * 0.014) - 0.5;
        float gw2 = fbm2(wrappedPos.xy * 0.016 + vec2(9.3, 4.7)) - 0.5;
        vec3 warped = wrappedPos + vec3(gw1 * 2.2, gw2 * 1.4, -gw1 * 2.2);

        // 1) Broad limestone sheet grain (1 tile = 64m, exact divisor of 1024m)
        float sGiant = 1.0 / 64.0;
        vec2 guvX = vec2(warped.z, warped.y) * sGiant;
        vec2 guvY = warped.xz * sGiant;
        vec2 guvZ = vec2(warped.x, warped.y) * sGiant;

        vec3 giantAlb =
          texture(uRockAlbedo, guvX).rgb * w.x +
          texture(uRockAlbedo, guvY).rgb * w.y +
          texture(uRockAlbedo, guvZ).rgb * w.z;

        vec4 gnX = texture(uRockNormal, guvX);
        vec4 gnY = texture(uRockNormal, guvY);
        vec4 gnZ = texture(uRockNormal, guvZ);
        float giantCavity = gnX.a * w.x + gnY.a * w.y + gnZ.a * w.z;

        vec3 tnX = unpackNormal(gnX.xyz);
        vec3 tnY = unpackNormal(gnY.xyz);
        vec3 tnZ = unpackNormal(gnZ.xyz);

        // 2) Mid-scale limestone surface pitting (1 tile = 16m, exact divisor of 1024m)
        float sMid = 1.0 / 16.0;
        vec2 muvX = vec2(warped.z, warped.y) * sMid + vec2(0.37, 0.21);
        vec2 muvY = (ROT_ANTI_TILE * warped.xz) * sMid + vec2(0.51, 0.19);
        vec2 muvZ = vec2(warped.x, warped.y) * sMid + vec2(0.63, 0.43);

        vec3 midAlb =
          texture(uRockAlbedo, muvX).rgb * w.x +
          texture(uRockAlbedo, muvY).rgb * w.y +
          texture(uRockAlbedo, muvZ).rgb * w.z;

        vec4 mnX = texture(uRockNormal, muvX);
        vec4 mnY = texture(uRockNormal, muvY);
        vec4 mnZ = texture(uRockNormal, muvZ);
        float midCavity = mnX.a * w.x + mnY.a * w.y + mnZ.a * w.z;

        vec3 rockAlb = mix(giantAlb, midAlb, 0.48);

        vec2 mSlopeX = unpackNormal(mnX.xyz).xy;
        vec2 mSlopeY = transpose(ROT_ANTI_TILE) * unpackNormal(mnY.xyz).xy;
        vec2 mSlopeZ = unpackNormal(mnZ.xyz).xy;

        tnX = normalize(vec3(tnX.xy * 0.48 + mSlopeX * 0.72, tnX.z));
        tnY = normalize(vec3(tnY.xy * 0.48 + mSlopeY * 0.72, tnY.z));
        tnZ = normalize(vec3(tnZ.xy * 0.48 + mSlopeZ * 0.72, tnZ.z));
        float texCavity = giantCavity * 0.48 + midCavity * 0.52;

        // 3) Crisp close-range pitted limestone grain & micro-pores (1 tile = 4m, exact divisor of 1024m)
        if (fineMix > 0.02) {
          float sFine = 1.0 / 4.0;
          vec2 fuvX = vec2(wrappedPos.z, wrappedPos.y) * sFine + vec2(0.19, 0.47);
          vec2 fuvY = (ROT_ANTI_TILE * wrappedPos.xz) * sFine;
          vec2 fuvZ = vec2(wrappedPos.x, wrappedPos.y) * sFine + vec2(0.73, 0.31);

          vec3 fAlb =
            texture(uRockAlbedo, fuvX).rgb * w.x +
            texture(uRockAlbedo, fuvY).rgb * w.y +
            texture(uRockAlbedo, fuvZ).rgb * w.z;
          rockAlb = mix(rockAlb, rockAlb * (0.68 + fAlb * 0.72), fineMix * 0.50);

          vec4 fnX = texture(uRockNormal, fuvX);
          vec4 fnY = texture(uRockNormal, fuvY);
          vec4 fnZ = texture(uRockNormal, fuvZ);
          tnX = normalize(vec3(tnX.xy + unpackNormal(fnX.xyz).xy * fineMix * 0.62, tnX.z));
          tnY = normalize(vec3(tnY.xy + (transpose(ROT_ANTI_TILE) * unpackNormal(fnY.xyz).xy) * fineMix * 0.62, tnY.z));
          tnZ = normalize(vec3(tnZ.xy + unpackNormal(fnZ.xyz).xy * fineMix * 0.62, tnZ.z));
          texCavity = mix(texCavity, texCavity * 0.58 + (fnX.a * w.x + fnY.a * w.y + fnZ.a * w.z) * 0.42, fineMix * 0.50);
        }

        // 4) Optimized world-space karst columns & crags:
        //    - Cull inactive side axes (w.x/w.z < 0.06) and top Y axis (texture handles flat tops)
        //    - Compute analytical 3D detail gradients only within 560m, and fade procedural karst past 1250m fog
        float karstWeight = 1.0 - smoothstep(900.0, 1300.0, dist);
        float karstRelief = 0.62;
        float karstChasm = 0.80;
        outBlockVar = 0.5;

        if (karstWeight > 0.02) {
          bool needGrad = dist < 560.0;
          float macroNormalAtten = 1.0 - smoothstep(320.0, 560.0, dist);
          float eps = 0.24;

          vec4 kX = vec4(0.62, 0.80, 0.5, 0.0);
          vec4 kZ = vec4(0.62, 0.80, 0.5, 0.0);
          vec2 gradX = vec2(0.0);
          vec2 gradZ = vec2(0.0);

          if (w.x > 0.06) {
            evalKarstPlaneFast(vec2(absPos.z, absPos.y), needGrad, eps, kX, gradX);
            tnX = normalize(vec3(tnX.xy * 0.72 + gradX * macroNormalAtten * karstWeight, tnX.z));
          }
          if (w.z > 0.06) {
            evalKarstPlaneFast(vec2(absPos.x, absPos.y), needGrad, eps, kZ, gradZ);
            tnZ = normalize(vec3(tnZ.xy * 0.72 + gradZ * macroNormalAtten * karstWeight, tnZ.z));
          }

          float sideSum = w.x + w.z;
          if (sideSum > 0.06) {
            float sideRelief = (kX.x * w.x + kZ.x * w.z) / sideSum;
            float sideChasm = (kX.y * w.x + kZ.y * w.z) / sideSum;
            float sideBlock = (kX.z * w.x + kZ.z * w.z) / sideSum;

            // Blend smoothly onto top faces (w.y) and into far atmospheric mist without popping
            float activeMix = (1.0 - w.y * 0.75) * karstWeight;
            karstRelief = mix(0.62, sideRelief, activeMix);
            karstChasm = mix(0.80, sideChasm, activeMix);
            outBlockVar = mix(0.5, sideBlock, activeMix);
          }
        }

        // Whiteout triplanar normal swizzle into world space
        vec3 wnX = vec3(worldN.x, worldN.y + tnX.y * 1.26, worldN.z + tnX.x * axisSign.x * 1.26);
        vec3 wnY = vec3(worldN.x + tnY.x, worldN.y, worldN.z + tnY.y * axisSign.y);
        vec3 wnZ = vec3(worldN.x + tnZ.x * axisSign.z * 1.26, worldN.y + tnZ.y * 1.26, worldN.z);

        float cavity = clamp(karstChasm * 0.70 + texCavity * 0.30, 0.0, 1.0);
        outAlbedo = rockAlb * mix(0.42, 1.18, clamp(karstRelief * 0.45 + karstChasm * 0.55, 0.0, 1.0));
        outNormal = normalize(wnX * w.x + wnY * w.y + wnZ * w.z);
        outCavity = cavity;
      }

      // Dual-scale rotated planar sampling (eliminates grid repetition on forest soil & gravel bars)
      void sampleAntiTilePlanar(
        sampler2D albTex,
        sampler2D normTex,
        vec2 wp,
        float scaleNear,
        float scaleFar,
        float fineMix,
        out vec3 outAlb,
        out vec2 outNormalSlope,
        out float outHeight
      ) {
        vec2 uvA = wp * scaleFar;
        vec2 uvB = (ROT_ANTI_TILE * wp) * scaleNear + vec2(0.31, 0.73);

        vec3 albFar = texture(albTex, uvA).rgb;
        vec4 nFar = texture(normTex, uvA);
        vec3 tnFar = unpackNormal(nFar.xyz);

        vec3 albNear = texture(albTex, uvB).rgb;
        vec4 nNear = texture(normTex, uvB);
        vec3 tnNear = unpackNormal(nNear.xyz);

        // Rotate near tangent slope back to world XZ
        vec2 nearSlopeWorld = transpose(ROT_ANTI_TILE) * tnNear.xy;

        outAlb = mix(albFar, albFar * 0.45 + albNear * 0.62, fineMix * 0.85);
        outNormalSlope = tnFar.xy * 0.65 + nearSlopeWorld * (0.35 + 0.65 * fineMix);
        outHeight = mix(nFar.a, nNear.a, 0.55 * fineMix);
      }

      void main() {
        float dist = length(cameraPosition - vRelPos);
        // Cleanly clip macro terrain inside the 100%-loaded detail circle so macro never pokes through detail valleys
        if (uIsMacro > 0.5 && dist < uMacroMinDist) discard;

        vec3 N = normalize(vNormal);
        vec3 V = normalize(cameraPosition - vRelPos);

        // Stable wrapped world coordinates (precision-safe across infinite origin rebasing)
        vec3 absPos = vRelPos + uWorldOrigin;
        vec3 wrappedPos = mod(absPos, 1024.0);
        vec2 wp = wrappedPos.xz;

        float moisture = vBiome.x;
        float gravelMask = vBiome.y;
        float forestCover = vBiome.z;
        float aboveWater = vBiome.w;

        // Multi-scale macro geological & moisture variation
        float macroVar = fbmNoise(wp * 0.0075);
        float midVar = fbmNoise(wp * 0.036);
        float cliffFoliageNoise = fbmNoise(vec2(wrappedPos.x * 0.055 + wrappedPos.y * 0.025, wrappedPos.z * 0.055 - wrappedPos.y * 0.022));
        // Tilted diagonal geological foliation (matches sheared alpine cliff strata, zero flat brick bands)
        float diagShear = fbmNoise(vec2((wrappedPos.x + wrappedPos.z) * 0.016 + wrappedPos.y * 0.011, wrappedPos.y * 0.024 - (wrappedPos.x - wrappedPos.z) * 0.012));
        float fineMix = 1.0 - smoothstep(120.0, 580.0, dist);

        // Expose rock on steep spurs and high divides; carry forest over the gentler crests.
        float slope = 1.0 - clamp(N.y, 0.0, 1.0);
        float rockBreakNoise = (midVar - 0.5) * 0.14 + (cliffFoliageNoise - 0.5) * 0.14 + (diagShear - 0.5) * 0.13;
        float rockMask = smoothstep(0.22, 0.42, slope + rockBreakNoise);
        float exposedCrest = smoothstep(300.0, 510.0, aboveWater) * (1.0 - forestCover);
        rockMask = mix(rockMask, 1.0, exposedCrest * (0.25 + 0.50 * smoothstep(0.08, 0.30, slope)));

        // 1) Non-repeating tropical karst cliff PBR (Voronoi columns, fractured blocks & fissure moss)
        vec3 rockAlb = vec3(0.0);
        vec3 rockWorldN = N;
        float rockCavity = 1.0;
        float waterStreak = 0.0;
        if (rockMask > 0.01) {
          float rockBlockVar = 0.5;
          sampleTriplanarRockPBR(absPos, wrappedPos, N, fineMix, dist, rockAlb, rockWorldN, rockCavity, rockBlockVar);

          // Rich cool charcoal-slate karst limestone matching reference cliff faces (subtle per-block mineral variation)
          vec3 karstDark = vec3(0.25, 0.27, 0.31);
          vec3 karstLight = vec3(0.54, 0.57, 0.63);
          float toneT = smoothstep(0.18, 0.84, macroVar * 0.35 + midVar * 0.30 + rockBlockVar * 0.35);
          rockAlb *= mix(karstDark, karstLight, toneT);
          rockAlb *= mix(0.22, 1.18, smoothstep(0.06, 0.78, rockCavity));

          // Subtle vertical rainwater darkening along karst drainage seams
          vec3 sideW = pow(abs(N), vec3(4.0));
          float sideSum = sideW.x + sideW.z;
          float streakRaw = 0.0;
          if (sideSum > 0.06) {
            float streakX = sideW.x > 0.06 ? (fbm2(vec2(absPos.z * 0.10, absPos.y * 0.007)) * 0.60 + vnoise(vec2(absPos.z * 0.32 + 5.3, absPos.y * 0.016)) * 0.40) : 0.0;
            float streakZ = sideW.z > 0.06 ? (fbm2(vec2(absPos.x * 0.10, absPos.y * 0.007)) * 0.60 + vnoise(vec2(absPos.x * 0.32 + 3.1, absPos.y * 0.016)) * 0.40) : 0.0;
            streakRaw = (streakX * sideW.x + streakZ * sideW.z) / sideSum;
          }
          float cliffSteep = smoothstep(0.24, 0.50, slope);
          waterStreak = smoothstep(0.58, 0.86, streakRaw) * cliffSteep * (0.35 + 0.65 * moisture);
          rockAlb = mix(rockAlb, vec3(0.012, 0.014, 0.018), waterStreak * 0.42);

          // Clinging deep-green tropical cliff moss & shrub pockets ONLY inside real fissures & ledges (~20%)
          float fissurePocket = 1.0 - smoothstep(0.14, 0.46, rockCavity);
          float shelfPocket = smoothstep(0.08, 0.52, rockWorldN.y) * smoothstep(0.04, 0.48, N.y);
          float mossClump = fbm2(vec2(absPos.x * 0.085 + absPos.z * 0.085, absPos.y * 0.12));
          float mossDetail = fbm2(vec2(absPos.x * 0.36 - absPos.z * 0.31, absPos.y * 0.40));
          float mossLeaf = vnoise(vec2(absPos.x * 1.85 + absPos.z * 1.65, absPos.y * 1.95));
          float mossRaw = (fissurePocket * 0.52 + shelfPocket * 0.58) * 0.50 + mossClump * 0.56 + mossDetail * 0.28;
          float creviceMoss = smoothstep(0.76, 0.84, mossRaw) * smoothstep(0.14, 0.48, moisture);
          float mossHaloAO = 1.0 - smoothstep(0.68, 0.77, mossRaw) * (1.0 - creviceMoss) * 0.42;
          rockAlb *= mossHaloAO;
          // Deep dark forest-emerald moss (linear space ~ #152e10 .. #284e18 in sRGB)
          vec3 cliffMossCol = mix(vec3(0.005, 0.018, 0.004), vec3(0.018, 0.044, 0.009), mossDetail * 0.65 + mossLeaf * 0.35);
          rockAlb = mix(rockAlb, cliffMossCol, creviceMoss * 0.94);
          rockWorldN = normalize(mix(rockWorldN, normalize(N + vec3((mossLeaf - 0.5) * 0.78, 0.26, (mossDetail - 0.5) * 0.78)), creviceMoss * 0.70));
        }

        // 2) Sun-dappled Crysis tropical riverbank grass & mossy woodland floor PBR
        vec3 forestAlb;
        vec2 forestSlope;
        float forestH;
        sampleAntiTilePlanar(
          uForestAlbedo,
          uForestNormal,
          wp,
          1.0 / 6.8,
          1.0 / 22.0,
          fineMix,
          forestAlb,
          forestSlope,
          forestH
        );
        // Natural olive-gold sunlit bank grass vs damp emerald-olive forest shade
        vec3 dampSoilTint = mix(vec3(1.12, 1.07, 0.94), vec3(0.90, 0.96, 0.82), moisture * 0.55);
        forestAlb *= dampSoilTint * mix(0.88, 1.18, macroVar);
        vec3 montaneScrub = mix(vec3(0.085, 0.132, 0.056), vec3(0.135, 0.172, 0.082), midVar);
        forestAlb = mix(forestAlb, montaneScrub, smoothstep(175.0, 385.0, aboveWater) * (1.0 - forestCover) * 0.65);

        // Distant rainforest canopy crown micro-texture on macro mountains beyond 3D tree distance!
        float farCanopyMix = smoothstep(uDetailFadeDist * 0.58, uDetailFadeDist * 1.15, dist)
          * (1.0 - rockMask) * smoothstep(0.08, 0.65, forestCover);
        vec2 canopyNormalBump = vec2(0.0);
        if (farCanopyMix > 0.01) {
          float cScale = 0.095;
          float c0 = vnoise(wp * cScale) * 0.6 + vnoise(wp * cScale * 2.3 + vec2(7.1, 3.4)) * 0.4;
          float cx = vnoise((wp + vec2(2.2, 0.0)) * cScale) * 0.6 + vnoise((wp + vec2(2.2, 0.0)) * cScale * 2.3 + vec2(7.1, 3.4)) * 0.4;
          float cz = vnoise((wp + vec2(0.0, 2.2)) * cScale) * 0.6 + vnoise((wp + vec2(0.0, 2.2)) * cScale * 2.3 + vec2(7.1, 3.4)) * 0.4;
          canopyNormalBump = vec2((c0 - cx) * 1.45, (c0 - cz) * 1.45) * farCanopyMix;
          vec3 canopyCol = mix(vec3(0.048, 0.092, 0.036), vec3(0.145, 0.215, 0.078), smoothstep(0.22, 0.82, c0));
          canopyCol *= mix(0.84, 1.16, macroVar);
          forestAlb = mix(forestAlb, canopyCol, farCanopyMix * 0.78);
        }

        // 3) Tactile dark-ochre/slate rounded riverbed cobblestones & organic warm sandy shore PBR
        vec3 gravelAlb;
        vec2 gravelSlope;
        float gravelH;
        sampleAntiTilePlanar(
          uGravelAlbedo,
          uGravelNormal,
          wp,
          1.0 / 2.6,
          1.0 / 8.2,
          fineMix,
          gravelAlb,
          gravelSlope,
          gravelH
        );
        // Organic world-space shoreline warp eliminates coarse terrain triangle striping completely!
        float shoreNoise = (midVar - 0.5) * 0.95 + (fbmNoise(wp * 0.15) - 0.5) * 0.65;
        float warpedAbove = aboveWater + shoreNoise * 0.55;

        // Multi-scale procedural stone mottling so submerged river cobbles read as distinct rounded dark/ochre/moss pebbles
        float cobblePatch = vnoise(wp * 1.15) * 0.55 + vnoise(wp * 2.65 + vec2(4.1, 8.7)) * 0.45;
        float cobbleCrevice = smoothstep(0.20, 0.76, gravelH * 0.70 + cobblePatch * 0.30);
        vec3 submergedStoneCol = gravelAlb * mix(vec3(0.32, 0.34, 0.26), vec3(0.76, 0.72, 0.60), cobbleCrevice);
        // Subtle olive river-algae tint on shallow underwater cobbles (matches Crysis foreground pebbles)
        submergedStoneCol = mix(submergedStoneCol, submergedStoneCol * vec3(0.84, 0.96, 0.68), smoothstep(-0.85, 0.05, aboveWater) * 0.45);

        // Rich golden-tan warm shore sand + rounded gravel pebbles right at bank edge
        vec3 warmSandShore = vec3(0.30, 0.25, 0.17) * (0.86 + 0.28 * midVar);
        float dryShoreSand = smoothstep(-0.08, 0.55, warpedAbove) * (1.0 - smoothstep(0.85, 2.2, warpedAbove));
        vec3 pebbleBank = mix(gravelAlb * 0.72, warmSandShore, 0.38);
        // Damp velvety shoreline moss growing between gravel pebbles along humid lake & creek banks
        float mossNoise = fbmNoise(wp * 0.42 + vec2(3.7, 1.9)) * 0.65 + cobbleCrevice * 0.35;
        float shoreMossMask = smoothstep(0.72, 0.96, moisture) * smoothstep(0.38, 0.72, mossNoise) * smoothstep(-0.04, 0.18, warpedAbove) * (1.0 - smoothstep(0.70, 1.50, warpedAbove));
        vec3 dampMossCol = mix(vec3(0.042, 0.088, 0.026), vec3(0.078, 0.142, 0.042), cobblePatch);
        pebbleBank = mix(pebbleBank, dampMossCol, shoreMossMask * 0.78);
        gravelAlb = mix(submergedStoneCol, pebbleBank, dryShoreSand);

        // Tight, wavy moss-and-gravel to grass bank transition
        float warpedGravel = clamp(gravelMask + shoreNoise * 0.28 - smoothstep(0.65, 1.85, warpedAbove) * 0.72, 0.0, 1.0);
        float bankMask = clamp(warpedGravel * 0.85 + (1.0 - smoothstep(-0.25, 0.95, warpedAbove)) * 0.95, 0.0, 1.0);
        vec3 albedo = mix(forestAlb * 0.82, gravelAlb, bankMask);
        albedo = mix(albedo, rockAlb, rockMask);

        vec2 planarSlope = mix(forestSlope * 0.72 + canopyNormalBump, gravelSlope * 1.08, bankMask);
        vec3 planarWorldN = normalize(vec3(N.x + planarSlope.x, N.y, N.z + planarSlope.y));
        vec3 surfN = normalize(mix(planarWorldN, rockWorldN, rockMask));

        // Authentic dark-damp waterline splash zone right at water contact (0..0.48m)
        float shoreSplashWet = (1.0 - smoothstep(-0.10, 0.58, warpedAbove)) * smoothstep(-1.2, 0.05, aboveWater);
        float wetness = clamp(
          shoreSplashWet * 0.78 +
          rockMask * (waterStreak * 0.65 + moisture * smoothstep(0.45, 0.85, rockCavity) * 0.22),
          0.0,
          1.0
        );
        albedo *= mix(1.0, 0.66, wetness * (1.0 - rockMask * waterStreak * 0.45));

        // Lighting: warm mid-morning Crysis sun + near canopy/boulder PCF + broad mountain occlusion + rich shadow depth
        vec2 sh = sampleSunAndMountainShadow(vRelPos, N, uSunDir);
        float shadow = min(sh.x, sh.y);
        float NdotL = max(dot(surfN, uSunDir), 0.0);
        vec3 directSun = uSunColor * NdotL * shadow * 2.18;

        float hemiT = surfN.y * 0.5 + 0.5;
        vec3 ambientFill = mix(uGroundFillColor, uSkyColor, hemiT) * 0.44;

        // Micro-cavity AO from procedural normal height channel (deepens karst fissures & cobble gaps)
        float surfaceCavity = mix(mix(forestH, gravelH, bankMask), rockCavity, rockMask);
        float ao = mix(mix(0.46, 0.32, rockMask), 1.08, clamp(surfaceCavity * 0.88 + 0.18, 0.0, 1.0));

        // Animated underwater sunlight caustics shimmering across shallow riverbed cobblestones!
        vec3 causticLight = vec3(0.0);
        if (aboveWater < 0.04 && dist < 190.0) {
          float subDepth = max(0.0, -aboveWater);
          vec2 cUv1 = wp * 0.42 + vec2(uTime * 0.42, -uTime * 0.55);
          vec2 cUv2 = (ROT_ANTI_TILE * wp) * 0.58 + vec2(-uTime * 0.34, uTime * 0.48);
          float c1 = 1.0 - abs(vnoise(cUv1) * 2.0 - 1.0);
          float c2 = 1.0 - abs(vnoise(cUv2) * 2.0 - 1.0);
          float web = pow(clamp(c1 * c2, 0.0, 1.0), 3.1);
          float cFade = exp(-subDepth * 0.46) * smoothstep(0.0, 0.14, subDepth) * (1.0 - smoothstep(95.0, 190.0, dist));
          causticLight = uSunColor * vec3(0.95, 1.02, 0.90) * web * cFade * shadow * 1.25;
        }

        // Specular sheen on wet cobbles, wet basalt faces, and sunlit shore sand
        vec3 H = normalize(uSunDir + V);
        float shininess = mix(22.0, 88.0, wetness);
        float specStrength = mix(0.035, 0.36, wetness);
        float spec = pow(max(dot(surfN, H), 0.0), shininess) * specStrength * shadow * step(0.01, NdotL);

        vec3 color = albedo * (directSun + ambientFill * ao + causticLight) + uSunColor * spec;

        // Aerial perspective + seamless outer-chunk sky dissolution (gated by mountain occlusion)
        color = applyAerialAndHorizon(
          color,
          vRelPos,
          cameraPosition,
          uSunDir,
          dist,
          uHorizonFadeStart,
          uHorizonFadeEnd,
          uChunkFade,
          sh.y
        );
        fragColor = vec4(color, 1.0);
      }
    `,
  });
}

/** Vertex-painted timber and stone, with a little emission on glazing and lamps. */
export function createCoffeeShopMaterial(shared: SharedLightingUniforms): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    vertexColors: true,
    uniforms: { ...shared },
    vertexShader: /* glsl */ `
      in vec2 aFinish; // pattern (0 plain, 1..3 wood grain axes, 4 stone), emission
      out vec3 vPaint;
      out vec2 vFinish;
      out vec3 vLocalPos;
      out vec3 vRelPos;
      out vec3 vNormal;
      void main() {
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vRelPos = worldPos.xyz;
        vNormal = mat3(modelMatrix) * normal;
        vPaint = color;
        vFinish = aFinish;
        vLocalPos = position;
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;
      uniform vec3 uSunDir, uSunColor, uSkyColor, uGroundFillColor;
      uniform float uHorizonFadeStart, uHorizonFadeEnd;
      in vec3 vPaint, vRelPos, vNormal, vLocalPos;
      in vec2 vFinish;
      out vec4 fragColor;
      ${GLSL_NOISE_AND_SKY}
      ${GLSL_SHADOW_SAMPLE}
      void main() {
        vec3 n = normalize(vNormal);
        vec2 shadow = sampleSunAndMountainShadow(vRelPos, n, uSunDir);
        vec3 fill = mix(uGroundFillColor, uSkyColor, n.y * 0.5 + 0.5) * 0.48;
        vec3 sun = uSunColor * (2.1 * max(0.0, dot(n, uSunDir)) * min(shadow.x, shadow.y));
        vec3 albedo = vPaint;
        vec3 p = vLocalPos;
        if (vFinish.x > 3.5) {
          vec2 face = vec2(p.x + p.y * 0.7, p.z + p.y * 0.4);
          albedo *= 0.68 + 0.39 * vnoise(face * 3.8) + 0.23 * vnoise(face * 23.0);
        } else if (vFinish.x > 0.5) {
          vec2 grain = vec2(p.x, p.y + p.z);
          if (vFinish.x > 2.5) grain = vec2(p.z, p.x + p.y);
          else if (vFinish.x > 1.5) grain = vec2(p.y, p.z + p.x);
          float knot = vnoise(grain * vec2(0.7, 2.6));
          albedo *= 0.77 + 0.41 * vnoise(grain * vec2(0.9, 32.0) + vec2(0.0, knot * 3.2));
        }
        vec3 lit = albedo * (fill + sun + vec3(vFinish.y));
        fragColor = vec4(applyAerialAndHorizon(lit, vRelPos, cameraPosition, uSunDir,
          distance(vRelPos, cameraPosition), uHorizonFadeStart, uHorizonFadeEnd, 1.0, shadow.y), 1.0);
      }
    `,
  });
}

/**
 * Terrain Depth-Only Shadow Caster Material (for sun shadow map pass)
 */
export function createTerrainShadowMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    // DoubleSide guarantees watertight mountain ridge silhouettes and skirts with zero light-leak pinholes
    side: THREE.DoubleSide,
    vertexShader: /* glsl */ `
      void main() {
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;
      out vec4 fragColor;
      void main() {
        fragColor = vec4(1.0);
      }
    `,
  });
}

/**
 * 2B. Instanced Sculpted River & Bank Granite Boulder PBR Material
 *     Triplanar granite albedo/normal, crisp wet dark waterline gloss below waterLevel + 0.48m,
 *     sun-bleached weathered grey top faces, crevice AO, subtle shelf moss, and full shadows.
 */
export function createBoulderMaterial(
  shared: SharedLightingUniforms,
  terrainTextures: TerrainTextureSet,
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    uniforms: {
      uSunDir: shared.uSunDir,
      uSunColor: shared.uSunColor,
      uSkyColor: shared.uSkyColor,
      uGroundFillColor: shared.uGroundFillColor,
      uWorldOrigin: shared.uWorldOrigin,
      uSunShadowMap: shared.uSunShadowMap,
      uSunShadowMatrix: shared.uSunShadowMatrix,
      uShadowMapSize: shared.uShadowMapSize,
      uMountainShadowMap: shared.uMountainShadowMap,
      uMountainShadowMatrix: shared.uMountainShadowMatrix,
      uMountainShadowMapSize: shared.uMountainShadowMapSize,
      uHorizonFadeStart: shared.uHorizonFadeStart,
      uHorizonFadeEnd: shared.uHorizonFadeEnd,
      uRockAlbedo: { value: terrainTextures.boulderAlbedo },
      uRockNormal: { value: terrainTextures.boulderNormal },
    },
    vertexShader: /* glsl */ `
      in float aCavity;

      out vec3 vRelPos;
      out vec3 vNormal;
      out float vCavity;
      out vec3 vMeta; // x = waterLevel, y = graniteTone, z = mossiness

      void main() {
        #ifdef USE_INSTANCING
          mat4 instMat = modelMatrix * instanceMatrix;
        #else
          mat4 instMat = modelMatrix;
        #endif

        #ifdef USE_INSTANCING_COLOR
          vMeta = instanceColor;
        #else
          vMeta = vec3(14.0, 1.0, 0.35);
        #endif

        vec4 worldPos = instMat * vec4(position, 1.0);
        vRelPos = worldPos.xyz;
        vNormal = normalize(mat3(instMat) * normal);
        vCavity = aCavity;
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;

      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      uniform vec3 uSkyColor;
      uniform vec3 uGroundFillColor;
      uniform vec3 uWorldOrigin;
      uniform float uHorizonFadeStart;
      uniform float uHorizonFadeEnd;
      uniform sampler2D uRockAlbedo;
      uniform sampler2D uRockNormal;

      in vec3 vRelPos;
      in vec3 vNormal;
      in float vCavity;
      in vec3 vMeta;

      out vec4 fragColor;

      ${GLSL_NOISE_AND_SKY}
      ${GLSL_SHADOW_SAMPLE}

      const mat2 ROT_B = mat2(0.8192, -0.5736, 0.5736, 0.8192);
      const mat2 ROT_B_FINE = mat2(0.7771, -0.6293, 0.6293, 0.7771);

      void main() {
        float dist = length(cameraPosition - vRelPos);
        vec3 N = normalize(vNormal);
        vec3 V = normalize(cameraPosition - vRelPos);

        vec3 absPos = vRelPos + uWorldOrigin;
        vec3 wp = mod(absPos, 512.0);

        // 2-scale triplanar weathered ash-grey boulder texture with unified diagonal fluted stone grain
        vec3 w = pow(abs(N), vec3(4.5));
        w /= max(w.x + w.y + w.z, 0.0001);
        vec3 axisSign = sign(N + vec3(1e-5));

        float sCoarse = 1.0 / 2.6;
        vec2 uvX = (ROT_B * vec2(wp.z, wp.y)) * sCoarse;
        vec2 uvY = (ROT_B * wp.xz) * sCoarse;
        vec2 uvZ = (ROT_B * vec2(wp.x, wp.y)) * sCoarse;

        vec3 albC = texture(uRockAlbedo, uvX).rgb * w.x
                  + texture(uRockAlbedo, uvY).rgb * w.y
                  + texture(uRockAlbedo, uvZ).rgb * w.z;
        vec4 nX = texture(uRockNormal, uvX);
        vec4 nY = texture(uRockNormal, uvY);
        vec4 nZ = texture(uRockNormal, uvZ);

        float sFine = 1.0 / 0.95;
        vec2 fX = (ROT_B_FINE * vec2(wp.z, wp.y)) * sFine + vec2(0.23, 0.41);
        vec2 fY = (ROT_B_FINE * wp.xz) * sFine + vec2(0.51, 0.17);
        vec2 fZ = (ROT_B_FINE * vec2(wp.x, wp.y)) * sFine + vec2(0.19, 0.67);

        vec3 albF = texture(uRockAlbedo, fX).rgb * w.x
                  + texture(uRockAlbedo, fY).rgb * w.y
                  + texture(uRockAlbedo, fZ).rgb * w.z;
        vec4 fnX = texture(uRockNormal, fX);
        vec4 fnY = texture(uRockNormal, fY);
        vec4 fnZ = texture(uRockNormal, fZ);

        vec2 cSlopeX = transpose(ROT_B) * (nX.xy * 2.0 - 1.0);
        vec2 cSlopeY = transpose(ROT_B) * (nY.xy * 2.0 - 1.0);
        vec2 cSlopeZ = transpose(ROT_B) * (nZ.xy * 2.0 - 1.0);
        vec2 fSlopeX = transpose(ROT_B_FINE) * (fnX.xy * 2.0 - 1.0);
        vec2 fSlopeY = transpose(ROT_B_FINE) * (fnY.xy * 2.0 - 1.0);
        vec2 fSlopeZ = transpose(ROT_B_FINE) * (fnZ.xy * 2.0 - 1.0);

        vec3 tnX = normalize(vec3(cSlopeX * 0.85 + fSlopeX * 0.52, 1.0));
        vec3 tnY = normalize(vec3(cSlopeY * 0.85 + fSlopeY * 0.52, 1.0));
        vec3 tnZ = normalize(vec3(cSlopeZ * 0.85 + fSlopeZ * 0.52, 1.0));

        vec3 wnX = vec3(N.x, N.y + tnX.y, N.z + tnX.x * axisSign.x);
        vec3 wnY = vec3(N.x + tnY.x, N.y, N.z + tnY.y * axisSign.y);
        vec3 wnZ = vec3(N.x + tnZ.x * axisSign.z, N.y + tnZ.y, N.z);
        vec3 surfN = normalize(wnX * w.x + wnY * w.y + wnZ * w.z);

        float texCav = (nX.a * w.x + nY.a * w.y + nZ.a * w.z) * 0.65
                     + (fnX.a * w.x + fnY.a * w.y + fnZ.a * w.z) * 0.35;

        // Pale sun-bleached ash-grey stone with localized ochre veins & dark mineral pockets
        vec3 rockAlb = mix(albC, albC * (0.72 + albF * 0.52), 0.50);
        rockAlb *= vMeta.y * mix(vec3(0.84, 0.85, 0.88), vec3(1.06, 1.06, 1.04), smoothstep(0.22, 0.82, surfN.y));
        rockAlb *= mix(0.74, 1.12, clamp(texCav, 0.0, 1.0));

        // Subtle organic olive-moss ONLY in sheltered upward pockets well above splash zone
        float aboveWater = absPos.y - vMeta.x;
        float mossNoise = fbmNoise(wp.xz * 0.34);
        float mossMask = smoothstep(0.62, 0.90, surfN.y) * smoothstep(0.54, 0.82, mossNoise) * smoothstep(0.45, 1.10, aboveWater) * vMeta.z;
        rockAlb = mix(rockAlb, vec3(0.08, 0.13, 0.045), mossMask * 0.38);

        // Crisp dark glossy wet waterline collar right at water contact (0..0.48m above water)
        float wetBand = 1.0 - smoothstep(-0.08, 0.48, aboveWater);
        rockAlb *= mix(1.0, 0.40, wetBand);

        vec2 sh = sampleSunAndMountainShadow(vRelPos, N, uSunDir);
        float shadow = min(sh.x, sh.y);
        float NdotL = max(dot(surfN, uSunDir), 0.0);
        vec3 directSun = uSunColor * NdotL * shadow * 2.28;

        float hemiT = surfN.y * 0.5 + 0.5;
        vec3 ambient = mix(uGroundFillColor, uSkyColor, hemiT) * 0.45;
        float ao = clamp(vCavity * (0.56 + 0.52 * texCav), 0.28, 1.10);

        // Glistening wet specular on splash rim, crisp matte stone highlight on dry sun-bleached crown
        vec3 H = normalize(uSunDir + V);
        float specPow = mix(22.0, 110.0, wetBand);
        float specAmp = mix(0.06, 0.58, wetBand);
        float spec = pow(max(dot(surfN, H), 0.0), specPow) * specAmp * shadow * step(0.01, NdotL);

        vec3 color = rockAlb * (directSun + ambient * ao) + uSunColor * spec;
        color = applyAerialAndHorizon(
          color,
          vRelPos,
          cameraPosition,
          uSunDir,
          dist,
          uHorizonFadeStart,
          uHorizonFadeEnd,
          1.0,
          sh.y
        );
        fragColor = vec4(color, 1.0);
      }
    `,
  });
}

/**
 * Instanced Boulder Depth-Only Shadow Caster Material (for Pass 1A crisp boulder shadows on river & bank)
 */
export function createBoulderShadowMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    vertexShader: /* glsl */ `
      void main() {
        #ifdef USE_INSTANCING
          mat4 instMat = modelMatrix * instanceMatrix;
        #else
          mat4 instMat = modelMatrix;
        #endif
        gl_Position = projectionMatrix * viewMatrix * instMat * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;
      out vec4 fragColor;
      void main() {
        fragColor = vec4(1.0);
      }
    `,
  });
}

/**
 * 3. Instanced Alpha-Tested Botanical Foliage & Furrowed Bark Material
 *    Features per-vertex spherical crown AO, textured mossy bark, wind sway,
 *    sunlit subsurface leaf backlighting, and smooth dithered distance/birth fade.
 */
export function createFoliageMaterial(
  shared: SharedLightingUniforms,
  foliageAtlas: THREE.Texture,
  barkTexture: THREE.Texture,
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    side: THREE.DoubleSide,
    uniforms: {
      uTime: shared.uTime,
      uSunDir: shared.uSunDir,
      uSunColor: shared.uSunColor,
      uSkyColor: shared.uSkyColor,
      uGroundFillColor: shared.uGroundFillColor,
      uWorldOrigin: shared.uWorldOrigin,
      uSunShadowMap: shared.uSunShadowMap,
      uSunShadowMatrix: shared.uSunShadowMatrix,
      uShadowMapSize: shared.uShadowMapSize,
      uMountainShadowMap: shared.uMountainShadowMap,
      uMountainShadowMatrix: shared.uMountainShadowMatrix,
      uMountainShadowMapSize: shared.uMountainShadowMapSize,
      uHorizonFadeStart: shared.uHorizonFadeStart,
      uHorizonFadeEnd: shared.uHorizonFadeEnd,
      uDetailFadeDist: shared.uDetailFadeDist,
      uFoliageAtlas: { value: foliageAtlas },
      uBarkTexture: { value: barkTexture },
      uChunkFade: { value: 1.0 },
    },
    vertexShader: /* glsl */ `
      in float aPartFlag;
      in float aWind;
      in float aCrownAO;

      uniform float uTime;
      uniform vec3 uWorldOrigin;

      out vec2 vUv;
      out vec3 vNormal;
      out vec3 vRelPos;
      out vec3 vTint;
      out float vPartFlag;
      out float vLocalY;
      out float vCrownAO;

      void main() {
        vUv = uv;
        vPartFlag = aPartFlag;
        vLocalY = position.y;
        vCrownAO = aCrownAO;

        #ifdef USE_INSTANCING
          mat4 instMat = modelMatrix * instanceMatrix;
        #else
          mat4 instMat = modelMatrix;
        #endif

        #ifdef USE_INSTANCING_COLOR
          vTint = instanceColor;
        #else
          vTint = vec3(1.0);
        #endif

        vec4 worldPos = instMat * vec4(position, 1.0);

        // Continuous world-space wind wave invariant across floating-origin rebasing
        vec2 windCoord = mod(worldPos.xz + uWorldOrigin.xz, 512.0);
        float gust = sin(uTime * 1.38 + windCoord.x * 0.075 + windCoord.y * 0.055);
        float flutter = sin(uTime * 3.4 + windCoord.x * 0.42 - windCoord.y * 0.36) * 0.32;
        float sway = (gust + flutter) * aWind * 0.30;
        worldPos.x += sway;
        worldPos.z += sway * 0.55;

        vRelPos = worldPos.xyz;
        vNormal = normalize(mat3(instMat) * normal);
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;

      uniform sampler2D uFoliageAtlas;
      uniform sampler2D uBarkTexture;
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      uniform vec3 uSkyColor;
      uniform vec3 uGroundFillColor;
      uniform float uHorizonFadeStart;
      uniform float uHorizonFadeEnd;
      uniform float uDetailFadeDist;
      uniform float uChunkFade;

      in vec2 vUv;
      in vec3 vNormal;
      in vec3 vRelPos;
      in vec3 vTint;
      in float vPartFlag;
      in float vLocalY;
      in float vCrownAO;

      out vec4 fragColor;

      ${GLSL_NOISE_AND_SKY}
      ${GLSL_SHADOW_SAMPLE}

      void main() {
        float dist = length(cameraPosition - vRelPos);

        // Smooth distance dissolution only at the far detail-tree boundary (700m+), never near camera
        float distFade = 1.0 - smoothstep(uDetailFadeDist - 120.0, uDetailFadeDist, dist);
        float visAlpha = clamp(uChunkFade * distFade, 0.0, 1.0);
        if (visAlpha < 0.995) {
          if (visAlpha <= 0.01 || ign(gl_FragCoord.xy) > visAlpha) discard;
        }

        vec3 N = normalize(vNormal);
        // Only flip normal for thin two-sided leaf cards, preserve spherical crown shading
        if (!gl_FrontFacing && vPartFlag >= 0.5) {
          N = normalize(mix(-N, vec3(0.0, 1.0, 0.0), 0.25));
        }
        vec3 V = normalize(cameraPosition - vRelPos);

        vec3 albedo;
        float translucency = 0.0;
        float wetnessSpec = 0.04;

        if (vPartFlag < 0.5) {
          // High-detail furrowed mossy tropical bark texture (SRGBColorSpace -> linear in WebGL2)
          vec2 barkUv = vec2(vUv.x * 2.2, vUv.y * 4.2);
          albedo = texture(uBarkTexture, barkUv).rgb;
          // Rich moss creep near root buttresses
          float rootMoss = (1.0 - smoothstep(0.0, 4.2, vLocalY)) * 0.45;
          albedo = mix(albedo, vec3(0.055, 0.125, 0.04), rootMoss);
        } else {
          vec4 tex = texture(uFoliageAtlas, vUv);
          if (tex.a < 0.36) discard;
          // Texture already decoded sRGB->linear via SRGBColorSpace; natural balanced leaf green
          albedo = tex.rgb * vTint * 0.96;
          translucency = (vPartFlag > 1.5) ? 0.62 : 0.48;
          wetnessSpec = 0.14;
        }

        // Wrapped canopy diffuse with preserved shadowed-side depth (prevents flat backlit washout)
        float rawNdotL = dot(N, uSunDir);
        float wrapNdotL = clamp((rawNdotL + 0.18) / 1.18, 0.0, 1.0);

        vec2 sh = sampleSunAndMountainShadow(vRelPos, N, uSunDir);
        // Canopy translucency softens tree-to-tree self-shadows ONLY; solid mountains completely block direct sun & SSS!
        float canopyShadow = mix(sh.x, max(sh.x, 0.20), translucency * 0.34);
        float effectiveShadow = canopyShadow * sh.y;

        // Per-vertex volumetric crown AO creates rich dark shadow cores and crisp sunlit leaf clusters
        float crownAO = clamp(vCrownAO, 0.18, 1.16);
        vec3 directSun = uSunColor * wrapNdotL * effectiveShadow * (0.28 + 0.82 * crownAO) * 2.08;

        // Albedo-modulated chlorophyll leaf translucency (preserves leaflet texture, twig darkness & crisp edge contrast)
        float backLight = pow(clamp(dot(V, -uSunDir), 0.0, 1.0), 4.2);
        float rimGlow = pow(1.0 - max(dot(N, V), 0.0), 2.4) * (0.25 + 0.75 * max(dot(V, -uSunDir), 0.0));
        float outerEdge = smoothstep(0.22, 0.92, crownAO);
        vec3 sssTint = albedo * vec3(1.18, 1.38, 0.50);
        vec3 sssColor =
          sssTint *
          uSunColor *
          (backLight * 0.85 + rimGlow * 0.25) *
          translucency *
          sh.y *
          (0.18 + 0.82 * canopyShadow) *
          outerEdge;

        // Subtle sunlit leaf wax specular
        vec3 H = normalize(uSunDir + V);
        float leafSpec = pow(max(dot(N, H), 0.0), 32.0) * wetnessSpec * effectiveShadow * crownAO;

        // Rich tropical interior shade for crisp dark-to-bright foliage definition from every camera angle
        float hemiT = N.y * 0.5 + 0.5;
        vec3 ambient = mix(uGroundFillColor * 0.56, uSkyColor * 0.68, hemiT) * 0.40 * crownAO;

        vec3 color = albedo * (directSun + ambient) + sssColor + uSunColor * leafSpec;

        color = applyAerialAndHorizon(
          color,
          vRelPos,
          cameraPosition,
          uSunDir,
          dist,
          uHorizonFadeStart,
          uHorizonFadeEnd,
          1.0,
          sh.y
        );
        fragColor = vec4(color, 1.0);
      }
    `,
  });
}

/**
 * Alpha-tested Instanced Foliage Shadow Caster Material
 */
export function createFoliageShadowMaterial(
  shared: SharedLightingUniforms,
  foliageAtlas: THREE.Texture,
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    side: THREE.DoubleSide,
    uniforms: {
      uTime: shared.uTime,
      uWorldOrigin: shared.uWorldOrigin,
      uFoliageAtlas: { value: foliageAtlas },
    },
    vertexShader: /* glsl */ `
      in float aPartFlag;
      in float aWind;
      uniform float uTime;
      uniform vec3 uWorldOrigin;
      out vec2 vUv;
      out float vPartFlag;

      void main() {
        vUv = uv;
        vPartFlag = aPartFlag;
        #ifdef USE_INSTANCING
          mat4 instMat = modelMatrix * instanceMatrix;
        #else
          mat4 instMat = modelMatrix;
        #endif
        vec4 worldPos = instMat * vec4(position, 1.0);
        vec2 windCoord = mod(worldPos.xz + uWorldOrigin.xz, 512.0);
        float sway = sin(uTime * 1.38 + windCoord.x * 0.075 + windCoord.y * 0.055) * aWind * 0.30;
        worldPos.x += sway;
        worldPos.z += sway * 0.55;
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;
      uniform sampler2D uFoliageAtlas;
      in vec2 vUv;
      in float vPartFlag;
      out vec4 fragColor;

      void main() {
        if (vPartFlag >= 0.5) {
          float alpha = texture(uFoliageAtlas, vUv).a;
          if (alpha < 0.44) discard;
        }
        fragColor = vec4(1.0);
      }
    `,
  });
}

/**
 * 3B. WebGL2 Fullscreen Color + Depth Copy Pass (opaqueTarget -> finalTarget)
 * Replaces raw gl.blitFramebuffer(COLOR_BUFFER_BIT | DEPTH_BUFFER_BIT) which
 * hits ANGLE-Vulkan / Adreno / Xclipse depth-blit & image-layout sync bugs on
 * Samsung Galaxy S22/S24 and other Android devices.
 */
export function createOpaqueCopyMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    transparent: false,
    depthTest: true,
    depthFunc: THREE.AlwaysDepth,
    depthWrite: true,
    uniforms: {
      tSourceColor: { value: null },
      tSourceDepth: { value: null },
    },
    vertexShader: /* glsl */ `
      out vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = vec4(position.xy, 0.0, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;
      precision highp int;
      precision highp sampler2D;

      uniform sampler2D tSourceColor;
      uniform sampler2D tSourceDepth;

      in vec2 vUv;
      out vec4 fragColor;

      void main() {
        fragColor = texture(tSourceColor, vUv);
        gl_FragDepth = texture(tSourceDepth, vUv).r;
      }
    `,
  });
}

/**
 * 4. Continuous River Water ShaderMaterial
 */
export function createRiverMaterial(
  shared: SharedLightingUniforms,
  isMacro = false,
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    transparent: false,
    depthWrite: true,
    depthTest: true,
    polygonOffset: isMacro,
    polygonOffsetFactor: isMacro ? 4 : 0,
    polygonOffsetUnits: isMacro ? 6 : 0,
    uniforms: {
      uTime: shared.uTime,
      uSunDir: shared.uSunDir,
      uSunColor: shared.uSunColor,
      uWorldOrigin: shared.uWorldOrigin,
      uSunShadowMap: shared.uSunShadowMap,
      uSunShadowMatrix: shared.uSunShadowMatrix,
      uShadowMapSize: shared.uShadowMapSize,
      uMountainShadowMap: shared.uMountainShadowMap,
      uMountainShadowMatrix: shared.uMountainShadowMatrix,
      uMountainShadowMapSize: shared.uMountainShadowMapSize,
      uHorizonFadeStart: shared.uHorizonFadeStart,
      uHorizonFadeEnd: shared.uHorizonFadeEnd,
      uMacroMinDist: shared.uMacroMinDist,
      uIsMacro: { value: isMacro ? 1.0 : 0.0 },
      tSceneColor: { value: null },
      tSceneDepth: { value: null },
      uResolution: { value: new THREE.Vector2(1280, 720) },
      uCameraNear: { value: 0.4 },
      uCameraFar: { value: 8500.0 },
      uProjMatrix: { value: new THREE.Matrix4() },
      uViewMatrix: { value: new THREE.Matrix4() },
      uEnableSSR: { value: 0.0 },
      uChunkFade: { value: 1.0 },
    },
    vertexShader: /* glsl */ `
      in vec4 aFlowData;  // tangentX, tangentZ, flowSpeed, constriction
      in vec2 aDepthData; // bedDepth, shoreProx
      in vec2 aRiverUv;   // signedAcrossMeters, continuousDownstreamMeters

      out vec3 vRelPos;
      out vec4 vFlowData;
      out vec2 vDepthData;
      out vec2 vRiverUv;
      out vec4 vClipPos;
      out float vViewZ;

      void main() {
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vRelPos = worldPos.xyz;
        vFlowData = aFlowData;
        vDepthData = aDepthData;
        vRiverUv = aRiverUv;
        vec4 mvPos = viewMatrix * worldPos;
        vViewZ = -mvPos.z;
        vec4 clipPos = projectionMatrix * mvPos;
        vClipPos = clipPos;
        gl_Position = clipPos;
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;
      precision highp int;
      precision highp sampler2D;

      uniform float uTime;
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      uniform vec3 uWorldOrigin;
      uniform float uHorizonFadeStart;
      uniform float uHorizonFadeEnd;
      uniform float uMacroMinDist;
      uniform float uIsMacro;
      uniform float uChunkFade;
      uniform sampler2D tSceneColor;
      uniform sampler2D tSceneDepth;
      uniform vec2 uResolution;
      uniform float uCameraNear;
      uniform float uCameraFar;
      uniform mat4 uProjMatrix;
      uniform mat4 uViewMatrix;
      uniform float uEnableSSR;

      in vec3 vRelPos;
      in vec4 vFlowData;
      in vec2 vDepthData;
      in vec2 vRiverUv;
      in vec4 vClipPos;
      in float vViewZ;

      out vec4 fragColor;

      ${GLSL_NOISE_AND_SKY}
      ${GLSL_SHADOW_SAMPLE}

      float linearizeDepth(float d) {
        float zNdc = d * 2.0 - 1.0;
        return (2.0 * uCameraNear * uCameraFar) / max(0.0001, uCameraFar + uCameraNear - zNdc * (uCameraFar - uCameraNear));
      }

      // Uniform, seam-free curvilinear river ripples using C2 quintic periodic wavelets:
      // Uses constant downstream advection (never uTime * spatiallyVaryingSpeed) so wave density
      // stays 100% uniform over time with zero phase stretching, blotching, or wrap seams!
      vec3 evalWaterNormal(vec2 riverUv, vec2 flowDir, float constriction, float dist) {
        vec2 perp = vec2(-flowDir.y, flowDir.x);
        float across = riverUv.x;
        float along = riverUv.y;

        const float advect = 2.45;
        float t = uTime;

        float chop = mix(0.42, 0.85, constriction);
        float midDetail = 1.0 - smoothstep(180.0, 950.0, dist);
        float fineDetail = 1.0 - smoothstep(70.0, 320.0, dist);

        vec2 p1 = vec2(128.0, 256.0);
        vec2 p2 = vec2(256.0, 512.0);
        vec2 p3 = vec2(512.0, 512.0);
        vec2 p4 = vec2(512.0, 512.0);

        // Crisp multi-scale Crysis river wavelets (broad swells + tight sparkling sunlit micro-ripples)
        vec2 uv1 = vec2(across * 0.26 + along * 0.06, along * 0.16 - t * advect * 0.36);
        vec2 uv2 = vec2(across * 0.66 - along * 0.18 + 7.3, along * 0.44 - t * advect * 0.68);
        vec2 uv3 = vec2(across * 1.65 + along * 0.38 - 4.1, along * 1.25 - t * advect * 1.12);
        vec2 uv4 = vec2(across * 3.85 - along * 0.82 + 11.7, along * 3.10 - t * advect * 1.78);

        float w1 = 0.18;
        float w2 = 0.28;
        float w3 = 0.30 * (0.42 + 0.58 * midDetail);
        float w4 = 0.24 * fineDetail;

        float eps = 0.085;
        float h0 = pnoise(uv1, p1) * w1 + pnoise(uv2, p2) * w2 + pnoise(uv3, p3) * w3 + pnoise(uv4, p4) * w4;
        float hx = pnoise(uv1 + vec2(eps, 0.0), p1) * w1
                 + pnoise(uv2 + vec2(eps * 1.8, 0.0), p2) * w2
                 + pnoise(uv3 + vec2(eps * 2.8, 0.0), p3) * w3
                 + pnoise(uv4 + vec2(eps * 4.2, 0.0), p4) * w4;
        float hz = pnoise(uv1 + vec2(0.0, eps), p1) * w1
                 + pnoise(uv2 + vec2(0.0, eps * 1.8), p2) * w2
                 + pnoise(uv3 + vec2(0.0, eps * 2.8), p3) * w3
                 + pnoise(uv4 + vec2(0.0, eps * 4.2), p4) * w4;

        float dAcross = (hx - h0) / eps;
        float dAlong = (hz - h0) / eps;

        float amp = (0.068 + 0.085 * chop) * (0.62 + 0.38 * midDetail);
        vec2 gradXZ = (perp * dAcross + flowDir * dAlong) * amp;
        return normalize(vec3(-gradXZ.x, 1.0, -gradXZ.y));
      }

      void main() {
        float dist = length(cameraPosition - vRelPos);
        if (uIsMacro > 0.5 && dist < uMacroMinDist) discard;

        // Clip-space UV is exact across every mobile DPR, viewport resize, and renderScale
        vec2 screenUv = clamp((vClipPos.xy / max(vClipPos.w, 1e-5)) * 0.5 + 0.5, vec2(0.001), vec2(0.999));
        vec3 V = normalize(cameraPosition - vRelPos);

        vec2 flowDir = normalize(vFlowData.xy + vec2(0.0001, -0.0001));
        float constriction = vFlowData.w;
        float approxBedDepth = max(0.0, vDepthData.x);
        float shoreProx = clamp(vDepthData.y, 0.0, 1.2);
        // Smooth analytical channel profile ensures identical water shading across detail & macro LODs
        float channelDepth = clamp(1.0 - shoreProx * shoreProx, 0.0, 1.0) * 4.4;
        float safeBedEst = mix(approxBedDepth, channelDepth, smoothstep(90.0, 320.0, dist) * 0.65);

        vec3 N = evalWaterNormal(vRiverUv, flowDir, constriction, dist);

        // Validated opaque depth lookup: if a mobile GPU returns zero/quantized depth, seamlessly fall back
        // to analytical bed depth instead of collapsing waterDepth & shoreBlend to invisible bedColor.
        float rawOpaqueDepth = texture(tSceneDepth, screenUv).r;
        float opaqueLinearZ = linearizeDepth(rawOpaqueDepth);
        bool hasValidDepth = rawOpaqueDepth > 0.0001 && opaqueLinearZ > vViewZ + 0.002;
        float waterColumnZ = hasValidDepth ? (opaqueLinearZ - vViewZ) : 0.0;
        float depthFromBuffer = hasValidDepth
          ? min(waterColumnZ * clamp(V.y, 0.24, 1.0), max(safeBedEst, 0.35) + 1.6)
          : safeBedEst;
        float farDepthFallback = smoothstep(140.0, 380.0, dist);
        float waterDepth = mix(depthFromBuffer, max(depthFromBuffer, safeBedEst), farDepthFallback);
        waterDepth = max(waterDepth, 0.02);

        // Crisp near-field refraction showing rounded cobblestones & swimming fish clearly beneath wavelets
        float refractStrength = clamp(waterDepth * 0.0068, 0.0, 0.018) * (1.0 - smoothstep(55.0, 260.0, dist));
        vec2 refractedUv = clamp(screenUv + N.xz * refractStrength, vec2(0.002), vec2(0.998));
        float refractRawDepth = texture(tSceneDepth, refractedUv).r;
        float refractDepthSample = linearizeDepth(refractRawDepth);
        if (hasValidDepth && (refractRawDepth <= 0.0001 || refractDepthSample < vViewZ)) {
          refractedUv = screenUv;
        }
        vec3 bedColor = texture(tSceneColor, refractedUv).rgb;

        // Clear river water aligned with the fresh azure sky: transparent cobble shallows into rich sky-harmonized blue
        vec3 shallowTint = vec3(0.062, 0.185, 0.255);
        vec3 deepSlate = vec3(0.028, 0.125, 0.220);
        vec3 absorption = exp(-vec3(0.42, 0.24, 0.20) * waterDepth * 0.78);
        vec3 deepWaterCol = mix(shallowTint, deepSlate, smoothstep(0.42, 3.6, waterDepth));

        vec2 sh = sampleSunAndMountainShadow(vRelPos, vec3(0.0, 1.0, 0.0), uSunDir);
        float shadow = min(sh.x, sh.y);
        float waterSunLit = 0.56 + 0.44 * shadow;
        vec3 refracted = mix(deepWaterCol * waterSunLit, bedColor * absorption, clamp(absorption.g * 0.94, 0.0, 0.94));

        vec3 R = reflect(-V, N);
        R.y = max(R.y, 0.05);
        // Vivid 80% fresh sky reflection + 20% cool steel-slate river tone
        vec3 skyRefl = evalTropicalSky(R, uSunDir, sh.y * shadow * 0.72, mix(0.16, 0.46, sh.y));
        vec3 reflection = mix(skyRefl * 0.76, vec3(0.14, 0.28, 0.39), 0.20);

        if (uEnableSSR > 0.5 && dist < 380.0 && hasValidDepth) {
          vec3 rayPos = vRelPos + N * 0.25;
          vec3 rayDir = reflect(-V, N);
          if (rayDir.y > -0.15) {
            float stepLen = 3.2;
            for (int i = 1; i <= 12; i++) {
              vec3 samplePos = rayPos + rayDir * (stepLen * float(i));
              vec4 viewP = uViewMatrix * vec4(samplePos, 1.0);
              if (viewP.z > -uCameraNear) break;
              vec4 clipP = uProjMatrix * viewP;
              vec2 suv = (clipP.xy / max(clipP.w, 1e-5)) * 0.5 + 0.5;
              if (suv.x < 0.02 || suv.x > 0.98 || suv.y < 0.02 || suv.y > 0.98) break;
              float hitRaw = texture(tSceneDepth, suv).r;
              if (hitRaw <= 0.0001) {
                stepLen *= 1.22;
                continue;
              }
              float hitZ = linearizeDepth(hitRaw);
              float rayZ = -viewP.z;
              float diff = rayZ - hitZ;
              if (diff > 0.2 && diff < 18.0 && hitZ < uCameraFar * 0.9) {
                vec3 ssrCol = texture(tSceneColor, suv).rgb;
                float edgeFade = smoothstep(0.02, 0.15, min(min(suv.x, 1.0 - suv.x), min(suv.y, 1.0 - suv.y)));
                float distFade = 1.0 - smoothstep(180.0, 380.0, dist);
                reflection = mix(reflection, ssrCol, edgeFade * distFade * 0.72);
                break;
              }
              stepLen *= 1.22;
            }
          }
        }

        float cosTheta = clamp(dot(N, V), 0.0, 1.0);
        float fresnel = 0.024 + (1.0 - 0.024) * pow(max(1.0 - cosTheta, 1e-5), 4.4);
        // Balanced Fresnel keeps cobbles & fish clearly visible looking down while reflecting crisp blue sky ahead
        fresnel = clamp(fresnel * 0.92, 0.08, 0.72);

        vec3 color = mix(refracted, reflection, fresnel);

        // Crisp sparkling bright-white Crysis sunlit wavelet glints across the ripples!
        vec3 H = normalize(uSunDir + V);
        float safeNdotH = max(dot(N, H), 1e-5);
        // Also catch grazing wavelet facet glints across the foreground water even away from the main sun lane
        float sparkleFacet = smoothstep(0.045, 0.16, length(N.xz)) * smoothstep(0.35, 0.92, dot(normalize(N.xz + vec2(1e-4, 1e-4)), normalize(uSunDir.xz + vec2(1e-5, 0.0))));
        float specSparkle = pow(safeNdotH, 220.0) * 6.8 + sparkleFacet * pow(safeNdotH, 42.0) * 2.4;
        float specSharp = pow(safeNdotH, 85.0) * 0.64;
        float specBroad = pow(safeNdotH, 28.0) * 0.10;
        color += uSunColor * vec3(1.12, 1.10, 1.06) * (specSparkle + specSharp + specBroad) * shadow;

        // Delicate waterline froth along emerging in-river boulders & shallow banks (never triggers on submerged fish!)
        vec2 foamUv = vec2(vRiverUv.x * 0.42, vRiverUv.y * 0.28 - uTime * 0.68);
        float foamNoise = pfbm(foamUv, vec2(128.0, 256.0)) * 0.60 + pnoise(foamUv * 2.8, vec2(320.0, 640.0)) * 0.40;
        float foamDistAtten = 1.0 - smoothstep(150.0, 380.0, dist);
        float bankMask = smoothstep(0.68, 0.96, shoreProx);
        float shallowFoam = (1.0 - smoothstep(0.02, 0.34, waterDepth)) * bankMask * smoothstep(0.46, 0.80, foamNoise) * foamDistAtten;
        // Protruding river boulders bring opaque depth right to the surface (< 0.19m vertical); fish stay >= 0.28m deep
        float vertHitDepth = hasValidDepth ? (waterColumnZ * clamp(V.y, 0.32, 1.0)) : max(approxBedDepth, 0.35);
        float boulderCollar = hasValidDepth
          ? (1.0 - smoothstep(0.01, 0.21, vertHitDepth)) * (1.0 - bankMask * 0.7) * smoothstep(0.34, 0.72, foamNoise) * foamDistAtten
          : 0.0;
        float riffleFoam = smoothstep(0.54, 0.94, constriction) * smoothstep(0.60, 0.86, foamNoise) * (1.0 - shoreProx * 0.35) * (0.35 + 0.65 * foamDistAtten);
        float foamMask = clamp(shallowFoam * 0.42 + boulderCollar * 0.68 + riffleFoam * 0.30, 0.0, 0.76);
        vec3 foamCol = mix(vec3(0.76, 0.82, 0.84), vec3(0.98, 0.98, 0.96), 0.45 + 0.55 * shadow);
        color = mix(color, foamCol, foamMask);

        // Smooth shore & boulder feathering right at zero-depth waterline contact
        float boulderContact = hasValidDepth ? (1.0 - smoothstep(0.01, 0.12, vertHitDepth)) : 0.0;
        float edgeContact = max(bankMask, boulderContact);
        float contactDepth = hasValidDepth ? waterDepth : approxBedDepth;
        float nearShoreBlend = mix(1.0, smoothstep(0.0, 0.11, contactDepth), edgeContact);
        float shoreBlend = mix(nearShoreBlend, 1.0, smoothstep(140.0, 340.0, dist));
        color = mix(bedColor, color, shoreBlend);

        color = applyAerialAndHorizon(
          color,
          vRelPos,
          cameraPosition,
          uSunDir,
          dist,
          uHorizonFadeStart,
          uHorizonFadeEnd,
          uChunkFade,
          sh.y
        );
        fragColor = vec4(color, 1.0);
      }
    `,
  });
}

/**
 * 4B. Single-Pass Direct Hardware-Blended River Water ShaderMaterial (Mobile-Bulletproof)
 * Renders directly in the SAME FBO render pass as terrain/boulders/fish with standard
 * NormalBlending — zero opaqueTarget, zero FBO copy, zero gl_FragDepth, zero tSceneDepth!
 * Uses only GLSL3 constructs proven 100% compatible on Samsung Galaxy S22/S24 (Adreno & Xclipse).
 */
export function createDirectRiverMaterial(
  shared: SharedLightingUniforms,
  isMacro = false,
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    side: THREE.DoubleSide,
    transparent: true,
    blending: THREE.NormalBlending,
    depthWrite: true,
    depthTest: true,
    polygonOffset: isMacro,
    polygonOffsetFactor: isMacro ? 4 : 0,
    polygonOffsetUnits: isMacro ? 6 : 0,
    uniforms: {
      uTime: shared.uTime,
      uSunDir: shared.uSunDir,
      uSunColor: shared.uSunColor,
      uWorldOrigin: shared.uWorldOrigin,
      uSunShadowMap: shared.uSunShadowMap,
      uSunShadowMatrix: shared.uSunShadowMatrix,
      uShadowMapSize: shared.uShadowMapSize,
      uMountainShadowMap: shared.uMountainShadowMap,
      uMountainShadowMatrix: shared.uMountainShadowMatrix,
      uMountainShadowMapSize: shared.uMountainShadowMapSize,
      uHorizonFadeStart: shared.uHorizonFadeStart,
      uHorizonFadeEnd: shared.uHorizonFadeEnd,
      uMacroMinDist: shared.uMacroMinDist,
      uIsMacro: { value: isMacro ? 1.0 : 0.0 },
      uChunkFade: { value: 1.0 },
    },
    vertexShader: /* glsl */ `
      in vec4 aFlowData;  // tangentX, tangentZ, flowSpeed, constriction
      in vec2 aDepthData; // bedDepth, shoreProx
      in vec2 aRiverUv;   // signedAcrossMeters, continuousDownstreamMeters

      out vec3 vRelPos;
      out vec4 vFlowData;
      out vec2 vDepthData;
      out vec2 vRiverUv;

      void main() {
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vRelPos = worldPos.xyz;
        vFlowData = aFlowData;
        vDepthData = aDepthData;
        vRiverUv = aRiverUv;
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;

      uniform float uTime;
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      uniform vec3 uWorldOrigin;
      uniform float uHorizonFadeStart;
      uniform float uHorizonFadeEnd;
      uniform float uMacroMinDist;
      uniform float uIsMacro;
      uniform float uChunkFade;

      in vec3 vRelPos;
      in vec4 vFlowData;
      in vec2 vDepthData;
      in vec2 vRiverUv;

      out vec4 fragColor;

      ${GLSL_NOISE_AND_SKY}
      ${GLSL_SHADOW_SAMPLE}

      vec3 evalDirectWaterNormal(vec2 riverUv, vec2 flowDir, float constriction, float dist) {
        vec2 perp = vec2(-flowDir.y, flowDir.x);
        float across = riverUv.x;
        float along = riverUv.y;

        float t = uTime;
        float advect = 2.45;
        float chop = mix(0.42, 0.85, constriction);
        float midDetail = 1.0 - smoothstep(180.0, 950.0, dist);
        float fineDetail = 1.0 - smoothstep(70.0, 320.0, dist);

        vec2 p1 = vec2(128.0, 256.0);
        vec2 p2 = vec2(256.0, 512.0);
        vec2 p3 = vec2(512.0, 512.0);

        vec2 uv1 = vec2(across * 0.28 + along * 0.07, along * 0.17 - t * advect * 0.38);
        vec2 uv2 = vec2(across * 0.72 - along * 0.19 + 7.3, along * 0.48 - t * advect * 0.72);
        vec2 uv3 = vec2(across * 2.15 + along * 0.46 - 4.1, along * 1.65 - t * advect * 1.28);

        float w1 = 0.24;
        float w2 = 0.36;
        float w3 = 0.40 * (0.35 + 0.65 * max(midDetail, fineDetail));

        float eps = 0.09;
        float h0 = pnoise(uv1, p1) * w1 + pnoise(uv2, p2) * w2 + pnoise(uv3, p3) * w3;
        float hx = pnoise(uv1 + vec2(eps, 0.0), p1) * w1
                 + pnoise(uv2 + vec2(eps * 1.9, 0.0), p2) * w2
                 + pnoise(uv3 + vec2(eps * 3.1, 0.0), p3) * w3;
        float hz = pnoise(uv1 + vec2(0.0, eps), p1) * w1
                 + pnoise(uv2 + vec2(0.0, eps * 1.9), p2) * w2
                 + pnoise(uv3 + vec2(0.0, eps * 3.1), p3) * w3;

        float dAcross = (hx - h0) / eps;
        float dAlong = (hz - h0) / eps;

        float amp = (0.072 + 0.088 * chop) * (0.62 + 0.38 * midDetail);
        vec2 gradXZ = (perp * dAcross + flowDir * dAlong) * amp;
        return normalize(vec3(-gradXZ.x, 1.0, -gradXZ.y));
      }

      void main() {
        float dist = length(cameraPosition - vRelPos);
        if (uIsMacro > 0.5 && dist < uMacroMinDist) discard;

        vec3 V = normalize(cameraPosition - vRelPos);
        vec2 flowDir = normalize(vFlowData.xy + vec2(0.0001, -0.0001));
        float constriction = vFlowData.w;
        float approxBedDepth = max(0.0, vDepthData.x);
        float shoreProx = clamp(vDepthData.y, 0.0, 1.2);
        float channelDepth = clamp(1.0 - shoreProx * shoreProx, 0.0, 1.0) * 4.4;
        float safeBedEst = mix(approxBedDepth, channelDepth, smoothstep(90.0, 320.0, dist) * 0.65);
        float waterDepth = max(safeBedEst, 0.02);

        vec3 N = evalDirectWaterNormal(vRiverUv, flowDir, constriction, dist);

        // Clear tropical river water: transparent cobble/fish shallows into rich sky-harmonized azure
        vec3 shallowTint = vec3(0.062, 0.185, 0.255);
        vec3 deepSlate = vec3(0.028, 0.125, 0.220);
        float absG = exp(-0.24 * waterDepth * 0.78);
        float bedVis = clamp(absG * 0.94, 0.0, 0.94);
        vec3 deepWaterCol = mix(shallowTint, deepSlate, smoothstep(0.42, 3.6, waterDepth));

        vec2 sh = sampleSunAndMountainShadow(vRelPos, vec3(0.0, 1.0, 0.0), uSunDir);
        float shadow = min(sh.x, sh.y);
        float waterSunLit = 0.56 + 0.44 * shadow;

        vec3 R = reflect(-V, N);
        R.y = max(R.y, 0.05);
        vec3 skyRefl = evalTropicalSky(R, uSunDir, sh.y * shadow * 0.72, mix(0.16, 0.46, sh.y));
        vec3 reflection = mix(skyRefl * 0.76, vec3(0.14, 0.28, 0.39), 0.20);

        float cosTheta = clamp(dot(N, V), 0.0, 1.0);
        float fresnel = 0.024 + (1.0 - 0.024) * pow(max(1.0 - cosTheta, 1e-5), 4.4);
        fresnel = clamp(fresnel * 0.92, 0.08, 0.72);

        // Crisp sparkling sunlit wavelet glints across the ripples
        vec3 H = normalize(uSunDir + V);
        float safeNdotH = max(dot(N, H), 1e-5);
        float sparkleFacet = smoothstep(0.045, 0.16, length(N.xz))
          * smoothstep(0.35, 0.92, dot(normalize(N.xz + vec2(1e-4, 1e-4)), normalize(uSunDir.xz + vec2(1e-5, 0.0))));
        float specSparkle = pow(safeNdotH, 220.0) * 6.8 + sparkleFacet * pow(safeNdotH, 42.0) * 2.4;
        float specSharp = pow(safeNdotH, 85.0) * 0.64;
        float specBroad = pow(safeNdotH, 28.0) * 0.10;
        vec3 specCol = uSunColor * vec3(1.12, 1.10, 1.06) * (specSparkle + specSharp + specBroad) * shadow;

        // Delicate shoreline & rapid riffle whitewater froth
        vec2 foamUv = vec2(vRiverUv.x * 0.42, vRiverUv.y * 0.28 - uTime * 0.68);
        float foamNoise = pfbm(foamUv, vec2(128.0, 256.0)) * 0.60 + pnoise(foamUv * 2.8, vec2(320.0, 640.0)) * 0.40;
        float foamDistAtten = 1.0 - smoothstep(150.0, 380.0, dist);
        float bankMask = smoothstep(0.68, 0.96, shoreProx);
        float shallowFoam = (1.0 - smoothstep(0.02, 0.34, waterDepth)) * bankMask * smoothstep(0.46, 0.80, foamNoise) * foamDistAtten;
        float riffleFoam = smoothstep(0.54, 0.94, constriction) * smoothstep(0.60, 0.86, foamNoise) * (1.0 - shoreProx * 0.35) * (0.35 + 0.65 * foamDistAtten);
        float foamMask = clamp(shallowFoam * 0.42 + riffleFoam * 0.32, 0.0, 0.76);
        vec3 foamCol = mix(vec3(0.76, 0.82, 0.84), vec3(0.98, 0.98, 0.96), 0.45 + 0.55 * shadow);

        // Smooth shoreline feathering right at waterline contact
        float nearShoreBlend = mix(1.0, smoothstep(0.0, 0.14, approxBedDepth), bankMask);
        float shoreBlend = mix(nearShoreBlend, 1.0, smoothstep(140.0, 340.0, dist));

        // Exact hardware NormalBlending decomposition: outRgb * outAlpha + bed * (1 - outAlpha)
        float bedTransmittance = (1.0 - shoreBlend) + shoreBlend * (1.0 - foamMask) * (1.0 - fresnel) * bedVis;
        float baseAlpha = clamp(1.0 - bedTransmittance, 0.0, 1.0);
        float specLuma = max(specCol.r, max(specCol.g, specCol.b));
        float outAlpha = clamp(max(baseAlpha, clamp(specLuma * shoreBlend * 0.42, 0.0, 0.85)), 0.0, 1.0);

        vec3 waterBodyPremult = deepWaterCol * waterSunLit * (1.0 - bedVis) * (1.0 - fresnel);
        vec3 waterReflPremult = reflection * fresnel;
        vec3 waterPremult = ((waterBodyPremult + waterReflPremult) * (1.0 - foamMask) + foamCol * foamMask + specCol) * shoreBlend;
        vec3 outRgb = waterPremult / max(outAlpha, 0.02);

        outRgb = applyAerialAndHorizon(
          outRgb,
          vRelPos,
          cameraPosition,
          uSunDir,
          dist,
          uHorizonFadeStart,
          uHorizonFadeEnd,
          uChunkFade,
          sh.y
        );
        outAlpha = mix(outAlpha, 1.0, smoothstep(140.0, 380.0, dist) * 0.35);

        fragColor = vec4(outRgb, outAlpha);
      }
    `,
  });
}

/**
 * 5. Reduced-Resolution Depth-Aware Volumetric Single-Scattering God Rays Material
 */
export function createVolumetricMaterial(shared: SharedLightingUniforms): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    depthTest: false,
    depthWrite: false,
    uniforms: {
      uTime: shared.uTime,
      uSunDir: shared.uSunDir,
      uSunColor: shared.uSunColor,
      uWorldOrigin: shared.uWorldOrigin,
      uSunShadowMap: shared.uSunShadowMap,
      uSunShadowMatrix: shared.uSunShadowMatrix,
      uMountainShadowMap: shared.uMountainShadowMap,
      uMountainShadowMatrix: shared.uMountainShadowMatrix,
      tFinalDepth: { value: null },
      uInvProjection: { value: new THREE.Matrix4() },
      uInvView: { value: new THREE.Matrix4() },
      uCameraPos: { value: new THREE.Vector3() },
      uSteps: { value: 20 },
      uJitterSeed: { value: 0.0 },
      uRiverRefY: { value: 14.0 },
    },
    vertexShader: /* glsl */ `
      out vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = vec4(position.xy, 0.0, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;

      uniform float uTime;
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      uniform vec3 uWorldOrigin;
      uniform sampler2D uSunShadowMap;
      uniform mat4 uSunShadowMatrix;
      uniform sampler2D uMountainShadowMap;
      uniform mat4 uMountainShadowMatrix;
      uniform sampler2D tFinalDepth;
      uniform mat4 uInvProjection;
      uniform mat4 uInvView;
      uniform vec3 uCameraPos;
      uniform int uSteps;
      uniform float uJitterSeed;
      uniform float uRiverRefY;

      in vec2 vUv;
      out vec4 fragColor;

      ${GLSL_NOISE_AND_SKY}

      float hgPhase(float cosTheta, float g) {
        float g2 = g * g;
        float denom = max(0.001, 1.0 + g2 - 2.0 * g * cosTheta);
        return (1.0 - g2) / (4.0 * PI * pow(denom, 1.5));
      }

      // Dual-cascade shadow visibility: tests BOTH broad mountain terrain occlusion (+/-1.75 km)
      // AND near canopy/local ridge shadow map so god rays NEVER pass through solid mountains!
      float sampleShadowVisibility(vec3 relWorldPos) {
        bool covered = false;

        // 1) Broad mountain terrain shadow check first (solid mountain blocks all sunlight!)
        vec4 msc = uMountainShadowMatrix * vec4(relWorldPos, 1.0);
        vec3 mp = (msc.xyz / msc.w) * 0.5 + 0.5;
        if (mp.x > 0.005 && mp.x < 0.995 && mp.y > 0.005 && mp.y < 0.995 && mp.z > 0.0 && mp.z < 1.0) {
          covered = true;
          float mDepth = texture(uMountainShadowMap, mp.xy).r;
          if (mp.z - 0.00055 > mDepth) {
            return 0.0;
          }
        }

        // 2) High-resolution near canopy & local ridge shadow check (carves fine crepuscular shafts!)
        vec4 sc = uSunShadowMatrix * vec4(relWorldPos, 1.0);
        vec3 p = (sc.xyz / sc.w) * 0.5 + 0.5;
        if (p.x > 0.008 && p.x < 0.992 && p.y > 0.008 && p.y < 0.992 && p.z > 0.0 && p.z < 1.0) {
          covered = true;
          float depth = texture(uSunShadowMap, p.xy).r;
          if (p.z - 0.0016 > depth) {
            return 0.0;
          }
        }

        return covered ? 1.0 : 0.0;
      }

      void main() {
        float rawDepth = texture(tFinalDepth, vUv).r;

        vec4 ndc = vec4(vUv * 2.0 - 1.0, rawDepth * 2.0 - 1.0, 1.0);
        vec4 viewPos = uInvProjection * ndc;
        viewPos /= viewPos.w;
        vec4 worldPos = uInvView * viewPos;

        vec3 rayVec = worldPos.xyz - uCameraPos;
        float surfaceDist = length(rayVec);
        vec3 rayDir = rayVec / max(surfaceDist, 0.0001);

        float maxRayDist = 680.0;
        float marchDist = min(surfaceDist, maxRayDist);
        if (marchDist < 1.0) {
          fragColor = vec4(0.0, 0.0, 0.0, 1.0);
          return;
        }

        int steps = clamp(uSteps, 12, 32);
        float stepLen = marchDist / float(steps);
        float jitter = ign(gl_FragCoord.xy + vec2(uJitterSeed * 17.0, uJitterSeed * 31.0));

        float cosTheta = dot(rayDir, uSunDir);
        float phase = hgPhase(cosTheta, 0.76) * 0.84 + hgPhase(cosTheta, 0.24) * 0.16;
        float sunAlignBoost = 0.22 + 1.15 * pow(max(cosTheta, 0.0), 3.6);

        vec3 accumLight = vec3(0.0);
        float transmittance = 1.0;
        float sigmaT = 0.0018;

        for (int i = 0; i < 32; i++) {
          if (i >= steps) break;
          float t = (float(i) + jitter) * stepLen;
          vec3 samplePos = uCameraPos + rayDir * t;

          // Keep immediate foreground leaves crisp while allowing rich shafts across valley & mountain gaps
          float nearRamp = smoothstep(14.0, 68.0, t);

          float altAboveRiver = max(0.0, samplePos.y - uRiverRefY);
          float heightFog = exp(-altAboveRiver * 0.022) + 0.22 * exp(-altAboveRiver * 0.0062);
          vec2 mistCoord = (samplePos.xz + uWorldOrigin.xz) * 0.0095 + vec2(uTime * 0.008, -uTime * 0.005);
          float mistPatch = 0.38 + 1.05 * pnoise(mistCoord, vec2(256.0, 256.0));
          float density = (0.10 + 1.18 * heightFog * mistPatch);

          float vis = sampleShadowVisibility(samplePos);

          float ext = exp(-density * sigmaT * stepLen);
          float scatter = (1.0 - ext);

          vec3 sunlitCol = uSunColor * vec3(1.18, 0.96, 0.66) * phase * sunAlignBoost * 1.25 * nearRamp;
          vec3 ambientMist = vec3(0.14, 0.25, 0.38) * 0.02 * nearRamp;
          vec3 inScatter = mix(ambientMist, sunlitCol, vis);

          accumLight += transmittance * inScatter * scatter;
          transmittance *= ext;
          if (transmittance < 0.08) break;
        }

        float isSky = step(0.99995, rawDepth);
        accumLight = min(accumLight, vec3(0.55, 0.45, 0.29)) * mix(1.0, 0.76, isSky);

        fragColor = vec4(accumLight, transmittance);
      }
    `,
  });
}

const GLSL_DOF_COMMON = /* glsl */ `
const float DOF_MIN_FOCUS = ${DOF_MIN_FOCUS_DIST.toFixed(1)};
const float DOF_MAX_FOCUS = ${DOF_MAX_FOCUS_DIST.toFixed(1)};

float dofLinearizeDepth(float d, float zNear, float zFar) {
  float zNdc = d * 2.0 - 1.0;
  return (2.0 * zNear * zFar) / max(0.0001, zFar + zNear - zNdc * (zFar - zNear));
}

vec2 encodeFocus16(float focusDist) {
  float safeF = clamp(focusDist, DOF_MIN_FOCUS, DOF_MAX_FOCUS);
  float u = clamp(log(safeF / DOF_MIN_FOCUS) / log(DOF_MAX_FOCUS / DOF_MIN_FOCUS), 0.0, 1.0);
  float scaled = u * 65535.0;
  float hi = floor(scaled / 256.0);
  float lo = floor(scaled - hi * 256.0);
  return vec2(hi, lo) / 255.0;
}

float decodeFocus16(vec2 rg) {
  float hi = floor(rg.r * 255.0 + 0.5);
  float lo = floor(rg.g * 255.0 + 0.5);
  float u = clamp((hi * 256.0 + lo) / 65535.0, 0.0, 1.0);
  return DOF_MIN_FOCUS * exp(u * log(DOF_MAX_FOCUS / DOF_MIN_FOCUS));
}

float dofIgn(vec2 pixelPos) {
  vec3 magic = vec3(0.06711056, 0.00583715, 52.9829189);
  return fract(magic.z * fract(dot(pixelPos, magic.xy)));
}

// Signed Circle of Confusion in [-1.0, +1.0]: negative = foreground, positive = background
float computeSignedCoC(float linearZ, float focusDist, float intensity) {
  float safeZ = clamp(linearZ, 0.8, DOF_MAX_FOCUS);
  float safeFocus = clamp(focusDist, DOF_MIN_FOCUS, DOF_MAX_FOCUS);
  float safeIntensity = clamp(intensity, 0.1, 3.0);
  float logRatio = log(safeZ / safeFocus);
  float proximityGain = mix(0.55, 1.50, exp(-safeFocus / 170.0));
  float deadzone = 0.14 / max(0.45, sqrt(safeIntensity));
  float excess = max(0.0, abs(logRatio) - deadzone);
  float mag = clamp((excess * proximityGain * safeIntensity) / 1.05, 0.0, 1.0);
  float smoothMag = mag * mag * (3.0 - 2.0 * mag);
  mag = mix(mag, smoothMag, 0.40);
  return logRatio < 0.0 ? -mag : mag;
}
`;

/**
 * 5B. 1x1 GPU Center-Nearest Autofocus Pass (Zero CPU readPixels stalls)
 * Samples a 25-point aspect-corrected circular AF zone at screen center and
 * smoothly racks focus distance in log-depth space onto the nearest center object.
 */
export function createAutoFocusMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    depthTest: false,
    depthWrite: false,
    uniforms: {
      tFinalDepth: { value: null },
      tPrevFocus: { value: null },
      uAspect: { value: 16 / 9 },
      uCameraNear: { value: 0.8 },
      uCameraFar: { value: 8500.0 },
      uDt: { value: 0.016 },
      uResetFocus: { value: 1.0 },
    },
    vertexShader: /* glsl */ `
      out vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = vec4(position.xy, 0.0, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;

      uniform sampler2D tFinalDepth;
      uniform sampler2D tPrevFocus;
      uniform float uAspect;
      uniform float uCameraNear;
      uniform float uCameraFar;
      uniform float uDt;
      uniform float uResetFocus;

      in vec2 vUv;
      out vec4 fragColor;

      ${GLSL_DOF_COMMON}

      void sampleAfPoint(vec2 offset, inout float nearest1, inout float nearest2, inout int hitCount) {
        vec2 uv = clamp(vec2(0.5) + vec2(offset.x / max(uAspect, 0.5), offset.y), vec2(0.01), vec2(0.99));
        float rawD = texture(tFinalDepth, uv).r;
        if (rawD >= 0.99992) return;
        float z = clamp(dofLinearizeDepth(rawD, uCameraNear, uCameraFar), DOF_MIN_FOCUS, DOF_MAX_FOCUS);
        hitCount++;
        if (z < nearest1) {
          nearest2 = nearest1;
          nearest1 = z;
        } else if (z < nearest2) {
          nearest2 = z;
        }
      }

      void main() {
        float nearest1 = DOF_MAX_FOCUS;
        float nearest2 = DOF_MAX_FOCUS;
        int hitCount = 0;

        // Exact center tap
        sampleAfPoint(vec2(0.0, 0.0), nearest1, nearest2, hitCount);

        // 3 concentric rings (24 taps) inside central ~20% diameter circular AF zone
        for (int i = 0; i < 8; i++) {
          float a0 = float(i) * 0.78539816; // PI/4
          float a1 = a0 + 0.39269908;       // rotated PI/8 for interleaved coverage
          sampleAfPoint(vec2(cos(a0), sin(a0)) * 0.036, nearest1, nearest2, hitCount);
          sampleAfPoint(vec2(cos(a1), sin(a1)) * 0.068, nearest1, nearest2, hitCount);
          sampleAfPoint(vec2(cos(a0), sin(a0)) * 0.100, nearest1, nearest2, hitCount);
        }

        // Lock onto 2nd-nearest hit when >= 2 solid hits exist (ignores stray 1-px twigs),
        // falling back to nearest1 or infinity focus when viewing pure open sky.
        float targetFocus = (hitCount >= 2) ? nearest2 : ((hitCount == 1) ? nearest1 : DOF_MAX_FOCUS);

        vec4 prevTex = texture(tPrevFocus, vec2(0.5));
        float focusDist = targetFocus;
        if (uResetFocus < 0.5 && prevTex.b > 0.5) {
          float prevFocus = decodeFocus16(prevTex.rg);
          float rackSpeed = (targetFocus < prevFocus) ? 8.5 : 5.0;
          float alpha = 1.0 - exp(-rackSpeed * clamp(uDt, 0.001, 0.25));
          focusDist = exp(mix(log(prevFocus), log(targetFocus), alpha));
        }

        fragColor = vec4(encodeFocus16(focusDist), 1.0, 1.0);
      }
    `,
  });
}

/**
 * 5C. Half-Resolution Depth-Aware Vogel-Disk Bokeh Pass
 * Produces smooth circular bokeh in linear HDR space with depth-weighted
 * anti-halo masking (sharp foreground never bleeds onto blurred background,
 * while blurred foreground softly bleeds over sharp midground).
 */
export function createDofMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    depthTest: false,
    depthWrite: false,
    uniforms: {
      tSceneColor: { value: null },
      tFinalDepth: { value: null },
      tFocus: { value: null },
      uDofResolution: { value: new THREE.Vector2(640, 360) },
      uCameraNear: { value: 0.8 },
      uCameraFar: { value: 8500.0 },
      uDofIntensity: { value: DEFAULT_DOF_INTENSITY },
      uSampleCount: { value: 24 },
    },
    vertexShader: /* glsl */ `
      out vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = vec4(position.xy, 0.0, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;

      uniform sampler2D tSceneColor;
      uniform sampler2D tFinalDepth;
      uniform sampler2D tFocus;
      uniform vec2 uDofResolution;
      uniform float uCameraNear;
      uniform float uCameraFar;
      uniform float uDofIntensity;
      uniform int uSampleCount;

      in vec2 vUv;
      out vec4 fragColor;

      ${GLSL_DOF_COMMON}

      void main() {
        float focusDist = decodeFocus16(texture(tFocus, vec2(0.5)).rg);
        float centerRawD = texture(tFinalDepth, vUv).r;
        float centerZ = dofLinearizeDepth(centerRawD, uCameraNear, uCameraFar);
        float centerCoc = computeSignedCoC(centerZ, focusDist, uDofIntensity);
        float cAbsCoc = abs(centerCoc);

        vec2 invRes = 1.0 / max(uDofResolution, vec2(1.0));
        float resScale = clamp(uDofResolution.y / 450.0, 0.65, 2.2);
        float maxBlurPx = clamp(2.2 + uDofIntensity * 3.8, 2.2, 13.5) * resScale;
        vec2 maxRadiusUv = maxBlurPx * invRes;

        // 4-tap cross check to detect nearby out-of-focus foreground objects that should bleed over edges
        vec2 probeOff = maxRadiusUv * 0.55;
        float minNeighborZ = centerZ;
        minNeighborZ = min(minNeighborZ, dofLinearizeDepth(texture(tFinalDepth, clamp(vUv + vec2(probeOff.x, 0.0), vec2(0.002), vec2(0.998))).r, uCameraNear, uCameraFar));
        minNeighborZ = min(minNeighborZ, dofLinearizeDepth(texture(tFinalDepth, clamp(vUv - vec2(probeOff.x, 0.0), vec2(0.002), vec2(0.998))).r, uCameraNear, uCameraFar));
        minNeighborZ = min(minNeighborZ, dofLinearizeDepth(texture(tFinalDepth, clamp(vUv + vec2(0.0, probeOff.y), vec2(0.002), vec2(0.998))).r, uCameraNear, uCameraFar));
        minNeighborZ = min(minNeighborZ, dofLinearizeDepth(texture(tFinalDepth, clamp(vUv - vec2(0.0, probeOff.y), vec2(0.002), vec2(0.998))).r, uCameraNear, uCameraFar));
        float nearFgCoc = max(0.0, -computeSignedCoC(minNeighborZ, focusDist, uDofIntensity));

        float gatherCoc = max(cAbsCoc, nearFgCoc);
        vec3 centerCol = texture(tSceneColor, vUv).rgb;
        if (gatherCoc < 0.025) {
          fragColor = vec4(centerCol, 0.0);
          return;
        }

        vec2 radiusUv = maxRadiusUv * gatherCoc;
        int tapCount = clamp(uSampleCount, 16, 28);
        float invCount = 1.0 / float(tapCount);

        float baseWeight = max(0.06, (1.0 - gatherCoc * 0.72) * 0.35);
        vec3 colorSum = centerCol * baseWeight;
        float weightSum = baseWeight;
        float fgWeightSum = (centerCoc < -0.05) ? baseWeight : 0.0;

        const float GOLDEN_ANGLE = 2.39996323;
        // Per-pixel IGN rotation eliminates concentric silhouette ringing; smoothed by 4-tap tent in composite
        float angleJitter = dofIgn(gl_FragCoord.xy) * 6.2831853;
        float depthMargin = max(0.45, centerZ * 0.035);

        for (int i = 0; i < 28; i++) {
          if (i >= tapCount) break;
          float fi = float(i);
          float rNorm = sqrt((fi + 0.5) * invCount);
          float angle = fi * GOLDEN_ANGLE + angleJitter;
          vec2 off = vec2(cos(angle), sin(angle)) * (rNorm * radiusUv);
          vec2 suv = clamp(vUv + off, vec2(0.002), vec2(0.998));

          float sZ = dofLinearizeDepth(texture(tFinalDepth, suv).r, uCameraNear, uCameraFar);
          float sCoc = computeSignedCoC(sZ, focusDist, uDofIntensity);
          float sAbsCoc = abs(sCoc);

          float w = 0.0;
          float isFgOut = 0.0;
          if (sZ < centerZ - depthMargin) {
            // Closer sample: only bleeds across if it is itself defocused wide enough to reach this pixel
            float reach = smoothstep(rNorm * 0.68, rNorm * 1.02 + 0.08, sAbsCoc);
            w = sAbsCoc * reach;
            if (sCoc < -0.05) {
              isFgOut = w;
            }
          } else {
            // Same-plane or farther sample: gated by center's own CoC so sharp foreground never leaks background blur
            float bgReach = smoothstep(rNorm * 0.68, rNorm * 1.02 + 0.08, cAbsCoc);
            w = min(sAbsCoc, cAbsCoc) * bgReach;
          }

          if (w > 0.0001) {
            vec3 sCol = texture(tSceneColor, suv).rgb;
            float lum = dot(sCol, vec3(0.2126, 0.7152, 0.0722));
            float bokehLift = 1.0 + smoothstep(0.85, 2.2, lum) * 0.45 * sAbsCoc;
            float wb = w * bokehLift;
            colorSum += sCol * wb;
            weightSum += wb;
            fgWeightSum += isFgOut * bokehLift;
          }
        }

        vec3 blurred = colorSum / max(weightSum, 0.0001);
        float fgBleed = clamp(fgWeightSum / max(weightSum, 0.0001), 0.0, 1.0);
        fragColor = vec4(blurred, fgBleed);
      }
    `,
  });
}

/**
 * 6. Bilateral Depth-Aware Upsample + Depth of Field + Bloom + Tone Mode Grading (Crysis | Natural | Raw)
 */
export function createCompositeMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    depthTest: false,
    depthWrite: false,
    uniforms: {
      tSceneColor: { value: null },
      tFinalDepth: { value: null },
      tVolumetric: { value: null },
      tDofBlur: { value: null },
      tFocus: { value: null },
      uResolution: { value: new THREE.Vector2(1280, 720) },
      uVolResolution: { value: new THREE.Vector2(640, 360) },
      uDofResolution: { value: new THREE.Vector2(640, 360) },
      uCameraNear: { value: 0.8 },
      uCameraFar: { value: 8500.0 },
      uExposure: { value: 0.94 },
      uToneMode: { value: 0 }, // 0 = Crysis, 1 = Natural, 2 = Raw
      uGodRayIntensity: { value: DEFAULT_GOD_RAY_INTENSITY },
      uDofEnabled: { value: DEFAULT_DOF_ENABLED ? 1.0 : 0.0 },
      uDofIntensity: { value: DEFAULT_DOF_INTENSITY },
    },
    vertexShader: /* glsl */ `
      out vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = vec4(position.xy, 0.0, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;

      uniform sampler2D tSceneColor;
      uniform sampler2D tFinalDepth;
      uniform sampler2D tVolumetric;
      uniform sampler2D tDofBlur;
      uniform sampler2D tFocus;
      uniform vec2 uResolution;
      uniform vec2 uVolResolution;
      uniform vec2 uDofResolution;
      uniform float uCameraNear;
      uniform float uCameraFar;
      uniform float uExposure;
      uniform int uToneMode;
      uniform float uGodRayIntensity;
      uniform float uDofEnabled;
      uniform float uDofIntensity;

      in vec2 vUv;
      out vec4 fragColor;

      ${GLSL_DOF_COMMON}

      float linearizeDepth(float d) {
        return dofLinearizeDepth(d, uCameraNear, uCameraFar);
      }

      vec3 sampleSceneWithDof() {
        vec3 sharpCol = texture(tSceneColor, vUv).rgb;
        if (uDofEnabled < 0.5) return sharpCol;

        float focusDist = decodeFocus16(texture(tFocus, vec2(0.5)).rg);
        float centerZ = linearizeDepth(texture(tFinalDepth, vUv).r);
        float centerCoc = computeSignedCoC(centerZ, focusDist, uDofIntensity);

        // 4-tap half-texel tent filter over the IGN-jittered bokeh buffer -> silky zero-ringing cinema bokeh
        vec2 dofPx = 0.75 / max(uDofResolution, vec2(1.0));
        vec4 dofTap =
          0.25 * texture(tDofBlur, clamp(vUv + vec2(-dofPx.x, -dofPx.y), vec2(0.002), vec2(0.998))) +
          0.25 * texture(tDofBlur, clamp(vUv + vec2( dofPx.x, -dofPx.y), vec2(0.002), vec2(0.998))) +
          0.25 * texture(tDofBlur, clamp(vUv + vec2(-dofPx.x,  dofPx.y), vec2(0.002), vec2(0.998))) +
          0.25 * texture(tDofBlur, clamp(vUv + vec2( dofPx.x,  dofPx.y), vec2(0.002), vec2(0.998)));

        float selfBlur = smoothstep(0.03, 0.30, abs(centerCoc));
        float fgBleed = smoothstep(0.05, 0.42, dofTap.a);
        float mixFactor = clamp(max(selfBlur, fgBleed), 0.0, 1.0);
        return mix(sharpCol, dofTap.rgb, mixFactor);
      }

      vec3 acesFilmic(vec3 x) {
        const float a = 2.51;
        const float b = 0.03;
        const float c = 2.43;
        const float d = 0.59;
        const float e = 0.14;
        return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
      }

      // True-to-life neutral highlight compression preserving accurate daylight hues & un-crushed midtones
      vec3 neutralTonemap(vec3 color) {
        const float startCompression = 0.76;
        const float d = 1.0 - startCompression;
        float x = min(color.r, min(color.g, color.b));
        float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
        color -= offset;
        float peak = max(color.r, max(color.g, color.b));
        if (peak < startCompression) return clamp(color, 0.0, 1.0);
        float newPeak = 1.0 - d * d / (peak + d - startCompression);
        color *= newPeak / peak;
        float g = 1.0 - 1.0 / (0.15 * (peak - newPeak) + 1.0);
        return clamp(mix(color, vec3(newPeak), g), 0.0, 1.0);
      }

      vec4 sampleBilateralVolumetric() {
        float centerZ = linearizeDepth(texture(tFinalDepth, vUv).r);
        vec2 volTexel = 1.0 / max(uVolResolution, vec2(1.0));
        vec4 volAccum = vec4(0.0);
        float weightSum = 0.0;

        for (int dy = -1; dy <= 1; dy++) {
          for (int dx = -1; dx <= 1; dx++) {
            vec2 off = vec2(float(dx), float(dy)) * volTexel;
            vec2 suv = clamp(vUv + off, vec2(0.001), vec2(0.999));
            float sampleZ = linearizeDepth(texture(tFinalDepth, suv).r);
            float depthDiff = abs(sampleZ - centerZ) / max(centerZ * 0.10, 1.2);
            float gaussW = (dx == 0 && dy == 0) ? 0.25 : ((dx == 0 || dy == 0) ? 0.125 : 0.0625);
            float w = gaussW * exp(-depthDiff * depthDiff * 4.5);
            volAccum += texture(tVolumetric, suv) * w;
            weightSum += w;
          }
        }
        return (weightSum > 0.0001) ? (volAccum / weightSum) : texture(tVolumetric, vUv);
      }

      vec3 sampleBloom(float lowThresh, float highThresh) {
        vec2 px = 1.0 / max(uResolution, vec2(1.0));
        vec3 bloom = vec3(0.0);
        vec2 bOff[8];
        bOff[0] = vec2(2.5, 1.5) * px;
        bOff[1] = vec2(-2.5, 1.5) * px;
        bOff[2] = vec2(1.5, -2.5) * px;
        bOff[3] = vec2(-1.5, -2.5) * px;
        bOff[4] = vec2(5.5, 0.0) * px;
        bOff[5] = vec2(-5.5, 0.0) * px;
        bOff[6] = vec2(0.0, 5.5) * px;
        bOff[7] = vec2(0.0, -5.5) * px;
        for (int i = 0; i < 8; i++) {
          vec3 s = texture(tSceneColor, clamp(vUv + bOff[i], vec2(0.001), vec2(0.999))).rgb;
          float lum = dot(s, vec3(0.2126, 0.7152, 0.0722));
          bloom += s * smoothstep(lowThresh, highThresh, lum) * 0.125;
        }
        return bloom;
      }

      void main() {
        vec3 sceneCol = sampleSceneWithDof();

        // Mode 2: RAW — zero color/bloom/volumetric post-processing (explicit DoF toggle still honored)
        if (uToneMode >= 2) {
          vec3 rawSrgb = pow(clamp(sceneCol, 0.0, 1.0), vec3(1.0 / 2.2));
          fragColor = vec4(rawSrgb, 1.0);
          return;
        }

        vec4 vol = sampleBilateralVolumetric();
        float rayScale = clamp(uGodRayIntensity, 0.2, 5.0);
        float rayTransMix = min(rayScale, 1.8);

        // Mode 1: NATURAL — realistic daylight with visible sunlit god-ray shafts, delicate highlight roll-off & true greens
        if (uToneMode == 1) {
          vec3 color = sceneCol * mix(1.0, vol.a, 0.28 * rayTransMix) + vol.rgb * (0.85 * rayScale);
          vec3 bloom = sampleBloom(1.20, 2.35);
          color += bloom * 0.08;

          color *= 1.02;
          color = neutralTonemap(color);

          // Gentle natural color fidelity (zero artificial split-toning or heavy contrast crush)
          float luma = dot(color, vec3(0.2126, 0.7152, 0.0722));
          color = mix(vec3(luma), color, 1.03);
          color = pow(max(color, vec3(0.0)), vec3(1.0 / 2.2));
          fragColor = vec4(color, 1.0);
          return;
        }

        // Mode 0: CRYSIS (default) — balanced cinematic shafts, silky bloom, and softened filmic contrast
        vec3 color = sceneCol * mix(1.0, vol.a, 0.30 * rayTransMix) + vol.rgb * (1.12 * rayScale);
        vec3 bloom = sampleBloom(1.02, 2.08);
        color += bloom * 0.22;

        color *= uExposure * 1.07;
        vec3 acesCol = acesFilmic(color);
        vec3 neutCol = neutralTonemap(color);
        color = mix(neutCol, acesCol, 0.46);

        // Balanced Crysis filmic palette: softer shadow floor, gentle cool shadows & warm sunlit highlights
        float luma = dot(color, vec3(0.2126, 0.7152, 0.0722));
        color = mix(vec3(luma), color, 0.94);
        color = mix(color, color * vec3(0.97, 0.99, 1.03), (1.0 - luma) * 0.12);
        color = mix(color, color * vec3(1.03, 1.01, 0.96), smoothstep(0.50, 1.0, luma) * 0.14);

        vec2 vigUv = vUv * 2.0 - 1.0;
        float vig = 1.0 - dot(vigUv, vigUv) * 0.04;
        color *= clamp(vig, 0.90, 1.0);

        color = pow(max(color, vec3(0.0)), vec3(1.0 / 2.2));
        fragColor = vec4(color, 1.0);
      }
    `,
  });
}
