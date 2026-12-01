/**
 * Lakeside Maiden NPC Runtime System (4x Heroic Realistic Edition):
 * - Instantiates the studio-grade sculpted East Asian historical maiden (`lakesideNpcGeometry.ts`
 *   + `lakesideNpcTextures.ts`) at 4x scale (`NPC_WORLD_SCALE = 4.48`, ~7.7m tall) so she stands
 *   majestically along Side Lake 0's open mossy-grass shore.
 * - Custom GLSL3 PBR character shaders synchronized to RIVERWILD's HDR sun/sky lighting,
 *   screen-space derivative bump mapping (silk weave, embroidery relief, hair grooves),
 *   porcelain skin wrap SSS, glossy wet 3D eyeball cornea reflection, Kajiya-Kay dual-lobe
 *   anisotropic hair highlights, burnished 24K gold / nephrite jade / nacre pearl reflections,
 *   translucent sheer chiffon overskirt & veils, vertex cloth wind, aerial perspective,
 *   and Pass 1A directional sun shadows.
 */

import * as THREE from 'three';
import type { SharedLightingUniforms } from './shaders';
import {
  createLakesideNpcGeometries,
  type LakesideNpcGeometries,
} from '../world/lakesideNpcGeometry';
import {
  createLakesideNpcTextures,
  type LakesideNpcTextures,
} from '../world/lakesideNpcTextures';
import {
  computeLakesideNpcPlacement,
  NPC_WORLD_SCALE,
  type LakesideNpcPlacement,
} from '../world/lakesideNpcPlacement';

const GLSL_NPC_WIND = /* glsl */ `
vec3 computeNpcWindOffset(vec3 pos, float windWeight, float time) {
  if (windWeight <= 0.001) return vec3(0.0);
  float phase1 = time * 1.95 + pos.y * 5.0 + pos.x * 3.2;
  float phase2 = time * 3.40 - pos.y * 7.6 + pos.z * 4.4;
  float swayX = (sin(phase1) * 0.026 + sin(phase2) * 0.010) * windWeight;
  float swayZ = (cos(phase1 * 0.85 + 0.7) * 0.030 + sin(phase2 * 0.75) * 0.011) * windWeight;
  // Gentle prevailing lakeside breeze drifting rearward/sideways
  float gust = (0.52 + 0.48 * sin(time * 0.68 + pos.y * 1.3)) * windWeight;
  return vec3(swayX + gust * 0.020, sin(phase1 * 1.15) * 0.007 * windWeight, swayZ - gust * 0.030);
}
`;

const GLSL_NPC_SHADE_HEADER = /* glsl */ `
uniform sampler2D uMap;
uniform float uMaterialType; // 0=skin, 1=silk/brocade, 2=hair, 3=gold/jade/pearl, 4=eyeball cornea, 5=sheer chiffon
uniform float uAlphaCutout;  // > 0.0 enables crisp alpha discard (eyelid apertures & feathered hair wisps)
uniform float uBumpStrength;
uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform vec3 uSkyColor;
uniform vec3 uGroundFillColor;
uniform sampler2D uMountainShadowMap;
uniform mat4 uMountainShadowMatrix;
uniform float uMountainShadowMapSize;
uniform float uHorizonFadeStart;
uniform float uHorizonFadeEnd;

vec3 evalNpcSky(vec3 dir, vec3 sunDir) {
  vec3 d = normalize(dir);
  float elev = clamp(d.y, -0.15, 1.0);
  float horizonT = pow(1.0 - max(elev, 0.0), 3.2);
  vec3 zenithCol = vec3(0.09, 0.35, 0.78);
  vec3 midSkyCol = vec3(0.24, 0.56, 0.88);
  vec3 horizonCol = vec3(0.58, 0.75, 0.88);
  vec3 col = mix(zenithCol, midSkyCol, smoothstep(0.68, 0.14, max(elev, 0.0)));
  col = mix(col, horizonCol, horizonT);
  float sunCos = max(dot(d, sunDir), 0.0);
  col += vec3(1.04, 0.95, 0.80) * pow(sunCos, 7.0) * (0.12 + 0.15 * horizonT) * 0.35;
  return col;
}

float sampleNpcMountainShadow(vec3 relWorldPos, vec3 worldNormal, vec3 sunDir) {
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
  float s = 0.0;
  s += (sc.z - bias <= texture(uMountainShadowMap, sc.xy + vec2(-0.5, -0.5) * texel).r) ? 1.0 : 0.0;
  s += (sc.z - bias <= texture(uMountainShadowMap, sc.xy + vec2( 0.5, -0.5) * texel).r) ? 1.0 : 0.0;
  s += (sc.z - bias <= texture(uMountainShadowMap, sc.xy + vec2(-0.5,  0.5) * texel).r) ? 1.0 : 0.0;
  s += (sc.z - bias <= texture(uMountainShadowMap, sc.xy + vec2( 0.5,  0.5) * texel).r) ? 1.0 : 0.0;
  return s * 0.25;
}

// Stable, alias-free screen-space derivative bump mapping (normalized by world-space pixel footprint!)
vec3 perturbNpcNormal(vec3 N, vec3 pos, float heightVal, float strength) {
  if (strength <= 0.0001) return N;
  vec3 dp1 = dFdx(pos);
  vec3 dp2 = dFdy(pos);
  float dh1 = dFdx(heightVal);
  float dh2 = dFdy(heightVal);
  vec3 r1 = cross(dp2, N);
  vec3 r2 = cross(N, dp1);
  float det = dot(dp1, r1);
  float absDet = abs(det);
  if (absDet < 1e-8) return N;
  // Normalize gradient by surface metric so bump strength is 100% distance-independent & artifact-free!
  vec3 surfGrad = (sign(det) / max(absDet, 1e-6)) * (dh1 * r1 + dh2 * r2);
  float gradLen = length(surfGrad);
  if (gradLen > 3.0) surfGrad *= (3.0 / gradLen);
  return normalize(N - surfGrad * strength);
}
`;

interface NpcMatOptions {
  doubleSided?: boolean;
  alphaCutout?: number;
  bumpStrength?: number;
  transparent?: boolean;
}

function createNpcMaterial(
  shared: SharedLightingUniforms,
  map: THREE.Texture,
  materialType: 0 | 1 | 2 | 3 | 4 | 5,
  opts: NpcMatOptions = {},
): THREE.ShaderMaterial {
  const isTransparent = Boolean(opts.transparent);
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    side: opts.doubleSided ? THREE.DoubleSide : THREE.FrontSide,
    transparent: isTransparent,
    depthWrite: !isTransparent,
    uniforms: {
      uTime: shared.uTime,
      uMap: { value: map },
      uMaterialType: { value: materialType },
      uAlphaCutout: { value: opts.alphaCutout ?? 0.0 },
      uBumpStrength: { value: opts.bumpStrength ?? 0.0 },
      uSunDir: shared.uSunDir,
      uSunColor: shared.uSunColor,
      uSkyColor: shared.uSkyColor,
      uGroundFillColor: shared.uGroundFillColor,
      uMountainShadowMap: shared.uMountainShadowMap,
      uMountainShadowMatrix: shared.uMountainShadowMatrix,
      uMountainShadowMapSize: shared.uMountainShadowMapSize,
      uHorizonFadeStart: shared.uHorizonFadeStart,
      uHorizonFadeEnd: shared.uHorizonFadeEnd,
    },
    vertexShader: /* glsl */ `
      in float aWindWeight;
      uniform float uTime;
      out vec2 vUv;
      out vec3 vNormal;
      out vec3 vRelPos;

      ${GLSL_NPC_WIND}

      void main() {
        vUv = uv;
        vec3 displaced = position + computeNpcWindOffset(position, aWindWeight, uTime);
        vec4 worldPos = modelMatrix * vec4(displaced, 1.0);
        vRelPos = worldPos.xyz;
        vNormal = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;
      in vec2 vUv;
      in vec3 vNormal;
      in vec3 vRelPos;

      ${GLSL_NPC_SHADE_HEADER}

      out vec4 fragColor;

      void main() {
        vec4 texSample = texture(uMap, vUv);
        if (uAlphaCutout > 0.0 && texSample.a < uAlphaCutout) {
          discard;
        }

        vec3 N = normalize(vNormal);
        if (!gl_FrontFacing) N = -N;

        vec3 albedo = texSample.rgb;
        float luma = dot(albedo, vec3(0.299, 0.587, 0.114));

        // Distance-stable micro-relief normal perturbation (smooth embroidery/silk/strand depth without aliasing!)
        N = perturbNpcNormal(N, vRelPos, luma, uBumpStrength);

        vec3 V = normalize(cameraPosition - vRelPos);
        vec3 L = normalize(uSunDir);
        vec3 H = normalize(L + V);
        vec3 R = reflect(-V, N);

        float mShadow = sampleNpcMountainShadow(vRelPos, N, L);
        float shadow = mix(0.45, 1.0, mShadow);

        float NdotL = dot(N, L);
        float NdotV = max(dot(N, V), 0.0);
        float NdotH = max(dot(N, H), 0.0);
        float hemiT = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);

        vec3 envSky = evalNpcSky(R, L);
        vec3 hemiFill = mix(
          uGroundFillColor * 1.42 + vec3(0.08, 0.09, 0.08),
          uSkyColor * 1.18,
          hemiT
        );

        vec3 color = vec3(0.0);
        float outAlpha = 1.0;

        if (uMaterialType < 0.5) {
          // 0: Photorealistic East Asian portrait skin — Separable RGB Subsurface Scattering!
          // Red scatters deeper across shadow terminator while G/B preserve crisp 3D facial sculpting
          // (nose bridge, cheekbones, eyelids, Cupid's bow & V-line jawline never wash out flat!).
          float wrapR = max(0.0, (NdotL + 0.30) / 1.30);
          float wrapG = max(0.0, (NdotL + 0.14) / 1.14);
          float wrapB = max(0.0, (NdotL + 0.05) / 1.05);
          vec3 rgbDiff = vec3(wrapR, wrapG, wrapB);
          float sssTerm = smoothstep(-0.28, 0.18, NdotL) * (1.0 - smoothstep(0.10, 0.58, NdotL));
          vec3 sssGlow = vec3(0.92, 0.30, 0.20) * sssTerm * 0.18 * shadow;
          vec3 direct = uSunColor * (rgbDiff * 0.88 * shadow + sssGlow);
          // Sculpted cool-top / warm-ground ambient fill (kept restrained so 3D nose & cheek shadows read clearly!)
          vec3 ambient = mix(
            uGroundFillColor * 0.92 + vec3(0.10, 0.06, 0.05),
            uSkyColor * 0.88 + vec3(0.04, 0.05, 0.07),
            hemiT
          ) * 0.30;
          // Dual-lobe human skin specular: soft velvety sebum sheen + subtle dewy T-zone sparkle
          float fresSkin = pow(1.0 - NdotV, 3.6);
          float specVelvet = pow(NdotH, 18.0) * 0.050 * max(NdotL + 0.15, 0.0) * shadow;
          float specDew = pow(NdotH, 86.0) * 0.095 * max(NdotL, 0.0) * shadow;
          float rim = fresSkin * 0.14 * (0.28 + 0.72 * max(NdotL, 0.0));
          color = albedo * (direct + ambient)
            + uSunColor * (specVelvet + specDew)
            + mix(uSunColor, envSky, 0.45) * rim * 0.50;
        } else if (uMaterialType < 1.5) {
          // 1: Smooth Woven Mulberry Silk & Raised Brocade Embroidery (silky sheen + backlit scatter)
          float wrap = max(0.0, (NdotL + 0.24) / 1.24);
          float backLight = pow(max(dot(-V, L), 0.0), 3.0) * (0.28 + 0.72 * (1.0 - abs(NdotL))) * 0.20 * shadow;
          float silkSheen = pow(1.0 - NdotV, 2.6) * 0.14;
          float spec = pow(NdotH, 46.0) * 0.11 * max(NdotL, 0.0) * shadow;
          vec3 direct = uSunColor * (wrap * 0.88 * shadow + backLight);
          vec3 ambient = hemiFill * 0.36;
          color = albedo * (direct + ambient)
            + mix(albedo, vec3(0.98, 0.94, 0.88), 0.45) * silkSheen * (0.35 + 0.65 * shadow)
            + uSunColor * spec;
        } else if (uMaterialType < 2.5) {
          // 2: Deep Jet-Black Lustrous Silk Hair — smooth Kajiya-Kay dual-lobe shifted specular ribbons!
          float diff = max(0.0, (NdotL + 0.28) / 1.28);
          vec3 T = normalize(vec3(N.x * 0.25, 1.0, N.z * 0.25));
          vec3 T1 = normalize(T + N * (0.08 * (luma - 0.5)));
          vec3 T2 = normalize(T + N * (-0.14 + 0.08 * (luma - 0.5)));
          float sinTH1 = sqrt(max(0.0, 1.0 - dot(T1, H) * dot(T1, H)));
          float sinTH2 = sqrt(max(0.0, 1.0 - dot(T2, H) * dot(T2, H)));
          float primarySpec = pow(sinTH1, 64.0) * 0.30 * (0.25 + 0.75 * max(NdotL, 0.0)) * shadow;
          float secondarySpec = pow(sinTH2, 22.0) * 0.11 * (0.35 + 0.65 * max(NdotL, 0.0)) * shadow;
          float rim = pow(1.0 - NdotV, 3.2) * 0.18;
          vec3 direct = uSunColor * diff * 0.92 * shadow;
          vec3 ambient = hemiFill * 0.32;
          // Keep raven hair rich jet-black (never washes to noisy gray!)
          vec3 deepHair = albedo * 0.72;
          color = deepHair * (direct + ambient)
            + vec3(0.70, 0.80, 0.94) * (primarySpec + rim * 0.45)
            + vec3(0.52, 0.34, 0.24) * secondarySpec;
        } else if (uMaterialType < 3.5) {
          // 3: Burnished 24K Gold Filigree, Translucent Imperial Jade & Nacre Pearls
          float diff = max(NdotL, 0.0);
          float specSharp = pow(NdotH, 110.0) * 1.05 * shadow;
          float specBroad = pow(NdotH, 24.0) * 0.26 * shadow;
          float fresnel = pow(1.0 - NdotV, 3.0);
          vec3 direct = uSunColor * diff * 0.92 * shadow;
          vec3 ambient = hemiFill * 0.42;
          vec3 envRefl = envSky * (0.18 + 0.32 * fresnel) * mix(vec3(1.0), albedo, 0.55);
          color = albedo * (direct + ambient) + mix(albedo, uSunColor, 0.55) * (specSharp + specBroad) + envRefl;
        } else if (uMaterialType < 4.5) {
          // 4: Glossy Wet 3D Eyeball Cornea (crisp tear-film specular + sky reflection + warm iris caustic!)
          float diff = max(0.0, (NdotL + 0.25) / 1.25);
          float corneaSun = pow(NdotH, 260.0) * 1.85 * shadow;
          float corneaSky = pow(NdotH, 42.0) * 0.16 * shadow;
          float fresnel = pow(1.0 - NdotV, 3.6) * 0.46;
          vec3 direct = uSunColor * diff * 0.84 * shadow;
          vec3 ambient = hemiFill * 0.38;
          color = albedo * (direct + ambient) + uSunColor * (corneaSun + corneaSky) + envSky * fresnel * 0.65;
        } else {
          // 5: Sheer Translucent Silk Chiffon (Sa Quần overskirt, sleeve veils & celestial Pibo ribbon)
          float wrap = max(0.0, (NdotL + 0.32) / 1.32);
          float backLight = pow(max(dot(-V, L), 0.0), 2.4) * 0.38 * shadow;
          float fresnel = pow(1.0 - NdotV, 2.2);
          float spec = pow(NdotH, 52.0) * 0.14 * max(NdotL, 0.0) * shadow;
          vec3 direct = uSunColor * (wrap * 0.85 * shadow + backLight);
          vec3 ambient = hemiFill * 0.40;
          color = albedo * (direct + ambient)
            + mix(albedo, vec3(1.0, 0.96, 0.90), 0.5) * fresnel * 0.22
            + uSunColor * spec;
          // Gossamer center, denser luminous folded edges!
          outAlpha = clamp(texSample.a * (0.58 + 0.42 * fresnel), 0.22, 0.92);
        }

        // Seamless distance aerial perspective matching RIVERWILD terrain & horizon
        float dist = length(vRelPos - cameraPosition);
        float fogDist = max(0.0, dist - 260.0);
        float aerial = clamp(1.0 - exp(-fogDist * 0.00032), 0.0, 0.58);
        vec3 viewDir = normalize(vRelPos - cameraPosition);
        vec3 aerialCol = mix(
          evalNpcSky(vec3(viewDir.x, max(viewDir.y, 0.055), viewDir.z), L),
          vec3(0.26, 0.47, 0.69),
          0.46
        );
        color = mix(color, aerialCol, aerial);

        float hLinear = clamp(
          (dist - uHorizonFadeStart) / max(100.0, uHorizonFadeEnd - uHorizonFadeStart),
          0.0,
          1.0
        );
        color = mix(color, evalNpcSky(viewDir, L), pow(smoothstep(0.0, 1.0, hLinear), 1.35));

        fragColor = vec4(color, outAlpha);
      }
    `,
  });
}

function createNpcShadowMaterial(shared: SharedLightingUniforms): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    side: THREE.DoubleSide,
    uniforms: {
      uTime: shared.uTime,
    },
    vertexShader: /* glsl */ `
      in float aWindWeight;
      uniform float uTime;

      ${GLSL_NPC_WIND}

      void main() {
        vec3 displaced = position + computeNpcWindOffset(position, aWindWeight, uTime);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(displaced, 1.0);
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

function createContactShadowMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    transparent: true,
    depthWrite: false,
    depthTest: true,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
    vertexShader: /* glsl */ `
      out vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;
      in vec2 vUv;
      out vec4 fragColor;
      void main() {
        float d = length(vUv - vec2(0.5)) * 2.0;
        float alpha = smoothstep(1.0, 0.16, d) * 0.46;
        fragColor = vec4(0.03, 0.05, 0.03, alpha);
      }
    `,
  });
}

export class LakesideNpcSystem {
  private parentGroup: THREE.Group;
  private rootGroup: THREE.Group;
  private upperBodyPivot: THREE.Group;
  private headPivot: THREE.Group;
  private fanPivot: THREE.Group;
  private contactShadowMesh: THREE.Mesh;

  private textures: LakesideNpcTextures;
  private geometries: LakesideNpcGeometries;

  private materials: THREE.ShaderMaterial[];
  private shadowMaterial: THREE.ShaderMaterial;
  private contactShadowMaterial: THREE.ShaderMaterial;
  private shadowMeshes: Array<{ mesh: THREE.Mesh; baseMat: THREE.ShaderMaterial }> = [];
  private translucentMeshes: THREE.Mesh[] = [];

  private placement: LakesideNpcPlacement;

  constructor(
    opaqueParent: THREE.Group,
    sharedUniforms: SharedLightingUniforms,
    seedNum: number,
    maxAniso: number,
  ) {
    this.parentGroup = opaqueParent;
    this.placement = computeLakesideNpcPlacement(seedNum);

    this.textures = createLakesideNpcTextures(maxAniso);
    this.geometries = createLakesideNpcGeometries();

    // Physically-inspired material library with refined, smooth micro-bump relief
    const faceMat = createNpcMaterial(sharedUniforms, this.textures.face, 0, {
      doubleSided: false,
      alphaCutout: 0.45,
      bumpStrength: 0.012,
    });
    const eyeMat = createNpcMaterial(sharedUniforms, this.textures.eye, 4, {
      doubleSided: false,
    });
    const skinMat = createNpcMaterial(sharedUniforms, this.textures.skin, 0, {
      doubleSided: false,
      bumpStrength: 0.008,
    });
    const bodiceMat = createNpcMaterial(sharedUniforms, this.textures.bodice, 1, {
      doubleSided: true,
      bumpStrength: 0.035,
    });
    const cloudCollarMat = createNpcMaterial(sharedUniforms, this.textures.cloudCollar, 1, {
      doubleSided: true,
      bumpStrength: 0.045,
    });
    const collarMat = createNpcMaterial(sharedUniforms, this.textures.collar, 1, {
      doubleSided: true,
      bumpStrength: 0.042,
    });
    const skirtMat = createNpcMaterial(sharedUniforms, this.textures.skirt, 1, {
      doubleSided: true,
      bumpStrength: 0.032,
    });
    const chiffonMat = createNpcMaterial(sharedUniforms, this.textures.chiffon, 5, {
      doubleSided: true,
      transparent: true,
      bumpStrength: 0.018,
    });
    const sashMat = createNpcMaterial(sharedUniforms, this.textures.sash, 1, {
      doubleSided: true,
      bumpStrength: 0.052,
    });
    const ribbonMat = createNpcMaterial(sharedUniforms, this.textures.ribbon, 5, {
      doubleSided: true,
      transparent: true,
      bumpStrength: 0.015,
    });
    const hairMat = createNpcMaterial(sharedUniforms, this.textures.hair, 2, {
      doubleSided: true,
      bumpStrength: 0.038,
    });
    const hairWispsMat = createNpcMaterial(sharedUniforms, this.textures.hairWisps, 2, {
      doubleSided: true,
      alphaCutout: 0.28,
      bumpStrength: 0.025,
    });
    const fanMat = createNpcMaterial(sharedUniforms, this.textures.fan, 1, {
      doubleSided: true,
      bumpStrength: 0.015,
    });
    const goldMat = createNpcMaterial(sharedUniforms, this.textures.gold, 3, {
      doubleSided: false,
      bumpStrength: 0.032,
    });
    const jadeMat = createNpcMaterial(sharedUniforms, this.textures.jade, 3, {
      doubleSided: false,
      bumpStrength: 0.014,
    });
    const pearlMat = createNpcMaterial(sharedUniforms, this.textures.pearl, 3, {
      doubleSided: false,
      bumpStrength: 0.005,
    });

    this.materials = [
      faceMat,
      eyeMat,
      skinMat,
      bodiceMat,
      cloudCollarMat,
      collarMat,
      skirtMat,
      chiffonMat,
      sashMat,
      ribbonMat,
      hairMat,
      hairWispsMat,
      fanMat,
      goldMat,
      jadeMat,
      pearlMat,
    ];
    this.shadowMaterial = createNpcShadowMaterial(sharedUniforms);
    this.contactShadowMaterial = createContactShadowMaterial();

    this.rootGroup = new THREE.Group();
    this.rootGroup.name = 'LakesideMaidenNPC';
    this.rootGroup.scale.setScalar(NPC_WORLD_SCALE);

    const addPart = (
      parent: THREE.Object3D,
      geo: THREE.BufferGeometry,
      mat: THREE.ShaderMaterial,
      castShadow = true,
      isTranslucent = false,
    ): THREE.Mesh => {
      const m = new THREE.Mesh(geo, mat);
      m.frustumCulled = false;
      if (isTranslucent) {
        m.renderOrder = 4;
        this.translucentMeshes.push(m);
      }
      parent.add(m);
      if (castShadow && !isTranslucent) {
        this.shadowMeshes.push({ mesh: m, baseMat: mat });
      }
      return m;
    };

    // Ground contact shadow + 96-segment knife-pleated watercolor silk skirt + translucent sheer overskirt + slippers
    this.contactShadowMesh = new THREE.Mesh(
      this.geometries.contactShadow,
      this.contactShadowMaterial,
    );
    this.contactShadowMesh.frustumCulled = false;
    this.contactShadowMesh.renderOrder = 2;
    this.rootGroup.add(this.contactShadowMesh);

    addPart(this.rootGroup, this.geometries.skirt, skirtMat);
    addPart(this.rootGroup, this.geometries.skirtOverlay, chiffonMat, false, true);
    addPart(this.rootGroup, this.geometries.slippers, sashMat);

    // Upper body pivot anchored at waist (y = 1.12) for subtle organic breathing sway
    this.upperBodyPivot = new THREE.Group();
    this.upperBodyPivot.position.set(0, 1.12, 0);
    this.rootGroup.add(this.upperBodyPivot);

    // Offset torso & gravity-draped limbs into upperBodyPivot space (-1.12 on Y)
    const torsoContainer = new THREE.Group();
    torsoContainer.position.set(0, -1.12, 0);
    this.upperBodyPivot.add(torsoContainer);

    // Seamless neck/collarbones, sculpted bodice, 8-petal Vân Kiên cloud collar & Giao Lĩnh cross-collar
    addPart(torsoContainer, this.geometries.upperTorsoSkin, skinMat);
    addPart(torsoContainer, this.geometries.bodice, bodiceMat);
    addPart(torsoContainer, this.geometries.cloudCollar, cloudCollarMat);
    addPart(torsoContainer, this.geometries.cloudCollarTrim, goldMat);
    addPart(torsoContainer, this.geometries.cloudCollarPearls, pearlMat, false);
    addPart(torsoContainer, this.geometries.cloudCollarTassels, sashMat, false);
    addPart(torsoContainer, this.geometries.innerCollar, collarMat);

    // High-waist brocade corset, sculpted 3D gold cloud clasp, silk bow, ribbon tails & carved jade Ngọc Bội
    addPart(torsoContainer, this.geometries.waistSash, sashMat);
    addPart(torsoContainer, this.geometries.waistBuckle, goldMat);
    addPart(torsoContainer, this.geometries.sashBow, sashMat);
    addPart(torsoContainer, this.geometries.sashTails, sashMat);
    addPart(torsoContainer, this.geometries.jadePendantJade, jadeMat, false);
    addPart(torsoContainer, this.geometries.jadePendantGold, goldMat, false);
    addPart(torsoContainer, this.geometries.jadePendantTassel, sashMat, false);

    // Continuous curved arms, jade wrist bangles, 5-finger articulated hands & gravity-draped wide sleeves!
    addPart(torsoContainer, this.geometries.armLeft, skinMat);
    addPart(torsoContainer, this.geometries.handLeft, skinMat);
    addPart(torsoContainer, this.geometries.bangleLeft, jadeMat, false);
    addPart(torsoContainer, this.geometries.sleeveLeft, bodiceMat);
    addPart(torsoContainer, this.geometries.sleeveVeilLeft, chiffonMat, false, true);

    addPart(torsoContainer, this.geometries.armRight, skinMat);
    addPart(torsoContainer, this.geometries.handRight, skinMat);
    addPart(torsoContainer, this.geometries.bangleRight, jadeMat, false);
    addPart(torsoContainer, this.geometries.sleeveRight, bodiceMat);
    addPart(torsoContainer, this.geometries.sleeveVeilRight, chiffonMat, false, true);

    // Floating translucent celestial Pibo silk ribbon
    addPart(torsoContainer, this.geometries.celestialRibbon, ribbonMat, false, true);

    // Painted Gongbi round silk fan held gracefully at her right side (leaving Giao Lĩnh & face 100% unobstructed!)
    this.fanPivot = new THREE.Group();
    this.fanPivot.position.set(0.245, 1.055, 0.248);
    this.fanPivot.rotation.set(0.10, 0.46, -0.42);
    torsoContainer.add(this.fanPivot);
    addPart(this.fanPivot, this.geometries.fanDisc, fanMat);
    addPart(this.fanPivot, this.geometries.fanRimAndHandle, goldMat);
    addPart(this.fanPivot, this.geometries.fanBeads, jadeMat, false);
    addPart(this.fanPivot, this.geometries.fanTassel, sashMat);

    // Head pivot anchored naturally at top of neck (y = 1.552 in character local space -> 0.432 above waist)
    this.headPivot = new THREE.Group();
    this.headPivot.position.set(0, 0.432, 0.006);
    this.upperBodyPivot.add(this.headPivot);

    addPart(this.headPivot, this.geometries.head, faceMat);
    addPart(this.headPivot, this.geometries.eyeLeft, eyeMat, false);
    addPart(this.headPivot, this.geometries.eyeRight, eyeMat, false);
    addPart(this.headPivot, this.geometries.eyelashesLeft, hairMat, false);
    addPart(this.headPivot, this.geometries.eyelashesRight, hairMat, false);
    addPart(this.headPivot, this.geometries.earLeft, skinMat);
    addPart(this.headPivot, this.geometries.earRight, skinMat);
    addPart(this.headPivot, this.geometries.earringGold, goldMat, false);
    addPart(this.headPivot, this.geometries.earringPearl, pearlMat, false);
    addPart(this.headPivot, this.geometries.earringJade, jadeMat, false);

    // Multi-layered lush silk hairstyle + golden phoenix tiara + dual carved jade lotus hairpins + Buyao drops
    addPart(this.headPivot, this.geometries.hairBase, hairMat);
    addPart(this.headPivot, this.geometries.hairForeheadWisps, hairMat, false);
    addPart(this.headPivot, this.geometries.hairTempleSweeps, hairMat);
    addPart(this.headPivot, this.geometries.hairChignon, hairMat);
    addPart(this.headPivot, this.geometries.hairBackCascade, hairMat);
    addPart(this.headPivot, this.geometries.hairRibbonWrap, sashMat);
    addPart(this.headPivot, this.geometries.hairCrownGold, goldMat);
    addPart(this.headPivot, this.geometries.hairCrownPearls, pearlMat, false);
    addPart(this.headPivot, this.geometries.hairCrownJade, jadeMat);
    addPart(this.headPivot, this.geometries.hairpinBuyaoGold, goldMat, false);
    addPart(this.headPivot, this.geometries.hairpinBuyaoPearls, pearlMat, false);

    this.parentGroup.add(this.rootGroup);
    this.update(0, 0, 0);
  }

  public getPlacement(): LakesideNpcPlacement {
    return this.placement;
  }

  public setSeed(seedNum: number): void {
    this.placement = computeLakesideNpcPlacement(seedNum);
  }

  /**
   * Swaps character materials for Pass 1A (near sun shadow caster) or hides during Pass 1B (broad mountain shadow).
   */
  public setShadowPassMode(mode: 'main' | 'near-shadow' | 'hidden'): void {
    if (mode === 'hidden') {
      this.rootGroup.visible = false;
      return;
    }
    this.rootGroup.visible = true;
    const isShadow = mode === 'near-shadow';
    this.contactShadowMesh.visible = !isShadow;
    for (let i = 0; i < this.translucentMeshes.length; i++) {
      this.translucentMeshes[i].visible = !isShadow;
    }
    for (let i = 0; i < this.shadowMeshes.length; i++) {
      const entry = this.shadowMeshes[i];
      entry.mesh.material = isShadow ? this.shadowMaterial : entry.baseMat;
    }
  }

  /**
   * Updates floating-origin local transform and subtle living lakeside idle animation (zero GC allocations).
   */
  public update(simTime: number, originOffsetX: number, originOffsetZ: number): void {
    // Anchor firmly to terrain surface (scaled slight seat so slipper soles & skirt hem never float on slopes)
    this.rootGroup.position.set(
      this.placement.worldX - originOffsetX,
      this.placement.worldY - 0.08,
      this.placement.worldZ - originOffsetZ,
    );
    this.rootGroup.rotation.set(0, this.placement.facingYaw, 0);

    // Subtle organic breathing & serene lakeside poise
    const breath = Math.sin(simTime * 1.35);
    const slowSway = Math.sin(simTime * 0.55);
    this.upperBodyPivot.rotation.x = breath * 0.014;
    this.upperBodyPivot.rotation.z = slowSway * 0.012;

    // Gentle serene head gaze admiring the lake & distant mountain breeze
    this.headPivot.rotation.y = Math.sin(simTime * 0.40) * 0.11;
    this.headPivot.rotation.x = -0.02 + Math.sin(simTime * 0.72 + 0.5) * 0.028;
    this.headPivot.rotation.z = Math.cos(simTime * 0.46) * 0.032;

    // Graceful gentle waving of the painted Gongbi silk round fan
    this.fanPivot.rotation.z = -0.42 + Math.sin(simTime * 1.25 - 0.5) * 0.10;
    this.fanPivot.rotation.y = 0.46 + Math.cos(simTime * 0.88) * 0.08;
    this.fanPivot.rotation.x = 0.10 + breath * 0.025;
  }

  public dispose(): void {
    this.parentGroup.remove(this.rootGroup);
    this.geometries.dispose();
    this.textures.dispose();
    for (const m of this.materials) m.dispose();
    this.shadowMaterial.dispose();
    this.contactShadowMaterial.dispose();
  }
}
