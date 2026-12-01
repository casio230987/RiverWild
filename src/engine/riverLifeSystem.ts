/**
 * GPU-driven instanced aquatic ecosystem for RIVERWILD:
 * 1. Diverse floating leaves & water plants (fallen tropical leaves, golden/copper leaves,
 *    bèo tấm / duckweed, bèo hoa dâu / azolla, lily pads, 3D bèo cái / water lettuce,
 *    and 3D bèo tây / water hyacinth with violet blossoms) drifting downstream with the current.
 *    Controlled from 1..15 mixed items / m^2 with O(1) instant density updates.
 * 2. 3 realistic freshwater fish species (Golden Carp, Emerald-Silver River Perch/Tilapia,
 *    Bronze River Catfish) rendered underwater in the opaque pass so the river water shader
 *    naturally refracts, depth-tints, and reflects over them. Each fish follows an independent
 *    world-anchored trajectory (upstream swimming, figure-8 pool patrol, or elliptical cruising —
 *    never drifting passively with the river!) with S-wave carangiform swimming animation.
 *    Controlled from 10..100 mixed fish / 50 m^2.
 */

import * as THREE from 'three';
import { getRiverParams, hash2i, type RiverSeedParams } from '../world/math';
import {
  buildFloatingLeafGeometry,
  buildFloatingRosetteGeometry,
  buildFreshwaterFishGeometry,
  computeFishInstanceCounts,
  computeFishScale,
  computeFloraInstanceCounts,
  computeRiverLifeWindowStart,
  computeSchoolFormationOffset,
  createFishSkinAtlas,
  createFloatingFloraAtlas,
  DEFAULT_FISH_DENSITY,
  DEFAULT_FLORA_DENSITY,
  FISH_DENSITY_MAX,
  FISH_DENSITY_MIN,
  FISH_SCHOOL_SIZES,
  FLORA_DENSITY_MAX,
  FLORA_DENSITY_MIN,
  RIVER_LIFE_CHUNKS,
  RIVER_LIFE_SPAN_METERS,
  type FishSpeciesId,
} from '../world/riverLife';
import type { SharedLightingUniforms } from './shaders';

const GLSL_RIVER_CURVE = /* glsl */ `
uniform vec4 uRiverP1234; // p1, p2, p3, p4
uniform vec3 uRiverA123;  // a1, a2, a3
uniform vec2 uRiverW12;   // wPhase1, wPhase2

struct RiverEval {
  float centerX;
  float tangentX;
  float tangentZ;
  float halfWidth;
  float waterLevel;
  float bedDepth;
  float flowSpeed;
};

RiverEval evalRiverAtS(float s) {
  float f1 = 0.0056;
  float f2 = 0.0023;
  float f3 = 0.0124;

  float s1 = s * f1 + uRiverP1234.x;
  float s2 = s * f2 + uRiverP1234.y;
  float s3 = s * f3 + uRiverP1234.z;

  float centerX = sin(s1) * uRiverA123.x + cos(s2) * uRiverA123.y + sin(s3) * uRiverA123.z;
  float dXds = cos(s1) * uRiverA123.x * f1 - sin(s2) * uRiverA123.y * f2 + cos(s3) * uRiverA123.z * f3;
  float d2Xds2 = -sin(s1) * uRiverA123.x * f1 * f1 - cos(s2) * uRiverA123.y * f2 * f2 - sin(s3) * uRiverA123.z * f3 * f3;

  float invLen = inversesqrt(dXds * dXds + 1.0);
  float tangentX = dXds * invLen;
  float tangentZ = -invLen;

  float widthWave = 0.5 + 0.34 * sin(s * 0.0074 + uRiverW12.x) + 0.16 * cos(s * 0.0173 + uRiverW12.y);
  float bendWidening = clamp(abs(d2Xds2) * 1400.0, 0.0, 1.0) * 7.5;
  float halfWidth = 22.0 + widthWave * 19.0 + bendWidening;

  float constriction = clamp(1.0 - (halfWidth - 22.0) / 22.0, 0.0, 1.0);
  float flowSpeed = 0.85 + constriction * 0.95;

  float waterLevel = 14.0 - 0.0018 * s - 0.22 * sin(s * 0.0074 + uRiverW12.x);
  float bedDepth = 4.6 + constriction * 2.2;

  return RiverEval(centerX, tangentX, tangentZ, halfWidth, waterLevel, bedDepth, flowSpeed);
}
`;

const GLSL_IGN = /* glsl */ `
float ignDither(vec2 p) {
  vec3 magic = vec3(0.06711056, 0.00583715, 52.9829189);
  return fract(magic.z * fract(dot(p, magic.xy)));
}
`;

function createInstancedCopy(
  baseGeo: THREE.BufferGeometry,
  maxInstances: number,
  instA: Float32Array,
  instB: Float32Array,
  instC?: Float32Array,
): THREE.InstancedBufferGeometry {
  const instGeo = new THREE.InstancedBufferGeometry();
  instGeo.index = baseGeo.index;
  for (const name of Object.keys(baseGeo.attributes)) {
    instGeo.setAttribute(name, baseGeo.attributes[name]);
  }
  instGeo.setAttribute('aInstA', new THREE.InstancedBufferAttribute(instA, 4));
  instGeo.setAttribute('aInstB', new THREE.InstancedBufferAttribute(instB, 4));
  if (instC) {
    instGeo.setAttribute('aInstC', new THREE.InstancedBufferAttribute(instC, 4));
  }
  instGeo.instanceCount = maxInstances;
  return instGeo;
}

export interface RiverLifeStats {
  floraDensity: number;
  fishDensity: number;
  activeFloraInstances: number;
  activeFishCount: number;
}

export class RiverLifeSystem {
  private opaqueGroup: THREE.Group;
  private riverGroup: THREE.Group;

  private floraAtlas: THREE.CanvasTexture;
  private fishAtlas: THREE.CanvasTexture;

  private baseLeafGeo: THREE.BufferGeometry;
  private baseRosetteGeo: THREE.BufferGeometry;
  private baseFishGeos: [THREE.BufferGeometry, THREE.BufferGeometry, THREE.BufferGeometry];

  private floraFlatGeo: THREE.InstancedBufferGeometry;
  private floraRosetteGeo: THREE.InstancedBufferGeometry;
  private fishGeos: [
    THREE.InstancedBufferGeometry,
    THREE.InstancedBufferGeometry,
    THREE.InstancedBufferGeometry,
  ];

  private floraFlatMat: THREE.ShaderMaterial;
  private floraRosetteMat: THREE.ShaderMaterial;
  private fishMats: [THREE.ShaderMaterial, THREE.ShaderMaterial, THREE.ShaderMaterial];

  private floraFlatMesh: THREE.Mesh;
  private floraRosetteMesh: THREE.Mesh;
  private fishMeshes: [THREE.Mesh, THREE.Mesh, THREE.Mesh];

  private readonly chunkCount = RIVER_LIFE_CHUNKS;
  private readonly floraSpanAlong = RIVER_LIFE_SPAN_METERS;
  private readonly fishSpanAlong = RIVER_LIFE_SPAN_METERS;
  private readonly maxFlatFlora: number;
  private readonly maxRosetteFlora: number;
  private readonly maxFishPerSpecies: number;

  private floraDensity = DEFAULT_FLORA_DENSITY;
  private fishDensity = DEFAULT_FISH_DENSITY;
  private floraVisible = true;

  private riverUniforms: {
    uRiverP1234: { value: THREE.Vector4 };
    uRiverA123: { value: THREE.Vector3 };
    uRiverW12: { value: THREE.Vector2 };
    uFloraWindowStartS: { value: number };
    uFloraSpanAlong: { value: number };
    uFishWindowStartS: { value: number };
    uFishSpanAlong: { value: number };
  };

  constructor(
    opaqueGroup: THREE.Group,
    riverGroup: THREE.Group,
    shared: SharedLightingUniforms,
    seedNum: number,
    maxAniso: number,
    _isSoftwareGl: boolean,
  ) {
    this.opaqueGroup = opaqueGroup;
    this.riverGroup = riverGroup;

    // 16 chunks = 2,048m (±1,024m symmetrically around camera, zero near-range cutoff on both SWGL & GPU!)
    // Max capacities cover up to FLORA_DENSITY_MAX (1,000 flora/chunk = 16,000 total) and 50 fish/chunk (800 total)
    this.maxFlatFlora = Math.ceil(FLORA_DENSITY_MAX * this.chunkCount * 0.60) + 64;
    this.maxRosetteFlora = Math.ceil(FLORA_DENSITY_MAX * this.chunkCount * 0.40) + 64;
    this.maxFishPerSpecies = 420;

    const rp = getRiverParams(seedNum);
    this.riverUniforms = {
      uRiverP1234: { value: new THREE.Vector4(rp.p1, rp.p2, rp.p3, rp.p4) },
      uRiverA123: { value: new THREE.Vector3(rp.a1, rp.a2, rp.a3) },
      uRiverW12: { value: new THREE.Vector2(rp.wPhase1, rp.wPhase2) },
      uFloraWindowStartS: { value: 0 },
      uFloraSpanAlong: { value: this.floraSpanAlong },
      uFishWindowStartS: { value: 0 },
      uFishSpanAlong: { value: this.fishSpanAlong },
    };

    // Procedural high-res textures & 3D meshes
    this.floraAtlas = createFloatingFloraAtlas(maxAniso);
    this.fishAtlas = createFishSkinAtlas(maxAniso);

    this.baseLeafGeo = buildFloatingLeafGeometry();
    this.baseRosetteGeo = buildFloatingRosetteGeometry();
    this.baseFishGeos = [
      buildFreshwaterFishGeometry(0),
      buildFreshwaterFishGeometry(1),
      buildFreshwaterFishGeometry(2),
    ];

    // Populate deterministic immutable GPU instance buffers
    const flatBuffers = this.buildFloraBuffers(this.maxFlatFlora, false, seedNum);
    const rosetteBuffers = this.buildFloraBuffers(this.maxRosetteFlora, true, seedNum + 997);

    this.floraFlatGeo = createInstancedCopy(
      this.baseLeafGeo,
      this.maxFlatFlora,
      flatBuffers.instA,
      flatBuffers.instB,
    );
    this.floraRosetteGeo = createInstancedCopy(
      this.baseRosetteGeo,
      this.maxRosetteFlora,
      rosetteBuffers.instA,
      rosetteBuffers.instB,
    );

    this.floraFlatMat = this.createFloraMaterial(shared, false);
    this.floraRosetteMat = this.createFloraMaterial(shared, true);

    this.floraFlatMesh = new THREE.Mesh(this.floraFlatGeo, this.floraFlatMat);
    this.floraFlatMesh.frustumCulled = false;
    this.floraFlatMesh.renderOrder = 2; // Drawn cleanly on top of Pass 3 water surface

    this.floraRosetteMesh = new THREE.Mesh(this.floraRosetteGeo, this.floraRosetteMat);
    this.floraRosetteMesh.frustumCulled = false;
    this.floraRosetteMesh.renderOrder = 2;

    this.riverGroup.add(this.floraFlatMesh);
    this.riverGroup.add(this.floraRosetteMesh);

    // Build 3 realistic freshwater fish InstancedBufferGeometries (Carp, River Perch/Tilapia, Catfish)
    const fishGeoList: THREE.InstancedBufferGeometry[] = [];
    const fishMatList: THREE.ShaderMaterial[] = [];
    const fishMeshList: THREE.Mesh[] = [];

    for (let sp = 0; sp < 3; sp++) {
      const species = sp as FishSpeciesId;
      const buffers = this.buildFishBuffers(this.maxFishPerSpecies, species, seedNum);
      const instGeo = createInstancedCopy(
        this.baseFishGeos[species],
        this.maxFishPerSpecies,
        buffers.instA,
        buffers.instB,
        buffers.instC,
      );
      const mat = this.createFishMaterial(shared, species);
      const mesh = new THREE.Mesh(instGeo, mat);
      mesh.frustumCulled = false;
      mesh.renderOrder = 0;
      this.opaqueGroup.add(mesh); // Rendered underwater in Pass 2 so water refracts & depth-tints them!

      fishGeoList.push(instGeo);
      fishMatList.push(mat);
      fishMeshList.push(mesh);
    }

    this.fishGeos = fishGeoList as [
      THREE.InstancedBufferGeometry,
      THREE.InstancedBufferGeometry,
      THREE.InstancedBufferGeometry,
    ];
    this.fishMats = fishMatList as [
      THREE.ShaderMaterial,
      THREE.ShaderMaterial,
      THREE.ShaderMaterial,
    ];
    this.fishMeshes = fishMeshList as [THREE.Mesh, THREE.Mesh, THREE.Mesh];

    this.applyDensityCounts();
  }

  private buildFloraBuffers(
    maxCount: number,
    isRosette: boolean,
    seedNum: number,
  ): { instA: Float32Array; instB: Float32Array } {
    const instA = new Float32Array(maxCount * 4);
    const instB = new Float32Array(maxCount * 4);
    const phi = 0.6180339887498949;
    const seedPhase = hash2i(isRosette ? 37 : 19, 101, seedNum);
    // Group floating rosettes in pairs while scattering individual leaf/duckweed clusters uniformly across all 16 chunks
    const patchSize = isRosette ? 2 : 1;

    for (let i = 0; i < maxCount; i++) {
      const patchIdx = Math.floor(i / patchSize);
      const memberInPatch = i % patchSize;

      const h1 = hash2i(i, 29, seedNum);
      const h2 = hash2i(i, 47, seedNum);
      const h3 = hash2i(i, 71, seedNum);
      const h4 = hash2i(i, 97, seedNum);
      const h5 = hash2i(i, 131, seedNum);
      const pAcrossRaw = hash2i(patchIdx, isRosette ? 61 : 43, seedNum) * 2.0 - 1.0;
      const pDrift = 0.80 + hash2i(patchIdx, 83, seedNum) * 0.36;

      // Golden-ratio low-discrepancy distribution guarantees uniform chunk density across 2,048m for any slider value
      const patchBaseS = ((patchIdx * phi + seedPhase) % 1.0) * this.floraSpanAlong;
      const localOffsetS = memberInPatch === 0 ? 0 : (h1 - 0.5) * 4.2;
      const baseS = (patchBaseS + localOffsetS + this.floraSpanAlong) % this.floraSpanAlong;

      const basePatchAcross =
        hash2i(patchIdx, 149, seedNum) < 0.35
          ? Math.sign(pAcrossRaw) * (0.42 + Math.pow(Math.abs(pAcrossRaw), 0.75) * 0.48)
          : pAcrossRaw * 0.90;
      const acrossNorm = Math.max(
        -0.93,
        Math.min(0.93, basePatchAcross + (memberInPatch === 0 ? 0 : (h5 - 0.5) * 0.12)),
      );

      let tileIndex: number;
      let scale: number;
      if (isRosette) {
        // Tile 6 = Bèo Cái (Water Lettuce clump), Tile 7 = Bèo Tây / Lục Bình (Water Hyacinth clump)
        tileIndex = hash2i(patchIdx, 173, seedNum) < 0.50 ? 6 : 7;
        scale = tileIndex === 6 ? 0.90 + h3 * 0.75 : 1.05 + h3 * 0.85;
      } else {
        // Diverse mix: 0=Emerald leaf, 1=Golden leaf, 2=Copper leaf pair, 3=Bèo tấm duckweed, 4=Bèo hoa dâu azolla, 5=Lily pad
        if (h2 < 0.22) {
          tileIndex = 0;
          scale = 0.78 + h3 * 0.58;
        } else if (h2 < 0.42) {
          tileIndex = 1;
          scale = 0.74 + h3 * 0.56;
        } else if (h2 < 0.57) {
          tileIndex = 2;
          scale = 0.86 + h3 * 0.62;
        } else if (h2 < 0.78) {
          tileIndex = 3;
          scale = 1.00 + h3 * 0.82;
        } else if (h2 < 0.90) {
          tileIndex = 4;
          scale = 0.92 + h3 * 0.76;
        } else {
          tileIndex = 5;
          scale = 1.08 + h3 * 0.84;
        }
      }

      const o = i * 4;
      instA[o] = baseS;
      instA[o + 1] = acrossNorm;
      instA[o + 2] = tileIndex;
      instA[o + 3] = scale;

      instB[o] = h4 * Math.PI * 2; // Initial yaw
      instB[o + 1] = h5 * Math.PI * 2; // Wave bob phase
      instB[o + 2] = h3; // Blossom roll / color warmth variation
      instB[o + 3] = pDrift + (h4 - 0.5) * 0.04; // Coherent patch drift speed multiplier
    }

    return { instA, instB };
  }

  private buildFishBuffers(
    maxCount: number,
    species: FishSpeciesId,
    seedNum: number,
  ): { instA: Float32Array; instB: Float32Array; instC: Float32Array } {
    const instA = new Float32Array(maxCount * 4);
    const instB = new Float32Array(maxCount * 4);
    const instC = new Float32Array(maxCount * 4);

    const schoolSize = FISH_SCHOOL_SIZES[species];
    const phi = 0.6180339887498949;
    const speciesSeedOff = hash2i(species + 7, 211, seedNum);

    for (let i = 0; i < maxCount; i++) {
      const schoolId = Math.floor(i / schoolSize);
      const memberInSchool = i % schoolSize;

      // SHARED school leader trajectory parameters (identical for EVERY fish in the same school!)
      const h0 = hash2i(schoolId, species * 31 + 7, seedNum);
      const h1 = hash2i(schoolId, species * 53 + 19, seedNum);
      const h2 = hash2i(schoolId, species * 79 + 43, seedNum);
      const h3 = hash2i(schoolId, species * 97 + 61, seedNum);

      // Golden-ratio low-discrepancy distribution places complete cohesive schools evenly along all 16 chunks (2,048m)
      const schoolHomeS = ((schoolId * phi + speciesSeedOff) % 1.0) * this.fishSpanAlong;
      const schoolHomeAcross = (hash2i(schoolId, species * 23 + 13, seedNum) * 2 - 1) * 0.64;

      // Individual fish seed & staggered 3D V-wedge/teardrop formation offset
      const memberSeed = hash2i(i, species * 127 + 89, seedNum);
      const sizeRand = hash2i(i, species * 151 + 113, seedNum);
      const scale = computeFishScale(species, sizeRand, memberInSchool === 0);

      const form = computeSchoolFormationOffset(
        memberInSchool,
        schoolSize,
        species,
        schoolId,
        seedNum,
      );

      const o = i * 4;
      instA[o] = schoolHomeS;
      instA[o + 1] = schoolHomeAcross;
      instA[o + 2] = h0; // Shared school behavior mode (0..0.40 upstream, 0.40..0.74 pool loop, 0.74..1.0 arc)
      instA[o + 3] = scale;

      instB[o] = h1; // Shared school phase A
      instB[o + 1] = h2; // Shared school phase B
      instB[o + 2] = h3; // Shared school speed & depth tier
      instB[o + 3] = memberSeed; // Individual tail-beat phase, micro-sway, and subtle color personality

      instC[o] = form.formRight;
      instC[o + 1] = form.formUp;
      instC[o + 2] = form.formForward;
      instC[o + 3] = form.memberIdxNorm;
    }

    return { instA, instB, instC };
  }

  private createFloraMaterial(
    shared: SharedLightingUniforms,
    isRosette: boolean,
  ): THREE.ShaderMaterial {
    return new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      side: THREE.DoubleSide,
      transparent: false,
      depthTest: true,
      depthWrite: true,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2,
      uniforms: {
        uTime: shared.uTime,
        uSunDir: shared.uSunDir,
        uSunColor: shared.uSunColor,
        uWorldOrigin: shared.uWorldOrigin,
        uHorizonFadeStart: shared.uHorizonFadeStart,
        uHorizonFadeEnd: shared.uHorizonFadeEnd,
        uAtlas: { value: this.floraAtlas },
        uIsRosette: { value: isRosette ? 1.0 : 0.0 },
        uRiverP1234: this.riverUniforms.uRiverP1234,
        uRiverA123: this.riverUniforms.uRiverA123,
        uRiverW12: this.riverUniforms.uRiverW12,
        uWindowStartS: this.riverUniforms.uFloraWindowStartS,
        uSpanAlong: this.riverUniforms.uFloraSpanAlong,
      },
      vertexShader: /* glsl */ `
        in vec4 aInstA; // baseS, acrossNorm, tileIndex, scale
        in vec4 aInstB; // initYaw, phase, warmthOrFlower, driftMult
        ${isRosette ? 'in float aPetalKind;' : ''}

        uniform float uTime;
        uniform vec3 uWorldOrigin;
        uniform float uWindowStartS;
        uniform float uSpanAlong;
        uniform float uIsRosette;
        ${GLSL_RIVER_CURVE}

        out vec2 vUv;
        out vec3 vNormal;
        out vec3 vRelPos;
        out float vEdgeFade;
        out float vWarmth;
        out float vIsFlower;

        void main() {
          float baseS = aInstA.x;
          float acrossNorm = aInstA.y;
          float tileIdx = aInstA.z;
          float sc = aInstA.w;

          float initYaw = aInstB.x;
          float phase = aInstB.y;
          float warmth = aInstB.z;
          float driftMult = aInstB.w;

          // Center-channel water flows faster than quiet bank eddies!
          float channelProfile = 1.0 - 0.45 * acrossNorm * acrossNorm;
          float driftSpeed = 1.65 * channelProfile * driftMult;
          float driftedS = baseS + uTime * driftSpeed;
          float wrappedS = uWindowStartS + mod(driftedS - uWindowStartS, uSpanAlong);

          // Smooth fade over 64m at +/-1,024m corridor bounds (far beyond camera view, zero near-field pop!)
          float distFromStart = wrappedS - uWindowStartS;
          float distFromEnd = (uWindowStartS + uSpanAlong) - wrappedS;
          vEdgeFade = smoothstep(0.0, 64.0, min(distFromStart, distFromEnd));

          RiverEval r = evalRiverAtS(wrappedS);
          float usableHalfW = max(3.0, r.halfWidth - 1.6);
          // Gentle transverse meander eddy weave while drifting
          float eddyDrift = sin(uTime * 0.42 + phase + wrappedS * 0.04) * 0.45;
          float acrossMeters = clamp(acrossNorm * usableHalfW + eddyDrift, -usableHalfW, usableHalfW);

          vec2 perp = vec2(-r.tangentZ, r.tangentX);
          float worldX = r.centerX + perp.x * acrossMeters;
          float worldZ = -wrappedS + perp.y * acrossMeters;

          // Gentle surface wave bobbing & spin as leaves ride river ripples
          float waveA = sin(wrappedS * 0.45 - uTime * 2.4 + phase);
          float waveB = cos(acrossMeters * 0.55 + uTime * 1.9 + phase * 1.3);
          float bobY = (waveA * 0.5 + waveB * 0.5) * 0.032;

          float yaw = initYaw + uTime * (0.22 * (driftMult - 0.92)) + waveA * 0.14;
          float cy = cos(yaw);
          float sy = sin(yaw);

          vec3 localPos = position * sc;
          float isFlower = 0.0;
          ${
            isRosette
              ? `
            isFlower = aPetalKind;
            // Show upright lavender water-hyacinth blossom on ~44% of Bèo Tây (tileIdx == 7); hide on Bèo Cái (tileIdx == 6)
            float showFlower = step(6.5, tileIdx) * step(0.56, warmth);
            if (aPetalKind > 0.5) {
              localPos *= showFlower;
            }
          `
              : ''
          }

          // Subtle wave tilt on floating leaf/rosette
          float pitch = waveA * 0.09;
          float roll = waveB * 0.09;
          localPos.y += localPos.z * pitch + localPos.x * roll;

          vec3 rotPos = vec3(
            localPos.x * cy - localPos.z * sy,
            localPos.y,
            localPos.x * sy + localPos.z * cy
          );

          vec3 relCenter = vec3(
            worldX - uWorldOrigin.x,
            r.waterLevel + 0.04 + bobY - uWorldOrigin.y,
            worldZ - uWorldOrigin.z
          );
          // Subtle far-distance water clearance prevents depth z-fighting hundreds of meters downstream
          float camDistApprox = length(cameraPosition - relCenter);
          relCenter.y += min(0.24, camDistApprox * 0.00045);
          vec3 relPos = relCenter + rotPos;
          vRelPos = relPos;

          vec3 n = normalize(vec3(
            normal.x * cy - normal.z * sy,
            normal.y,
            normal.x * sy + normal.z * cy
          ));
          vNormal = n;
          vWarmth = warmth;
          vIsFlower = isFlower;

          // Map tile index into 4x4 atlas grid (row 0 = top of canvas -> V in [0.75..1.0])
          float col = mod(tileIdx, 4.0);
          float row = floor(tileIdx * 0.25);
          if (isFlower > 0.5) {
            col = 0.0;
            row = 2.0; // Lavender Eichhornia blossom petal tile (0,2)
          }
          float vTop = 1.0 - row * 0.25;
          float vBot = vTop - 0.25;
          vUv = vec2((col + uv.x) * 0.25, mix(vBot, vTop, uv.y));

          gl_Position = projectionMatrix * viewMatrix * vec4(relPos, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        precision highp float;

        uniform sampler2D uAtlas;
        uniform vec3 uSunDir;
        uniform vec3 uSunColor;
        uniform float uHorizonFadeStart;
        uniform float uHorizonFadeEnd;

        in vec2 vUv;
        in vec3 vNormal;
        in vec3 vRelPos;
        in float vEdgeFade;
        in float vWarmth;
        in float vIsFlower;

        out vec4 fragColor;

        ${GLSL_IGN}

        void main() {
          vec4 tex = texture(uAtlas, vUv);
          if (tex.a < 0.42) discard;

          float dist = length(cameraPosition - vRelPos);
          float distFade = 1.0 - smoothstep(460.0, 920.0, dist);
          float alphaVis = vEdgeFade * distFade;
          if (alphaVis < 0.99 && ignDither(gl_FragCoord.xy) > alphaVis) discard;

          vec3 N = normalize(gl_FrontFacing ? vNormal : -vNormal);
          vec3 V = normalize(cameraPosition - vRelPos);
          vec3 L = normalize(uSunDir);

          float NdotL = max(dot(N, L), 0.0);
          float wrapSun = max(0.0, (dot(N, L) + 0.35) / 1.35);

          // Natural tint diversity per leaf / bèo rosette
          vec3 tint = vIsFlower > 0.5
            ? vec3(1.02, 0.96, 1.06)
            : mix(vec3(0.84, 0.94, 0.80), vec3(1.12, 1.04, 0.88), vWarmth);
          vec3 albedo = tex.rgb * tint;

          // Crisp daylight shading + gentle translucent sunlit glow + wet-leaf specular highlight
          vec3 skyFill = vec3(0.28, 0.44, 0.56) * (0.55 + 0.45 * max(N.y, 0.0));
          vec3 direct = uSunColor * (0.35 + 0.65 * wrapSun) * 0.92;
          float backLight = pow(max(dot(V, -L), 0.0), 3.0) * 0.25;

          vec3 H = normalize(L + V);
          float wetSpec = pow(max(dot(N, H), 0.0), 42.0) * 0.22 * NdotL;

          vec3 col = albedo * (skyFill + direct + uSunColor * backLight) + uSunColor * wetSpec;

          // Restrained aerial perspective matching terrain & river
          float fogT = clamp(1.0 - exp(-dist * 0.00048), 0.0, 0.72);
          vec3 fogCol = vec3(0.42, 0.56, 0.68);
          col = mix(col, fogCol, fogT);

          fragColor = vec4(col, 1.0);
        }
      `,
    });
  }

  private createFishMaterial(
    shared: SharedLightingUniforms,
    species: FishSpeciesId,
  ): THREE.ShaderMaterial {
    return new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      side: THREE.FrontSide,
      transparent: false,
      depthTest: true,
      depthWrite: true,
      uniforms: {
        uTime: shared.uTime,
        uSunDir: shared.uSunDir,
        uSunColor: shared.uSunColor,
        uWorldOrigin: shared.uWorldOrigin,
        uFishAtlas: { value: this.fishAtlas },
        uSpecies: { value: species },
        uRiverP1234: this.riverUniforms.uRiverP1234,
        uRiverA123: this.riverUniforms.uRiverA123,
        uRiverW12: this.riverUniforms.uRiverW12,
        uWindowStartS: this.riverUniforms.uFishWindowStartS,
        uSpanAlong: this.riverUniforms.uFishSpanAlong,
      },
      vertexShader: /* glsl */ `
        in vec2 aBodyCoord; // x = bodyT (0 nose -> 1 tail tip), y = finMask (0 body, 1 fin/barbel)
        in vec4 aInstA;     // schoolHomeS, schoolHomeAcross, schoolBehaviorRoll, fishScale
        in vec4 aInstB;     // schoolPhaseA, schoolPhaseB, schoolSpeedH3, memberSeed
        in vec4 aInstC;     // formRight, formUp, formForward, memberIdxNorm

        uniform float uTime;
        uniform vec3 uWorldOrigin;
        uniform float uSpecies;
        uniform float uWindowStartS;
        uniform float uSpanAlong;
        ${GLSL_RIVER_CURVE}

        out vec2 vUv;
        out vec3 vNormal;
        out vec3 vRelPos;
        out vec3 vWorldPos;
        out float vDepthBelowWater;
        out float vEdgeFade;
        out float vPersonality;
        out float vFinMask;

        // Evaluate cohesive SCHOOL LEADER position in river coordinates (s, acrossNorm, depthBelowWater)
        // Entire school shares this path and NEVER drifts passively downstream with the river current!
        vec3 evalSchoolLeaderRiverCoord(float baseAnchorS, float homeAcross, float bRoll, vec3 h123, float t, out float swimSpeedEst) {
          float phaseA = h123.x * 6.2831853;
          float phaseB = h123.y * 6.2831853;
          float h3 = h123.z;
          float speedScale = (uSpecies < 0.5) ? 0.92 : (uSpecies < 1.5 ? 1.15 : 0.82);

          float sPos = baseAnchorS;
          float acrossNorm = homeAcross;

          if (bRoll < 0.40) {
            // Mode 0: Active upstream cruising school (-S direction, directly AGAINST river current!)
            float spd = (1.10 + h3 * 1.00) * speedScale;
            sPos = baseAnchorS - t * spd;
            acrossNorm = homeAcross * 0.72
              + sin(t * (0.26 + h123.x * 0.18) + phaseA) * 0.17
              + cos(t * (0.14 + h123.y * 0.09) + phaseB) * 0.06;
            swimSpeedEst = spd;
          } else if (bRoll < 0.74) {
            // Mode 1: Synchronized figure-8 / Lissajous pool foraging school
            float w = (0.19 + h3 * 0.17) * speedScale;
            float loopLen = 8.0 + h123.y * 10.0;
            sPos = baseAnchorS + sin(t * w + phaseA) * loopLen;
            acrossNorm = homeAcross * 0.68
              + sin(t * w * 2.0 + phaseB) * 0.20
              + cos(t * w * 0.7 + phaseA) * 0.05;
            swimSpeedEst = w * loopLen * 0.85;
          } else {
            // Mode 2: Synchronized elliptical cruising school patrolling across channel & eddies
            float w = (0.16 + h3 * 0.15) * speedScale;
            float loopLen = 10.5 + h123.x * 12.0;
            sPos = baseAnchorS + cos(t * w + phaseA) * loopLen;
            acrossNorm = homeAcross * 0.62
              + sin(t * w + phaseA) * 0.24
              + sin(t * w * 2.3 + phaseB) * 0.06;
            swimSpeedEst = w * loopLen * 0.9;
          }

          acrossNorm = clamp(acrossNorm, -0.74, 0.74);

          float baseDepth = (uSpecies < 0.5) ? 0.50 : (uSpecies < 1.5 ? 0.56 : 0.78);
          float depthAmp = (uSpecies > 1.5) ? 0.22 : 0.18;
          float depth = baseDepth + h3 * 0.28
            + sin(t * (0.34 + h123.y * 0.20) + phaseB) * depthAmp
            + cos(t * 0.19 + phaseA) * 0.07;
          return vec3(sPos, acrossNorm, depth);
        }

        vec3 riverCoordToWorld(vec3 scd, out float outDepthBelowWater, out float outWaterLevel) {
          RiverEval r = evalRiverAtS(scd.x);
          float usableHalfW = max(4.5, r.halfWidth - 4.8);
          float acrossMeters = scd.y * usableHalfW;
          vec2 perp = vec2(-r.tangentZ, r.tangentX);
          float wx = r.centerX + perp.x * acrossMeters;
          float wz = -scd.x + perp.y * acrossMeters;
          float maxSafeDepth = max(0.68, r.bedDepth * (1.0 - scd.y * scd.y * 0.58) - 0.44);
          float clampedDepth = clamp(scd.z, 0.34, maxSafeDepth);
          outDepthBelowWater = clampedDepth;
          outWaterLevel = r.waterLevel;
          return vec3(wx, r.waterLevel - clampedDepth, wz);
        }

        void main() {
          float schoolHomeS = aInstA.x;
          float schoolHomeAcross = aInstA.y;
          float bRoll = aInstA.z;
          float sc = aInstA.w;
          vec3 schoolH123 = aInstB.xyz;
          float memberSeed = aInstB.w;

          // Fluid path-following time lag: trailing fish flow smoothly along the leader's curved wake!
          float trailLag = max(0.0, -aInstC.z) * 0.22;
          float memberTime = uTime - trailLag;

          // Evaluate 3 smooth points along the curved school path for tangent + real turning curvature!
          float swimSpeed = 1.3;
          vec3 cPrevRaw = evalSchoolLeaderRiverCoord(schoolHomeS, schoolHomeAcross, bRoll, schoolH123, memberTime - 0.16, swimSpeed);
          vec3 cNowRaw  = evalSchoolLeaderRiverCoord(schoolHomeS, schoolHomeAcross, bRoll, schoolH123, memberTime, swimSpeed);
          vec3 cNextRaw = evalSchoolLeaderRiverCoord(schoolHomeS, schoolHomeAcross, bRoll, schoolH123, memberTime + 0.16, swimSpeed);

          // Wrap school anchor into [uWindowStartS, uWindowStartS + uSpanAlong) using exact deltas so curvature never glitches
          float wrappedSNow  = uWindowStartS + mod(cNowRaw.x - uWindowStartS, uSpanAlong);
          float wrappedSPrev = wrappedSNow + (cPrevRaw.x - cNowRaw.x);
          float wrappedSNext = wrappedSNow + (cNextRaw.x - cNowRaw.x);

          float distFromStart = wrappedSNow - uWindowStartS;
          float distFromEnd = (uWindowStartS + uSpanAlong) - wrappedSNow;
          vEdgeFade = smoothstep(0.0, 64.0, min(distFromStart, distFromEnd));

          float leaderDepth = 0.5;
          float waterLevel0 = 14.0;
          float dummyDepth = 0.5;
          float dummyWl = 14.0;
          vec3 wpPrev = riverCoordToWorld(vec3(wrappedSPrev, cPrevRaw.y, cPrevRaw.z), dummyDepth, dummyWl);
          vec3 wpNow  = riverCoordToWorld(vec3(wrappedSNow,  cNowRaw.y,  cNowRaw.z),  leaderDepth, waterLevel0);
          vec3 wpNext = riverCoordToWorld(vec3(wrappedSNext, cNextRaw.y, cNextRaw.z), dummyDepth, dummyWl);

          vec3 vPrev = wpNow - wpPrev;
          vec3 vNext = wpNext - wpNow;
          float speedNow = length(vPrev + vNext) / 0.32;
          vec3 fwdPrev = length(vPrev) > 0.0005 ? normalize(vPrev) : vec3(0.0, 0.0, 1.0);
          vec3 fwdNext = length(vNext) > 0.0005 ? normalize(vNext) : vec3(0.0, 0.0, 1.0);
          vec3 leaderForward = normalize(fwdPrev + fwdNext);

          // Exact signed turning curvature: +1 when turning toward +right (fish's left), -1 toward -right
          float turnCurvature = clamp(dot(cross(fwdPrev, fwdNext), vec3(0.0, 1.0, 0.0)) * 9.5, -1.0, 1.0);

          vec3 upRef = vec3(0.0, 1.0, 0.0);
          vec3 leaderRight = normalize(cross(upRef, leaderForward));
          vec3 leaderUp = normalize(cross(leaderForward, leaderRight));

          // Natural burst-and-glide cadence (2-4 smooth tail propulsion strokes followed by relaxed glide!)
          float glideRate = 0.82 + memberSeed * 0.36;
          float glideOsc = sin(uTime * glideRate + memberSeed * 11.3);
          float strokeEffort = 0.44 + 0.56 * smoothstep(-0.35, 0.58, glideOsc);
          // Subtle propulsion surge forward during tail strokes, coasting smoothly during glides
          float burstSurge = sin(uTime * glideRate + memberSeed * 11.3 - 0.85) * 0.18 * sc;

          // Organic staggered 3D school formation offset + gentle multi-harmonic living drift
          float breatheA = sin(uTime * (0.78 + memberSeed * 0.42) + memberSeed * 17.0);
          float breatheB = cos(uTime * (0.66 + memberSeed * 0.34) + memberSeed * 29.0);
          vec3 memberWorldPos = wpNow
            + leaderRight * (aInstC.x + breatheA * 0.28)
            + leaderUp * (aInstC.y + breatheB * 0.08)
            + leaderForward * (aInstC.z * 0.42 + breatheB * 0.26 + burstSurge);

          // Ensure even the largest 1.8x fish stays cleanly submerged below the water surface
          float minSubmerge = 0.26 + sc * 0.14;
          memberWorldPos.y = min(waterLevel0 - minSubmerge, memberWorldPos.y);
          float memberDepth = max(minSubmerge, waterLevel0 - memberWorldPos.y);

          // Unified school heading with gentle organic micro-yaw & natural banking roll into curves!
          vec3 forward = normalize(leaderForward + leaderRight * (breatheB * 0.055));
          vec3 baseRight = normalize(cross(upRef, forward));
          vec3 baseUp = normalize(cross(forward, baseRight));

          // Bank dorsal spine gracefully into turns (~up to 15 deg tilt) + gentle swimming roll stabilization
          float bankAngle = turnCurvature * 0.26 + breatheA * 0.045;
          float cb = cos(bankAngle);
          float sb = sin(bankAngle);
          vec3 right = baseRight * cb - baseUp * sb;
          vec3 up = baseUp * cb + baseRight * sb;

          // Fluid carangiform traveling S-wave (monotonically increasing phase -> zero phase-jump glitches!)
          float bodyT = aBodyCoord.x;
          float finMask = aBodyCoord.y;
          float baseFreq = (uSpecies < 0.5 ? 5.5 : (uSpecies < 1.5 ? 6.6 : 4.7)) + clamp(speedNow * 1.4, 0.0, 3.6);
          float swimTimePhase = uTime * baseFreq + glideOsc * 1.10 + memberSeed * 19.0;
          float tailWaterLag = smoothstep(0.70, 1.0, bodyT) * 0.62;
          float wavePhase = swimTimePhase - bodyT * 5.6 - tailWaterLag;
          float sWave = sin(wavePhase);

          // Authentic fish spine envelope: slight head counter-recoil, pivot near gills (0.20), whip-like tail sweep
          float ampEnv = mix(-0.020, 0.205, pow(clamp(bodyT, 0.0, 1.0), 1.65)) * strokeEffort;
          ampEnv += smoothstep(0.76, 1.0, bodyT) * 0.068 * strokeEffort;

          // Smooth C-curve body bend directly into turns so the fish bends gracefully around corners!
          float turnBend = turnCurvature * ((bodyT - 0.30) * (bodyT - 0.30) - 0.045) * 0.52 * sc;

          // Fin-specific choreography: pectoral sculling, dorsal/anal silky ripple, catfish barbel flow
          float isPectoral = step(0.25, finMask) * (1.0 - smoothstep(0.24, 0.40, bodyT));
          float isMedianFin = step(0.25, finMask) * smoothstep(0.24, 0.36, bodyT) * (1.0 - smoothstep(0.72, 0.84, bodyT));
          float isBarbel = step(1.5, uSpecies) * step(0.5, finMask) * (1.0 - smoothstep(0.18, 0.28, bodyT));

          float pecRow = sin(swimTimePhase * 0.55 + memberSeed * 9.0) * (1.15 - strokeEffort * 0.42) * 0.042 * isPectoral * sc;
          float medianRipple = sin(swimTimePhase * 1.18 - bodyT * 8.4) * 0.038 * isMedianFin * sc;
          float barbelFlow = sin(uTime * 3.8 + memberSeed * 13.0 - bodyT * 6.0) * 0.032 * isBarbel * sc;

          vec3 localPos = position * sc;
          localPos.x += sWave * ampEnv * sc + turnBend + medianRipple + barbelFlow;
          localPos.z += pecRow;
          localPos.y += cos(wavePhase) * 0.014 * bodyT * finMask * sc + pecRow * 0.45;

          vec3 worldOffset = right * localPos.x + up * localPos.y + forward * localPos.z;
          vec3 finalWorld = memberWorldPos + worldOffset;
          vec3 relPos = finalWorld - uWorldOrigin;

          // Flex body surface normal dynamically with spine S-wave & turn bend so underwater caustics shimmer cleanly!
          float spineSlope = cos(wavePhase) * ampEnv * 1.45 + turnCurvature * (bodyT - 0.30) * 0.85;
          vec3 bentLocalN = normalize(vec3(normal.x, normal.y, normal.z - normal.x * spineSlope));
          vec3 worldN = normalize(right * bentLocalN.x + up * bentLocalN.y + forward * bentLocalN.z);

          vUv = uv;
          vNormal = worldN;
          vRelPos = relPos;
          vWorldPos = finalWorld;
          vDepthBelowWater = memberDepth;
          vPersonality = memberSeed;
          vFinMask = finMask;

          gl_Position = projectionMatrix * viewMatrix * vec4(relPos, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        precision highp float;

        uniform float uTime;
        uniform sampler2D uFishAtlas;
        uniform vec3 uSunDir;
        uniform vec3 uSunColor;
        uniform float uSpecies;

        in vec2 vUv;
        in vec3 vNormal;
        in vec3 vRelPos;
        in vec3 vWorldPos;
        in float vDepthBelowWater;
        in float vEdgeFade;
        in float vPersonality;
        in float vFinMask;

        out vec4 fragColor;

        ${GLSL_IGN}

        // Animated underwater solar caustics dancing on fish backs
        float evalCaustics(vec2 xz, float t) {
          vec2 p = xz * 1.15;
          float a = sin(p.x * 1.7 + t * 2.1 + cos(p.y * 1.9 - t * 1.6));
          float b = sin(p.y * 2.3 - t * 1.8 + cos(p.x * 2.1 + t * 2.4));
          float c = abs(a + b) * 0.5;
          return pow(1.0 - clamp(c, 0.0, 1.0), 3.0);
        }

        void main() {
          float dist = length(cameraPosition - vRelPos);
          float distFade = 1.0 - smoothstep(280.0, 620.0, dist);
          float vis = vEdgeFade * distFade;
          if (vis < 0.99 && ignDither(gl_FragCoord.xy) > vis) discard;

          vec3 texCol = texture(uFishAtlas, vUv).rgb;

          // Subtle natural individual coloration variety (authentic golden-bronze carp, emerald-silver perch, bronze catfish)
          vec3 tint = (uSpecies < 0.5)
            ? mix(vec3(0.84, 0.74, 0.64), vec3(1.04, 0.94, 0.82), vPersonality)
            : (uSpecies < 1.5)
              ? mix(vec3(0.86, 0.94, 0.92), vec3(1.06, 1.08, 1.04), vPersonality)
              : mix(vec3(0.84, 0.82, 0.78), vec3(1.06, 1.02, 0.94), vPersonality);

          vec3 albedo = texCol * tint;
          vec3 N = normalize(vNormal);
          vec3 V = normalize(cameraPosition - vRelPos);
          vec3 L = normalize(uSunDir);

          float NdotL = max(dot(N, L), 0.0);
          float wrapLight = max(0.0, (dot(N, L) + 0.45) / 1.45);
          float upMask = clamp(N.y * 0.75 + 0.25, 0.0, 1.0);

          // Underwater light attenuation + lively caustic shimmer on the fish's back
          float waterLightAtten = exp(-vDepthBelowWater * 0.42);
          float caustic = evalCaustics(vWorldPos.xz, uTime) * upMask * waterLightAtten * 0.48;

          // Metallic iridescent scale sheen
          vec3 H = normalize(L + V);
          float scaleSpec = pow(max(dot(N, H), 0.0), 48.0) * (1.0 - vFinMask * 0.6) * 0.45 * waterLightAtten;

          vec3 ambient = vec3(0.16, 0.31, 0.33) * (0.65 + 0.35 * upMask);
          vec3 direct = uSunColor * (0.42 + 0.82 * wrapLight) * waterLightAtten;

          vec3 col = albedo * (ambient + direct + vec3(0.82, 0.96, 0.90) * caustic) + uSunColor * scaleSpec;

          // Keep fish naturally seated beneath the refracting water surface with clear Perch/Catfish readability
          col *= (uSpecies < 0.5) ? 0.95 : 1.12;

          fragColor = vec4(col, 1.0);
        }
      `,
    });
  }

  private applyDensityCounts(): void {
    const floraCounts = computeFloraInstanceCounts(
      this.floraDensity,
      this.chunkCount,
      this.maxFlatFlora,
      this.maxRosetteFlora,
    );
    this.floraFlatGeo.instanceCount = floraCounts.flatCount;
    this.floraRosetteGeo.instanceCount = floraCounts.rosetteCount;

    const fishCounts = computeFishInstanceCounts(
      this.fishDensity,
      this.chunkCount,
      this.maxFishPerSpecies,
    );
    this.fishGeos[0].instanceCount = fishCounts.carp;
    this.fishGeos[1].instanceCount = fishCounts.perch;
    this.fishGeos[2].instanceCount = fishCounts.catfish;
  }

  public setFloraDensity(densityPerChunk: number): void {
    const clamped = Math.min(FLORA_DENSITY_MAX, Math.max(FLORA_DENSITY_MIN, densityPerChunk));
    if (Math.abs(this.floraDensity - clamped) < 0.01) return;
    this.floraDensity = clamped;
    this.applyDensityCounts();
  }

  public setFishDensity(densityPerChunk: number): void {
    const clamped = Math.min(FISH_DENSITY_MAX, Math.max(FISH_DENSITY_MIN, densityPerChunk));
    if (Math.abs(this.fishDensity - clamped) < 0.01) return;
    this.fishDensity = clamped;
    this.applyDensityCounts();
  }

  public setSeed(seedNum: number): void {
    const rp: RiverSeedParams = getRiverParams(seedNum);
    this.riverUniforms.uRiverP1234.value.set(rp.p1, rp.p2, rp.p3, rp.p4);
    this.riverUniforms.uRiverA123.value.set(rp.a1, rp.a2, rp.a3);
    this.riverUniforms.uRiverW12.value.set(rp.wPhase1, rp.wPhase2);
  }

  /** Hide fish during shadow passes (underwater fish don't need to cast terrain/mountain shadows). */
  public setFishVisible(visible: boolean): void {
    this.fishMeshes[0].visible = visible;
    this.fishMeshes[1].visible = visible;
    this.fishMeshes[2].visible = visible;
  }

  /** Toggle rendering of all floating leaves and aquatic plants on the river surface. */
  public setFloraVisible(visible: boolean): void {
    this.floraVisible = Boolean(visible);
    this.floraFlatMesh.visible = this.floraVisible;
    this.floraRosetteMesh.visible = this.floraVisible;
  }

  /**
   * Update symmetric, angle-independent 16-chunk (2,048m, +/-1,024m) streaming corridor in O(1).
   * Depends ONLY on worldCamZ so rotating or pitching the camera never shifts, hides, or pops objects.
   */
  public update(worldCamZ: number): void {
    const camS = -worldCamZ;
    this.riverUniforms.uFloraWindowStartS.value = computeRiverLifeWindowStart(
      camS,
      this.floraSpanAlong,
    );
    this.riverUniforms.uFishWindowStartS.value = computeRiverLifeWindowStart(
      camS,
      this.fishSpanAlong,
    );
  }

  public getStats(): RiverLifeStats {
    return {
      floraDensity: this.floraDensity,
      fishDensity: this.fishDensity,
      activeFloraInstances: this.floraVisible
        ? this.floraFlatGeo.instanceCount + this.floraRosetteGeo.instanceCount
        : 0,
      activeFishCount:
        this.fishGeos[0].instanceCount +
        this.fishGeos[1].instanceCount +
        this.fishGeos[2].instanceCount,
    };
  }

  public dispose(): void {
    this.riverGroup.remove(this.floraFlatMesh);
    this.riverGroup.remove(this.floraRosetteMesh);
    for (const m of this.fishMeshes) {
      this.opaqueGroup.remove(m);
    }

    this.floraFlatGeo.dispose();
    this.floraRosetteGeo.dispose();
    this.baseLeafGeo.dispose();
    this.baseRosetteGeo.dispose();
    for (let i = 0; i < 3; i++) {
      this.fishGeos[i].dispose();
      this.baseFishGeos[i].dispose();
      this.fishMats[i].dispose();
    }
    this.floraFlatMat.dispose();
    this.floraRosetteMat.dispose();
    this.floraAtlas.dispose();
    this.fishAtlas.dispose();
  }
}
