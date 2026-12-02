/**
 * Dual-layer endless terrain, river, and instanced vegetation chunk streaming manager:
 * - Detail layer (160m chunks): high-resolution terrain + connected river + instanced botanical vegetation
 * - Macro horizon layer (640m chunks): 5x extended world generation (~3.8 - 5.1 km radius) with
 *   towering mountain ranges and continuous river ribbons dissolving seamlessly into the sky
 * - Smooth per-chunk atmospheric emergence for newly streamed outer/macro chunks using
 *   lightweight shader variants that share the compiled WebGLProgram and auto-swap back to
 *   the single shared material once settled (fade === 1.0)
 * - Automatically hides macro tiles once all 16 covering detail tiles are resident
 * - Bounded Web Worker pool, bounded GPU uploads per frame, and strict LRU eviction with full disposal
 */

import * as THREE from 'three';
import { CHUNK_SIZE, getCoffeeShopSites, sampleRiverAtZ } from '../world/math';
import { createCoffeeShopGeometries } from '../world/coffeeShopGeometry';
import { createCoffeeShopMaterial, type SharedLightingUniforms } from './shaders';
import {
  MACRO_CHUNK_SIZE,
  type ChunkJobRequest,
  type ChunkJobResponse,
  type ChunkLod,
  type VegetationSpeciesData,
} from '../world/chunkWorker';
import type { VegetationGeometrySet } from '../world/vegetationGeometry';
import type { BoulderGeometrySet, BoulderVariantData } from '../world/boulderGeometry';
import type { QualityConfig } from './qualityManager';

export interface ActiveChunkRecord {
  key: string;
  cx: number;
  cz: number;
  lod: ChunkLod;
  isMacro: boolean;
  chunkSize: number;
  fade: number;
  inView: boolean;
  vegVisible: boolean;
  boulderVisible: boolean;
  lastTouchedFrame: number;
  terrainGroup: THREE.Group;
  terrainMesh: THREE.Mesh;
  riverMesh: THREE.Mesh | null;
  vegMeshes: THREE.InstancedMesh[];
  boulderMeshes: THREE.InstancedMesh[];
  coffeeShop: THREE.Mesh | null;
  fadeTerrainMat: THREE.ShaderMaterial | null;
  fadeRiverMat: THREE.ShaderMaterial | null;
  vegInstanceCount: number;
  boulderInstanceCount: number;
  boundingSphere: THREE.Sphere;
  minY: number;
  maxY: number;
}

interface PendingJob {
  key: string;
  cx: number;
  cz: number;
  lod: ChunkLod;
  isMacro: boolean;
  priority: number;
}

export interface StreamerStats {
  activeChunks: number;
  detailChunks: number;
  macroChunks: number;
  detailLodCounts: [number, number, number];
  maxCachedChunks: number;
  queueLength: number;
  inFlightJobs: number;
  visibleInstances: number;
  visibleChunks: number;
}

/**
 * Resolve target LOD for a detail chunk.
 * When `maxLod` is true, every chunk is locked to LOD 0 with zero distance-based
 * upgrade/downgrade or hysteresis logic.
 */
export function resolveDetailChunkLod(
  distCam: number,
  existingLod: ChunkLod | null,
  config: Pick<QualityConfig, 'nearLodDist' | 'midLodDist'>,
  maxLod: boolean,
): ChunkLod {
  if (maxLod) {
    return 0;
  }

  const targetLod: ChunkLod =
    distCam <= config.nearLodDist ? 0 : distCam <= config.midLodDist ? 1 : 2;

  if (existingLod !== null) {
    if (existingLod === targetLod) return existingLod;
    if (
      targetLod > existingLod &&
      distCam < (existingLod === 0 ? config.nearLodDist + 75 : config.midLodDist + 95)
    ) {
      return existingLod;
    }
  }

  return targetLod;
}

/**
 * Resolve target LOD for a macro horizon chunk (0 = Max LOD, 2 = standard horizon LOD).
 */
export function resolveMacroChunkLod(maxLod: boolean): ChunkLod {
  return maxLod ? 0 : 2;
}

/**
 * Pure visibility resolver for per-chunk instanced vegetation and boulders.
 * Keeps granite boulders visible when vegetation rendering is toggled OFF.
 */
export function resolveChunkPropVisibility(
  inView: boolean,
  distCam: number,
  detailRadius: number,
  chunkSize: number,
  vegetationEnabled: boolean,
): { vegVisible: boolean; boulderVisible: boolean } {
  const withinPropDist = inView && distCam <= (detailRadius + 0.15) * chunkSize;
  return {
    vegVisible: withinPropDist && vegetationEnabled,
    boulderVisible: withinPropDist,
  };
}

const _mat = new THREE.Matrix4();
const _quat = new THREE.Quaternion();
const _euler = new THREE.Euler();
const _pos = new THREE.Vector3();
const _scale = new THREE.Vector3();
const _color = new THREE.Color();
const _frustum = new THREE.Frustum();
const _projScreenMat = new THREE.Matrix4();
const _worldSphere = new THREE.Sphere();

function detailKey(cx: number, cz: number): string {
  return `d:${cx},${cz}`;
}

function macroKey(mx: number, mz: number): string {
  return `m:${mx},${mz}`;
}

/**
 * Lightweight temporary material variant for a single fading-in chunk.
 * Shares every lighting/texture/shadow uniform object by reference AND reuses
 * the exact same compiled WebGLProgram from Three.js programCache; only uChunkFade is unique.
 */
function createFadingVariant(
  base: THREE.ShaderMaterial,
  initialFade: number,
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    glslVersion: base.glslVersion,
    side: base.side,
    transparent: base.transparent,
    blending: base.blending,
    depthWrite: base.depthWrite,
    depthTest: base.depthTest,
    polygonOffset: base.polygonOffset,
    polygonOffsetFactor: base.polygonOffsetFactor,
    polygonOffsetUnits: base.polygonOffsetUnits,
    vertexShader: base.vertexShader,
    fragmentShader: base.fragmentShader,
    uniforms: {
      ...base.uniforms,
      uChunkFade: { value: initialFade },
    },
  });
}

export class ChunkStreamer {
  private opaqueGroup: THREE.Group;
  private riverGroup: THREE.Group;
  private terrainMaterial: THREE.ShaderMaterial;
  private macroTerrainMaterial: THREE.ShaderMaterial;
  private foliageMaterial: THREE.ShaderMaterial;
  private boulderMaterial: THREE.ShaderMaterial;
  private riverMaterial: THREE.ShaderMaterial;
  private macroRiverMaterial: THREE.ShaderMaterial;
  private vegGeos: VegetationGeometrySet;
  private boulderGeos: BoulderGeometrySet;
  private coffeeShopGeos: THREE.BufferGeometry[];
  private coffeeShopMaterial: THREE.ShaderMaterial;

  private workers: Worker[] = [];
  private workerBusy: boolean[] = [];
  private seedNum: number;
  private epoch = 1;
  private nextJobId = 1;
  private frameCounter = 0;

  private detailChunks = new Map<string, ActiveChunkRecord>();
  private macroChunks = new Map<string, ActiveChunkRecord>();
  private inFlightKeys = new Map<string, ChunkLod>();
  private uploadQueue: ChunkJobResponse[] = [];
  private pendingRequests: PendingJob[] = [];

  private originOffsetX = 0;
  private originOffsetZ = 0;
  private lastCamWx = 0;
  private lastCamWz = 0;
  private safeMacroInnerRadius = 0;
  private visibleInstances = 0;
  private visibleChunks = 0;
  private latestDensityScale = 0.75;
  private maxLod = false;
  private vegetationEnabled = true;

  constructor(
    opaqueGroup: THREE.Group,
    riverGroup: THREE.Group,
    terrainMaterial: THREE.ShaderMaterial,
    macroTerrainMaterial: THREE.ShaderMaterial,
    foliageMaterial: THREE.ShaderMaterial,
    boulderMaterial: THREE.ShaderMaterial,
    riverMaterial: THREE.ShaderMaterial,
    macroRiverMaterial: THREE.ShaderMaterial,
    vegGeos: VegetationGeometrySet,
    boulderGeos: BoulderGeometrySet,
    seedNum: number,
    isSoftwareGl: boolean,
    lighting: SharedLightingUniforms,
  ) {
    this.opaqueGroup = opaqueGroup;
    this.riverGroup = riverGroup;
    this.terrainMaterial = terrainMaterial;
    this.macroTerrainMaterial = macroTerrainMaterial;
    this.foliageMaterial = foliageMaterial;
    this.boulderMaterial = boulderMaterial;
    this.riverMaterial = riverMaterial;
    this.macroRiverMaterial = macroRiverMaterial;
    this.vegGeos = vegGeos;
    this.boulderGeos = boulderGeos;
    this.seedNum = seedNum;
    this.coffeeShopGeos = createCoffeeShopGeometries(seedNum);
    this.coffeeShopMaterial = createCoffeeShopMaterial(lighting);

    // Off-thread worker pool keeps both detail and 5x macro mountain streaming fast
    const workerCount = isSoftwareGl
      ? 3
      : Math.min(4, Math.max(2, (navigator.hardwareConcurrency || 4) >> 1));

    for (let i = 0; i < workerCount; i++) {
      const worker = new Worker(new URL('../world/chunkWorker.ts', import.meta.url), {
        type: 'module',
      });
      worker.onmessage = (e: MessageEvent<ChunkJobResponse>) => this.onWorkerMessage(i, e.data);
      this.workers.push(worker);
      this.workerBusy.push(false);
    }
  }

  public setSeed(seedNum: number, originX: number, originZ: number): void {
    if (this.seedNum !== seedNum) {
      for (const geometry of this.coffeeShopGeos) geometry.dispose();
      this.coffeeShopGeos = createCoffeeShopGeometries(seedNum);
    }
    this.seedNum = seedNum;
    this.epoch++;
    this.frameCounter = 0;
    this.originOffsetX = originX;
    this.originOffsetZ = originZ;

    this.uploadQueue.length = 0;
    this.pendingRequests.length = 0;
    this.inFlightKeys.clear();

    for (const chunk of this.detailChunks.values()) {
      this.disposeChunkRecord(chunk);
    }
    this.detailChunks.clear();

    for (const chunk of this.macroChunks.values()) {
      this.disposeChunkRecord(chunk);
    }
    this.macroChunks.clear();
  }

  public rebaseOrigin(newOriginX: number, newOriginZ: number): void {
    this.originOffsetX = newOriginX;
    this.originOffsetZ = newOriginZ;

    const shiftMap = (map: Map<string, ActiveChunkRecord>) => {
      for (const chunk of map.values()) {
        const relX = chunk.cx * chunk.chunkSize - this.originOffsetX;
        const relZ = chunk.cz * chunk.chunkSize - this.originOffsetZ;
        chunk.terrainGroup.position.set(relX, 0, relZ);
        if (chunk.riverMesh) {
          chunk.riverMesh.position.set(relX, 0, relZ);
        }
      }
    };
    shiftMap(this.detailChunks);
    shiftMap(this.macroChunks);
  }

  public isChunkReadyAt(wx: number, wz: number): boolean {
    const cx = Math.floor(wx / CHUNK_SIZE);
    const cz = Math.floor(wz / CHUNK_SIZE);
    return this.detailChunks.has(detailKey(cx, cz));
  }

  public getSafeMacroInnerRadius(): number {
    return this.safeMacroInnerRadius;
  }

  public isMaxLod(): boolean {
    return this.maxLod;
  }

  public setMaxLod(enabled: boolean): void {
    if (this.maxLod === enabled) return;
    this.maxLod = enabled;
    if (enabled) {
      // Drop any queued lower-LOD responses so chunks never downgrade after Max LOD is enabled
      this.uploadQueue = this.uploadQueue.filter((resp) => resp.lod === 0);
    }
  }

  public isVegetationEnabled(): boolean {
    return this.vegetationEnabled;
  }

  public setVegetationEnabled(enabled: boolean): void {
    const next = Boolean(enabled);
    if (this.vegetationEnabled === next) return;
    this.vegetationEnabled = next;
    for (const chunk of this.detailChunks.values()) {
      chunk.vegVisible = chunk.boulderVisible && next;
      for (let i = 0; i < chunk.vegMeshes.length; i++) {
        chunk.vegMeshes[i].visible = chunk.vegVisible;
      }
    }
  }

  private isMacroFullyCoveredByDetail(mx: number, mz: number): boolean {
    const baseCx = mx * 4;
    const baseCz = mz * 4;
    for (let dz = 0; dz < 4; dz++) {
      for (let dx = 0; dx < 4; dx++) {
        const d = this.detailChunks.get(detailKey(baseCx + dx, baseCz + dz));
        if (!d || d.fade < 0.99) return false;
      }
    }
    return true;
  }

  /**
   * Plan dual-layer streaming (160m detail + 640m macro 5x range), dispatch workers,
   * process bounded GPU uploads, advance smooth atmospheric birth fades, evict LRU caches,
   * and perform frustum + coverage culling.
   */
  public update(
    worldCamX: number,
    worldCamZ: number,
    velX: number,
    velZ: number,
    camera: THREE.PerspectiveCamera,
    config: QualityConfig,
    dt: number,
  ): void {
    this.frameCounter++;
    this.lastCamWx = worldCamX;
    this.lastCamWz = worldCamZ;

    const speed = Math.hypot(velX, velZ);
    const dirX = speed > 1 ? velX / speed : 0;
    const dirZ = speed > 1 ? velZ / speed : -1;
    const prefetchLead = Math.min(280, speed * 3.2);
    const focusX = worldCamX + dirX * prefetchLead;
    const focusZ = worldCamZ + dirZ * prefetchLead;

    this.pendingRequests.length = 0;

    // ------------------------------------------------------------------
    // 1A. Detail 160m chunks around camera
    // ------------------------------------------------------------------
    const camCx = Math.floor(worldCamX / CHUNK_SIZE);
    const camCz = Math.floor(worldCamZ / CHUNK_SIZE);
    const detailRadius = config.viewRadiusChunks;
    let nearestMissingDetailDist = (detailRadius + 0.45) * CHUNK_SIZE;

    for (let dz = -detailRadius; dz <= detailRadius; dz++) {
      for (let dx = -detailRadius; dx <= detailRadius; dx++) {
        const cx = camCx + dx;
        const cz = camCz + dz;
        const centerWx = (cx + 0.5) * CHUNK_SIZE;
        const centerWz = (cz + 0.5) * CHUNK_SIZE;

        const distCam = Math.hypot(centerWx - worldCamX, centerWz - worldCamZ);
        if (distCam > (detailRadius + 0.65) * CHUNK_SIZE) continue;

        const key = detailKey(cx, cz);
        const existing = this.detailChunks.get(key);
        const targetLod = resolveDetailChunkLod(
          distCam,
          existing ? existing.lod : null,
          config,
          this.maxLod,
        );

        if (existing) {
          existing.lastTouchedFrame = this.frameCounter;
          if (existing.lod === targetLod) continue;
        } else if (distCam < nearestMissingDetailDist) {
          nearestMissingDetailDist = distCam;
        }

        const inFlightLod = this.inFlightKeys.get(key);
        if (inFlightLod !== undefined && inFlightLod === targetLod) continue;

        const distFocus = Math.hypot(centerWx - focusX, centerWz - focusZ);
        const riverSample = sampleRiverAtZ(centerWz, this.seedNum);
        const riverBonus = Math.abs(centerWx - riverSample.centerX) < 180 ? -90 : 0;
        const missingPenalty = existing ? (this.maxLod ? 30 : 320) : 0;
        const priority = Math.min(distCam, distFocus * 0.85) + riverBonus + missingPenalty;

        this.pendingRequests.push({ key, cx, cz, lod: targetLod, isMacro: false, priority });
      }
    }

    // Safe radial distance inside which 100% of detail chunks are resident (cleanly clips macro underneath)
    this.safeMacroInnerRadius = Math.max(0, nearestMissingDetailDist - CHUNK_SIZE * 0.86);

    // ------------------------------------------------------------------
    // 1B. Macro 640m horizon chunks (5x generation range out to ~4 - 5 km)
    // ------------------------------------------------------------------
    const camMx = Math.floor(worldCamX / MACRO_CHUNK_SIZE);
    const camMz = Math.floor(worldCamZ / MACRO_CHUNK_SIZE);
    const macroRadius = config.macroRadiusChunks;
    const maxMacroDist = (macroRadius + 0.55) * MACRO_CHUNK_SIZE;

    for (let dz = -macroRadius; dz <= macroRadius; dz++) {
      for (let dx = -macroRadius; dx <= macroRadius; dx++) {
        const mx = camMx + dx;
        const mz = camMz + dz;
        const centerWx = (mx + 0.5) * MACRO_CHUNK_SIZE;
        const centerWz = (mz + 0.5) * MACRO_CHUNK_SIZE;

        const vx = centerWx - worldCamX;
        const vz = centerWz - worldCamZ;
        const distCam = Math.hypot(vx, vz);
        if (distCam > maxMacroDist) continue;

        const key = macroKey(mx, mz);
        const macroTargetLod = resolveMacroChunkLod(this.maxLod);
        const existing = this.macroChunks.get(key);
        if (existing) {
          existing.lastTouchedFrame = this.frameCounter;
          if (existing.lod === macroTargetLod) continue;
        }

        if (this.isMacroFullyCoveredByDetail(mx, mz)) continue;
        const inFlightMacroLod = this.inFlightKeys.get(key);
        if (inFlightMacroLod !== undefined && inFlightMacroLod === macroTargetLod) continue;

        const forwardDot = distCam > 1 ? (vx * dirX + vz * dirZ) / distCam : 1;
        const forwardBias = forwardDot > 0.1 ? -260 * forwardDot : 220;
        const upgradePenalty = existing ? 260 : 0;
        const priority = 240 + distCam * 0.11 + forwardBias + upgradePenalty;

        this.pendingRequests.push({
          key,
          cx: mx,
          cz: mz,
          lod: macroTargetLod,
          isMacro: true,
          priority,
        });
      }
    }

    this.pendingRequests.sort((a, b) => a.priority - b.priority);
    this.latestDensityScale = config.vegetationDensity;

    // 2. Dispatch idle workers
    this.dispatchIdleWorkers();

    // 3. Process bounded GPU uploads per frame (boost throughput during bootstrap or Max LOD upgrade sweep)
    let hasLowerLodDetail = false;
    if (this.maxLod) {
      for (const chunk of this.detailChunks.values()) {
        if (chunk.lod !== 0) {
          hasLowerLodDetail = true;
          break;
        }
      }
    }
    const bootstrapping =
      this.detailChunks.size < 65 || this.macroChunks.size < 70 || hasLowerLodDetail;
    const uploadLimit = bootstrapping ? 24 : config.maxUploadsPerFrame + 2;
    let uploadsDone = 0;
    while (this.uploadQueue.length > 0 && uploadsDone < uploadLimit) {
      const resp = this.uploadQueue.shift()!;
      if (resp.epoch !== this.epoch) continue;
      this.uploadChunkToGpu(resp);
      uploadsDone++;
    }

    // 4. Advance smooth atmospheric emergence on newly streamed outer chunks & release fade variants once settled
    const fadeRate = Math.max(0.03, dt / 0.95);
    const stepChunkFade = (chunk: ActiveChunkRecord) => {
      if (chunk.fade < 1.0) {
        chunk.fade = Math.min(1.0, chunk.fade + fadeRate);
        if (chunk.fade >= 0.999) {
          chunk.fade = 1.0;
          if (chunk.fadeTerrainMat) {
            chunk.terrainMesh.material = chunk.isMacro
              ? this.macroTerrainMaterial
              : this.terrainMaterial;
            chunk.fadeTerrainMat.dispose();
            chunk.fadeTerrainMat = null;
          }
          if (chunk.fadeRiverMat && chunk.riverMesh) {
            chunk.riverMesh.material = chunk.isMacro
              ? this.macroRiverMaterial
              : this.riverMaterial;
            chunk.fadeRiverMat.dispose();
            chunk.fadeRiverMat = null;
          }
        } else {
          if (chunk.fadeTerrainMat) {
            chunk.fadeTerrainMat.uniforms.uChunkFade.value = chunk.fade;
          }
          if (chunk.fadeRiverMat) {
            chunk.fadeRiverMat.uniforms.uChunkFade.value = chunk.fade;
          }
        }
      }
    };
    for (const chunk of this.detailChunks.values()) stepChunkFade(chunk);
    for (const chunk of this.macroChunks.values()) stepChunkFade(chunk);

    // 5. Enforce bounded LRU cache eviction independently for detail & macro layers
    this.evictLru(this.detailChunks, config.maxCachedChunks, worldCamX, worldCamZ);
    this.evictLru(this.macroChunks, config.maxMacroChunks, worldCamX, worldCamZ);

    // 6. Frustum, distance & detail-coverage visibility culling
    _projScreenMat.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    _frustum.setFromProjectionMatrix(_projScreenMat);

    const maxDetailVisDist = (detailRadius + 0.95) * CHUNK_SIZE;
    const maxMacroVisDist = (macroRadius + 0.9) * MACRO_CHUNK_SIZE;
    let visInst = 0;
    let visChunks = 0;

    for (const chunk of this.detailChunks.values()) {
      const relX = chunk.cx * CHUNK_SIZE - this.originOffsetX;
      const relZ = chunk.cz * CHUNK_SIZE - this.originOffsetZ;
      _worldSphere.center.set(
        relX + CHUNK_SIZE * 0.5,
        (chunk.minY + chunk.maxY) * 0.5,
        relZ + CHUNK_SIZE * 0.5,
      );
      _worldSphere.radius = chunk.boundingSphere.radius;

      const distCam = Math.hypot(
        (chunk.cx + 0.5) * CHUNK_SIZE - worldCamX,
        (chunk.cz + 0.5) * CHUNK_SIZE - worldCamZ,
      );

      const inView = distCam <= maxDetailVisDist && _frustum.intersectsSphere(_worldSphere);
      chunk.inView = inView;
      chunk.terrainGroup.visible = inView;
      if (chunk.riverMesh) {
        chunk.riverMesh.visible = inView;
      }

      const propVis = resolveChunkPropVisibility(
        inView,
        distCam,
        detailRadius,
        CHUNK_SIZE,
        this.vegetationEnabled,
      );
      chunk.vegVisible = propVis.vegVisible;
      chunk.boulderVisible = propVis.boulderVisible;
      if (inView) {
        visChunks++;
        for (let i = 0; i < chunk.vegMeshes.length; i++) {
          chunk.vegMeshes[i].visible = propVis.vegVisible;
        }
        for (let i = 0; i < chunk.boulderMeshes.length; i++) {
          chunk.boulderMeshes[i].visible = propVis.boulderVisible;
        }
        if (propVis.vegVisible) {
          visInst += chunk.vegInstanceCount;
        }
        if (propVis.boulderVisible) {
          visInst += chunk.boulderInstanceCount;
        }
      }
    }

    for (const chunk of this.macroChunks.values()) {
      if (this.isMacroFullyCoveredByDetail(chunk.cx, chunk.cz)) {
        chunk.inView = false;
        chunk.terrainGroup.visible = false;
        if (chunk.riverMesh) chunk.riverMesh.visible = false;
        continue;
      }

      const relX = chunk.cx * MACRO_CHUNK_SIZE - this.originOffsetX;
      const relZ = chunk.cz * MACRO_CHUNK_SIZE - this.originOffsetZ;
      _worldSphere.center.set(
        relX + MACRO_CHUNK_SIZE * 0.5,
        (chunk.minY + chunk.maxY) * 0.5,
        relZ + MACRO_CHUNK_SIZE * 0.5,
      );
      _worldSphere.radius = chunk.boundingSphere.radius;

      const distCam = Math.hypot(
        (chunk.cx + 0.5) * MACRO_CHUNK_SIZE - worldCamX,
        (chunk.cz + 0.5) * MACRO_CHUNK_SIZE - worldCamZ,
      );

      const inView = distCam <= maxMacroVisDist && _frustum.intersectsSphere(_worldSphere);
      chunk.inView = inView;
      chunk.terrainGroup.visible = inView;
      if (chunk.riverMesh) {
        chunk.riverMesh.visible = inView;
      }
      if (inView) {
        visChunks++;
      }
    }

    this.visibleInstances = visInst;
    this.visibleChunks = visChunks;
  }

  private evictLru(
    map: Map<string, ActiveChunkRecord>,
    maxCount: number,
    worldCamX: number,
    worldCamZ: number,
  ): void {
    if (map.size <= maxCount) return;

    const candidates: ActiveChunkRecord[] = [];
    for (const chunk of map.values()) {
      if (chunk.lastTouchedFrame < this.frameCounter) {
        candidates.push(chunk);
      }
    }
    candidates.sort((a, b) => {
      if (a.lastTouchedFrame !== b.lastTouchedFrame) {
        return a.lastTouchedFrame - b.lastTouchedFrame;
      }
      const da = Math.hypot(
        (a.cx + 0.5) * a.chunkSize - worldCamX,
        (a.cz + 0.5) * a.chunkSize - worldCamZ,
      );
      const db = Math.hypot(
        (b.cx + 0.5) * b.chunkSize - worldCamX,
        (b.cz + 0.5) * b.chunkSize - worldCamZ,
      );
      return db - da;
    });

    let toEvict = map.size - maxCount;
    for (let i = 0; i < candidates.length && toEvict > 0; i++) {
      const victim = candidates[i];
      map.delete(victim.key);
      this.disposeChunkRecord(victim);
      toEvict--;
    }
  }

  /**
   * Prepare materials & visibility for near sun shadow pass (detail terrain + canopy within shadowRadius),
   * and restore exact frustum visibility (`chunk.inView` / `chunk.vegVisible`) afterwards.
   */
  public setShadowPassMode(
    enabled: boolean,
    shadowTerrainMat: THREE.ShaderMaterial,
    shadowFoliageMat: THREE.ShaderMaterial,
    shadowBoulderMat: THREE.ShaderMaterial,
    camRelX: number,
    camRelZ: number,
    shadowRadius: number,
  ): void {
    const maxDist = shadowRadius + CHUNK_SIZE * 1.1;

    for (const chunk of this.detailChunks.values()) {
      if (enabled) {
        const relX = chunk.cx * CHUNK_SIZE - this.originOffsetX + CHUNK_SIZE * 0.5;
        const relZ = chunk.cz * CHUNK_SIZE - this.originOffsetZ + CHUNK_SIZE * 0.5;
        const inShadowBox = Math.hypot(relX - camRelX, relZ - camRelZ) <= maxDist;
        chunk.terrainGroup.visible = inShadowBox;
        if (inShadowBox) {
          chunk.terrainMesh.material = shadowTerrainMat;
          if (chunk.coffeeShop) chunk.coffeeShop.material = shadowTerrainMat;
          for (let i = 0; i < chunk.vegMeshes.length; i++) {
            chunk.vegMeshes[i].visible = this.vegetationEnabled;
            chunk.vegMeshes[i].material = shadowFoliageMat;
          }
          for (let i = 0; i < chunk.boulderMeshes.length; i++) {
            chunk.boulderMeshes[i].visible = true;
            chunk.boulderMeshes[i].material = shadowBoulderMat;
          }
        }
      } else {
        chunk.terrainGroup.visible = chunk.inView;
        chunk.terrainMesh.material = chunk.fadeTerrainMat ?? this.terrainMaterial;
        if (chunk.coffeeShop) chunk.coffeeShop.material = this.coffeeShopMaterial;
        for (let i = 0; i < chunk.vegMeshes.length; i++) {
          chunk.vegMeshes[i].visible = chunk.vegVisible && this.vegetationEnabled;
          chunk.vegMeshes[i].material = this.foliageMaterial;
        }
        for (let i = 0; i < chunk.boulderMeshes.length; i++) {
          chunk.boulderMeshes[i].visible = chunk.boulderVisible;
          chunk.boulderMeshes[i].material = this.boulderMaterial;
        }
      }
    }

    for (const chunk of this.macroChunks.values()) {
      chunk.terrainGroup.visible = enabled ? false : chunk.inView;
    }
  }

  /**
   * Prepare materials & visibility for broad mountain-scale shadow pass (+/-1.75 km):
   * renders BOTH detail terrain and macro mountain ranges (terrain-only, hiding instanced foliage for speed)
   * so mountains cast watertight shadows and completely occlude god rays!
   */
  public setMountainShadowPassMode(
    enabled: boolean,
    shadowTerrainMat: THREE.ShaderMaterial,
    anchorRelX: number,
    anchorRelZ: number,
    mountainRadius: number,
  ): void {
    const maxDetailDist = mountainRadius + CHUNK_SIZE * 1.4;
    const maxMacroDist = mountainRadius + MACRO_CHUNK_SIZE * 2.0;

    for (const chunk of this.detailChunks.values()) {
      if (chunk.coffeeShop) {
        chunk.coffeeShop.visible = !enabled;
        if (!enabled) chunk.coffeeShop.material = this.coffeeShopMaterial;
      }
      if (enabled) {
        const relX = chunk.cx * CHUNK_SIZE - this.originOffsetX + CHUNK_SIZE * 0.5;
        const relZ = chunk.cz * CHUNK_SIZE - this.originOffsetZ + CHUNK_SIZE * 0.5;
        const inRange = Math.hypot(relX - anchorRelX, relZ - anchorRelZ) <= maxDetailDist;
        chunk.terrainGroup.visible = inRange;
        if (inRange) {
          chunk.terrainMesh.material = shadowTerrainMat;
          for (let i = 0; i < chunk.vegMeshes.length; i++) {
            chunk.vegMeshes[i].visible = false;
          }
          for (let i = 0; i < chunk.boulderMeshes.length; i++) {
            chunk.boulderMeshes[i].visible = false;
          }
        }
      } else {
        chunk.terrainGroup.visible = chunk.inView;
        chunk.terrainMesh.material = chunk.fadeTerrainMat ?? this.terrainMaterial;
        for (let i = 0; i < chunk.vegMeshes.length; i++) {
          chunk.vegMeshes[i].visible = chunk.vegVisible && this.vegetationEnabled;
          chunk.vegMeshes[i].material = this.foliageMaterial;
        }
        for (let i = 0; i < chunk.boulderMeshes.length; i++) {
          chunk.boulderMeshes[i].visible = chunk.boulderVisible;
          chunk.boulderMeshes[i].material = this.boulderMaterial;
        }
      }
    }

    for (const chunk of this.macroChunks.values()) {
      if (enabled) {
        const relX = chunk.cx * MACRO_CHUNK_SIZE - this.originOffsetX + MACRO_CHUNK_SIZE * 0.5;
        const relZ = chunk.cz * MACRO_CHUNK_SIZE - this.originOffsetZ + MACRO_CHUNK_SIZE * 0.5;
        const inRange = Math.hypot(relX - anchorRelX, relZ - anchorRelZ) <= maxMacroDist;
        chunk.terrainGroup.visible = inRange;
        if (inRange) {
          chunk.terrainMesh.material = shadowTerrainMat;
        }
      } else {
        chunk.terrainGroup.visible = chunk.inView;
        chunk.terrainMesh.material = chunk.fadeTerrainMat ?? this.macroTerrainMaterial;
      }
    }
  }

  private dispatchIdleWorkers(): void {
    const bootstrapping = this.detailChunks.size < 65 || this.macroChunks.size < 70;
    const queueCap = bootstrapping ? 48 : 16;
    for (let w = 0; w < this.workers.length; w++) {
      if (this.workerBusy[w]) continue;
      if (this.uploadQueue.length >= queueCap) break;

      while (this.pendingRequests.length > 0) {
        const job = this.pendingRequests.shift()!;
        const inFlightLod = this.inFlightKeys.get(job.key);
        if (inFlightLod !== undefined && inFlightLod === job.lod) continue;

        const targetMap = job.isMacro ? this.macroChunks : this.detailChunks;
        const existing = targetMap.get(job.key);
        if (existing && existing.lod === job.lod) continue;

        this.workerBusy[w] = true;
        this.inFlightKeys.set(job.key, job.lod);
        const payload: ChunkJobRequest = {
          jobId: this.nextJobId++,
          epoch: this.epoch,
          seedNum: this.seedNum,
          cx: job.cx,
          cz: job.cz,
          lod: job.lod,
          isMacro: job.isMacro,
          densityScale: this.latestDensityScale,
        };
        this.workers[w].postMessage(payload);
        break;
      }
    }
  }

  private onWorkerMessage(workerIndex: number, data: ChunkJobResponse): void {
    this.workerBusy[workerIndex] = false;
    const key = data.isMacro ? macroKey(data.cx, data.cz) : detailKey(data.cx, data.cz);
    this.inFlightKeys.delete(key);

    if (data.epoch === this.epoch) {
      this.uploadQueue.push(data);
    }
    this.dispatchIdleWorkers();
  }

  private createInstancedMeshFromData(
    baseGeo: THREE.BufferGeometry,
    data: VegetationSpeciesData,
  ): THREE.InstancedMesh | null {
    if (data.count <= 0) return null;

    const mesh = new THREE.InstancedMesh(baseGeo, this.foliageMaterial, data.count);
    mesh.frustumCulled = false;

    const arr = data.transforms;
    for (let i = 0; i < data.count; i++) {
      const o = i * 9;
      _pos.set(arr[o], arr[o + 1], arr[o + 2]);
      const sc = arr[o + 3];
      const rotY = arr[o + 4];
      const lean = arr[o + 5];
      _euler.set(lean, rotY, lean * 0.5, 'YXZ');
      _quat.setFromEuler(_euler);
      _scale.set(sc, sc, sc);
      _mat.compose(_pos, _quat, _scale);
      mesh.setMatrixAt(i, _mat);

      _color.setRGB(arr[o + 6], arr[o + 7], arr[o + 8]);
      mesh.setColorAt(i, _color);
    }

    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    return mesh;
  }

  private createBoulderInstancedMesh(
    baseGeo: THREE.BufferGeometry,
    data: BoulderVariantData,
  ): THREE.InstancedMesh | null {
    if (data.count <= 0) return null;

    const mesh = new THREE.InstancedMesh(baseGeo, this.boulderMaterial, data.count);
    mesh.frustumCulled = false;

    const arr = data.transforms;
    for (let i = 0; i < data.count; i++) {
      const o = i * 10;
      _pos.set(arr[o], arr[o + 1], arr[o + 2]);
      _scale.set(arr[o + 3], arr[o + 4], arr[o + 5]);
      _euler.set(arr[o + 7], arr[o + 6], arr[o + 8], 'YXZ');
      _quat.setFromEuler(_euler);
      _mat.compose(_pos, _quat, _scale);
      mesh.setMatrixAt(i, _mat);

      // Pack [waterLevel, graniteTone, mossAmount] into unclamped Float32 instanceColor
      const waterLevel = arr[o + 9];
      const tone = 0.88 + ((i * 37) % 100) * 0.0028;
      const moss = 0.25 + ((i * 53) % 100) * 0.0065;
      _color.setRGB(waterLevel, tone, moss);
      mesh.setColorAt(i, _color);
    }

    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    return mesh;
  }

  private uploadChunkToGpu(resp: ChunkJobResponse): void {
    // Discard stale non-max-LOD worker responses once Max LOD is active
    if (this.maxLod && resp.lod !== 0) return;

    const chunkSize = resp.isMacro ? MACRO_CHUNK_SIZE : CHUNK_SIZE;
    const key = resp.isMacro ? macroKey(resp.cx, resp.cz) : detailKey(resp.cx, resp.cz);
    const targetMap = resp.isMacro ? this.macroChunks : this.detailChunks;

    const relX = resp.cx * chunkSize - this.originOffsetX;
    const relZ = resp.cz * chunkSize - this.originOffsetZ;

    const centerWx = (resp.cx + 0.5) * chunkSize;
    const centerWz = (resp.cz + 0.5) * chunkSize;
    const distFromCam = Math.hypot(centerWx - this.lastCamWx, centerWz - this.lastCamWz);

    const oldChunk = targetMap.get(key);
    // Smooth atmospheric mist fade-in ONLY for brand-new far horizon macro chunks (>1400m)
    // Never paint detail or near macro terrain with skyExact (prevents sky holes & floating trees!)
    const needsBirthFade = !oldChunk && resp.isMacro && distFromCam > 1400;
    const initialFade = oldChunk ? oldChunk.fade : needsBirthFade ? 0.0 : 1.0;

    const baseTerrainMat = resp.isMacro ? this.macroTerrainMaterial : this.terrainMaterial;
    const baseRiverMat = resp.isMacro ? this.macroRiverMaterial : this.riverMaterial;

    let fadeTerrainMat: THREE.ShaderMaterial | null = null;
    if (initialFade < 0.999) {
      fadeTerrainMat = createFadingVariant(baseTerrainMat, initialFade);
    }

    const terrainGeo = new THREE.BufferGeometry();
    terrainGeo.setAttribute('position', new THREE.BufferAttribute(resp.terrain.positions, 3));
    terrainGeo.setAttribute('normal', new THREE.BufferAttribute(resp.terrain.normals, 3));
    terrainGeo.setAttribute('aBiome', new THREE.BufferAttribute(resp.terrain.biomeData, 4));
    terrainGeo.setIndex(new THREE.BufferAttribute(resp.terrain.indices, 1));
    terrainGeo.computeBoundingSphere();

    const terrainMesh = new THREE.Mesh(terrainGeo, fadeTerrainMat ?? baseTerrainMat);
    terrainMesh.frustumCulled = false;
    terrainMesh.renderOrder = resp.isMacro ? 1 : 0;

    const terrainGroup = new THREE.Group();
    terrainGroup.position.set(relX, 0, relZ);
    terrainGroup.add(terrainMesh);

    const vegMeshes: THREE.InstancedMesh[] = [];
    const boulderMeshes: THREE.InstancedMesh[] = [];
    let vegInstanceCount = 0;
    let boulderInstanceCount = 0;
    let coffeeShop: THREE.Mesh | null = null;

    if (!resp.isMacro) {
      const sites = getCoffeeShopSites(this.seedNum);
      const siteIndex = sites.findIndex(site =>
        Math.floor(site.x / CHUNK_SIZE) === resp.cx && Math.floor(site.z / CHUNK_SIZE) === resp.cz);
      if (siteIndex >= 0) {
        const site = sites[siteIndex];
        coffeeShop = new THREE.Mesh(this.coffeeShopGeos[siteIndex], this.coffeeShopMaterial);
        coffeeShop.position.set(site.x - resp.cx * CHUNK_SIZE, site.groundY, site.z - resp.cz * CHUNK_SIZE);
        coffeeShop.rotation.y = Math.atan2(site.frontX, site.frontZ);
        terrainGroup.add(coffeeShop);
      }

      const broadleafGeo = this.vegGeos.broadleaf[resp.lod];
      const blMesh = this.createInstancedMeshFromData(broadleafGeo, resp.vegetation.broadleaf);
      if (blMesh) {
        blMesh.visible = this.vegetationEnabled;
        vegMeshes.push(blMesh);
        terrainGroup.add(blMesh);
        vegInstanceCount += resp.vegetation.broadleaf.count;
      }

      if (resp.lod <= 1 && resp.vegetation.palm.count > 0) {
        const palmMesh = this.createInstancedMeshFromData(
          this.vegGeos.palm[resp.lod === 0 ? 0 : 1],
          resp.vegetation.palm,
        );
        if (palmMesh) {
          palmMesh.visible = this.vegetationEnabled;
          vegMeshes.push(palmMesh);
          terrainGroup.add(palmMesh);
          vegInstanceCount += resp.vegetation.palm.count;
        }
      }

      if (resp.lod <= 1 && resp.vegetation.shrub.count > 0) {
        const shrubMesh = this.createInstancedMeshFromData(
          this.vegGeos.shrub[resp.lod === 0 ? 0 : 1],
          resp.vegetation.shrub,
        );
        if (shrubMesh) {
          shrubMesh.visible = this.vegetationEnabled;
          vegMeshes.push(shrubMesh);
          terrainGroup.add(shrubMesh);
          vegInstanceCount += resp.vegetation.shrub.count;
        }
      }

      if (resp.lod <= 1 && resp.vegetation.grass.count > 0) {
        const grassMesh = this.createInstancedMeshFromData(
          this.vegGeos.grass,
          resp.vegetation.grass,
        );
        if (grassMesh) {
          grassMesh.visible = this.vegetationEnabled;
          vegMeshes.push(grassMesh);
          terrainGroup.add(grassMesh);
          vegInstanceCount += resp.vegetation.grass.count;
        }
      }

      if (resp.lod <= 1 && resp.boulders) {
        const bVariants: Array<[THREE.BufferGeometry, BoulderVariantData]> = [
          [this.boulderGeos.variants[0], resp.boulders.riverSlab],
          [this.boulderGeos.variants[1], resp.boulders.bankMonolith],
          [this.boulderGeos.variants[2], resp.boulders.lowCluster],
        ];
        for (const [bGeo, bData] of bVariants) {
          const bMesh = this.createBoulderInstancedMesh(bGeo, bData);
          if (bMesh) {
            boulderMeshes.push(bMesh);
            terrainGroup.add(bMesh);
            boulderInstanceCount += bData.count;
          }
        }
      }
    }

    let riverMesh: THREE.Mesh | null = null;
    let fadeRiverMat: THREE.ShaderMaterial | null = null;
    if (resp.river.hasWater && resp.river.indices.length > 0) {
      if (initialFade < 0.999) {
        fadeRiverMat = createFadingVariant(baseRiverMat, initialFade);
      }
      const riverGeo = new THREE.BufferGeometry();
      riverGeo.setAttribute('position', new THREE.BufferAttribute(resp.river.positions, 3));
      riverGeo.setAttribute('aFlowData', new THREE.BufferAttribute(resp.river.flowData, 4));
      riverGeo.setAttribute('aDepthData', new THREE.BufferAttribute(resp.river.depthData, 2));
      riverGeo.setAttribute('aRiverUv', new THREE.BufferAttribute(resp.river.riverUv, 2));
      riverGeo.setIndex(new THREE.BufferAttribute(resp.river.indices, 1));
      riverGeo.computeBoundingSphere();
      riverMesh = new THREE.Mesh(riverGeo, fadeRiverMat ?? baseRiverMat);
      riverMesh.position.set(relX, 0, relZ);
      riverMesh.frustumCulled = false;
      riverMesh.renderOrder = resp.isMacro ? 1 : 0;
      this.riverGroup.add(riverMesh);
    }

    this.opaqueGroup.add(terrainGroup);

    if (oldChunk) {
      this.disposeChunkRecord(oldChunk);
    }

    const halfDiag = Math.hypot(
      chunkSize * 0.5,
      (resp.terrain.maxY - resp.terrain.minY) * 0.5 + 32,
      chunkSize * 0.5,
    );

    const record: ActiveChunkRecord = {
      key,
      cx: resp.cx,
      cz: resp.cz,
      lod: resp.lod,
      isMacro: resp.isMacro,
      chunkSize,
      fade: initialFade,
      inView: true,
      vegVisible: !resp.isMacro && this.vegetationEnabled,
      boulderVisible: !resp.isMacro,
      lastTouchedFrame: this.frameCounter,
      terrainGroup,
      terrainMesh,
      riverMesh,
      vegMeshes,
      boulderMeshes,
      coffeeShop,
      fadeTerrainMat,
      fadeRiverMat,
      vegInstanceCount,
      boulderInstanceCount,
      boundingSphere: new THREE.Sphere(new THREE.Vector3(), halfDiag),
      minY: resp.terrain.minY,
      maxY: resp.terrain.maxY,
    };

    targetMap.set(key, record);
  }

  private disposeChunkRecord(chunk: ActiveChunkRecord): void {
    this.opaqueGroup.remove(chunk.terrainGroup);
    chunk.terrainMesh.geometry.dispose();
    if (chunk.fadeTerrainMat) {
      chunk.fadeTerrainMat.dispose();
      chunk.fadeTerrainMat = null;
    }
    for (let i = 0; i < chunk.vegMeshes.length; i++) {
      chunk.vegMeshes[i].dispose();
    }
    for (let i = 0; i < chunk.boulderMeshes.length; i++) {
      chunk.boulderMeshes[i].dispose();
    }
    if (chunk.riverMesh) {
      this.riverGroup.remove(chunk.riverMesh);
      chunk.riverMesh.geometry.dispose();
    }
    if (chunk.fadeRiverMat) {
      chunk.fadeRiverMat.dispose();
      chunk.fadeRiverMat = null;
    }
  }

  public getStats(maxDetailChunks: number, maxMacroChunks: number): StreamerStats {
    const detailLodCounts: [number, number, number] = [0, 0, 0];
    for (const chunk of this.detailChunks.values()) {
      detailLodCounts[chunk.lod]++;
    }
    return {
      activeChunks: this.detailChunks.size + this.macroChunks.size,
      detailChunks: this.detailChunks.size,
      macroChunks: this.macroChunks.size,
      detailLodCounts,
      maxCachedChunks: maxDetailChunks + maxMacroChunks,
      queueLength: this.pendingRequests.length + this.uploadQueue.length,
      inFlightJobs: this.inFlightKeys.size,
      visibleInstances: this.visibleInstances,
      visibleChunks: this.visibleChunks,
    };
  }

  public dispose(): void {
    for (const worker of this.workers) {
      worker.terminate();
    }
    this.workers.length = 0;
    for (const chunk of this.detailChunks.values()) {
      this.disposeChunkRecord(chunk);
    }
    this.detailChunks.clear();
    for (const chunk of this.macroChunks.values()) {
      this.disposeChunkRecord(chunk);
    }
    this.macroChunks.clear();
    for (const geometry of this.coffeeShopGeos) geometry.dispose();
    this.coffeeShopMaterial.dispose();
  }
}
