/**
 * Web Worker for asynchronous procedural chunk generation:
 * - Detail chunks (160m): high-res terrain with beyond-border normals + edge skirts,
 *   connected river ribbon, and deterministic biome-masked vegetation instances.
 * - Macro horizon chunks (640m = 4x detail size): streams layered mountains and
 *   connected river corridor out to ~4.5 km (5x generation range) with fast worker budgets.
 */

import {
  CHUNK_SIZE,
  computeRiverCurvilinearUv,
  doesRegionContainSideWater,
  hash2i,
  mulberry32,
  sampleRiverAtZ,
  sampleTerrain,
  sampleTerrainNormal,
  sampleWaterSurfaceAt,
  smoothstep,
  type WaterSurfaceSample,
} from './math';
import { buildChunkBoulders, type ChunkBoulderData } from './boulderGeometry';

export const MACRO_CHUNK_SIZE = CHUNK_SIZE * 4; // 640m per macro chunk

export type ChunkLod = 0 | 1 | 2; // 0 = Near, 1 = Mid, 2 = Far (for detail chunks)

export interface ChunkJobRequest {
  jobId: number;
  epoch: number;
  seedNum: number;
  cx: number;
  cz: number;
  lod: ChunkLod;
  isMacro: boolean;
  densityScale: number;
}

export interface VegetationSpeciesData {
  /** Packed stride-9 floats per instance: [lx, y, lz, scale, rotY, lean, tintR, tintG, tintB] */
  transforms: Float32Array;
  count: number;
}

export interface ChunkJobResponse {
  jobId: number;
  epoch: number;
  cx: number;
  cz: number;
  lod: ChunkLod;
  isMacro: boolean;
  terrain: {
    positions: Float32Array;
    normals: Float32Array;
    biomeData: Float32Array; // vec4: moisture, gravelMask, rockStrata, aboveWater
    indices: Uint32Array;
    minY: number;
    maxY: number;
  };
  river: {
    positions: Float32Array;
    flowData: Float32Array; // vec4: tangentX, tangentZ, flowSpeed, constriction
    depthData: Float32Array; // vec2: bedDepth, shoreProximity
    riverUv: Float32Array; // vec2: signedAcrossMeters, continuousDownstreamMeters
    indices: Uint32Array;
    hasWater: boolean;
  };
  vegetation: {
    broadleaf: VegetationSpeciesData;
    palm: VegetationSpeciesData;
    shrub: VegetationSpeciesData;
    grass: VegetationSpeciesData;
  };
  boulders: ChunkBoulderData;
}

const SEGMENTS_BY_LOD: Record<ChunkLod, number> = {
  0: 42,
  1: 24,
  2: 14,
};

function buildTerrainGeometry(
  originX: number,
  originZ: number,
  chunkSize: number,
  seedNum: number,
  lod: ChunkLod,
  isMacro: boolean,
) {
  const segs = isMacro ? (lod === 0 ? 42 : 24) : SEGMENTS_BY_LOD[lod];
  const vertsPerSide = segs + 1;
  const gridVertCount = vertsPerSide * vertsPerSide;
  const skirtVertCount = vertsPerSide * 4;
  const totalVerts = gridVertCount + skirtVertCount;

  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  const biomeData = new Float32Array(totalVerts * 4);

  const step = chunkSize / segs;
  const normalStep = isMacro ? Math.max(4.0, step * 0.45) : Math.max(1.6, step * 0.5);

  let minY = Infinity;
  let maxY = -Infinity;

  for (let iz = 0; iz <= segs; iz++) {
    const lz = iz * step;
    const wz = originZ + lz;
    for (let ix = 0; ix <= segs; ix++) {
      const lx = ix * step;
      const wx = originX + lx;
      const idx = iz * vertsPerSide + ix;

      const t = sampleTerrain(wx, wz, seedNum);
      const [nx, ny, nz] = sampleTerrainNormal(wx, wz, seedNum, normalStep);
      const aboveWater = t.height - t.waterLevel;
      // Keep low banks & lakeside meadows aligned near water level on macro chunks; sink high cliffs to avoid chord poke-through
      const macroCliffFactor = smoothstep(2.8, 20.0, aboveWater);
      const macroYBias = isMacro ? -8.5 * macroCliffFactor - 0.26 : 0.0;
      const steepPush = isMacro ? (1.0 - ny) * 14.0 * macroCliffFactor : 0.0;
      let y = t.height + macroYBias - steepPush;
      if (isMacro && (t.riverDist < t.riverHalfWidth * 0.95 || t.anyWaterShoreProx < 0.92)) {
        y = Math.min(y, t.waterLevel - 3.8);
      } else if (!isMacro && lod >= 1 && t.anyWaterShoreProx < 0.80) {
        // Keep coarse LOD1/LOD2 vertices strictly submerged inside river, creeks & lakes without altering shoreline height
        y = Math.min(y, t.waterLevel - 0.95);
      }

      const p3 = idx * 3;
      positions[p3] = lx;
      positions[p3 + 1] = y;
      positions[p3 + 2] = lz;

      normals[p3] = nx;
      normals[p3 + 1] = ny;
      normals[p3 + 2] = nz;

      const b4 = idx * 4;
      biomeData[b4] = t.moisture;
      biomeData[b4 + 1] = t.gravelMask;
      biomeData[b4 + 2] = t.rockStrata;
      biomeData[b4 + 3] = t.height - t.waterLevel;

      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
  }

  // Deep edge skirts prevent any cracks across LOD or macro/detail boundaries
  const skirtDrop = isMacro ? 44.0 : lod === 2 ? 22.0 : 14.0;
  let skirtCursor = gridVertCount;

  const copyEdgeToSkirt = (gridIndex: number) => {
    const dst = skirtCursor++;
    const s3 = gridIndex * 3;
    const d3 = dst * 3;
    positions[d3] = positions[s3];
    positions[d3 + 1] = positions[s3 + 1] - skirtDrop;
    positions[d3 + 2] = positions[s3 + 2];

    normals[d3] = normals[s3];
    normals[d3 + 1] = normals[s3 + 1];
    normals[d3 + 2] = normals[s3 + 2];

    const s4 = gridIndex * 4;
    const d4 = dst * 4;
    biomeData[d4] = biomeData[s4];
    biomeData[d4 + 1] = biomeData[s4 + 1];
    biomeData[d4 + 2] = biomeData[s4 + 2];
    biomeData[d4 + 3] = biomeData[s4 + 3];
    return dst;
  };

  const northSkirtStart = skirtCursor;
  for (let ix = 0; ix <= segs; ix++) copyEdgeToSkirt(ix);

  const southSkirtStart = skirtCursor;
  for (let ix = 0; ix <= segs; ix++) copyEdgeToSkirt(segs * vertsPerSide + ix);

  const westSkirtStart = skirtCursor;
  for (let iz = 0; iz <= segs; iz++) copyEdgeToSkirt(iz * vertsPerSide);

  const eastSkirtStart = skirtCursor;
  for (let iz = 0; iz <= segs; iz++) copyEdgeToSkirt(iz * vertsPerSide + segs);

  const gridTriCount = segs * segs * 2;
  const skirtTriCount = segs * 4 * 2;
  const indices = new Uint32Array((gridTriCount + skirtTriCount) * 3);
  let iPtr = 0;

  for (let iz = 0; iz < segs; iz++) {
    for (let ix = 0; ix < segs; ix++) {
      const a = iz * vertsPerSide + ix;
      const b = a + 1;
      const c = a + vertsPerSide;
      const d = c + 1;

      indices[iPtr++] = a;
      indices[iPtr++] = c;
      indices[iPtr++] = b;

      indices[iPtr++] = b;
      indices[iPtr++] = c;
      indices[iPtr++] = d;
    }
  }

  for (let ix = 0; ix < segs; ix++) {
    const t0 = ix;
    const t1 = ix + 1;
    const b0 = northSkirtStart + ix;
    const b1 = northSkirtStart + ix + 1;
    indices[iPtr++] = t0;
    indices[iPtr++] = t1;
    indices[iPtr++] = b0;
    indices[iPtr++] = t1;
    indices[iPtr++] = b1;
    indices[iPtr++] = b0;
  }

  for (let ix = 0; ix < segs; ix++) {
    const t0 = segs * vertsPerSide + ix;
    const t1 = t0 + 1;
    const b0 = southSkirtStart + ix;
    const b1 = southSkirtStart + ix + 1;
    indices[iPtr++] = t0;
    indices[iPtr++] = b0;
    indices[iPtr++] = t1;
    indices[iPtr++] = t1;
    indices[iPtr++] = b0;
    indices[iPtr++] = b1;
  }

  for (let iz = 0; iz < segs; iz++) {
    const t0 = iz * vertsPerSide;
    const t1 = (iz + 1) * vertsPerSide;
    const b0 = westSkirtStart + iz;
    const b1 = westSkirtStart + iz + 1;
    indices[iPtr++] = t0;
    indices[iPtr++] = b0;
    indices[iPtr++] = t1;
    indices[iPtr++] = t1;
    indices[iPtr++] = b0;
    indices[iPtr++] = b1;
  }

  for (let iz = 0; iz < segs; iz++) {
    const t0 = iz * vertsPerSide + segs;
    const t1 = (iz + 1) * vertsPerSide + segs;
    const b0 = eastSkirtStart + iz;
    const b1 = eastSkirtStart + iz + 1;
    indices[iPtr++] = t0;
    indices[iPtr++] = t1;
    indices[iPtr++] = b0;
    indices[iPtr++] = t1;
    indices[iPtr++] = b1;
    indices[iPtr++] = b0;
  }

  return { positions, normals, biomeData, indices, minY: minY - skirtDrop, maxY };
}

function buildRiverGeometry(
  originX: number,
  originZ: number,
  chunkSize: number,
  seedNum: number,
  lod: ChunkLod,
  isMacro: boolean,
) {
  // Generous corridor span check along Z so curved reaches are never skipped on any chunk
  let minCenter = Infinity;
  let maxCenter = -Infinity;
  const checkSamples = isMacro ? 16 : 8;
  const spanPad = isMacro ? 160 : 110;
  for (let i = 0; i <= checkSamples; i++) {
    const r = sampleRiverAtZ(originZ + (chunkSize * i) / checkSamples, seedNum);
    if (r.centerX - spanPad < minCenter) minCenter = r.centerX - spanPad;
    if (r.centerX + spanPad > maxCenter) maxCenter = r.centerX + spanPad;
  }

  const hasSideWater = doesRegionContainSideWater(
    originX - 40,
    originX + chunkSize + 40,
    originZ - 40,
    originZ + chunkSize + 40,
    seedNum,
  );

  if (!hasSideWater && (originX + chunkSize < minCenter || originX > maxCenter)) {
    return {
      positions: new Float32Array(0),
      flowData: new Float32Array(0),
      depthData: new Float32Array(0),
      riverUv: new Float32Array(0),
      indices: new Uint32Array(0),
      hasWater: false,
    };
  }

  const segs = isMacro ? (lod === 0 ? 64 : 32) : lod === 0 ? 40 : 20;
  const vSide = segs + 1;
  const step = chunkSize / segs;

  const vertMap = new Int32Array(vSide * vSide).fill(-1);
  const cellActive = new Uint8Array(segs * segs);

  const waterSamples = new Array<WaterSurfaceSample>(vSide * vSide);
  const terrainHeights = new Float32Array(vSide * vSide);
  const riverUs = new Float32Array(vSide * vSide);
  const inCorridorFlags = new Uint8Array(vSide * vSide);

  const corridorMargin = Math.max(isMacro ? 38.0 : 18.0, step * 1.45);

  for (let iz = 0; iz <= segs; iz++) {
    const wz = originZ + iz * step;
    const r = sampleRiverAtZ(wz, seedNum);
    for (let ix = 0; ix <= segs; ix++) {
      const wx = originX + ix * step;
      const idx = iz * vSide + ix;
      const [across] = computeRiverCurvilinearUv(wx, wz, r);
      const w = sampleWaterSurfaceAt(wx, wz, seedNum, corridorMargin);
      waterSamples[idx] = w;
      riverUs[idx] = across;
      inCorridorFlags[idx] = w.inCorridor ? 1 : 0;

      if (w.inCorridor || w.shoreProx < 1.35) {
        terrainHeights[idx] = sampleTerrain(wx, wz, seedNum).height;
      } else {
        terrainHeights[idx] = w.waterLevel + 10.0;
      }
    }
  }

  // Activate every cell intersecting the main river, small branching creeks, or lakes — opaque terrain depth
  // cleanly clips submerged water edges under the banks, guaranteeing zero dry holes or missing quads!
  let activeCells = 0;
  for (let iz = 0; iz < segs; iz++) {
    for (let ix = 0; ix < segs; ix++) {
      const a = iz * vSide + ix;
      const b = a + 1;
      const c = a + vSide;
      const d = c + 1;

      const anyCorridor =
        inCorridorFlags[a] || inCorridorFlags[b] || inCorridorFlags[c] || inCorridorFlags[d];
      const straddlesCenter =
        (riverUs[a] <= 0 && (riverUs[b] >= 0 || riverUs[c] >= 0 || riverUs[d] >= 0)) ||
        (riverUs[a] >= 0 && (riverUs[b] <= 0 || riverUs[c] <= 0 || riverUs[d] <= 0));

      if (anyCorridor || straddlesCenter) {
        cellActive[iz * segs + ix] = 1;
        activeCells++;
      }
    }
  }

  if (activeCells === 0) {
    return {
      positions: new Float32Array(0),
      flowData: new Float32Array(0),
      depthData: new Float32Array(0),
      riverUv: new Float32Array(0),
      indices: new Uint32Array(0),
      hasWater: false,
    };
  }

  let vCount = 0;
  for (let iz = 0; iz < segs; iz++) {
    for (let ix = 0; ix < segs; ix++) {
      if (!cellActive[iz * segs + ix]) continue;
      const corners = [
        iz * vSide + ix,
        iz * vSide + ix + 1,
        (iz + 1) * vSide + ix,
        (iz + 1) * vSide + ix + 1,
      ];
      for (let k = 0; k < 4; k++) {
        const ci = corners[k];
        if (vertMap[ci] === -1) {
          vertMap[ci] = vCount++;
        }
      }
    }
  }

  const positions = new Float32Array(vCount * 3);
  const flowData = new Float32Array(vCount * 4);
  const depthData = new Float32Array(vCount * 2);
  const riverUv = new Float32Array(vCount * 2);
  // Offset macro river slightly below detail river (paired with polygonOffset) to eliminate any overlap z-fighting
  const yBias = isMacro ? -0.22 : 0.0;

  for (let iz = 0; iz <= segs; iz++) {
    const lz = iz * step;
    for (let ix = 0; ix <= segs; ix++) {
      const gridIdx = iz * vSide + ix;
      const mapped = vertMap[gridIdx];
      if (mapped === -1) continue;

      const w = waterSamples[gridIdx];
      const lx = ix * step;
      const p3 = mapped * 3;
      positions[p3] = lx;
      positions[p3 + 1] = w.waterLevel + yBias;
      positions[p3 + 2] = lz;

      const f4 = mapped * 4;
      flowData[f4] = w.tangentX;
      flowData[f4 + 1] = w.tangentZ;
      flowData[f4 + 2] = w.flowSpeed;
      flowData[f4 + 3] = w.constriction;

      const d2 = mapped * 2;
      // Signed water depth preserves exact shoreline zero-crossings under linear triangle interpolation
      const waterColumn = Math.max(-2.5, Math.min(12.0, w.waterLevel - terrainHeights[gridIdx]));
      depthData[d2] = waterColumn;
      depthData[d2 + 1] = Math.min(1, w.shoreProx);

      riverUv[d2] = w.uvAcross;
      riverUv[d2 + 1] = w.uvAlong;
    }
  }

  const indices = new Uint32Array(activeCells * 6);
  let iPtr = 0;
  for (let iz = 0; iz < segs; iz++) {
    for (let ix = 0; ix < segs; ix++) {
      if (!cellActive[iz * segs + ix]) continue;
      const a = vertMap[iz * vSide + ix];
      const b = vertMap[iz * vSide + ix + 1];
      const c = vertMap[(iz + 1) * vSide + ix];
      const d = vertMap[(iz + 1) * vSide + ix + 1];

      indices[iPtr++] = a;
      indices[iPtr++] = c;
      indices[iPtr++] = b;

      indices[iPtr++] = b;
      indices[iPtr++] = c;
      indices[iPtr++] = d;
    }
  }

  return { positions, flowData, depthData, riverUv, indices, hasWater: true };
}

function emptyVeg(): {
  broadleaf: VegetationSpeciesData;
  palm: VegetationSpeciesData;
  shrub: VegetationSpeciesData;
  grass: VegetationSpeciesData;
} {
  return {
    broadleaf: { transforms: new Float32Array(0), count: 0 },
    palm: { transforms: new Float32Array(0), count: 0 },
    shrub: { transforms: new Float32Array(0), count: 0 },
    grass: { transforms: new Float32Array(0), count: 0 },
  };
}

function emptyBoulders(): ChunkBoulderData {
  return {
    riverSlab: { transforms: new Float32Array(0), count: 0 },
    bankMonolith: { transforms: new Float32Array(0), count: 0 },
    lowCluster: { transforms: new Float32Array(0), count: 0 },
  };
}

export function buildVegetationData(
  cx: number,
  cz: number,
  originX: number,
  originZ: number,
  seedNum: number,
  lod: ChunkLod,
  densityScale: number,
) {
  const broadleafList: number[] = [];
  const palmList: number[] = [];
  const shrubList: number[] = [];
  const grassList: number[] = [];

  const treeSpacing = lod === 0 ? 7.8 : lod === 1 ? 11.4 : 16.5;
  const cellsPerAxis = Math.floor(CHUNK_SIZE / treeSpacing);
  const actualStep = CHUNK_SIZE / cellsPerAxis;

  for (let gz = 0; gz < cellsPerAxis; gz++) {
    for (let gx = 0; gx < cellsPerAxis; gx++) {
      const absGx = cx * cellsPerAxis + gx;
      const absGz = cz * cellsPerAxis + gz;

      const rKeep = hash2i(absGx, absGz, seedNum + 409);
      if (rKeep > Math.min(1.0, densityScale * 1.12)) continue;

      const jx = (hash2i(absGx, absGz, seedNum + 811) - 0.5) * 0.88;
      const jz = (hash2i(absGx, absGz, seedNum + 1223) - 0.5) * 0.88;

      const lx = (gx + 0.5 + jx) * actualStep;
      const lz = (gz + 0.5 + jz) * actualStep;
      if (lx < 1 || lx > CHUNK_SIZE - 1 || lz < 1 || lz > CHUNK_SIZE - 1) continue;

      const wx = originX + lx;
      const wz = originZ + lz;
      const t = sampleTerrain(wx, wz, seedNum);

      // Keep the wide flat lakeside clearing completely free of trees ("xung quanh hồ ... chỉ có cỏ")
      if (t.clearingMask > 0.12 || t.anyWaterShoreProx < 1.05) continue;

      const aboveWater = t.height - t.waterLevel;
      if (aboveWater < 0.72 || t.gravelMask > 0.62) continue;

      const [, ny] = sampleTerrainNormal(wx, wz, seedNum, 2.5);
      // Allow hardy broadleaf trees right up to rocky cliff rims & steep jungle shoulders
      if (ny < 0.58) continue;

      if (t.canopyPotential < 0.14) continue;
      const densityRoll = hash2i(absGx, absGz, seedNum + 1601);
      if (densityRoll > t.canopyPotential * 1.48) continue;

      const rng = mulberry32(
        (Math.imul(absGx, 73856093) ^ Math.imul(absGz, 19349663) ^ seedNum) >>> 0,
      );
      const rotY = rng() * Math.PI * 2;
      const lean = (rng() - 0.5) * 0.19;

      // Broadleaf-dominant Crysis tropical river forest with selective shoreline palms
      const palmBias =
        aboveWater < 24 && t.riverDist < t.riverHalfWidth + 52
          ? 0.18
          : aboveWater < 55
            ? 0.09
            : 0.03;

      if (rng() < palmBias && lod <= 1) {
        const scale = 0.85 + rng() * 0.78;
        const tintR = 0.86 + rng() * 0.12;
        const tintG = 0.94 + rng() * 0.10;
        const tintB = 0.80 + rng() * 0.14;
        palmList.push(lx, t.height - 0.3, lz, scale, rotY, lean * 1.7, tintR, tintG, tintB);
      } else {
        const emergentBoost = rng() > 0.78 ? 1.32 : 1.0;
        const riverLeanTree = t.riverDist < t.riverHalfWidth + 24 ? 0.92 : 1.08;
        const heightBoost = (aboveWater < 75 ? 1.12 : 0.92) * emergentBoost * riverLeanTree;
        const scale = (0.78 + rng() * 0.92) * heightBoost;
        // Subtle organic chlorophyll variation around natural leaf green (never yellow or plastic emerald)
        const hueShift = rng();
        const tintR = 0.84 + hueShift * 0.14;
        const tintG = 0.92 + (1 - Math.abs(hueShift - 0.5)) * 0.12;
        const tintB = 0.78 + (1 - hueShift) * 0.16;
        broadleafList.push(lx, t.height - 0.5, lz, scale, rotY, lean, tintR, tintG, tintB);
      }
    }
  }

  if (lod <= 1) {
    // Dedicated riparian wild-grass & reduced-density lakeside meadow grass carpet
    const bankSpacing = lod === 0 ? 4.4 : 7.0;
    const bCells = Math.floor(CHUNK_SIZE / bankSpacing);
    const bStep = CHUNK_SIZE / bCells;
    const bankDensityFloor = Math.max(0.76, densityScale);

    for (let gz = 0; gz < bCells; gz++) {
      for (let gx = 0; gx < bCells; gx++) {
        const absGx = cx * bCells + gx;
        const absGz = cz * bCells + gz;
        if (hash2i(absGx, absGz, seedNum + 4109) > bankDensityFloor) continue;

        const lx = (gx + 0.08 + hash2i(absGx, absGz, seedNum + 4211) * 0.84) * bStep;
        const lz = (gz + 0.08 + hash2i(absGx, absGz, seedNum + 4327) * 0.84) * bStep;
        const wx = originX + lx;
        const wz = originZ + lz;
        const t = sampleTerrain(wx, wz, seedNum);

        const inMeadowClearing = t.clearingMask > 0.14;
        const alongSideCreek = t.riverDist > t.riverHalfWidth + 16.0 && t.anyWaterShoreProx >= 1.0 && t.anyWaterShoreProx < 2.2;
        const alongRiverBank = t.riverDist <= t.riverHalfWidth + 34.0;
        if (!inMeadowClearing && !alongSideCreek && !alongRiverBank) continue;

        // Keep immediate moss & gravel shoreline right at the lake/creek water's edge free of dense grass
        if ((inMeadowClearing || alongSideCreek) && t.gravelMask > 0.36) continue;
        // Reduce grass density around lake & creek to ~30% for an open, airy grassy meadow
        if ((inMeadowClearing || alongSideCreek) && hash2i(absGx, absGz, seedNum + 4441) > 0.30) continue;

        const aboveWater = t.height - t.waterLevel;
        if (aboveWater < 0.24 || aboveWater > 16.5) continue;

        const [, ny] = sampleTerrainNormal(wx, wz, seedNum, 2.0);
        if (ny < 0.62) continue;

        const rng = mulberry32(
          (Math.imul(absGx, 61923479) ^ Math.imul(absGz, 19824511) ^ (seedNum + 503)) >>> 0,
        );
        const rotY = rng() * Math.PI * 2;
        const scale = inMeadowClearing ? 0.68 + rng() * 0.56 : 0.85 + rng() * 0.82;
        grassList.push(
          lx,
          t.height - 0.10,
          lz,
          scale,
          rotY,
          (rng() - 0.5) * 0.22,
          0.86 + rng() * 0.14,
          0.92 + rng() * 0.12,
          0.78 + rng() * 0.14,
        );

        // Tuck lush natural broadleaf bushes along riverbank & boulder bases ONLY (never inside open grass lake meadow)
        if (!inMeadowClearing && aboveWater > 0.55 && rng() < 0.34) {
          const sScale = 0.72 + rng() * 0.95;
          shrubList.push(
            lx + (rng() - 0.5) * 2.0,
            t.height - 0.18,
            lz + (rng() - 0.5) * 2.0,
            sScale,
            rng() * Math.PI * 2,
            (rng() - 0.5) * 0.16,
            0.82 + rng() * 0.14,
            0.90 + rng() * 0.12,
            0.78 + rng() * 0.14,
          );
        }
      }
    }

    // Broader jungle understory fern & bush layer across mid-valley slopes (excluded from grass-only lake clearings)
    const shrubSpacing = lod === 0 ? 7.4 : 12.5;
    const sCells = Math.floor(CHUNK_SIZE / shrubSpacing);
    const sStep = CHUNK_SIZE / sCells;

    for (let gz = 0; gz < sCells; gz++) {
      for (let gx = 0; gx < sCells; gx++) {
        const absGx = cx * sCells + gx;
        const absGz = cz * sCells + gz;
        if (hash2i(absGx, absGz, seedNum + 3001) > Math.max(0.65, Math.min(1.0, densityScale * 1.08))) continue;

        const lx = (gx + 0.12 + hash2i(absGx, absGz, seedNum + 3109) * 0.76) * sStep;
        const lz = (gz + 0.12 + hash2i(absGx, absGz, seedNum + 3203) * 0.76) * sStep;
        const wx = originX + lx;
        const wz = originZ + lz;
        const t = sampleTerrain(wx, wz, seedNum);
        if (t.clearingMask > 0.14 || t.anyWaterShoreProx < 1.04) continue;
        const aboveWater = t.height - t.waterLevel;
        if (aboveWater < 0.65 || aboveWater > 115) continue;

        const [, ny] = sampleTerrainNormal(wx, wz, seedNum, 2.0);
        if (ny < 0.58) continue;

        const rng = mulberry32(
          (Math.imul(absGx, 83492791) ^ Math.imul(absGz, 297121507) ^ seedNum) >>> 0,
        );
        if (t.gravelMask < 0.54 && rng() < 0.72) {
          const scale = 0.76 + rng() * 1.02;
          shrubList.push(
            lx,
            t.height - 0.16,
            lz,
            scale,
            rng() * Math.PI * 2,
            (rng() - 0.5) * 0.15,
            0.82 + rng() * 0.14,
            0.90 + rng() * 0.12,
            0.78 + rng() * 0.14,
          );
        }
      }
    }
  }

  return {
    broadleaf: { transforms: new Float32Array(broadleafList), count: broadleafList.length / 9 },
    palm: { transforms: new Float32Array(palmList), count: palmList.length / 9 },
    shrub: { transforms: new Float32Array(shrubList), count: shrubList.length / 9 },
    grass: { transforms: new Float32Array(grassList), count: grassList.length / 9 },
  };
}

if (typeof self !== 'undefined') {
  self.onmessage = (event: MessageEvent<ChunkJobRequest>) => {
    const { jobId, epoch, seedNum, cx, cz, lod, isMacro, densityScale } = event.data;
    const chunkSize = isMacro ? MACRO_CHUNK_SIZE : CHUNK_SIZE;
    const originX = cx * chunkSize;
    const originZ = cz * chunkSize;

    const terrain = buildTerrainGeometry(originX, originZ, chunkSize, seedNum, lod, isMacro);
    const river = buildRiverGeometry(originX, originZ, chunkSize, seedNum, lod, isMacro);
    const vegetation = isMacro
      ? emptyVeg()
      : buildVegetationData(cx, cz, originX, originZ, seedNum, lod, densityScale);
    const boulders = isMacro
      ? emptyBoulders()
      : buildChunkBoulders(cx, cz, originX, originZ, seedNum, lod, densityScale);

    const response: ChunkJobResponse = {
      jobId,
      epoch,
      cx,
      cz,
      lod,
      isMacro,
      terrain,
      river,
      vegetation,
      boulders,
    };

    const transferables: Transferable[] = [
      terrain.positions.buffer,
      terrain.normals.buffer,
      terrain.biomeData.buffer,
      terrain.indices.buffer,
      river.positions.buffer,
      river.flowData.buffer,
      river.depthData.buffer,
      river.riverUv.buffer,
      river.indices.buffer,
      vegetation.broadleaf.transforms.buffer,
      vegetation.palm.transforms.buffer,
      vegetation.shrub.transforms.buffer,
      vegetation.grass.transforms.buffer,
      boulders.riverSlab.transforms.buffer,
      boulders.bankMonolith.transforms.buffer,
      boulders.lowCluster.transforms.buffer,
    ];

    (self as unknown as Worker).postMessage(response, transferables);
  };
}
