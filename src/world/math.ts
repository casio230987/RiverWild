/**
 * Deterministic procedural watershed, river channel, terrain height, slope,
 * moisture, and biome synthesis for RIVERWILD.
 *
 * Shared between the main thread, Web Workers, flight planner, and unit tests.
 */

export const CHUNK_SIZE = 160; // World meters per chunk side
export const DEFAULT_SEED = 'riverwild-01';

export type BiomeId =
  | 'riverbed'
  | 'gravel_bar'
  | 'riverbank'
  | 'rainforest'
  | 'cliff_rock'
  | 'high_ridge';

export interface RiverSample {
  centerX: number;
  slopeX: number; // d(centerX)/dz
  curvature: number; // d2(centerX)/dz2
  tangentX: number; // Downstream unit vector (-Z direction)
  tangentZ: number;
  halfWidth: number;
  waterLevel: number;
  bedDepth: number;
  flowSpeed: number; // 1.0 nominal, > 1.3 at constrictions
  constriction: number; // 0..1
}

export interface TerrainSample {
  height: number;
  waterLevel: number;
  riverDist: number; // Perpendicular distance to river center (m)
  signedRiverOffset: number; // wx - river.centerX (adjusted by cos)
  riverHalfWidth: number;
  flowSpeed: number;
  constriction: number;
  moisture: number; // 0..1
  gravelMask: number; // 0..1 (point bars on inside bends)
  rockStrata: number; // 0..1
  canopyPotential: number; // 0..1
  tributaryMask: number; // 0..1
  clearingMask: number; // 0..1 (1 = wide flat grass-only clearing around side lake)
  cafeTerrace: number; // Reserved ground on a café terrace and its approach
  anyWaterShoreProx: number; // < 1.0 wherever main river, branch creek, or lake water exists
  biome: BiomeId;
}

/** FNV-1a 32-bit string hash into a deterministic unsigned integer seed. */
export function hashSeed(seedStr: string): number {
  const clean = seedStr.trim() || DEFAULT_SEED;
  let h = 2166136261 >>> 0;
  for (let i = 0; i < clean.length; i++) {
    h ^= clean.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h === 0 ? 1337 : h;
}

/** Fast deterministic 2D integer hash returning [0, 1). */
export function hash2i(ix: number, iz: number, seed: number): number {
  let n = Math.imul(ix, 374761393) + Math.imul(iz, 668265263) + Math.imul(seed, 1442695041);
  n = (n ^ (n >>> 13)) >>> 0;
  n = Math.imul(n, 1274126177) >>> 0;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

/** Deterministic PRNG returning values in [0, 1). */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

export function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

// 16 unit gradient vectors for smooth isotropic 2D gradient noise
const GRAD_X = new Float32Array([
  1, 0.92388, 0.70711, 0.38268, 0, -0.38268, -0.70711, -0.92388,
  -1, -0.92388, -0.70711, -0.38268, 0, 0.38268, 0.70711, 0.92388,
]);
const GRAD_Z = new Float32Array([
  0, 0.38268, 0.70711, 0.92388, 1, 0.92388, 0.70711, 0.38268,
  0, -0.38268, -0.70711, -0.92388, -1, -0.92388, -0.70711, -0.38268,
]);

function gradIndex(ix: number, iz: number, seed: number): number {
  let n = Math.imul(ix, 374761393) + Math.imul(iz, 668265263) + Math.imul(seed, 2246822519);
  n = (n ^ (n >>> 13)) >>> 0;
  n = Math.imul(n, 3266489917) >>> 0;
  return ((n ^ (n >>> 16)) >>> 0) & 15;
}

/** Smooth 2D gradient noise in [-1, 1]. */
export function noise2D(x: number, z: number, seed: number): number {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;

  // Quintic fade curve
  const u = fx * fx * fx * (fx * (fx * 6 - 15) + 10);
  const v = fz * fz * fz * (fz * (fz * 6 - 15) + 10);

  const g00 = gradIndex(ix, iz, seed);
  const g10 = gradIndex(ix + 1, iz, seed);
  const g01 = gradIndex(ix, iz + 1, seed);
  const g11 = gradIndex(ix + 1, iz + 1, seed);

  const n00 = GRAD_X[g00] * fx + GRAD_Z[g00] * fz;
  const n10 = GRAD_X[g10] * (fx - 1) + GRAD_Z[g10] * fz;
  const n01 = GRAD_X[g01] * fx + GRAD_Z[g01] * (fz - 1);
  const n11 = GRAD_X[g11] * (fx - 1) + GRAD_Z[g11] * (fz - 1);

  const nx0 = n00 + (n10 - n00) * u;
  const nx1 = n01 + (n11 - n01) * u;
  return (nx0 + (nx1 - nx0) * v) * 1.4142135;
}

/** Fractional Brownian motion in [-1, 1]. */
export function fbm2D(
  x: number,
  z: number,
  seed: number,
  octaves = 4,
  lacunarity = 2.04,
  gain = 0.5,
): number {
  let sum = 0;
  let amp = 0.5;
  let freq = 1.0;
  let norm = 0;
  for (let i = 0; i < octaves; i++) {
    sum += amp * noise2D(x * freq, z * freq, seed + i * 1013);
    norm += amp;
    freq *= lacunarity;
    amp *= gain;
  }
  return sum / norm;
}

/** Ridged multifractal noise in [0, 1] for sharp tropical volcanic mountain chains. */
export function ridged2D(
  x: number,
  z: number,
  seed: number,
  octaves = 4,
  lacunarity = 2.1,
  gain = 0.52,
): number {
  let sum = 0;
  let amp = 0.5;
  let freq = 1.0;
  let weight = 1.0;
  let norm = 0;
  for (let i = 0; i < octaves; i++) {
    let n = 1.0 - Math.abs(noise2D(x * freq, z * freq, seed + i * 2027));
    n = n * n * weight;
    weight = clamp(n * 1.8, 0.15, 1.0);
    sum += n * amp;
    norm += amp;
    freq *= lacunarity;
    amp *= gain;
  }
  return clamp(sum / norm, 0, 1);
}

const DEFAULT_SEED_NUM = hashSeed(DEFAULT_SEED);

export interface RiverSeedParams {
  p1: number;
  p2: number;
  p3: number;
  p4: number;
  a1: number;
  a2: number;
  a3: number;
  wPhase1: number;
  wPhase2: number;
}

const riverParamCache = new Map<number, RiverSeedParams>();

export function getRiverParams(seedNum: number): RiverSeedParams {
  const cached = riverParamCache.get(seedNum);
  if (cached) return cached;

  if (seedNum === DEFAULT_SEED_NUM) {
    // Carefully tuned for default seed: sweeping downstream S-bend right in front of origin (z: 0 -> -900)
    // Swings +X (right) around z = -260, then -X (left) around z = -660, opening toward mountain ridges.
    const params: RiverSeedParams = {
      p1: 0.08,
      p2: 1.45,
      p3: 2.3,
      p4: 0.7,
      a1: 118,
      a2: 52,
      a3: 22,
      wPhase1: 0.4,
      wPhase2: 1.9,
    };
    riverParamCache.set(seedNum, params);
    return params;
  }

  const rng = mulberry32(seedNum ^ 0x5f3759df);
  const params: RiverSeedParams = {
    p1: rng() * Math.PI * 2,
    p2: rng() * Math.PI * 2,
    p3: rng() * Math.PI * 2,
    p4: rng() * Math.PI * 2,
    a1: 95 + rng() * 55,
    a2: 38 + rng() * 34,
    a3: 14 + rng() * 18,
    wPhase1: rng() * Math.PI * 2,
    wPhase2: rng() * Math.PI * 2,
  };
  riverParamCache.set(seedNum, params);
  return params;
}

/**
 * Evaluate the continuous seeded watershed river centerline and hydraulics at world Z.
 * Downstream flows along -Z.
 */
export function sampleRiverAtZ(wz: number, seedNum: number): RiverSample {
  const p = getRiverParams(seedNum);
  const s = -wz; // Downstream distance increases as wz becomes more negative

  const f1 = 0.0056; // Primary S-bend wavelength ~1120m
  const f2 = 0.0023; // Broad watershed sweep ~2730m
  const f3 = 0.0124; // Local river meanders ~506m

  const centerX =
    Math.sin(s * f1 + p.p1) * p.a1 +
    Math.cos(s * f2 + p.p2) * p.a2 +
    Math.sin(s * f3 + p.p3) * p.a3;

  // Analytical derivatives with respect to s = -wz, then convert d/dz = -d/ds
  const dXds =
    Math.cos(s * f1 + p.p1) * p.a1 * f1 -
    Math.sin(s * f2 + p.p2) * p.a2 * f2 +
    Math.cos(s * f3 + p.p3) * p.a3 * f3;

  const d2Xds2 =
    -Math.sin(s * f1 + p.p1) * p.a1 * f1 * f1 -
    Math.cos(s * f2 + p.p2) * p.a2 * f2 * f2 -
    Math.sin(s * f3 + p.p3) * p.a3 * f3 * f3;

  const slopeX = -dXds;
  const curvature = d2Xds2;

  // Downstream unit tangent vector points in (+dXds, -1)
  const invLen = 1 / Math.hypot(dXds, 1);
  const tangentX = dXds * invLen;
  const tangentZ = -invLen;

  // Coherent river width: 23m (constrictions) to 46m (wide gravel bends)
  const widthWave =
    0.5 +
    0.34 * Math.sin(s * 0.0074 + p.wPhase1) +
    0.16 * Math.cos(s * 0.0173 + p.wPhase2);
  const bendWidening = clamp(Math.abs(curvature) * 1400, 0, 1) * 7.5;
  const halfWidth = 22.0 + widthWave * 19.0 + bendWidening;

  // Constriction factor (0 = wide calm reach, 1 = narrow fast gorge reach)
  const constriction = clamp(1.0 - (halfWidth - 22.0) / 22.0, 0, 1);
  const flowSpeed = 0.85 + constriction * 0.95;

  // Nearly level water surface with subtle gentle downstream gradient + minor riffle drops at constrictions
  const baseElevation = 14.0;
  const gentleSlope = -0.0018 * s;
  const riffleStep = -0.22 * Math.sin(s * 0.0074 + p.wPhase1);
  const waterLevel = baseElevation + gentleSlope + riffleStep;

  // Nominal maximum bed depth (deeper in narrow gorges and outer bends)
  const bedDepth = 4.6 + constriction * 2.2;

  return {
    centerX,
    slopeX,
    curvature,
    tangentX,
    tangentZ,
    halfWidth,
    waterLevel,
    bedDepth,
    flowSpeed,
    constriction,
  };
}

export const LAKE_BASIN_SPACING = 920; // Occasional branch creek + lake every ~920m downstream

export interface CreekPoint {
  x: number;
  z: number;
  hw: number; // Half-width of small branching creek (m)
  waterY: number;
  tx: number;
  tz: number;
  progress: number; // 0 at main river mouth -> 1 inside lake inlet
}

export interface SideLakeBasin {
  index: number;
  side: 1 | -1;
  joinX: number;
  joinZ: number;
  joinWaterLevel: number;
  lakeX: number;
  lakeZ: number;
  lakeRadius: number;
  meadowRadius: number;
  lakeWaterLevel: number;
  lobePhaseA: number;
  lobePhaseB: number;
  lobeAmpA: number;
  lobeAmpB: number;
  creekPts: CreekPoint[];
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

export interface SideLakeFieldSample {
  inBounds: boolean;
  creekDist: number;
  creekHw: number;
  creekWaterY: number;
  creekProgress: number;
  creekTx: number;
  creekTz: number;
  lakeEdgeDist: number; // < 0 inside lake, 0 on shoreline, > 0 outside
  lakeShoreR: number;
  lakeWaterY: number;
  meadowMask: number; // 0..1 flat meadow terrace around lake
  valleyBowlMask: number; // 0..1 smooth wide bowl carving into mountain flanks
  clearingMask: number; // 0..1 open grass-only clearing (no trees/shrubs/boulders)
  sideWaterShoreProx: number; // < 1.0 when inside creek or lake water
  localWaterY: number;
  flowTx: number;
  flowTz: number;
  flowSpeed: number;
}

export interface WaterSurfaceSample {
  waterLevel: number;
  tangentX: number;
  tangentZ: number;
  flowSpeed: number;
  constriction: number;
  shoreProx: number; // < 1.0 inside main river, creek, or lake
  uvAcross: number;
  uvAlong: number;
  inCorridor: boolean;
}

const sideLakeCache = new Map<string, SideLakeBasin>();

/**
 * Deterministically build the k-th occasional side-branching small creek, lake basin,
 * and wide flat grass-only meadow clearing along downstream -Z.
 */
export function getSideLakeBasin(seedNum: number, index: number): SideLakeBasin {
  const key = `${seedNum}:${index}`;
  const cached = sideLakeCache.get(key);
  if (cached) return cached;

  const jitter =
    index === 0
      ? (hash2i(index, 7, seedNum) - 0.5) * 32
      : (hash2i(index, 7, seedNum) - 0.5) * 160;
  const sJoin = 325 + index * LAKE_BASIN_SPACING + jitter;
  const joinZ = -sJoin;
  const rJoin = sampleRiverAtZ(joinZ, seedNum);
  const rDown = sampleRiverAtZ(joinZ - 260, seedNum);

  // Branch toward whichever side the main river curves away from downstream so the lake has wide open space
  let side: 1 | -1 = rDown.centerX <= rJoin.centerX ? 1 : -1;
  if (index === 0 && seedNum === DEFAULT_SEED_NUM) {
    side = 1; // Opens cleanly to the right (+X) after the initial S-bend
  }

  const lakeRadius = 74 + hash2i(index, 11, seedNum) * 20; // 74..94m lake radius
  const meadowRadius = lakeRadius + 116 + hash2i(index, 13, seedNum) * 24; // Wide ~190..234m total clearing radius

  const lakeZ = joinZ - (128 + hash2i(index, 17, seedNum) * 36);
  let lakeX = rJoin.centerX + side * (lakeRadius + 142 + hash2i(index, 19, seedNum) * 34);

  // Guarantee the lake + wide meadow stay clear of any downstream meander of the main river
  for (let wz = lakeZ - meadowRadius * 0.72; wz <= lakeZ + meadowRadius * 0.72; wz += 30) {
    const rScan = sampleRiverAtZ(wz, seedNum);
    const minCenterDist = lakeRadius + rScan.halfWidth + 102;
    const currentSideDist = side * (lakeX - rScan.centerX);
    if (currentSideDist < minCenterDist) {
      lakeX = rScan.centerX + side * minCenterDist;
    }
  }

  const joinWaterLevel = rJoin.waterLevel;
  const lakeWaterLevel = joinWaterLevel - 0.16;

  // Smooth cubic Bezier path for the small creek from main river into the lake
  const p0x = rJoin.centerX;
  const p0z = joinZ;
  const p1x = rJoin.centerX + side * 66;
  const p1z = joinZ - 54;
  const p2x = lakeX - side * (lakeRadius + 38);
  const p2z = lakeZ + lakeRadius * 0.68;
  const p3x = lakeX - side * (lakeRadius * 0.42);
  const p3z = lakeZ + lakeRadius * 0.24;

  const wobblePhase = hash2i(index, 23, seedNum) * Math.PI * 2;
  const wobbleAmp = 6.5 + hash2i(index, 29, seedNum) * 4.5;
  const baseCreekHw = 5.8 + hash2i(index, 31, seedNum) * 1.8; // Small stream: ~11.6..15.2m wide

  const steps = 12;
  const rawPts: Array<{ x: number; z: number; hw: number; waterY: number; progress: number }> = [];
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const mt = 1 - t;
    const bx =
      mt * mt * mt * p0x +
      3 * mt * mt * t * p1x +
      3 * mt * t * t * p2x +
      t * t * t * p3x;
    const bz =
      mt * mt * mt * p0z +
      3 * mt * mt * t * p1z +
      3 * mt * t * t * p2z +
      t * t * t * p3z;

    // Tangent of cubic Bezier for perpendicular S-meander wobble
    const dtx =
      3 * mt * mt * (p1x - p0x) +
      6 * mt * t * (p2x - p1x) +
      3 * t * t * (p3x - p2x);
    const dtz =
      3 * mt * mt * (p1z - p0z) +
      6 * mt * t * (p2z - p1z) +
      3 * t * t * (p3z - p2z);
    const inv = 1 / Math.max(1e-4, Math.hypot(dtx, dtz));
    const nx = -dtz * inv;
    const nz = dtx * inv;

    const env = Math.sin(t * Math.PI);
    const wob = Math.sin(t * Math.PI * 2.2 + wobblePhase) * wobbleAmp * env;
    const mouthFlare = (1 - smoothstep(0.0, 0.24, t)) * 4.5;
    const inletFlare = smoothstep(0.78, 1.0, t) * 5.0;
    const hw = baseCreekHw + mouthFlare + inletFlare;
    const waterY = lerp(joinWaterLevel, lakeWaterLevel, smoothstep(0.12, 0.92, t));

    rawPts.push({
      x: bx + nx * wob,
      z: bz + nz * wob,
      hw,
      waterY,
      progress: t,
    });
  }

  const creekPts: CreekPoint[] = rawPts.map((pt, i) => {
    const prev = rawPts[Math.max(0, i - 1)];
    const next = rawPts[Math.min(rawPts.length - 1, i + 1)];
    const dx = next.x - prev.x;
    const dz = next.z - prev.z;
    const inv = 1 / Math.max(1e-4, Math.hypot(dx, dz));
    return {
      ...pt,
      tx: dx * inv,
      tz: dz * inv,
    };
  });

  const lobePhaseA = hash2i(index, 37, seedNum) * Math.PI * 2;
  const lobePhaseB = hash2i(index, 41, seedNum) * Math.PI * 2;
  const lobeAmpA = 0.10 + hash2i(index, 43, seedNum) * 0.06;
  const lobeAmpB = 0.05 + hash2i(index, 47, seedNum) * 0.05;

  let minX = lakeX - meadowRadius - 155;
  let maxX = lakeX + meadowRadius + 155;
  let minZ = lakeZ - meadowRadius - 155;
  let maxZ = lakeZ + meadowRadius + 155;
  for (const p of creekPts) {
    if (p.x - 72 < minX) minX = p.x - 72;
    if (p.x + 72 > maxX) maxX = p.x + 72;
    if (p.z - 72 < minZ) minZ = p.z - 72;
    if (p.z + 72 > maxZ) maxZ = p.z + 72;
  }

  const basin: SideLakeBasin = {
    index,
    side,
    joinX: rJoin.centerX,
    joinZ,
    joinWaterLevel,
    lakeX,
    lakeZ,
    lakeRadius,
    meadowRadius,
    lakeWaterLevel,
    lobePhaseA,
    lobePhaseB,
    lobeAmpA,
    lobeAmpB,
    creekPts,
    minX,
    maxX,
    minZ,
    maxZ,
  };
  sideLakeCache.set(key, basin);
  return basin;
}

/** Fast check whether a world AABB overlaps any side creek or lake basin. */
export function doesRegionContainSideWater(
  minX: number,
  maxX: number,
  minZ: number,
  maxZ: number,
  seedNum: number,
): boolean {
  const maxS = Math.max(0, -minZ + 320);
  const minS = Math.max(0, -maxZ - 320);
  const kStart = Math.max(0, Math.floor((minS - 325) / LAKE_BASIN_SPACING) - 1);
  const kEnd = Math.max(0, Math.ceil((maxS - 325) / LAKE_BASIN_SPACING) + 1);
  for (let k = kStart; k <= kEnd; k++) {
    const b = getSideLakeBasin(seedNum, k);
    if (maxX >= b.minX && minX <= b.maxX && maxZ >= b.minZ && minZ <= b.maxZ) {
      return true;
    }
  }
  return false;
}

const EMPTY_SIDE_LAKE: SideLakeFieldSample = {
  inBounds: false,
  creekDist: 1e6,
  creekHw: 6,
  creekWaterY: 14,
  creekProgress: 0,
  creekTx: 0,
  creekTz: -1,
  lakeEdgeDist: 1e6,
  lakeShoreR: 80,
  lakeWaterY: 14,
  meadowMask: 0,
  valleyBowlMask: 0,
  clearingMask: 0,
  sideWaterShoreProx: 99,
  localWaterY: 14,
  flowTx: 0,
  flowTz: -1,
  flowSpeed: 0,
};

/** Evaluate distance to nearest side creek/lake basin, meadow flattening, and clearing mask. */
export function sampleSideLakeField(
  wx: number,
  wz: number,
  seedNum: number,
): SideLakeFieldSample {
  if (wz > 120) return EMPTY_SIDE_LAKE;
  const kEst = Math.max(0, Math.round((-wz - 325) / LAKE_BASIN_SPACING));

  let best: SideLakeFieldSample | null = null;
  for (let k = Math.max(0, kEst - 1); k <= kEst + 1; k++) {
    const b = getSideLakeBasin(seedNum, k);
    if (wx < b.minX || wx > b.maxX || wz < b.minZ || wz > b.maxZ) continue;

    // 1) Closest point along small creek polyline
    let creekDistSq = Infinity;
    let creekHw = b.creekPts[0].hw;
    let creekWaterY = b.creekPts[0].waterY;
    let creekProgress = 0;
    let creekTx = b.creekPts[0].tx;
    let creekTz = b.creekPts[0].tz;

    for (let i = 0; i < b.creekPts.length - 1; i++) {
      const a = b.creekPts[i];
      const c = b.creekPts[i + 1];
      const segDx = c.x - a.x;
      const segDz = c.z - a.z;
      const segLenSq = segDx * segDx + segDz * segDz;
      const proj =
        segLenSq > 1e-6
          ? clamp(((wx - a.x) * segDx + (wz - a.z) * segDz) / segLenSq, 0, 1)
          : 0;
      const px = a.x + segDx * proj;
      const pz = a.z + segDz * proj;
      const dSq = (wx - px) * (wx - px) + (wz - pz) * (wz - pz);
      if (dSq < creekDistSq) {
        creekDistSq = dSq;
        creekHw = lerp(a.hw, c.hw, proj);
        creekWaterY = lerp(a.waterY, c.waterY, proj);
        creekProgress = lerp(a.progress, c.progress, proj);
        creekTx = lerp(a.tx, c.tx, proj);
        creekTz = lerp(a.tz, c.tz, proj);
      }
    }
    const creekDist = Math.sqrt(creekDistSq);
    const tInv = 1 / Math.max(1e-4, Math.hypot(creekTx, creekTz));
    creekTx *= tInv;
    creekTz *= tInv;

    // 2) Lobed organic lake shoreline
    const ldx = wx - b.lakeX;
    const ldz = wz - b.lakeZ;
    const lakeR = Math.hypot(ldx, ldz);
    const theta = Math.atan2(ldz, ldx);
    const lakeShoreR =
      b.lakeRadius *
      (1.0 +
        b.lobeAmpA * Math.cos(2 * theta + b.lobePhaseA) +
        b.lobeAmpB * Math.sin(3 * theta + b.lobePhaseB));
    const lakeEdgeDist = lakeR - lakeShoreR;

    // 3) Zoned lakeside ground:
    //    - 0..8m shoreline: damp moss & gravel rim
    //    - inner 50% (0..0.50 * meadowSpan): flat grass-only clearing (zero trees/shrubs/boulders)
    //    - outer 50% (0.50..1.00 * meadowSpan): flat-to-gentle wooded belt transitioning into hills
    const meadowSpan = b.meadowRadius - b.lakeRadius;
    const lakeMeadow =
      lakeEdgeDist <= meadowSpan * 0.64
        ? 1.0
        : 1.0 - smoothstep(meadowSpan * 0.64, meadowSpan + 48.0, lakeEdgeDist);
    const lakeBowl =
      lakeEdgeDist <= meadowSpan * 0.58
        ? 1.0
        : 1.0 - smoothstep(meadowSpan * 0.58, meadowSpan + 135.0, lakeEdgeDist);
    const lakeClearing =
      lakeEdgeDist <= meadowSpan * 0.46
        ? 1.0
        : 1.0 - smoothstep(meadowSpan * 0.46, meadowSpan * 0.53, lakeEdgeDist);

    const creekApronWidth = lerp(creekHw + 8.0, creekHw + 42.0, smoothstep(0.35, 0.95, creekProgress));
    const creekApron =
      (1.0 - smoothstep(creekApronWidth * 0.46, creekApronWidth, creekDist)) *
      smoothstep(0.32, 0.80, creekProgress);

    const meadowMask = Math.max(lakeMeadow, creekApron * 0.92);
    const valleyBowlMask = Math.max(lakeBowl, creekApron * 0.95);
    const clearingMask = Math.max(lakeClearing, creekApron * 0.85);

    const creekShoreProx = creekDist / Math.max(1, creekHw);
    const lakeShoreProx = lakeR / Math.max(1, lakeShoreR);
    const sideWaterShoreProx = Math.min(creekShoreProx, lakeShoreProx);

    const inLakeWeight = 1.0 - smoothstep(-10.0, 40.0, lakeEdgeDist);
    const localWaterY = lerp(creekWaterY, b.lakeWaterLevel, inLakeWeight);
    const flowSpeed = lerp(0.58, 0.08, inLakeWeight);

    const sample: SideLakeFieldSample = {
      inBounds: true,
      creekDist,
      creekHw,
      creekWaterY,
      creekProgress,
      creekTx,
      creekTz,
      lakeEdgeDist,
      lakeShoreR,
      lakeWaterY: b.lakeWaterLevel,
      meadowMask,
      valleyBowlMask,
      clearingMask,
      sideWaterShoreProx,
      localWaterY,
      flowTx: creekTx,
      flowTz: creekTz,
      flowSpeed,
    };
    if (!best || sample.sideWaterShoreProx < best.sideWaterShoreProx || sample.meadowMask > best.meadowMask) {
      best = sample;
    }
  }

  return best ?? EMPTY_SIDE_LAKE;
}

/**
 * Evaluate continuous water surface parameters across the main river, small branching creeks, and lakes.
 */
export function sampleWaterSurfaceAt(
  wx: number,
  wz: number,
  seedNum: number,
  corridorMargin = 20.0,
): WaterSurfaceSample {
  const r = sampleRiverAtZ(wz, seedNum);
  const [across, along] = computeRiverCurvilinearUv(wx, wz, r);
  const mainDist = Math.abs(across);
  const mainShoreProx = mainDist / Math.max(1.0, r.halfWidth);

  const side = sampleSideLakeField(wx, wz, seedNum);
  if (!side.inBounds) {
    return {
      waterLevel: r.waterLevel,
      tangentX: r.tangentX,
      tangentZ: r.tangentZ,
      flowSpeed: r.flowSpeed,
      constriction: r.constriction,
      shoreProx: Math.min(1.5, mainShoreProx),
      uvAcross: across,
      uvAlong: along,
      inCorridor: mainDist < r.halfWidth + corridorMargin,
    };
  }

  // Blend water height & flow smoothly from main river mouth -> creek -> calm lake (locked across lake shore apron)
  const mainDominance = 1.0 - smoothstep(r.halfWidth * 0.72, r.halfWidth + 24.0, mainDist);
  const sidePresence = Math.max(
    1.0 - smoothstep(side.creekHw * 0.9, side.creekHw + 28.0, side.creekDist),
    1.0 - smoothstep(42.0, 96.0, side.lakeEdgeDist),
  );
  const sideBlend = sidePresence * (1.0 - mainDominance);
  const waterLevel = lerp(r.waterLevel, side.localWaterY, sideBlend);
  const rawTx = lerp(r.tangentX, side.flowTx, sideBlend);
  const rawTz = lerp(r.tangentZ, side.flowTz, sideBlend);
  const tInv = 1 / Math.max(1e-4, Math.hypot(rawTx, rawTz));
  const inLake = 1.0 - smoothstep(-8.0, 16.0, side.lakeEdgeDist);
  const sideConstriction = lerp(0.18, 0.0, inLake);

  const shoreProx = Math.min(mainShoreProx, side.sideWaterShoreProx);
  const creekCorridor = side.creekDist < side.creekHw + corridorMargin;
  const lakeCorridor = side.lakeEdgeDist < Math.min(corridorMargin + 4.0, 24.0);

  return {
    waterLevel,
    tangentX: rawTx * tInv,
    tangentZ: rawTz * tInv,
    flowSpeed: lerp(r.flowSpeed, side.flowSpeed, sideBlend),
    constriction: lerp(r.constriction, sideConstriction, sideBlend),
    shoreProx: Math.min(1.5, shoreProx),
    uvAcross: across,
    uvAlong: along,
    inCorridor: mainDist < r.halfWidth + corridorMargin || creekCorridor || lakeCorridor,
  };
}

/**
 * Evaluate coherent side-valley tributary carving that joins the main river drainage.
 */
function sampleTributaryContribution(
  wx: number,
  wz: number,
  seedNum: number,
  mainRiver: RiverSample,
): { valleyFactor: number; streamCarve: number; moistureBoost: number } {
  const spacing = 540;
  const cellIndex = Math.round(-wz / spacing);
  const joinS = cellIndex * spacing + (hash2i(cellIndex, 17, seedNum) - 0.5) * 140;
  const joinZ = -joinS;
  const side = (cellIndex & 1) === 0 ? 1 : -1; // Alternating left/right side valleys

  // Don't carve right over the immediate opening foreground ridge on default seed so the god-ray ridge stays bold
  if (seedNum === DEFAULT_SEED_NUM && Math.abs(joinS - 260) < 160) {
    return { valleyFactor: 0, streamCarve: 0, moistureBoost: 0 };
  }

  const joinRiver = sampleRiverAtZ(joinZ, seedNum);
  const dx = wx - joinRiver.centerX;
  if (dx * side < -mainRiver.halfWidth * 0.5) {
    return { valleyFactor: 0, streamCarve: 0, moistureBoost: 0 };
  }

  const along = Math.max(0, dx * side);
  // Tributary angles upstream (+Z) as it climbs into the hills
  const angleSlope = 0.38 + hash2i(cellIndex, 41, seedNum) * 0.35;
  const wobble = Math.sin(along * 0.015 + cellIndex * 2.1) * 26.0;
  const tribZ = joinZ + along * angleSlope + wobble;
  const perpDist = Math.abs(wz - tribZ);

  const valleyWidth = 58.0 + along * 0.14;
  const reachFade = 1 - smoothstep(spacing * 0.35, spacing * 0.5, Math.abs(wz + cellIndex * spacing));
  const valleyFactor = reachFade *
    (1.0 - smoothstep(0, valleyWidth, perpDist)) *
    smoothstep(0, 45, along) *
    (1.0 - smoothstep(320, 680, along));

  const streamWidth = 7.0 + (1.0 - smoothstep(0, 260, along)) * 5.0;
  const streamCarve = reachFade *
    (1.0 - smoothstep(0, streamWidth, perpDist)) *
    (1.0 - smoothstep(180, 440, along));

  return {
    valleyFactor,
    streamCarve,
    moistureBoost: valleyFactor * 0.35 + streamCarve * 0.4,
  };
}

export interface CoffeeShopSite {
  x: number;
  z: number;
  groundY: number;
  frontX: number;
  frontZ: number;
}

export const CAFE_PATH_START = 7.8;
export const CAFE_PATH_LENGTH = 18;

export function cafePathOffset(site: CoffeeShopSite, progress: number): number {
  return Math.sign(site.frontX) * (7.5 * progress * progress + 1.4 * Math.sin(progress * Math.PI));
}

const cafeReaches = [
  { z: -57, side: 1 },
  { z: -220, side: -1 },
  { z: -754, side: 1 },
] as const;
let cafeSeed: number;
let cafeSites: CoffeeShopSite[] = [];

/** Three dry overlooks between creek mouths. Local +Z faces the channel. */
export function getCoffeeShopSites(seedNum: number): readonly CoffeeShopSite[] {
  if (cafeSeed !== seedNum) {
    cafeSites = cafeReaches.map(({ z: reachZ, side }, i) => {
      const z = reachZ + (hash2i(i, 67, seedNum) - 0.5) * 32;
      const river = sampleRiverAtZ(z, seedNum);
      const setback = 32 + hash2i(i, 71, seedNum) * 10;
      const x = river.centerX + side * (river.halfWidth + setback) / -river.tangentZ;
      const lookAhead = 64;
      const viewX = sampleRiverAtZ(z + lookAhead, seedNum).centerX - x;
      const viewLength = Math.hypot(viewX, lookAhead);
      // Sample the natural hillside before grading so cuts and fill meet its contour.
      const groundY = sampleTerrainWithSites(x, z, seedNum, []).height;
      return { x, z, groundY, frontX: viewX / viewLength, frontZ: lookAhead / viewLength };
    });
    cafeSeed = seedNum;
  }
  return cafeSites;
}

function ridgeProfile(distanceFromCrest: number, width: number): number {
  const offset = distanceFromCrest / width;
  return Math.exp(-offset * offset);
}

/** Limit the grade climbing out of a lake meadow until it rejoins the mountain flank. */
function blendLakeFoothills(wx: number, wz: number, seedNum: number, relief: number): number {
  if (relief <= 8) return relief;
  // Lake centres lie about 146 m below their creek mouths, with up to 98 m of jitter.
  // Only the two bracketing basins can reach this point within the 800 m transition.
  const reach = Math.floor((-wz - 325 - 146) / LAKE_BASIN_SPACING);
  for (let i = Math.max(0, reach); i <= reach + 1; i++) {
    const lake = getSideLakeBasin(seedNum, i);
    const distance = Math.hypot(wx - lake.lakeX, wz - lake.lakeZ);
    if (distance >= 800) continue;
    const fold = noise2D(wx * 0.003, wz * 0.003, seedNum + i + 2633);
    const run = Math.max(0, distance - lake.meadowRadius * 0.82 + fold * 36);
    const ceiling = 8 + run * (0.43 + run * 0.00055);
    const overlap = Math.max(0, 1 - Math.abs(relief - ceiling) / 20);
    const shoulder = Math.max(8, Math.min(relief, ceiling) - 5 * overlap * overlap);
    relief = lerp(shoulder, relief, smoothstep(640, 800, distance));
  }
  return relief;
}

/** Stream terraces give way to overlapping foothills, a middle range and a high divide. */
function sampleValleyRelief(
  wx: number, wz: number, seedNum: number, bankDistance: number, side: number, constriction: number,
): number {
  if (bankDistance <= 0) return 0;
  const flankSeed = seedNum + (side > 0 ? 503 : 709);
  // Only the foothills follow each river bend. The outer divides have their own long axes.
  const across = lerp(bankDistance, side * wx, smoothstep(180, 700, bankDistance));
  const fold = noise2D(wz * 0.00125 + 3.4, across * 0.00042 + 1.8, flankSeed);
  const spur = noise2D(wz * 0.0038 - across * 0.0014, 8.3 + across * 0.0008, flankSeed + 23);
  const crest = ridged2D(wx * 0.00115 + fold * 0.45, wz * 0.00165, flankSeed + 51, 3);

  const foothill = ridgeProfile(across - (205 + fold * 65 - spur * 92), 150);
  const middle = ridgeProfile(across - (610 + fold * 180 + spur * 75), 265);
  const divide = ridgeProfile(across - (1500 + fold * 345), 540);
  const backcountry = smoothstep(720, 2500, across) * (128 + 260 * crest);
  const hills = 17 + foothill * (60 + 52 * spur + 36 * crest)
    + middle * (156 + 114 * crest + 58 * fold) + divide * (274 + 174 * crest) + backcountry;

  const benchWidth = 28 + 12 * (1 - constriction) + 10 * spur;
  const ledge = smoothstep(1, benchWidth, bankDistance) * (5 + 3 * crest);
  return ledge + smoothstep(benchWidth - 7, 218 + 36 * fold, bankDistance) * hills;
}

/** Absolute coordinates are shared by detail tiles, the horizon, props and the flight planner. */
export function sampleTerrain(wx: number, wz: number, seedNum: number): TerrainSample {
  return sampleTerrainWithSites(wx, wz, seedNum, getCoffeeShopSites(seedNum));
}

function sampleTerrainWithSites(
  wx: number, wz: number, seedNum: number, sites: readonly CoffeeShopSite[],
): TerrainSample {
  const river = sampleRiverAtZ(wz, seedNum);

  // Perpendicular distance to meandering channel (accounting for channel slope)
  const cosAngle = 1 / Math.hypot(1, river.slopeX);
  const rawDx = wx - river.centerX;
  const signedRiverOffset = rawDx * cosAngle;
  const riverDist = Math.abs(signedRiverOffset);

  const bankEdge = river.halfWidth;
  const bankDistance = riverDist - bankEdge;
  const floodplainWidth = bankEdge + 18.0 + 14.0 * (1.0 - river.constriction);

  // Side-branching small creek + lake + wide flat grass-only meadow clearing
  const sideLake = sampleSideLakeField(wx, wz, seedNum);
  const mainBankGuard = smoothstep(bankEdge + 12.0, bankEdge + 38.0, riverDist);
  const effectiveMeadowMask = sideLake.meadowMask * mainBankGuard;
  const effectiveBowlMask = sideLake.valleyBowlMask * mainBankGuard;
  const effectiveClearingMask = sideLake.clearingMask * mainBankGuard;

  // Tributary side valleys & smooth lake valley amphitheater cut gently into mountain flanks
  const trib = sampleTributaryContribution(wx, wz, seedNum, river);
  const valleyOpenness = (1.0 - trib.valleyFactor * 0.56) * (1.0 - effectiveBowlMask * 0.22);

  const hillHeight = sampleValleyRelief(wx, wz, seedNum, bankDistance, Math.sign(rawDx), river.constriction);
  const fineDetail = fbm2D(wx * 0.032, wz * 0.032, seedNum + 1217, 4, 2.12, 0.48);
  const rawElevationAboveWater = blendLakeFoothills(wx, wz, seedNum, hillHeight * valleyOpenness)
    + fineDetail * 3.8 * smoothstep(10, 105, bankDistance) * (1 - effectiveMeadowMask);

  // Subtle tilted geological shear ledges on steep slopes (avoids artificial horizontal layer-cake stripes)
  const strataPhase = Math.sin(
    rawElevationAboveWater * 0.22 + (wx * 0.055 - wz * 0.048) + fineDetail * 2.6,
  );
  const rockStrata = smoothstep(-0.35, 0.78, strataPhase);
  const terracedElevation =
    rawElevationAboveWater + strataPhase * 0.95 * smoothstep(22, 90, rawElevationAboveWater);

  // Point gravel bars strictly on the outer inside-bend shoulder so they never dam or break the main stream
  // curvature > 0 bends toward -X, so inside of bend has sign opposite curvature
  const bendSide = signedRiverOffset * river.curvature * 140.0;
  const insideBendFactor = smoothstep(-0.15, 0.55, -bendSide);
  const barNoise = fbm2D(wx * 0.024, wz * 0.024, seedNum + 1511, 2) * 0.5 + 0.5;
  const gravelBarZone =
    insideBendFactor *
    (1.0 - river.constriction * 0.72) *
    smoothstep(bankEdge * 0.70, bankEdge * 0.96, riverDist) *
    (1.0 - smoothstep(bankEdge + 6.0, bankEdge + 26.0, riverDist));

  // River channel cross-section carving (strictly continuous navigable trough across every reach and bend)
  const normalizedRiverU = riverDist / bankEdge;
  let height: number;

  if (normalizedRiverU < 1.0) {
    // Inside main channel: asymmetric bed profile (shallower on inside point bar, deeper on outside cut bank)
    const asymmetry = clamp(bendSide * 0.30, -0.30, 0.30);
    const channelProfile = Math.pow(1.0 - normalizedRiverU * normalizedRiverU, 0.78);
    const localDepth = river.bedDepth * (1.0 + asymmetry) * channelProfile;
    const bedRipple = fineDetail * 0.38 * smoothstep(0.0, 0.85, normalizedRiverU);
    // Gentle gravel shoal only near the very outer margin (never emerges inside the core stream)
    const outerShoalMask = smoothstep(0.72, 0.98, normalizedRiverU);
    const shoalLift = gravelBarZone * outerShoalMask * (1.05 + barNoise * 0.55);
    const rawBedHeight = river.waterLevel - localDepth + bedRipple + shoalLift;
    // Guarantee continuous submerged stream core so no ripple or gravel bar ever dams the channel
    const minCoreDepth = (1.0 - smoothstep(0.55, 0.94, normalizedRiverU)) * 1.15;
    height = Math.min(rawBedHeight, river.waterLevel - minCoreDepth);
  } else {
    // Bank & floodplain transition into terrain
    const bankBlend = smoothstep(bankEdge, floodplainWidth, riverDist);
    // Cut banks rise steeper than inner gravel bars
    const bankLift = lerp(1.1, 4.8, 1.0 - insideBendFactor * 0.75) * smoothstep(bankEdge, bankEdge + 14.0, riverDist);
    const barElevation = river.waterLevel + 0.35 + barNoise * 1.15;
    const terrainElevation = river.waterLevel + bankLift + terracedElevation * (0.28 + 0.72 * bankBlend);
    height = lerp(terrainElevation, Math.min(terrainElevation, barElevation + 0.9), gravelBarZone * 0.82);

    // Smooth tributary stream bed carving rising gently above main water level
    if (trib.streamCarve > 0.01) {
      const tribFloor = river.waterLevel + 0.8 + smoothstep(bankEdge, 380, riverDist) * 26.0;
      height = lerp(height, Math.max(height - 9, Math.min(height, tribFloor)), trib.streamCarve);
    }
  }

  // Carve & flatten side creek, tranquil lake basin, and wide flat grass-only meadow around the lake
  let localWaterLevel = river.waterLevel;
  let anyWaterShoreProx = normalizedRiverU;

  if (sideLake.inBounds) {
    const mainWaterAuthority = 1.0 - smoothstep(bankEdge * 0.72, bankEdge + 24.0, riverDist);
    const sideWaterInfluence = Math.max(
      1.0 - smoothstep(sideLake.creekHw * 0.9, sideLake.creekHw + 28.0, sideLake.creekDist),
      1.0 - smoothstep(42.0, 96.0, sideLake.lakeEdgeDist),
      effectiveMeadowMask,
    );
    localWaterLevel = lerp(
      river.waterLevel,
      sideLake.localWaterY,
      sideWaterInfluence * (1.0 - mainWaterAuthority),
    );
    anyWaterShoreProx = Math.min(normalizedRiverU, sideLake.sideWaterShoreProx);

    // 1) Flat lakeside terrace: low mossy/gravel shoreline -> inner 50% grass meadow -> outer 50% tree belt (>2.4m)
    if (effectiveMeadowMask > 0.001) {
      const meadowMicro = fbm2D(wx * 0.022, wz * 0.022, seedNum + 2657, 2) * 0.08;
      const dEdge = Math.max(0.0, sideLake.lakeEdgeDist);
      const shoreLift =
        0.12 +
        smoothstep(0.0, 8.0, dEdge) * 0.72 +
        smoothstep(24.0, 115.0, dEdge) * 2.55;
      const meadowFloor = sideLake.lakeWaterY + shoreLift + meadowMicro;
      const smoothMeadow = effectiveMeadowMask * effectiveMeadowMask * (3.0 - 2.0 * effectiveMeadowMask);
      height = lerp(height, meadowFloor, smoothMeadow);
    }

    // 2) Gently carve banks flanking the small creek where it exits the main river valley
    const creekBankCarve =
      (1.0 - smoothstep(sideLake.creekHw * 0.95, sideLake.creekHw + 16.0, sideLake.creekDist)) *
      smoothstep(bankEdge * 0.68, bankEdge + 12.0, riverDist);
    if (creekBankCarve > 0.001 && sideLake.creekDist >= sideLake.creekHw) {
      const bankSlope = smoothstep(sideLake.creekHw, sideLake.creekHw + 16.0, sideLake.creekDist);
      const creekBankTarget = sideLake.creekWaterY + 0.24 + bankSlope * 2.1 + fineDetail * 0.16;
      height = lerp(height, Math.min(height, creekBankTarget), creekBankCarve * 0.92);
    }

    // 3) Carve submerged small creek channel continuously from main river into lake
    if (sideLake.creekDist < sideLake.creekHw) {
      const u = clamp(sideLake.creekDist / Math.max(1.0, sideLake.creekHw), 0, 1);
      const creekProfile = 1.0 - u * u;
      const creekBed =
        sideLake.creekWaterY - 1.55 * creekProfile + fineDetail * 0.12 * smoothstep(0.0, 0.85, u);
      const minCreekCore = (1.0 - smoothstep(0.45, 0.92, u)) * 0.72;
      const carvedCreek = Math.min(creekBed, sideLake.creekWaterY - minCreekCore);
      const mouthBlend = smoothstep(bankEdge * 0.55, bankEdge * 0.95, riverDist);
      height = lerp(Math.min(height, carvedCreek), carvedCreek, mouthBlend);
    }

    // 4) Carve submerged lake basin cleanly below lake water level
    if (sideLake.lakeEdgeDist < 0.0) {
      const lakeRNorm = clamp(
        (sideLake.lakeShoreR + sideLake.lakeEdgeDist) / Math.max(1.0, sideLake.lakeShoreR),
        0,
        1,
      );
      const lakeProfile = Math.pow(Math.max(0.0, 1.0 - lakeRNorm * lakeRNorm), 0.72);
      const lakeBed = sideLake.lakeWaterY - 3.65 * lakeProfile + fineDetail * 0.22 * lakeRNorm;
      const minLakeCore = (1.0 - smoothstep(0.55, 0.94, lakeRNorm)) * 0.95;
      height = Math.min(height, Math.min(lakeBed, sideLake.lakeWaterY - minLakeCore));
    }
  }

  let cafeTerrace = 0;
  let cafeOpening = 0;
  for (const site of sites) {
    const dx = wx - site.x;
    const dz = wz - site.z;
    if (Math.abs(dz) > 84 || Math.abs(dx) > 84) continue;
    const across = dx * site.frontZ - dz * site.frontX;
    const forward = dx * site.frontX + dz * site.frontZ;
    const beyondEnds = Math.max(0, Math.abs(across) - 10);
    const padDist = Math.hypot(beyondEnds, Math.max(0, Math.abs(forward) - 8));
    const grade = (1 - smoothstep(2, 14, padDist)) * smoothstep(3, 13, bankDistance);
    cafeTerrace = Math.max(cafeTerrace, grade);
    height = lerp(height, site.groundY, grade);
    const pathT = (forward - CAFE_PATH_START) / CAFE_PATH_LENGTH;
    if (pathT >= 0 && pathT <= 1) {
      const pathDist = Math.abs(across - cafePathOffset(site, pathT));
      cafeTerrace = Math.max(cafeTerrace, 1 - smoothstep(1.2, 3.6, pathDist));
    }
    // Open a view upstream through the crowns; keep the trees tucked behind the veranda.
    const openingDist = Math.hypot(beyondEnds, Math.max(0, -8 - forward, forward - 64));
    cafeOpening = Math.max(cafeOpening, 1 - smoothstep(5, 13, openingDist));
  }

  // Immediate shoreline moss & gravel zone right at the lake and creek water's edge
  let sideShoreMossGravel = 0;
  if (sideLake.inBounds) {
    const shoreWarp = (barNoise - 0.5) * 3.2;
    const lakeRim =
      smoothstep(-1.5, 0.4, sideLake.lakeEdgeDist) *
      (1.0 - smoothstep(5.5 + shoreWarp, 10.5 + shoreWarp, sideLake.lakeEdgeDist));
    const creekRim =
      smoothstep(sideLake.creekHw * 0.72, sideLake.creekHw * 0.95, sideLake.creekDist) *
      (1.0 - smoothstep(sideLake.creekHw + 3.6 + shoreWarp * 0.6, sideLake.creekHw + 7.2 + shoreWarp * 0.6, sideLake.creekDist));
    sideShoreMossGravel = clamp(Math.max(lakeRim, creekRim) * mainBankGuard, 0, 1);
  }

  // Moisture field: highest right on lake/creek moss-gravel shorelines and riverbanks
  const riverProximity = 1.0 - smoothstep(bankEdge * 0.8, bankEdge + 170.0, riverDist);
  const altDryness = smoothstep(130.0, 260.0, height - localWaterLevel);
  const moistureNoise = fbm2D(wx * 0.005, wz * 0.005, seedNum + 1877, 2) * 0.5 + 0.5;
  const moisture = clamp(
    0.48 +
      riverProximity * 0.45 +
      trib.moistureBoost +
      effectiveMeadowMask * 0.20 +
      sideShoreMossGravel * 0.42 -
      altDryness * 0.35 +
      (moistureNoise - 0.5) * 0.18,
    0,
    1,
  );

  const aboveWater = height - localWaterLevel;
  // Suppress gravel across the inner grass meadow & outer tree meadow, while keeping rich moss+gravel right at lake/creek shorelines
  const meadowGravelSuppress = 1.0 - effectiveMeadowMask * smoothstep(0.25, 0.62, aboveWater);
  const gravelMask = clamp(
    (gravelBarZone * 1.2 +
      (1.0 - smoothstep(0.0, 2.2, aboveWater)) * smoothstep(bankEdge * 0.65, bankEdge * 1.15, riverDist) * 0.75) *
      meadowGravelSuppress +
      sideShoreMossGravel * (0.76 + 0.22 * barNoise),
    0,
    1,
  );

  // Determine biome classification
  let biome: BiomeId = 'rainforest';
  if (aboveWater < 0.08) {
    biome = 'riverbed';
  } else if (gravelMask > 0.45 && aboveWater < 2.6) {
    biome = 'gravel_bar';
  } else if (effectiveClearingMask > 0.35 || (aboveWater < 4.5 && riverDist < bankEdge + 24.0)) {
    biome = 'riverbank';
  } else if (aboveWater > 145.0) {
    biome = 'high_ridge';
  }

  // Canopy density potential (0 inside river, creeks, lakes, and the open grass-only lake clearing!)
  const grove = fbm2D(wx * 0.011, wz * 0.008, seedNum + 2311, 2);
  const groveDensity = 0.48 + 0.52 * smoothstep(-0.38, 0.38, grove);
  const sideWaterClearance = smoothstep(0.95, 1.38, anyWaterShoreProx);
  const canopyPotential = clamp(
    smoothstep(0.8, 2.4, aboveWater) *
      (1.0 - gravelMask * 0.85) *
      (1.0 - smoothstep(185.0, 430.0, aboveWater)) *
      (1.0 - effectiveClearingMask) *
      sideWaterClearance *
      (1 - cafeOpening) * groveDensity,
    0,
    1,
  );

  return {
    height,
    waterLevel: localWaterLevel,
    riverDist,
    signedRiverOffset,
    riverHalfWidth: river.halfWidth,
    flowSpeed: river.flowSpeed,
    constriction: river.constriction,
    moisture,
    gravelMask,
    rockStrata,
    canopyPotential,
    tributaryMask: trib.valleyFactor,
    clearingMask: effectiveClearingMask,
    cafeTerrace,
    anyWaterShoreProx,
    biome,
  };
}

/**
 * Compute world-space terrain normal via central differences across absolute coordinates.
 * Sampling beyond chunk borders ensures 100% seamless lighting across chunk seams.
 */
export function sampleTerrainNormal(
  wx: number,
  wz: number,
  seedNum: number,
  step = 2.0,
): [number, number, number] {
  const hL = sampleTerrain(wx - step, wz, seedNum).height;
  const hR = sampleTerrain(wx + step, wz, seedNum).height;
  const hD = sampleTerrain(wx, wz - step, seedNum).height;
  const hU = sampleTerrain(wx, wz + step, seedNum).height;

  const nx = hL - hR;
  const ny = 2.0 * step;
  const nz = hD - hU;
  const invLen = 1 / Math.hypot(nx, ny, nz);
  return [nx * invLen, ny * invLen, nz * invLen];
}

/** Sheltered, moist slopes support taller trees than dry, exposed crests. */
export function matureTreeScale(t: TerrainSample, normalY: number): number {
  const exposure = smoothstep(110, 350, t.height - t.waterLevel);
  return (0.82 + 0.26 * t.moisture) * (1 - exposure * 0.35) * (0.76 + 0.24 * smoothstep(0.62, 0.94, normalY));
}

/** Estimate overhead clearance using the same habitats as the streamed forest. */
export function estimateCanopyTop(wx: number, wz: number, seedNum: number): {
  groundY: number;
  waterY: number;
  canopyTopY: number;
  riverDist: number;
  riverHalfWidth: number;
} {
  const t = sampleTerrain(wx, wz, seedNum);
  const [, ny] = sampleTerrainNormal(wx, wz, seedNum, 4.0);
  const treeCover = smoothstep(0, 0.14, t.canopyPotential) * smoothstep(0.58, 0.65, ny);
  const treeHeight = 25 * matureTreeScale(t, ny) * treeCover;
  const surfaceY = Math.max(t.height, t.waterLevel);
  return {
    groundY: t.height,
    waterY: t.waterLevel,
    canopyTopY: surfaceY + Math.max(treeHeight, 6.5 * t.cafeTerrace),
    riverDist: t.riverDist,
    riverHalfWidth: t.riverHalfWidth,
  };
}

/**
 * Analytical curvilinear river-space coordinates [acrossMeters, downstreamMeters].
 * Lines of constant `downstreamMeters` are orthogonal to the meandering river tangent,
 * and values depend purely on world (wx, wz), ensuring 100% seamless continuity across
 * all chunk boundaries and S-bends with zero wrap jumps or bend shear.
 */
export function computeRiverCurvilinearUv(
  wx: number,
  wz: number,
  river: RiverSample,
): [number, number] {
  const dx = wx - river.centerX;
  const across = dx * -river.tangentZ;
  const along = -wz + dx * river.tangentX * -river.tangentZ;
  return [across, along];
}

/**
 * Ray-march analytical terrain heights toward the sun to test whether solid mountain terrain
 * occludes direct sunlight at world (wx, wy, wz). Used for deterministic verification tests.
 */
export function isRayOccludedByMountains(
  wx: number,
  wy: number,
  wz: number,
  sunDirX: number,
  sunDirY: number,
  sunDirZ: number,
  seedNum: number,
  maxDist = 1750,
  stepMeters = 25,
): boolean {
  for (let d = stepMeters; d <= maxDist; d += stepMeters) {
    const px = wx + sunDirX * d;
    const py = wy + sunDirY * d;
    const pz = wz + sunDirZ * d;
    const terrainH = sampleTerrain(px, pz, seedNum).height;
    if (terrainH > py + 1.5) {
      return true;
    }
  }
  return false;
}
