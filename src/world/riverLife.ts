/**
 * Procedural aquatic flora (floating leaves, bèo cái, bèo tây, bèo tấm, azolla, lily pads)
 * and 3 realistic freshwater fish species (Golden Carp, Emerald-Silver River Perch/Tilapia,
 * Bronze River Catfish) with anatomically sculpted 3D meshes, procedural scale/botanical atlases,
 * exact density calculators, and independent swimming trajectory math.
 */

import * as THREE from 'three';
import { CHUNK_SIZE, hash2i, sampleRiverAtZ } from './math';

export const FLORA_DENSITY_MIN = 50;
export const FLORA_DENSITY_MAX = 1000;
export const DEFAULT_FLORA_DENSITY = 65;

export const FISH_DENSITY_MIN = 10;
export const FISH_DENSITY_MAX = 50;
export const DEFAULT_FISH_DENSITY = 30;

/** Number of 128m river chunks spanned symmetrically around the camera (16 chunks = 2,048m, ±1,024m). */
export const RIVER_LIFE_CHUNKS = 16;
export const RIVER_LIFE_SPAN_METERS = RIVER_LIFE_CHUNKS * CHUNK_SIZE;

/** Cohesive school sizes per freshwater fish species. */
export const FISH_SCHOOL_SIZES: Record<FishSpeciesId, number> = {
  0: 6, // Golden Carp (Cá Chép Vàng)
  1: 7, // Emerald-Silver River Perch (Cá Rô Phi)
  2: 4, // Bronze River Catfish (Cá Lăng / Trê Suối)
};

/** Reference baseline scale per species (1.0x reference) and randomized 1.0x..1.8x size multiplier range. */
export const FISH_REF_SCALES: Record<FishSpeciesId, number> = {
  0: 0.62, // Golden Carp reference (1.0x = 0.62m -> 1.8x = 1.12m)
  1: 0.48, // River Perch / Tilapia reference (1.0x = 0.48m -> 1.8x = 0.86m)
  2: 0.76, // River Catfish reference (1.0x = 0.76m -> 1.8x = 1.37m)
};
export const FISH_SIZE_MIN_MULT = 1.0;
export const FISH_SIZE_MAX_MULT = 1.8;

export type FishSpeciesId = 0 | 1 | 2; // 0 = Golden Carp, 1 = River Perch/Tilapia, 2 = River Catfish

/**
 * Compute randomized natural fish scale strictly within [1.0x, 1.8x] of species reference size.
 * School leaders bias naturally toward the upper half of the size range.
 */
export function computeFishScale(
  species: FishSpeciesId,
  rand01: number,
  isLeader = false,
): number {
  const r = clamp(rand01, 0, 1);
  const t = isLeader ? 0.52 + r * 0.48 : r;
  const mult = FISH_SIZE_MIN_MULT + t * (FISH_SIZE_MAX_MULT - FISH_SIZE_MIN_MULT);
  return FISH_REF_SCALES[species] * mult;
}

export interface FloraInstanceCounts {
  flatCount: number;
  rosetteCount: number;
  totalItemsRepresented: number;
}

export interface FishInstanceCounts {
  carp: number;
  perch: number;
  catfish: number;
  total: number;
}

export interface FishSchoolFormationOffset {
  formRight: number;
  formUp: number;
  formForward: number;
  memberIdxNorm: number;
}

export interface FishTrajectorySample {
  worldX: number;
  worldY: number;
  worldZ: number;
  headingX: number;
  headingZ: number;
  waterLevel: number;
  riverCenterX: number;
  riverHalfWidth: number;
  acrossMeters: number;
  downstreamS: number;
  depthBelowWater: number;
  behaviorMode: 0 | 1 | 2;
  schoolId: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Compute angle-independent symmetric river streaming window start S.
 * Depends ONLY on camera downstream position `camS` so rotating the camera never hides or pops objects.
 */
export function computeRiverLifeWindowStart(camS: number, spanMeters: number): number {
  return camS - spanMeters * 0.5;
}

/**
 * Compute GPU instance counts for mixed floating leaves & water plants at `densityPerChunk` (10..100 / chunk).
 */
export function computeFloraInstanceCounts(
  densityPerChunk: number,
  chunkCount: number,
  maxFlatInstances: number,
  maxRosetteInstances: number,
): FloraInstanceCounts {
  const d = clamp(densityPerChunk, FLORA_DENSITY_MIN, FLORA_DENSITY_MAX);
  const chunks = Math.max(1, chunkCount);
  const totalItems = Math.round(d * chunks);

  // 60% fallen leaves, duckweed, azolla & water lily pads; 40% sculpted 3D bèo cái & bèo tây rosettes
  const rawFlat = Math.round(totalItems * 0.60);
  const rawRosette = totalItems - rawFlat;

  const flatCount = Math.min(maxFlatInstances, Math.max(1, rawFlat));
  const rosetteCount = Math.min(maxRosetteInstances, Math.max(1, rawRosette));

  return {
    flatCount,
    rosetteCount,
    totalItemsRepresented: flatCount + rosetteCount,
  };
}

/**
 * Compute GPU instance counts for the 3 freshwater fish species at `densityPerChunk` (10..50 / chunk).
 */
export function computeFishInstanceCounts(
  densityPerChunk: number,
  chunkCount: number,
  maxPerSpecies: number,
): FishInstanceCounts {
  const d = clamp(densityPerChunk, FISH_DENSITY_MIN, FISH_DENSITY_MAX);
  const chunks = Math.max(1, chunkCount);
  const totalDesired = Math.max(3, Math.round(d * chunks));

  const carp = Math.min(maxPerSpecies, Math.max(1, Math.round(totalDesired * 0.36)));
  const perch = Math.min(maxPerSpecies, Math.max(1, Math.round(totalDesired * 0.40)));
  const catfish = Math.min(maxPerSpecies, Math.max(1, totalDesired - carp - perch));

  return {
    carp,
    perch,
    catfish,
    total: carp + perch + catfish,
  };
}

/**
 * Compute organic staggered 3D teardrop/V-wedge formation offset for a member inside its school.
 */
export function computeSchoolFormationOffset(
  memberInSchool: number,
  schoolSize: number,
  species: FishSpeciesId,
  schoolId: number,
  seedNum: number,
): FishSchoolFormationOffset {
  const hA = hash2i(schoolId * 13 + memberInSchool, species * 41 + 11, seedNum);
  const hB = hash2i(schoolId * 17 + memberInSchool, species * 67 + 23, seedNum);
  const hC = hash2i(schoolId * 23 + memberInSchool, species * 89 + 37, seedNum);

  const memberIdxNorm = schoolSize > 1 ? memberInSchool / (schoolSize - 1) : 0;
  // Natural lateral & longitudinal school spread proportioned for larger 1.0x..1.8x freshwater fish
  const lateralSpread = species === 1 ? 2.15 : species === 0 ? 2.65 : 2.95;
  const lengthSpread = species === 1 ? 3.8 : species === 0 ? 4.6 : 5.2;

  if (memberInSchool === 0) {
    // School leader swims at the front apex of the school
    return {
      formRight: (hA - 0.5) * 0.42,
      formUp: (hB - 0.5) * 0.10,
      formForward: lengthSpread * 0.30,
      memberIdxNorm: 0,
    };
  }

  // Alternating staggered left/right flanks trailing smoothly behind the leader
  const side = memberInSchool % 2 === 1 ? 1 : -1;
  const rank = Math.ceil(memberInSchool / 2); // 1, 1, 2, 2, 3, 3...
  const maxRank = Math.max(1, Math.ceil((schoolSize - 1) / 2));
  const rankT = rank / maxRank;

  const formRight = side * (0.75 + rankT * lateralSpread * (0.66 + hA * 0.42));
  const formForward = lengthSpread * (0.28 - rankT * 0.96) + (hB - 0.5) * 0.65;
  const formUp = (hC - 0.5) * (species === 2 ? 0.30 : 0.38);

  return {
    formRight,
    formUp,
    formForward,
    memberIdxNorm,
  };
}

/**
 * Pure deterministic twin of the GPU cohesive fish school trajectory shader.
 * All members of the same `schoolId` share the same leader path (upstream cruising,
 * figure-8 pool patrol, or wide elliptical arc — never passively drifting downstream!)
 * and hold a tight 3D school formation moving in the same unified direction.
 */
export function evaluateFishTrajectoryPoint(
  fishIndex: number,
  species: FishSpeciesId,
  schoolHomeS: number,
  schoolHomeAcrossNorm: number,
  time: number,
  seedNum: number,
): FishTrajectorySample {
  const schoolSize = FISH_SCHOOL_SIZES[species];
  const schoolId = Math.floor(fishIndex / schoolSize);
  const memberInSchool = fishIndex % schoolSize;

  // Shared school leader parameters (identical for every fish in the same school)
  const h0 = hash2i(schoolId, species * 31 + 7, seedNum);
  const h1 = hash2i(schoolId, species * 53 + 19, seedNum);
  const h2 = hash2i(schoolId, species * 79 + 43, seedNum);
  const h3 = hash2i(schoolId, species * 97 + 61, seedNum);
  const memberSeed = hash2i(fishIndex, species * 127 + 89, seedNum);

  const behaviorMode: 0 | 1 | 2 = h0 < 0.40 ? 0 : h0 < 0.74 ? 1 : 2;
  const phaseA = h1 * Math.PI * 2;
  const phaseB = h2 * Math.PI * 2;
  const speedScale = species === 0 ? 0.92 : species === 1 ? 1.15 : 0.82;

  const evalLeaderAt = (t: number) => {
    let s = schoolHomeS;
    let acrossNorm = schoolHomeAcrossNorm;

    if (behaviorMode === 0) {
      // Active upstream swimming (-S direction, directly AGAINST river current)
      const swimSpeed = (1.1 + h3 * 1.0) * speedScale;
      s = schoolHomeS - t * swimSpeed;
      acrossNorm = schoolHomeAcrossNorm * 0.72 + Math.sin(t * (0.26 + h1 * 0.18) + phaseA) * 0.20;
    } else if (behaviorMode === 1) {
      // Synchronized figure-8 / Lissajous foraging loop in a river pool
      const w = (0.19 + h3 * 0.17) * speedScale;
      const loopLen = 8.0 + h2 * 10.0;
      s = schoolHomeS + Math.sin(t * w + phaseA) * loopLen;
      acrossNorm = schoolHomeAcrossNorm * 0.68 + Math.sin(t * w * 2.0 + phaseB) * 0.22;
    } else {
      // Synchronized elliptical cruising arc across mid-channel and sheltered eddies
      const w = (0.16 + h3 * 0.15) * speedScale;
      const loopLen = 10.5 + h1 * 12.0;
      s = schoolHomeS + Math.cos(t * w + phaseA) * loopLen;
      acrossNorm = schoolHomeAcrossNorm * 0.62 + Math.sin(t * w + phaseA) * 0.28;
    }

    acrossNorm = clamp(acrossNorm, -0.74, 0.74);
    const wz = -s;
    const river = sampleRiverAtZ(wz, seedNum);
    const usableHalfWidth = Math.max(4.5, river.halfWidth - 4.8);
    const acrossMeters = acrossNorm * usableHalfWidth;
    const perpX = -river.tangentZ;
    const perpZ = river.tangentX;
    const wx = river.centerX + perpX * acrossMeters;
    const zWorld = wz + perpZ * acrossMeters;

    const baseDepth = species === 0 ? 0.46 : species === 1 ? 0.52 : 0.74;
    const depthAmp = species === 2 ? 0.22 : 0.18;
    const rawDepth = baseDepth + h3 * 0.30 + Math.sin(t * (0.36 + h2 * 0.22) + phaseB) * depthAmp;
    const maxSafeDepth = Math.max(0.65, river.bedDepth * (1.0 - acrossNorm * acrossNorm * 0.58) - 0.42);
    const depthBelowWater = clamp(rawDepth, 0.30, maxSafeDepth);

    return {
      wx,
      wy: river.waterLevel - depthBelowWater,
      wz: zWorld,
      river,
      acrossMeters,
      s,
      depthBelowWater,
    };
  };

  const form = computeSchoolFormationOffset(memberInSchool, schoolSize, species, schoolId, seedNum);
  // Fluid path-following time lag: trailing schoolmates flow smoothly along the leader's curved path
  const trailLag = Math.max(0, -form.formForward) * 0.22;
  const memberTime = time - trailLag;

  const lPrev = evalLeaderAt(memberTime - 0.14);
  const l0 = evalLeaderAt(memberTime);
  const lNext = evalLeaderAt(memberTime + 0.14);
  const dx = lNext.wx - lPrev.wx;
  const dy = lNext.wy - lPrev.wy;
  const dz = lNext.wz - lPrev.wz;
  const len = Math.hypot(dx, dy, dz) || 1;
  const fwdX = dx / len;
  const fwdY = dy / len;
  const fwdZ = dz / len;

  // Orthonormal right = normalize(cross(up(0,1,0), fwd))
  const rLen = Math.hypot(fwdZ, -fwdX) || 1;
  const rightX = fwdZ / rLen;
  const rightZ = -fwdX / rLen;

  const breatheA = Math.sin(time * (0.78 + memberSeed * 0.42) + memberSeed * 17.0);
  const breatheB = Math.cos(time * (0.66 + memberSeed * 0.34) + memberSeed * 29.0);
  const localFwdOffset = form.formForward * 0.42 + breatheB * 0.28;

  const worldX =
    l0.wx + rightX * (form.formRight + breatheA * 0.28) + fwdX * localFwdOffset;
  const worldZ =
    l0.wz + rightZ * (form.formRight + breatheA * 0.28) + fwdZ * localFwdOffset;
  const rawFishY = l0.wy + form.formUp + breatheB * 0.08 + fwdY * localFwdOffset;
  const maxY = l0.river.waterLevel - 0.28;
  const worldY = Math.min(maxY, rawFishY);

  const headingX = fwdX + rightX * (breatheB * 0.05);
  const headingZ = fwdZ + rightZ * (breatheB * 0.05);
  const hLen = Math.hypot(headingX, headingZ) || 1;

  return {
    worldX,
    worldY,
    worldZ,
    headingX: headingX / hLen,
    headingZ: headingZ / hLen,
    waterLevel: l0.river.waterLevel,
    riverCenterX: l0.river.centerX,
    riverHalfWidth: l0.river.halfWidth,
    acrossMeters: l0.acrossMeters,
    downstreamS: l0.s,
    depthBelowWater: l0.river.waterLevel - worldY,
    behaviorMode,
    schoolId,
  };
}

// ============================================================================
// 1. Procedural Botanical Floating Flora Texture Atlas (1024x1024, 4x2 tiles)
// ============================================================================

function drawEllipticLeaf(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  rx: number,
  ry: number,
  angle: number,
  baseCol: string,
  tipCol: string,
  veinCol: string,
  rimCol: string,
): void {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(angle);

  const grad = ctx.createLinearGradient(0, -ry, 0, ry);
  grad.addColorStop(0, tipCol);
  grad.addColorStop(0.55, baseCol);
  grad.addColorStop(1, rimCol);

  ctx.beginPath();
  ctx.moveTo(0, -ry);
  ctx.bezierCurveTo(rx * 1.12, -ry * 0.55, rx * 1.05, ry * 0.48, 0, ry);
  ctx.bezierCurveTo(-rx * 1.05, ry * 0.48, -rx * 1.12, -ry * 0.55, 0, -ry);
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();

  ctx.lineWidth = Math.max(1.5, rx * 0.045);
  ctx.strokeStyle = rimCol;
  ctx.stroke();

  // Midrib & lateral botanical veins
  ctx.beginPath();
  ctx.moveTo(0, -ry * 0.88);
  ctx.lineTo(0, ry * 0.94);
  ctx.strokeStyle = veinCol;
  ctx.lineWidth = Math.max(2, rx * 0.06);
  ctx.stroke();

  ctx.lineWidth = Math.max(1.1, rx * 0.028);
  for (let i = -3; i <= 3; i++) {
    const y0 = i * ry * 0.21;
    const span = Math.sqrt(Math.max(0.08, 1 - (y0 / ry) * (y0 / ry))) * rx * 0.84;
    ctx.beginPath();
    ctx.moveTo(0, y0 + ry * 0.06);
    ctx.quadraticCurveTo(span * 0.52, y0 - ry * 0.04, span, y0 - ry * 0.14);
    ctx.moveTo(0, y0 + ry * 0.06);
    ctx.quadraticCurveTo(-span * 0.52, y0 - ry * 0.04, -span, y0 - ry * 0.14);
    ctx.stroke();
  }

  // Stem petiole
  ctx.beginPath();
  ctx.moveTo(0, ry * 0.92);
  ctx.lineTo(rx * 0.08, ry * 1.14);
  ctx.lineWidth = Math.max(2, rx * 0.055);
  ctx.strokeStyle = rimCol;
  ctx.stroke();

  ctx.restore();
}

export function createFloatingFloraAtlas(maxAniso: number): THREE.CanvasTexture {
  const size = 1024;
  const tile = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  ctx.clearRect(0, 0, size, size);

  // Tile (0,0): Fresh Emerald Tropical Broadleaf
  drawEllipticLeaf(ctx, 128, 124, 62, 102, 0.08, '#3f7c2c', '#74b33c', '#9fd05e', '#264d1b');

  // Tile (1,0): Warm Golden-Amber Fallen Leaf (vivid natural contrast on teal river)
  drawEllipticLeaf(ctx, tile + 128, 124, 58, 98, -0.14, '#c4862d', '#e5b84b', '#ebd07a', '#7c4816');

  // Tile (2,0): Paired Copper-Russet Fallen Leaves
  drawEllipticLeaf(ctx, tile * 2 + 100, 140, 44, 78, -0.42, '#9a4f25', '#c87336', '#d89b62', '#5b2b12');
  drawEllipticLeaf(ctx, tile * 2 + 162, 118, 42, 74, 0.35, '#728931', '#a4b542', '#cad56f', '#43531b');

  // Tile (3,0): Bèo Tấm (Duckweed Cluster — 6 bright chartreuse floating ovals)
  const duckPads = [
    [tile * 3 + 122, 126, 36, 26, 0.2, '#62b338', '#98dc56'],
    [tile * 3 + 164, 102, 28, 21, -0.5, '#4c9e2d', '#86cc49'],
    [tile * 3 + 84, 106, 29, 22, 0.7, '#58ab34', '#92d652'],
    [tile * 3 + 148, 162, 26, 20, -0.2, '#47942a', '#7bc444'],
    [tile * 3 + 94, 158, 23, 18, 1.1, '#6abf40', '#a3e461'],
    [tile * 3 + 188, 140, 21, 16, 0.4, '#56a832', '#8cd24e'],
  ] as const;
  for (const [x, y, rx, ry, rot, c1, c2] of duckPads) {
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(rot);
    const g = ctx.createRadialGradient(-rx * 0.25, -ry * 0.25, 2, 0, 0, rx);
    g.addColorStop(0, c2);
    g.addColorStop(0.75, c1);
    g.addColorStop(1, '#2b6119');
    ctx.beginPath();
    ctx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
    ctx.fillStyle = g;
    ctx.fill();
    ctx.restore();
  }

  // Tile (0,1): Bèo Hoa Dâu (Azolla feathery floating fern cluster)
  ctx.save();
  ctx.translate(128, tile + 128);
  for (let i = 0; i < 18; i++) {
    const a = (i / 18) * Math.PI * 2 + (i % 3) * 0.14;
    const r = 18 + (i % 4) * 16;
    const px = Math.cos(a) * r;
    const py = Math.sin(a) * r;
    const rad = 16 + (i % 3) * 6;
    const g = ctx.createRadialGradient(px - 3, py - 3, 2, px, py, rad);
    if (i % 3 === 0) {
      g.addColorStop(0, '#9eb944');
      g.addColorStop(0.65, '#6e872b');
      g.addColorStop(1, '#4a4e1e');
    } else {
      g.addColorStop(0, '#8db03d');
      g.addColorStop(0.6, '#5f7c26');
      g.addColorStop(1, '#6f4222');
    }
    ctx.beginPath();
    ctx.ellipse(px, py, rad, rad * 0.72, a, 0, Math.PI * 2);
    ctx.fillStyle = g;
    ctx.fill();
  }
  ctx.restore();

  // Tile (1,1): Small Water Lily Pad (Lá Súng / Sen nhỏ with V-notch & radial veins)
  ctx.save();
  ctx.translate(tile + 128, tile + 128);
  const lilyGrad = ctx.createRadialGradient(-18, -18, 8, 0, 0, 102);
  lilyGrad.addColorStop(0, '#5ea343');
  lilyGrad.addColorStop(0.7, '#2f6d2c');
  lilyGrad.addColorStop(0.94, '#1f4e22');
  lilyGrad.addColorStop(1, '#3d2c28');
  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.arc(0, 0, 100, 0.24, Math.PI * 2 - 0.24);
  ctx.closePath();
  ctx.fillStyle = lilyGrad;
  ctx.fill();
  ctx.strokeStyle = 'rgba(138, 198, 96, 0.55)';
  ctx.lineWidth = 2;
  for (let i = 0; i < 11; i++) {
    const a = 0.45 + (i / 10) * (Math.PI * 2 - 0.9);
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(Math.cos(a) * 92, Math.sin(a) * 92);
    ctx.stroke();
  }
  ctx.restore();

  // Tile (2,1): Bèo Cái (Water Lettuce velvety fluted wedge petal for 3D rosettes)
  ctx.save();
  ctx.translate(tile * 2 + 128, tile + 132);
  const wlGrad = ctx.createLinearGradient(0, -108, 0, 100);
  wlGrad.addColorStop(0, '#b5e378');
  wlGrad.addColorStop(0.45, '#7fc252');
  wlGrad.addColorStop(0.85, '#4b8e32');
  wlGrad.addColorStop(1, '#356922');
  ctx.beginPath();
  ctx.moveTo(0, 98);
  ctx.bezierCurveTo(64, 58, 92, -32, 64, -92);
  ctx.quadraticCurveTo(32, -112, 0, -102);
  ctx.quadraticCurveTo(-32, -112, -64, -92);
  ctx.bezierCurveTo(-92, -32, -64, 58, 0, 98);
  ctx.closePath();
  ctx.fillStyle = wlGrad;
  ctx.fill();
  // Characteristic parallel fluted ribs of Pistia stratiotes (bèo cái)
  ctx.strokeStyle = 'rgba(215, 245, 168, 0.55)';
  ctx.lineWidth = 3;
  for (let k = -3; k <= 3; k++) {
    ctx.beginPath();
    ctx.moveTo(k * 6, 86);
    ctx.quadraticCurveTo(k * 20, -10, k * 19, -94);
    ctx.stroke();
  }
  ctx.restore();

  // Tile (3,1): Bèo Tây / Lục Bình (Glossy Water Hyacinth Leaf + subtle lavender flower edge)
  ctx.save();
  ctx.translate(tile * 3 + 128, tile + 132);
  const whGrad = ctx.createRadialGradient(-16, -24, 12, 0, 0, 98);
  whGrad.addColorStop(0, '#4f9e39');
  whGrad.addColorStop(0.65, '#266d26');
  whGrad.addColorStop(1, '#144419');
  ctx.beginPath();
  ctx.moveTo(0, 98);
  ctx.bezierCurveTo(78, 66, 98, -28, 52, -84);
  ctx.quadraticCurveTo(0, -110, -52, -84);
  ctx.bezierCurveTo(-98, -28, -78, 66, 0, 98);
  ctx.closePath();
  ctx.fillStyle = whGrad;
  ctx.fill();
  // Glossy specular sheen on Eichhornia leaf
  const gloss = ctx.createRadialGradient(-22, -26, 4, -22, -26, 48);
  gloss.addColorStop(0, 'rgba(205, 245, 170, 0.35)');
  gloss.addColorStop(1, 'rgba(205, 245, 170, 0.0)');
  ctx.fillStyle = gloss;
  ctx.fill();
  // Subtle curved veins
  ctx.strokeStyle = 'rgba(130, 200, 95, 0.35)';
  ctx.lineWidth = 2;
  for (let k = -3; k <= 3; k++) {
    ctx.beginPath();
    ctx.moveTo(0, 88);
    ctx.quadraticCurveTo(k * 28, 0, k * 12, -88);
    ctx.stroke();
  }
  ctx.restore();

  // Bottom half of 1024x1024 (rows 2-3): Lavender Water Hyacinth Flower Petal on Tile (0,2)
  ctx.save();
  ctx.translate(128, tile * 2 + 128);
  const flGrad = ctx.createRadialGradient(0, -18, 6, 0, 0, 88);
  flGrad.addColorStop(0, '#fff299'); // Golden central eye spot of lục bình blossom!
  flGrad.addColorStop(0.22, '#6870d8'); // Violet-indigo halo
  flGrad.addColorStop(0.55, '#b896ef'); // Soft lavender petal
  flGrad.addColorStop(1, '#8c66cc');
  ctx.beginPath();
  ctx.moveTo(0, 92);
  ctx.bezierCurveTo(64, 42, 74, -44, 0, -96);
  ctx.bezierCurveTo(-74, -44, -64, 42, 0, 92);
  ctx.closePath();
  ctx.fillStyle = flGrad;
  ctx.fill();
  ctx.restore();

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.anisotropy = Math.min(8, maxAniso);
  tex.needsUpdate = true;
  return tex;
}

// ============================================================================
// 2. Procedural Floating Flora 3D Meshes (Cupped Leaf + 3D Bèo Rosette)
// ============================================================================

/**
 * Gently arched/cupped 3D floating leaf & duckweed patch mesh (8 triangles).
 * UVs are normalized [0..1] inside a single atlas tile; vertex shader offsets into 4x4 grid.
 */
export function buildFloatingLeafGeometry(): THREE.BufferGeometry {
  const geo = new THREE.PlaneGeometry(0.46, 0.46, 2, 2);
  geo.rotateX(-Math.PI / 2);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const z = pos.getZ(i);
    // Gentle natural upward cup at edges & slight arch along midrib
    const edgeCup = (x * x + z * z) * 0.28;
    const arch = Math.cos(z * 4.5) * 0.015;
    pos.setY(i, 0.018 + edgeCup + arch);
  }
  geo.computeVertexNormals();
  return geo;
}

/**
 * Sculpted 3D multi-petal floating Bèo Cái / Bèo Tây rosette mesh (~26 triangles).
 * Uses `aPetalKind` attribute (0 = outer/inner rosette leaf, 1 = optional central violet blossom spike).
 */
export function buildFloatingRosetteGeometry(): THREE.BufferGeometry {
  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const petalKind: number[] = [];
  const indices: number[] = [];
  let vOffset = 0;

  const addLeafCard = (
    angle: number,
    radius: number,
    width: number,
    length: number,
    tiltUp: number,
    yBase: number,
    kind: number,
  ) => {
    const cosA = Math.cos(angle);
    const sinA = Math.sin(angle);
    const rx = -sinA;
    const rz = cosA;

    const tipX = cosA * (radius + length * Math.cos(tiltUp));
    const tipZ = sinA * (radius + length * Math.cos(tiltUp));
    const tipY = yBase + length * Math.sin(tiltUp);

    const midR = radius + length * 0.52 * Math.cos(tiltUp);
    const midY = yBase + length * 0.52 * Math.sin(tiltUp) + 0.025;
    const halfW = width * 0.5;

    // 5-vertex arched diamond leaf (base, mid-left, mid-center, mid-right, tip)
    const pts: Array<[number, number, number, number, number]> = [
      [cosA * radius, yBase, sinA * radius, 0.5, 0.04],
      [cosA * midR - rx * halfW, midY, sinA * midR - rz * halfW, 0.06, 0.52],
      [cosA * midR, midY - 0.018, sinA * midR, 0.5, 0.52],
      [cosA * midR + rx * halfW, midY, sinA * midR + rz * halfW, 0.94, 0.52],
      [tipX, tipY, tipZ, 0.5, 0.96],
    ];

    const nx = -cosA * Math.sin(tiltUp) * 0.45;
    const nz = -sinA * Math.sin(tiltUp) * 0.45;
    const ny = Math.sqrt(Math.max(0.2, 1 - nx * nx - nz * nz));

    for (const [px, py, pz, u, v] of pts) {
      positions.push(px, py, pz);
      normals.push(nx, ny, nz);
      uvs.push(u, v);
      petalKind.push(kind);
    }

    indices.push(
      vOffset + 0, vOffset + 1, vOffset + 2,
      vOffset + 0, vOffset + 2, vOffset + 3,
      vOffset + 1, vOffset + 4, vOffset + 2,
      vOffset + 2, vOffset + 4, vOffset + 3,
    );
    vOffset += 5;
  };

  // Outer ring of 6 broad floating leaves
  for (let i = 0; i < 6; i++) {
    const a = (i / 6) * Math.PI * 2;
    addLeafCard(a, 0.03, 0.24, 0.30, 0.28, 0.02, 0);
  }
  // Inner elevated ring of 4 upright rosette leaves
  for (let i = 0; i < 4; i++) {
    const a = (i / 4) * Math.PI * 2 + 0.42;
    addLeafCard(a, 0.015, 0.17, 0.22, 0.68, 0.035, 0);
  }
  // Optional central upright blossom petals (scaled to 0 in shader for bèo cái, shown on ~40% of bèo tây!)
  for (let i = 0; i < 3; i++) {
    const a = (i / 3) * Math.PI * 2 + 0.2;
    addLeafCard(a, 0.01, 0.11, 0.21, 1.15, 0.08, 1);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setAttribute('aPetalKind', new THREE.Float32BufferAttribute(petalKind, 1));
  geo.setIndex(indices);
  return geo;
}

// ============================================================================
// 3. Realistic Freshwater Fish Skin & Fin Atlas (1024x1024, 3 horizontal bands)
// ============================================================================

function drawFishSpeciesBand(
  ctx: CanvasRenderingContext2D,
  y0: number,
  bandH: number,
  width: number,
  species: FishSpeciesId,
): void {
  const bodyW = Math.floor(width * 0.72);
  const finX = bodyW;
  const finW = width - bodyW;

  // 1. Body dorsal-to-ventral countershading gradient (y0 = dorsal ridge, y0+bandH = belly)
  const bg = ctx.createLinearGradient(0, y0, 0, y0 + bandH);
  if (species === 0) {
    // Golden Freshwater Carp (Cá Chép Vàng): rich burnished amber-gold back -> bright honey flanks -> cream belly
    bg.addColorStop(0.0, '#7a3f0e');
    bg.addColorStop(0.22, '#c8731b');
    bg.addColorStop(0.48, '#e89d2f');
    bg.addColorStop(0.74, '#f3ca6b');
    bg.addColorStop(1.0, '#f5ebd0');
  } else if (species === 1) {
    // Emerald-Silver River Perch / Tilapia (Cá Rô Phi / Chẽm Sông)
    bg.addColorStop(0.0, '#223e2a');
    bg.addColorStop(0.24, '#3e6d4d');
    bg.addColorStop(0.48, '#87b09d');
    bg.addColorStop(0.75, '#cadad5');
    bg.addColorStop(1.0, '#eef4f2');
  } else {
    // Bronze River Catfish (Cá Lăng / Cá Trê Suối)
    bg.addColorStop(0.0, '#21201b');
    bg.addColorStop(0.28, '#464135');
    bg.addColorStop(0.56, '#6e6856');
    bg.addColorStop(0.80, '#a39c87');
    bg.addColorStop(1.0, '#d8d0ba');
  }
  ctx.fillStyle = bg;
  ctx.fillRect(0, y0, bodyW, bandH);

  // 2. Species markings (parr bars for Perch, koi/carp saddle shimmer for Carp, subtle bronze mottling for Catfish)
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, y0, bodyW, bandH);
  ctx.clip();

  if (species === 1) {
    // Characteristic vertical dark freshwater parr bars on River Perch / Tilapia
    for (let b = 0; b < 7; b++) {
      const bx = bodyW * (0.24 + b * 0.095);
      const bw = bodyW * 0.036;
      const barGrad = ctx.createLinearGradient(0, y0, 0, y0 + bandH * 0.72);
      barGrad.addColorStop(0, 'rgba(18, 36, 26, 0.56)');
      barGrad.addColorStop(0.65, 'rgba(28, 52, 38, 0.30)');
      barGrad.addColorStop(1, 'rgba(28, 52, 38, 0.0)');
      ctx.fillStyle = barGrad;
      ctx.fillRect(bx, y0, bw, bandH * 0.72);
    }
  } else if (species === 0) {
    // Subtle dark olive-copper dorsal saddle patches along Carp back
    for (let s = 0; s < 5; s++) {
      const sx = bodyW * (0.22 + s * 0.14);
      const rg = ctx.createRadialGradient(sx, y0 + bandH * 0.15, 6, sx, y0 + bandH * 0.22, bandH * 0.26);
      rg.addColorStop(0, 'rgba(92, 42, 8, 0.35)');
      rg.addColorStop(1, 'rgba(92, 42, 8, 0.0)');
      ctx.fillStyle = rg;
      ctx.fillRect(sx - bandH * 0.3, y0, bandH * 0.6, bandH * 0.55);
    }
  } else {
    // Subtle river catfish lateral mottling & pale lateral sensory line
    for (let m = 0; m < 14; m++) {
      const mx = bodyW * (0.18 + (m * 0.055));
      const my = y0 + bandH * (0.18 + ((m * 37) % 10) * 0.045);
      const rg = ctx.createRadialGradient(mx, my, 2, mx, my, 28);
      rg.addColorStop(0, 'rgba(24, 22, 16, 0.26)');
      rg.addColorStop(1, 'rgba(24, 22, 16, 0.0)');
      ctx.fillStyle = rg;
      ctx.fillRect(mx - 30, my - 30, 60, 60);
    }
  }

  // 3. Overlapping diamond scales (prominent on Carp & Perch; subtle glossy skin on Catfish)
  if (species !== 2) {
    const scaleR = species === 0 ? 15 : 11;
    const startX = Math.floor(bodyW * 0.21);
    ctx.lineWidth = species === 0 ? 1.5 : 1.1;
    for (let row = 0; row * scaleR * 0.85 < bandH; row++) {
      const sy = y0 + row * scaleR * 0.85;
      const xShift = (row & 1) * (scaleR * 0.58);
      for (let sx = startX + xShift; sx < bodyW - 6; sx += scaleR * 1.15) {
        ctx.strokeStyle =
          species === 0 ? 'rgba(110, 56, 10, 0.38)' : 'rgba(25, 48, 36, 0.24)';
        ctx.beginPath();
        ctx.arc(sx, sy, scaleR * 0.62, -Math.PI * 0.45, Math.PI * 0.45);
        ctx.stroke();

        // Tiny metallic scale glint
        ctx.strokeStyle =
          species === 0 ? 'rgba(255, 232, 158, 0.36)' : 'rgba(235, 255, 248, 0.32)';
        ctx.beginPath();
        ctx.arc(sx - 2, sy, scaleR * 0.44, -Math.PI * 0.3, Math.PI * 0.3);
        ctx.stroke();
      }
    }
  }

  // 4. Lateral sensory line
  ctx.beginPath();
  ctx.moveTo(bodyW * 0.21, y0 + bandH * 0.43);
  ctx.quadraticCurveTo(bodyW * 0.52, y0 + bandH * 0.48, bodyW * 0.96, y0 + bandH * 0.49);
  ctx.strokeStyle =
    species === 2 ? 'rgba(220, 215, 192, 0.35)' : 'rgba(255, 255, 240, 0.24)';
  ctx.lineWidth = 2.2;
  ctx.stroke();

  // 5. Anatomical gill cover (operculum arc at ~20% body length)
  ctx.beginPath();
  ctx.arc(bodyW * 0.14, y0 + bandH * 0.48, bandH * 0.29, -Math.PI * 0.38, Math.PI * 0.34);
  ctx.strokeStyle = 'rgba(16, 18, 14, 0.52)';
  ctx.lineWidth = 4;
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(bodyW * 0.145, y0 + bandH * 0.48, bandH * 0.28, -Math.PI * 0.35, Math.PI * 0.31);
  ctx.strokeStyle = 'rgba(255, 248, 224, 0.32)';
  ctx.lineWidth = 2;
  ctx.stroke();

  // 6. Realistic eye (iris, pupil, bright specular catchlight at ~9.5% from nose)
  const eyeX = bodyW * 0.095;
  const eyeY = y0 + bandH * 0.35;
  const eyeR = species === 2 ? bandH * 0.042 : bandH * 0.056;
  ctx.beginPath();
  ctx.arc(eyeX, eyeY, eyeR * 1.15, 0, Math.PI * 2);
  ctx.fillStyle = 'rgba(14, 16, 12, 0.65)';
  ctx.fill();

  ctx.beginPath();
  ctx.arc(eyeX, eyeY, eyeR, 0, Math.PI * 2);
  ctx.fillStyle = species === 0 ? '#f0be4a' : species === 1 ? '#d8e6da' : '#b89652';
  ctx.fill();

  ctx.beginPath();
  ctx.arc(eyeX, eyeY, eyeR * 0.58, 0, Math.PI * 2);
  ctx.fillStyle = '#090b0d';
  ctx.fill();

  ctx.beginPath();
  ctx.arc(eyeX - eyeR * 0.22, eyeY - eyeR * 0.24, eyeR * 0.2, 0, Math.PI * 2);
  ctx.fillStyle = '#ffffff';
  ctx.fill();

  ctx.restore();

  // 7. Ray-striated translucent fin band (right 28% of texture)
  const fg = ctx.createLinearGradient(finX, y0, finX + finW, y0);
  if (species === 0) {
    fg.addColorStop(0, '#c26b1b');
    fg.addColorStop(0.55, '#e89d3b');
    fg.addColorStop(1, '#f4cf86');
  } else if (species === 1) {
    fg.addColorStop(0, '#4c755e');
    fg.addColorStop(0.65, '#8cb09f');
    fg.addColorStop(1, '#d89a84'); // Subtle coral fin tips
  } else {
    fg.addColorStop(0, '#363228');
    fg.addColorStop(0.6, '#5c5546');
    fg.addColorStop(1, '#8c8370');
  }
  ctx.fillStyle = fg;
  ctx.fillRect(finX, y0, finW, bandH);

  // Crisp radiating bony fin rays
  ctx.strokeStyle = 'rgba(255, 250, 232, 0.28)';
  ctx.lineWidth = 2;
  for (let r = 0; r < 24; r++) {
    const ry = y0 + ((r + 0.5) / 24) * bandH;
    ctx.beginPath();
    ctx.moveTo(finX, ry);
    ctx.lineTo(finX + finW, ry);
    ctx.stroke();
  }
}

export function createFishSkinAtlas(maxAniso: number): THREE.CanvasTexture {
  const size = 1024;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;

  const bandH = Math.floor(size / 3);
  drawFishSpeciesBand(ctx, 0, bandH, size, 0);
  drawFishSpeciesBand(ctx, bandH, bandH, size, 1);
  drawFishSpeciesBand(ctx, bandH * 2, size - bandH * 2, size, 2);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.anisotropy = Math.min(8, maxAniso);
  tex.needsUpdate = true;
  return tex;
}

// ============================================================================
// 4. Anatomically Sculpted 3D Freshwater Fish Geometries (3 Distinct Species)
// ============================================================================

interface FishBodyStation {
  t: number; // 0 = nose (+Z), 1 = tail peduncle (-Z)
  halfW: number; // lateral half-width
  dorsalY: number; // top height above centerline
  ventralY: number; // bottom depth below centerline (negative)
}

const CARP_PROFILE: FishBodyStation[] = [
  { t: 0.0, halfW: 0.012, dorsalY: 0.012, ventralY: -0.014 },
  { t: 0.07, halfW: 0.058, dorsalY: 0.068, ventralY: -0.052 },
  { t: 0.16, halfW: 0.095, dorsalY: 0.125, ventralY: -0.092 },
  { t: 0.28, halfW: 0.122, dorsalY: 0.175, ventralY: -0.124 },
  { t: 0.42, halfW: 0.128, dorsalY: 0.188, ventralY: -0.132 },
  { t: 0.56, halfW: 0.106, dorsalY: 0.160, ventralY: -0.114 },
  { t: 0.70, halfW: 0.072, dorsalY: 0.112, ventralY: -0.082 },
  { t: 0.83, halfW: 0.042, dorsalY: 0.068, ventralY: -0.054 },
  { t: 0.94, halfW: 0.026, dorsalY: 0.048, ventralY: -0.042 },
  { t: 1.0, halfW: 0.016, dorsalY: 0.042, ventralY: -0.038 },
];

const PERCH_PROFILE: FishBodyStation[] = [
  { t: 0.0, halfW: 0.010, dorsalY: 0.010, ventralY: -0.010 },
  { t: 0.08, halfW: 0.045, dorsalY: 0.084, ventralY: -0.064 },
  { t: 0.18, halfW: 0.072, dorsalY: 0.158, ventralY: -0.118 },
  { t: 0.32, halfW: 0.086, dorsalY: 0.214, ventralY: -0.156 },
  { t: 0.48, halfW: 0.082, dorsalY: 0.205, ventralY: -0.150 },
  { t: 0.64, halfW: 0.064, dorsalY: 0.154, ventralY: -0.112 },
  { t: 0.78, halfW: 0.042, dorsalY: 0.094, ventralY: -0.072 },
  { t: 0.90, halfW: 0.024, dorsalY: 0.058, ventralY: -0.050 },
  { t: 1.0, halfW: 0.015, dorsalY: 0.052, ventralY: -0.046 },
];

const CATFISH_PROFILE: FishBodyStation[] = [
  { t: 0.0, halfW: 0.044, dorsalY: 0.018, ventralY: -0.024 },
  { t: 0.08, halfW: 0.096, dorsalY: 0.052, ventralY: -0.054 },
  { t: 0.18, halfW: 0.112, dorsalY: 0.086, ventralY: -0.072 },
  { t: 0.32, halfW: 0.104, dorsalY: 0.104, ventralY: -0.078 },
  { t: 0.48, halfW: 0.086, dorsalY: 0.096, ventralY: -0.070 },
  { t: 0.64, halfW: 0.062, dorsalY: 0.074, ventralY: -0.054 },
  { t: 0.78, halfW: 0.040, dorsalY: 0.052, ventralY: -0.040 },
  { t: 0.90, halfW: 0.024, dorsalY: 0.036, ventralY: -0.030 },
  { t: 1.0, halfW: 0.014, dorsalY: 0.030, ventralY: -0.026 },
];

/**
 * Build a realistic 3D articulated freshwater fish geometry facing +Z (nose at +0.52, tail tip at -0.78).
 * Includes custom `aBodyCoord` (vec2(bodyT 0..1, finMask 0..1)) for GPU S-wave swimming & fin flutter.
 */
export function buildFreshwaterFishGeometry(species: FishSpeciesId): THREE.BufferGeometry {
  const profile =
    species === 0 ? CARP_PROFILE : species === 1 ? PERCH_PROFILE : CATFISH_PROFILE;
  const bodyLen = species === 2 ? 1.18 : species === 0 ? 1.0 : 0.88;
  const noseZ = bodyLen * 0.48;

  // UV band vertical bounds in 1024x1024 atlas (Three.js canvas V=1 is top of canvas!)
  const vBandTop = 1.0 - species / 3.0 - 0.012;
  const vBandBot = 1.0 - (species + 1) / 3.0 + 0.012;
  const vBandMid = (vBandTop + vBandBot) * 0.5;
  const mapV = (dorsalToVentral01: number) =>
    vBandTop + (vBandBot - vBandTop) * clamp(dorsalToVentral01, 0, 1);

  const positions: number[] = [];
  const uvs: number[] = [];
  const bodyCoords: number[] = []; // [bodyT, finMask]
  const indices: number[] = [];
  let vCursor = 0;

  // --- 1. Sculpted Fusiform Body Loft (10 radial segments per station) ---
  const radialSegs = 10;
  const rings = profile.length;

  for (let i = 0; i < rings; i++) {
    const st = profile[i];
    const z = noseZ - st.t * bodyLen;
    const u = st.t * 0.70;

    for (let r = 0; r <= radialSegs; r++) {
      // theta = 0 at dorsal spine, PI/2 right flank, PI ventral belly, 3PI/2 left flank
      const theta = (r / radialSegs) * Math.PI * 2;
      const sinT = Math.sin(theta);
      const cosT = Math.cos(theta);

      // Slight dorsal-to-ventral asymmetry for authentic fish cross-section
      const y = cosT >= 0 ? cosT * st.dorsalY : -cosT * st.ventralY;
      const x = sinT * st.halfW;

      // Mirror dorsal(0)->ventral(1) cleanly on both left & right flanks
      const dv01 = (1.0 - cosT) * 0.5;
      positions.push(x, y, z);
      uvs.push(u, mapV(dv01));
      bodyCoords.push(st.t * 0.78, 0.0);
    }
  }

  const stride = radialSegs + 1;
  for (let i = 0; i < rings - 1; i++) {
    for (let r = 0; r < radialSegs; r++) {
      const a = i * stride + r;
      const b = a + 1;
      const c = a + stride;
      const d = c + 1;
      indices.push(a, b, c, b, d, c);
    }
  }
  vCursor = rings * stride;

  // Close nose tip cleanly
  const noseCenterIdx = vCursor++;
  positions.push(0, 0, noseZ + 0.025);
  uvs.push(0.0, vBandMid);
  bodyCoords.push(0.0, 0.0);
  for (let r = 0; r < radialSegs; r++) {
    indices.push(noseCenterIdx, r + 1, r);
  }

  // Helper to append a double-sided sculpted 3D fin quad or fan (so fins catch light cleanly from every angle)
  const addFinQuad = (
    p0: [number, number, number, number],
    p1: [number, number, number, number],
    p2: [number, number, number, number],
    p3: [number, number, number, number],
    u0 = 0.74,
    u1 = 0.98,
    finStrength = 0.75,
  ) => {
    const base = vCursor;
    const pts = [p0, p1, p2, p3];
    const uvPts: Array<[number, number]> = [
      [u0, mapV(0.15)],
      [u1, mapV(0.15)],
      [u1, mapV(0.85)],
      [u0, mapV(0.85)],
    ];
    for (let k = 0; k < 4; k++) {
      positions.push(pts[k][0], pts[k][1], pts[k][2]);
      uvs.push(uvPts[k][0], uvPts[k][1]);
      bodyCoords.push(pts[k][3], k === 1 || k === 2 ? finStrength : finStrength * 0.25);
    }
    // Front & back faces
    indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
    indices.push(base, base + 2, base + 1, base, base + 3, base + 2);
    vCursor += 4;
  };

  const zAt = (t: number) => noseZ - t * bodyLen;

  // --- 2. Forked / Lunate Caudal Tail Fin ---
  const tailBaseZ = zAt(0.98);
  const tailLen = species === 0 ? 0.34 : species === 2 ? 0.36 : 0.28;
  const tailSpread = species === 0 ? 0.24 : species === 2 ? 0.22 : 0.20;
  const forkDepth = species === 1 ? 0.06 : 0.13;

  // Upper tail lobe
  addFinQuad(
    [0, 0.036, tailBaseZ, 0.78],
    [0, tailSpread, tailBaseZ - tailLen, 1.0],
    [0, 0.015, tailBaseZ - tailLen + forkDepth, 0.94],
    [0, 0.0, tailBaseZ, 0.78],
    0.74,
    0.99,
    0.95,
  );
  // Lower tail lobe
  addFinQuad(
    [0, 0.0, tailBaseZ, 0.78],
    [0, -0.015, tailBaseZ - tailLen + forkDepth, 0.94],
    [0, -tailSpread, tailBaseZ - tailLen, 1.0],
    [0, -0.036, tailBaseZ, 0.78],
    0.74,
    0.99,
    0.95,
  );

  // --- 3. Species-Specific Dorsal Fin (+ Adipose Fin on Catfish) ---
  if (species === 0) {
    // Carp: long flowing dorsal crest
    addFinQuad(
      [0, 0.17, zAt(0.34), 0.28],
      [0, 0.31, zAt(0.42), 0.36],
      [0, 0.21, zAt(0.76), 0.64],
      [0, 0.095, zAt(0.74), 0.60],
      0.74,
      0.98,
      0.65,
    );
  } else if (species === 1) {
    // River Perch / Tilapia: prominent tall spiny + soft dorsal sail
    addFinQuad(
      [0, 0.18, zAt(0.24), 0.22],
      [0, 0.34, zAt(0.36), 0.32],
      [0, 0.26, zAt(0.74), 0.62],
      [0, 0.11, zAt(0.74), 0.60],
      0.74,
      0.98,
      0.6,
    );
  } else {
    // Catfish: crisp tall anterior dorsal fin + distinct rear adipose fin
    addFinQuad(
      [0, 0.095, zAt(0.28), 0.24],
      [0, 0.25, zAt(0.35), 0.30],
      [0, 0.16, zAt(0.46), 0.38],
      [0, 0.09, zAt(0.44), 0.36],
      0.74,
      0.98,
      0.65,
    );
    addFinQuad(
      [0, 0.068, zAt(0.65), 0.52],
      [0, 0.125, zAt(0.74), 0.60],
      [0, 0.08, zAt(0.84), 0.68],
      [0, 0.04, zAt(0.84), 0.68],
      0.74,
      0.94,
      0.45,
    );
  }

  // --- 4. Paired Pectoral Fins (swept outward & back behind gills) ---
  const pecZ0 = zAt(0.22);
  const pecZ1 = zAt(0.38);
  const pecXBase = species === 1 ? 0.062 : 0.088;
  const pecSpan = species === 0 ? 0.23 : species === 2 ? 0.22 : 0.18;
  const pecYBase = species === 2 ? -0.048 : -0.068;

  for (const side of [-1, 1]) {
    addFinQuad(
      [side * pecXBase, pecYBase, pecZ0, 0.18],
      [side * (pecXBase + pecSpan), pecYBase - 0.055, pecZ0 - 0.12, 0.28],
      [side * (pecXBase + pecSpan * 0.72), pecYBase - 0.07, pecZ1 - 0.08, 0.34],
      [side * pecXBase * 0.88, pecYBase - 0.02, pecZ1, 0.30],
      0.74,
      0.98,
      0.85,
    );
  }

  // --- 5. Paired Pelvic Fins & Anal Fin ---
  for (const side of [-1, 1]) {
    addFinQuad(
      [side * 0.032, -0.092, zAt(0.44), 0.35],
      [side * 0.115, -0.175, zAt(0.56), 0.46],
      [side * 0.082, -0.165, zAt(0.60), 0.50],
      [side * 0.028, -0.095, zAt(0.54), 0.43],
      0.74,
      0.96,
      0.65,
    );
  }
  addFinQuad(
    [0, -0.082, zAt(0.66), 0.52],
    [0, -0.185, zAt(0.75), 0.62],
    [0, -0.135, zAt(0.86), 0.70],
    [0, -0.048, zAt(0.84), 0.68],
    0.74,
    0.96,
    0.7,
  );

  // --- 6. Swept-Back Whisker Barbels for River Catfish (and short barbels for Carp) ---
  if (species === 2 || species === 0) {
    const barbelLen = species === 2 ? 0.34 : 0.09;
    const barbelThick = species === 2 ? 0.011 : 0.007;
    const bStartZ = zAt(0.04);
    for (const side of [-1, 1]) {
      addFinQuad(
        [side * 0.035, -0.012, bStartZ, 0.04],
        [side * (0.045 + barbelLen * 0.75), -0.045, bStartZ - barbelLen * 0.82, 0.22],
        [side * (0.045 + barbelLen * 0.75), -0.045 - barbelThick, bStartZ - barbelLen * 0.82, 0.22],
        [side * 0.035, -0.012 - barbelThick * 1.4, bStartZ, 0.04],
        0.74,
        0.84,
        0.9,
      );
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setAttribute('aBodyCoord', new THREE.Float32BufferAttribute(bodyCoords, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}
