/**
 * High-resolution procedural tileable PBR texture library for RIVERWILD terrain:
 * - Fractured tropical karst limestone cliff rock with vertical fissures (albedo + normal)
 * - Lush mossy tropical rainforest floor & humus (albedo + tangent-space normal)
 * - Rounded wet river pebbles & gravel bar stones (albedo + tangent-space normal)
 *
 * 100% procedural (zero external asset downloads), strictly tileable via periodic wrapping,
 * with mipmaps and max anisotropy.
 */

import * as THREE from 'three';

export interface TerrainTextureSet {
  rockAlbedo: THREE.DataTexture;
  rockNormal: THREE.DataTexture;
  boulderAlbedo: THREE.DataTexture;
  boulderNormal: THREE.DataTexture;
  forestAlbedo: THREE.DataTexture;
  forestNormal: THREE.DataTexture;
  gravelAlbedo: THREE.DataTexture;
  gravelNormal: THREE.DataTexture;
  dispose: () => void;
}

function hash2Periodic(ix: number, iy: number, period: number, seed: number): number {
  const x = ((ix % period) + period) % period;
  const y = ((iy % period) + period) % period;
  let n = Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(seed, 1442695041);
  n = (n ^ (n >>> 13)) >>> 0;
  n = Math.imul(n, 1274126177) >>> 0;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

function valueNoisePeriodic(u: number, v: number, period: number, seed: number): number {
  const x = u * period;
  const y = v * period;
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const sx = fx * fx * (3 - 2 * fx);
  const sy = fy * fy * (3 - 2 * fy);

  const a = hash2Periodic(ix, iy, period, seed);
  const b = hash2Periodic(ix + 1, iy, period, seed);
  const c = hash2Periodic(ix, iy + 1, period, seed);
  const d = hash2Periodic(ix + 1, iy + 1, period, seed);

  return (a + (b - a) * sx) + ((c + (d - c) * sx) - (a + (b - a) * sx)) * sy;
}

function fbmPeriodic(u: number, v: number, basePeriod: number, octaves: number, seed: number): number {
  let sum = 0;
  let amp = 0.5;
  let norm = 0;
  let p = basePeriod;
  for (let i = 0; i < octaves; i++) {
    sum += amp * valueNoisePeriodic(u, v, p, seed + i * 977);
    norm += amp;
    p *= 2;
    amp *= 0.5;
  }
  return sum / norm;
}

function ridgedPeriodic(u: number, v: number, basePeriod: number, octaves: number, seed: number): number {
  let sum = 0;
  let amp = 0.5;
  let norm = 0;
  let p = basePeriod;
  for (let i = 0; i < octaves; i++) {
    const n = 1.0 - Math.abs(valueNoisePeriodic(u, v, p, seed + i * 1301) * 2.0 - 1.0);
    sum += n * n * amp;
    norm += amp;
    p *= 2;
    amp *= 0.52;
  }
  return sum / norm;
}

function valueNoiseAnisoPeriodic(
  u: number,
  v: number,
  px: number,
  py: number,
  seed: number,
): number {
  const x = u * px;
  const y = v * py;
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const sx = fx * fx * (3 - 2 * fx);
  const sy = fy * fy * (3 - 2 * fy);

  const a = hash2Periodic(ix, iy, px, seed);
  const b = hash2Periodic(ix + 1, iy, px, seed);
  const c = hash2Periodic(ix, iy + 1, py, seed + 17);
  const d = hash2Periodic(ix + 1, iy + 1, py, seed + 17);
  // Ensure strict periodic wrap on both axes using separate integer hash per (ix%px, iy%py)
  void a;
  void b;
  void c;
  void d;
  const x0 = ((ix % px) + px) % px;
  const x1 = ((ix + 1) % px + px) % px;
  const y0 = ((iy % py) + py) % py;
  const y1 = ((iy + 1) % py + py) % py;
  const h00 = hash2Periodic(x0, y0, Math.max(px, py) + 1024, seed);
  const h10 = hash2Periodic(x1, y0, Math.max(px, py) + 1024, seed);
  const h01 = hash2Periodic(x0, y1, Math.max(px, py) + 1024, seed);
  const h11 = hash2Periodic(x1, y1, Math.max(px, py) + 1024, seed);

  return (h00 + (h10 - h00) * sx) + ((h01 + (h11 - h01) * sx) - (h00 + (h10 - h00) * sx)) * sy;
}

function anisoFbmPeriodic(
  u: number,
  v: number,
  px: number,
  py: number,
  octaves: number,
  seed: number,
): number {
  let sum = 0;
  let amp = 0.5;
  let norm = 0;
  let cx = px;
  let cy = py;
  for (let i = 0; i < octaves; i++) {
    sum += amp * valueNoiseAnisoPeriodic(u, v, cx, cy, seed + i * 1109);
    norm += amp;
    cx *= 2;
    cy *= 2;
    amp *= 0.5;
  }
  return sum / norm;
}

function anisoRidgedPeriodic(
  u: number,
  v: number,
  px: number,
  py: number,
  octaves: number,
  seed: number,
): number {
  let sum = 0;
  let amp = 0.5;
  let norm = 0;
  let cx = px;
  let cy = py;
  for (let i = 0; i < octaves; i++) {
    const n = 1.0 - Math.abs(valueNoiseAnisoPeriodic(u, v, cx, cy, seed + i * 1423) * 2.0 - 1.0);
    sum += n * n * amp;
    norm += amp;
    cx *= 2;
    cy *= 2;
    amp *= 0.52;
  }
  return sum / norm;
}

/** Periodic Worley cellular distance (F1 and F2 - F1 edge crack metric) with optional anisotropic cellsX/cellsY. */
function worleyPeriodic(
  u: number,
  v: number,
  cellsX: number,
  seed: number,
  cellsY = cellsX,
): { f1: number; edge: number; cellId: number } {
  const x = u * cellsX;
  const y = v * cellsY;
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;

  let min1 = 10;
  let min2 = 10;
  let bestId = 0;

  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++) {
      const cx = ix + dx;
      const cy = iy + dy;
      const jx = hash2Periodic(cx, cy, cellsX, seed) * 0.84 + 0.08;
      const jy = hash2Periodic(cx, cy, cellsY, seed + 5113) * 0.84 + 0.08;
      const d = Math.hypot(dx + jx - fx, dy + jy - fy);
      if (d < min1) {
        min2 = min1;
        min1 = d;
        bestId = hash2Periodic(cx, cy, Math.max(cellsX, cellsY), seed + 9173);
      } else if (d < min2) {
        min2 = d;
      }
    }
  }
  return { f1: min1, edge: min2 - min1, cellId: bestId };
}

function heightToNormalTexture(
  heightField: Float32Array,
  size: number,
  strength: number,
  maxAniso: number,
): THREE.DataTexture {
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    const ym = (y - 1 + size) % size;
    const yp = (y + 1) % size;
    for (let x = 0; x < size; x++) {
      const xm = (x - 1 + size) % size;
      const xp = (x + 1) % size;

      const hL = heightField[y * size + xm];
      const hR = heightField[y * size + xp];
      const hD = heightField[ym * size + x];
      const hU = heightField[yp * size + x];

      const nx = (hL - hR) * strength;
      const ny = (hD - hU) * strength;
      const nz = 1.0;
      const invLen = 1 / Math.hypot(nx, ny, nz);

      const o = (y * size + x) * 4;
      data[o] = Math.round((nx * invLen * 0.5 + 0.5) * 255);
      data[o + 1] = Math.round((ny * invLen * 0.5 + 0.5) * 255);
      data[o + 2] = Math.round((nz * invLen * 0.5 + 0.5) * 255);
      data[o + 3] = Math.round(Math.min(1, Math.max(0, heightField[y * size + x])) * 255);
    }
  }

  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.anisotropy = Math.min(8, maxAniso);
  tex.needsUpdate = true;
  return tex;
}

function createAlbedoTexture(
  rgba: Uint8Array,
  size: number,
  maxAniso: number,
): THREE.DataTexture {
  const tex = new THREE.DataTexture(rgba, size, size, THREE.RGBAFormat);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.anisotropy = Math.min(8, maxAniso);
  tex.needsUpdate = true;
  return tex;
}

function clamp255(v: number): number {
  return v < 0 ? 0 : v > 255 ? 255 : Math.round(v);
}

/**
 * 1) Weathered tropical karst / limestone micro-grain PBR texture (512x512)
 *    Provides crisp pitted limestone mineral grain and sharp micro-chip relief in cool
 *    charcoal-slate tones with zero directional stripes or periodic grid lines (all macro
 *    vertical columns, fractured blocks & chasms are synthesized non-repeating in GLSL).
 */
function buildRockTextures(size: number, maxAniso: number) {
  const albedo = new Uint8Array(size * size * 4);
  const heights = new Float32Array(size * size);

  const smoothstep01 = (e0: number, e1: number, x: number) => {
    const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
    return t * t * (3 - 2 * t);
  };

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;

      // Craggy isotropic limestone pitting, sharp mineral chips & porous grain
      const broadMottle = fbmPeriodic(u, v, 6, 3, 307);
      const midCrag = ridgedPeriodic(u, v, 10, 3, 521);
      const midGrain = fbmPeriodic(u, v, 16, 3, 631);
      const finePits = fbmPeriodic(u, v, 36, 3, 743);
      const microPores = ridgedPeriodic(u, v, 44, 2, 857);
      const chip = worleyPeriodic(u, v, 16, 971, 16);
      const chipFacet = smoothstep01(0.02, 0.20, chip.edge) * (0.55 + 0.45 * chip.cellId);

      const h = Math.min(
        1,
        Math.max(
          0,
          broadMottle * 0.20 +
            midCrag * 0.24 +
            midGrain * 0.18 +
            finePits * 0.16 +
            microPores * 0.10 +
            chipFacet * 0.12,
        ),
      );
      heights[y * size + x] = h;

      // Cool weathered ash-grey / charcoal-slate limestone palette (zero warm brown cast)
      const mineralVar = fbmPeriodic(u, v, 8, 3, 1049);
      const sootShade = 0.72 + 0.34 * mineralVar;
      const chipShadow = 0.72 + 0.28 * smoothstep01(0.01, 0.18, chip.edge);

      const baseLum =
        102 +
        h * 64 +
        (midCrag - 0.5) * 32 +
        (finePits - 0.5) * 26 +
        (microPores - 0.5) * 20;

      const r = baseLum * 0.94 * sootShade * chipShadow;
      const g = baseLum * 0.97 * sootShade * chipShadow;
      const b = baseLum * 1.03 * sootShade * chipShadow;

      const o = (y * size + x) * 4;
      albedo[o] = clamp255(r);
      albedo[o + 1] = clamp255(g);
      albedo[o + 2] = clamp255(b);
      albedo[o + 3] = 255;
    }
  }

  return {
    albedo: createAlbedoTexture(albedo, size, maxAniso),
    normal: heightToNormalTexture(heights, size, 7.6, maxAniso),
  };
}

/**
 * 1B) Pale sun-bleached riverbank boulder PBR texture (512x512)
 *     Crisp directional fluted granite/limestone grain (zero cellular/Voronoi webs),
 *     fine crystalline mineral grit, distinct warm ochre streaks, and crisp dark charcoal flecks.
 */
function buildBoulderTextures(size: number, maxAniso: number) {
  const albedo = new Uint8Array(size * size * 4);
  const heights = new Float32Array(size * size);

  const smoothstep01 = (e0: number, e1: number, x: number) => {
    const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
    return t * t * (3 - 2 * t);
  };

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;

      // Taut organic warp so sheared stone flutes stay crisp and parallel like real fractured granite
      const warpU = ((u + (fbmPeriodic(u, v, 4, 2, 2111) - 0.5) * 0.028) % 1 + 1) % 1;
      const warpV = ((v + (fbmPeriodic(u, v, 4, 2, 2221) - 0.5) * 0.022) % 1 + 1) % 1;

      // 1) Crisp parallel/sub-parallel fluted stone ribs & incised grooves (px > py => elongated along v)
      const flutesBroad = anisoFbmPeriodic(warpU, warpV, 16, 4, 3, 2333);
      const flutesSharp = anisoRidgedPeriodic(warpU, warpV, 28, 6, 3, 2441);
      const flutesFine = anisoRidgedPeriodic(warpU, warpV, 52, 11, 2, 2557);

      // 2) Natural stepped rock facets & fine gritty granite crystal pores (pure fBm/ridged, zero Worley)
      const shelfMacro = fbmPeriodic(warpU, warpV, 6, 3, 2663);
      const microChip = ridgedPeriodic(u, v, 32, 2, 2777);
      const midGrit = fbmPeriodic(u, v, 28, 3, 2887);
      const fineSand = fbmPeriodic(u, v, 72, 2, 2999);

      // Combine into crisp fluted relief with tactile fine grit
      const rawH =
        flutesBroad * 0.22 +
        flutesSharp * 0.26 +
        flutesFine * 0.16 +
        shelfMacro * 0.14 +
        microChip * 0.08 +
        midGrit * 0.08 +
        fineSand * 0.06;
      const h = Math.min(1, Math.max(0, rawH));
      heights[y * size + x] = h;

      // Crisp incised flute shadowing along directional grooves
      const fluteGroove = smoothstep01(0.16, 0.66, flutesSharp * 0.72 + flutesFine * 0.28);
      const shelfShade = 0.85 + 0.15 * smoothstep01(0.24, 0.76, shelfMacro);
      const grooveShade = 0.76 + 0.24 * fluteGroove;

      // Sun-bleached pale ash-grey / off-white granite base
      const baseLum =
        148 +
        h * 64 +
        (midGrit - 0.5) * 28 +
        (fineSand - 0.5) * 32;

      let r = baseLum * 0.99 * shelfShade * grooveShade;
      let g = baseLum * 1.00 * shelfShade * grooveShade;
      let b = baseLum * 0.99 * shelfShade * grooveShade;

      // Soft cool slate-grey shading in recessed chipped shelves
      const slatePatch = smoothstep01(0.54, 0.78, 1.0 - shelfMacro);
      r = r + (r * 0.84 - r) * slatePatch * 0.60;
      g = g + (g * 0.88 - g) * slatePatch * 0.60;
      b = b + (b * 0.94 - b) * slatePatch * 0.60;

      // Distinct warm iron-oxide ochre mineral streaks & pockets along fluted crevices
      const rustStreak = anisoFbmPeriodic(warpU, warpV, 24, 6, 3, 3109);
      const rustCluster = fbmPeriodic(u, v, 9, 3, 3151);
      const rustMask = smoothstep01(0.58, 0.78, rustStreak * 0.56 + rustCluster * 0.44);
      r = r + (198 - r) * rustMask * 0.72;
      g = g + (142 - g) * rustMask * 0.72;
      b = b + (74 - b) * rustMask * 0.72;

      // Crisp irregular dark charcoal mineral & black lichen flecks (pure fBm + directional grain, zero cells)
      const darkPatch = fbmPeriodic(warpU, warpV, 11, 3, 3221);
      const darkStreak = anisoFbmPeriodic(warpU, warpV, 32, 9, 2, 3331);
      const darkSpeck = fbmPeriodic(u, v, 56, 2, 3391);
      const darkMask = smoothstep01(0.62, 0.74, darkPatch * 0.44 + darkStreak * 0.30 + darkSpeck * 0.26);
      r = r + (36 - r) * darkMask * 0.88;
      g = g + (37 - g) * darkMask * 0.88;
      b = b + (38 - b) * darkMask * 0.88;

      // Bright quartz/calcite highlights on crisp ridge edges
      const fleckMask = smoothstep01(0.75, 0.88, fbmPeriodic(u, v, 36, 2, 3449) * 0.55 + flutesSharp * 0.45);
      r = r + (236 - r) * fleckMask * 0.52;
      g = g + (236 - g) * fleckMask * 0.52;
      b = b + (232 - b) * fleckMask * 0.52;

      const o = (y * size + x) * 4;
      albedo[o] = clamp255(r);
      albedo[o + 1] = clamp255(g);
      albedo[o + 2] = clamp255(b);
      albedo[o + 3] = 255;
    }
  }

  return {
    albedo: createAlbedoTexture(albedo, size, maxAniso),
    normal: heightToNormalTexture(heights, size, 12.2, maxAniso),
  };
}

/**
 * 2) Sun-dappled Crysis tropical riverbank grass, mossy turf & warm woodland soil (512x512)
 */
function buildForestTextures(size: number, maxAniso: number) {
  const albedo = new Uint8Array(size * size * 4);
  const heights = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;

      const macro = fbmPeriodic(u, v, 4, 4, 1103);
      const mid = fbmPeriodic(u, v, 14, 4, 1217);
      const tuft = worleyPeriodic(u, v, 22, 1327);
      const blades = ridgedPeriodic(u, v, 36, 3, 1451);
      const fine = fbmPeriodic(u, v, 48, 3, 1567);

      const grassMask = Math.min(1, Math.max(0, (macro * 0.55 + mid * 0.45 - 0.24) * 2.2));
      const h =
        macro * 0.28 +
        mid * 0.26 +
        blades * 0.24 +
        (1.0 - Math.min(1, tuft.f1)) * 0.12 +
        fine * 0.1;
      heights[y * size + x] = h;

      // Warm sunlit sandy-brown tropical loam & dry twig litter (matching reference bank earth)
      const soilR = 96 + fine * 42 + tuft.cellId * 24;
      const soilG = 82 + fine * 34 + tuft.cellId * 18;
      const soilB = 54 + fine * 20;

      // Natural olive-sage & sunlit golden-green tropical wild grass (never neon cartoon green!)
      const dryGold = Math.max(0, (mid - 0.46) * 1.8);
      const grassR = 68 + blades * 44 + dryGold * 42 + fine * 18;
      const grassG = 98 + blades * 54 + dryGold * 26 + fine * 22;
      const grassB = 42 + blades * 22 + dryGold * 10 + fine * 10;

      const r = soilR + (grassR - soilR) * grassMask;
      const g = soilG + (grassG - soilG) * grassMask;
      const b = soilB + (grassB - soilB) * grassMask;

      const o = (y * size + x) * 4;
      albedo[o] = clamp255(r);
      albedo[o + 1] = clamp255(g);
      albedo[o + 2] = clamp255(b);
      albedo[o + 3] = 255;
    }
  }

  return {
    albedo: createAlbedoTexture(albedo, size, maxAniso),
    normal: heightToNormalTexture(heights, size, 4.6, maxAniso),
  };
}

/**
 * 3) Tactile rounded riverbed cobblestones & warm sunlit river sand (512x512)
 *    Clearly readable through crystal-clear shallow water and along sunlit sandy riverbanks.
 */
function buildGravelTextures(size: number, maxAniso: number) {
  const albedo = new Uint8Array(size * size * 4);
  const heights = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;

      // Warp slightly so cobbles look organically river-tumbled
      const wu = ((u + (fbmPeriodic(u, v, 6, 2, 2081) - 0.5) * 0.025) % 1 + 1) % 1;
      const wv = ((v + (fbmPeriodic(u, v, 6, 2, 2099) - 0.5) * 0.025) % 1 + 1) % 1;

      const bigCobble = worleyPeriodic(wu, wv, 9, 2111);
      const midCobble = worleyPeriodic(wu, wv, 18, 2237);
      const pebble = worleyPeriodic(wu, wv, 34, 2293);
      const sand = fbmPeriodic(u, v, 20, 4, 2357);

      // Distinct plump river stones with crisp rounded rims and sandy mortar gaps
      const dBig = Math.max(0, 1.0 - bigCobble.f1 * 1.48);
      const dMid = Math.max(0, 1.0 - midCobble.f1 * 1.56);
      const dPeb = Math.max(0, 1.0 - pebble.f1 * 1.62);

      const bigCap = dBig > 0 ? Math.pow(dBig, 0.56) * 0.88 : 0;
      const midCap = dMid > 0 ? Math.pow(dMid, 0.58) * 0.68 : 0;
      const pebCap = dPeb > 0 ? Math.pow(dPeb, 0.62) * 0.44 : 0;

      let stoneProfile = bigCap;
      let id = bigCobble.cellId;
      let edgeFactor = bigCobble.edge;
      if (midCap > stoneProfile) {
        stoneProfile = midCap;
        id = midCobble.cellId;
        edgeFactor = midCobble.edge;
      }
      if (pebCap > stoneProfile) {
        stoneProfile = pebCap;
        id = pebble.cellId;
        edgeFactor = pebble.edge;
      }

      const stoneMask = Math.min(1, Math.max(0, (stoneProfile - 0.18) * 2.8));
      const h = Math.min(1, stoneProfile * 0.82 + sand * 0.18);
      heights[y * size + x] = h;

      // Warm sunlit river sand in between stones (matching right-hand sandy beach of reference!)
      const sandR = 148 + sand * 44;
      const sandG = 132 + sand * 38;
      const sandB = 104 + sand * 28;

      // Multi-tone natural river cobbles: warm granite grey, river ochre, olive-moss stone, cool slate
      const tone = 104 + stoneProfile * 74 + (id - 0.5) * 58;
      const warmTint = (id - 0.45) * 32;
      const oliveBias = id > 0.25 && id < 0.48 ? 14 : 0;
      const rimAO = 0.62 + 0.38 * Math.min(1, edgeFactor * 4.5);

      const stoneR = (tone + warmTint - oliveBias * 0.4) * rimAO;
      const stoneG = (tone + warmTint * 0.5 + oliveBias * 0.5) * rimAO;
      const stoneB = (tone - warmTint * 0.55 - oliveBias * 0.6) * rimAO;

      // Slight dark contact ring right around cobble base
      const gapShade = 0.72 + 0.28 * Math.min(1, stoneProfile * 1.4 + (1 - stoneMask) * 0.5);
      const r = (sandR + (stoneR - sandR) * stoneMask) * gapShade;
      const g = (sandG + (stoneG - sandG) * stoneMask) * gapShade;
      const b = (sandB + (stoneB - sandB) * stoneMask) * gapShade;

      const o = (y * size + x) * 4;
      albedo[o] = clamp255(r);
      albedo[o + 1] = clamp255(g);
      albedo[o + 2] = clamp255(b);
      albedo[o + 3] = 255;
    }
  }

  return {
    albedo: createAlbedoTexture(albedo, size, maxAniso),
    normal: heightToNormalTexture(heights, size, 6.2, maxAniso),
  };
}

export function createTerrainTextureSet(maxAniso: number): TerrainTextureSet {
  const rock = buildRockTextures(512, maxAniso);
  const boulder = buildBoulderTextures(512, maxAniso);
  const forest = buildForestTextures(512, maxAniso);
  const gravel = buildGravelTextures(512, maxAniso);

  return {
    rockAlbedo: rock.albedo,
    rockNormal: rock.normal,
    boulderAlbedo: boulder.albedo,
    boulderNormal: boulder.normal,
    forestAlbedo: forest.albedo,
    forestNormal: forest.normal,
    gravelAlbedo: gravel.albedo,
    gravelNormal: gravel.normal,
    dispose: () => {
      rock.albedo.dispose();
      rock.normal.dispose();
      boulder.albedo.dispose();
      boulder.normal.dispose();
      forest.albedo.dispose();
      forest.normal.dispose();
      gravel.albedo.dispose();
      gravel.normal.dispose();
    },
  };
}
