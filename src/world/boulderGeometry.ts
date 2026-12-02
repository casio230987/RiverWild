/**
 * Sculpted procedural 3D granite boulders & riverbank rock outcrops for RIVERWILD:
 * - 3 distinct multi-faceted craggy rock geometries (river slab, bank monolith, shore cluster)
 *   built with planar tectonic cleavage cuts, angular ridges, and per-vertex crevice AO.
 * - Pure deterministic chunk boulder placement for both partially-submerged in-river boulders
 *   and clustered shoreline/cliff-foot outcrops (shared with worker & unit tests).
 */

import * as THREE from 'three';
import { CHUNK_SIZE, hash2i, mulberry32, sampleTerrain, sampleTerrainNormal } from './math';

export interface BoulderGeometrySet {
  variants: [THREE.BufferGeometry, THREE.BufferGeometry, THREE.BufferGeometry];
  dispose: () => void;
}

export interface BoulderVariantData {
  /** Packed stride-10 floats: [lx, y, lz, sx, sy, sz, rotY, tiltX, tiltZ, waterLevel] */
  transforms: Float32Array;
  count: number;
}

export interface ChunkBoulderData {
  riverSlab: BoulderVariantData;
  bankMonolith: BoulderVariantData;
  lowCluster: BoulderVariantData;
}

function fract(x: number): number {
  return x - Math.floor(x);
}

function hash3(x: number, y: number, z: number, seed: number): number {
  const h = Math.sin(x * 127.1 + y * 311.7 + z * 74.7 + seed * 19.19) * 43758.5453123;
  return fract(h);
}

function valueNoise3D(x: number, y: number, z: number, seed: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fy = y - iy;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const uz = fz * fz * (3 - 2 * fz);

  const n000 = hash3(ix, iy, iz, seed);
  const n100 = hash3(ix + 1, iy, iz, seed);
  const n010 = hash3(ix, iy + 1, iz, seed);
  const n110 = hash3(ix + 1, iy + 1, iz, seed);
  const n001 = hash3(ix, iy, iz + 1, seed);
  const n101 = hash3(ix + 1, iy, iz + 1, seed);
  const n011 = hash3(ix, iy + 1, iz + 1, seed);
  const n111 = hash3(ix + 1, iy + 1, iz + 1, seed);

  const nx00 = n000 + (n100 - n000) * ux;
  const nx10 = n010 + (n110 - n010) * ux;
  const nx01 = n001 + (n101 - n001) * ux;
  const nx11 = n011 + (n111 - n011) * ux;
  const nxy0 = nx00 + (nx10 - nx00) * uy;
  const nxy1 = nx01 + (nx11 - nx01) * uy;
  return nxy0 + (nxy1 - nxy0) * uz;
}

function ridged3D(x: number, y: number, z: number, seed: number, octaves = 3): number {
  let sum = 0;
  let amp = 0.55;
  let freq = 1.0;
  let norm = 0;
  for (let i = 0; i < octaves; i++) {
    const n = 1.0 - Math.abs(valueNoise3D(x * freq, y * freq, z * freq, seed + i * 31) * 2.0 - 1.0);
    sum += n * n * amp;
    norm += amp;
    freq *= 2.08;
    amp *= 0.48;
  }
  return sum / norm;
}

interface BoulderSculptSpec {
  seed: number;
  detail: number;
  scaleX: number;
  scaleY: number;
  scaleZ: number;
  topFlatten: number;
  overhangBias: number;
  cleavagePlanes: Array<[number, number, number, number]>; // unit normal xyz + cut offset
}

/**
 * Sculpt a single craggy, angular granite boulder by cutting planar cleavage faces,
 * flattening weathered river/monolith tops, and adding ridged rocky micro-relief.
 * Pivot sits at y = 0 near the base-lower-third so boulders anchor firmly into terrain/riverbed.
 */
function buildSingleRockMesh(spec: BoulderSculptSpec): THREE.BufferGeometry {
  const base = new THREE.IcosahedronGeometry(1.0, spec.detail);
  const posAttr = base.getAttribute('position');
  const count = posAttr.count;
  const cavities = new Float32Array(count);

  const v = new THREE.Vector3();
  for (let i = 0; i < count; i++) {
    v.fromBufferAttribute(posAttr, i);
    const dir = v.clone().normalize();

    // 1) Planar granite cleavage cuts create crisp, flat fractured faces (not bubbly spheres!)
    let r = 1.0;
    for (let p = 0; p < spec.cleavagePlanes.length; p++) {
      const [px, py, pz, cut] = spec.cleavagePlanes[p];
      const d = dir.x * px + dir.y * py + dir.z * pz;
      if (d > cut) {
        const excess = d - cut;
        r -= excess * 0.52;
      }
    }

    // 2) Broad angular rock blockiness + sharp ridged cracks
    const macro = valueNoise3D(dir.x * 1.65, dir.y * 1.65, dir.z * 1.65, spec.seed) - 0.5;
    const ridge = ridged3D(dir.x * 2.45, dir.y * 2.45, dir.z * 2.45, spec.seed + 71, 3);
    const fine = valueNoise3D(dir.x * 5.2, dir.y * 5.2, dir.z * 5.2, spec.seed + 193) - 0.5;

    const groove = Math.max(0, 0.52 - ridge);
    r += macro * 0.24 + (ridge - 0.5) * 0.22 + fine * 0.065;
    r = Math.max(0.55, r);

    let x = dir.x * r * spec.scaleX;
    let y = dir.y * r * spec.scaleY;
    let z = dir.z * r * spec.scaleZ;

    // 3) Flat-weathered sunlit top crown & slight brow overhang (iconic river/bank boulder silhouette)
    if (y > spec.scaleY * (1.0 - spec.topFlatten)) {
      const cap = spec.scaleY * (1.0 - spec.topFlatten);
      y = cap + (y - cap) * 0.26;
    }
    if (spec.overhangBias > 0 && y < 0.0) {
      const undercut = Math.min(1.0, Math.abs(y) / spec.scaleY);
      x *= 1.0 - undercut * spec.overhangBias * 0.22;
      z *= 1.0 - undercut * spec.overhangBias * 0.22;
    }

    // Broaden grounded skirt at base so rocks embed naturally without thin undersides
    if (y < -spec.scaleY * 0.25) {
      x *= 1.08;
      z *= 1.08;
    }

    // Shift slightly upward so y=0 sits ~32% up from bottom (deep secure ground anchor)
    y += spec.scaleY * 0.36;

    posAttr.setXYZ(i, x, y, z);

    // Crevice AO: dark under overhangs & inside sharp cleavage grooves, bright on sunlit top
    const topAO = Math.min(1.06, Math.max(0.42, 0.64 + dir.y * 0.34));
    cavities[i] = Math.min(1.08, Math.max(0.32, topAO - groove * 0.62));
  }

  base.computeVertexNormals();
  base.setAttribute('aCavity', new THREE.BufferAttribute(cavities, 1));
  base.computeBoundingSphere();
  return base;
}

function mergeRockGeometries(parts: Array<{ geo: THREE.BufferGeometry; offset: [number, number, number]; scale: [number, number, number]; rotY: number }>): THREE.BufferGeometry {
  const positions: number[] = [];
  const normals: number[] = [];
  const cavities: number[] = [];
  const indices: number[] = [];

  const mat = new THREE.Matrix4();
  const quat = new THREE.Quaternion();
  const euler = new THREE.Euler();
  const pos = new THREE.Vector3();
  const scl = new THREE.Vector3();
  const v = new THREE.Vector3();
  const n = new THREE.Vector3();

  for (const part of parts) {
    const pAttr = part.geo.getAttribute('position');
    const nAttr = part.geo.getAttribute('normal');
    const cAttr = part.geo.getAttribute('aCavity');
    const idxAttr = part.geo.getIndex();

    euler.set(0, part.rotY, 0, 'YXZ');
    quat.setFromEuler(euler);
    pos.set(part.offset[0], part.offset[1], part.offset[2]);
    scl.set(part.scale[0], part.scale[1], part.scale[2]);
    mat.compose(pos, quat, scl);
    const nMat = new THREE.Matrix3().getNormalMatrix(mat);
    const baseVert = positions.length / 3;

    for (let i = 0; i < pAttr.count; i++) {
      v.fromBufferAttribute(pAttr, i).applyMatrix4(mat);
      n.fromBufferAttribute(nAttr, i).applyMatrix3(nMat).normalize();
      positions.push(v.x, v.y, v.z);
      normals.push(n.x, n.y, n.z);
      cavities.push(cAttr ? cAttr.getX(i) : 0.8);
    }

    if (idxAttr) {
      for (let i = 0; i < idxAttr.count; i++) {
        indices.push(baseVert + idxAttr.getX(i));
      }
    } else {
      for (let i = 0; i < pAttr.count; i++) {
        indices.push(baseVert + i);
      }
    }
    part.geo.dispose();
  }

  const out = new THREE.BufferGeometry();
  out.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  out.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  out.setAttribute('aCavity', new THREE.Float32BufferAttribute(cavities, 1));
  out.setIndex(indices);
  out.computeBoundingSphere();
  return out;
}

/**
 * Create the 3 shared procedural craggy granite boulder geometries.
 */
export function createBoulderGeometrySet(): BoulderGeometrySet {
  // Variant 0: Broad flat-topped angular river slab boulder (hero foreground water rock)
  const riverSlab = buildSingleRockMesh({
    seed: 17,
    detail: 3,
    scaleX: 1.48,
    scaleY: 0.78,
    scaleZ: 1.18,
    topFlatten: 0.44,
    overhangBias: 0.15,
    cleavagePlanes: [
      [0.72, 0.42, 0.55, 0.66],
      [-0.76, 0.34, 0.55, 0.64],
      [0.25, 0.38, -0.89, 0.62],
      [-0.32, 0.25, 0.91, 0.66],
      [0.18, 0.95, -0.24, 0.60],
    ],
  });

  // Variant 1: Tall chunky weathered bank monolith with overhanging brow & vertical granite fissures
  const bankMonolith = buildSingleRockMesh({
    seed: 43,
    detail: 3,
    scaleX: 1.24,
    scaleY: 1.26,
    scaleZ: 1.06,
    topFlatten: 0.36,
    overhangBias: 0.58,
    cleavagePlanes: [
      [0.84, 0.18, 0.51, 0.62],
      [-0.82, 0.22, -0.52, 0.60],
      [0.12, 0.96, 0.24, 0.68],
      [-0.22, 0.35, 0.91, 0.58],
      [0.44, -0.18, -0.88, 0.60],
    ],
  });

  // Variant 2: Composite 2-rock weathered shore cluster (main angular slab + nestled companion stone)
  const mainStone = buildSingleRockMesh({
    seed: 89,
    detail: 2,
    scaleX: 1.32,
    scaleY: 0.74,
    scaleZ: 1.05,
    topFlatten: 0.40,
    overhangBias: 0.2,
    cleavagePlanes: [
      [0.78, 0.45, 0.43, 0.65],
      [-0.70, 0.40, -0.59, 0.64],
      [0.05, 0.96, -0.27, 0.62],
    ],
  });
  const sideStone = buildSingleRockMesh({
    seed: 131,
    detail: 2,
    scaleX: 0.95,
    scaleY: 0.62,
    scaleZ: 0.88,
    topFlatten: 0.35,
    overhangBias: 0.1,
    cleavagePlanes: [
      [-0.75, 0.42, 0.51, 0.64],
      [0.65, 0.52, -0.55, 0.66],
    ],
  });
  const lowCluster = mergeRockGeometries([
    { geo: mainStone, offset: [-0.36, 0.0, -0.15], scale: [1.0, 1.0, 1.0], rotY: 0.35 },
    { geo: sideStone, offset: [0.85, -0.06, 0.32], scale: [0.82, 0.78, 0.86], rotY: 1.85 },
  ]);

  return {
    variants: [riverSlab, bankMonolith, lowCluster],
    dispose: () => {
      riverSlab.dispose();
      bankMonolith.dispose();
      lowCluster.dispose();
    },
  };
}

/**
 * Pure deterministic chunk boulder placement for both in-river boulders & riverbank outcrops.
 * Returns packed stride-10 transforms per geometry variant:
 *   [lx, y, lz, sx, sy, sz, rotY, tiltX, tiltZ, waterLevel]
 */
export function buildChunkBoulders(
  cx: number,
  cz: number,
  originX: number,
  originZ: number,
  seedNum: number,
  lod: 0 | 1 | 2,
  densityScale: number,
): ChunkBoulderData {
  const slabList: number[] = [];
  const monoList: number[] = [];
  const clusterList: number[] = [];

  if (lod === 2) {
    return {
      riverSlab: { transforms: new Float32Array(0), count: 0 },
      bankMonolith: { transforms: new Float32Array(0), count: 0 },
      lowCluster: { transforms: new Float32Array(0), count: 0 },
    };
  }

  const pushBoulder = (
    variant: 0 | 1 | 2,
    lx: number,
    y: number,
    lz: number,
    sx: number,
    sy: number,
    sz: number,
    rotY: number,
    tiltX: number,
    tiltZ: number,
    waterLevel: number,
  ) => {
    const dst = variant === 0 ? slabList : variant === 1 ? monoList : clusterList;
    dst.push(lx, y, lz, sx, sy, sz, rotY, tiltX, tiltZ, waterLevel);
  };

  // Coarse spatial grid focused along the river channel & riparian corridor (11.5m cells)
  const cellSize = lod === 0 ? 11.5 : 18.0;
  const cells = Math.floor(CHUNK_SIZE / cellSize);
  const step = CHUNK_SIZE / cells;

  for (let gz = 0; gz < cells; gz++) {
    for (let gx = 0; gx < cells; gx++) {
      const absGx = cx * cells + gx;
      const absGz = cz * cells + gz;

      const jx = (hash2i(absGx, absGz, seedNum + 6101) - 0.5) * 0.82;
      const jz = (hash2i(absGx, absGz, seedNum + 6203) - 0.5) * 0.82;
      const lx = (gx + 0.5 + jx) * step;
      const lz = (gz + 0.5 + jz) * step;
      if (lx < 3 || lx > CHUNK_SIZE - 3 || lz < 3 || lz > CHUNK_SIZE - 3) continue;

      const wx = originX + lx;
      const wz = originZ + lz;
      const t = sampleTerrain(wx, wz, seedNum);

      // Only spawn boulders within river channel, shoreline, grassy banks, and cliff bases
      if (t.riverDist > t.riverHalfWidth + 46.0) continue;
      // Keep open grass-only lakeside clearings and narrow branching creeks clean of cluttering boulders
      if (t.clearingMask > 0.14 || t.cafeTerrace > 0.35) continue;
      if (t.riverDist > t.riverHalfWidth && t.anyWaterShoreProx < 1.15) continue;

      const rng = mulberry32(
        (Math.imul(absGx, 91815541) ^ Math.imul(absGz, 49157311) ^ (seedNum + 7717)) >>> 0,
      );

      const aboveWater = t.height - t.waterLevel;
      const normDist = t.riverDist / Math.max(1.0, t.riverHalfWidth);

      // ------------------------------------------------------------------
      // A) Partially-submerged IN-RIVER boulders (iconic shallow margins & shoals)
      //    Leaves central navigable core clear for clean water flow & fish schools
      // ------------------------------------------------------------------
      if (normDist >= 0.42 && normDist <= 0.99 && aboveWater < 0.35) {
        const riverProb = (normDist > 0.64 ? 0.40 : 0.22) * Math.max(0.75, Math.min(1.0, densityScale + 0.25));
        if (rng() > riverProb) continue;

        const baseScale = 1.65 + rng() * 2.15; // Chunky ~4m to 10m river slabs with bold waterline face
        const sx = baseScale * (0.92 + rng() * 0.36);
        const sy = baseScale * (0.86 + rng() * 0.44);
        const sz = baseScale * (0.88 + rng() * 0.34);

        // Seat rock so it protrudes 0.72m..2.15m above water while resting firmly into riverbed
        const desiredProtrude = 0.72 + rng() * 1.45;
        const boulderTopLocal = 0.78 * 0.96 * sy;
        const y = Math.max(t.height - 0.55, t.waterLevel + desiredProtrude - boulderTopLocal);

        const variant: 0 | 1 | 2 = rng() < 0.58 ? 0 : rng() < 0.85 ? 2 : 1;
        pushBoulder(
          variant,
          lx,
          y,
          lz,
          sx,
          sy,
          sz,
          rng() * Math.PI * 2,
          (rng() - 0.5) * 0.14,
          (rng() - 0.5) * 0.14,
          t.waterLevel,
        );
        continue;
      }

      // ------------------------------------------------------------------
      // B) Shoreline & grassy bank granite outcrops (clustered 1-2 rock formations)
      // ------------------------------------------------------------------
      if (aboveWater >= -0.15 && aboveWater <= 22.0) {
        const [, ny] = sampleTerrainNormal(wx, wz, seedNum, 2.5);
        const shoreBand = t.riverDist < t.riverHalfWidth + 16.0;
        const cliffFoot = ny < 0.80 && aboveWater > 3.0;
        const bankProb = (shoreBand ? 0.42 : cliffFoot ? 0.30 : 0.16) * Math.max(0.75, Math.min(1.0, densityScale + 0.22));
        if (rng() > bankProb) continue;

        const isMonolith = (shoreBand && rng() < 0.45) || cliffFoot;
        const variant: 0 | 1 | 2 = isMonolith ? 1 : rng() < 0.5 ? 0 : 2;
        const baseScale = isMonolith ? 2.0 + rng() * 2.2 : 1.45 + rng() * 1.85;
        const sx = baseScale * (0.90 + rng() * 0.34);
        const sy = baseScale * (isMonolith ? 0.92 + rng() * 0.44 : 0.76 + rng() * 0.38);
        const sz = baseScale * (0.88 + rng() * 0.34);

        // Embed firmly deep into bank slope so downhill edge never floats
        const slopeEmbed = (1.0 - ny) * baseScale * 1.65;
        const y = t.height - 0.58 - slopeEmbed;

        pushBoulder(
          variant,
          lx,
          y,
          lz,
          sx,
          sy,
          sz,
          rng() * Math.PI * 2,
          (rng() - 0.5) * 0.18,
          (rng() - 0.5) * 0.18,
          t.waterLevel,
        );

        // 55% chance to spawn a companion side boulder nestled right beside the main outcrop
        if (lod === 0 && rng() < 0.55) {
          const ang = rng() * Math.PI * 2;
          const dist = baseScale * (1.30 + rng() * 0.70);
          const clx = lx + Math.cos(ang) * dist;
          const clz = lz + Math.sin(ang) * dist;
          if (clx > 2 && clx < CHUNK_SIZE - 2 && clz > 2 && clz < CHUNK_SIZE - 2) {
            const ct = sampleTerrain(originX + clx, originZ + clz, seedNum);
            if (ct.clearingMask > 0.14) continue;
            const cScale = baseScale * (0.56 + rng() * 0.34);
            pushBoulder(
              rng() < 0.5 ? 0 : 2,
              clx,
              ct.height - 0.48 - (1.0 - ny) * cScale * 1.35,
              clz,
              cScale * (0.95 + rng() * 0.25),
              cScale * (0.72 + rng() * 0.34),
              cScale * (0.9 + rng() * 0.25),
              rng() * Math.PI * 2,
              (rng() - 0.5) * 0.22,
              (rng() - 0.5) * 0.22,
              ct.waterLevel,
            );
          }
        }
      }
    }
  }

  return {
    riverSlab: { transforms: new Float32Array(slabList), count: slabList.length / 10 },
    bankMonolith: { transforms: new Float32Array(monoList), count: monoList.length / 10 },
    lowCluster: { transforms: new Float32Array(clusterList), count: clusterList.length / 10 },
  };
}
