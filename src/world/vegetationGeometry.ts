/**
 * High-craft procedural botanical vegetation geometry & textures for RIVERWILD:
 * - 1024x1024 alpha-tested botanical foliage atlas (fine compound rainforest twigs,
 *   36-pair pinnate palm fronds, feathered tropical ferns, riverbank reed clusters)
 * - 256x256 tileable dark furrowed mossy tropical bark texture
 * - Multi-part composite 3D models with buttressed trunks, forked primary/secondary boughs,
 *   curved domed sprig clusters, spherical crown-blended normals, and per-vertex crown AO.
 */

import * as THREE from 'three';

export interface VegetationGeometrySet {
  broadleaf: [THREE.BufferGeometry, THREE.BufferGeometry, THREE.BufferGeometry];
  palm: [THREE.BufferGeometry, THREE.BufferGeometry];
  shrub: [THREE.BufferGeometry, THREE.BufferGeometry];
  grass: THREE.BufferGeometry;
  foliageAtlas: THREE.CanvasTexture;
  barkTexture: THREE.CanvasTexture;
  dispose: () => void;
}

interface RawPart {
  positions: number[];
  normals: number[];
  uvs: number[];
  partFlags: number[]; // 0 = bark, 1 = broadleaf/shrub/grass, 2 = palm frond
  windWeights: number[];
  crownAOs: number[];
  indices: number[];
}

function createEmptyPart(): RawPart {
  return {
    positions: [],
    normals: [],
    uvs: [],
    partFlags: [],
    windWeights: [],
    crownAOs: [],
    indices: [],
  };
}

function appendGeometry(
  dst: RawPart,
  geo: THREE.BufferGeometry,
  matrix: THREE.Matrix4,
  partFlag: number,
  uvOffset: [number, number],
  uvScale: [number, number],
  windBase: number,
  windHeightScale: number,
  crownCenter?: THREE.Vector3,
  crownRadius = 6.0,
  sphericalNormalBlend = 0.0,
) {
  const posAttr = geo.getAttribute('position');
  const normAttr = geo.getAttribute('normal');
  const uvAttr = geo.getAttribute('uv');
  const indexAttr = geo.getIndex();

  const normalMat = new THREE.Matrix3().getNormalMatrix(matrix);
  const v = new THREE.Vector3();
  const n = new THREE.Vector3();
  const radial = new THREE.Vector3();
  const baseVertex = dst.positions.length / 3;

  for (let i = 0; i < posAttr.count; i++) {
    v.fromBufferAttribute(posAttr, i).applyMatrix4(matrix);
    n.fromBufferAttribute(normAttr, i).applyMatrix3(normalMat).normalize();

    let ao = 0.85;
    if (crownCenter) {
      radial.subVectors(v, crownCenter);
      const dist = radial.length();
      const t = Math.min(1.2, dist / Math.max(0.5, crownRadius));
      // Deep shadow interior near branch core, bright sunlit outer canopy shell
      const heightBoost = Math.min(0.28, Math.max(-0.22, (v.y - crownCenter.y) / crownRadius * 0.32));
      ao = Math.min(1.18, Math.max(0.32, 0.42 + t * 0.56 + heightBoost));
      if (sphericalNormalBlend > 0.0 && dist > 0.01) {
        radial.divideScalar(dist);
        n.lerp(radial, sphericalNormalBlend).normalize();
      }
    } else if (partFlag === 0) {
      // Bark AO: darker near roots and high under the canopy overhang
      ao = Math.min(1.0, Math.max(0.45, 0.55 + Math.min(1, v.y / 6.0) * 0.42));
    } else {
      // Shrub/grass AO: dark grounded base, sunlit tips
      ao = Math.min(1.12, Math.max(0.36, 0.38 + Math.min(1, v.y / 2.2) * 0.72));
    }

    const u = uvAttr ? uvAttr.getX(i) * uvScale[0] + uvOffset[0] : uvOffset[0];
    const vv = uvAttr ? uvAttr.getY(i) * uvScale[1] + uvOffset[1] : uvOffset[1];

    dst.positions.push(v.x, v.y, v.z);
    dst.normals.push(n.x, n.y, n.z);
    dst.uvs.push(u, vv);
    dst.partFlags.push(partFlag);
    dst.windWeights.push(Math.max(0, Math.min(1.6, windBase + Math.max(0, v.y) * windHeightScale)));
    dst.crownAOs.push(ao);
  }

  if (indexAttr) {
    for (let i = 0; i < indexAttr.count; i++) {
      dst.indices.push(baseVertex + indexAttr.getX(i));
    }
  } else {
    for (let i = 0; i < posAttr.count; i++) {
      dst.indices.push(baseVertex + i);
    }
  }
}

function finalizePart(part: RawPart): THREE.BufferGeometry {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(part.positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(part.normals, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(part.uvs, 2));
  geo.setAttribute('aPartFlag', new THREE.Float32BufferAttribute(part.partFlags, 1));
  geo.setAttribute('aWind', new THREE.Float32BufferAttribute(part.windWeights, 1));
  geo.setAttribute('aCrownAO', new THREE.Float32BufferAttribute(part.crownAOs, 1));
  geo.setIndex(part.indices);
  geo.computeBoundingSphere();
  return geo;
}

/**
 * Curved, gently twisted frond geometry for realistic arching palm & fern silhouettes.
 */
function createArchedCard(
  width: number,
  length: number,
  segsX: number,
  segsY: number,
  archDrop: number,
  cupAmount = 0.22,
  twistRad = 0.0,
): THREE.BufferGeometry {
  const geo = new THREE.PlaneGeometry(width, length, segsX, segsY);
  const pos = geo.getAttribute('position');
  for (let i = 0; i < pos.count; i++) {
    const x0 = pos.getX(i);
    const y0 = pos.getY(i) + length * 0.5; // Pivot at base (0..length)
    const t = Math.min(1.0, Math.max(0.0, y0 / length));
    const nx = x0 / (width * 0.5);

    const z = y0 * (1.0 - t * 0.08);
    // Natural V-trough cross section of pinnate palm leaflets + drooping parabolic arch
    const dropY = Math.sin(t * Math.PI * 0.65) * archDrop * 0.42 - Math.pow(t, 1.85) * archDrop;
    const vCup = -Math.abs(nx) * cupAmount * width * (0.25 + 0.75 * t);

    const ang = twistRad * t;
    const cosA = Math.cos(ang);
    const sinA = Math.sin(ang);
    const x = x0 * cosA - vCup * sinA;
    const y = dropY + x0 * sinA + vCup * cosA;
    pos.setXYZ(i, x, y, z);
  }
  geo.computeVertexNormals();
  return geo;
}

/**
 * Organic 3D domed leaf-cluster cap (replaces flat billboard planes for realistic volumetric tree crowns).
 */
function createLeafClusterDome(width: number, height: number, domeDepth: number): THREE.BufferGeometry {
  const geo = new THREE.PlaneGeometry(width, height, 3, 3);
  const pos = geo.getAttribute('position');
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const nx = x / (width * 0.5);
    const ny = y / (height * 0.5);
    const r2 = nx * nx + ny * ny;
    // Bulge outward at center, curl back organically at edges with subtle organic ripple
    const ripple = Math.sin(nx * 2.4 + ny * 1.9) * 0.16;
    pos.setZ(i, (1.0 - r2 * 0.75) * domeDepth + ripple);
  }
  geo.computeVertexNormals();
  return geo;
}

/**
 * Tapered curved trunk with fluted rainforest buttress roots near base.
 */
function createButtressedTrunk(
  points: THREE.Vector3[],
  baseRadius: number,
  topRadius: number,
  radialSegs: number,
  heightSegs: number,
  buttressFins: number,
): THREE.BufferGeometry {
  const curve = new THREE.CatmullRomCurve3(points);
  const frames = curve.computeFrenetFrames(heightSegs, false);

  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  const p = new THREE.Vector3();
  const v = new THREE.Vector3();
  const n = new THREE.Vector3();

  for (let i = 0; i <= heightSegs; i++) {
    const t = Math.min(1.0, Math.max(0.0, i / heightSegs));
    curve.getPointAt(t, p);
    const rootFlare = Math.pow(Math.max(0.0, 1 - t), 3.6);
    const baseR = THREE.MathUtils.lerp(baseRadius, topRadius, Math.pow(t, 0.85));
    const N = frames.normals[i];
    const B = frames.binormals[i];

    for (let j = 0; j <= radialSegs; j++) {
      const u = j / radialSegs;
      const theta = u * Math.PI * 2;
      const sin = Math.sin(theta);
      const cos = Math.cos(theta);

      // Fluted rainforest buttress fins gripping the soil
      const finWave =
        buttressFins > 0
          ? Math.pow(Math.max(0, Math.cos(theta * buttressFins + t * 0.8)), 2.2) * 0.78
          : 0.0;
      const radius = baseR * (1.0 + rootFlare * (0.38 + finWave));

      n.set(
        cos * N.x + sin * B.x,
        cos * N.y + sin * B.y,
        cos * N.z + sin * B.z,
      ).normalize();
      v.copy(p).addScaledVector(n, radius);
      positions.push(v.x, v.y, v.z);
      normals.push(n.x, n.y, n.z);
      uvs.push(u * 2.0, t * 4.5);
    }
  }

  const ringStride = radialSegs + 1;
  for (let i = 0; i < heightSegs; i++) {
    for (let j = 0; j < radialSegs; j++) {
      const a = i * ringStride + j;
      const b = a + ringStride;
      const c = b + 1;
      const d = a + 1;
      indices.push(a, b, d, b, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  return geo;
}

/** Deterministic PRNG strictly for canvas botanical art synthesis */
function makeArtRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Tileable 256x256 dark furrowed mossy rainforest bark texture.
 */
function createBarkTexture(maxAnisotropy: number): THREE.CanvasTexture {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const rng = makeArtRng(90210);

  // Dark damp tropical umber-charcoal base
  ctx.fillStyle = '#2d241b';
  ctx.fillRect(0, 0, size, size);

  // Vertical bark furrows and fissured plates
  for (let i = 0; i < 140; i++) {
    const x = rng() * size;
    const w = 2 + rng() * 7;
    const dark = rng() > 0.45;
    ctx.fillStyle = dark
      ? `rgba(22, 17, 12, ${0.35 + rng() * 0.45})`
      : `rgba(88, 72, 54, ${0.22 + rng() * 0.35})`;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    for (let y = 0; y <= size; y += 32) {
      ctx.lineTo(x + Math.sin(y * 0.05 + i) * 3.5, y);
    }
    ctx.lineTo(x + w, size);
    ctx.lineTo(x + w, 0);
    ctx.closePath();
    ctx.fill();
  }

  // Subtle horizontal palm-style scar rings & lichen flecks
  for (let i = 0; i < 42; i++) {
    const y = rng() * size;
    ctx.strokeStyle = `rgba(18, 14, 10, ${0.18 + rng() * 0.25})`;
    ctx.lineWidth = 1 + rng() * 2;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(size, y + (rng() - 0.5) * 4);
    ctx.stroke();
  }

  // Tropical lichen & damp moss streaks
  for (let i = 0; i < 45; i++) {
    const x = rng() * size;
    const y = rng() * size;
    const rx = 5 + rng() * 14;
    const ry = 8 + rng() * 22;
    ctx.fillStyle = `rgba(48, 74, 34, ${0.16 + rng() * 0.24})`;
    ctx.beginPath();
    ctx.ellipse(x, y, rx, ry, (rng() - 0.5) * 0.4, 0, Math.PI * 2);
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.anisotropy = Math.min(8, maxAnisotropy);
  tex.needsUpdate = true;
  return tex;
}

/**
 * High-resolution 1024x1024 4-quadrant botanical foliage atlas:
 * - Bottom-left  (UV u: 0..0.5, v: 0..0.5): Compound tropical rainforest branchlet with 95+ fine pointed leaves
 * - Bottom-right (UV u: 0.5..1, v: 0..0.5): Sharp 36-pair pinnate coconut palm frond with airy leaflet gaps
 * - Top-left     (UV u: 0..0.5, v: 0.5..1): Feathered jungle sword-fern frond
 * - Top-right    (UV u: 0.5..1, v: 0.5..1): Wild riverbank reeds & tropical sedge blades
 */
function createFoliageAtlasTexture(maxAnisotropy: number): THREE.CanvasTexture {
  const size = 1024;
  const half = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  ctx.clearRect(0, 0, size, size);

  const drawPointedLeaf = (
    cx: number,
    cy: number,
    angle: number,
    len: number,
    wid: number,
    rBase: number,
    gBase: number,
    bBase: number,
  ) => {
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(angle);

    const grad = ctx.createLinearGradient(0, 0, 0, -len);
    grad.addColorStop(0, `rgb(${Math.round(rBase * 0.64)}, ${Math.round(gBase * 0.68)}, ${Math.round(bBase * 0.62)})`);
    grad.addColorStop(0.55, `rgb(${Math.round(rBase)}, ${Math.round(gBase)}, ${Math.round(bBase)})`);
    grad.addColorStop(1, `rgb(${Math.round(Math.min(255, rBase * 1.16))}, ${Math.round(Math.min(255, gBase * 1.18))}, ${Math.round(Math.min(255, bBase * 1.06))})`);

    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.bezierCurveTo(wid * 0.95, -len * 0.28, wid * 0.72, -len * 0.72, 0, -len);
    ctx.bezierCurveTo(-wid * 0.72, -len * 0.72, -wid * 0.95, -len * 0.28, 0, 0);
    ctx.closePath();
    ctx.fill();

    // Fine glossy center midrib
    ctx.strokeStyle = `rgba(${Math.round(Math.min(255, rBase * 1.24))}, ${Math.round(Math.min(255, gBase * 1.26))}, ${Math.round(Math.min(255, bBase * 1.10))}, 0.40)`;
    ctx.lineWidth = Math.max(1, wid * 0.08);
    ctx.beginPath();
    ctx.moveTo(0, -len * 0.08);
    ctx.lineTo(0, -len * 0.88);
    ctx.stroke();

    ctx.restore();
  };

  // =========================================================================
  // 1) Broadleaf Rainforest Sprig (UV u: 0..0.5, v: 0..0.5 -> Canvas x: 0..512, y: 512..1024)
  // =========================================================================
  {
    const rng = makeArtRng(4207);
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, half, half, half);
    ctx.clip();

    // Branching dark woody twigs radiating from center-bottom
    const ox = 256;
    const oy = 975;
    const twigTips: Array<[number, number, number]> = [];

    const drawTwig = (x0: number, y0: number, ang: number, len: number, width: number, depth: number) => {
      const x1 = x0 + Math.sin(ang) * len;
      const y1 = y0 - Math.cos(ang) * len;
      ctx.strokeStyle = depth === 0 ? '#2b2016' : '#3a2c1d';
      ctx.lineWidth = width;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.stroke();

      // Record leaf anchor nodes along twig
      const steps = depth === 0 ? 3 : 4;
      for (let s = 1; s <= steps; s++) {
        const frac = s / steps;
        twigTips.push([
          x0 + (x1 - x0) * frac,
          y0 + (y1 - y0) * frac,
          ang + (s % 2 === 0 ? 1 : -1) * (0.45 + rng() * 0.4),
        ]);
      }

      if (depth < 2) {
        const subCount = depth === 0 ? 4 : 2;
        for (let k = 0; k < subCount; k++) {
          const frac = 0.35 + (k / Math.max(1, subCount - 1)) * 0.62;
          const sx = x0 + (x1 - x0) * frac;
          const sy = y0 + (y1 - y0) * frac;
          const side = k % 2 === 0 ? -1 : 1;
          const spread = (0.48 + rng() * 0.45) * side;
          drawTwig(sx, sy, ang + spread, len * (0.56 + rng() * 0.16), width * 0.62, depth + 1);
        }
      }
    };

    drawTwig(ox, oy, 0.0, 265, 7.5, 0);
    drawTwig(ox, oy - 35, -0.68, 210, 5.5, 1);
    drawTwig(ox, oy - 35, 0.68, 210, 5.5, 1);

    // Layer 1: Deep shadowed back foliage (natural deep warm forest leaf green)
    for (let i = 0; i < twigTips.length; i++) {
      const [lx, ly, ang] = twigTips[i];
      for (let j = 0; j < 2; j++) {
        const a = ang + (rng() - 0.5) * 1.25;
        const len = 34 + rng() * 28;
        const wid = 9 + rng() * 7;
        drawPointedLeaf(
          lx + (rng() - 0.5) * 32,
          ly + (rng() - 0.5) * 32,
          a,
          len,
          wid,
          28 + rng() * 14,
          52 + rng() * 18,
          14 + rng() * 8,
        );
      }
    }

    // Layer 2: Natural chlorophyll leaf-green compound leaflets (R/G ~ 0.64, B/G ~ 0.25 matching reference foliage)
    for (let i = 0; i < twigTips.length; i++) {
      const [lx, ly, ang] = twigTips[i];
      const distFromCenter = Math.hypot(lx - 256, ly - 760) / 235;
      const sunBoost = Math.min(1, Math.max(0, distFromCenter * 0.78 + (900 - ly) / 430));

      for (let j = 0; j < 3; j++) {
        const a = ang + (rng() - 0.5) * 1.5;
        const len = 24 + rng() * 26;
        const wid = 7 + rng() * 6.5;
        const r = 50 + sunBoost * 52 + rng() * 16;
        const g = 84 + sunBoost * 70 + rng() * 20;
        const b = 20 + sunBoost * 18 + rng() * 10;
        drawPointedLeaf(
          lx + (rng() - 0.5) * 36,
          ly + (rng() - 0.5) * 36,
          a,
          len,
          wid,
          r,
          g,
          b,
        );
      }
    }
    ctx.restore();
  }

  // =========================================================================
  // 2) Crisp 36-Pair Pinnate Palm Frond (UV u: 0.5..1, v: 0..0.5 -> Canvas x: 512..1024, y: 512..1024)
  // =========================================================================
  {
    const rng = makeArtRng(7331);
    ctx.save();
    ctx.beginPath();
    ctx.rect(half, half, half, half);
    ctx.clip();

    const cx = half + 256;
    // Tapered central natural palm rachis rib
    const ribGrad = ctx.createLinearGradient(cx, 1020, cx, 524);
    ribGrad.addColorStop(0, '#3d631e');
    ribGrad.addColorStop(0.5, '#558429');
    ribGrad.addColorStop(1, '#6fa436');
    ctx.strokeStyle = ribGrad;
    ctx.lineWidth = 7;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(cx, 1020);
    ctx.quadraticCurveTo(cx + 4, 770, cx, 526);
    ctx.stroke();

    // 36 pairs of slender, sharply separated arched palm leaflets with air gaps
    const pairs = 36;
    for (let i = 0; i < pairs; i++) {
      const t = i / (pairs - 1);
      const sy = 1002 - t * 462;
      const env = Math.sin(Math.pow(t, 0.72) * Math.PI * 0.94 + 0.08);
      const len = 36 + env * 198 + (rng() - 0.5) * 18;
      const wid = 6.2 + (1 - t) * 2.8;

      for (const side of [-1, 1]) {
        ctx.save();
        ctx.translate(cx, sy);
        const angle = side * (1.28 - t * 0.58 + (rng() - 0.5) * 0.08);
        ctx.rotate(angle);

        const g = ctx.createLinearGradient(0, 0, 0, -len);
        const shade = 0.86 + rng() * 0.24;
        g.addColorStop(0, `rgb(${Math.round(38 * shade)}, ${Math.round(70 * shade)}, ${Math.round(18 * shade)})`);
        g.addColorStop(0.55, `rgb(${Math.round(64 * shade)}, ${Math.round(108 * shade)}, ${Math.round(26 * shade)})`);
        g.addColorStop(1, `rgb(${Math.round(98 * shade)}, ${Math.round(152 * shade)}, ${Math.round(38 * shade)})`);

        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.moveTo(0, 0);
        // Graceful droop bend near tip of each slender leaflet
        const tipCurve = side * len * 0.14;
        ctx.quadraticCurveTo(side * wid * 1.15, -len * 0.42, tipCurve, -len);
        ctx.quadraticCurveTo(-side * wid * 0.55, -len * 0.46, 0, 0);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }
    }
    ctx.restore();
  }

  // =========================================================================
  // 3) Giant Feathered Tropical Sword-Fern (UV u: 0..0.5, v: 0.5..1 -> Canvas x: 0..512, y: 0..512)
  // =========================================================================
  {
    const rng = makeArtRng(8842);
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, half, half);
    ctx.clip();

    ctx.strokeStyle = '#264616';
    ctx.lineWidth = 6;
    ctx.beginPath();
    ctx.moveTo(256, 506);
    ctx.lineTo(256, 22);
    ctx.stroke();

    const pairs = 26;
    for (let i = 0; i < pairs; i++) {
      const t = i / (pairs - 1);
      const sy = 482 - t * 442;
      const env = Math.sin(t * Math.PI * 0.9 + 0.12);
      const len = 28 + env * 188;
      const w = 10 + env * 7;

      for (const side of [-1, 1]) {
        ctx.save();
        ctx.translate(256, sy);
        ctx.rotate(side * (1.22 - t * 0.45 + (rng() - 0.5) * 0.06));
        const g = ctx.createLinearGradient(0, 0, 0, -len);
        g.addColorStop(0, '#244214');
        g.addColorStop(0.6, '#427422');
        g.addColorStop(1, '#639c32');
        ctx.fillStyle = g;

        ctx.beginPath();
        ctx.moveTo(0, 0);
        ctx.bezierCurveTo(side * w, -len * 0.25, side * w * 0.8, -len * 0.75, 0, -len);
        ctx.bezierCurveTo(-side * w * 0.65, -len * 0.72, -side * w * 0.75, -len * 0.28, 0, 0);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }
    }
    ctx.restore();
  }

  // =========================================================================
  // 4) Natural Chlorophyll Green Riverbank Grass & Meadow Blades (UV u: 0.5..1, v: 0.5..1)
  // =========================================================================
  {
    const rng = makeArtRng(5519);
    ctx.save();
    ctx.beginPath();
    ctx.rect(half, 0, half, half);
    ctx.clip();

    const blades = 58;
    for (let i = 0; i < blades; i++) {
      const u = i / (blades - 1);
      const bx = half + 28 + u * 456 + (rng() - 0.5) * 14;
      const lean = (u - 0.5) * 180 + (rng() - 0.5) * 72;
      const h = 195 + rng() * 275;
      const bw = 5.5 + rng() * 4.5;
      const freshVar = rng();

      const g = ctx.createLinearGradient(bx, 512, bx + lean, 512 - h);
      g.addColorStop(0, '#294416');
      g.addColorStop(0.48, freshVar > 0.68 ? '#588228' : '#4c7824');
      g.addColorStop(1, freshVar > 0.68 ? '#82ab3e' : '#72a036');
      ctx.fillStyle = g;

      ctx.beginPath();
      ctx.moveTo(bx - bw * 0.5, 512);
      ctx.quadraticCurveTo(bx + lean * 0.35 - bw * 0.2, 512 - h * 0.55, bx + lean, 512 - h);
      ctx.quadraticCurveTo(bx + lean * 0.45 + bw * 0.3, 512 - h * 0.55, bx + bw * 0.5, 512);
      ctx.closePath();
      ctx.fill();
    }
    ctx.restore();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.anisotropy = Math.min(8, maxAnisotropy);
  tex.needsUpdate = true;
  return tex;
}

/**
 * Broadleaf Rainforest Giant (3 LODs):
 * - LOD 0: Fluted 4-fin buttressed curved trunk + 6 forked primary/secondary boughs
 *          + 28 curved domed foliage sprig clusters with spherical-blended normals & crown AO
 * - LOD 1: Buttressed trunk + 4 boughs + 11 volumetric foliage clusters
 * - LOD 2: Coarse distant canopy dome silhouette for mountain ridges
 */
function buildBroadleafLods(): [THREE.BufferGeometry, THREE.BufferGeometry, THREE.BufferGeometry] {
  const mat = new THREE.Matrix4();
  const quat = new THREE.Quaternion();
  const euler = new THREE.Euler();
  const pos = new THREE.Vector3();
  const scale = new THREE.Vector3();

  // --- LOD 0 (Near Botanical Hero Tree) ---
  const lod0 = createEmptyPart();
  const trunkGeo = createButtressedTrunk(
    [
      new THREE.Vector3(0, -0.45, 0),
      new THREE.Vector3(0.18, 2.8, -0.14),
      new THREE.Vector3(-0.16, 6.2, 0.20),
      new THREE.Vector3(0.08, 10.2, 0.06),
      new THREE.Vector3(-0.04, 12.2, -0.06),
    ],
    0.38,
    0.16,
    7,
    7,
    2,
  );
  mat.identity();
  appendGeometry(lod0, trunkGeo, mat, 0, [0, 0], [1, 1], 0.0, 0.012);
  trunkGeo.dispose();

  // 6 organic curved primary & upper limbs
  const limbConfigs = [
    { h: 6.4, yaw: 0.25, tilt: 0.92, len: 5.2, r0: 0.24 },
    { h: 7.3, yaw: 1.48, tilt: 0.85, len: 4.9, r0: 0.22 },
    { h: 8.0, yaw: 2.72, tilt: 0.88, len: 5.0, r0: 0.22 },
    { h: 8.6, yaw: 3.95, tilt: 0.82, len: 4.6, r0: 0.2 },
    { h: 9.4, yaw: 5.18, tilt: 0.78, len: 4.3, r0: 0.19 },
    { h: 10.4, yaw: 0.9, tilt: 0.56, len: 3.6, r0: 0.16 },
  ];

  const limbCyl = new THREE.CylinderGeometry(0.055, 0.22, 1.0, 5, 2);
  limbCyl.translate(0, 0.5, 0);
  const subCyl = new THREE.CylinderGeometry(0.035, 0.11, 1.0, 4, 1);
  subCyl.translate(0, 0.5, 0);

  for (const l of limbConfigs) {
    euler.set(l.tilt, l.yaw, 0, 'YXZ');
    quat.setFromEuler(euler);
    pos.set(0, l.h, 0);
    scale.set(l.r0 / 0.22, l.len, l.r0 / 0.22);
    mat.compose(pos, quat, scale);
    appendGeometry(lod0, limbCyl, mat, 0, [0, 0], [1, 1], 0.04, 0.018);

    // Forked secondary branchlet near outer third of each bough
    const dir = new THREE.Vector3(0, 1, 0).applyQuaternion(quat);
    pos.set(0, l.h, 0).addScaledVector(dir, l.len * 0.62);
    euler.set(l.tilt - 0.34, l.yaw + 0.55, 0, 'YXZ');
    quat.setFromEuler(euler);
    scale.set(1, l.len * 0.52, 1);
    mat.compose(pos, quat, scale);
    appendGeometry(lod0, subCyl, mat, 0, [0, 0], [1, 1], 0.08, 0.022);
  }
  limbCyl.dispose();
  subCyl.dispose();

  // 32 irregular tiered 3D domed foliage sprig clusters forming a lush multi-level riverbank jungle crown
  const sprigDome = createLeafClusterDome(4.8, 4.5, 0.95);
  const crownCenter = new THREE.Vector3(0.0, 10.6, 0.0);
  const crownRadius = 6.8;

  const crownClusters: Array<[number, number, number, number, number, number]> = [
    // Low overhanging bough foliage draping down toward riverbank grass & boulders
    [3.8, 4.9, 1.9, 0.45, 0.44, 1.06],
    [-3.6, 5.3, 2.2, 2.25, 0.46, 1.08],
    [-2.5, 5.1, -3.5, 4.15, 0.44, 1.04],
    [3.0, 5.6, -3.1, 5.35, 0.42, 1.02],
    [0.8, 5.8, 3.7, 1.25, 0.40, 1.02],
    [-3.7, 6.2, -1.2, 3.35, 0.44, 1.02],
    // Lower asymmetrical bough skirts
    [3.9, 8.2, 1.4, 0.25, 0.62, 1.14],
    [1.6, 8.5, 4.0, 1.35, 0.58, 1.10],
    [-2.9, 8.8, 2.9, 2.35, 0.6, 1.16],
    [-4.2, 8.6, -0.9, 3.25, 0.55, 1.10],
    [-1.8, 9.1, -3.8, 4.35, 0.58, 1.12],
    [2.6, 8.9, -3.1, 5.45, 0.52, 1.08],
    // Mid-crown rich overlapping tiers
    [3.1, 11.1, 1.9, 0.7, 0.35, 1.18],
    [0.5, 11.4, 3.6, 1.65, 0.38, 1.16],
    [-2.7, 11.6, 2.2, 2.6, 0.34, 1.2],
    [-3.4, 11.3, -1.6, 3.65, 0.38, 1.14],
    [-1.1, 11.8, -3.5, 4.6, 0.36, 1.16],
    [2.6, 11.5, -2.2, 5.7, 0.34, 1.16],
    // Vertical cross-baffles deep inside crown (eliminates see-through gaps from below)
    [0.9, 10.6, 0.7, 0.4, 0.05, 1.18],
    [-1.0, 10.8, -0.6, 1.95, 0.05, 1.2],
    [0.4, 11.1, -1.1, 3.1, -0.08, 1.12],
    [-0.8, 10.9, 1.0, 4.7, -0.05, 1.14],
    // Upper sunlit canopy dome & emergent crown spires
    [2.1, 13.0, 1.0, 0.9, 0.85, 1.1],
    [-1.9, 13.2, 1.4, 2.5, 0.82, 1.12],
    [-1.7, 13.4, -1.6, 4.1, 0.88, 1.08],
    [1.8, 13.1, -1.4, 5.5, 0.84, 1.06],
    [0.2, 13.5, 2.2, 0.1, 0.76, 1.06],
    [-0.3, 13.7, -2.1, 3.2, 0.78, 1.04],
    // Sun-kissed emergent cap clusters (asymmetrical rainforest profile)
    [0.8, 14.8, 0.4, 0.6, 1.18, 1.1],
    [-0.9, 14.6, -0.5, 2.9, 1.12, 1.06],
    [0.1, 15.5, -0.1, 1.5, 1.32, 0.98],
    [1.4, 14.2, -0.8, 4.8, 1.05, 0.96],
  ];

  for (const [cx, cy, cz, yaw, pitch, sc] of crownClusters) {
    euler.set(pitch, yaw, 0, 'YXZ');
    quat.setFromEuler(euler);
    pos.set(cx, cy, cz);
    scale.set(sc, sc, sc);
    mat.compose(pos, quat, scale);
    appendGeometry(
      lod0,
      sprigDome,
      mat,
      1,
      [0, 0],
      [0.5, 0.5],
      0.14,
      0.055,
      crownCenter,
      crownRadius,
      0.68,
    );
  }
  sprigDome.dispose();

  // --- LOD 1 (Mid Rainforest Silhouette) ---
  const lod1 = createEmptyPart();
  const midTrunk = createButtressedTrunk(
    [
      new THREE.Vector3(0, -0.4, 0),
      new THREE.Vector3(0.15, 5.2, -0.1),
      new THREE.Vector3(0, 10.8, 0),
    ],
    0.38,
    0.17,
    6,
    4,
    2,
  );
  mat.identity();
  appendGeometry(lod1, midTrunk, mat, 0, [0, 0], [1, 1], 0, 0.012);
  midTrunk.dispose();

  const midDome = createLeafClusterDome(6.6, 6.2, 1.15);
  const midClusters: Array<[number, number, number, number, number, number]> = [
    [2.9, 6.4, 1.6, 0.5, 0.48, 1.04],
    [-2.8, 6.8, -1.5, 3.6, 0.48, 1.04],
    [2.6, 9.8, 1.2, 0.4, 0.55, 1.06],
    [-2.5, 10.0, 1.5, 2.3, 0.55, 1.08],
    [-1.4, 10.2, -2.5, 4.1, 0.52, 1.06],
    [2.0, 10.1, -2.1, 5.4, 0.52, 1.04],
    [0.0, 11.4, 0.0, 0.3, 0.0, 1.16],
    [0.0, 11.4, 0.0, 1.87, 0.0, 1.16],
    [1.3, 12.6, 0.8, 1.1, 0.92, 1.04],
    [-1.4, 12.8, -0.7, 4.2, 0.92, 1.02],
    [0.1, 14.1, 0.1, 0.6, 1.26, 1.04],
  ];
  for (const [cx, cy, cz, yaw, pitch, sc] of midClusters) {
    euler.set(pitch, yaw, 0, 'YXZ');
    quat.setFromEuler(euler);
    pos.set(cx, cy, cz);
    scale.set(sc, sc, sc);
    mat.compose(pos, quat, scale);
    appendGeometry(
      lod1,
      midDome,
      mat,
      1,
      [0, 0],
      [0.5, 0.5],
      0.16,
      0.05,
      crownCenter,
      crownRadius,
      0.72,
    );
  }
  midDome.dispose();

  // --- LOD 2 (Far Ridge Canopy Cluster) ---
  const lod2 = createEmptyPart();
  const farTrunk = new THREE.CylinderGeometry(0.28, 0.6, 10.5, 4, 1);
  farTrunk.translate(0, 5.2, 0);
  mat.identity();
  appendGeometry(lod2, farTrunk, mat, 0, [0, 0], [1, 1], 0, 0.01);
  farTrunk.dispose();

  const farDome = createLeafClusterDome(9.8, 8.6, 1.4);
  const farCards: Array<[number, number, number, number, number]> = [
    [0, 11.6, 0, 0.2, 0],
    [0, 11.6, 0, 1.77, 0],
    [0, 13.4, 0, 0.7, 1.32],
    [1.6, 11.8, 1.2, 0.9, 0.55],
  ];
  for (const [cx, cy, cz, yaw, pitch] of farCards) {
    euler.set(pitch, yaw, 0, 'YXZ');
    quat.setFromEuler(euler);
    pos.set(cx, cy, cz);
    scale.set(1, 1, 1);
    mat.compose(pos, quat, scale);
    appendGeometry(
      lod2,
      farDome,
      mat,
      1,
      [0, 0],
      [0.5, 0.5],
      0.15,
      0.04,
      crownCenter,
      crownRadius,
      0.75,
    );
  }
  farDome.dispose();

  return [finalizePart(lod0), finalizePart(lod1), finalizePart(lod2)];
}

/**
 * Tropical Coconut / Royal Palm (LOD 0 & LOD 1):
 * Slender organically leaning ringed trunk + coconut cluster + 13 arching twisted pinnate fronds in 3 tiers.
 */
function buildPalmLods(): [THREE.BufferGeometry, THREE.BufferGeometry] {
  const mat = new THREE.Matrix4();
  const quat = new THREE.Quaternion();
  const euler = new THREE.Euler();
  const scale = new THREE.Vector3();

  // --- LOD 0 ---
  const lod0 = createEmptyPart();
  const trunk = createButtressedTrunk(
    [
      new THREE.Vector3(0, -0.25, 0),
      new THREE.Vector3(0.55, 3.6, 0.18),
      new THREE.Vector3(1.45, 7.9, 0.44),
      new THREE.Vector3(2.05, 11.9, 0.62),
      new THREE.Vector3(2.15, 12.8, 0.65),
    ],
    0.29,
    0.12,
    6,
    9,
    0,
  );
  mat.identity();
  appendGeometry(lod0, trunk, mat, 0, [0, 0], [1, 1], 0, 0.036);
  trunk.dispose();

  const crownTop = new THREE.Vector3(2.14, 12.75, 0.65);
  const palmCenter = new THREE.Vector3(2.14, 12.5, 0.65);

  // Subtle coconut cluster tucked under the palm crownshaft
  const nutGeo = new THREE.IcosahedronGeometry(0.26, 0);
  for (let i = 0; i < 4; i++) {
    const a = (i / 4) * Math.PI * 2;
    mat.makeTranslation(
      crownTop.x + Math.cos(a) * 0.24,
      crownTop.y - 0.32,
      crownTop.z + Math.sin(a) * 0.24,
    );
    appendGeometry(lod0, nutGeo, mat, 0, [0, 0], [1, 1], 0.35, 0.03);
  }
  nutGeo.dispose();

  // 3 tiers of gracefully arching pinnate fronds (13 total)
  const upperFrond = createArchedCard(2.05, 4.4, 2, 5, 1.55, 0.24, 0.18);
  const midFrond = createArchedCard(2.45, 5.7, 2, 6, 2.65, 0.26, -0.22);
  const lowerFrond = createArchedCard(2.35, 5.4, 2, 5, 3.35, 0.22, 0.15);

  // Tier 1: 3 upright young crown spears
  for (let i = 0; i < 3; i++) {
    const yaw = (i / 3) * Math.PI * 2 + 0.3;
    euler.set(-0.68, yaw, 0, 'YXZ');
    quat.setFromEuler(euler);
    scale.set(0.92, 0.92, 0.92);
    mat.compose(crownTop, quat, scale);
    appendGeometry(lod0, upperFrond, mat, 2, [0.5, 0], [0.5, 0.5], 0.4, 0.055, palmCenter, 5.2, 0.22);
  }
  // Tier 2: 6 wide sweeping main canopy fronds
  for (let i = 0; i < 6; i++) {
    const yaw = (i / 6) * Math.PI * 2;
    euler.set(-0.18 + (i % 2) * 0.12, yaw, 0, 'YXZ');
    quat.setFromEuler(euler);
    const sc = 0.94 + (i % 3) * 0.09;
    scale.set(sc, sc, sc);
    mat.compose(crownTop, quat, scale);
    appendGeometry(lod0, midFrond, mat, 2, [0.5, 0], [0.5, 0.5], 0.42, 0.058, palmCenter, 5.4, 0.2);
  }
  // Tier 3: 4 lower drooping fronds
  for (let i = 0; i < 4; i++) {
    const yaw = (i / 4) * Math.PI * 2 + 0.42;
    euler.set(0.24, yaw, 0, 'YXZ');
    quat.setFromEuler(euler);
    scale.set(0.96, 0.96, 0.96);
    mat.compose(crownTop, quat, scale);
    appendGeometry(lod0, lowerFrond, mat, 2, [0.5, 0], [0.5, 0.5], 0.42, 0.058, palmCenter, 5.4, 0.18);
  }

  upperFrond.dispose();
  midFrond.dispose();
  lowerFrond.dispose();

  // --- LOD 1 ---
  const lod1 = createEmptyPart();
  const trunk1 = createButtressedTrunk(
    [
      new THREE.Vector3(0, -0.25, 0),
      new THREE.Vector3(1.1, 6.2, 0.34),
      new THREE.Vector3(2.14, 12.7, 0.65),
    ],
    0.3,
    0.13,
    5,
    4,
    0,
  );
  mat.identity();
  appendGeometry(lod1, trunk1, mat, 0, [0, 0], [1, 1], 0, 0.036);
  trunk1.dispose();

  const frond1 = createArchedCard(2.65, 5.6, 1, 4, 2.55, 0.18, 0.12);
  for (let i = 0; i < 6; i++) {
    const yaw = (i / 6) * Math.PI * 2;
    euler.set(-0.16 + (i % 2) * 0.26, yaw, 0, 'YXZ');
    quat.setFromEuler(euler);
    scale.set(1, 1, 1);
    mat.compose(crownTop, quat, scale);
    appendGeometry(lod1, frond1, mat, 2, [0.5, 0], [0.5, 0.5], 0.38, 0.05, palmCenter, 5.4, 0.22);
  }
  frond1.dispose();

  return [finalizePart(lod0), finalizePart(lod1)];
}

/**
 * Lush Tropical Riverbank Bush & Fern Understory (LOD 0 & LOD 1):
 * Combines grounded fern fronds with domed broadleaf bush sprigs so boulders & banks
 * have rich mid-story leafy shrubs matching the Crysis riverbank undergrowth.
 */
function buildShrubLods(): [THREE.BufferGeometry, THREE.BufferGeometry] {
  const mat = new THREE.Matrix4();
  const quat = new THREE.Quaternion();
  const euler = new THREE.Euler();
  const pos = new THREE.Vector3(0, 0.1, 0);
  const scale = new THREE.Vector3(1, 1, 1);
  const bushCenter = new THREE.Vector3(0, 1.35, 0);

  const lod0 = createEmptyPart();
  const frond0 = createArchedCard(2.0, 3.0, 2, 4, 1.4, 0.2, 0.12);
  for (let i = 0; i < 6; i++) {
    const yaw = (i / 6) * Math.PI * 2 + (i % 2) * 0.25;
    const pitch = -0.22 - (i % 2) * 0.22;
    const sc = 0.88 + (i % 2) * 0.16;
    euler.set(pitch, yaw, 0, 'YXZ');
    quat.setFromEuler(euler);
    pos.set(0, 0.1, 0);
    scale.set(sc, sc, sc);
    mat.compose(pos, quat, scale);
    appendGeometry(lod0, frond0, mat, 1, [0, 0.5], [0.5, 0.5], 0.12, 0.22);
  }
  frond0.dispose();

  // Layered broadleaf bush crown tucked above the ferns (lush dark-core, sunlit-edge riverbank shrub)
  const bushDome = createLeafClusterDome(2.9, 2.6, 0.62);
  const bushSprigs: Array<[number, number, number, number, number, number]> = [
    [0.85, 1.25, 0.55, 0.4, 0.42, 0.95],
    [-0.9, 1.3, 0.45, 2.2, 0.45, 0.98],
    [-0.4, 1.35, -0.9, 4.1, 0.4, 0.94],
    [0.65, 1.2, -0.75, 5.5, 0.44, 0.92],
    [0.0, 1.55, 0.0, 0.8, 0.08, 1.02],
    [0.0, 1.55, 0.0, 2.35, 0.08, 1.0],
    [0.15, 2.15, -0.1, 1.2, 1.15, 0.9],
  ];
  for (const [bx, by, bz, yaw, pitch, sc] of bushSprigs) {
    euler.set(pitch, yaw, 0, 'YXZ');
    quat.setFromEuler(euler);
    pos.set(bx, by, bz);
    scale.set(sc, sc, sc);
    mat.compose(pos, quat, scale);
    appendGeometry(lod0, bushDome, mat, 1, [0, 0], [0.5, 0.5], 0.10, 0.16, bushCenter, 2.2, 0.65);
  }
  bushDome.dispose();

  const lod1 = createEmptyPart();
  const frond1 = createArchedCard(2.4, 3.2, 1, 3, 1.35, 0.14);
  for (let i = 0; i < 4; i++) {
    const yaw = (i / 4) * Math.PI * 2;
    euler.set(-0.34, yaw, 0, 'YXZ');
    quat.setFromEuler(euler);
    pos.set(0, 0.1, 0);
    scale.set(1, 1, 1);
    mat.compose(pos, quat, scale);
    appendGeometry(lod1, frond1, mat, 1, [0, 0.5], [0.5, 0.5], 0.12, 0.22);
  }
  frond1.dispose();
  const midBush = createLeafClusterDome(3.4, 3.0, 0.72);
  for (let i = 0; i < 3; i++) {
    euler.set(i === 2 ? 1.15 : 0.2, i * 1.6 + 0.3, 0, 'YXZ');
    quat.setFromEuler(euler);
    pos.set(0, i === 2 ? 2.0 : 1.45, 0);
    scale.set(1, 1, 1);
    mat.compose(pos, quat, scale);
    appendGeometry(lod1, midBush, mat, 1, [0, 0], [0.5, 0.5], 0.10, 0.15, bushCenter, 2.3, 0.68);
  }
  midBush.dispose();

  return [finalizePart(lod0), finalizePart(lod1)];
}

/**
 * Wide Sunlit Riverbank Wild Grass & Meadow Tuft Cluster.
 */
function buildGrassLod(): THREE.BufferGeometry {
  const part = createEmptyPart();
  const mat = new THREE.Matrix4();
  const quat = new THREE.Quaternion();
  const euler = new THREE.Euler();
  const pos = new THREE.Vector3(0, 0, 0);
  const scale = new THREE.Vector3(1, 1, 1);

  const card = new THREE.PlaneGeometry(3.8, 1.95, 1, 2);
  card.translate(0, 0.95, 0);
  const tufts: Array<[number, number, number, number, number]> = [
    [0.0, 0.0, 0.0, 0.14, 1.02],
    [0.0, 0.0, 1.05, 0.16, 1.04],
    [0.0, 0.0, 2.1, 0.14, 0.98],
    [1.25, 0.72, 0.52, 0.18, 0.92],
    [-1.2, 0.65, 1.62, 0.16, 0.96],
    [0.32, -1.25, 2.65, 0.15, 0.94],
    [-0.95, -0.92, 0.95, 0.17, 0.90],
    [1.10, -0.78, 2.05, 0.16, 0.88],
  ];
  for (const [tx, tz, yaw, tilt, sc] of tufts) {
    euler.set(tilt, yaw, 0, 'YXZ');
    quat.setFromEuler(euler);
    pos.set(tx, -0.10, tz);
    scale.set(sc, sc, sc);
    mat.compose(pos, quat, scale);
    appendGeometry(part, card, mat, 1, [0.5, 0.5], [0.5, 0.5], 0.0, 0.48);
  }
  card.dispose();
  return finalizePart(part);
}

export function createVegetationGeometrySet(maxAnisotropy: number): VegetationGeometrySet {
  const broadleaf = buildBroadleafLods();
  const palm = buildPalmLods();
  const shrub = buildShrubLods();
  const grass = buildGrassLod();
  const foliageAtlas = createFoliageAtlasTexture(maxAnisotropy);
  const barkTexture = createBarkTexture(maxAnisotropy);

  return {
    broadleaf,
    palm,
    shrub,
    grass,
    foliageAtlas,
    barkTexture,
    dispose: () => {
      broadleaf.forEach((g) => g.dispose());
      palm.forEach((g) => g.dispose());
      shrub.forEach((g) => g.dispose());
      grass.dispose();
      foliageAtlas.dispose();
      barkTexture.dispose();
    },
  };
}
