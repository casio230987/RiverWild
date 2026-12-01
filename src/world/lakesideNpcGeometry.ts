/**
 * Studio-grade procedural 3D character geometry for the 4x realistic Lakeside Maiden NPC:
 *   - Anatomically sculpted East Asian head (96x72) with real concave eye sockets,
 *     sculpted upper/lower eyelids, separate glossy 3D eyeballs, curved 3D eyelash arches,
 *     sculpted nose bridge/wings/philtrum, 3D Cupid's-bow lips, sculpted 3D ears + pearl-jade drops
 *   - Multi-layered classical silk hairstyle (30+ sculpted volume strands, feathered forehead wisps,
 *     braided Phi Tiên Kế cloud chignon, 14-tress cascading back hair) + ornate golden phoenix crown,
 *     dual jade lotus hairpins & swaying multi-tier Buyao pearl drops
 *   - Continuous sculpted neck/collarbones, feminine bodice, 8-petal scalloped Vân Kiên cloud collar
 *     with pearl-tassel drops, triple-band Giao Lĩnh cross-collar, continuous curved arms with
 *     jade bangles & articulated 5-finger hands (Lan Hoa Chỉ left hand, fan-grip right hand),
 *     GRAVITY-DRAPED wide silk sleeves + sheer chiffon sleeve veils
 *   - High-waist imperial brocade corset + gold cloud buckle + carved jade Ngọc Bội pendant +
 *     96-segment knife-pleated Sơn Thủy watercolor silk skirt + translucent sheer chiffon petal overskirt,
 *     billowing Pibo celestial ribbon, museum-grade Gongbi painted round silk fan, embroidered cloud-toe
 *     slippers, and soft ground contact shadow.
 */

import * as THREE from 'three';

export interface LakesideNpcGeometries {
  // Head, eyes, ears & multi-layered hair
  head: THREE.BufferGeometry;
  eyeLeft: THREE.BufferGeometry;
  eyeRight: THREE.BufferGeometry;
  eyelashesLeft: THREE.BufferGeometry;
  eyelashesRight: THREE.BufferGeometry;
  earLeft: THREE.BufferGeometry;
  earRight: THREE.BufferGeometry;
  earringGold: THREE.BufferGeometry;
  earringPearl: THREE.BufferGeometry;
  earringJade: THREE.BufferGeometry;

  hairBase: THREE.BufferGeometry;
  hairForeheadWisps: THREE.BufferGeometry;
  hairTempleSweeps: THREE.BufferGeometry;
  hairChignon: THREE.BufferGeometry;
  hairBackCascade: THREE.BufferGeometry;
  hairRibbonWrap: THREE.BufferGeometry;
  hairCrownGold: THREE.BufferGeometry;
  hairCrownPearls: THREE.BufferGeometry;
  hairCrownJade: THREE.BufferGeometry;
  hairpinBuyaoGold: THREE.BufferGeometry;
  hairpinBuyaoPearls: THREE.BufferGeometry;

  // Seamless upper body, Vân Kiên cloud collar, Giao Lĩnh bodice, sash & multi-layer skirt
  upperTorsoSkin: THREE.BufferGeometry;
  bodice: THREE.BufferGeometry;
  cloudCollar: THREE.BufferGeometry;
  cloudCollarTrim: THREE.BufferGeometry;
  cloudCollarPearls: THREE.BufferGeometry;
  cloudCollarTassels: THREE.BufferGeometry;
  innerCollar: THREE.BufferGeometry;
  waistSash: THREE.BufferGeometry;
  waistBuckle: THREE.BufferGeometry;
  sashBow: THREE.BufferGeometry;
  sashTails: THREE.BufferGeometry;
  jadePendantJade: THREE.BufferGeometry;
  jadePendantGold: THREE.BufferGeometry;
  jadePendantTassel: THREE.BufferGeometry;
  skirt: THREE.BufferGeometry;
  skirtOverlay: THREE.BufferGeometry;
  slippers: THREE.BufferGeometry;

  // Continuous curved arms, articulated 5-finger hands, jade bangles & gravity-draped sleeves
  armLeft: THREE.BufferGeometry;
  handLeft: THREE.BufferGeometry;
  bangleLeft: THREE.BufferGeometry;
  sleeveLeft: THREE.BufferGeometry;
  sleeveVeilLeft: THREE.BufferGeometry;

  armRight: THREE.BufferGeometry;
  handRight: THREE.BufferGeometry;
  bangleRight: THREE.BufferGeometry;
  sleeveRight: THREE.BufferGeometry;
  sleeveVeilRight: THREE.BufferGeometry;

  // Celestial silk ribbon, painted Gongbi silk fan & contact grounding
  celestialRibbon: THREE.BufferGeometry;
  fanDisc: THREE.BufferGeometry;
  fanRimAndHandle: THREE.BufferGeometry;
  fanTassel: THREE.BufferGeometry;
  fanBeads: THREE.BufferGeometry;
  contactShadow: THREE.BufferGeometry;

  dispose: () => void;
}

function attachWindWeight(
  geo: THREE.BufferGeometry,
  weightFn: (x: number, y: number, z: number, u: number, v: number) => number,
): THREE.BufferGeometry {
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const uv = geo.attributes.uv as THREE.BufferAttribute | undefined;
  const weights = new Float32Array(pos.count);
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const u = uv ? uv.getX(i) : 0.5;
    const v = uv ? uv.getY(i) : 0.5;
    weights[i] = Math.max(0, Math.min(1, weightFn(x, y, z, u, v)));
  }
  geo.setAttribute('aWindWeight', new THREE.BufferAttribute(weights, 1));
  return geo;
}

function mergeSimpleGeos(geos: THREE.BufferGeometry[]): THREE.BufferGeometry {
  let totalVerts = 0;
  let totalIndices = 0;
  for (const g of geos) {
    totalVerts += g.attributes.position.count;
    totalIndices += g.index ? g.index.count : g.attributes.position.count;
  }

  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  const uvs = new Float32Array(totalVerts * 2);
  const winds = new Float32Array(totalVerts);
  const indices = new Uint32Array(totalIndices);

  let vOffset = 0;
  let iOffset = 0;

  for (const g of geos) {
    const p = g.attributes.position as THREE.BufferAttribute;
    const n = g.attributes.normal as THREE.BufferAttribute;
    const u = g.attributes.uv as THREE.BufferAttribute | undefined;
    const w = g.attributes.aWindWeight as THREE.BufferAttribute | undefined;

    for (let i = 0; i < p.count; i++) {
      const v3 = (vOffset + i) * 3;
      const v2 = (vOffset + i) * 2;
      positions[v3] = p.getX(i);
      positions[v3 + 1] = p.getY(i);
      positions[v3 + 2] = p.getZ(i);
      normals[v3] = n ? n.getX(i) : 0;
      normals[v3 + 1] = n ? n.getY(i) : 1;
      normals[v3 + 2] = n ? n.getZ(i) : 0;
      uvs[v2] = u ? u.getX(i) : 0.5;
      uvs[v2 + 1] = u ? u.getY(i) : 0.5;
      winds[vOffset + i] = w ? w.getX(i) : 0;
    }

    if (g.index) {
      for (let i = 0; i < g.index.count; i++) {
        indices[iOffset + i] = g.index.getX(i) + vOffset;
      }
      iOffset += g.index.count;
    } else {
      for (let i = 0; i < p.count; i++) {
        indices[iOffset + i] = vOffset + i;
      }
      iOffset += p.count;
    }

    vOffset += p.count;
    g.dispose();
  }

  const out = new THREE.BufferGeometry();
  out.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  out.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  out.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  out.setAttribute('aWindWeight', new THREE.BufferAttribute(winds, 1));
  out.setIndex(new THREE.BufferAttribute(indices, 1));
  return out;
}

function buildCurvedRibbonStrip(
  points: THREE.Vector3[],
  widthFn: (t: number) => number,
  windFn: (t: number) => number,
  segments = 28,
  twistFn?: (t: number) => number,
  camberRatio = 0.16,
): THREE.BufferGeometry {
  const curve = new THREE.CatmullRomCurve3(points);
  const positions: number[] = [];
  const uvs: number[] = [];
  const windWeights: number[] = [];
  const indices: number[] = [];

  const up = new THREE.Vector3(0, 1, 0);
  const tangent = new THREE.Vector3();
  const side = new THREE.Vector3();
  const normal = new THREE.Vector3();
  const pt = new THREE.Vector3();

  for (let i = 0; i <= segments; i++) {
    const t = i / segments;
    curve.getPoint(t, pt);
    curve.getTangent(t, tangent).normalize();

    side.crossVectors(tangent, up);
    if (side.lengthSq() < 1e-4) {
      side.set(1, 0, 0);
    } else {
      side.normalize();
    }
    normal.crossVectors(side, tangent).normalize();

    if (twistFn) {
      const tw = twistFn(t);
      const c = Math.cos(tw);
      const s = Math.sin(tw);
      const sx = side.x * c + normal.x * s;
      const sy = side.y * c + normal.y * s;
      const sz = side.z * c + normal.z * s;
      side.set(sx, sy, sz).normalize();
      normal.crossVectors(side, tangent).normalize();
    }

    const halfW = widthFn(t) * 0.5;
    const wWeight = windFn(t);
    const camber = halfW * camberRatio;

    // 5 cross-section vertices for smooth curved ribbon profile
    for (let j = 0; j < 5; j++) {
      const sNorm = (j / 4) * 2 - 1; // -1..+1
      const arch = (1 - sNorm * sNorm) * camber;
      positions.push(
        pt.x + side.x * halfW * sNorm + normal.x * arch,
        pt.y + side.y * halfW * sNorm + normal.y * arch,
        pt.z + side.z * halfW * sNorm + normal.z * arch,
      );
      uvs.push(j / 4, t);
      windWeights.push(wWeight);
    }
  }

  for (let i = 0; i < segments; i++) {
    const row = i * 5;
    const next = (i + 1) * 5;
    for (let j = 0; j < 4; j++) {
      indices.push(row + j, next + j, row + j + 1, row + j + 1, next + j, next + j + 1);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setAttribute('aWindWeight', new THREE.Float32BufferAttribute(windWeights, 1));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Loft a smooth tapered organic limb or ribbed hair braid along a 3D spline curve.
 */
function buildTaperedSplineTube(
  points: THREE.Vector3[],
  radiusFn: (t: number, theta: number) => number,
  windFn: (t: number) => number,
  segT = 24,
  segR = 16,
  capEnds = false,
): THREE.BufferGeometry {
  const curve = new THREE.CatmullRomCurve3(points);
  const frames = curve.computeFrenetFrames(segT, false);
  const positions: number[] = [];
  const uvs: number[] = [];
  const windWeights: number[] = [];
  const indices: number[] = [];
  const pt = new THREE.Vector3();

  for (let i = 0; i <= segT; i++) {
    const t = i / segT;
    curve.getPoint(t, pt);
    const N = frames.normals[i];
    const B = frames.binormals[i];
    const w = windFn(t);

    for (let j = 0; j <= segR; j++) {
      const u = j / segR;
      const theta = u * Math.PI * 2;
      const cosT = Math.cos(theta);
      const sinT = Math.sin(theta);
      const r = capEnds && (i === 0 || i === segT) ? 0.001 : radiusFn(t, theta);

      positions.push(
        pt.x + (N.x * cosT + B.x * sinT) * r,
        pt.y + (N.y * cosT + B.y * sinT) * r,
        pt.z + (N.z * cosT + B.z * sinT) * r,
      );
      uvs.push(u, t);
      windWeights.push(w);
    }
  }

  const stride = segR + 1;
  for (let i = 0; i < segT; i++) {
    for (let j = 0; j < segR; j++) {
      const a = i * stride + j;
      const b = a + 1;
      const c = a + stride;
      const d = c + 1;
      indices.push(a, c, b, b, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setAttribute('aWindWeight', new THREE.Float32BufferAttribute(windWeights, 1));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * High-density (96x72) anatomically sculpted East Asian maiden head centered at (0, 0, 0), +Z front.
 * Sculpted with authentic human skull & facial planes: graceful Guazi-Lian (V-line oval) jawline,
 * crisp submental under-chin shelf, refined malar cheekbones + soft buccal taper, deepened orbital
 * hollows with raised upper/lower eyelid rims, narrow sculpted nose bridge with flat nasal sidewalls,
 * delicate tip, alar wings, columella & recessed nostrils, philtrum ridges, sculpted 3D Cupid's-bow
 * lips, and labiomental chin cleft.
 *
 * UV mapping contract locked 1:1 to `createFaceTexture()`:
 *   u = 0.5 + atan2(nx, max(0.14, nz)) / (PI * 0.90)
 *   v = 0.50 + ny * 0.48  =>  canvasY = (0.50 - ny * 0.48) * 1024
 */
function buildSculptedAsianHead(): THREE.BufferGeometry {
  const geo = new THREE.SphereGeometry(0.103, 96, 72);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const uv = geo.attributes.uv as THREE.BufferAttribute;

  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i);
    let y = pos.getY(i);
    let z = pos.getZ(i);

    const rOrig = Math.max(1e-5, Math.hypot(x, y, z));
    const nx = x / rOrig;
    const ny = y / rOrig;
    const nz = z / rOrig;

    // 1. Delicate East Asian "Trái Xoan" (graceful petite oval) proportions
    x *= 0.855;
    y *= 1.050;
    z *= 0.930;

    // Trim excessive lower-chin vertical height so forehead : midface : chin follow 1 : 1 : 0.85 beauty thirds!
    if (ny < -0.35) {
      const chinShortT = Math.min(1, (-0.35 - ny) / 0.65);
      y += chinShortT * chinShortT * 0.0115;
    }

    // Gently flatten front facial mask plane so features rest on natural human planes (not a bowling ball)
    if (nz > 0.35 && ny < 0.45 && ny > -0.78) {
      const planeMask = Math.min(1, (nz - 0.35) / 0.55) * Math.exp(-(((ny + 0.12) * (ny + 0.12)) / 0.28));
      z -= planeMask * 0.0062;
    }

    // 2. Smooth, slender V-line "Trái Xoan" jawline tapering gracefully from cheekbones -> sleek jaw -> petite chin
    if (ny < 0.04) {
      const lowerT = Math.min(1, Math.max(0, (0.04 - ny) / 0.98));
      const frontMask = Math.min(1, Math.max(0, (nz + 0.30) / 1.15));
      // Smooth continuous oval-V taper eliminates both chubby cheeks and round ball-chin look
      const jawTaper = 1.0 - Math.pow(lowerT, 1.18) * (0.38 + 0.14 * frontMask);
      x *= jawTaper;

      // Gentle slender cheek plane transition below zygoma
      if (Math.abs(nx) > 0.22 && ny < -0.10 && ny > -0.68 && nz > 0.02) {
        const buccal =
          Math.exp(-(((Math.abs(nx) - 0.44) * (Math.abs(nx) - 0.44)) / 0.036 + ((ny + 0.36) * (ny + 0.36)) / 0.055)) *
          Math.min(1, nz * 1.4);
        x *= 1.0 - buccal * 0.078;
        z -= buccal * 0.0038;
      }

      // Soft, naturally tapered feminine chin curve (delicate oval point, zero knob or round ball) + labiomental dip
      if (nz > 0.15 && ny < -0.44) {
        const chinCurve = Math.exp(-((nx * nx) / 0.095 + ((ny + 0.72) * (ny + 0.72)) / 0.044));
        const labioGroove = Math.exp(-((nx * nx) / 0.048 + ((ny + 0.51) * (ny + 0.51)) / 0.009));
        z += chinCurve * 0.0056 - labioGroove * 0.0034;
      }

      // Clean submental under-chin shelf tucking seamlessly into neck
      if (ny < -0.74) {
        const underT = Math.min(1, (-0.74 - ny) / 0.24);
        z -= underT * underT * Math.max(0, nz + 0.25) * 0.018;
        y += underT * underT * 0.005;
      }
    }

    // 3. Natural feminine cranium back & refined temporal side planes
    if (nz < -0.05 && ny > -0.30) {
      const backBell = Math.min(1, (-nz - 0.05) * 1.12);
      z -= backBell * 0.015;
      y += backBell * 0.005;
    }
    if (ny > 0.06 && ny < 0.52 && Math.abs(nx) > 0.56 && nz > -0.15) {
      const templeT = Math.exp(-(((ny - 0.26) * (ny - 0.26)) / 0.055));
      x *= 1.0 - templeT * 0.040;
    }

    // 4. High-detail 3D facial anatomy strictly synchronized to UV landmarks
    if (nz > 0.28) {
      const frontF = Math.min(1, (nz - 0.28) / 0.42);

      // Soft arched brow ridge (ny = +0.185)
      const browL = Math.exp(-(((nx + 0.335) * (nx + 0.335)) / 0.036 + ((ny - 0.185) * (ny - 0.185)) / 0.0065));
      const browR = Math.exp(-(((nx - 0.335) * (nx - 0.335)) / 0.036 + ((ny - 0.185) * (ny - 0.185)) / 0.0065));
      z += (browL + browR) * 0.0044 * frontF;

      // Deepened almond orbital hollows centered strictly at (nx = ±0.325, ny = +0.025)
      const dxL = nx + 0.325;
      const dxR = nx - 0.325;
      const dyE = ny - 0.025;
      const orbL = Math.exp(-((dxL * dxL) / 0.022 + (dyE * dyE) / 0.011));
      const orbR = Math.exp(-((dxR * dxR) / 0.022 + (dyE * dyE) / 0.011));
      z -= (orbL + orbR) * 0.0078 * frontF;

      // Sculpted upper eyelid fold (mí mắt kép) & soft lower eyelid cushion (aegyo-sal)
      const upperLidL = Math.exp(-((dxL * dxL) / 0.016 + ((ny - 0.082) * (ny - 0.082)) / 0.0018));
      const upperLidR = Math.exp(-((dxR * dxR) / 0.016 + ((ny - 0.082) * (ny - 0.082)) / 0.0018));
      const lowerLidL = Math.exp(-((dxL * dxL) / 0.014 + ((ny + 0.030) * (ny + 0.030)) / 0.0015));
      const lowerLidR = Math.exp(-((dxR * dxR) / 0.014 + ((ny + 0.030) * (ny + 0.030)) / 0.0015));
      z += ((upperLidL + upperLidR) * 0.0054 + (lowerLidL + lowerLidR) * 0.0030) * frontF;

      // Soft delicate East Asian malar cheekbones
      const cheekL = Math.exp(-(((nx + 0.44) * (nx + 0.44)) / 0.038 + ((ny + 0.095) * (ny + 0.095)) / 0.026));
      const cheekR = Math.exp(-(((nx - 0.44) * (nx - 0.44)) / 0.038 + ((ny + 0.095) * (ny + 0.095)) / 0.026));
      z += (cheekL + cheekR) * 0.0046 * frontF;

      // Soft, naturally sculpted petite Asian nose (smooth organic dorsum — never sharp pinched ridge!)
      const nasionDip = Math.exp(-((nx * nx) / 0.0055 + ((ny - 0.055) * (ny - 0.055)) / 0.0034));
      const bridgeEnv = Math.exp(-(((ny + 0.085) * (ny + 0.085)) / 0.024)) * (ny < 0.09 && ny > -0.23 ? 1.0 : 0.0);
      const bridgeRidge = Math.exp(-((nx * nx) / 0.0048)) * bridgeEnv;
      const sideWallL = Math.exp(-(((nx + 0.125) * (nx + 0.125)) / 0.0052 + ((ny + 0.10) * (ny + 0.10)) / 0.018));
      const sideWallR = Math.exp(-(((nx - 0.125) * (nx - 0.125)) / 0.0052 + ((ny + 0.10) * (ny + 0.10)) / 0.018));
      const noseTip = Math.exp(-((nx * nx) / 0.0046 + ((ny + 0.188) * (ny + 0.188)) / 0.0044));
      const alarL = Math.exp(-(((nx + 0.092) * (nx + 0.092)) / 0.0024 + ((ny + 0.208) * (ny + 0.208)) / 0.0022));
      const alarR = Math.exp(-(((nx - 0.092) * (nx - 0.092)) / 0.0024 + ((ny + 0.208) * (ny + 0.208)) / 0.0022));
      const alarCreaseL = Math.exp(-(((nx + 0.132) * (nx + 0.132)) / 0.0014 + ((ny + 0.208) * (ny + 0.208)) / 0.0022));
      const alarCreaseR = Math.exp(-(((nx - 0.132) * (nx - 0.132)) / 0.0014 + ((ny + 0.208) * (ny + 0.208)) / 0.0022));
      const columella = Math.exp(-((nx * nx) / 0.0009 + ((ny + 0.224) * (ny + 0.224)) / 0.0012));
      const nostrilL = Math.exp(-(((nx + 0.052) * (nx + 0.052)) / 0.0008 + ((ny + 0.230) * (ny + 0.230)) / 0.0006));
      const nostrilR = Math.exp(-(((nx - 0.052) * (nx - 0.052)) / 0.0008 + ((ny + 0.230) * (ny + 0.230)) / 0.0006));

      z +=
        (bridgeRidge * 0.0112 +
          noseTip * 0.0142 +
          (alarL + alarR) * 0.0048 +
          columella * 0.0036 -
          nasionDip * 0.0016 -
          (sideWallL + sideWallR) * 0.0018 -
          (alarCreaseL + alarCreaseR) * 0.0016 -
          (nostrilL + nostrilR) * 0.0036) *
        frontF;
      y -= (noseTip * 0.0018 + columella * 0.0010) * frontF;

      // Delicate philtrum valley & twin ridges above Cupid's bow
      const philtrumValley = Math.exp(-((nx * nx) / 0.0016 + ((ny + 0.285) * (ny + 0.285)) / 0.0022));
      const philColL = Math.exp(-(((nx + 0.044) * (nx + 0.044)) / 0.0010 + ((ny + 0.292) * (ny + 0.292)) / 0.0022));
      const philColR = Math.exp(-(((nx - 0.044) * (nx - 0.044)) / 0.0010 + ((ny + 0.292) * (ny + 0.292)) / 0.0022));
      z += ((philColL + philColR) * 0.0015 - philtrumValley * 0.0022) * frontF;

      // Youthful raised proportional 3D sculpted Cupid's-bow lips (parting at ny = -0.365)
      const lipBowL = Math.exp(-(((nx + 0.056) * (nx + 0.056)) / 0.0105 + ((ny + 0.332) * (ny + 0.332)) / 0.0022));
      const lipBowR = Math.exp(-(((nx - 0.056) * (nx - 0.056)) / 0.0105 + ((ny + 0.332) * (ny + 0.332)) / 0.0022));
      const lipCenter = Math.exp(-((nx * nx) / 0.007 + ((ny + 0.342) * (ny + 0.342)) / 0.0018));
      const lipWings =
        Math.exp(-(((nx + 0.140) * (nx + 0.140)) / 0.007 + ((ny + 0.352) * (ny + 0.352)) / 0.0016)) +
        Math.exp(-(((nx - 0.140) * (nx - 0.140)) / 0.007 + ((ny + 0.352) * (ny + 0.352)) / 0.0016));
      const lipPart = Math.exp(-((nx * nx) / 0.036 + ((ny + 0.365) * (ny + 0.365)) / 0.00065));
      const lipCornerDimple =
        Math.exp(-(((nx + 0.220) * (nx + 0.220)) / 0.0022 + ((ny + 0.365) * (ny + 0.365)) / 0.0016)) +
        Math.exp(-(((nx - 0.220) * (nx - 0.220)) / 0.0022 + ((ny + 0.365) * (ny + 0.365)) / 0.0016));
      const lipLower = Math.exp(-((nx * nx) / 0.026 + ((ny + 0.404) * (ny + 0.404)) / 0.0036));
      z +=
        ((lipBowL + lipBowR) * 0.0062 +
          lipCenter * 0.0040 +
          lipWings * 0.0028 -
          lipPart * 0.0042 -
          lipCornerDimple * 0.0026 +
          lipLower * 0.0082) *
        frontF;
    }

    pos.setXYZ(i, x, y, z);

    // Exact front-centered cylindrical UV projection locked 1:1 to createFaceTexture()
    const azimuth = Math.atan2(nx, Math.max(0.14, nz));
    const u = Math.max(0.01, Math.min(0.99, 0.5 + azimuth / (Math.PI * 0.90)));
    const v = Math.max(0.01, Math.min(0.99, 0.50 + ny * 0.48));
    uv.setXY(i, u, v);
  }

  geo.computeVertexNormals();
  return attachWindWeight(geo, () => 0);
}

/**
 * Glossy 3D recessed eyeball strictly aligned behind the sculpted almond eye aperture.
 */
function buildSculptedEyeball(side: -1 | 1): THREE.BufferGeometry {
  const radius = 0.0195;
  const geo = new THREE.SphereGeometry(radius, 32, 24);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const uv = geo.attributes.uv as THREE.BufferAttribute;

  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const nx = x / radius;
    const ny = y / radius;
    const nz = z / radius;
    const cornea = nz > 0.70 ? Math.pow((nz - 0.70) / 0.30, 1.45) * 0.0018 : 0;
    pos.setXYZ(i, x, y, z + cornea);
    const u = Math.max(0.02, Math.min(0.98, 0.5 + nx * 0.58));
    const v = Math.max(0.02, Math.min(0.98, 0.5 + ny * 0.58));
    uv.setXY(i, u, v);
  }

  // Positioned cleanly inside deepened orbital hollow behind (nx = ±0.325, ny = +0.025)
  geo.translate(side * 0.0286, 0.0027, 0.0672);
  geo.computeVertexNormals();
  return attachWindWeight(geo, () => 0);
}

/**
 * Delicate curved 3D upper eyelash fan strip hugging the serene upper eyelid rim.
 */
function buildEyelashArch(side: -1 | 1): THREE.BufferGeometry {
  const pts = [
    new THREE.Vector3(side * 0.0155, 0.0012, 0.0870),
    new THREE.Vector3(side * 0.0235, 0.0074, 0.0878),
    new THREE.Vector3(side * 0.0332, 0.0076, 0.0846),
    new THREE.Vector3(side * 0.0405, 0.0052, 0.0798),
    new THREE.Vector3(side * 0.0442, 0.0058, 0.0768),
  ];
  return buildCurvedRibbonStrip(
    pts,
    (t) => 0.0024 + Math.sin(t * Math.PI) * 0.0020,
    () => 0,
    16,
    (t) => side * (-0.56 - t * 0.20),
    0.08,
  );
}

/**
 * Multi-contour sculpted 3D feminine ear tucked gracefully behind the cheekbones.
 */
function buildSculptedEar(side: -1 | 1): THREE.BufferGeometry {
  const geo = new THREE.SphereGeometry(0.0205, 18, 16);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i);
    let y = pos.getY(i);
    let z = pos.getZ(i);
    const nx = x / 0.0205;
    const ny = y / 0.0205;
    const nz = z / 0.0205;
    x *= 0.34;
    y *= 1.18;
    z *= 0.68;
    if (nx * side > 0.2 && ny > -0.4 && ny < 0.5 && Math.abs(nz) < 0.55) {
      x -= side * 0.0035;
    }
    if (ny < -0.25) {
      z *= 0.78;
    }
    pos.setXYZ(i, x, y, z);
  }
  geo.rotateY(side * -0.26);
  geo.translate(side * 0.088, -0.012, -0.010);
  geo.computeVertexNormals();
  return attachWindWeight(geo, () => 0);
}

/**
 * Seamless sculpted slender swan neck -> delicate collarbones (xương quai xanh) -> upper chest.
 */
function buildNeckAndCollarbones(): THREE.BufferGeometry {
  const profile = [
    new THREE.Vector2(0.142, 1.28),
    new THREE.Vector2(0.132, 1.355),
    new THREE.Vector2(0.088, 1.392),
    new THREE.Vector2(0.047, 1.422),
    new THREE.Vector2(0.0385, 1.466),
    new THREE.Vector2(0.0425, 1.532),
  ];
  const geo = new THREE.LatheGeometry(profile, 36);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i);
    const y = pos.getY(i);
    let z = pos.getZ(i);
    const lowerT = Math.max(0, Math.min(1, (1.425 - y) / 0.145));
    x *= 1.0 + lowerT * 0.18;
    z *= 1.0 - lowerT * 0.22;
    // Subtle graceful sternocleidomastoid & collarbone anatomy so neck never looks like a plain cylinder
    if (z > 0.0 && y > 1.415 && y < 1.505) {
      const scmT = Math.exp(-((Math.abs(x) - 0.022) * (Math.abs(x) - 0.022)) / 0.00028);
      const throatDip = Math.exp(-((x * x) / 0.00018 + ((y - 1.430) * (y - 1.430)) / 0.0004));
      z += scmT * 0.0022 - throatDip * 0.0032;
    }
    if (z > 0.01 && y > 1.345 && y < 1.416) {
      const clavY = Math.exp(-((y - 1.384) * (y - 1.384)) / 0.00018);
      const clavX = Math.exp(-((Math.abs(x) - 0.056) * (Math.abs(x) - 0.056)) / 0.0014);
      const hollow = Math.exp(-((x * x) / 0.0006 + ((y - 1.378) * (y - 1.378)) / 0.00025));
      z += clavY * clavX * 0.0085 - hollow * 0.0065;
    }
    pos.setXYZ(i, x, y, z);
  }
  geo.computeVertexNormals();
  return attachWindWeight(geo, () => 0);
}

/**
 * Continuous sculpted feminine silk bodice (slender waist -> bust -> smooth willow-sloped shoulders)
 * with subtle diagonal cloth tension folds.
 */
function buildSculptedBodice(): THREE.BufferGeometry {
  const profile = [
    new THREE.Vector2(0.136, 1.06),
    new THREE.Vector2(0.132, 1.12),
    new THREE.Vector2(0.145, 1.185),
    new THREE.Vector2(0.156, 1.245),
    new THREE.Vector2(0.154, 1.305),
    new THREE.Vector2(0.158, 1.352),
    new THREE.Vector2(0.136, 1.382),
    new THREE.Vector2(0.072, 1.404),
  ];
  const geo = new THREE.LatheGeometry(profile, 48);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i);
    const y = pos.getY(i);
    let z = pos.getZ(i);
    const ang = Math.atan2(x, z);

    x *= 1.08;
    z *= 0.76;

    // Sculpted feminine bust & graceful lumbar curve in back
    if (z > 0 && y > 1.14 && y < 1.33) {
      const bustY = Math.exp(-((y - 1.240) * (y - 1.240)) / 0.0038);
      const bustX = Math.exp(-((Math.abs(x) - 0.068) * (Math.abs(x) - 0.068)) / 0.0034);
      z += bustY * bustX * 0.036;
    }
    if (z < 0 && y > 1.08 && y < 1.24) {
      const backCurve = Math.exp(-((y - 1.15) * (y - 1.15)) / 0.004);
      z += backCurve * 0.014;
    }

    // Open front V-neckline drop cleanly revealing sculpted collarbones & ivory under-collar
    if (z > 0.04 && y > 1.335) {
      const centerV = Math.exp(-((x * x) / 0.0022));
      const topT = Math.min(1, (y - 1.335) / 0.07);
      pos.setXYZ(i, x, y - centerV * topT * 0.062, z);
      continue;
    }

    // Subtle organic silk waist creases radiating near high-waist sash
    const waistFolds = Math.exp(-((y - 1.13) * (y - 1.13)) / 0.0035) * Math.sin(ang * 14.0 + y * 35.0) * 0.0025;
    const r = Math.max(1e-4, Math.hypot(x, z));
    x += (x / r) * waistFolds;
    z += (z / r) * waistFolds;

    pos.setXYZ(i, x, y, z);
  }
  geo.computeVertexNormals();
  return attachWindWeight(geo, () => 0);
}

/**
 * Ornate 8-Petal Scalloped Silk Cloud Collar (Vân Kiên — 雲肩) draping gracefully over her shoulders,
 * upper chest, and upper back with gold-piped scalloped rim and 16 dangling pearl-tassel pendants.
 */
function buildCloudCollarEnsemble(): {
  cloudCollar: THREE.BufferGeometry;
  cloudCollarTrim: THREE.BufferGeometry;
  cloudCollarPearls: THREE.BufferGeometry;
  cloudCollarTassels: THREE.BufferGeometry;
} {
  const segU = 72;
  const segV = 14;
  const positions: number[] = [];
  const uvs: number[] = [];
  const windWeights: number[] = [];
  const indices: number[] = [];

  const evalPoint = (u: number, v: number): THREE.Vector3 => {
    const theta = u * Math.PI * 2; // 0 = +Z front, PI/2 = +X right shoulder, PI = -Z back
    const sinT = Math.sin(theta);
    const cosT = Math.cos(theta);

    // 8 scalloped cloud-petal lobes, gently shorter across the front V-neckline so Giao Lĩnh shows crisply!
    const frontClearance = Math.max(0, cosT);
    const scallop = 0.5 + 0.5 * Math.cos(theta * 8.0);
    const maxReach =
      (0.152 + 0.064 * Math.abs(sinT) + 0.025 * Math.max(0, -cosT) - 0.042 * Math.pow(frontClearance, 3.0)) *
      (0.86 + 0.16 * scallop);

    const rInner = 0.078;
    const r = rInner + v * maxReach;
    const x = sinT * r * 1.08;
    const z = cosT * r * 0.84;

    // Conforms gracefully over sloped feminine shoulders & bust contour
    const drop = Math.pow(v, 1.35) * (0.145 + 0.032 * scallop) + Math.abs(sinT) * v * 0.025;
    const bustLift = cosT > 0.2 ? Math.exp(-((v - 0.65) * (v - 0.65)) / 0.18) * cosT * 0.022 : 0;
    const y = 1.406 - drop + bustLift * 0.35;
    const zFinal = z + bustLift;
    return new THREE.Vector3(x, y, zFinal);
  };

  for (let iv = 0; iv <= segV; iv++) {
    const v = iv / segV;
    for (let iu = 0; iu <= segU; iu++) {
      const u = iu / segU;
      const p = evalPoint(u, v);
      positions.push(p.x, p.y, p.z);
      uvs.push(u, v);
      windWeights.push(Math.pow(v, 2.2) * 0.18);
    }
  }

  const stride = segU + 1;
  for (let iv = 0; iv < segV; iv++) {
    for (let iu = 0; iu < segU; iu++) {
      const a = iv * stride + iu;
      const b = a + 1;
      const c = a + stride;
      const d = c + 1;
      indices.push(a, c, b, b, c, d);
    }
  }

  const cloudCollar = new THREE.BufferGeometry();
  cloudCollar.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  cloudCollar.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  cloudCollar.setAttribute('aWindWeight', new THREE.Float32BufferAttribute(windWeights, 1));
  cloudCollar.setIndex(indices);
  cloudCollar.computeVertexNormals();

  // Raised golden piping bead tube hugging the scalloped outer perimeter of the Vân Kiên
  const rimPts: THREE.Vector3[] = [];
  for (let i = 0; i <= 64; i++) {
    rimPts.push(evalPoint(i / 64, 1.0));
  }
  const rimCurve = new THREE.CatmullRomCurve3(rimPts, true);
  const cloudCollarTrim = attachWindWeight(
    new THREE.TubeGeometry(rimCurve, 84, 0.0045, 8, true),
    () => 0.18,
  );

  // Glowing freshwater pearl beads & crimson silk mini-tassels hanging from the 8 scalloped lobe tips
  const pearlParts: THREE.BufferGeometry[] = [];
  const tasselParts: THREE.BufferGeometry[] = [];
  for (let lobe = 0; lobe < 8; lobe++) {
    const uTip = lobe / 8;
    const tip = evalPoint(uTip, 1.0);
    // Pearl drop at lobe tip
    const pearl = new THREE.SphereGeometry(0.0068, 10, 8);
    pearl.translate(tip.x, tip.y - 0.010, tip.z);
    pearlParts.push(attachWindWeight(pearl, () => 0.22));
    // Crimson silk mini-tassel beneath pearl
    const tassel = new THREE.ConeGeometry(0.0072, 0.036, 8);
    tassel.translate(tip.x, tip.y - 0.034, tip.z);
    tasselParts.push(attachWindWeight(tassel, (_x, y) => Math.min(0.45, Math.max(0.18, (tip.y - y) * 8.0))));

    // Secondary smaller pearl in valley between lobes
    const mid = evalPoint((lobe + 0.5) / 8, 1.0);
    const p2 = new THREE.SphereGeometry(0.0052, 8, 8);
    p2.translate(mid.x, mid.y - 0.008, mid.z);
    pearlParts.push(attachWindWeight(p2, () => 0.18));
  }

  return {
    cloudCollar,
    cloudCollarTrim,
    cloudCollarPearls: mergeSimpleGeos(pearlParts),
    cloudCollarTassels: mergeSimpleGeos(tasselParts),
  };
}

/**
 * Crisp overlapping V-shaped Cross-Collar (Cổ Giao Lĩnh) lying flush over bodice front.
 */
function buildFlatCollarBand(pts: THREE.Vector3[], width: number): THREE.BufferGeometry {
  const curve = new THREE.CatmullRomCurve3(pts);
  const segs = 24;
  const positions: number[] = [];
  const uvs: number[] = [];
  const windWeights: number[] = [];
  const indices: number[] = [];
  const pt = new THREE.Vector3();
  const tangent = new THREE.Vector3();
  const outDir = new THREE.Vector3();
  const side = new THREE.Vector3();

  for (let i = 0; i <= segs; i++) {
    const t = i / segs;
    curve.getPoint(t, pt);
    curve.getTangent(t, tangent).normalize();
    outDir.set(pt.x * 2.2, 0.28, Math.max(0.18, pt.z * 3.8)).normalize();
    side.crossVectors(outDir, tangent).normalize();
    const halfW = width * 0.5;
    const lift = 0.004;
    positions.push(
      pt.x - side.x * halfW,
      pt.y - side.y * halfW,
      pt.z - side.z * halfW,
      pt.x + outDir.x * lift,
      pt.y + outDir.y * lift,
      pt.z + outDir.z * lift,
      pt.x + side.x * halfW,
      pt.y + side.y * halfW,
      pt.z + side.z * halfW,
    );
    uvs.push(0, t, 0.5, t, 1, t);
    windWeights.push(0, 0, 0);
  }

  for (let i = 0; i < segs; i++) {
    const row = i * 3;
    const next = (i + 1) * 3;
    indices.push(row, next, row + 1, row + 1, next, next + 1);
    indices.push(row + 1, next + 1, row + 2, row + 2, next + 1, next + 2);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setAttribute('aWindWeight', new THREE.Float32BufferAttribute(windWeights, 1));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Articulated 5-Finger Sculpted Feminine Hand:
 *   - 'orchid': graceful classical Lan Hoa Chỉ (orchid-finger poise)
 *   - 'fan': delicately curled fingers gripping the painted silk fan handle
 */
function buildSculptedHand(side: -1 | 1, pose: 'orchid' | 'fan'): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];

  // Slender sculpted palm
  const palm = new THREE.SphereGeometry(0.025, 16, 14);
  palm.scale(0.84, 1.25, 0.44);
  palm.translate(0, -0.024, 0.004);
  parts.push(attachWindWeight(palm, () => 0));

  // Delicate curved thumb
  const thumbPts =
    pose === 'fan'
      ? [
          new THREE.Vector3(-side * 0.016, -0.016, 0.008),
          new THREE.Vector3(-side * 0.024, -0.036, 0.024),
          new THREE.Vector3(-side * 0.014, -0.052, 0.036),
        ]
      : [
          new THREE.Vector3(-side * 0.016, -0.016, 0.006),
          new THREE.Vector3(-side * 0.024, -0.036, 0.018),
          new THREE.Vector3(-side * 0.012, -0.055, 0.022),
        ];
  parts.push(
    buildTaperedSplineTube(
      thumbPts,
      (t) => 0.0062 * (1 - t * 0.36),
      () => 0,
      10,
      8,
      true,
    ),
  );

  // 4 slender tapering sculpted fingers (index, middle, ring, pinky)
  const fingerOffsets = [
    { x: -side * 0.015, len: 0.056, curl: pose === 'fan' ? 0.038 : 0.010, splay: -side * 0.008 },
    { x: -side * 0.004, len: 0.062, curl: pose === 'fan' ? 0.042 : 0.028, splay: -side * 0.002 },
    { x: side * 0.006, len: 0.057, curl: pose === 'fan' ? 0.040 : 0.026, splay: side * 0.004 },
    { x: side * 0.015, len: 0.046, curl: pose === 'fan' ? 0.034 : 0.008, splay: side * 0.012 },
  ];

  for (const f of fingerOffsets) {
    const fPts = [
      new THREE.Vector3(f.x, -0.045, 0.004),
      new THREE.Vector3(f.x + f.splay * 0.5, -0.045 - f.len * 0.52, 0.008 + f.curl * 0.55),
      new THREE.Vector3(f.x + f.splay, -0.045 - f.len, 0.004 + f.curl),
    ];
    parts.push(
      buildTaperedSplineTube(
        fPts,
        (t) => 0.0052 * (1 - t * 0.38),
        () => 0,
        10,
        8,
        true,
      ),
    );
  }

  return mergeSimpleGeos(parts);
}

/**
 * Gravity-Draped Wide Historical Silk Sleeve (Quảng Tụ — 廣袖):
 * Follows the exact curved arm spline from shoulder -> elbow -> wrist while hanging
 * STRICTLY DOWNWARD along world -Y gravity in deep sculpted vertical silk folds!
 * Completely eliminates any forward-sticking "scissor" artifact!
 */
function buildGravityDrapedWideSleeve(
  armPoints: THREE.Vector3[],
  side: -1 | 1,
  isOuterVeil: boolean,
): THREE.BufferGeometry {
  const curve = new THREE.CatmullRomCurve3(armPoints);
  const segV = 24; // along arm length from shoulder (0) to cuff/wrist (1)
  const segU = 32; // around sleeve circumference
  const positions: number[] = [];
  const uvs: number[] = [];
  const windWeights: number[] = [];
  const indices: number[] = [];

  const pt = new THREE.Vector3();
  const tang = new THREE.Vector3();
  const worldUp = new THREE.Vector3(0, 1, 0);
  const lateral = new THREE.Vector3();
  const localUp = new THREE.Vector3();

  for (let iv = 0; iv <= segV; iv++) {
    const v = iv / segV;
    curve.getPoint(v, pt);
    curve.getTangent(v, tang).normalize();

    // Construct gravity-aligned frame so localUp ALWAYS points upward (+Y) and sleeve hangs straight DOWN!
    lateral.crossVectors(tang, worldUp);
    if (lateral.lengthSq() < 1e-4) {
      lateral.set(side, 0, 0);
    } else {
      lateral.normalize();
    }
    localUp.crossVectors(lateral, tang).normalize();
    if (localUp.y < 0) localUp.negate();

    const baseRad = (isOuterVeil ? 0.056 : 0.046) + v * (isOuterVeil ? 0.048 : 0.036);
    // Generous, elegant vertical gravity drape pouch beneath forearm & wrist
    const drapeDepth =
      (Math.sin(Math.pow(v, 0.85) * Math.PI * 0.88) * 0.34 + v * v * 0.24) *
      (isOuterVeil ? 1.16 : 0.94);

    for (let iu = 0; iu <= segU; iu++) {
      const u = iu / segU;
      const theta = u * Math.PI * 2;
      const cosT = Math.cos(theta); // side-to-side around arm
      const sinT = Math.sin(theta); // +1 = top of arm, -1 = bottom hanging drape

      const bottomMask = Math.pow(Math.max(0, -sinT), 1.35);
      // Natural vertical gravity pleats along the bottom hanging silk curtain
      const pleatWave = Math.sin(u * Math.PI * 10.0 + v * 5.0) * 0.016 * bottomMask * v;
      const widthFlare = baseRad * (1.0 + bottomMask * (isOuterVeil ? 0.72 : 0.52) * v);

      const x =
        pt.x +
        lateral.x * (cosT * widthFlare + pleatWave) +
        localUp.x * (sinT * baseRad) +
        side * bottomMask * v * 0.025;
      const y =
        pt.y +
        lateral.y * (cosT * widthFlare) +
        localUp.y * (sinT * baseRad) -
        bottomMask * drapeDepth; // STRICTLY VERTICAL WORLD -Y GRAVITY DRAPE!
      const z =
        pt.z +
        lateral.z * (cosT * widthFlare + pleatWave) +
        localUp.z * (sinT * baseRad) -
        bottomMask * v * 0.045; // slight gentle breeze sweep backward

      positions.push(x, y, z);
      uvs.push(u, 1 - v);
      windWeights.push(Math.min(1, bottomMask * (isOuterVeil ? 0.92 : 0.68) * v + v * v * 0.20));
    }
  }

  const stride = segU + 1;
  for (let iv = 0; iv < segV; iv++) {
    for (let iu = 0; iu < segU; iu++) {
      const a = iv * stride + iu;
      const b = a + 1;
      const c = a + stride;
      const d = c + 1;
      indices.push(a, c, b, b, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setAttribute('aWindWeight', new THREE.Float32BufferAttribute(windWeights, 1));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * 96-Segment Deep 3D Knife-Pleated Sơn Thủy Watercolor Silk Skirt
 */
function buildPleatedSilkSkirt(): THREE.BufferGeometry {
  const profile: THREE.Vector2[] = [
    new THREE.Vector2(0.49, 0.020),
    new THREE.Vector2(0.44, 0.14),
    new THREE.Vector2(0.365, 0.34),
    new THREE.Vector2(0.295, 0.58),
    new THREE.Vector2(0.238, 0.82),
    new THREE.Vector2(0.186, 1.00),
    new THREE.Vector2(0.142, 1.13),
  ];
  const geo = new THREE.LatheGeometry(profile, 96);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const uv = geo.attributes.uv as THREE.BufferAttribute;

  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i);
    const y = pos.getY(i);
    let z = pos.getZ(i);

    const ang = Math.atan2(x, z);
    const heightNorm = Math.max(0, Math.min(1, (y - 0.020) / (1.13 - 0.020)));
    const hemFactor = 1.0 - heightNorm;

    x *= 1.06;
    z *= 0.88;
    // Graceful poetic rear train flare
    if (z < 0) {
      z -= hemFactor * hemFactor * 0.11;
    }

    // Crisp 3D knife-pleats + soft organic cloth billows
    const knifePleat = Math.sin(ang * 28.0) * 0.011 * (0.25 + 0.75 * hemFactor);
    const macroBillow = Math.cos(ang * 8.0 + 0.7) * 0.016 * hemFactor * hemFactor;
    const r = Math.max(1e-4, Math.hypot(x, z));
    x += (x / r) * (knifePleat + macroBillow);
    z += (z / r) * (knifePleat + macroBillow);

    pos.setXYZ(i, x, y, z);
    uv.setXY(i, (ang / (Math.PI * 2) + 1) % 1, heightNorm);
  }

  geo.computeVertexNormals();
  return attachWindWeight(geo, (_x, y) => {
    const t = Math.max(0, Math.min(1, (1.06 - y) / 1.04));
    return t * t * 0.72;
  });
}

/**
 * Translucent Sheer Chiffon Petal-Split Overskirt (Sa Quần) floating lightly outside the pleated skirt.
 */
function buildSheerChiffonOverskirt(): THREE.BufferGeometry {
  const panels: THREE.BufferGeometry[] = [];
  const panelCount = 6;

  for (let p = 0; p < panelCount; p++) {
    const centerAng = ((p + 0.5) / panelCount) * Math.PI * 2;
    const span = (Math.PI * 2) / panelCount * 0.94;
    const segU = 12;
    const segV = 16;
    const positions: number[] = [];
    const uvs: number[] = [];
    const winds: number[] = [];
    const indices: number[] = [];

    for (let iv = 0; iv <= segV; iv++) {
      const v = iv / segV; // 0 = waist, 1 = petal hem
      const y = 1.11 - v * 0.94;
      const rBase = 0.156 + Math.pow(v, 1.18) * 0.375;

      for (let iu = 0; iu <= segU; iu++) {
        const u = iu / segU;
        const edgeFade = Math.sin(u * Math.PI);
        // Rounded lotus-petal hem lift at panel edges
        const petalY = y + Math.pow(1 - edgeFade, 1.6) * v * 0.16;
        const ang = centerAng + (u - 0.5) * span;
        const ripple = Math.sin(u * Math.PI * 3.0 + p) * 0.018 * v * v;
        const r = rBase + ripple;
        const x = Math.sin(ang) * r * 1.07;
        let z = Math.cos(ang) * r * 0.90;
        if (z < 0) z -= v * v * 0.12;

        positions.push(x, petalY, z);
        uvs.push(u, 1 - v);
        winds.push(Math.pow(v, 1.45) * 1.05);
      }
    }

    const stride = segU + 1;
    for (let iv = 0; iv < segV; iv++) {
      for (let iu = 0; iu < segU; iu++) {
        const a = iv * stride + iu;
        const b = a + 1;
        const c = a + stride;
        const d = c + 1;
        indices.push(a, c, b, b, c, d);
      }
    }

    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    g.setAttribute('aWindWeight', new THREE.Float32BufferAttribute(winds, 1));
    g.setIndex(indices);
    g.computeVertexNormals();
    panels.push(g);
  }

  return mergeSimpleGeos(panels);
}

export function createLakesideNpcGeometries(): LakesideNpcGeometries {
  // 1. Anatomically sculpted 96x72 head, recessed glossy 3D eyeballs, 3D eyelash arches & sculpted ears
  const head = buildSculptedAsianHead();
  const eyeLeft = buildSculptedEyeball(-1);
  const eyeRight = buildSculptedEyeball(1);
  const eyelashesLeft = buildEyelashArch(-1);
  const eyelashesRight = buildEyelashArch(1);
  const earLeft = buildSculptedEar(-1);
  const earRight = buildSculptedEar(1);

  // Multi-tier Gold Filigree, Pearl & Translucent Emerald Jade Drop Earrings tucked cleanly under refined ears
  const erGold: THREE.BufferGeometry[] = [];
  const erPearl: THREE.BufferGeometry[] = [];
  const erJade: THREE.BufferGeometry[] = [];
  for (const s of [-1, 1] as const) {
    const ex = s * 0.089;
    const hook = new THREE.TorusGeometry(0.005, 0.0014, 6, 12);
    hook.translate(ex, -0.042, -0.008);
    erGold.push(attachWindWeight(hook, () => 0.06));
    const link = new THREE.CylinderGeometry(0.0012, 0.0012, 0.022, 6);
    link.translate(ex, -0.056, -0.008);
    erGold.push(attachWindWeight(link, () => 0.14));
    const pBead = new THREE.SphereGeometry(0.0062, 10, 8);
    pBead.translate(ex, -0.048, -0.008);
    erPearl.push(attachWindWeight(pBead, () => 0.12));
    const jDrop = new THREE.SphereGeometry(0.0082, 12, 10);
    jDrop.scale(0.62, 1.55, 0.62);
    jDrop.translate(ex, -0.072, -0.008);
    erJade.push(attachWindWeight(jDrop, () => 0.24));
  }
  const earringGold = mergeSimpleGeos(erGold);
  const earringPearl = mergeSimpleGeos(erPearl);
  const earringJade = mergeSimpleGeos(erJade);

  // 2. SLEEK LUSH CLASSICAL SILK HAIRSTYLE (head-hugging silhouette + smooth rounded 3D spline locks!)
  const hairCapRaw = new THREE.SphereGeometry(0.104, 48, 36);
  const hcPos = hairCapRaw.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < hcPos.count; i++) {
    let x = hcPos.getX(i) * 0.875;
    let y = hcPos.getY(i) * 1.075;
    let z = hcPos.getZ(i) * 0.945;
    // Graceful natural heart-arched forehead hairline hugging cranium cleanly (no oversized helmet!)
    const faceWindow = Math.max(0, 1.0 - Math.abs(x) / 0.080);
    if (z > -0.01 && y < 0.072) {
      const dropT = Math.min(1, (0.072 - y) / 0.110);
      z -= dropT * faceWindow * 0.112;
    }
    if (z < -0.01) {
      z -= 0.014;
      y += 0.006;
    }
    hcPos.setXYZ(i, x, y, z);
  }
  hairCapRaw.computeVertexNormals();
  const hairBase = attachWindWeight(hairCapRaw, () => 0);

  // Delicate forehead curtain wisps built as smooth rounded tapered 3D strands (zero jagged ribbon edges!)
  const wispParts: THREE.BufferGeometry[] = [];
  for (const s of [-1, 1] as const) {
    // Graceful parted curtain bang arching smoothly across upper forehead into temple
    wispParts.push(
      buildTaperedSplineTube(
        [
          new THREE.Vector3(s * 0.005, 0.094, 0.064),
          new THREE.Vector3(s * 0.036, 0.074, 0.078),
          new THREE.Vector3(s * 0.062, 0.042, 0.064),
          new THREE.Vector3(s * 0.076, -0.004, 0.036),
        ],
        (t) => Math.max(0.0014, (0.0095 - t * 0.0075) * (0.85 + 0.25 * Math.sin(t * Math.PI))),
        (t) => t * 0.08,
        16,
        10,
        true,
      ),
    );
    // Subtle cheek-hugging delicate lock curving softly behind the jawline
    wispParts.push(
      buildTaperedSplineTube(
        [
          new THREE.Vector3(s * 0.072, 0.028, 0.032),
          new THREE.Vector3(s * 0.078, -0.028, 0.020),
          new THREE.Vector3(s * 0.072, -0.086, 0.002),
          new THREE.Vector3(s * 0.066, -0.140, -0.016),
        ],
        (t) => Math.max(0.0012, 0.0082 * Math.pow(1 - t * 0.86, 1.2)),
        (t) => t * t * 0.22,
        16,
        10,
        true,
      ),
    );
  }
  const hairForeheadWisps = mergeSimpleGeos(wispParts);

  // Sleek center-parted temple waves hugging naturally around temples + silky rounded shoulder-draping locks
  const sweepParts: THREE.BufferGeometry[] = [];
  for (const s of [-1, 1] as const) {
    // Primary sleek center-parted temple wave hugging close to the oval cranium (zero puffy helmet!)
    sweepParts.push(
      buildTaperedSplineTube(
        [
          new THREE.Vector3(s * 0.006, 0.100, 0.052),
          new THREE.Vector3(s * 0.048, 0.080, 0.056),
          new THREE.Vector3(s * 0.078, 0.030, 0.024),
          new THREE.Vector3(s * 0.082, -0.036, -0.014),
          new THREE.Vector3(s * 0.076, -0.112, -0.036),
        ],
        (t, th) => (0.0135 + Math.sin(t * Math.PI) * 0.0048) * (1 + 0.08 * Math.sin(th * 6)),
        (t) => Math.max(0, t - 0.5) * 0.16,
        20,
        14,
        true,
      ),
    );
    // Graceful silky 3D rounded shoulder lock curving gently behind jaw & forward over shoulder onto Vân Kiên
    sweepParts.push(
      buildTaperedSplineTube(
        [
          new THREE.Vector3(s * 0.076, 0.006, -0.018),
          new THREE.Vector3(s * 0.088, -0.078, -0.012),
          new THREE.Vector3(s * 0.104, -0.172, 0.028),
          new THREE.Vector3(s * 0.108, -0.270, 0.076),
          new THREE.Vector3(s * 0.098, -0.358, 0.092),
        ],
        (t, th) => Math.max(0.0014, (0.0125 * Math.pow(1 - t * 0.86, 1.15)) * (1 + 0.08 * Math.sin(th * 5))),
        (t) => Math.pow(t, 1.45) * 0.34,
        22,
        12,
        true,
      ),
    );
  }
  const hairTempleSweeps = mergeSimpleGeos(sweepParts);

  // Sculpted Ribbed Braided Cloud Chignon (Phi Tiên Kế — strand-grooved tubes & sculpted topknot!)
  const chignonParts: THREE.BufferGeometry[] = [];
  // Central braided topknot bun with spiral strand ribs
  const topBun = new THREE.SphereGeometry(0.066, 36, 26);
  const tbPos = topBun.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < tbPos.count; i++) {
    let x = tbPos.getX(i) * 1.08;
    let y = tbPos.getY(i) * 0.92;
    let z = tbPos.getZ(i) * 0.96;
    const ang = Math.atan2(x, z);
    const rib = Math.sin(ang * 14.0 + y * 55.0) * 0.0032;
    const r = Math.max(1e-4, Math.hypot(x, z));
    x += (x / r) * rib;
    z += (z / r) * rib;
    tbPos.setXYZ(i, x, y, z);
  }
  topBun.translate(0, 0.170, -0.020);
  topBun.computeVertexNormals();
  chignonParts.push(attachWindWeight(topBun, () => 0));

  // Sculpted twin ribbed Phi Tiên Kế soaring cloud loops + lower twisted nape braid
  for (const s of [-1, 1] as const) {
    chignonParts.push(
      buildTaperedSplineTube(
        [
          new THREE.Vector3(s * 0.022, 0.130, -0.015),
          new THREE.Vector3(s * 0.105, 0.184, -0.022),
          new THREE.Vector3(s * 0.124, 0.118, -0.036),
          new THREE.Vector3(s * 0.062, 0.080, -0.038),
          new THREE.Vector3(s * 0.022, 0.102, -0.030),
        ],
        (t, th) => (0.021 + Math.sin(t * Math.PI) * 0.009) * (1 + 0.14 * Math.sin(th * 8 + t * 12)),
        () => 0,
        24,
        14,
      ),
    );
    // Secondary upper delicate loop wing
    chignonParts.push(
      buildTaperedSplineTube(
        [
          new THREE.Vector3(s * 0.016, 0.168, -0.022),
          new THREE.Vector3(s * 0.072, 0.214, -0.030),
          new THREE.Vector3(s * 0.088, 0.166, -0.042),
          new THREE.Vector3(s * 0.032, 0.138, -0.034),
        ],
        (t, th) => (0.015 + Math.sin(t * Math.PI) * 0.005) * (1 + 0.14 * Math.sin(th * 6)),
        () => 0,
        18,
        10,
      ),
    );
  }
  const hairChignon = mergeSimpleGeos(chignonParts);

  // 14 Multi-Tier Flowing S-Curved Back Hair Tresses (inner volume + outer flowing wind locks!)
  const backStrands: THREE.BufferGeometry[] = [];
  for (let tier = 0; tier < 2; tier++) {
    const count = tier === 0 ? 7 : 7;
    for (let k = 0; k < count; k++) {
      const s = k - (count - 1) * 0.5;
      const xOff = s * (tier === 0 ? 0.030 : 0.034);
      const zOff = tier === 0 ? -0.102 : -0.118;
      const lenDrop = (tier === 0 ? 0.72 : 0.64) - Math.abs(s) * 0.052;
      const waveSign = k % 2 === 0 ? 1 : -1;
      backStrands.push(
        buildCurvedRibbonStrip(
          [
            new THREE.Vector3(xOff * 0.65, 0.068, zOff),
            new THREE.Vector3(xOff * 1.08 + waveSign * 0.012, -0.14, zOff - 0.036 - Math.abs(s) * 0.004),
            new THREE.Vector3(xOff * 1.38 - waveSign * 0.016, -0.40, zOff - 0.062),
            new THREE.Vector3(xOff * 1.56 + waveSign * 0.014, -lenDrop, zOff - 0.105 - tier * 0.025),
          ],
          (t) => (tier === 0 ? 0.062 : 0.048) * (1 - t * 0.45),
          (t) => Math.pow(t, 1.45) * (tier === 0 ? 0.68 : 0.92),
          22,
          (t) => waveSign * t * 0.25,
          0.18,
        ),
      );
    }
  }
  const hairBackCascade = mergeSimpleGeos(backStrands);

  // Crimson-gold silk ribbon wrapped neatly around base of chignon
  const rWrap = new THREE.TorusGeometry(0.064, 0.009, 10, 32);
  rWrap.rotateX(Math.PI * 0.5);
  rWrap.translate(0, 0.132, -0.018);
  const hairRibbonWrap = attachWindWeight(rWrap, () => 0);

  // 3. ORNATE GOLDEN PHOENIX/CLOUD CROWN TIARA, DUAL JADE LOTUS HAIRPINS & 4 SWAYING BUYAO DROPS
  const crownGold: THREE.BufferGeometry[] = [];
  const crownPearls: THREE.BufferGeometry[] = [];
  const crownJade: THREE.BufferGeometry[] = [];

  // Tiered golden filigree tiara arches resting cleanly at front of topknot
  const tiaraBase = new THREE.TorusGeometry(0.054, 0.0055, 10, 28, Math.PI * 0.84);
  tiaraBase.rotateZ(Math.PI * 0.08);
  tiaraBase.translate(0, 0.120, 0.054);
  crownGold.push(attachWindWeight(tiaraBase, () => 0));

  const tiaraUpper = new THREE.TorusGeometry(0.040, 0.0042, 8, 24, Math.PI * 0.72);
  tiaraUpper.rotateZ(Math.PI * 0.14);
  tiaraUpper.translate(0, 0.142, 0.050);
  crownGold.push(attachWindWeight(tiaraUpper, () => 0));

  // 5 ornate sculpted filigree golden crown spires + inlaid pearls + center jade cabochon
  for (let b = -2; b <= 2; b++) {
    const absB = Math.abs(b);
    const spire = new THREE.ConeGeometry(0.008 - absB * 0.001, 0.036 - absB * 0.006, 8);
    spire.rotateZ(-b * 0.18);
    spire.translate(b * 0.019, 0.165 - absB * 0.009, 0.056 - absB * 0.007);
    crownGold.push(attachWindWeight(spire, () => 0));

    const pTop = new THREE.SphereGeometry(0.0065 - absB * 0.0008, 10, 8);
    pTop.translate(b * 0.021, 0.184 - absB * 0.012, 0.058 - absB * 0.007);
    crownPearls.push(attachWindWeight(pTop, () => 0));

    const pLow = new THREE.SphereGeometry(0.0055, 10, 8);
    pLow.translate(b * 0.017, 0.144 - absB * 0.006, 0.060 - absB * 0.006);
    crownPearls.push(attachWindWeight(pLow, () => 0));
  }
  const centerGem = new THREE.SphereGeometry(0.011, 12, 10);
  centerGem.scale(0.85, 1.25, 0.55);
  centerGem.translate(0, 0.160, 0.062);
  crownJade.push(attachWindWeight(centerGem, () => 0));

  // Dual Ornate Gold Hairpins (Trâm Cài) piercing both sides of cloud chignon with 12-petal carved jade lotuses
  for (const s of [-1, 1] as const) {
    const shaft = new THREE.CylinderGeometry(0.0026, 0.0044, 0.28, 10);
    shaft.rotateZ(s * -0.96);
    shaft.rotateY(s * 0.22);
    shaft.translate(s * 0.022, 0.172, -0.016);
    crownGold.push(attachWindWeight(shaft, () => 0));

    const fx = s * 0.132;
    const fy = 0.236;
    const fz = 0.006;
    // Outer + inner 6-petal carved emerald jade lotus blossom
    for (let ring = 0; ring < 2; ring++) {
      for (let p = 0; p < 6; p++) {
        const a = (p / 6) * Math.PI * 2 + ring * 0.52;
        const pet = new THREE.SphereGeometry(ring === 0 ? 0.0135 : 0.0095, 10, 8);
        pet.scale(0.45, 1.38, 0.30);
        pet.rotateZ(a);
        const rad = ring === 0 ? 0.013 : 0.008;
        pet.translate(fx + Math.cos(a) * rad, fy + Math.sin(a) * rad, fz + ring * 0.004);
        crownJade.push(attachWindWeight(pet, () => 0));
      }
    }
    const stamen = new THREE.SphereGeometry(0.006, 10, 8);
    stamen.translate(fx, fy, fz + 0.008);
    crownGold.push(attachWindWeight(stamen, () => 0));
  }
  const hairCrownGold = mergeSimpleGeos(crownGold);
  const hairCrownPearls = mergeSimpleGeos(crownPearls);
  const hairCrownJade = mergeSimpleGeos(crownJade);

  // 4 Multi-Tier Swaying Buyao (Bộ Diêu) Gold & Pearl Tassel Chains hanging from both hairpins
  const buyaoGold: THREE.BufferGeometry[] = [];
  const buyaoPearls: THREE.BufferGeometry[] = [];
  for (const s of [-1, 1] as const) {
    for (let d = 0; d < 2; d++) {
      const ox = s * (0.128 + d * 0.016);
      const dropLen = d === 0 ? 0.095 : 0.068;
      const chain = new THREE.CylinderGeometry(0.0014, 0.0014, dropLen, 6);
      chain.translate(ox, 0.228 - dropLen * 0.5, 0.008);
      buyaoGold.push(attachWindWeight(chain, (_x, y) => Math.max(0, (0.228 - y) * 3.8)));

      for (let k = 1; k <= 2; k++) {
        const py = 0.228 - (k / 2) * dropLen;
        const pearl = new THREE.SphereGeometry(k === 2 ? 0.0068 : 0.0048, 10, 8);
        pearl.translate(ox, py, 0.008);
        buyaoPearls.push(attachWindWeight(pearl, () => k * 0.22));
      }
    }
  }
  const hairpinBuyaoGold = mergeSimpleGeos(buyaoGold);
  const hairpinBuyaoPearls = mergeSimpleGeos(buyaoPearls);

  // 4. SEAMLESS NECK/COLLARBONES, SCULPTED BODICE, 8-PETAL VÂN KIÊN CLOUD COLLAR & GIAO LĨNH LAPEL
  const upperTorsoSkin = buildNeckAndCollarbones();
  const bodice = buildSculptedBodice();
  const { cloudCollar, cloudCollarTrim, cloudCollarPearls, cloudCollarTassels } =
    buildCloudCollarEnsemble();

  // Iconic Crimson-Gold Trimmed Cross-Collar (Cổ Giao Lĩnh — crisp flat overlapping Y lapel)
  const collarLeft = buildFlatCollarBand(
    [
      new THREE.Vector3(-0.074, 1.404, 0.006),
      new THREE.Vector3(-0.070, 1.366, 0.104),
      new THREE.Vector3(-0.014, 1.288, 0.156),
      new THREE.Vector3(0.068, 1.176, 0.152),
    ],
    0.040,
  );
  const collarRight = buildFlatCollarBand(
    [
      new THREE.Vector3(0.074, 1.404, 0.006),
      new THREE.Vector3(0.070, 1.366, 0.106),
      new THREE.Vector3(0.012, 1.290, 0.161),
      new THREE.Vector3(-0.064, 1.180, 0.156),
    ],
    0.040,
  );
  const innerCollar = mergeSimpleGeos([collarLeft, collarRight]);

  // 5. HIGH-WAIST IMPERIAL BROCADE CORSET (YÊU PHONG), 3D GOLD CLOUD BUCKLE, SILK BOW & NGỌC BỘI
  const sashProfile = [
    new THREE.Vector2(0.158, 1.058),
    new THREE.Vector2(0.148, 1.120),
    new THREE.Vector2(0.155, 1.186),
  ];
  const sashRaw = new THREE.LatheGeometry(sashProfile, 48);
  sashRaw.scale(1.09, 1.0, 0.80);
  sashRaw.computeVertexNormals();
  const waistSash = attachWindWeight(sashRaw, () => 0);

  // Ornate 3D Sculpted Gold Cloud Clasp Buckle at center of high-waist corset
  const buckleParts: THREE.BufferGeometry[] = [];
  const mainRing = new THREE.TorusGeometry(0.024, 0.0055, 10, 24);
  mainRing.scale(1.25, 0.92, 0.65);
  mainRing.translate(0, 1.125, 0.132);
  buckleParts.push(attachWindWeight(mainRing, () => 0));
  for (const s of [-1, 1] as const) {
    const scroll = new THREE.TorusGeometry(0.012, 0.004, 8, 18);
    scroll.translate(s * 0.032, 1.125, 0.128);
    buckleParts.push(attachWindWeight(scroll, () => 0));
  }
  const waistBuckle = mergeSimpleGeos(buckleParts);

  // Sculpted Silk Bow Loops (genuine ribbon loops, not flat blobs!)
  const bowParts: THREE.BufferGeometry[] = [];
  for (const s of [-1, 1] as const) {
    bowParts.push(
      buildCurvedRibbonStrip(
        [
          new THREE.Vector3(s * 0.012, 1.120, 0.136),
          new THREE.Vector3(s * 0.068, 1.138, 0.152),
          new THREE.Vector3(s * 0.078, 1.098, 0.148),
          new THREE.Vector3(s * 0.014, 1.112, 0.134),
        ],
        () => 0.028,
        (t) => Math.sin(t * Math.PI) * 0.08,
        16,
        () => s * 0.25,
        0.18,
      ),
    );
  }
  const sashBow = mergeSimpleGeos(bowParts);

  // Two flowing gold-bordered imperial crimson brocade sash ribbon tails
  const tailLeft = buildCurvedRibbonStrip(
    [
      new THREE.Vector3(-0.024, 1.102, 0.144),
      new THREE.Vector3(-0.056, 0.82, 0.215),
      new THREE.Vector3(-0.088, 0.50, 0.282),
      new THREE.Vector3(-0.112, 0.20, 0.342),
    ],
    (t) => 0.048 + t * 0.016,
    (t) => Math.pow(t, 1.32) * 0.82,
    24,
    (t) => -0.14 * t,
  );
  const tailRight = buildCurvedRibbonStrip(
    [
      new THREE.Vector3(0.024, 1.102, 0.144),
      new THREE.Vector3(0.048, 0.80, 0.222),
      new THREE.Vector3(0.072, 0.46, 0.292),
      new THREE.Vector3(0.095, 0.17, 0.355),
    ],
    (t) => 0.048 + t * 0.016,
    (t) => Math.pow(t, 1.32) * 0.88,
    24,
    (t) => 0.16 * t,
  );
  const sashTails = mergeSimpleGeos([tailLeft, tailRight]);

  // Multi-Part Carved Imperial Jade Ngọc Bội Pendant (Jade Bích Disc + Gold Filigree + Crimson Tassel)
  const jDisc = new THREE.TorusGeometry(0.028, 0.0095, 12, 28);
  jDisc.translate(0.0, 0.968, 0.184);
  const jBead = new THREE.SphereGeometry(0.012, 12, 10);
  jBead.translate(0.0, 1.022, 0.172);
  const jadePendantJade = attachWindWeight(mergeSimpleGeos([jDisc, jBead]), () => 0.18);

  const gCore = new THREE.TorusGeometry(0.012, 0.0032, 8, 20);
  gCore.translate(0.0, 0.968, 0.185);
  const gCap = new THREE.CylinderGeometry(0.008, 0.011, 0.014, 10);
  gCap.translate(0.0, 0.922, 0.190);
  const jadePendantGold = attachWindWeight(mergeSimpleGeos([gCore, gCap]), () => 0.22);

  const pCord = new THREE.CylinderGeometry(0.0028, 0.0028, 0.088, 6);
  pCord.translate(0.0, 1.055, 0.162);
  const pPlume = new THREE.ConeGeometry(0.016, 0.135, 12);
  pPlume.translate(0.0, 0.848, 0.198);
  const jadePendantTassel = attachWindWeight(
    mergeSimpleGeos([pCord, pPlume]),
    (_x, y) => Math.min(0.75, Math.max(0.06, (1.06 - y) * 2.4)),
  );

  // 6. 96-SEGMENT KNIFE-PLEATED WATERCOLOR SILK SKIRT + SHEER CHIFFON PETAL OVERSKIRT + SLIPPERS
  const skirt = buildPleatedSilkSkirt();
  const skirtOverlay = buildSheerChiffonOverskirt();

  // Upturned classical cloud-toe embroidered silk slippers (Hài Thêu Mũi Mây)
  const slipperParts: THREE.BufferGeometry[] = [];
  for (const s of [-1, 1] as const) {
    const baseShoe = new THREE.SphereGeometry(0.056, 16, 12);
    baseShoe.scale(0.66, 0.44, 1.58);
    baseShoe.translate(s * 0.092, 0.025, 0.135 + (s > 0 ? 0.028 : -0.008));
    slipperParts.push(attachWindWeight(baseShoe, () => 0));
    const cloudTip = new THREE.SphereGeometry(0.022, 12, 10);
    cloudTip.scale(0.75, 0.85, 1.15);
    cloudTip.translate(s * 0.092, 0.044, 0.212 + (s > 0 ? 0.028 : -0.008));
    slipperParts.push(attachWindWeight(cloudTip, () => 0));
  }
  const slippers = mergeSimpleGeos(slipperParts);

  // 7. CONTINUOUS CURVED ARMS, JADE WRIST BANGLES, 5-FINGER SCULPTED HANDS & GRAVITY-DRAPED WIDE SLEEVES!
  // Built directly in upperBodyPivot-offset (character) coordinates so sleeves drape STRICTLY vertically downward!
  const leftArmPts = [
    new THREE.Vector3(-0.164, 1.345, -0.004),
    new THREE.Vector3(-0.226, 1.190, -0.018),
    new THREE.Vector3(-0.244, 1.070, 0.010),
    new THREE.Vector3(-0.205, 0.945, 0.118),
  ];
  const armLeft = buildTaperedSplineTube(
    leftArmPts,
    (t) => 0.044 * (1 - t * 0.46),
    () => 0,
    24,
    14,
  );
  const handLeft = buildSculptedHand(-1, 'orchid');
  handLeft.rotateX(-0.42);
  handLeft.rotateZ(0.28);
  handLeft.translate(-0.203, 0.942, 0.122);

  const bangleLeft = new THREE.TorusGeometry(0.029, 0.0065, 10, 22);
  bangleLeft.rotateX(Math.PI * 0.36);
  bangleLeft.rotateY(0.22);
  bangleLeft.translate(-0.208, 0.960, 0.106);
  attachWindWeight(bangleLeft, () => 0);

  const sleeveLeft = buildGravityDrapedWideSleeve(leftArmPts, -1, false);
  const sleeveVeilLeft = buildGravityDrapedWideSleeve(leftArmPts, -1, true);

  // Right arm poised gracefully at right side holding the Gongbi painted silk round fan!
  const rightArmPts = [
    new THREE.Vector3(0.164, 1.345, -0.004),
    new THREE.Vector3(0.232, 1.186, 0.016),
    new THREE.Vector3(0.258, 1.062, 0.088),
    new THREE.Vector3(0.240, 1.058, 0.210),
  ];
  const armRight = buildTaperedSplineTube(
    rightArmPts,
    (t) => 0.044 * (1 - t * 0.46),
    () => 0,
    24,
    14,
  );
  const handRight = buildSculptedHand(1, 'fan');
  handRight.rotateX(-1.12);
  handRight.rotateY(-0.22);
  handRight.rotateZ(-0.26);
  handRight.translate(0.238, 1.060, 0.214);

  const bangleRight = new THREE.TorusGeometry(0.029, 0.0065, 10, 22);
  bangleRight.rotateX(Math.PI * 0.18);
  bangleRight.rotateY(-0.35);
  bangleRight.translate(0.246, 1.058, 0.194);
  attachWindWeight(bangleRight, () => 0);

  const sleeveRight = buildGravityDrapedWideSleeve(rightArmPts, 1, false);
  const sleeveVeilRight = buildGravityDrapedWideSleeve(rightArmPts, 1, true);

  // 8. GRACEFUL S-CURVING FLOATING CELESTIAL SILK RIBBON (Dải lụa Phi Bạch / Pibo)
  const celestialRibbon = buildCurvedRibbonStrip(
    [
      new THREE.Vector3(-0.62, 0.28, -0.34),
      new THREE.Vector3(-0.48, 0.72, -0.08),
      new THREE.Vector3(-0.34, 1.06, 0.14),
      new THREE.Vector3(-0.22, 1.28, 0.06),
      new THREE.Vector3(-0.14, 1.40, -0.09),
      new THREE.Vector3(0.0, 1.42, -0.15),
      new THREE.Vector3(0.14, 1.40, -0.09),
      new THREE.Vector3(0.24, 1.28, 0.08),
      new THREE.Vector3(0.37, 1.08, 0.18),
      new THREE.Vector3(0.50, 0.74, -0.06),
      new THREE.Vector3(0.64, 0.28, -0.36),
    ],
    (t) => {
      const edgeDist = Math.abs(t - 0.5) * 2;
      return 0.078 + edgeDist * 0.056;
    },
    (t) => {
      const edgeDist = Math.abs(t - 0.5) * 2;
      return Math.pow(edgeDist, 1.55) * 1.05;
    },
    64,
    (t) => Math.sin((t - 0.5) * Math.PI * 2.5) * 0.58,
    0.16,
  );

  // 9. EXQUISITE GONGBI PAINTED ROUND SILK FAN (Đoàn Phiến) — centered at fanPivot (right hand grip!)
  const fanDiscRaw = new THREE.CircleGeometry(0.158, 40);
  fanDiscRaw.translate(0, 0.195, 0);
  const fanDisc = attachWindWeight(fanDiscRaw, () => 0);

  const rim = new THREE.TorusGeometry(0.159, 0.0075, 12, 44);
  rim.translate(0, 0.195, 0);
  const handle = new THREE.CylinderGeometry(0.0055, 0.0068, 0.165, 12);
  handle.translate(0, -0.025, 0);
  const guardRing = new THREE.TorusGeometry(0.011, 0.0032, 8, 16);
  guardRing.rotateX(Math.PI * 0.5);
  guardRing.translate(0, 0.036, 0);
  const pommel = new THREE.SphereGeometry(0.009, 10, 8);
  pommel.translate(0, -0.108, 0);
  const fanRimAndHandle = attachWindWeight(
    mergeSimpleGeos([rim, handle, guardRing, pommel]),
    () => 0,
  );

  const fBead1 = new THREE.SphereGeometry(0.008, 10, 8);
  fBead1.translate(0, -0.128, 0);
  const fanBeads = attachWindWeight(fBead1, () => 0.18);

  const tasselCord = new THREE.CylinderGeometry(0.0022, 0.0022, 0.045, 6);
  tasselCord.translate(0, -0.145, 0);
  const tasselPlume = new THREE.ConeGeometry(0.017, 0.095, 12);
  tasselPlume.translate(0, -0.205, 0);
  const fanTassel = attachWindWeight(
    mergeSimpleGeos([tasselCord, tasselPlume]),
    (_x, y) => Math.max(0, (-0.11 - y) * 4.8),
  );

  const shadowDiscRaw = new THREE.CircleGeometry(0.68, 36);
  shadowDiscRaw.rotateX(-Math.PI * 0.5);
  shadowDiscRaw.translate(0, 0.020, 0);
  const contactShadow = attachWindWeight(shadowDiscRaw, () => 0);

  const allGeos = [
    head,
    eyeLeft,
    eyeRight,
    eyelashesLeft,
    eyelashesRight,
    earLeft,
    earRight,
    earringGold,
    earringPearl,
    earringJade,
    hairBase,
    hairForeheadWisps,
    hairTempleSweeps,
    hairChignon,
    hairBackCascade,
    hairRibbonWrap,
    hairCrownGold,
    hairCrownPearls,
    hairCrownJade,
    hairpinBuyaoGold,
    hairpinBuyaoPearls,
    upperTorsoSkin,
    bodice,
    cloudCollar,
    cloudCollarTrim,
    cloudCollarPearls,
    cloudCollarTassels,
    innerCollar,
    waistSash,
    waistBuckle,
    sashBow,
    sashTails,
    jadePendantJade,
    jadePendantGold,
    jadePendantTassel,
    skirt,
    skirtOverlay,
    slippers,
    armLeft,
    handLeft,
    bangleLeft,
    sleeveLeft,
    sleeveVeilLeft,
    armRight,
    handRight,
    bangleRight,
    sleeveRight,
    sleeveVeilRight,
    celestialRibbon,
    fanDisc,
    fanRimAndHandle,
    fanTassel,
    fanBeads,
    contactShadow,
  ];

  return {
    head,
    eyeLeft,
    eyeRight,
    eyelashesLeft,
    eyelashesRight,
    earLeft,
    earRight,
    earringGold,
    earringPearl,
    earringJade,
    hairBase,
    hairForeheadWisps,
    hairTempleSweeps,
    hairChignon,
    hairBackCascade,
    hairRibbonWrap,
    hairCrownGold,
    hairCrownPearls,
    hairCrownJade,
    hairpinBuyaoGold,
    hairpinBuyaoPearls,
    upperTorsoSkin,
    bodice,
    cloudCollar,
    cloudCollarTrim,
    cloudCollarPearls,
    cloudCollarTassels,
    innerCollar,
    waistSash,
    waistBuckle,
    sashBow,
    sashTails,
    jadePendantJade,
    jadePendantGold,
    jadePendantTassel,
    skirt,
    skirtOverlay,
    slippers,
    armLeft,
    handLeft,
    bangleLeft,
    sleeveLeft,
    sleeveVeilLeft,
    armRight,
    handRight,
    bangleRight,
    sleeveRight,
    sleeveVeilRight,
    celestialRibbon,
    fanDisc,
    fanRimAndHandle,
    fanTassel,
    fanBeads,
    contactShadow,
    dispose: () => {
      for (const g of allGeos) g.dispose();
    },
  };
}
