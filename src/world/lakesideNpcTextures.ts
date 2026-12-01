/**
 * High-resolution procedural textures for the 4x realistic Lakeside Maiden NPC:
 *   - 1024x1024 photorealistic East Asian complexion & makeup map with crisp alpha eye apertures
 *     (revealing sculpted recessed 3D glossy eyeballs & curved 3D eyelash arches)
 *   - 512x512 fibrous chestnut-obsidian Asian iris + natural sclera eye texture
 *   - 1024x1024 celadon-jade jacquard silk bodice, ornate Vân Kiên cloud collar embroidery,
 *     triple-band Giao Lĩnh fretwork lapel, 2048x1024 Sơn Thủy watercolor lotus pleated skirt,
 *     sheer translucent chiffon overskirt, imperial crimson-gold brocade waist corset,
 *     coral-blush celestial Pibo ribbon, strand-detailed raven silk hair + feathered wisps,
 *     museum-grade Gongbi painted silk round fan, burnished 24K gold, nephrite jade & nacre pearl.
 */

import * as THREE from 'three';

export interface LakesideNpcTextures {
  face: THREE.CanvasTexture;
  eye: THREE.CanvasTexture;
  skin: THREE.CanvasTexture;
  bodice: THREE.CanvasTexture;
  cloudCollar: THREE.CanvasTexture;
  collar: THREE.CanvasTexture;
  skirt: THREE.CanvasTexture;
  chiffon: THREE.CanvasTexture;
  sash: THREE.CanvasTexture;
  ribbon: THREE.CanvasTexture;
  hair: THREE.CanvasTexture;
  hairWisps: THREE.CanvasTexture;
  fan: THREE.CanvasTexture;
  gold: THREE.CanvasTexture;
  jade: THREE.CanvasTexture;
  pearl: THREE.CanvasTexture;
  dispose: () => void;
}

function configureTexture(
  canvas: HTMLCanvasElement,
  maxAniso: number,
  repeat = false,
): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  tex.wrapT = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  tex.anisotropy = Math.min(8, Math.max(1, maxAniso));
  tex.needsUpdate = true;
  return tex;
}

/**
 * 1024x1024 photorealistic East Asian maiden portrait texture locked 1:1 to `buildSculptedAsianHead()`:
 *   u = 0.5 + atan2(nx, max(0.14, nz)) / (PI * 0.90)
 *   canvasY = (0.50 - ny * 0.48) * 1024
 *
 * Exact landmark lock:
 *   - Eye centers:   nx = ±0.325, ny = +0.025  =>  canvasX = 512 ± 120, canvasY = 500 (0.488)
 *   - Brow arches:   nx = ±0.335, ny = +0.185  =>  canvasX = 512 ± 124, canvasY = 421 (0.411)
 *   - Huadian lotus: nx =  0.000, ny = +0.285  =>  canvasX = 512,       canvasY = 372 (0.363)
 *   - Nose tip:      nx =  0.000, ny = -0.205  =>  canvasX = 512,       canvasY = 613 (0.598)
 *   - Nostrils:      nx = ±0.052, ny = -0.248  =>  canvasX = 512 ± 20,  canvasY = 634 (0.619)
 *   - Lip parting:   nx =  0.000, ny = -0.392  =>  canvasX = 512,       canvasY = 705 (0.688)
 */
function createFaceTexture(maxAniso: number): THREE.CanvasTexture {
  const size = 1024;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;

  // 1. Warm luminous natural East Asian skin complexion with realistic facial tonal zones
  //    (warm ivory center T-zone -> golden-peach cheeks -> soft warm-taupe temples & jaw contour)
  const baseGrad = ctx.createRadialGradient(
    size * 0.5,
    size * 0.46,
    40,
    size * 0.5,
    size * 0.50,
    size * 0.54,
  );
  baseGrad.addColorStop(0.0, '#f2d3be');
  baseGrad.addColorStop(0.36, '#e8c1a7');
  baseGrad.addColorStop(0.68, '#d7a589');
  baseGrad.addColorStop(1.0, '#bd876c');
  ctx.fillStyle = baseGrad;
  ctx.fillRect(0, 0, size, size);

  // Subtle organic skin micro-melanin & capillary mottling (eliminates flat plastic doll skin!)
  for (let i = 0; i < 1400; i++) {
    const px = (((i * 397) % 997) / 997) * size;
    const py = (((i * 613) % 991) / 991) * size;
    const rad = 5 + (i % 15);
    const kind = i % 3;
    ctx.fillStyle =
      kind === 0
        ? 'rgba(255, 236, 222, 0.024)'
        : kind === 1
          ? 'rgba(188, 114, 92, 0.022)'
          : 'rgba(156, 118, 98, 0.016)';
    ctx.beginPath();
    ctx.arc(px, py, rad, 0, Math.PI * 2);
    ctx.fill();
  }

  // Sculptural portrait contour shading along temples, buccal cheek hollows, jawline & submental chin
  for (const side of [-1, 1] as const) {
    // Soft luminous temple contour
    const templeG = ctx.createRadialGradient(
      size * (0.5 + side * 0.280),
      size * 0.36,
      12,
      size * (0.5 + side * 0.280),
      size * 0.36,
      135,
    );
    templeG.addColorStop(0, 'rgba(148, 96, 80, 0.18)');
    templeG.addColorStop(1, 'rgba(148, 96, 80, 0.0)');
    ctx.fillStyle = templeG;
    ctx.beginPath();
    ctx.ellipse(size * (0.5 + side * 0.280), size * 0.36, 85, 145, side * 0.15, 0, Math.PI * 2);
    ctx.fill();

    // Subtle sleek V-line jawline contour (delicate natural shading, never muddy orange!)
    const jawG = ctx.createRadialGradient(
      size * (0.5 + side * 0.225),
      size * 0.70,
      14,
      size * (0.5 + side * 0.225),
      size * 0.70,
      132,
    );
    jawG.addColorStop(0, 'rgba(146, 94, 78, 0.18)');
    jawG.addColorStop(0.6, 'rgba(160, 106, 88, 0.08)');
    jawG.addColorStop(1, 'rgba(160, 106, 88, 0.0)');
    ctx.fillStyle = jawG;
    ctx.beginPath();
    ctx.ellipse(size * (0.5 + side * 0.225), size * 0.70, 92, 126, side * -0.42, 0, Math.PI * 2);
    ctx.fill();
  }

  // Soft hairline shadow & natural delicate baby hairs along upper forehead perimeter
  const hairlineShadow = ctx.createRadialGradient(
    size * 0.5,
    size * 0.44,
    205,
    size * 0.5,
    size * 0.44,
    360,
  );
  hairlineShadow.addColorStop(0.0, 'rgba(62, 38, 30, 0.0)');
  hairlineShadow.addColorStop(0.62, 'rgba(72, 44, 36, 0.12)');
  hairlineShadow.addColorStop(1.0, 'rgba(34, 20, 18, 0.42)');
  ctx.fillStyle = hairlineShadow;
  ctx.fillRect(0, 0, size, size * 0.42);

  ctx.save();
  ctx.strokeStyle = 'rgba(26, 16, 15, 0.32)';
  ctx.lineCap = 'round';
  for (let i = -36; i <= 36; i++) {
    const t = i / 36;
    const bx = size * (0.5 + t * 0.34);
    const archY = size * (0.175 + t * t * 0.145);
    const len = 18 + (Math.abs(i * 7) % 16);
    ctx.lineWidth = 1.2 + (Math.abs(i) % 2) * 0.7;
    ctx.beginPath();
    ctx.moveTo(bx, archY - 12);
    ctx.quadraticCurveTo(bx + t * 8, archY + len * 0.4, bx + t * 14, archY + len);
    ctx.stroke();
  }
  ctx.restore();

  // Soft natural under-chin submental shadow (blends smoothly into neck without dark floating ring!)
  const jawUnder = ctx.createLinearGradient(0, size * 0.82, 0, size);
  jawUnder.addColorStop(0.0, 'rgba(130, 78, 62, 0.0)');
  jawUnder.addColorStop(0.60, 'rgba(128, 76, 62, 0.14)');
  jawUnder.addColorStop(1.0, 'rgba(104, 60, 48, 0.28)');
  ctx.fillStyle = jawUnder;
  ctx.fillRect(0, size * 0.82, size, size * 0.18);

  // Subtle luminous T-zone highlight (center forehead, upper cheekbones, chin apex)
  const foreHi = ctx.createRadialGradient(size * 0.5, size * 0.31, 8, size * 0.5, size * 0.31, 95);
  foreHi.addColorStop(0, 'rgba(255, 242, 230, 0.22)');
  foreHi.addColorStop(1, 'rgba(255, 242, 230, 0.0)');
  ctx.fillStyle = foreHi;
  ctx.beginPath();
  ctx.ellipse(size * 0.5, size * 0.31, 98, 52, 0, 0, Math.PI * 2);
  ctx.fill();

  const chinHi = ctx.createRadialGradient(size * 0.5, size * 0.795, 4, size * 0.5, size * 0.795, 42);
  chinHi.addColorStop(0, 'rgba(255, 242, 230, 0.20)');
  chinHi.addColorStop(1, 'rgba(255, 242, 230, 0.0)');
  ctx.fillStyle = chinHi;
  ctx.beginPath();
  ctx.ellipse(size * 0.5, size * 0.795, 38, 22, 0, 0, Math.PI * 2);
  ctx.fill();

  // Delicate high-cheekbone peach-rose blush sweeping softly toward outer temples
  for (const side of [-1, 1] as const) {
    const cx = size * (0.5 + side * 0.165);
    const cy = size * 0.562;
    const g = ctx.createRadialGradient(cx, cy, 8, cx, cy, 98);
    g.addColorStop(0.0, 'rgba(222, 114, 114, 0.24)');
    g.addColorStop(0.55, 'rgba(232, 146, 138, 0.10)');
    g.addColorStop(1.0, 'rgba(232, 146, 138, 0.0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.ellipse(cx, cy, 105, 58, side * -0.26, 0, Math.PI * 2);
    ctx.fill();

    // Soft satin malar highlight right above blush
    const mh = ctx.createRadialGradient(
      size * (0.5 + side * 0.158),
      size * 0.538,
      4,
      size * (0.5 + side * 0.158),
      size * 0.538,
      54,
    );
    mh.addColorStop(0, 'rgba(255, 244, 234, 0.20)');
    mh.addColorStop(1, 'rgba(255, 244, 234, 0.0)');
    ctx.fillStyle = mh;
    ctx.beginPath();
    ctx.ellipse(size * (0.5 + side * 0.158), size * 0.538, 54, 22, side * -0.22, 0, Math.PI * 2);
    ctx.fill();
  }

  // 2. Soft Natural Anatomical Nose Contour (delicate diffused sidewall shading — zero harsh drawn stripes!)
  for (const side of [-1, 1] as const) {
    ctx.save();
    const sw = ctx.createLinearGradient(size * (0.5 + side * 0.016), 0, size * (0.5 + side * 0.062), 0);
    sw.addColorStop(0.0, 'rgba(146, 94, 78, 0.0)');
    sw.addColorStop(0.45, 'rgba(146, 94, 78, 0.16)');
    sw.addColorStop(1.0, 'rgba(146, 94, 78, 0.0)');
    ctx.fillStyle = sw;
    ctx.beginPath();
    ctx.moveTo(size * (0.5 + side * 0.052), size * 0.432);
    ctx.quadraticCurveTo(size * (0.5 + side * 0.036), size * 0.505, size * (0.5 + side * 0.044), size * 0.592);
    ctx.lineTo(size * (0.5 + side * 0.018), size * 0.592);
    ctx.quadraticCurveTo(size * (0.5 + side * 0.016), size * 0.505, size * (0.5 + side * 0.024), size * 0.436);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    // Soft curved alar wing crease outside each nostril wing
    ctx.strokeStyle = 'rgba(138, 82, 68, 0.26)';
    ctx.lineWidth = 2.2;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.arc(size * (0.5 + side * 0.034), size * 0.598, 13, side > 0 ? -0.45 : Math.PI - 0.55, side > 0 ? 0.95 : Math.PI + 0.45);
    ctx.stroke();
  }

  // Soft natural highlight along straight nasal bridge & pearl-drop highlight on nasal tip
  const noseHi = ctx.createLinearGradient(size * 0.5, size * 0.46, size * 0.5, size * 0.600);
  noseHi.addColorStop(0.0, 'rgba(255, 246, 238, 0.0)');
  noseHi.addColorStop(0.35, 'rgba(255, 246, 238, 0.22)');
  noseHi.addColorStop(0.84, 'rgba(255, 248, 242, 0.36)');
  noseHi.addColorStop(1.0, 'rgba(255, 246, 238, 0.0)');
  ctx.fillStyle = noseHi;
  ctx.beginPath();
  ctx.ellipse(size * 0.5, size * 0.530, 12.5, 64, 0, 0, Math.PI * 2);
  ctx.fill();

  const tipSpec = ctx.createRadialGradient(size * 0.5, size * 0.586, 1, size * 0.5, size * 0.586, 15);
  tipSpec.addColorStop(0, 'rgba(255, 250, 244, 0.42)');
  tipSpec.addColorStop(1, 'rgba(255, 250, 244, 0.0)');
  ctx.fillStyle = tipSpec;
  ctx.beginPath();
  ctx.arc(size * 0.5, size * 0.586, 15, 0, Math.PI * 2);
  ctx.fill();

  // Sculpted under-nose shadow & refined natural teardrop nostrils locked to ny = -0.230 (canvasY = 625)
  const noseUnder = ctx.createRadialGradient(size * 0.5, size * 0.612, 4, size * 0.5, size * 0.612, 34);
  noseUnder.addColorStop(0, 'rgba(132, 76, 62, 0.36)');
  noseUnder.addColorStop(0.65, 'rgba(144, 86, 70, 0.16)');
  noseUnder.addColorStop(1, 'rgba(144, 86, 70, 0.0)');
  ctx.fillStyle = noseUnder;
  ctx.beginPath();
  ctx.ellipse(size * 0.5, size * 0.612, 36, 13, 0, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = 'rgba(232, 184, 160, 0.55)';
  ctx.beginPath();
  ctx.ellipse(size * 0.5, size * 0.608, 5.5, 8.0, 0, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = 'rgba(84, 44, 38, 0.66)';
  ctx.beginPath();
  ctx.ellipse(512 - 19.5, 622, 7.2, 3.2, 0.28, 0, Math.PI * 2);
  ctx.ellipse(512 + 19.5, 622, 7.2, 3.2, -0.28, 0, Math.PI * 2);
  ctx.fill();

  // Subtle sculpted philtrum dimple & twin highlight ridges above Cupid's bow
  const philtrum = ctx.createRadialGradient(size * 0.5, size * 0.642, 2, size * 0.5, size * 0.642, 16);
  philtrum.addColorStop(0, 'rgba(148, 92, 76, 0.20)');
  philtrum.addColorStop(1, 'rgba(148, 92, 76, 0.0)');
  ctx.fillStyle = philtrum;
  ctx.beginPath();
  ctx.ellipse(size * 0.5, size * 0.642, 9, 18, 0, 0, Math.PI * 2);
  ctx.fill();
  for (const side of [-1, 1] as const) {
    ctx.strokeStyle = 'rgba(255, 240, 228, 0.24)';
    ctx.lineWidth = 3.2;
    ctx.beginPath();
    ctx.moveTo(size * 0.5 + side * 12, size * 0.630);
    ctx.lineTo(size * 0.5 + side * 18, size * 0.672);
    ctx.stroke();
  }

  // 3. Serene Soulful Almond Phoenix Eyes (Mắt Phượng thanh tú):
  //    Upper lid gracefully veils top ~18% of iris & lower lid gently kisses bottom of iris (zero wide-eyed stare!)
  const drawEyeSurroundAndCutout = (side: -1 | 1) => {
    const cx = 512 + side * 120; // exact match to nx = ±0.325
    const cy = 500; // exact match to ny = +0.025
    const rx = 64;
    const ry = 22.5;

    ctx.save();
    ctx.translate(cx, cy);
    ctx.scale(side, 1);

    // Subtle natural orbital socket depth shadow beneath brow bone
    const socketAo = ctx.createRadialGradient(-8, -26, 6, -4, -20, 84);
    socketAo.addColorStop(0.0, 'rgba(132, 80, 66, 0.26)');
    socketAo.addColorStop(0.6, 'rgba(146, 92, 76, 0.10)');
    socketAo.addColorStop(1.0, 'rgba(146, 92, 76, 0.0)');
    ctx.fillStyle = socketAo;
    ctx.beginPath();
    ctx.ellipse(-2, -20, 82, 38, -0.08, 0, Math.PI * 2);
    ctx.fill();

    // Soft classical rose-terracotta eyeshadow wash sweeping softly toward outer temple
    const lidGrad = ctx.createRadialGradient(20, -8, 8, 16, -5, 88);
    lidGrad.addColorStop(0.0, 'rgba(176, 86, 82, 0.34)');
    lidGrad.addColorStop(0.55, 'rgba(192, 114, 102, 0.14)');
    lidGrad.addColorStop(1.0, 'rgba(192, 114, 102, 0.0)');
    ctx.fillStyle = lidGrad;
    ctx.beginPath();
    ctx.ellipse(18, -5, 92, 36, -0.14, 0, Math.PI * 2);
    ctx.fill();

    // Luminous upper-eyelid mobile crease highlight
    const mobileHi = ctx.createRadialGradient(-4, -15, 2, -4, -15, 40);
    mobileHi.addColorStop(0, 'rgba(255, 242, 232, 0.22)');
    mobileHi.addColorStop(1, 'rgba(255, 242, 232, 0.0)');
    ctx.fillStyle = mobileHi;
    ctx.beginPath();
    ctx.ellipse(-4, -15, 42, 12, 0, 0, Math.PI * 2);
    ctx.fill();

    // Soft natural aegyo-sal under-eye cushion glow & delicate lower shadow arc
    const aegyoHi = ctx.createRadialGradient(-4, 23, 2, -4, 23, 48);
    aegyoHi.addColorStop(0, 'rgba(255, 244, 234, 0.28)');
    aegyoHi.addColorStop(1, 'rgba(255, 244, 234, 0.0)');
    ctx.fillStyle = aegyoHi;
    ctx.beginPath();
    ctx.ellipse(-4, 23, 50, 12, 0, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = 'rgba(154, 92, 80, 0.22)';
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    ctx.moveTo(-rx * 0.62, 29);
    ctx.quadraticCurveTo(0, 36, rx * 0.72, 26);
    ctx.stroke();

    // Crisp elegant double-eyelid crease fold (mí mắt kép tự nhiên)
    ctx.strokeStyle = 'rgba(110, 62, 52, 0.56)';
    ctx.lineWidth = 2.4;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(-rx * 0.84, -4);
    ctx.bezierCurveTo(-rx * 0.24, -ry * 1.72, rx * 0.44, -ry * 1.66, rx * 1.04, -11);
    ctx.stroke();

    // Natural moist pink inner eye corner (caruncle / lệ đường)
    ctx.fillStyle = 'rgba(204, 114, 114, 0.68)';
    ctx.beginPath();
    ctx.ellipse(-rx + 2, 5.5, 8.5, 4.8, 0.20, 0, Math.PI * 2);
    ctx.fill();

    // Cut out the serene almond eye opening (alpha = 0) revealing glossy 3D eyeball
    ctx.save();
    ctx.globalCompositeOperation = 'destination-out';
    ctx.fillStyle = '#000000';
    ctx.beginPath();
    ctx.moveTo(-rx + 2, 5.5);
    ctx.bezierCurveTo(-rx * 0.44, -ry * 1.12, rx * 0.44, -ry * 1.14, rx * 0.98, -3.5);
    ctx.bezierCurveTo(rx * 0.58, ry * 0.92, -rx * 0.38, ry * 0.90, -rx + 2, 5.5);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    // Refined dark-espresso upper lashline & subtle graceful phoenix-wing tail (natural, never thick cartoon ink!)
    ctx.strokeStyle = '#1e1210';
    ctx.lineWidth = 4.6;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(-rx + 1, 5.2);
    ctx.bezierCurveTo(-rx * 0.44, -ry * 1.14, rx * 0.44, -ry * 1.16, rx * 1.02, -4.0);
    ctx.quadraticCurveTo(rx * 1.22, -7.8, rx * 1.40, -13.0);
    ctx.stroke();

    // Delicate individual outer upper lash flicks
    ctx.strokeStyle = 'rgba(28, 16, 14, 0.65)';
    ctx.lineWidth = 1.6;
    for (let l = 0; l < 11; l++) {
      const t = l / 10;
      const lx = -rx * 0.52 + t * rx * 1.48;
      const ly = -ry * 0.90 * Math.sin(t * Math.PI * 0.88) + 2;
      const len = 6 + t * 8;
      const ang = -1.65 + t * 0.95;
      ctx.beginPath();
      ctx.moveTo(lx, ly);
      ctx.lineTo(lx + Math.cos(ang) * len, ly + Math.sin(ang) * len);
      ctx.stroke();
    }

    // Soft smoky espresso-brown lower lashline + whisper-fine lower lashes
    ctx.strokeStyle = 'rgba(92, 56, 48, 0.50)';
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    ctx.moveTo(-rx * 0.72, 10.5);
    ctx.quadraticCurveTo(rx * 0.14, ry * 0.96, rx * 1.00, -1.2);
    ctx.stroke();

    ctx.strokeStyle = 'rgba(54, 34, 28, 0.34)';
    ctx.lineWidth = 1.2;
    for (let l = 0; l < 7; l++) {
      const t = 0.25 + (l / 6) * 0.68;
      const lx = -rx + t * rx * 2.0;
      const ly = ry * 0.84 * Math.sin(t * Math.PI) + 1;
      ctx.beginPath();
      ctx.moveTo(lx, ly);
      ctx.lineTo(lx + (t - 0.35) * 5.5, ly + 5.5);
      ctx.stroke();
    }

    ctx.restore();
  };
  drawEyeSurroundAndCutout(-1);
  drawEyeSurroundAndCutout(1);

  // 4. Natural Feathered Classical Willow-Leaf Eyebrows (Lông mày lá liễu / Viễn sơn mi)
  const drawFeatheredBrow = (side: -1 | 1) => {
    const cx = 512 + side * 124; // exact match to nx = ±0.335
    const cy = 432; // calm, natural anatomical distance above eyes
    ctx.save();
    ctx.translate(cx, cy);
    ctx.scale(side, 1);

    // Soft smoky ink-brown powder base with natural gradient (softer inner head -> rich arch -> fine tapered tail)
    const browGrad = ctx.createLinearGradient(-66, 0, 90, 0);
    browGrad.addColorStop(0.0, 'rgba(44, 28, 24, 0.05)');
    browGrad.addColorStop(0.18, 'rgba(34, 22, 19, 0.68)');
    browGrad.addColorStop(0.68, 'rgba(26, 16, 14, 0.80)');
    browGrad.addColorStop(0.92, 'rgba(32, 20, 17, 0.50)');
    browGrad.addColorStop(1.0, 'rgba(44, 28, 24, 0.0)');
    ctx.fillStyle = browGrad;
    ctx.beginPath();
    ctx.moveTo(-66, 7);
    ctx.bezierCurveTo(-22, -10, 32, -16, 88, 7);
    ctx.bezierCurveTo(34, -3, -18, 3, -60, 16);
    ctx.closePath();
    ctx.fill();

    // 46 fine individual natural brow hairs following the real anatomical growth angle
    ctx.strokeStyle = 'rgba(20, 12, 10, 0.74)';
    ctx.lineCap = 'round';
    for (let i = 0; i < 46; i++) {
      const t = i / 45;
      const bx = -58 + t * 140;
      const archY = -9.5 * Math.sin(Math.pow(t, 0.85) * Math.PI) + 7;
      const len = (8.5 + Math.sin(t * Math.PI) * 7.5) * (1.0 - t * 0.25);
      const ang = -0.58 + t * 0.90;
      ctx.lineWidth = (1.25 + Math.sin(t * Math.PI) * 1.05) * (1.0 - t * 0.30);
      ctx.beginPath();
      ctx.moveTo(bx, archY + 3.0);
      ctx.lineTo(bx + Math.cos(ang) * len, archY + Math.sin(ang) * len - 2.2);
      ctx.stroke();
    }
    ctx.restore();
  };
  drawFeatheredBrow(-1);
  drawFeatheredBrow(1);

  // 5. Delicate Five-Petal Crimson-Gold Lotus Forehead Huadian (Hoa Điền Cung Đình)
  ctx.save();
  ctx.translate(size * 0.5, 372);
  const drawHuadianPetal = (angle: number, len: number, w: number, alpha: number) => {
    ctx.save();
    ctx.rotate(angle);
    const pg = ctx.createLinearGradient(0, 0, 0, -len);
    pg.addColorStop(0, `rgba(216, 48, 64, ${alpha})`);
    pg.addColorStop(1, `rgba(150, 18, 32, ${alpha})`);
    ctx.fillStyle = pg;
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.bezierCurveTo(-w, -len * 0.38, -w * 0.55, -len, 0, -len);
    ctx.bezierCurveTo(w * 0.55, -len, w, -len * 0.38, 0, 0);
    ctx.fill();
    ctx.restore();
  };
  drawHuadianPetal(0, 26, 5.6, 0.92);
  drawHuadianPetal(-0.44, 20, 4.4, 0.86);
  drawHuadianPetal(0.44, 20, 4.4, 0.86);
  drawHuadianPetal(-0.92, 13, 3.3, 0.76);
  drawHuadianPetal(0.92, 13, 3.3, 0.76);
  ctx.fillStyle = '#f6d578';
  ctx.beginPath();
  ctx.arc(0, -3.2, 2.8, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  // 6. Youthful Raised Natural Rose-Coral Gradient Lips (parting at ny = -0.365 => lipY = 691)
  const lipX = 512;
  const lipY = 691;
  const halfW = 80;

  // Soft natural bitten-lip coral halo so vermilion border melts organically into skin
  const lipHalo = ctx.createRadialGradient(lipX, lipY + 2, 12, lipX, lipY + 2, 90);
  lipHalo.addColorStop(0.0, 'rgba(208, 98, 102, 0.36)');
  lipHalo.addColorStop(0.62, 'rgba(220, 134, 128, 0.14)');
  lipHalo.addColorStop(1.0, 'rgba(220, 134, 128, 0.0)');
  ctx.fillStyle = lipHalo;
  ctx.beginPath();
  ctx.ellipse(lipX, lipY + 2, halfW + 14, 38, 0, 0, Math.PI * 2);
  ctx.fill();

  // Upper sculpted Cupid's-bow lip (gentle rose-coral shading)
  const upperGrad = ctx.createLinearGradient(lipX, lipY - 22, lipX, lipY + 4);
  upperGrad.addColorStop(0.0, 'rgba(218, 122, 122, 0.62)');
  upperGrad.addColorStop(0.48, 'rgba(192, 74, 84, 0.84)');
  upperGrad.addColorStop(1.0, 'rgba(148, 38, 52, 0.88)');
  ctx.fillStyle = upperGrad;
  ctx.beginPath();
  ctx.moveTo(lipX - halfW, lipY - 2);
  ctx.bezierCurveTo(lipX - halfW * 0.56, lipY - 18, lipX - 22, lipY - 23, lipX - 14, lipY - 18);
  ctx.quadraticCurveTo(lipX, lipY - 10, lipX + 14, lipY - 18);
  ctx.bezierCurveTo(lipX + 22, lipY - 23, lipX + halfW * 0.56, lipY - 18, lipX + halfW, lipY - 2);
  ctx.quadraticCurveTo(lipX + halfW * 0.45, lipY + 4.5, lipX, lipY + 3.0);
  ctx.quadraticCurveTo(lipX - halfW * 0.45, lipY + 4.5, lipX - halfW, lipY - 2);
  ctx.closePath();
  ctx.fill();

  // Plump luminous lower lip catching soft skylight
  const lowerGrad = ctx.createLinearGradient(lipX, lipY, lipX, lipY + 32);
  lowerGrad.addColorStop(0.0, 'rgba(156, 44, 58, 0.86)');
  lowerGrad.addColorStop(0.40, 'rgba(212, 96, 102, 0.86)');
  lowerGrad.addColorStop(0.78, 'rgba(228, 134, 134, 0.70)');
  lowerGrad.addColorStop(1.0, 'rgba(228, 158, 148, 0.16)');
  ctx.fillStyle = lowerGrad;
  ctx.beginPath();
  ctx.moveTo(lipX - halfW + 4, lipY - 1);
  ctx.quadraticCurveTo(lipX, lipY + 4.5, lipX + halfW - 4, lipY - 1);
  ctx.bezierCurveTo(lipX + halfW * 0.60, lipY + 33, lipX - halfW * 0.60, lipY + 33, lipX - halfW + 4, lipY - 1);
  ctx.closePath();
  ctx.fill();

  // Fine natural vertical lip micro-lines
  ctx.strokeStyle = 'rgba(128, 36, 48, 0.14)';
  ctx.lineWidth = 1.2;
  for (let i = -14; i <= 14; i++) {
    const lx = lipX + i * 4.5;
    ctx.beginPath();
    ctx.moveTo(lx, lipY + 1);
    ctx.quadraticCurveTo(lx + i * 0.15, lipY + 13, lx, lipY + 24 - Math.abs(i) * 1.0);
    ctx.stroke();
  }

  // Serene warm upturned mouth parting line + soft corner dimples
  ctx.strokeStyle = 'rgba(98, 28, 38, 0.78)';
  ctx.lineWidth = 2.4;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(lipX - halfW - 2, lipY - 4.8);
  ctx.bezierCurveTo(lipX - halfW * 0.55, lipY + 3.6, lipX - 18, lipY + 4.4, lipX, lipY + 2.2);
  ctx.bezierCurveTo(lipX + 18, lipY + 4.4, lipX + halfW * 0.55, lipY + 3.6, lipX + halfW + 2, lipY - 4.8);
  ctx.stroke();

  for (const side of [-1, 1] as const) {
    const cornerAo = ctx.createRadialGradient(lipX + side * (halfW + 1), lipY - 3, 1, lipX + side * (halfW + 1), lipY - 3, 13);
    cornerAo.addColorStop(0, 'rgba(128, 68, 56, 0.26)');
    cornerAo.addColorStop(1, 'rgba(128, 68, 56, 0.0)');
    ctx.fillStyle = cornerAo;
    ctx.beginPath();
    ctx.arc(lipX + side * (halfW + 1), lipY - 3, 13, 0, Math.PI * 2);
    ctx.fill();
  }

  // Delicate labiomental shadow directly beneath lower lip
  const underLip = ctx.createRadialGradient(lipX, lipY + 38, 4, lipX, lipY + 38, 42);
  underLip.addColorStop(0, 'rgba(136, 82, 68, 0.26)');
  underLip.addColorStop(1, 'rgba(136, 82, 68, 0.0)');
  ctx.fillStyle = underLip;
  ctx.beginPath();
  ctx.ellipse(lipX, lipY + 38, 42, 13, 0, 0, Math.PI * 2);
  ctx.fill();

  // Subtle satin Cupid's-bow edge highlight & natural dewy lower-lip sheen
  ctx.strokeStyle = 'rgba(255, 244, 236, 0.30)';
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  ctx.moveTo(lipX - 22, lipY - 20);
  ctx.quadraticCurveTo(lipX, lipY - 11, lipX + 22, lipY - 20);
  ctx.stroke();

  ctx.fillStyle = 'rgba(255, 240, 242, 0.40)';
  ctx.beginPath();
  ctx.ellipse(lipX, lipY + 12, 22, 4.8, 0, 0, Math.PI * 2);
  ctx.fill();

  return configureTexture(canvas, maxAniso, false);
}

/**
 * 512x512 Photorealistic Wet 3D Eyeball Texture:
 *   - Natural moist ivory sclera with subtle warm corner vascularity
 *   - Large soulful dark-espresso & warm-amber fibrous East Asian iris (29.5% radius, centered slightly upward
 *     so upper eyelid gracefully veils top ~18% and lower lid kisses bottom of iris — serene, never staring!)
 */
function createEyeTexture(maxAniso: number): THREE.CanvasTexture {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const cx = size * 0.5;
  const cy = size * 0.482;

  // Natural moist ivory sclera (never blinding pure white!) with warm pink-ivory periphery
  const scleraGrad = ctx.createRadialGradient(cx, cy, 48, cx, cy, size * 0.52);
  scleraGrad.addColorStop(0.0, '#eee8e3');
  scleraGrad.addColorStop(0.58, '#e3dad4');
  scleraGrad.addColorStop(0.84, '#d1bab2');
  scleraGrad.addColorStop(1.0, '#b59189');
  ctx.fillStyle = scleraGrad;
  ctx.fillRect(0, 0, size, size);

  // Rich soulful dark-espresso & warm-chestnut East Asian iris (larger proportional iris = gentle soulful gaze!)
  const irisR = size * 0.295;
  const irisBase = ctx.createRadialGradient(cx, cy + 16, 14, cx, cy, irisR);
  irisBase.addColorStop(0.0, '#0c0505');
  irisBase.addColorStop(0.28, '#24120d');
  irisBase.addColorStop(0.64, '#4e2c1d');
  irisBase.addColorStop(0.84, '#20100b');
  irisBase.addColorStop(0.93, '#0d0605');
  irisBase.addColorStop(1.0, '#18100f');
  ctx.fillStyle = irisBase;
  ctx.beginPath();
  ctx.arc(cx, cy, irisR, 0, Math.PI * 2);
  ctx.fill();

  // Dense radial fibrous iris crypts & warm golden-chestnut collarette ring
  ctx.save();
  ctx.translate(cx, cy);
  for (let i = 0; i < 128; i++) {
    const a = (i / 128) * Math.PI * 2;
    const inner = irisR * (0.32 + (i % 3) * 0.04);
    const outer = irisR * (0.87 + (i % 4) * 0.02);
    ctx.strokeStyle =
      i % 2 === 0 ? 'rgba(154, 92, 58, 0.34)' : 'rgba(18, 9, 7, 0.42)';
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.moveTo(Math.cos(a) * inner, Math.sin(a) * inner);
    ctx.lineTo(Math.cos(a + 0.025) * outer, Math.sin(a + 0.025) * outer);
    ctx.stroke();
  }
  ctx.restore();

  // Luminous lower-iris warm amber refraction crescent (authentic corneal light caustics!)
  const lowerGlow = ctx.createRadialGradient(cx, cy + irisR * 0.44, 6, cx, cy + irisR * 0.44, irisR * 0.62);
  lowerGlow.addColorStop(0.0, 'rgba(196, 126, 80, 0.54)');
  lowerGlow.addColorStop(0.65, 'rgba(154, 92, 56, 0.20)');
  lowerGlow.addColorStop(1.0, 'rgba(154, 92, 56, 0.0)');
  ctx.fillStyle = lowerGlow;
  ctx.beginPath();
  ctx.arc(cx, cy, irisR * 0.90, 0, Math.PI * 2);
  ctx.fill();

  // Crisp deep obsidian pupil
  ctx.fillStyle = '#040203';
  ctx.beginPath();
  ctx.arc(cx, cy, irisR * 0.40, 0, Math.PI * 2);
  ctx.fill();

  // Strong realistic upper-eyelid cast shadow across top 30% of sclera & iris
  const lidShadow = ctx.createLinearGradient(0, cy - irisR * 1.05, 0, cy + irisR * 0.08);
  lidShadow.addColorStop(0.0, 'rgba(16, 9, 10, 0.76)');
  lidShadow.addColorStop(0.48, 'rgba(26, 15, 16, 0.36)');
  lidShadow.addColorStop(1.0, 'rgba(26, 15, 16, 0.0)');
  ctx.fillStyle = lidShadow;
  ctx.fillRect(0, 0, size, cy + irisR * 0.14);

  // Crisp sky-window primary catchlight + warm lower-right water bounce catchlight
  ctx.fillStyle = 'rgba(255, 253, 248, 0.95)';
  ctx.beginPath();
  ctx.ellipse(cx - irisR * 0.30, cy - irisR * 0.22, 18, 14, -0.35, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = 'rgba(255, 244, 232, 0.72)';
  ctx.beginPath();
  ctx.arc(cx + irisR * 0.34, cy + irisR * 0.32, 8.0, 0, Math.PI * 2);
  ctx.fill();

  return configureTexture(canvas, maxAniso, false);
}

function createSkinTexture(maxAniso: number): THREE.CanvasTexture {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const grad = ctx.createLinearGradient(0, 0, 0, size);
  grad.addColorStop(0.0, '#ecc3aa');
  grad.addColorStop(0.42, '#e4b89d');
  grad.addColorStop(0.75, '#daa98d');
  grad.addColorStop(1.0, '#cf9b7f');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  // Subtle collarbone & neck-base ambient shadow band
  const collarAo = ctx.createRadialGradient(size * 0.5, size * 0.34, 10, size * 0.5, size * 0.34, 180);
  collarAo.addColorStop(0, 'rgba(154, 96, 78, 0.16)');
  collarAo.addColorStop(1, 'rgba(154, 96, 78, 0.0)');
  ctx.fillStyle = collarAo;
  ctx.fillRect(0, 0, size, size);

  return configureTexture(canvas, maxAniso, false);
}

/**
 * 1024x1024 Celadon-Jade Jacquard Silk Jacket & Wide Sleeves Texture
 * with fine woven silk threads, damask cloud medallions, lotus blossoms & embroidered cuffs.
 */
function createBodiceTexture(maxAniso: number): THREE.CanvasTexture {
  const size = 1024;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;

  const grad = ctx.createLinearGradient(0, 0, 0, size);
  grad.addColorStop(0.0, '#cce4dc');
  grad.addColorStop(0.32, '#a3cfc4');
  grad.addColorStop(0.68, '#73b2a5');
  grad.addColorStop(1.0, '#4f8e83');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  // Fine woven mulberry silk cross-weave
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.10)';
  ctx.lineWidth = 1;
  for (let y = 0; y < size; y += 5) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(size, y);
    ctx.stroke();
  }
  ctx.strokeStyle = 'rgba(22, 62, 58, 0.06)';
  for (let x = 0; x < size; x += 8) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, size);
    ctx.stroke();
  }

  // Intricate woven gold-thread auspicious cloud (Tường Vân) brocade medallions
  for (let row = 0; row < 5; row++) {
    for (let col = 0; col < 6; col++) {
      const cx = (col + (row % 2) * 0.5) * (size / 6);
      const cy = size * (0.10 + row * 0.16);
      ctx.strokeStyle = 'rgba(236, 202, 126, 0.34)';
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      ctx.arc(cx, cy, 24, 0, Math.PI * 1.45);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(cx + 20, cy + 4, 15, Math.PI * 0.4, Math.PI * 1.9);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(cx - 18, cy + 8, 12, Math.PI * 0.9, Math.PI * 2.2);
      ctx.stroke();
    }
  }

  // Embroidered pink-blush lotus sprays above the embroidered cuff/hem
  for (let i = 0; i < 8; i++) {
    const bx = (i + 0.5) * (size / 8);
    const by = size * (0.72 + (i % 2) * 0.04);
    ctx.save();
    ctx.translate(bx, by);
    // Jade leaves
    ctx.fillStyle = 'rgba(44, 102, 88, 0.48)';
    ctx.beginPath();
    ctx.ellipse(-22, 12, 22, 9, -0.4, 0, Math.PI * 2);
    ctx.ellipse(22, 14, 20, 8, 0.45, 0, Math.PI * 2);
    ctx.fill();
    for (let p = -2; p <= 2; p++) {
      ctx.save();
      ctx.rotate(p * 0.36);
      const pg = ctx.createLinearGradient(0, -34, 0, 4);
      pg.addColorStop(0, 'rgba(204, 66, 82, 0.80)');
      pg.addColorStop(1, 'rgba(248, 212, 210, 0.82)');
      ctx.fillStyle = pg;
      ctx.beginPath();
      ctx.ellipse(0, -18, 8.5, 22, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
    ctx.fillStyle = '#ecc262';
    ctx.beginPath();
    ctx.arc(0, -2, 4.8, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  // Multi-band imperial crimson & gold fretwork cuff/hem trim
  ctx.fillStyle = '#d4a64c';
  ctx.fillRect(0, size * 0.845, size, size * 0.015);
  ctx.fillStyle = '#8e1f30';
  ctx.fillRect(0, size * 0.865, size, size * 0.058);
  // Gold fretwork meander (Hồi Văn) along crimson band
  ctx.strokeStyle = 'rgba(240, 200, 108, 0.78)';
  ctx.lineWidth = 3.2;
  for (let x = 0; x < size; x += 48) {
    ctx.strokeRect(x + 6, size * 0.878, 36, size * 0.032);
    ctx.strokeRect(x + 14, size * 0.886, 20, size * 0.016);
  }
  ctx.fillStyle = '#e7c16c';
  ctx.fillRect(0, size * 0.928, size, size * 0.014);
  ctx.fillStyle = '#3c746c';
  ctx.fillRect(0, size * 0.946, size, size * 0.054);

  return configureTexture(canvas, maxAniso, true);
}

/**
 * 1024x1024 Ornate Scalloped Embroidered Cloud Collar (Vân Kiên) Texture:
 * Ivory-pearl & pale jade satin with intricate gold-thread cloud scrolls, lotus petals & crimson border.
 */
function createCloudCollarTexture(maxAniso: number): THREE.CanvasTexture {
  const size = 1024;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;

  // Radial silk satin base (u = around collar, v = 0 inner neck -> 1 scalloped outer edge)
  const grad = ctx.createLinearGradient(0, 0, 0, size);
  grad.addColorStop(0.0, '#f0e7da');
  grad.addColorStop(0.35, '#dfebe4');
  grad.addColorStop(0.75, '#b6d8ce');
  grad.addColorStop(0.88, '#952233');
  grad.addColorStop(0.95, '#dcae52');
  grad.addColorStop(1.0, '#781928');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  // 8-petal embroidered medallions aligned with the 8 scalloped cloud-collar lobes
  for (let i = 0; i < 8; i++) {
    const cx = ((i + 0.5) / 8) * size;
    // Gold-thread scrollwork inside each petal
    ctx.strokeStyle = 'rgba(216, 170, 74, 0.86)';
    ctx.lineWidth = 4.5;
    ctx.beginPath();
    ctx.arc(cx, size * 0.52, 42, 0.2, Math.PI * 1.8);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(cx - 26, size * 0.62, 18, 0, Math.PI * 1.6);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(cx + 26, size * 0.62, 18, Math.PI * 0.4, Math.PI * 2.0);
    ctx.stroke();

    // Embroidered crimson-pink lotus blossom at center of each Vân Kiên petal
    ctx.save();
    ctx.translate(cx, size * 0.52);
    for (let p = -2; p <= 2; p++) {
      ctx.save();
      ctx.rotate(p * 0.42);
      ctx.fillStyle = p % 2 === 0 ? 'rgba(196, 52, 72, 0.86)' : 'rgba(244, 186, 190, 0.90)';
      ctx.beginPath();
      ctx.ellipse(0, -16, 8, 19, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
    ctx.fillStyle = '#f2cc6c';
    ctx.beginPath();
    ctx.arc(0, -2, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    // Decorative gold-pearl line radiating down between petals
    ctx.strokeStyle = 'rgba(222, 180, 86, 0.75)';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo((i / 8) * size, 0);
    ctx.lineTo((i / 8) * size, size * 0.88);
    ctx.stroke();
  }

  // Crisp gold neck piping at top
  ctx.fillStyle = '#dfb458';
  ctx.fillRect(0, 0, size, 32);

  return configureTexture(canvas, maxAniso, true);
}

/** Triple-band Ivory, Crimson & Gold Fretwork Cross-Collar (Cổ Giao Lĩnh) */
function createCollarTexture(maxAniso: number): THREE.CanvasTexture {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;

  ctx.fillStyle = '#efe5d6';
  ctx.fillRect(0, 0, size, size);

  // Outer crimson brocade border with woven gold fretwork
  ctx.fillStyle = '#921f30';
  ctx.fillRect(0, 0, 128, size);
  ctx.fillStyle = '#dfb55c';
  ctx.fillRect(128, 0, 26, size);
  ctx.fillRect(0, 0, 18, size);

  ctx.strokeStyle = 'rgba(244, 208, 122, 0.82)';
  ctx.lineWidth = 5;
  for (let y = 16; y < size; y += 64) {
    ctx.strokeRect(32, y, 80, 44);
    ctx.strokeRect(48, y + 12, 48, 20);
  }

  // Inner subtle jade-gold piping on opposite edge
  ctx.fillStyle = '#4e8a80';
  ctx.fillRect(size - 52, 0, 26, size);
  ctx.fillStyle = '#dfb55c';
  ctx.fillRect(size - 26, 0, 26, size);

  return configureTexture(canvas, maxAniso, true);
}

/**
 * 2048x1024 Sơn Thủy (Misty Emerald Mountain + Watercolor Lotus Pond) Pleated Silk Skirt Texture
 */
function createSkirtTexture(maxAniso: number): THREE.CanvasTexture {
  const width = 2048;
  const height = 1024;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d')!;

  // Rich ivory -> lotus blush -> misty emerald-jade -> deep teal silk watercolor gradient
  const grad = ctx.createLinearGradient(0, 0, 0, height);
  grad.addColorStop(0.0, '#dfd2ca');
  grad.addColorStop(0.18, '#efe1d8');
  grad.addColorStop(0.42, '#e6bcbc');
  grad.addColorStop(0.62, '#c0dad2');
  grad.addColorStop(0.78, '#6ca99f');
  grad.addColorStop(0.90, '#447f77');
  grad.addColorStop(1.0, '#2c5c56');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, width, height);

  // Subtle misty traditional ink-wash distant mountain silhouettes (Sơn Thủy) across lower-mid skirt
  ctx.fillStyle = 'rgba(54, 108, 102, 0.28)';
  ctx.beginPath();
  ctx.moveTo(0, height * 0.76);
  for (let x = 0; x <= width; x += 32) {
    const t = (x / width) * Math.PI * 2;
    const peak =
      Math.sin(t * 4.0) * 58 +
      Math.sin(t * 9.0 + 1.1) * 28 +
      Math.cos(t * 15.0) * 12;
    ctx.lineTo(x, height * 0.64 - Math.abs(peak));
  }
  ctx.lineTo(width, height);
  ctx.lineTo(0, height);
  ctx.closePath();
  ctx.fill();

  // Golden mist contour ribbons floating over the ink mountains
  ctx.strokeStyle = 'rgba(240, 206, 126, 0.36)';
  ctx.lineWidth = 3;
  for (let band = 0; band < 3; band++) {
    ctx.beginPath();
    for (let x = 0; x <= width; x += 24) {
      const t = (x / width) * Math.PI * 2;
      const y = height * (0.58 + band * 0.065) + Math.sin(t * 6.0 + band * 1.4) * 18;
      if (x === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  // Painted detailed Gongbi lotus leaves, buds & multi-layer crimson-pink lotus blossoms around skirt
  for (let i = 0; i < 16; i++) {
    const x = ((i + 0.5) / 16) * width;
    const y = height * (0.71 + Math.sin(i * 1.8) * 0.045);

    // Painted lotus pads
    ctx.fillStyle = 'rgba(34, 86, 76, 0.52)';
    ctx.beginPath();
    ctx.ellipse(x + 28, y + 42, 46, 22, -0.25, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = 'rgba(182, 214, 198, 0.35)';
    ctx.lineWidth = 1.6;
    for (let v = -2; v <= 2; v++) {
      ctx.beginPath();
      ctx.moveTo(x + 28, y + 42);
      ctx.lineTo(x + 28 + v * 16, y + 42 + (v % 2 === 0 ? -14 : 15));
      ctx.stroke();
    }

    // Graceful ink stem
    ctx.strokeStyle = 'rgba(46, 94, 80, 0.62)';
    ctx.lineWidth = 3.2;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.quadraticCurveTo(x - 14, y + 72, x + 6, height * 0.93);
    ctx.stroke();

    // Multi-layered crimson-blush lotus blossom
    ctx.save();
    ctx.translate(x, y);
    for (let p = -3; p <= 3; p++) {
      ctx.save();
      ctx.rotate(p * 0.30);
      const pGrad = ctx.createLinearGradient(0, -44, 0, 6);
      pGrad.addColorStop(0, 'rgba(186, 44, 66, 0.90)');
      pGrad.addColorStop(0.55, 'rgba(232, 126, 142, 0.86)');
      pGrad.addColorStop(1, 'rgba(252, 222, 220, 0.86)');
      ctx.fillStyle = pGrad;
      ctx.beginPath();
      ctx.ellipse(0, -20, 10.5, 25, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
    ctx.fillStyle = '#f0c460';
    ctx.beginPath();
    ctx.arc(0, -2, 6.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  // Crisp 72-fold vertical knife-pleat shading & specular ridges
  const pleats = 72;
  for (let i = 0; i < pleats; i++) {
    const x = (i / pleats) * width;
    const w = width / pleats;
    const pg = ctx.createLinearGradient(x, 0, x + w, 0);
    pg.addColorStop(0.0, 'rgba(26, 48, 46, 0.28)');
    pg.addColorStop(0.28, 'rgba(255, 250, 244, 0.16)');
    pg.addColorStop(0.65, 'rgba(255, 250, 244, 0.0)');
    pg.addColorStop(1.0, 'rgba(26, 48, 46, 0.28)');
    ctx.fillStyle = pg;
    ctx.fillRect(x, 0, w, height);
  }

  // Multi-tiered Imperial Crimson & Gold Fretwork Brocade Hem Band
  ctx.fillStyle = '#dfb55c';
  ctx.fillRect(0, height * 0.912, width, 11);
  ctx.fillStyle = '#8a1b2b';
  ctx.fillRect(0, height * 0.926, width, 38);
  ctx.strokeStyle = 'rgba(244, 206, 116, 0.82)';
  ctx.lineWidth = 3.2;
  for (let x = 0; x < width; x += 64) {
    ctx.strokeRect(x + 8, height * 0.933, 48, 24);
    ctx.strokeRect(x + 18, height * 0.939, 28, 12);
  }
  ctx.fillStyle = '#ecc56e';
  ctx.fillRect(0, height * 0.968, width, 11);

  return configureTexture(canvas, maxAniso, true);
}

/**
 * 512x512 Sheer Translucent Chiffon Overskirt (Sa Quần) Texture
 * Luminous pale celadon-pearl gauze with subtle gold-dust sparkles & golden woven hem.
 */
function createChiffonTexture(maxAniso: number): THREE.CanvasTexture {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;

  const grad = ctx.createLinearGradient(0, 0, 0, size);
  grad.addColorStop(0.0, 'rgba(244, 240, 236, 0.55)');
  grad.addColorStop(0.45, 'rgba(222, 240, 235, 0.42)');
  grad.addColorStop(0.85, 'rgba(182, 224, 214, 0.52)');
  grad.addColorStop(1.0, 'rgba(232, 192, 112, 0.88)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  // Shimmering woven gold-dust stardust flecks across lower sheer gauze
  for (let i = 0; i < 180; i++) {
    const x = ((i * 223) % 509);
    const y = size * 0.45 + ((i * 137) % 260);
    ctx.fillStyle = 'rgba(248, 224, 152, 0.65)';
    ctx.beginPath();
    ctx.arc(x, y, 1.5 + (i % 2), 0, Math.PI * 2);
    ctx.fill();
  }

  // Delicate golden embroidered edge line
  ctx.fillStyle = 'rgba(236, 198, 108, 0.92)';
  ctx.fillRect(0, size - 16, size, 10);

  return configureTexture(canvas, maxAniso, true);
}

/** 1024x512 Imperial Crimson-Vermilion & 24K Gold Brocade Waist Corset (Yêu Phong) */
function createSashTexture(maxAniso: number): THREE.CanvasTexture {
  const width = 1024;
  const height = 512;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d')!;

  const grad = ctx.createLinearGradient(0, 0, 0, height);
  grad.addColorStop(0.0, '#7e1625');
  grad.addColorStop(0.5, '#b22539');
  grad.addColorStop(1.0, '#6c111e');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, width, height);

  // Double gold brocade borders
  ctx.fillStyle = '#e4ba60';
  ctx.fillRect(0, 18, width, 18);
  ctx.fillRect(0, height - 36, width, 18);
  ctx.fillStyle = '#f6da8a';
  ctx.fillRect(0, 44, width, 6);
  ctx.fillRect(0, height - 50, width, 6);

  // Intricate repeating golden cloud-phoenix medallions
  ctx.strokeStyle = 'rgba(246, 208, 118, 0.82)';
  ctx.lineWidth = 4.5;
  for (let x = 48; x < width; x += 96) {
    ctx.beginPath();
    ctx.arc(x, height * 0.5, 32, 0, Math.PI * 1.5);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(x + 28, height * 0.5, 20, Math.PI * 0.5, Math.PI * 2.0);
    ctx.stroke();
    ctx.fillStyle = 'rgba(246, 212, 128, 0.72)';
    ctx.beginPath();
    ctx.arc(x, height * 0.5, 7, 0, Math.PI * 2);
    ctx.fill();
  }

  return configureTexture(canvas, maxAniso, true);
}

/** 512x512 Translucent Coral-Peach & Gold Selvage Celestial Silk Ribbon (Pibo) */
function createRibbonTexture(maxAniso: number): THREE.CanvasTexture {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;

  const grad = ctx.createLinearGradient(0, 0, size, 0);
  grad.addColorStop(0.0, 'rgba(218, 128, 134, 0.84)');
  grad.addColorStop(0.22, 'rgba(238, 178, 178, 0.72)');
  grad.addColorStop(0.5, 'rgba(250, 214, 208, 0.64)');
  grad.addColorStop(0.78, 'rgba(238, 178, 178, 0.72)');
  grad.addColorStop(1.0, 'rgba(218, 128, 134, 0.84)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  ctx.fillStyle = 'rgba(232, 188, 96, 0.92)';
  ctx.fillRect(10, 0, 12, size);
  ctx.fillRect(size - 22, 0, 12, size);

  return configureTexture(canvas, maxAniso, false);
}

/** 1024x1024 Lustrous Multi-Tone Raven-Espresso Silk Hair Strand Texture */
function createHairTexture(maxAniso: number, featheredTips: boolean): THREE.CanvasTexture {
  const size = 1024;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;

  if (!featheredTips) {
    ctx.fillStyle = '#0e0b0f';
    ctx.fillRect(0, 0, size, size);
  } else {
    ctx.clearRect(0, 0, size, size);
  }

  // Hundreds of fine lustrous silk hair fibers (gives rich Kajiya-Kay & bump-mapped strand sheen!)
  for (let i = 0; i < 680; i++) {
    const u = i / 680;
    const x = u * size;
    const edgeFade = featheredTips ? Math.sin(u * Math.PI) : 1.0;
    const tipReach = featheredTips
      ? size * (0.62 + 0.36 * edgeFade * (0.65 + 0.35 * Math.sin(i * 2.7)))
      : size;
    const bright = 18 + Math.round(Math.sin(i * 1.9) * 14 + Math.cos(i * 5.1) * 10);
    const alpha = featheredTips ? Math.min(1, 0.45 + 0.55 * edgeFade) : 1.0;
    ctx.strokeStyle = `rgba(${bright + 8}, ${bright + 4}, ${bright + 10}, ${alpha})`;
    ctx.lineWidth = featheredTips ? 2.4 : 1.8;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.bezierCurveTo(
      x + Math.sin(i * 0.7) * 6,
      tipReach * 0.35,
      x - Math.sin(i * 0.7) * 6,
      tipReach * 0.72,
      x + Math.cos(i * 1.3) * 4,
      tipReach,
    );
    ctx.stroke();
  }

  // Soft root-to-tip sheen band
  const rootGrad = ctx.createLinearGradient(0, 0, 0, size);
  rootGrad.addColorStop(0.0, 'rgba(6, 4, 8, 0.35)');
  rootGrad.addColorStop(0.35, 'rgba(38, 30, 42, 0.08)');
  rootGrad.addColorStop(1.0, 'rgba(6, 4, 8, 0.25)');
  ctx.fillStyle = rootGrad;
  ctx.fillRect(0, 0, size, size);

  return configureTexture(canvas, maxAniso, !featheredTips);
}

/**
 * 1024x1024 Museum-Grade Traditional Gongbi (Công Bút) Painted Round Silk Fan Texture
 * Antique silk cream + ink weeping willow + layered blooming pink lotus + dragonfly + crimson seal.
 */
function createFanTexture(maxAniso: number): THREE.CanvasTexture {
  const size = 1024;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;

  const bg = ctx.createRadialGradient(size * 0.5, size * 0.5, 40, size * 0.5, size * 0.5, size * 0.52);
  bg.addColorStop(0.0, '#f0e4ce');
  bg.addColorStop(0.72, '#e2d1ae');
  bg.addColorStop(1.0, '#cbb58c');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, size, size);

  // Subtle woven silk fan grain
  ctx.strokeStyle = 'rgba(130, 108, 72, 0.08)';
  ctx.lineWidth = 1;
  for (let i = 0; i < size; i += 6) {
    ctx.beginPath();
    ctx.moveTo(0, i);
    ctx.lineTo(size, i);
    ctx.stroke();
  }

  // Graceful ink-wash weeping willow branch draping from top-left
  ctx.strokeStyle = 'rgba(46, 76, 60, 0.72)';
  ctx.lineWidth = 5;
  ctx.beginPath();
  ctx.moveTo(size * 0.18, size * 0.18);
  ctx.quadraticCurveTo(size * 0.44, size * 0.24, size * 0.68, size * 0.16);
  ctx.stroke();
  for (let b = 0; b < 5; b++) {
    const sx = size * (0.24 + b * 0.10);
    ctx.strokeStyle = 'rgba(54, 96, 74, 0.52)';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(sx, size * 0.20);
    ctx.quadraticCurveTo(sx - 18, size * 0.36, sx - 28, size * 0.48);
    ctx.stroke();
    ctx.fillStyle = 'rgba(66, 118, 88, 0.62)';
    for (let l = 0; l < 6; l++) {
      const ly = size * 0.24 + l * 36;
      const lx = sx - l * 5;
      ctx.beginPath();
      ctx.ellipse(lx + (l % 2 === 0 ? 10 : -10), ly, 14, 3.8, l % 2 === 0 ? 0.6 : -0.6, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Ink-wash lotus stems & rich jade-emerald lotus pads with veining
  ctx.strokeStyle = 'rgba(38, 78, 64, 0.85)';
  ctx.lineWidth = 8;
  ctx.beginPath();
  ctx.moveTo(size * 0.20, size * 0.84);
  ctx.quadraticCurveTo(size * 0.42, size * 0.58, size * 0.64, size * 0.46);
  ctx.stroke();

  const drawLotusPad = (px: number, py: number, rx: number, ry: number, rot: number) => {
    ctx.save();
    ctx.translate(px, py);
    ctx.rotate(rot);
    const padG = ctx.createRadialGradient(0, 0, 8, 0, 0, rx);
    padG.addColorStop(0, 'rgba(42, 98, 82, 0.86)');
    padG.addColorStop(1, 'rgba(68, 126, 104, 0.62)');
    ctx.fillStyle = padG;
    ctx.beginPath();
    ctx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = 'rgba(218, 232, 214, 0.36)';
    ctx.lineWidth = 2;
    for (let a = 0; a < 9; a++) {
      const ang = (a / 9) * Math.PI * 2;
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.lineTo(Math.cos(ang) * rx * 0.9, Math.sin(ang) * ry * 0.9);
      ctx.stroke();
    }
    ctx.restore();
  };
  drawLotusPad(size * 0.38, size * 0.68, 118, 66, -0.28);
  drawLotusPad(size * 0.66, size * 0.72, 82, 46, 0.32);

  // Rich Gongbi layered blooming lotus blossom
  ctx.save();
  ctx.translate(size * 0.60, size * 0.48);
  for (let layer = 0; layer < 2; layer++) {
    const count = layer === 0 ? 7 : 5;
    const scale = layer === 0 ? 1.0 : 0.72;
    for (let i = 0; i < count; i++) {
      const p = i - (count - 1) * 0.5;
      ctx.save();
      ctx.rotate(p * 0.36);
      const pg = ctx.createLinearGradient(0, -125 * scale, 0, 12);
      pg.addColorStop(0.0, '#a8223a');
      pg.addColorStop(0.45, '#df687e');
      pg.addColorStop(0.85, '#f6ccd0');
      pg.addColorStop(1.0, '#fbf0e6');
      ctx.fillStyle = pg;
      ctx.beginPath();
      ctx.ellipse(0, -56 * scale, 30 * scale, 68 * scale, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = 'rgba(156, 36, 56, 0.42)';
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.restore();
    }
  }
  ctx.fillStyle = '#e5b040';
  ctx.beginPath();
  ctx.arc(0, -10, 18, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  // Traditional red square artist seal stamp (Triện Đỏ)
  ctx.fillStyle = 'rgba(176, 34, 34, 0.85)';
  ctx.fillRect(size * 0.74, size * 0.28, 36, 36);
  ctx.strokeStyle = '#efe2ca';
  ctx.lineWidth = 3;
  ctx.strokeRect(size * 0.74 + 6, size * 0.28 + 6, 24, 24);

  // Gold circular inner border
  ctx.strokeStyle = 'rgba(178, 136, 62, 0.78)';
  ctx.lineWidth = 8;
  ctx.beginPath();
  ctx.arc(size * 0.5, size * 0.5, size * 0.455, 0, Math.PI * 2);
  ctx.stroke();

  return configureTexture(canvas, maxAniso, false);
}

function createRichGradientTexture(
  stops: Array<[number, string]>,
  maxAniso: number,
  veins = false,
): THREE.CanvasTexture {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const grad = ctx.createLinearGradient(0, 0, 0, size);
  for (const [pos, col] of stops) grad.addColorStop(pos, col);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  if (veins) {
    ctx.strokeStyle = 'rgba(235, 255, 246, 0.22)';
    ctx.lineWidth = 3;
    for (let i = 0; i < 14; i++) {
      ctx.beginPath();
      ctx.moveTo(0, (i / 14) * size);
      ctx.bezierCurveTo(size * 0.35, (i / 14) * size + 18, size * 0.7, (i / 14) * size - 16, size, (i / 14) * size + 6);
      ctx.stroke();
    }
  }
  return configureTexture(canvas, maxAniso, true);
}

export function createLakesideNpcTextures(maxAniso: number): LakesideNpcTextures {
  const face = createFaceTexture(maxAniso);
  const eye = createEyeTexture(maxAniso);
  const skin = createSkinTexture(maxAniso);
  const bodice = createBodiceTexture(maxAniso);
  const cloudCollar = createCloudCollarTexture(maxAniso);
  const collar = createCollarTexture(maxAniso);
  const skirt = createSkirtTexture(maxAniso);
  const chiffon = createChiffonTexture(maxAniso);
  const sash = createSashTexture(maxAniso);
  const ribbon = createRibbonTexture(maxAniso);
  const hair = createHairTexture(maxAniso, false);
  const hairWisps = createHairTexture(maxAniso, true);
  const fan = createFanTexture(maxAniso);
  const gold = createRichGradientTexture(
    [
      [0.0, '#f7d882'],
      [0.45, '#d9a748'],
      [0.82, '#a87624'],
      [1.0, '#e8c166'],
    ],
    maxAniso,
  );
  const jade = createRichGradientTexture(
    [
      [0.0, '#9ae6ca'],
      [0.45, '#4eb494'],
      [0.85, '#26725c'],
      [1.0, '#69cca9'],
    ],
    maxAniso,
    true,
  );
  const pearl = createRichGradientTexture(
    [
      [0.0, '#fffbf6'],
      [0.5, '#f2e6dc'],
      [1.0, '#decbc2'],
    ],
    maxAniso,
  );

  return {
    face,
    eye,
    skin,
    bodice,
    cloudCollar,
    collar,
    skirt,
    chiffon,
    sash,
    ribbon,
    hair,
    hairWisps,
    fan,
    gold,
    jade,
    pearl,
    dispose: () => {
      face.dispose();
      eye.dispose();
      skin.dispose();
      bodice.dispose();
      cloudCollar.dispose();
      collar.dispose();
      skirt.dispose();
      chiffon.dispose();
      sash.dispose();
      ribbon.dispose();
      hair.dispose();
      hairWisps.dispose();
      fan.dispose();
      gold.dispose();
      jade.dispose();
      pearl.dispose();
    },
  };
}
