import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import {
  CAFE_PATH_LENGTH, CAFE_PATH_START, cafePathOffset, getCoffeeShopSites,
  hash2i, sampleTerrain, type CoffeeShopSite,
} from './math';

type Finish = number | { tint: number; surface: 'timber' | 'stone' };

export function createCoffeeShopGeometries(seedNum: number): THREE.BufferGeometry[] {
  return getCoffeeShopSites(seedNum).map((site, i) => createCoffeeShopGeometry(site, i, seedNum));
}

/** A timber coffee pavilion on a stone plinth. The serving counter and deck face local +Z. */
function createCoffeeShopGeometry(site: CoffeeShopSite, variant: number, seedNum: number): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const timber: Finish = { tint: 0x886044, surface: 'timber' };
  const endGrain: Finish = { tint: 0x50392c, surface: 'timber' };
  const deckBoards: Finish[] = [{ tint: 0xaa8058, surface: 'timber' }, { tint: 0x99714e, surface: 'timber' }];
  const stone: Finish = { tint: 0x787869, surface: 'stone' };
  const brass = 0xae8651;
  const roof = [0x53594f, 0x665147, 0x49585a][variant];
  const canvas = [0xe5d4af, 0xd2c4a4, 0xbcc7a5][variant];
  const deckY = 0.86;

  function place(geo: THREE.BufferGeometry, x: number, y: number, z: number, finish: Finish, glow = 0, woodAxis = 2) {
    geo.translate(x, y, z);
    const color = new THREE.Color(typeof finish === 'number' ? finish : finish.tint);
    const pattern = typeof finish === 'number' ? 0 : finish.surface === 'stone' ? 4 : woodAxis;
    const n = geo.getAttribute('position').count;
    const colors = new Float32Array(n * 3);
    const finishes = new Float32Array(n * 2);
    for (let i = 0; i < n; i++) {
      color.toArray(colors, i * 3);
      finishes[i * 2] = pattern;
      finishes[i * 2 + 1] = glow;
    }
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    geo.setAttribute('aFinish', new THREE.BufferAttribute(finishes, 2));
    parts.push(geo);
  }

  function box(x: number, y: number, z: number, w: number, h: number, d: number, finish: Finish, pitch = 0, glow = 0) {
    const grainAxis = w >= h && w >= d ? 1 : h >= d ? 2 : 3;
    place(new THREE.BoxGeometry(w, h, d).rotateX(pitch), x, y, z, finish, glow, grainAxis);
  }

  function round(x: number, y: number, z: number, top: number, bottom: number, h: number, finish: Finish, sides = 10) {
    place(new THREE.CylinderGeometry(top, bottom, h, sides), x, y, z, finish);
  }

  // A low stone retaining wall supports the entire deck, including its downhill edge.
  box(0, -0.74, 0, 16, 2.84, 11.8, stone);
  const stoneColors: Finish[] = [0x767662, 0x79776b, 0x686d5c, 0x85826d].map(tint => ({ tint, surface: 'stone' }));
  for (let i = 0; i < 14; i++) {
    const x = (i - 6.5) * 1.14;
    box(x, 0.46, 5.91, 1.10, 0.32, 0.13, stoneColors[i % 4]);
    box(x, 0.12, 5.92, 1.10, 0.32, 0.11, stoneColors[(i + 2) % 4]);
  }
  for (let row = 0; row < 26; row++) {
    box(0, deckY - 0.09, -5.75 + row * 0.46, 16.3, 0.18, 0.452, deckBoards[row % 3 === 0 ? 0 : 1]);
  }
  for (let i = 0; i < 3; i++) {
    const top = deckY * (3 - i) / 4;
    box(0, (top - 0.35) / 2, 6.18 + i * 0.44, 2.9, top + 0.35, 0.47, stone);
  }

  // Outside the level deck, bed each flagstone into the actual bank.
  function groundAt(x: number, z: number) {
    return sampleTerrain(site.x + x * site.frontZ + z * site.frontX,
      site.z - x * site.frontX + z * site.frontZ, seedNum);
  }
  const pavers = 24;
  for (let i = 0; i <= pavers; i++) {
    const t = i / pavers;
    const x = cafePathOffset(site, t);
    const z = CAFE_PATH_START + t * CAFE_PATH_LENGTH;
    const ground = groundAt(x, z);
    if (ground.anyWaterShoreProx < 1.12) break;
    const variation = hash2i(i, variant, seedNum);
    const paver = new THREE.CylinderGeometry(1, 1.07, 0.42, 6)
      .scale(1.30 - t * 0.25, 1, 0.50).rotateY((variation - 0.5) * 0.34);
    place(paver, x, ground.height - site.groundY - 0.12, z, stoneColors[Math.floor(variation * 4)]);
    if (i === 6 || i === 18) {
      const postX = x + 1.55;
      const y = groundAt(postX, z).height - site.groundY;
      box(postX, y + 0.27, z, 0.16, 0.74, 0.16, endGrain);
      box(postX, y + 0.72, z, 0.18, 0.20, 0.18, 0xffc276, 0, 1.6);
      box(postX, y + 0.84, z, 0.25, 0.06, 0.25, endGrain);
    }
  }

  const back = -4.85;
  const front = 0.95;
  const wallTop = 4.05;
  const wallH = wallTop - deckY;
  const wallY = deckY + wallH / 2;
  box(0, wallY, back, 11, wallH, 0.22, timber);
  for (const side of [-1, 1]) {
    box(side * 5.4, wallY, -1.95, 0.22, wallH, 5.8, timber);
    box(side * 5.53, 2.67, -2.2, 0.08, 1.82, 3.95, 0xc78b54, 0, 0.38);
    for (const z of [-4.25, -2.2, -0.15]) box(side * 5.6, 2.67, z, 0.14, 2.0, 0.13, endGrain);
    box(side * 4.14, 1.35, front, 2.55, 0.98, 0.18, timber);
    box(side * 4.14, 2.77, front, 2.55, 1.82, 0.08, 0xca925b, 0, 0.46);
    box(side * 4.14, 2.77, front + 0.08, 0.10, 1.86, 0.12, endGrain);
  }
  for (const x of [-5.4, -2.8, 0, 2.8, 5.4]) box(x, wallY, front + 0.11, 0.19, wallH, 0.24, endGrain);
  box(0, wallTop - 0.14, front + 0.10, 11.1, 0.28, 0.27, endGrain);
  // Open serving hatch, espresso machine and cup stacks, visible between the front posts.
  box(1.4, 1.38, 0.68, 2.62, 1.04, 0.94, timber);
  box(1.4, 1.97, 0.76, 2.82, 0.14, 1.13, endGrain);
  box(0.85, 2.32, 0.68, 0.78, 0.58, 0.46, 0x586864);
  for (const x of [1.72, 1.98, 2.24]) round(x, 2.14, 0.99, 0.105, 0.076, 0.20, 0xe5d6bd);
  for (const y of [2.28, 3.05]) {
    box(0.2, y, back + 0.4, 7.8, 0.12, 0.6, endGrain);
    box(0.2, y - 0.08, back + 0.65, 7.25, 0.05, 0.08, 0xffc37b, 0, 1.4);
  }

  // Gable prism, two pitched roof planes, standing seams and a ridge cap.
  const ridgeZ = (front + back) * 0.5;
  const rise = 1.82;
  const run = 3.85;
  const pitch = Math.atan2(rise, run);
  const ridgeY = wallTop + 2.9 * rise / run;
  const gableH = ridgeY - wallTop;
  const gable = new THREE.CylinderGeometry(1, 1, 1, 3, 1, false, Math.PI / 2)
    .rotateZ(Math.PI / 2).scale(11, gableH / 1.5, 2.9 / Math.sin(Math.PI / 3));
  place(gable, 0, wallTop + gableH / 3, ridgeZ, timber);
  const panelLength = Math.hypot(run, rise);
  for (const side of [-1, 1]) {
    const z = ridgeZ + side * run / 2;
    const y = ridgeY - rise / 2;
    box(0, y, z, 12.65, 0.19, panelLength, roof, side * pitch);
    for (let i = -5; i <= 5; i++) {
      box(i * 1.08, y + 0.11, z, 0.055, 0.08, panelLength, roof, side * pitch);
    }
  }
  box(0, ridgeY + 0.13, ridgeZ, 12.75, 0.16, 0.24, roof);

  // A carved cup with a brass handle marks the hatch.
  box(1.4, 3.47, 1.21, 1.65, 0.76, 0.16, endGrain);
  round(1.35, 3.47, 1.37, 0.24, 0.17, 0.31, 0xecd7ae);
  place(new THREE.TorusGeometry(0.105, 0.036, 5, 12), 1.59, 3.49, 1.40, brass);
  box(1.35, 3.28, 1.39, 0.62, 0.055, 0.20, 0xecd7ae);

  function seating(x: number, z: number, umbrella: boolean) {
    round(x, deckY + 0.4, z, 0.09, 0.18, 0.80, endGrain);
    round(x, deckY + 0.82, z, 0.86, 0.86, 0.12, timber, 14);
    for (const side of [-1, 1]) {
      const seatX = x + side * 1.27;
      round(seatX, deckY + 0.26, z, 0.12, 0.18, 0.52, endGrain);
      round(seatX, deckY + 0.53, z, 0.34, 0.34, 0.10, timber);
      box(seatX + side * 0.29, deckY + 0.80, z, 0.08, 0.56, 0.57, timber);
    }
    if (umbrella) {
      round(x, deckY + 1.75, z, 0.057, 0.07, 3.5, brass, 8);
      round(x, deckY + 3.18, z, 0.10, 1.85, 0.63, canvas, 8);
      round(x, deckY + 2.82, z, 1.85, 1.80, 0.11, canvas, 8);
    }
  }
  seating(-4.3, 3.66, true);
  seating(4.1, 3.72, variant !== 1);
  seating(0, 3.26, false);

  for (const side of [-1, 1]) {
    for (const z of [-5.65, 0, 5.65]) box(side * 7.86, deckY + 0.56, z, 0.18, 1.12, 0.18, endGrain);
    box(side * 7.86, deckY + 1.03, 0, 0.13, 0.12, 11.5, timber);
    for (const x of [1.72, 4.78]) box(side * x, deckY + 0.56, 5.65, 0.18, 1.12, 0.18, endGrain);
    box(side * 4.80, deckY + 1.03, 5.65, 6.15, 0.12, 0.14, timber);
    box(side * 1.72, deckY + 1.28, 5.65, 0.22, 0.33, 0.22, 0xffc276, 0, 1.6);
    box(side * 1.72, deckY + 1.48, 5.65, 0.32, 0.08, 0.32, endGrain);
  }

  const geometry = mergeGeometries(parts)!;
  for (const part of parts) part.dispose();
  geometry.computeBoundingSphere();
  return geometry;
}
