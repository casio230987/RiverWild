import test from 'node:test';
import assert from 'node:assert/strict';
import {
  CHUNK_SIZE,
  DEFAULT_SEED,
  computeRiverCurvilinearUv,
  getSideLakeBasin,
  hashSeed,
  isRayOccludedByMountains,
  sampleRiverAtZ,
  sampleTerrain,
  sampleTerrainNormal,
  sampleWaterSurfaceAt,
} from './math';
import { buildVegetationData } from './chunkWorker';
import { buildChunkBoulders } from './boulderGeometry';

test('hashSeed is deterministic and distinct across seeds', () => {
  const s1 = hashSeed(DEFAULT_SEED);
  const s2 = hashSeed(DEFAULT_SEED);
  const s3 = hashSeed('emerald-gorge-42');
  assert.equal(s1, s2);
  assert.notEqual(s1, s3);
});

test('river channel is continuous, monotonic-trending downstream, and has coherent tangent', () => {
  const seed = hashSeed(DEFAULT_SEED);
  const r0 = sampleRiverAtZ(0, seed);
  const r1 = sampleRiverAtZ(-5, seed);
  const rFar = sampleRiverAtZ(-2000, seed);

  // Tangent vector should be unit length pointing downstream (-Z)
  assert.ok(Math.abs(Math.hypot(r0.tangentX, r0.tangentZ) - 1) < 1e-4);
  assert.ok(r0.tangentZ < 0);

  // Adjacent samples should not jump discontinuously
  assert.ok(Math.abs(r1.centerX - r0.centerX) < 10);
  assert.ok(Math.abs(r1.waterLevel - r0.waterLevel) < 0.2);

  // Downstream water level gently descends over 2km
  assert.ok(rFar.waterLevel < r0.waterLevel);
});

test('terrain height and boundary normals are deterministic and seamless across chunk borders', () => {
  const seed = hashSeed(DEFAULT_SEED);
  const borderX = CHUNK_SIZE;
  const wz = -240;

  const tA = sampleTerrain(borderX, wz, seed);
  const tB = sampleTerrain(borderX, wz, seed);
  assert.equal(tA.height, tB.height);
  assert.equal(tA.waterLevel, tB.waterLevel);

  const nA = sampleTerrainNormal(borderX, wz, seed, 2.0);
  const nB = sampleTerrainNormal(borderX, wz, seed, 2.0);
  assert.deepEqual(nA, nB);
  assert.ok(Math.abs(Math.hypot(nA[0], nA[1], nA[2]) - 1) < 1e-4);

  // River center is carved below waterLevel
  const river = sampleRiverAtZ(wz, seed);
  const centerSample = sampleTerrain(river.centerX, wz, seed);
  assert.ok(centerSample.height < centerSample.waterLevel);

  // Far flanking mountain ridges rise well above river water level
  const flankSample = sampleTerrain(river.centerX + 360, wz, seed);
  assert.ok(flankSample.height > flankSample.waterLevel + 20);
});

test('different seeds produce different watershed geometry', () => {
  const sA = hashSeed('riverwild-01');
  const sB = hashSeed('monsoon-valley-99');
  const tA = sampleTerrain(120, -450, sA);
  const tB = sampleTerrain(120, -450, sB);
  assert.notEqual(tA.height, tB.height);
});

test('5x extended range produces towering distant alpine massifs with finite normals out to 5km', () => {
  const seed = hashSeed(DEFAULT_SEED);
  const wz = -4200;
  const river = sampleRiverAtZ(wz, seed);
  let maxPeakAboveWater = 0;

  for (let offset = 900; offset <= 3200; offset += 250) {
    const sample = sampleTerrain(river.centerX + offset, wz, seed);
    assert.ok(Number.isFinite(sample.height));
    const above = sample.height - sample.waterLevel;
    if (above > maxPeakAboveWater) maxPeakAboveWater = above;

    const normal = sampleTerrainNormal(river.centerX + offset, wz, seed, 8.0);
    assert.ok(Math.abs(Math.hypot(normal[0], normal[1], normal[2]) - 1) < 1e-4);
  }

  // Towering distant volcanic massifs should rise > 180m above the river corridor
  assert.ok(maxPeakAboveWater > 180, `Expected towering distant peaks > 180m, got ${maxPeakAboveWater.toFixed(1)}m`);
});

test('river core channel stays strictly submerged without dams or dry breaks over 5km', () => {
  const seed = hashSeed(DEFAULT_SEED);
  for (let i = 0; i < 500; i++) {
    const wz = 200 - i * 10;
    const river = sampleRiverAtZ(wz, seed);
    const cosAngle = 1 / Math.hypot(1, river.slopeX);
    for (const frac of [-0.45, 0, 0.45]) {
      const wx = river.centerX + (frac * river.halfWidth) / cosAngle;
      const sample = sampleTerrain(wx, wz, seed);
      assert.ok(
        sample.height < river.waterLevel - 0.85,
        `River channel blocked at wz=${wz}, frac=${frac}: bed=${sample.height.toFixed(2)}, water=${river.waterLevel.toFixed(2)}`,
      );
    }
  }
});

test('curvilinear river UVs are continuous across chunk borders and orthogonal to channel flow', () => {
  const seed = hashSeed(DEFAULT_SEED);
  let prevAlong = -Infinity;

  for (let wz = 0; wz >= -1600; wz -= 20) {
    const r = sampleRiverAtZ(wz, seed);
    const [acrossCenter, alongCenter] = computeRiverCurvilinearUv(r.centerX, wz, r);
    assert.ok(Math.abs(acrossCenter) < 1e-6);
    assert.ok(alongCenter > prevAlong, `Expected strictly increasing downstream coordinate at wz=${wz}`);
    prevAlong = alongCenter;

    // Step 1m perpendicular to tangent: across should increase by ~1m while along stays constant
    const perpX = -r.tangentZ;
    const perpZ = r.tangentX;
    const rStep = sampleRiverAtZ(wz + perpZ, seed);
    const [acrossStep, alongStep] = computeRiverCurvilinearUv(r.centerX + perpX, wz + perpZ, rStep);
    assert.ok(Math.abs(acrossStep - 1.0) < 0.05, `Expected across step ~1m, got ${acrossStep}`);
    assert.ok(Math.abs(alongStep - alongCenter) < 0.08, `Expected along orthogonal to cross-section, delta=${alongStep - alongCenter}`);
  }
});

test('solid mountains along sun direction occlude lower valley points while high crests remain sunlit', () => {
  const seed = hashSeed(DEFAULT_SEED);
  // Matches engine uSunDir = normalize(0.60, 0.27, -0.75)
  const len = Math.hypot(0.60, 0.27, -0.75);
  const sx = 0.60 / len;
  const sy = 0.27 / len;
  const sz = -0.75 / len;

  let occludedValleyPoints = 0;
  let sunlitRidgePoints = 0;

  for (let wz = -100; wz >= -1600; wz -= 100) {
    const r = sampleRiverAtZ(wz, seed);
    if (isRayOccludedByMountains(r.centerX, r.waterLevel + 1.5, wz, sx, sy, sz, seed, 1750, 20)) {
      occludedValleyPoints++;
    }
    // Check elevated sunward ridge crest
    const crest = sampleTerrain(r.centerX + 350, wz, seed);
    if (!isRayOccludedByMountains(r.centerX + 350, crest.height + 120, wz, sx, sy, sz, seed, 1750, 20)) {
      sunlitRidgePoints++;
    }
  }

  assert.ok(occludedValleyPoints >= 2, `Expected mountain ridges to shadow valley floor points, found ${occludedValleyPoints}`);
  assert.ok(sunlitRidgePoints >= 2, `Expected high exposed crests to receive sunlight, found ${sunlitRidgePoints}`);
});

test('occasional side-branching small creek connects continuously from main river to lake basin', () => {
  const seed = hashSeed(DEFAULT_SEED);
  const basin0 = getSideLakeBasin(seed, 0);
  const basin1 = getSideLakeBasin(seed, 1);

  assert.ok(basin1.joinZ < basin0.joinZ - 600, 'Basins appear occasionally downstream');
  assert.ok(basin0.lakeRadius >= 70 && basin0.meadowRadius > basin0.lakeRadius + 100);

  // Every point along the branching small creek centerline is strictly submerged below local water level
  for (const pt of basin0.creekPts) {
    assert.ok(pt.hw < 14, `Expected small creek half-width, got ${pt.hw}`);
    const t = sampleTerrain(pt.x, pt.z, seed);
    const w = sampleWaterSurfaceAt(pt.x, pt.z, seed);
    assert.ok(
      t.height < w.waterLevel - 0.55,
      `Creek centerline must stay submerged at (${pt.x.toFixed(1)}, ${pt.z.toFixed(1)}): bed=${t.height.toFixed(2)}, water=${w.waterLevel.toFixed(2)}`,
    );
  }

  // Lake center is deep and continuously water-filled
  const lakeCenter = sampleTerrain(basin0.lakeX, basin0.lakeZ, seed);
  assert.ok(lakeCenter.height < basin0.lakeWaterLevel - 2.0);
});

test('lakeside ground has moss/gravel shore, inner 50% flat grass-only belt, and outer 50% tree belt', () => {
  const seed = hashSeed(DEFAULT_SEED);
  const basin = getSideLakeBasin(seed, 0);
  const meadowSpan = basin.meadowRadius - basin.lakeRadius;

  // 1) Immediate shore (sát hồ) should have rich moss & gravel (high gravelMask & moisture)
  let shoreChecked = 0;
  for (let i = 0; i < 8; i++) {
    const angle = (i / 8) * Math.PI * 2;
    const ux = Math.cos(angle);
    const uz = Math.sin(angle);
    // Find actual lobed shore radius along this ray by scanning near lakeRadius
    let rShore = basin.lakeRadius;
    for (let r = basin.lakeRadius * 0.78; r <= basin.lakeRadius * 1.25; r += 2) {
      const s = sampleTerrain(basin.lakeX + ux * r, basin.lakeZ + uz * r, seed);
      if (s.height >= basin.lakeWaterLevel) {
        rShore = r;
        break;
      }
    }
    const rim = sampleTerrain(basin.lakeX + ux * (rShore + 2.5), basin.lakeZ + uz * (rShore + 2.5), seed);
    if (rim.height >= basin.lakeWaterLevel && rim.riverDist > rim.riverHalfWidth + 40) {
      shoreChecked++;
      assert.ok(rim.gravelMask >= 0.45, `Expected gravelMask >= 0.45 at shore, got ${rim.gravelMask.toFixed(2)}`);
      assert.ok(rim.moisture >= 0.78, `Expected high shoreline moss moisture >= 0.78, got ${rim.moisture.toFixed(2)}`);
    }
  }
  assert.ok(shoreChecked >= 4);

  // 2) Inner 50% of lakeside ground: flat grass-only clearing (zero canopyPotential, ny > 0.97)
  let innerFlatSamples = 0;
  for (let i = 0; i < 8; i++) {
    const angle = (i / 8) * Math.PI * 2;
    const distFromCenter = basin.lakeRadius + meadowSpan * 0.28;
    const wx = basin.lakeX + Math.cos(angle) * distFromCenter;
    const wz = basin.lakeZ + Math.sin(angle) * distFromCenter;
    const t = sampleTerrain(wx, wz, seed);
    const [, ny] = sampleTerrainNormal(wx, wz, seed, 3.0);
    if (t.height < t.waterLevel) continue;

    innerFlatSamples++;
    assert.ok(t.clearingMask > 0.65, `Expected inner 50% clearingMask > 0.65 at (${wx.toFixed(1)}, ${wz.toFixed(1)})`);
    assert.equal(t.canopyPotential, 0, 'Inner 50% must suppress tree canopy completely');
    assert.ok(ny > 0.97, `Expected flat ground normal ny > 0.97, got ${ny.toFixed(3)}`);
  }
  assert.ok(innerFlatSamples >= 6);

  // 3) Outer 50% of lakeside ground: clearing ends and trees are allowed cleanly
  let outerTreeSamples = 0;
  for (let i = 0; i < 8; i++) {
    const angle = (i / 8) * Math.PI * 2;
    const distFromCenter = basin.lakeRadius + meadowSpan * 0.76;
    const wx = basin.lakeX + Math.cos(angle) * distFromCenter;
    const wz = basin.lakeZ + Math.sin(angle) * distFromCenter;
    const t = sampleTerrain(wx, wz, seed);
    if (t.riverDist < t.riverHalfWidth + 45) continue;
    outerTreeSamples++;
    assert.equal(t.clearingMask, 0, 'Outer 50% must have clearingMask === 0 so trees grow');
    assert.ok(t.canopyPotential > 0.35, `Outer 50% should support trees, got canopyPotential=${t.canopyPotential.toFixed(2)}`);
  }
  assert.ok(outerTreeSamples >= 5);

  // 4) Chunk placement check: zero trees/shrubs/boulders in inner clearing, grass present at reduced density, and trees present in outer 50%
  const cx = Math.floor(basin.lakeX / CHUNK_SIZE);
  const cz = Math.floor(basin.lakeZ / CHUNK_SIZE);
  const ox = cx * CHUNK_SIZE;
  const oz = cz * CHUNK_SIZE;
  const veg = buildVegetationData(cx, cz, ox, oz, seed, 0, 1.0);
  const boulders = buildChunkBoulders(cx, cz, ox, oz, seed, 0, 1.0);

  const countInClearing = (arr: Float32Array, count: number, stride: number) => {
    let hits = 0;
    for (let i = 0; i < count; i++) {
      const wx = ox + arr[i * stride];
      const wz = oz + arr[i * stride + 2];
      if (sampleTerrain(wx, wz, seed).clearingMask > 0.35) hits++;
    }
    return hits;
  };

  assert.equal(countInClearing(veg.broadleaf.transforms, veg.broadleaf.count, 9), 0);
  assert.equal(countInClearing(veg.palm.transforms, veg.palm.count, 9), 0);
  assert.equal(countInClearing(veg.shrub.transforms, veg.shrub.count, 9), 0);
  assert.equal(countInClearing(boulders.riverSlab.transforms, boulders.riverSlab.count, 10), 0);
  assert.equal(countInClearing(boulders.bankMonolith.transforms, boulders.bankMonolith.count, 10), 0);
  assert.equal(countInClearing(boulders.lowCluster.transforms, boulders.lowCluster.count, 10), 0);

  const grassInClearing = countInClearing(veg.grass.transforms, veg.grass.count, 9);
  assert.ok(grassInClearing >= 8 && grassInClearing <= 220, `Expected moderate reduced-density grass in inner 50% clearing, got ${grassInClearing}`);

  // Also check outer 50% belt across the surrounding chunks has real trees spawned
  let outerTrees = 0;
  for (let dcz = -1; dcz <= 1; dcz++) {
    for (let dcx = -1; dcx <= 1; dcx++) {
      const cVeg = buildVegetationData(cx + dcx, cz + dcz, (cx + dcx) * CHUNK_SIZE, (cz + dcz) * CHUNK_SIZE, seed, 0, 1.0);
      for (const batch of [cVeg.broadleaf, cVeg.palm]) {
        for (let i = 0; i < batch.count; i++) {
          const wx = (cx + dcx) * CHUNK_SIZE + batch.transforms[i * 9];
          const wz = (cz + dcz) * CHUNK_SIZE + batch.transforms[i * 9 + 2];
          const dShore = Math.hypot(wx - basin.lakeX, wz - basin.lakeZ) - basin.lakeRadius;
          if (dShore >= meadowSpan * 0.45 && dShore <= meadowSpan * 1.15) {
            outerTrees++;
          }
        }
      }
    }
  }
  assert.ok(outerTrees >= 15, `Expected outer 50% belt around lake to have >= 15 trees, got ${outerTrees}`);
});



