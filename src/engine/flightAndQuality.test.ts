import test from 'node:test';
import assert from 'node:assert/strict';
import { CHUNK_SIZE, DEFAULT_SEED, getSideLakeBasin, hashSeed, sampleRiverAtZ, sampleTerrain } from '../world/math';
import { buildChunkBoulders } from '../world/boulderGeometry';
import { computeLakesideNpcPlacement } from '../world/lakesideNpcPlacement';
import {
  createEmptyInputState,
  createInitialFlightState,
  setFlightMode,
  stepFlightController,
} from './flightController';
import {
  resolveChunkPropVisibility,
  resolveDetailChunkLod,
  resolveMacroChunkLod,
} from './chunkStreamer';
import { AdaptiveQualityManager } from './qualityManager';
import {
  clampDofIntensity,
  computeSignedCoC,
  decodeFocusDist16,
  DEFAULT_DOF_ENABLED,
  DEFAULT_DOF_INTENSITY,
  DOF_INTENSITY_MAX,
  DOF_INTENSITY_MIN,
  DOF_INTENSITY_STEP,
  DOF_MAX_FOCUS_DIST,
  encodeFocusDist16,
  selectCenterNearestFocus,
  stepAutoFocusDistance,
} from './dofMath';
import {
  clampGodRayIntensity,
  DEFAULT_GOD_RAY_INTENSITY,
  GOD_RAY_MAX,
  GOD_RAY_MIN,
  GOD_RAY_STEP,
  toneModeToUniform,
} from './shaders';
import {
  computeDirectWaterBlend,
  resolveWaterDepthSample,
  shouldUseDirectWaterPipeline,
} from './waterDepthMath';
import {
  computeFishInstanceCounts,
  computeFishScale,
  computeFloraInstanceCounts,
  computeRiverLifeWindowStart,
  evaluateFishTrajectoryPoint,
  FISH_REF_SCALES,
  FISH_SCHOOL_SIZES,
  FISH_SIZE_MAX_MULT,
  FISH_SIZE_MIN_MULT,
  RIVER_LIFE_CHUNKS,
  RIVER_LIFE_SPAN_METERS,
} from '../world/riverLife';

test('flight controller flies smoothly through opening and triggers floating origin rebase', () => {
  const seed = hashSeed(DEFAULT_SEED);
  const state = createInitialFlightState(seed);
  const input = createEmptyInputState();
  const startZ = state.worldPos.z;

  let rebasedCount = 0;
  // Simulate 22 seconds of flight at 38 m/s (~830m downstream, crossing 480m rebase threshold)
  for (let i = 0; i < 440; i++) {
    const res = stepFlightController(state, input, seed, 0.05);
    if (res.rebased) rebasedCount++;
    const ground = sampleTerrain(state.worldPos.x, state.worldPos.z, seed);
    const minSurface = Math.max(ground.height, ground.waterLevel);
    assert.ok(
      state.worldPos.y >= minSurface + state.minClearance - 0.05,
      'Camera must maintain terrain/water clearance',
    );
  }

  assert.ok(state.worldPos.z < startZ - 500, 'Autopilot should travel downstream');
  assert.ok(rebasedCount >= 1 && state.originShiftCount === rebasedCount, 'Floating origin should rebase');
});

test('mode transition preserves camera pose without jumping and manual clearance prevents terrain clipping', () => {
  const seed = hashSeed(DEFAULT_SEED);
  const state = createInitialFlightState(seed);
  const input = createEmptyInputState();

  const beforePose = { ...state.worldPos, yaw: state.yaw, pitch: state.pitch };
  setFlightMode(state, 'manual');
  assert.equal(state.worldPos.x, beforePose.x);
  assert.equal(state.worldPos.y, beforePose.y);
  assert.equal(state.worldPos.z, beforePose.z);
  assert.equal(state.yaw, beforePose.yaw);
  assert.equal(state.pitch, beforePose.pitch);

  // Dive downward in manual mode and verify soft clearance holds above ground/water
  input.down = true;
  for (let i = 0; i < 160; i++) {
    stepFlightController(state, input, seed, 0.05);
  }
  const terrain = sampleTerrain(state.worldPos.x, state.worldPos.z, seed);
  const surface = Math.max(terrain.height, terrain.waterLevel);
  assert.ok(state.worldPos.y >= surface + state.minClearance - 0.01);
});

test('adaptive quality manager steps down render scale under GPU pressure with cooldown', () => {
  const qm = new AdaptiveQualityManager(false);
  qm.setMode('auto');
  qm.setTargetFps(60);

  const initialScale = qm.getEffectiveConfig().renderScale;
  let adjusted = false;

  // Feed 30ms GPU-bound frames for ~5 seconds
  for (let i = 0; i < 160; i++) {
    if (qm.recordFrame(30, 5, 27, 0.033)) {
      adjusted = true;
    }
  }

  assert.equal(adjusted, true);
  assert.ok(qm.getEffectiveConfig().renderScale < initialScale);
  const snap = qm.getSnapshot();
  assert.ok(snap.p95FrameMs >= 29);
  assert.ok(snap.gpuMs !== null && snap.gpuMs > 20);
});

test('Max LOD locks all chunks to LOD 0 without switching while OFF keeps distance-based LOD and hysteresis', () => {
  const cfg = { nearLodDist: 230, midLodDist: 490 };

  // Max LOD OFF: dynamic distance-based LOD 0 / 1 / 2 + hysteresis
  assert.equal(resolveDetailChunkLod(120, null, cfg, false), 0);
  assert.equal(resolveDetailChunkLod(350, null, cfg, false), 1);
  assert.equal(resolveDetailChunkLod(750, null, cfg, false), 2);
  // Hysteresis prevents immediate downgrade just past nearLodDist (230..305) and midLodDist (490..585)
  assert.equal(resolveDetailChunkLod(280, 0, cfg, false), 0);
  assert.equal(resolveDetailChunkLod(320, 0, cfg, false), 1);
  assert.equal(resolveDetailChunkLod(550, 1, cfg, false), 1);
  assert.equal(resolveDetailChunkLod(620, 1, cfg, false), 2);
  // Upgrades immediately when moving closer
  assert.equal(resolveDetailChunkLod(200, 2, cfg, false), 0);
  assert.equal(resolveMacroChunkLod(false), 2);

  // Max LOD ON: unconditionally LOD 0 at any distance and for any existing LOD
  assert.equal(resolveDetailChunkLod(120, null, cfg, true), 0);
  assert.equal(resolveDetailChunkLod(350, null, cfg, true), 0);
  assert.equal(resolveDetailChunkLod(2400, null, cfg, true), 0);
  assert.equal(resolveDetailChunkLod(2400, 0, cfg, true), 0);
  assert.equal(resolveDetailChunkLod(2400, 1, cfg, true), 0);
  assert.equal(resolveDetailChunkLod(2400, 2, cfg, true), 0);
  assert.equal(resolveMacroChunkLod(true), 0);
});

test('floating flora (50..1000 /chunk) and freshwater fish (10..50 /chunk) density calculators scale accurately across range', () => {
  const fMin = computeFloraInstanceCounts(50, RIVER_LIFE_CHUNKS, 10000, 7000);
  const fMid = computeFloraInstanceCounts(500, RIVER_LIFE_CHUNKS, 10000, 7000);
  const fMax = computeFloraInstanceCounts(1000, RIVER_LIFE_CHUNKS, 10000, 7000);

  assert.equal(fMin.totalItemsRepresented, 50 * RIVER_LIFE_CHUNKS);
  assert.equal(fMid.totalItemsRepresented, 500 * RIVER_LIFE_CHUNKS);
  assert.equal(fMax.totalItemsRepresented, 1000 * RIVER_LIFE_CHUNKS);
  assert.ok(fMax.flatCount > fMid.flatCount && fMid.flatCount > fMin.flatCount);
  assert.ok(fMax.rosetteCount > fMid.rosetteCount && fMid.rosetteCount > fMin.rosetteCount);

  const fishMin = computeFishInstanceCounts(10, RIVER_LIFE_CHUNKS, 600);
  const fishMax = computeFishInstanceCounts(50, RIVER_LIFE_CHUNKS, 600);
  assert.equal(fishMin.total, 10 * RIVER_LIFE_CHUNKS);
  assert.equal(fishMax.total, 50 * RIVER_LIFE_CHUNKS);
  assert.ok(fishMax.carp > 0 && fishMax.perch > 0 && fishMax.catfish > 0);
  assert.equal(fishMax.carp + fishMax.perch + fishMax.catfish, fishMax.total);

  // Symmetric long-range window covers +/- 1,024m independent of camera yaw/pitch
  const winStart = computeRiverLifeWindowStart(400, RIVER_LIFE_SPAN_METERS);
  assert.equal(winStart, 400 - RIVER_LIFE_SPAN_METERS * 0.5);
  assert.ok(RIVER_LIFE_SPAN_METERS >= 2000, 'Span must cover at least 2km across chunks');
});

test('freshwater fish swim in cohesive schools with unified heading and non-drifting underwater trajectories', () => {
  const seed = hashSeed(DEFAULT_SEED);
  let foundUpstream = false;
  let foundLooping = false;

  // Verify randomized fish scaling stays strictly within [1.0x, 1.8x] of species reference size
  for (let species = 0 as 0 | 1 | 2; species <= 2; species = (species + 1) as 0 | 1 | 2) {
    const minS = computeFishScale(species, 0, false);
    const maxS = computeFishScale(species, 1, false);
    const leadMin = computeFishScale(species, 0, true);
    assert.ok(Math.abs(minS - FISH_REF_SCALES[species] * FISH_SIZE_MIN_MULT) < 1e-6);
    assert.ok(Math.abs(maxS - FISH_REF_SCALES[species] * FISH_SIZE_MAX_MULT) < 1e-6);
    assert.ok(leadMin > minS && leadMin <= maxS);
  }

  // Test multiple schools across all 3 species
  for (let species = 0 as 0 | 1 | 2; species <= 2; species = (species + 1) as 0 | 1 | 2) {
    const schoolSize = FISH_SCHOOL_SIZES[species];
    for (let schoolIdx = 0; schoolIdx < 6; schoolIdx++) {
      const leaderIdx = schoolIdx * schoolSize;
      const mateIdx = leaderIdx + 2;

      const lead0 = evaluateFishTrajectoryPoint(leaderIdx, species, 260, 0.22, 0, seed);
      const lead1 = evaluateFishTrajectoryPoint(leaderIdx, species, 260, 0.22, 12, seed);
      const mate0 = evaluateFishTrajectoryPoint(mateIdx, species, 260, 0.22, 0, seed);
      const mate1 = evaluateFishTrajectoryPoint(mateIdx, species, 260, 0.22, 12, seed);

      // Same school ID & cohesive formation spacing (< 8.5m apart for larger 1.0x..1.8x fish)
      assert.equal(lead0.schoolId, mate0.schoolId);
      const dist0 = Math.hypot(lead0.worldX - mate0.worldX, lead0.worldZ - mate0.worldZ);
      const dist1 = Math.hypot(lead1.worldX - mate1.worldX, lead1.worldZ - mate1.worldZ);
      assert.ok(dist0 > 0.5 && dist0 < 8.5, `Schoolmates must stay in cohesive formation (got ${dist0.toFixed(2)}m)`);
      assert.ok(dist1 > 0.5 && dist1 < 8.5, `Schoolmates must remain cohesive over time (got ${dist1.toFixed(2)}m)`);

      // Unified swimming heading within the school (dot product > 0.90 allowing smooth curve follow lag)
      const headingDot = lead1.headingX * mate1.headingX + lead1.headingZ * mate1.headingZ;
      assert.ok(headingDot > 0.90, `Schoolmates must swim in unified direction (dot=${headingDot.toFixed(3)})`);

      // Submerged and strictly inside the river channel
      for (const p of [lead0, lead1, mate0, mate1]) {
        assert.ok(p.worldY < p.waterLevel - 0.2, 'Fish must stay submerged below water surface');
        assert.ok(
          Math.abs(p.acrossMeters) < p.riverHalfWidth - 1.5,
          'Fish must stay inside the river channel',
        );
      }

      if (lead0.behaviorMode === 0) {
        assert.ok(lead1.downstreamS < lead0.downstreamS - 5, 'Upstream school must swim against current');
        foundUpstream = true;
      } else {
        assert.ok(Math.abs(lead1.downstreamS - 260) < 28, 'Pool/arc school must stay near home pool');
        foundLooping = true;
      }
    }
  }

  assert.ok(foundUpstream && foundLooping, 'Population must include both upstream schools and pool-patrolling schools');
});

test('chunk boulders generate deterministically across river margins and banks without blocking central channel', () => {
  const seed = hashSeed(DEFAULT_SEED);
  const cx = 0;
  const cz = -2;
  const originX = cx * CHUNK_SIZE;
  const originZ = cz * CHUNK_SIZE;

  const first = buildChunkBoulders(cx, cz, originX, originZ, seed, 0, 1.0);
  const second = buildChunkBoulders(cx, cz, originX, originZ, seed, 0, 1.0);

  assert.equal(first.riverSlab.count, second.riverSlab.count);
  assert.equal(first.bankMonolith.count, second.bankMonolith.count);
  assert.equal(first.lowCluster.count, second.lowCluster.count);
  assert.deepEqual(Array.from(first.riverSlab.transforms), Array.from(second.riverSlab.transforms));

  let inRiverCount = 0;
  let onBankCount = 0;

  for (const batch of [first.riverSlab, first.bankMonolith, first.lowCluster]) {
    assert.equal(batch.transforms.length, batch.count * 10);
    for (let i = 0; i < batch.count; i++) {
      const o = i * 10;
      const lx = batch.transforms[o];
      const y = batch.transforms[o + 1];
      const lz = batch.transforms[o + 2];
      const sx = batch.transforms[o + 3];
      const sy = batch.transforms[o + 4];
      const sz = batch.transforms[o + 5];
      const waterLevel = batch.transforms[o + 9];

      assert.ok(Number.isFinite(lx) && Number.isFinite(y) && Number.isFinite(lz));
      assert.ok(sx > 0 && sy > 0 && sz > 0, 'Boulder scales must be positive');

      const wx = originX + lx;
      const wz = originZ + lz;
      const r = sampleRiverAtZ(wz, seed);
      const t = sampleTerrain(wx, wz, seed);
      assert.ok(Math.abs(waterLevel - r.waterLevel) < 0.05, 'Packed waterLevel must match river elevation');

      const normDist = t.riverDist / Math.max(1.0, t.riverHalfWidth);
      if (normDist < 1.0) {
        assert.ok(normDist >= 0.40, `In-river boulder must leave central channel navigable (normDist=${normDist.toFixed(2)})`);
        inRiverCount++;
      } else {
        onBankCount++;
      }
    }
  }

  assert.ok(inRiverCount >= 2, `Expected protruding in-river boulders on river chunk, got ${inRiverCount}`);
  assert.ok(onBankCount >= 4, `Expected clustered riverbank outcrops on river chunk, got ${onBankCount}`);

  // LOD 2 skips close-up boulders cleanly
  const lod2 = buildChunkBoulders(cx, cz, originX, originZ, seed, 2, 1.0);
  assert.equal(lod2.riverSlab.count + lod2.bankMonolith.count + lod2.lowCluster.count, 0);
});

test('toneModeToUniform maps Crysis, Natural, and Raw modes deterministically', () => {
  assert.equal(toneModeToUniform('crysis'), 0);
  assert.equal(toneModeToUniform('natural'), 1);
  assert.equal(toneModeToUniform('raw'), 2);
});

test('God Ray intensity range defaults to 1.0 and clamps cleanly to [0.2, 5.0] at 0.1 steps', () => {
  assert.equal(DEFAULT_GOD_RAY_INTENSITY, 1.0);
  assert.equal(GOD_RAY_MIN, 0.2);
  assert.equal(GOD_RAY_MAX, 5.0);
  assert.equal(GOD_RAY_STEP, 0.1);
  assert.equal(clampGodRayIntensity(0), 0.2);
  assert.equal(clampGodRayIntensity(7.5), 5.0);
  assert.equal(clampGodRayIntensity(2.34), 2.3);
  assert.equal(clampGodRayIntensity(Number.NaN), 1.0);
});

test('Depth of Field controls clamp cleanly and 16-bit log focus encoding round-trips accurately', () => {
  assert.equal(DEFAULT_DOF_ENABLED, true);
  assert.equal(DEFAULT_DOF_INTENSITY, 1.0);
  assert.equal(DOF_INTENSITY_MIN, 0.1);
  assert.equal(DOF_INTENSITY_MAX, 3.0);
  assert.equal(DOF_INTENSITY_STEP, 0.1);

  assert.equal(clampDofIntensity(0), 0.1);
  assert.equal(clampDofIntensity(9.5), 3.0);
  assert.equal(clampDofIntensity(1.76), 1.8);
  assert.equal(clampDofIntensity(Number.NaN), 1.0);

  for (const dist of [2.5, 18.0, 75.0, 320.0, 1400.0, 2490.0]) {
    const [r, g] = encodeFocusDist16(dist);
    const decoded = decodeFocusDist16(r, g);
    const relErr = Math.abs(decoded - dist) / dist;
    assert.ok(relErr < 0.002, `16-bit log focus round-trip error too large at ${dist}m: ${decoded}m`);
  }
});

test('Center autofocus locks onto nearest solid center object, ignores sky, and racks smoothly', () => {
  // All sky -> infinity focus
  assert.equal(selectCenterNearestFocus([8500, 8500, 8500]), DOF_MAX_FOCUS_DIST);

  // Foreground object at 24m in front of 420m mountains -> locks onto nearest solid object (2nd closest avoids 1-px noise)
  const focus = selectCenterNearestFocus([8500, 420, 415, 24.5, 25.0, 26.2, 400]);
  assert.equal(focus, 25.0);

  // Single stray twig at 8m with rest at 200m -> ignores 1-sample spike, locks onto 200m
  const noFlicker = selectCenterNearestFocus([8.0, 200, 204, 210, 8500]);
  assert.equal(noFlicker, 200);

  // Single non-sky hit still locks onto it
  assert.equal(selectCenterNearestFocus([8500, 42.0, 8500]), 42.0);

  // Smooth racking moves monotonically toward target, faster when pulling closer
  const pullIn = stepAutoFocusDistance(300, 30, 0.05, false);
  const pullOut = stepAutoFocusDistance(30, 300, 0.05, false);
  assert.ok(pullIn < 300 && pullIn > 30);
  assert.ok(pullOut > 30 && pullOut < 300);
  const inFrac = Math.abs(Math.log(pullIn) - Math.log(300)) / Math.abs(Math.log(30) - Math.log(300));
  const outFrac = Math.abs(Math.log(pullOut) - Math.log(30)) / Math.abs(Math.log(300) - Math.log(30));
  assert.ok(inFrac > outFrac, 'Rack-in to closer subject should be slightly faster than rack-out');

  // Reset snaps immediately
  assert.equal(stepAutoFocusDistance(300, 28, 0.016, true), 28);
});

test('Circle of Confusion stays zero on focused subject and scales monotonically with distance and intensity', () => {
  // Sharp deadzone on focused subject at 35m
  assert.equal(computeSignedCoC(35, 35, 1.0), 0);
  assert.equal(computeSignedCoC(38, 35, 1.0), 0);

  // Negative CoC for nearer foreground, positive CoC for farther background
  const nearCoc = computeSignedCoC(12, 35, 1.0);
  const farCoc = computeSignedCoC(180, 35, 1.0);
  assert.ok(nearCoc < -0.4, `Expected strong negative foreground CoC, got ${nearCoc}`);
  assert.ok(farCoc > 0.6, `Expected strong positive background CoC, got ${farCoc}`);

  // Intensity scales blur monotonically
  const lowI = computeSignedCoC(90, 35, 0.3);
  const midI = computeSignedCoC(90, 35, 1.0);
  const highI = computeSignedCoC(90, 35, 2.5);
  assert.ok(lowI < midI && midI <= highI, `Expected monotonic CoC with intensity: ${lowI} < ${midI} <= ${highI}`);

  // Focused on infinity keeps sky/horizon sharp
  assert.equal(computeSignedCoC(DOF_MAX_FOCUS_DIST, DOF_MAX_FOCUS_DIST, 1.0), 0);
});

test('Vegetation render toggle hides all chunk vegetation while preserving boulders', () => {
  const onInView = resolveChunkPropVisibility(true, 180, 3, CHUNK_SIZE, true);
  assert.equal(onInView.vegVisible, true);
  assert.equal(onInView.boulderVisible, true);

  const offInView = resolveChunkPropVisibility(true, 180, 3, CHUNK_SIZE, false);
  assert.equal(offInView.vegVisible, false);
  assert.equal(offInView.boulderVisible, true);

  const offOutOfView = resolveChunkPropVisibility(false, 180, 3, CHUNK_SIZE, true);
  assert.equal(offOutOfView.vegVisible, false);
  assert.equal(offOutOfView.boulderVisible, false);

  const tooFar = resolveChunkPropVisibility(true, 900, 3, CHUNK_SIZE, true);
  assert.equal(tooFar.vegVisible, false);
  assert.equal(tooFar.boulderVisible, false);
});

test('Lakeside Maiden NPC spawns grounded on dry grassy shore of Side Lake 0 facing the lake with clear portrait camera', () => {
  for (const seedStr of [DEFAULT_SEED, 'emerald-gorge-42', 'monsoon-basin-19']) {
    const seed = hashSeed(seedStr);
    const basin = getSideLakeBasin(seed, 0);
    const p = computeLakesideNpcPlacement(seed);
    const terrain = sampleTerrain(p.worldX, p.worldZ, seed);

    // 1. Firmly grounded on dry lakeside ground above lake water level
    assert.ok(
      Math.abs(p.worldY - terrain.height) < 0.02,
      `NPC worldY must match terrain height on seed ${seedStr}`,
    );
    assert.ok(
      p.worldY >= basin.lakeWaterLevel + 0.3,
      `NPC must stand on dry ground above lake water on seed ${seedStr}`,
    );

    // 2. Positioned right near Lake 0's shoreline inside the open meadow (not far in forest or main river)
    const distFromLakeCenter = Math.hypot(p.worldX - basin.lakeX, p.worldZ - basin.lakeZ);
    assert.ok(
      distFromLakeCenter > basin.lakeRadius * 0.8 && distFromLakeCenter < basin.meadowRadius * 0.72,
      `NPC should stand near Lake 0 shore on seed ${seedStr}, got dist=${distFromLakeCenter.toFixed(1)}`,
    );
    assert.ok(
      terrain.riverDist > terrain.riverHalfWidth + 24,
      `NPC must stay clear of main river channel on seed ${seedStr}`,
    );

    // 3. Facing generally toward the lake center (dot > 0.7)
    const fx = Math.sin(p.facingYaw);
    const fz = Math.cos(p.facingYaw);
    const toLakeX = basin.lakeX - p.worldX;
    const toLakeZ = basin.lakeZ - p.worldZ;
    const toLakeLen = Math.hypot(toLakeX, toLakeZ);
    const facingDot = (fx * toLakeX + fz * toLakeZ) / Math.max(1e-4, toLakeLen);
    assert.ok(facingDot > 0.7, `NPC should face toward lake water, got dot=${facingDot.toFixed(2)}`);

    // 4. Scenic portrait camera sits cleanly above local ground/water at 11-18m distance looking at 4x-scaled NPC
    const camDist = Math.hypot(p.viewCamX - p.worldX, p.viewCamZ - p.worldZ);
    assert.ok(camDist >= 11.0 && camDist <= 18.0, `Expected 4x scenic portrait distance, got ${camDist.toFixed(2)}`);
    const camTerrain = sampleTerrain(p.viewCamX, p.viewCamZ, seed);
    assert.ok(p.viewCamY >= Math.max(camTerrain.height, camTerrain.waterLevel) + 1.5);
  }
});

test('river water depth resolver preserves desktop boulder contact and never vanishes on zero/quantized mobile depth', () => {
  const near = 0.4;
  const far = 8500;
  // Helper: convert linear view-space Z back to WebGL [0,1] depth buffer value
  const linearToRawDepth = (z: number) => {
    const zNdc = (far + near - (2 * near * far) / z) / (far - near);
    return (zNdc + 1) * 0.5;
  };

  // 1. Healthy depth buffer in mid-river (water at 30m, riverbed at 35m, 2.5m deep)
  const midValid = resolveWaterDepthSample({
    rawOpaqueDepth: linearToRawDepth(35),
    waterViewZ: 30,
    cameraNear: near,
    cameraFar: far,
    dist: 32,
    viewY: 0.45,
    approxBedDepth: 2.5,
    shoreProx: 0.2,
  });
  assert.equal(midValid.hasValidDepthBuffer, true);
  assert.ok(midValid.waterDepth > 2.0 && midValid.waterDepth < 2.5);
  assert.equal(midValid.shoreBlend, 1.0);

  // 2. Protruding in-river boulder right at waterline (water at 25m, boulder flank at 25.08m)
  const boulderHit = resolveWaterDepthSample({
    rawOpaqueDepth: linearToRawDepth(25.08),
    waterViewZ: 25.0,
    cameraNear: near,
    cameraFar: far,
    dist: 26,
    viewY: 0.5,
    approxBedDepth: 2.0,
    shoreProx: 0.35,
  });
  assert.equal(boulderHit.hasValidDepthBuffer, true);
  assert.ok(boulderHit.vertHitDepth < 0.08, 'Boulder collar must detect shallow vertical contact');
  assert.ok(boulderHit.edgeContact > 0.5 && boulderHit.shoreBlend < 0.6, 'Boulder waterline must feather cleanly');

  // 3. Mobile zero-depth hazard (rawOpaqueDepth = 0.0) in mid-river: water MUST NOT disappear!
  const mobileZero = resolveWaterDepthSample({
    rawOpaqueDepth: 0.0,
    waterViewZ: 30,
    cameraNear: near,
    cameraFar: far,
    dist: 32,
    viewY: 0.45,
    approxBedDepth: 2.6,
    shoreProx: 0.15,
  });
  assert.equal(mobileZero.hasValidDepthBuffer, false);
  assert.ok(mobileZero.waterDepth >= 2.5, `Expected analytical bed depth fallback, got ${mobileZero.waterDepth}`);
  assert.equal(mobileZero.edgeContact, 0.0, 'Must not trigger false mid-river edge contact');
  assert.equal(mobileZero.shoreBlend, 1.0, 'Mid-river water must stay 100% visible on mobile fallback');

  // 4. Mobile quantized depth (opaqueLinearZ <= waterViewZ) still preserves river & feathers true shoreline
  const mobileShore = resolveWaterDepthSample({
    rawOpaqueDepth: linearToRawDepth(29.99),
    waterViewZ: 30.0,
    cameraNear: near,
    cameraFar: far,
    dist: 32,
    viewY: 0.45,
    approxBedDepth: 0.01,
    shoreProx: 0.98,
  });
  assert.equal(mobileShore.hasValidDepthBuffer, false);
  assert.ok(mobileShore.shoreBlend < 0.05, `True shoreline should still feather smoothly, got ${mobileShore.shoreBlend}`);
});

test('mobile GPU detector activates Single-FBO Direct Water on Galaxy S22/S24 (Adreno & Xclipse) and keeps desktop refracted', () => {
  // Galaxy S22/S24 Snapdragon (Adreno 730/750)
  assert.equal(
    shouldUseDirectWaterPipeline({
      gpuRenderer: 'ANGLE (Qualcomm, Adreno (TM) 750, OpenGL ES 3.2)',
      userAgent: 'Mozilla/5.0 (Linux; Android 14; SM-S921B) AppleWebKit/537.36 Chrome/126.0.0.0 Mobile Safari/537.36',
      hasCoarsePointer: true,
      maxTouchPoints: 5,
    }),
    true,
  );

  // Galaxy S22/S24 Exynos (Samsung Xclipse 920/940) — even if "Desktop site" spoofs UA!
  assert.equal(
    shouldUseDirectWaterPipeline({
      gpuRenderer: 'ANGLE (Samsung, Samsung Xclipse 940, OpenGL ES 3.2)',
      userAgent: 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/126.0.0.0 Safari/537.36',
      hasCoarsePointer: true,
      maxTouchPoints: 5,
    }),
    true,
  );

  // Masked GPU on Android touch phone in Desktop site mode
  assert.equal(
    shouldUseDirectWaterPipeline({
      gpuRenderer: 'WebGL2',
      userAgent: 'Mozilla/5.0 (X11; Linux x86_64) Chrome/126.0.0.0',
      hasCoarsePointer: true,
      maxTouchPoints: 5,
    }),
    true,
  );

  // Desktop NVIDIA / Apple Silicon keeps full 2-FBO refracted water
  assert.equal(
    shouldUseDirectWaterPipeline({
      gpuRenderer: 'ANGLE (NVIDIA, NVIDIA GeForce RTX 4080 Direct3D11 vs_5_0 ps_5_0)',
      userAgent: 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/126.0.0.0',
      hasCoarsePointer: false,
      maxTouchPoints: 0,
    }),
    false,
  );
  assert.equal(
    shouldUseDirectWaterPipeline({
      gpuRenderer: 'ANGLE (Apple, ANGLE Metal Renderer: Apple M3 Pro, Unspecified Version)',
      userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Chrome/126.0.0.0',
      hasCoarsePointer: false,
      maxTouchPoints: 0,
    }),
    false,
  );

  // Direct hardware alpha-blend stays zero at dry shoreline, translucent in cobble shallows, rich in deep channel
  const shore = computeDirectWaterBlend({
    approxBedDepth: 0.0,
    shoreProx: 1.0,
    dist: 24,
    fresnel: 0.14,
    foamMask: 0.0,
    specLuma: 0.0,
  });
  assert.equal(shore.alpha, 0.0);

  const shallow = computeDirectWaterBlend({
    approxBedDepth: 0.4,
    shoreProx: 0.72,
    dist: 24,
    fresnel: 0.12,
    foamMask: 0.0,
    specLuma: 0.0,
  });
  assert.ok(shallow.alpha > 0.15 && shallow.alpha < 0.45, `Shallow water should show cobbles/fish clearly, got alpha=${shallow.alpha}`);

  const deep = computeDirectWaterBlend({
    approxBedDepth: 3.8,
    shoreProx: 0.15,
    dist: 48,
    fresnel: 0.36,
    foamMask: 0.0,
    specLuma: 0.2,
  });
  assert.ok(deep.alpha > 0.65 && deep.alpha < 0.95, `Deep river should be rich & reflective, got alpha=${deep.alpha}`);
});


