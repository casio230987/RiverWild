/**
 * Flight kinematics, cinematic opening flythrough, endless streamed autopilot,
 * manual controls, soft terrain/water collision response, and floating-origin rebasing.
 *
 * Pure TypeScript (no DOM dependencies) so it is deterministically unit-testable.
 */

import { CHUNK_SIZE, estimateCanopyTop, sampleRiverAtZ } from '../world/math';

export type FlightMode = 'auto' | 'manual';

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface ManualInputState {
  forward: boolean;
  backward: boolean;
  left: boolean;
  right: boolean;
  up: boolean;
  down: boolean;
  boost: boolean;
  lookDeltaX: number; // Radians accumulated since last tick
  lookDeltaY: number;
}

export interface FlightControllerState {
  mode: FlightMode;
  worldPos: Vec3; // Double-precision absolute world coordinates
  originOffset: Vec3; // Floating origin anchor in world space
  originShiftCount: number;
  velocity: Vec3;
  yaw: number; // 0 looks along -Z, +yaw turns left (+X is right when yaw = -PI/2)
  pitch: number; // +pitch looks up, -pitch looks down
  roll: number; // Bank angle in radians
  cruiseSpeed: number; // User-adjustable cruise speed (m/s)
  currentSpeed: number;
  elapsedFlightTime: number;
  minClearance: number; // Configurable clearance above terrain/water (m)
  autoBlendAlpha: number; // Smooth mode transition blend
  slowingForStreaming: boolean;
}

export const ORIGIN_REBASE_THRESHOLD = 480; // Rebase when >480m from floating origin

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function damp(current: number, target: number, lambda: number, dt: number): number {
  return current + (target - current) * (1 - Math.exp(-lambda * dt));
}

function normalizeAngle(a: number): number {
  let r = a;
  while (r > Math.PI) r -= Math.PI * 2;
  while (r < -Math.PI) r += Math.PI * 2;
  return r;
}

function dampAngle(current: number, target: number, lambda: number, dt: number): number {
  const diff = normalizeAngle(target - current);
  return normalizeAngle(current + diff * (1 - Math.exp(-lambda * dt)));
}

/**
 * Compute initial cinematic camera pose for a given seed:
 * Above the canopy looking downstream at an S-bend with layered mountains behind it.
 */
export function createInitialFlightState(seedNum: number): FlightControllerState {
  const startZ = 70;
  const river0 = sampleRiverAtZ(startZ, seedNum);
  const riverLook = sampleRiverAtZ(startZ - 260, seedNum);

  // Position slightly offset over the lush flank looking cleanly down the river S-bend
  const startX = river0.centerX - 24;
  const canopy = estimateCanopyTop(startX, startZ, seedNum);
  const startY = Math.max(canopy.canopyTopY + 18, river0.waterLevel + 44);

  const dx = riverLook.centerX - startX;
  const dz = startZ - 260 - startZ;
  const yaw = Math.atan2(-dx, -dz);
  const pitch = -0.15;

  return {
    mode: 'auto',
    worldPos: { x: startX, y: startY, z: startZ },
    originOffset: { x: 0, y: 0, z: 0 },
    originShiftCount: 0,
    velocity: { x: -Math.sin(yaw) * 34, y: 0, z: -Math.cos(yaw) * 34 },
    yaw,
    pitch,
    roll: 0,
    cruiseSpeed: 38,
    currentSpeed: 34,
    elapsedFlightTime: 0,
    minClearance: 5.0,
    autoBlendAlpha: 1,
    slowingForStreaming: false,
  };
}

/**
 * Evaluate the target autopilot path (opening sequence 0-24s, then endless watershed waypoints).
 */
function computeAutoFlightTarget(
  state: FlightControllerState,
  seedNum: number,
  lookAheadDist: number,
): { targetX: number; targetY: number; targetZ: number; targetSpeed: number } {
  const t = state.elapsedFlightTime;
  const currentZ = state.worldPos.z;
  const targetZ = currentZ - lookAheadDist;
  const riverAhead = sampleRiverAtZ(targetZ, seedNum);

  // Opening cinematic choreography (0s -> 24s):
  // Phase 1 (0..8s): Sweep above canopy toward the S-bend
  // Phase 2 (8..16s): Descend to skim just above the shimmering river surface
  // Phase 3 (16..24s): Climb gracefully beside a sun-lit forested ridge as god rays break through
  // Phase 4 (24s+): Continuous varied exploration cycling between river skims, canopy sweeps, and ridge vistas
  let lateralOffset = 0;
  let desiredAltAboveSurface = 28;
  let speedFactor = 1.0;

  if (t < 7.5) {
    const u = t / 7.5;
    lateralOffset = -22 * (1 - u);
    desiredAltAboveSurface = 42 - u * 24;
    speedFactor = 0.94;
  } else if (t < 15.5) {
    // Low dramatic river skim through the S-bend
    const u = (t - 7.5) / 8.0;
    lateralOffset = Math.sin(u * Math.PI) * 9.0;
    desiredAltAboveSurface = 10.5 + Math.cos(u * Math.PI * 2) * 2.0;
    speedFactor = 1.08;
  } else if (t < 24.5) {
    // Climb beside the right forested ridge toward the low sun so god rays break across the canopy
    const u = (t - 15.5) / 9.0;
    const ease = u * u * (3 - 2 * u);
    lateralOffset = ease * 62.0;
    desiredAltAboveSurface = 11.5 + ease * 38.0;
    speedFactor = 0.96;
  } else {
    // Endless varied watershed choreography driven by downstream distance
    const phase = (-targetZ) * 0.0022;
    const ridgeWave = Math.sin(phase) * 0.5 + 0.5;
    const skimWave = Math.sin(phase * 1.7 + 1.2);
    // Alternate between river skims (low, centered) and ridge climbs (higher, laterally offset)
    if (skimWave > 0.15) {
      lateralOffset = Math.sin(phase * 2.3) * riverAhead.halfWidth * 0.45;
      desiredAltAboveSurface = 11.5 + (1 - skimWave) * 14.0;
      speedFactor = 1.06;
    } else {
      const side = Math.cos(phase * 0.7) >= 0 ? 1 : -1;
      lateralOffset = side * (36 + ridgeWave * 46);
      desiredAltAboveSurface = 24.0 + ridgeWave * 36.0;
      speedFactor = 0.96;
    }
  }

  const targetX = riverAhead.centerX + lateralOffset;

  // Forward terrain & canopy clearance check along 3 lookahead probes
  let maxRequiredY = riverAhead.waterLevel + desiredAltAboveSurface;
  for (let i = 1; i <= 3; i++) {
    const frac = i / 3;
    const px = state.worldPos.x + (targetX - state.worldPos.x) * frac;
    const pz = state.worldPos.z + (targetZ - state.worldPos.z) * frac;
    const probe = estimateCanopyTop(px, pz, seedNum);
    const overRiver = probe.riverDist < probe.riverHalfWidth * 0.85;
    const clearanceMargin = overRiver ? 7.5 : 13.5;
    const safeY = (overRiver ? probe.waterY : probe.canopyTopY) + clearanceMargin;
    if (safeY > maxRequiredY) {
      maxRequiredY = safeY;
    }
  }

  return {
    targetX,
    targetY: maxRequiredY,
    targetZ,
    targetSpeed: state.cruiseSpeed * speedFactor,
  };
}

/**
 * Step the flight controller forward by dt seconds.
 * `isAheadReady` optionally queries the chunk streamer to slow down if forward scenery is still generating.
 */
export function stepFlightController(
  state: FlightControllerState,
  input: ManualInputState,
  seedNum: number,
  dtRaw: number,
  isAheadReady?: (wx: number, wz: number) => boolean,
): { rebased: boolean; shiftX: number; shiftY: number; shiftZ: number } {
  const dt = clamp(dtRaw, 0.001, 0.1);
  state.elapsedFlightTime += dt;

  // Check if forward scenery is ready to prevent flying into unstreamed void
  const forwardX = -Math.sin(state.yaw);
  const forwardZ = -Math.cos(state.yaw);
  const checkDist = Math.max(140, state.currentSpeed * 3.8);
  const aheadX = state.worldPos.x + forwardX * checkDist;
  const aheadZ = state.worldPos.z + forwardZ * checkDist;
  const aheadReady = isAheadReady ? isAheadReady(aheadX, aheadZ) : true;
  state.slowingForStreaming = !aheadReady;

  if (state.mode === 'auto') {
    const lookAhead = clamp(state.cruiseSpeed * 2.6, 85, 220);
    const plan = computeAutoFlightTarget(state, seedNum, lookAhead);

    const dx = plan.targetX - state.worldPos.x;
    const dy = plan.targetY - state.worldPos.y;
    const dz = plan.targetZ - state.worldPos.z;
    const horizDist = Math.max(1, Math.hypot(dx, dz));

    const desiredYaw = Math.atan2(-dx, -dz);
    const desiredPitch = clamp(Math.atan2(dy, horizDist), -0.45, 0.45);

    const prevYaw = state.yaw;
    state.yaw = dampAngle(state.yaw, desiredYaw, 1.55, dt);
    state.pitch = damp(state.pitch, desiredPitch, 1.85, dt);

    // Restrained banking into turns
    const yawRate = normalizeAngle(state.yaw - prevYaw) / dt;
    const desiredRoll = clamp(yawRate * 0.48, -0.26, 0.26);
    state.roll = damp(state.roll, desiredRoll, 2.4, dt);

    const targetSpeed = aheadReady ? plan.targetSpeed : Math.max(8, plan.targetSpeed * 0.28);
    state.currentSpeed = damp(state.currentSpeed, targetSpeed, 2.0, dt);

    const cosP = Math.cos(state.pitch);
    const vx = -Math.sin(state.yaw) * cosP * state.currentSpeed;
    const vy = Math.sin(state.pitch) * state.currentSpeed;
    const vz = -Math.cos(state.yaw) * cosP * state.currentSpeed;

    state.velocity.x = damp(state.velocity.x, vx, 3.2, dt);
    state.velocity.y = damp(state.velocity.y, vy, 3.2, dt);
    state.velocity.z = damp(state.velocity.z, vz, 3.2, dt);

    state.worldPos.x += state.velocity.x * dt;
    state.worldPos.y += state.velocity.y * dt;
    state.worldPos.z += state.velocity.z * dt;
  } else {
    // Manual flight mode: WASD + Q/E + Mouse/Drag look + Shift boost
    state.yaw = normalizeAngle(state.yaw - input.lookDeltaX);
    state.pitch = clamp(state.pitch - input.lookDeltaY, -1.25, 1.25);

    const cosP = Math.cos(state.pitch);
    const fwdX = -Math.sin(state.yaw) * cosP;
    const fwdY = Math.sin(state.pitch);
    const fwdZ = -Math.cos(state.yaw) * cosP;

    const rightX = Math.cos(state.yaw);
    const rightZ = -Math.sin(state.yaw);

    let moveFwd = (input.forward ? 1 : 0) - (input.backward ? 1 : 0);
    let moveRight = (input.right ? 1 : 0) - (input.left ? 1 : 0);
    let moveUp = (input.up ? 1 : 0) - (input.down ? 1 : 0);

    const moveLen = Math.hypot(moveFwd, moveRight, moveUp);
    if (moveLen > 1) {
      moveFwd /= moveLen;
      moveRight /= moveLen;
      moveUp /= moveLen;
    }

    const boostMult = input.boost ? 2.25 : 1.0;
    const speedCap = aheadReady ? state.cruiseSpeed * boostMult : Math.min(state.cruiseSpeed, 18);

    const desiredVx = (fwdX * moveFwd + rightX * moveRight) * speedCap;
    const desiredVy = (fwdY * moveFwd + moveUp) * speedCap;
    const desiredVz = (fwdZ * moveFwd + rightZ * moveRight) * speedCap;

    // Smooth inertia with crisp deceleration when releasing keys
    const accelLambda = moveLen > 0 ? 5.0 : 3.8;
    state.velocity.x = damp(state.velocity.x, desiredVx, accelLambda, dt);
    state.velocity.y = damp(state.velocity.y, desiredVy, accelLambda, dt);
    state.velocity.z = damp(state.velocity.z, desiredVz, accelLambda, dt);

    state.currentSpeed = Math.hypot(state.velocity.x, state.velocity.y, state.velocity.z);

    // Subtle banking when strafing or turning
    const targetRoll = clamp(-moveRight * 0.14 - input.lookDeltaX * 1.4, -0.24, 0.24);
    state.roll = damp(state.roll, targetRoll, 5.5, dt);

    state.worldPos.x += state.velocity.x * dt;
    state.worldPos.y += state.velocity.y * dt;
    state.worldPos.z += state.velocity.z * dt;
  }

  // Soft collision cushion against terrain and water surface
  const groundCheck = estimateCanopyTop(state.worldPos.x, state.worldPos.z, seedNum);
  const floorY = Math.max(groundCheck.groundY, groundCheck.waterY) + state.minClearance;
  const cushionBand = state.mode === 'manual' ? 1.8 : 7.0;

  if (state.worldPos.y < floorY + cushionBand) {
    const penetration = clamp((floorY + cushionBand - state.worldPos.y) / cushionBand, 0, 1);
    // Soft upward push as you approach the surface
    state.velocity.y += penetration * penetration * (state.mode === 'manual' ? 24.0 : 48.0) * dt;
    if (state.worldPos.y < floorY) {
      state.worldPos.y = floorY;
      if (state.velocity.y < 0) state.velocity.y = 0;
    }
  }

  // Cap maximum altitude so camera stays in the atmospheric volume
  const maxAlt = 420;
  if (state.worldPos.y > maxAlt) {
    state.worldPos.y = maxAlt;
    if (state.velocity.y > 0) state.velocity.y = 0;
  }

  // Floating-origin rebasing: snap origin to chunk multiple whenever camera moves >480m from origin
  const relX = state.worldPos.x - state.originOffset.x;
  const relZ = state.worldPos.z - state.originOffset.z;
  if (Math.hypot(relX, relZ) > ORIGIN_REBASE_THRESHOLD) {
    const newOx = Math.round(state.worldPos.x / CHUNK_SIZE) * CHUNK_SIZE;
    const newOz = Math.round(state.worldPos.z / CHUNK_SIZE) * CHUNK_SIZE;
    const shiftX = newOx - state.originOffset.x;
    const shiftZ = newOz - state.originOffset.z;

    state.originOffset.x = newOx;
    state.originOffset.z = newOz;
    state.originShiftCount++;

    return { rebased: true, shiftX, shiftY: 0, shiftZ };
  }

  return { rebased: false, shiftX: 0, shiftY: 0, shiftZ: 0 };
}

/**
 * Switch between Auto and Manual without any camera pose jump.
 */
export function setFlightMode(state: FlightControllerState, mode: FlightMode): void {
  if (state.mode === mode) return;
  state.mode = mode;
  state.minClearance = mode === 'manual' ? 1.25 : 5.0;
  state.autoBlendAlpha = 0;
  // If switching back to Auto after opening time, continue smoothly from current position
  if (mode === 'auto' && state.elapsedFlightTime < 25) {
    state.elapsedFlightTime = 25;
  }
}

export function createEmptyInputState(): ManualInputState {
  return {
    forward: false,
    backward: false,
    left: false,
    right: false,
    up: false,
    down: false,
    boost: false,
    lookDeltaX: 0,
    lookDeltaY: 0,
  };
}
