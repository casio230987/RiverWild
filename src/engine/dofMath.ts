/**
 * Pure optical Depth of Field & Center-Nearest Autofocus math helpers.
 * Mirrors the exact GLSL3 equations used in shaders.ts so autofocus selection,
 * 16-bit log-depth encoding, temporal damping, and Circle of Confusion math
 * are deterministically unit-tested.
 */

export const DOF_INTENSITY_MIN = 0.1;
export const DOF_INTENSITY_MAX = 3.0;
export const DOF_INTENSITY_STEP = 0.1;
export const DEFAULT_DOF_INTENSITY = 1.0;
export const DEFAULT_DOF_ENABLED = true;

export const DOF_MIN_FOCUS_DIST = 1.0;
export const DOF_MAX_FOCUS_DIST = 2500.0;

export function clampDofIntensity(intensity: number): number {
  if (!Number.isFinite(intensity)) return DEFAULT_DOF_INTENSITY;
  const clamped = Math.min(DOF_INTENSITY_MAX, Math.max(DOF_INTENSITY_MIN, intensity));
  return Math.round(clamped * 10) / 10;
}

export function encodeFocusDist16(focusDist: number): [number, number] {
  const safeF = Math.min(DOF_MAX_FOCUS_DIST, Math.max(DOF_MIN_FOCUS_DIST, focusDist));
  const u = Math.min(
    1,
    Math.max(0, Math.log(safeF / DOF_MIN_FOCUS_DIST) / Math.log(DOF_MAX_FOCUS_DIST / DOF_MIN_FOCUS_DIST)),
  );
  const scaled = u * 65535;
  const hi = Math.floor(scaled / 256);
  const lo = Math.floor(scaled - hi * 256);
  return [hi / 255, lo / 255];
}

export function decodeFocusDist16(r: number, g: number): number {
  const hi = Math.floor(r * 255 + 0.5);
  const lo = Math.floor(g * 255 + 0.5);
  const u = Math.min(1, Math.max(0, (hi * 256 + lo) / 65535));
  return DOF_MIN_FOCUS_DIST * Math.exp(u * Math.log(DOF_MAX_FOCUS_DIST / DOF_MIN_FOCUS_DIST));
}

/**
 * Selects the nearest non-sky object distance from a set of depth samples taken
 * within the center autofocus zone. Uses the 2nd-nearest hit when >= 2 solid
 * samples exist so single-pixel alpha-tested twigs cannot cause focus flicker,
 * while still locking immediately onto the closest real object in the center.
 */
export function selectCenterNearestFocus(
  linearDepthSamples: readonly number[],
  skyThreshold = DOF_MAX_FOCUS_DIST - 1,
): number {
  let nearest1 = DOF_MAX_FOCUS_DIST;
  let nearest2 = DOF_MAX_FOCUS_DIST;
  let hitCount = 0;

  for (let i = 0; i < linearDepthSamples.length; i++) {
    const raw = linearDepthSamples[i];
    if (!Number.isFinite(raw) || raw >= skyThreshold) continue;
    const z = Math.min(DOF_MAX_FOCUS_DIST, Math.max(DOF_MIN_FOCUS_DIST, raw));
    hitCount++;
    if (z < nearest1) {
      nearest2 = nearest1;
      nearest1 = z;
    } else if (z < nearest2) {
      nearest2 = z;
    }
  }

  if (hitCount >= 2) return nearest2;
  if (hitCount === 1) return nearest1;
  return DOF_MAX_FOCUS_DIST;
}

/**
 * Smooth frame-rate-independent exponential autofocus racking in log-depth space.
 * Racks in slightly faster when an object enters closer than the current focus plane.
 */
export function stepAutoFocusDistance(
  prevFocus: number,
  targetFocus: number,
  dt: number,
  reset = false,
): number {
  const safeTarget = Math.min(DOF_MAX_FOCUS_DIST, Math.max(DOF_MIN_FOCUS_DIST, targetFocus));
  if (reset || !Number.isFinite(prevFocus) || prevFocus <= 0) {
    return safeTarget;
  }
  const safePrev = Math.min(DOF_MAX_FOCUS_DIST, Math.max(DOF_MIN_FOCUS_DIST, prevFocus));
  const speed = safeTarget < safePrev ? 8.5 : 5.0;
  const safeDt = Math.min(0.25, Math.max(0.001, dt));
  const alpha = 1 - Math.exp(-speed * safeDt);
  return Math.exp(Math.log(safePrev) + (Math.log(safeTarget) - Math.log(safePrev)) * alpha);
}

/**
 * Signed Circle of Confusion in [-1, +1].
 * Negative = foreground (closer than focus plane), Positive = background (farther).
 */
export function computeSignedCoC(linearZ: number, focusDist: number, intensity: number): number {
  const safeZ = Math.min(DOF_MAX_FOCUS_DIST, Math.max(0.8, linearZ));
  const safeFocus = Math.min(DOF_MAX_FOCUS_DIST, Math.max(DOF_MIN_FOCUS_DIST, focusDist));
  const safeIntensity = clampDofIntensity(intensity);

  const logRatio = Math.log(safeZ / safeFocus);
  const proximityGain = 0.55 + (1.5 - 0.55) * Math.exp(-safeFocus / 170.0);
  const deadzone = 0.14 / Math.max(0.45, Math.sqrt(safeIntensity));
  const excess = Math.max(0, Math.abs(logRatio) - deadzone);
  let mag = Math.min(1, Math.max(0, (excess * proximityGain * safeIntensity) / 1.05));
  const smooth = mag * mag * (3 - 2 * mag);
  mag = mag + (smooth - mag) * 0.4;
  return logRatio < 0 ? -mag : mag;
}
