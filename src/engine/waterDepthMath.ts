/**
 * Pure mathematical model of the river water depth-buffer resolver & mobile fallback.
 *
 * Mirrors the exact GLSL equations in `createRiverMaterial` (`src/engine/shaders.ts`)
 * so both desktop depth-buffer accuracy (boulder collars, near-field refraction,
 * shoreline feathering) and mobile fallback resilience (zero/quantized depth reads
 * never collapsing mid-river water to invisible bedColor) are unit-tested offline.
 */

export interface WaterDepthSampleInput {
  /** Raw depth sampled from opaque scene DepthTexture in [0, 1]. */
  rawOpaqueDepth: number;
  /** Linear view-space Z distance of the river surface fragment (> 0). */
  waterViewZ: number;
  /** Camera near plane distance in meters. */
  cameraNear: number;
  /** Camera far plane distance in meters. */
  cameraFar: number;
  /** World-space distance from camera to water fragment in meters. */
  dist: number;
  /** Upward component of view vector V = normalize(cameraPos - fragPos). */
  viewY: number;
  /** Analytical vertical bed depth below water surface from vertex attribute (meters). */
  approxBedDepth: number;
  /** Normalized proximity to bank shoreline: 0 = channel center, 1 = waterline. */
  shoreProx: number;
}

export interface WaterDepthSampleResult {
  hasValidDepthBuffer: boolean;
  opaqueLinearZ: number;
  waterColumnZ: number;
  waterDepth: number;
  vertHitDepth: number;
  bankMask: number;
  edgeContact: number;
  shoreBlend: number;
}

function clamp(x: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, x));
}

function mix(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

export function linearizeDepth(rawDepth: number, cameraNear: number, cameraFar: number): number {
  const zNdc = rawDepth * 2.0 - 1.0;
  return (
    (2.0 * cameraNear * cameraFar) /
    Math.max(0.0001, cameraFar + cameraNear - zNdc * (cameraFar - cameraNear))
  );
}

export function resolveWaterDepthSample(input: WaterDepthSampleInput): WaterDepthSampleResult {
  const approxBed = Math.max(0.0, input.approxBedDepth);
  const shoreProx = clamp(input.shoreProx, 0.0, 1.2);
  const channelDepth = clamp(1.0 - shoreProx * shoreProx, 0.0, 1.0) * 4.4;
  const safeBedEst = mix(approxBed, channelDepth, smoothstep(90.0, 320.0, input.dist) * 0.65);

  const opaqueLinearZ = linearizeDepth(input.rawOpaqueDepth, input.cameraNear, input.cameraFar);
  // A valid opaque depth sample behind the water surface must be non-zero and strictly deeper than waterViewZ.
  const hasValidDepthBuffer =
    input.rawOpaqueDepth > 0.0001 && opaqueLinearZ > input.waterViewZ + 0.002;

  const waterColumnZ = hasValidDepthBuffer ? opaqueLinearZ - input.waterViewZ : 0.0;
  const depthFromBuffer = hasValidDepthBuffer
    ? Math.min(waterColumnZ * clamp(input.viewY, 0.24, 1.0), Math.max(safeBedEst, 0.35) + 1.6)
    : safeBedEst;

  const farDepthFallback = smoothstep(140.0, 380.0, input.dist);
  const waterDepth = Math.max(
    mix(depthFromBuffer, Math.max(depthFromBuffer, safeBedEst), farDepthFallback),
    0.02,
  );

  // When depth buffer is invalid/zero, never synthesize a fake 0m boulder hit across open water
  const vertHitDepth = hasValidDepthBuffer
    ? waterColumnZ * clamp(input.viewY, 0.32, 1.0)
    : Math.max(approxBed, 0.35);

  const bankMask = smoothstep(0.68, 0.96, shoreProx);
  const boulderContact = hasValidDepthBuffer ? 1.0 - smoothstep(0.01, 0.12, vertHitDepth) : 0.0;
  const edgeContact = Math.max(bankMask, boulderContact);

  // Use analytical depth on fallback bank edges so true shorelines still feather cleanly to 0
  const contactDepth = hasValidDepthBuffer ? waterDepth : approxBed;
  const nearShoreBlend = mix(1.0, smoothstep(0.0, 0.11, contactDepth), edgeContact);
  const shoreBlend = mix(nearShoreBlend, 1.0, smoothstep(140.0, 340.0, input.dist));

  return {
    hasValidDepthBuffer,
    opaqueLinearZ,
    waterColumnZ,
    waterDepth,
    vertHitDepth,
    bankMask,
    edgeContact,
    shoreBlend,
  };
}

export interface MobileWaterDetectInfo {
  gpuRenderer: string;
  userAgent: string;
  hasCoarsePointer: boolean;
  maxTouchPoints: number;
  forceDirect?: boolean;
}

/**
 * Selects the Single-FBO Direct Hardware-Blended water pipeline on all mobile GPUs
 * (Samsung Galaxy S22/S24 Adreno & Xclipse, Mali, PowerVR, Apple Mobile GPU, and
 * touch Android/iOS browsers even when "Desktop site" spoofs User-Agent).
 * Avoids 2-FBO depth-texture copy / gl_FragDepth / blitFramebuffer hazards completely.
 */
export function shouldUseDirectWaterPipeline(info: MobileWaterDetectInfo): boolean {
  if (info.forceDirect) return true;
  if (/Adreno|Xclipse|Mali|Immortalis|PowerVR|Maleoon|Tegra|Apple GPU/i.test(info.gpuRenderer)) {
    return true;
  }
  if (/Android|iPhone|iPad|iPod|Mobile|SamsungBrowser|SM-[A-Z0-9]/i.test(info.userAgent)) {
    return true;
  }
  if (info.hasCoarsePointer && info.maxTouchPoints > 0) {
    return true;
  }
  return false;
}

export interface DirectWaterBlendResult {
  waterDepth: number;
  shoreBlend: number;
  bedTransmittance: number;
  alpha: number;
}

/**
 * Mirrors the exact hardware NormalBlending alpha calculation in `createDirectRiverMaterial`.
 */
export function computeDirectWaterBlend(params: {
  approxBedDepth: number;
  shoreProx: number;
  dist: number;
  fresnel: number;
  foamMask: number;
  specLuma: number;
}): DirectWaterBlendResult {
  const approxBed = Math.max(0.0, params.approxBedDepth);
  const shoreProx = clamp(params.shoreProx, 0.0, 1.2);
  const channelDepth = clamp(1.0 - shoreProx * shoreProx, 0.0, 1.0) * 4.4;
  const safeBedEst = mix(approxBed, channelDepth, smoothstep(90.0, 320.0, params.dist) * 0.65);
  const waterDepth = Math.max(safeBedEst, 0.02);

  const absG = Math.exp(-0.24 * waterDepth * 0.78);
  const bedVis = clamp(absG * 0.94, 0.0, 0.94);

  const bankMask = smoothstep(0.68, 0.96, shoreProx);
  const nearShoreBlend = mix(1.0, smoothstep(0.0, 0.14, approxBed), bankMask);
  const shoreBlend = mix(nearShoreBlend, 1.0, smoothstep(140.0, 340.0, params.dist));

  const fresnel = clamp(params.fresnel, 0.08, 0.72);
  const foamMask = clamp(params.foamMask, 0.0, 0.76);
  const bedTransmittance =
    (1.0 - shoreBlend) + shoreBlend * (1.0 - foamMask) * (1.0 - fresnel) * bedVis;
  const baseAlpha = clamp(1.0 - bedTransmittance, 0.0, 1.0);
  const sparkleAlpha = clamp(params.specLuma * shoreBlend * 0.42, 0.0, 0.85);
  let alpha = clamp(Math.max(baseAlpha, sparkleAlpha), 0.0, 1.0);
  alpha = mix(alpha, 1.0, smoothstep(140.0, 380.0, params.dist) * 0.35);

  return { waterDepth, shoreBlend, bedTransmittance, alpha };
}

