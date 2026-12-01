/**
 * Deterministic placement & scenic portrait framing for the Lakeside Maiden NPC
 * along the open mossy-grass shore of Side Lake 0.
 *
 * Pure TypeScript (no DOM / Three.js dependencies) so placement invariants
 * are strictly verified with fast unit tests.
 */

import { getSideLakeBasin, sampleTerrain, sampleTerrainNormal } from './math';

/** Heroic 4x lakeside scale (~7.7m tall) so the maiden stands majestically beside the lake & 15-24m trees. */
export const NPC_WORLD_SCALE = 4.48;

export interface LakesideNpcPlacement {
  worldX: number;
  worldY: number;
  worldZ: number;
  /** Y-axis rotation in radians (+Z local front faces toward the lake water & warm sun). */
  facingYaw: number;
  lakeCenterX: number;
  lakeCenterZ: number;
  lakeWaterLevel: number;
  /** Scenic 3/4 portrait camera position to admire the NPC with lake & mountains behind. */
  viewCamX: number;
  viewCamY: number;
  viewCamZ: number;
  viewCamYaw: number;
  viewCamPitch: number;
}

/**
 * Computes the exact organic lobed shoreline radius at polar angle `theta`
 * matching `sampleSideLakeField` in `src/world/math.ts`.
 */
function evalLakeShoreRadius(
  lakeRadius: number,
  lobeAmpA: number,
  lobePhaseA: number,
  lobeAmpB: number,
  lobePhaseB: number,
  theta: number,
): number {
  return (
    lakeRadius *
    (1.0 +
      lobeAmpA * Math.cos(2 * theta + lobePhaseA) +
      lobeAmpB * Math.sin(3 * theta + lobePhaseB))
  );
}

/**
 * Finds a flat, dry, sun-lit spot right along the picturesque shoreline of Side Lake 0,
 * strictly inside the open grass-only lakeside meadow (away from the branching creek mouth)
 * facing toward the tranquil water and golden sunlight.
 */
export function computeLakesideNpcPlacement(seedNum: number): LakesideNpcPlacement {
  const basin = getSideLakeBasin(seedNum, 0);

  // Sun shines from (-0.56, +0.58, -0.59). Standing on the East-Southeast shore
  // lets her face toward the lake center (-X, -Z) so her sculpted face & silk robes
  // catch warm 3/4 sunlight with open turquoise lake water & mountains stretching beside her.
  const candidateAngles = [
    0.48, 0.62, 0.34, 0.78, 0.22, 0.96, -0.18, 1.15, -0.42, 1.38, -0.68, 1.65,
  ];

  let bestX = basin.lakeX + basin.lakeRadius + 8;
  let bestZ = basin.lakeZ + 14;
  let bestGroundY = sampleTerrain(bestX, bestZ, seedNum).height;
  let bestScore = -Infinity;

  // Approximate creek inlet direction from lake center so we keep the NPC comfortably away from creek water
  const lastCreekPt = basin.creekPts[basin.creekPts.length - 1];
  const inletAngle = Math.atan2(lastCreekPt.z - basin.lakeZ, lastCreekPt.x - basin.lakeX);

  for (const theta of candidateAngles) {
    const angleDiff = Math.abs(Math.atan2(Math.sin(theta - inletAngle), Math.cos(theta - inletAngle)));
    if (angleDiff < 0.55) continue;

    const rShore = evalLakeShoreRadius(
      basin.lakeRadius,
      basin.lobeAmpA,
      basin.lobePhaseA,
      basin.lobeAmpB,
      basin.lobePhaseB,
      theta,
    );
    const ux = Math.cos(theta);
    const uz = Math.sin(theta);

    // Scan outward from the water edge to find dry shoreline + 5.6m inland margin (fits 4x skirt base cleanly)
    let dryRadius = -1;
    for (let r = rShore - 6; r <= rShore + 20; r += 0.5) {
      const wx = basin.lakeX + ux * r;
      const wz = basin.lakeZ + uz * r;
      const s = sampleTerrain(wx, wz, seedNum);
      if (s.height >= basin.lakeWaterLevel + 0.30) {
        dryRadius = r + 5.6;
        break;
      }
    }
    if (dryRadius < 0) continue;

    const wx = basin.lakeX + ux * dryRadius;
    const wz = basin.lakeZ + uz * dryRadius;
    const sample = sampleTerrain(wx, wz, seedNum);

    // Ensure dry solid ground, gentle slope, clear of main river and open clearing (no trees)
    const aboveWater = sample.height - basin.lakeWaterLevel;
    if (aboveWater < 0.35 || aboveWater > 3.2) continue;
    if (sample.riverDist < sample.riverHalfWidth + 32) continue;

    const normal = sampleTerrainNormal(wx, wz, seedNum);

    // Facing vector from NPC toward lake center
    const toLakeX = -ux;
    const toLakeZ = -uz;
    // Prefer gentle front-3/4 sunlight on her face (sun horizontal dir ~= (-0.69, -0.72))
    const sunDot = toLakeX * -0.69 + toLakeZ * -0.72;
    const flatnessBonus = normal[1] * 2.4;
    const clearingBonus = sample.clearingMask * 2.0 + (1.0 - sample.canopyPotential) * 1.5;
    const score = sunDot * 1.8 + flatnessBonus + clearingBonus - Math.abs(aboveWater - 1.0) * 0.35;

    if (score > bestScore) {
      bestScore = score;
      bestX = wx;
      bestZ = wz;
      bestGroundY = sample.height;
    }
  }

  // Face gracefully toward the tranquil lake center (with a slight poetic turn toward the warm sunlight)
  const dirToLakeX = basin.lakeX - bestX;
  const dirToLakeZ = basin.lakeZ - bestZ;
  const dirLen = Math.max(1e-4, Math.hypot(dirToLakeX, dirToLakeZ));
  const fLakeX = dirToLakeX / dirLen;
  const fLakeZ = dirToLakeZ / dirLen;

  // Local +Z is the NPC's front; in Three.js Y-rotation: forward = (sin(yaw), 0, cos(yaw))
  const baseFacingYaw = Math.atan2(fLakeX, fLakeZ);
  const facingYaw = baseFacingYaw + 0.16;

  // Scenic 3/4 lakeside portrait camera scaled proportionally for 4x height (~7.7m tall):
  // Placed ~13.8m along her front-right shore angle so her sculpted face & full silk attire are warmly lit
  // while the shimmering turquoise lake water & misty mountains frame generously beside her!
  const camAngle = facingYaw + 0.88;
  const camDist = 13.8;
  const viewCamX = bestX + Math.sin(camAngle) * camDist;
  const viewCamZ = bestZ + Math.cos(camAngle) * camDist;
  const camTerrain = sampleTerrain(viewCamX, viewCamZ, seedNum);
  const camSurface = Math.max(camTerrain.height, camTerrain.waterLevel);
  const viewCamY = Math.max(bestGroundY + 5.65, camSurface + 2.4);

  // Aim slightly toward the lake side of her upper torso/face so she stands near rule-of-thirds
  const lookTargetX = bestX + fLakeX * 1.05;
  const lookTargetZ = bestZ + fLakeZ * 1.05;
  const lookTargetY = bestGroundY + 4.45;
  const lookDx = lookTargetX - viewCamX;
  const lookDy = lookTargetY - viewCamY;
  const lookDz = lookTargetZ - viewCamZ;
  const lookHoriz = Math.max(0.01, Math.hypot(lookDx, lookDz));

  // FlightController convention: yaw = 0 looks along -Z, so yaw = atan2(-dx, -dz)
  const viewCamYaw = Math.atan2(-lookDx, -lookDz);
  const viewCamPitch = Math.atan2(lookDy, lookHoriz);

  return {
    worldX: bestX,
    worldY: bestGroundY,
    worldZ: bestZ,
    facingYaw,
    lakeCenterX: basin.lakeX,
    lakeCenterZ: basin.lakeZ,
    lakeWaterLevel: basin.lakeWaterLevel,
    viewCamX,
    viewCamY,
    viewCamZ,
    viewCamYaw,
    viewCamPitch,
  };
}
