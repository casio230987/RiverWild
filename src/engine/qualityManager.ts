/**
 * Adaptive quality management, rolling frame-time/p95 analytics,
 * and hysteresis/cooldown controller for RIVERWILD.
 */

export type QualityPreset = 'auto' | 'low' | 'medium' | 'high' | 'ultra';
export type QualityTier = 'low' | 'medium' | 'high' | 'ultra';

export interface QualityConfig {
  tier: QualityTier;
  renderScale: number;
  shadowMapSize: number;
  shadowRadius: number;
  volumetricScale: number; // 0.25 (quarter) or 0.5 (half)
  volumetricSteps: number; // 8-12 on Low, 16-32 on higher tiers
  enableSSR: boolean;
  viewRadiusChunks: number; // Detail 160m chunk radius around camera
  macroRadiusChunks: number; // Outer 640m macro chunk radius (~4.0 - 4.8 km = 5x range!)
  maxCachedChunks: number;
  maxMacroChunks: number;
  maxUploadsPerFrame: number;
  vegetationDensity: number; // 0.45..1.0 multiplier
  nearLodDist: number;
  midLodDist: number;
}

export const QUALITY_PRESETS: Record<QualityTier, QualityConfig> = {
  low: {
    tier: 'low',
    renderScale: 0.72,
    shadowMapSize: 1024,
    shadowRadius: 210,
    volumetricScale: 0.42,
    volumetricSteps: 16,
    enableSSR: false,
    viewRadiusChunks: 5,
    macroRadiusChunks: 6, // 6 * 640m = 3,840m radius (~4.8x-5x original 800m range)
    maxCachedChunks: 96,
    maxMacroChunks: 165,
    maxUploadsPerFrame: 2,
    vegetationDensity: 0.65,
    nearLodDist: 230,
    midLodDist: 490,
  },
  medium: {
    tier: 'medium',
    renderScale: 0.86,
    shadowMapSize: 1536,
    shadowRadius: 240,
    volumetricScale: 0.5,
    volumetricSteps: 16,
    enableSSR: false,
    viewRadiusChunks: 5,
    macroRadiusChunks: 7, // 7 * 640m = 4,480m radius (5.5x original range)
    maxCachedChunks: 130,
    maxMacroChunks: 200,
    maxUploadsPerFrame: 2,
    vegetationDensity: 0.78,
    nearLodDist: 260,
    midLodDist: 560,
  },
  high: {
    tier: 'high',
    renderScale: 1.0,
    shadowMapSize: 2048,
    shadowRadius: 280,
    volumetricScale: 0.5,
    volumetricSteps: 24,
    enableSSR: false,
    viewRadiusChunks: 6,
    macroRadiusChunks: 7, // 4,480m radius
    maxCachedChunks: 170,
    maxMacroChunks: 210,
    maxUploadsPerFrame: 3,
    vegetationDensity: 0.92,
    nearLodDist: 310,
    midLodDist: 680,
  },
  ultra: {
    tier: 'ultra',
    renderScale: 1.0,
    shadowMapSize: 2048,
    shadowRadius: 320,
    volumetricScale: 0.5,
    volumetricSteps: 32,
    enableSSR: true,
    viewRadiusChunks: 6,
    macroRadiusChunks: 8, // 8 * 640m = 5,120m radius (>5x range)
    maxCachedChunks: 190,
    maxMacroChunks: 250,
    maxUploadsPerFrame: 3,
    vegetationDensity: 1.0,
    nearLodDist: 340,
    midLodDist: 740,
  },
};

const TIER_ORDER: QualityTier[] = ['low', 'medium', 'high', 'ultra'];

export interface FrameStatsSnapshot {
  fps: number;
  avgFrameMs: number;
  p95FrameMs: number;
  cpuMs: number;
  gpuMs: number | null;
  activeTier: QualityTier;
  renderScale: number;
  vegetationDensity: number;
  volumetricSteps: number;
  volumetricScale: number;
  shadowMapSize: number;
}

export class AdaptiveQualityManager {
  public mode: QualityPreset = 'auto';
  public targetFps: 30 | 60 = 60;
  public isSoftwareGl: boolean;

  private activeTierIndex = 2; // Starts at High on GPU, Low on software WebGL
  private dynamicRenderScale: number;
  private dynamicVegDensity: number;
  private dynamicVolSteps: number;
  private dynamicUploadsPerFrame: number;

  private readonly windowSize = 60;
  private frameTimes = new Float32Array(60);
  private cpuTimes = new Float32Array(60);
  private sampleCount = 0;
  private writeIndex = 0;

  private latestGpuMs: number | null = null;
  private cooldownRemaining = 2.5;
  private pressureAccumulator = 0;
  private headroomAccumulator = 0;

  // Scratch sorted array to avoid allocations in render loop
  private scratchSorted = new Float32Array(60);

  constructor(isSoftwareGl = false) {
    this.isSoftwareGl = isSoftwareGl;
    this.activeTierIndex = isSoftwareGl ? 0 : 2;
    const base = QUALITY_PRESETS[TIER_ORDER[this.activeTierIndex]];
    this.dynamicRenderScale = isSoftwareGl ? 0.65 : base.renderScale;
    this.dynamicVegDensity = base.vegetationDensity;
    this.dynamicVolSteps = isSoftwareGl ? 8 : base.volumetricSteps;
    this.dynamicUploadsPerFrame = base.maxUploadsPerFrame;
  }

  public setMode(preset: QualityPreset): void {
    this.mode = preset;
    if (preset !== 'auto') {
      const idx = TIER_ORDER.indexOf(preset);
      this.activeTierIndex = idx >= 0 ? idx : 2;
      const cfg = QUALITY_PRESETS[TIER_ORDER[this.activeTierIndex]];
      this.dynamicRenderScale = this.isSoftwareGl ? Math.min(cfg.renderScale, 0.75) : cfg.renderScale;
      this.dynamicVegDensity = cfg.vegetationDensity;
      this.dynamicVolSteps = this.isSoftwareGl ? Math.min(cfg.volumetricSteps, 10) : cfg.volumetricSteps;
      this.dynamicUploadsPerFrame = cfg.maxUploadsPerFrame;
    }
    this.cooldownRemaining = 2.0;
    this.pressureAccumulator = 0;
    this.headroomAccumulator = 0;
  }

  public setTargetFps(fps: 30 | 60): void {
    this.targetFps = fps;
    this.cooldownRemaining = 1.5;
  }

  public recordFrame(frameMs: number, cpuMs: number, gpuMs: number | null, dtSeconds: number): boolean {
    const clampedFrame = Math.min(Math.max(frameMs, 1), 250);
    const clampedCpu = Math.min(Math.max(cpuMs, 0.1), 250);

    this.frameTimes[this.writeIndex] = clampedFrame;
    this.cpuTimes[this.writeIndex] = clampedCpu;
    this.writeIndex = (this.writeIndex + 1) % this.windowSize;
    if (this.sampleCount < this.windowSize) this.sampleCount++;

    if (gpuMs !== null && Number.isFinite(gpuMs) && gpuMs >= 0) {
      this.latestGpuMs = this.latestGpuMs === null ? gpuMs : this.latestGpuMs * 0.85 + gpuMs * 0.15;
    } else if (gpuMs === null && this.latestGpuMs === null) {
      this.latestGpuMs = null;
    }

    if (this.mode !== 'auto' || this.sampleCount < 20) {
      return false;
    }

    if (this.cooldownRemaining > 0) {
      this.cooldownRemaining -= dtSeconds;
      return false;
    }

    const budgetMs = 1000 / this.targetFps;
    const stats = this.getSnapshot();
    const p95 = stats.p95FrameMs;
    const avgCpu = stats.cpuMs;
    const gpuBound =
      (stats.gpuMs !== null && stats.gpuMs > budgetMs * 0.86) ||
      (p95 > budgetMs * 1.18 && avgCpu < budgetMs * 0.65);
    const cpuBound = avgCpu > budgetMs * 0.72;

    // Hysteresis thresholds
    const overBudget = p95 > budgetMs * 1.18 || stats.avgFrameMs > budgetMs * 1.08;
    const wellUnderBudget = p95 < budgetMs * 0.78 && stats.avgFrameMs < budgetMs * 0.72;

    if (overBudget) {
      this.pressureAccumulator += dtSeconds;
      this.headroomAccumulator = Math.max(0, this.headroomAccumulator - dtSeconds);
    } else if (wellUnderBudget) {
      this.headroomAccumulator += dtSeconds;
      this.pressureAccumulator = Math.max(0, this.pressureAccumulator - dtSeconds);
    } else {
      this.pressureAccumulator = Math.max(0, this.pressureAccumulator - dtSeconds * 0.5);
      this.headroomAccumulator = Math.max(0, this.headroomAccumulator - dtSeconds * 0.5);
    }

    let changed = false;

    if (this.pressureAccumulator >= 1.8) {
      this.pressureAccumulator = 0;
      this.cooldownRemaining = 3.5;

      if (gpuBound) {
        // GPU pressure: lower render scale, volumetric work, and shadow cost before reducing view range
        if (this.dynamicRenderScale > 0.66) {
          this.dynamicRenderScale = Math.max(0.62, +(this.dynamicRenderScale - 0.1).toFixed(2));
          changed = true;
        } else if (this.dynamicVolSteps > 10) {
          this.dynamicVolSteps = Math.max(10, this.dynamicVolSteps - 6);
          changed = true;
        } else if (this.activeTierIndex > 0) {
          this.activeTierIndex--;
          this.syncFromTier();
          changed = true;
        }
      } else if (cpuBound) {
        // CPU pressure: reduce active instance density and chunk upload work first
        if (this.dynamicVegDensity > 0.48) {
          this.dynamicVegDensity = Math.max(0.45, +(this.dynamicVegDensity - 0.15).toFixed(2));
          this.dynamicUploadsPerFrame = 1;
          changed = true;
        } else if (this.activeTierIndex > 0) {
          this.activeTierIndex--;
          this.syncFromTier();
          changed = true;
        }
      } else if (this.activeTierIndex > 0) {
        this.activeTierIndex--;
        this.syncFromTier();
        changed = true;
      }
    } else if (this.headroomAccumulator >= 3.5 && !this.isSoftwareGl) {
      this.headroomAccumulator = 0;
      this.cooldownRemaining = 4.5;

      const base = QUALITY_PRESETS[TIER_ORDER[this.activeTierIndex]];
      if (this.dynamicRenderScale < base.renderScale - 0.02) {
        this.dynamicRenderScale = Math.min(base.renderScale, +(this.dynamicRenderScale + 0.08).toFixed(2));
        changed = true;
      } else if (this.dynamicVegDensity < base.vegetationDensity - 0.02) {
        this.dynamicVegDensity = Math.min(base.vegetationDensity, +(this.dynamicVegDensity + 0.12).toFixed(2));
        changed = true;
      } else if (this.activeTierIndex < TIER_ORDER.length - 1) {
        this.activeTierIndex++;
        this.syncFromTier();
        changed = true;
      }
    }

    return changed;
  }

  private syncFromTier(): void {
    const cfg = QUALITY_PRESETS[TIER_ORDER[this.activeTierIndex]];
    this.dynamicRenderScale = this.isSoftwareGl ? Math.min(cfg.renderScale, 0.72) : cfg.renderScale;
    this.dynamicVegDensity = cfg.vegetationDensity;
    this.dynamicVolSteps = this.isSoftwareGl ? Math.min(cfg.volumetricSteps, 10) : cfg.volumetricSteps;
    this.dynamicUploadsPerFrame = cfg.maxUploadsPerFrame;
  }

  public getEffectiveConfig(): QualityConfig {
    const base = QUALITY_PRESETS[TIER_ORDER[this.activeTierIndex]];
    return {
      ...base,
      renderScale: this.dynamicRenderScale,
      vegetationDensity: this.dynamicVegDensity,
      volumetricSteps: this.dynamicVolSteps,
      maxUploadsPerFrame: this.dynamicUploadsPerFrame,
      enableSSR: this.isSoftwareGl ? false : base.enableSSR,
      shadowMapSize: this.isSoftwareGl ? 512 : base.shadowMapSize,
      volumetricScale: this.isSoftwareGl ? 0.25 : base.volumetricScale,
    };
  }

  public getSnapshot(): FrameStatsSnapshot {
    const n = this.sampleCount;
    let sumFrame = 0;
    let sumCpu = 0;
    for (let i = 0; i < n; i++) {
      const f = this.frameTimes[i];
      sumFrame += f;
      sumCpu += this.cpuTimes[i];
      this.scratchSorted[i] = f;
    }

    const avgFrameMs = n > 0 ? sumFrame / n : 16.67;
    const avgCpuMs = n > 0 ? sumCpu / n : 4.0;

    let p95FrameMs = avgFrameMs;
    if (n > 0) {
      const slice = this.scratchSorted.subarray(0, n);
      slice.sort();
      const idx = Math.min(n - 1, Math.floor(n * 0.95));
      p95FrameMs = slice[idx];
    }

    const cfg = this.getEffectiveConfig();
    return {
      fps: avgFrameMs > 0 ? 1000 / avgFrameMs : 0,
      avgFrameMs,
      p95FrameMs,
      cpuMs: avgCpuMs,
      gpuMs: this.latestGpuMs,
      activeTier: cfg.tier,
      renderScale: cfg.renderScale,
      vegetationDensity: cfg.vegetationDensity,
      volumetricSteps: cfg.volumetricSteps,
      volumetricScale: cfg.volumetricScale,
      shadowMapSize: cfg.shadowMapSize,
    };
  }
}
