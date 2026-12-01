import { useState, type FormEvent } from 'react';
import {
  Activity,
  Aperture,
  ChevronDown,
  ChevronUp,
  Fish,
  HelpCircle,
  Layers,
  Leaf,
  Maximize2,
  Minimize2,
  Shuffle,
  Sparkles,
  Sun,
  Trees,
} from 'lucide-react';
import type { FlightMode } from '../engine/flightController';
import type { QualityPreset, QualityTier } from '../engine/qualityManager';
import {
  DOF_INTENSITY_MAX,
  DOF_INTENSITY_MIN,
  DOF_INTENSITY_STEP,
} from '../engine/dofMath';
import {
  GOD_RAY_MAX,
  GOD_RAY_MIN,
  GOD_RAY_STEP,
  type ToneMode,
} from '../engine/shaders';
import {
  FISH_DENSITY_MAX,
  FISH_DENSITY_MIN,
  FLORA_DENSITY_MAX,
  FLORA_DENSITY_MIN,
} from '../world/riverLife';

const TONE_OPTIONS: Array<{ id: ToneMode; label: string; title: string }> = [
  { id: 'crysis', label: 'Crysis', title: 'Crysis: filmic ACES grading, sunlit bloom & volumetric shafts' },
  { id: 'natural', label: 'Natural', title: 'Natural: gentle realistic daylight post-processing' },
  { id: 'raw', label: 'Raw', title: 'Raw: zero post-processing or color filter' },
];

interface HudOverlayProps {
  mode: FlightMode;
  speed: number;
  qualityPreset: QualityPreset;
  activeTier: QualityTier;
  targetFps: 30 | 60;
  maxLod: boolean;
  toneMode: ToneMode;
  godRayIntensity: number;
  dofEnabled: boolean;
  dofIntensity: number;
  vegetationEnabled: boolean;
  floraDensity: number;
  fishDensity: number;
  seed: string;
  pointerLocked: boolean;
  showDiagnostics: boolean;
  showHelp: boolean;
  hudCollapsed: boolean;
  isFullscreen: boolean;
  fullscreenSupported: boolean;
  onModeChange: (mode: FlightMode) => void;
  onSpeedChange: (speed: number) => void;
  onQualityChange: (preset: QualityPreset) => void;
  onTargetFpsChange: (fps: 30 | 60) => void;
  onMaxLodChange: (enabled: boolean) => void;
  onToneModeChange: (tone: ToneMode) => void;
  onGodRayIntensityChange: (intensity: number) => void;
  onDofEnabledChange: (enabled: boolean) => void;
  onDofIntensityChange: (intensity: number) => void;
  onVegetationEnabledChange: (enabled: boolean) => void;
  onFloraDensityChange: (density: number) => void;
  onFishDensityChange: (density: number) => void;
  onSeedSubmit: (seed: string) => void;
  onRandomSeed: () => void;
  onToggleDiagnostics: () => void;
  onToggleHelp: () => void;
  onToggleHudCollapsed: () => void;
  onToggleFullscreen: () => void;
  onVisitLakesideNpc: () => void;
}

export function HudOverlay({
  mode,
  speed,
  qualityPreset,
  activeTier,
  targetFps,
  maxLod,
  toneMode,
  godRayIntensity,
  dofEnabled,
  dofIntensity,
  vegetationEnabled,
  floraDensity,
  fishDensity,
  seed,
  pointerLocked,
  showDiagnostics,
  showHelp,
  hudCollapsed,
  isFullscreen,
  fullscreenSupported,
  onModeChange,
  onSpeedChange,
  onQualityChange,
  onTargetFpsChange,
  onMaxLodChange,
  onToneModeChange,
  onGodRayIntensityChange,
  onDofEnabledChange,
  onDofIntensityChange,
  onVegetationEnabledChange,
  onFloraDensityChange,
  onFishDensityChange,
  onSeedSubmit,
  onRandomSeed,
  onToggleDiagnostics,
  onToggleHelp,
  onToggleHudCollapsed,
  onToggleFullscreen,
  onVisitLakesideNpc,
}: HudOverlayProps) {
  const [seedDraft, setSeedDraft] = useState(seed);
  const [lastSyncedSeed, setLastSyncedSeed] = useState(seed);

  if (seed !== lastSyncedSeed) {
    setLastSyncedSeed(seed);
    setSeedDraft(seed);
  }

  const handleSeedForm = (e: FormEvent) => {
    e.preventDefault();
    onSeedSubmit(seedDraft);
  };

  return (
    <div className="pointer-events-none fixed inset-0 z-10 flex flex-col justify-between p-4">
      {/* Top-Left Minimal Wordmark & Quiet Metadata (Zero Pills, Zero Pulsating Dots) */}
      <header className="flex items-center justify-between">
        <div className="pointer-events-auto flex items-baseline gap-3 rounded-lg bg-[#0b1012]/65 px-3 py-1.5 border border-white/10">
          <h1 className="font-display text-sm font-semibold tracking-[0.14em] text-stone-100 whitespace-nowrap shrink-0">
            RIVERWILD
          </h1>
          <span className="text-xs text-stone-400 whitespace-nowrap">
            {mode === 'auto'
              ? 'Auto Flight'
              : pointerLocked
                ? 'Manual · Pointer Locked (Esc to release)'
                : 'Manual · Click or Drag to Steer'}
          </span>
        </div>
      </header>

      {/* Bottom-Center Collapsible Unified Control Dock (Zero Center Occlusion) */}
      <div className="flex flex-col items-center">
        <button
          type="button"
          onClick={onToggleHudCollapsed}
          aria-expanded={!hudCollapsed}
          aria-label={hudCollapsed ? 'Show controls' : 'Hide controls'}
          className="pointer-events-auto mb-1.5 flex items-center gap-1.5 rounded-t-lg border border-b-0 border-white/12 bg-[#0b1012]/84 px-3 py-1 text-[11px] font-medium text-stone-300 transition-colors hover:text-white focus-visible:outline-2 focus-visible:outline-amber-400 whitespace-nowrap"
        >
          {hudCollapsed ? (
            <>
              <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Controls</span>
            </>
          ) : (
            <>
              <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Hide Controls</span>
            </>
          )}
        </button>

        {!hudCollapsed && (
          <div
            data-testid="control-dock"
            onPointerDown={() => {
              if (document.pointerLockElement) {
                document.exitPointerLock?.();
              }
            }}
            className="pointer-events-auto flex w-full max-w-[1380px] flex-col gap-2 rounded-xl border border-white/12 bg-[#0b1012]/88 px-3 py-2 text-xs text-stone-200 shadow-2xl"
          >
            <div className="flex w-full flex-wrap lg:flex-nowrap items-center justify-between gap-2.5">
            {/* Mode Segmented Toggle */}
            <div
              role="group"
              aria-label="Flight mode"
              className="flex items-center rounded-lg bg-white/6 p-0.5 border border-white/8 shrink-0"
            >
              <button
                type="button"
                onClick={() => onModeChange('auto')}
                aria-pressed={mode === 'auto'}
                className={`rounded-md px-3 py-1.5 font-medium transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-amber-400 ${
                  mode === 'auto'
                    ? 'bg-amber-400 text-stone-950'
                    : 'text-stone-300 hover:text-white'
                }`}
              >
                Auto
              </button>
              <button
                type="button"
                onClick={() => onModeChange('manual')}
                aria-pressed={mode === 'manual'}
                className={`rounded-md px-3 py-1.5 font-medium transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-amber-400 ${
                  mode === 'manual'
                    ? 'bg-amber-400 text-stone-950'
                    : 'text-stone-300 hover:text-white'
                }`}
              >
                Manual
              </button>
            </div>

            {/* Quick Scenic Viewpoint: Visit Lakeside Maiden NPC */}
            <button
              type="button"
              onClick={onVisitLakesideNpc}
              data-testid="visit-npc-btn"
              aria-label="Visit Lakeside NPC"
              title="Fly directly to the lakeside maiden NPC in traditional historical attire"
              className="flex items-center gap-1.5 rounded-md border border-rose-300/35 bg-rose-400/15 px-2.5 py-1.5 font-medium text-rose-100 transition-colors hover:bg-rose-400/28 hover:text-white whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-amber-400"
            >
              <Sparkles className="h-3.5 w-3.5 text-rose-300" aria-hidden="true" />
              <span>Lakeside NPC</span>
            </button>

            {/* Speed Control */}
            <label className="flex items-center gap-2 shrink-0">
              <span className="text-stone-400 whitespace-nowrap">Speed</span>
              <input
                type="range"
                min={15}
                max={120}
                step={1}
                value={Math.round(speed)}
                onChange={(e) => onSpeedChange(Number(e.target.value))}
                aria-label="Cruise speed"
                className="rw-slider w-24"
              />
              <span className="font-mono-num w-12 text-right text-stone-200 whitespace-nowrap">
                {Math.round(speed)} m/s
              </span>
            </label>

            {/* Quality Selector */}
            <div className="flex items-center gap-1.5 shrink-0">
              <label htmlFor="rw-quality-select" className="text-stone-400 whitespace-nowrap">
                Quality
              </label>
              <select
                id="rw-quality-select"
                value={qualityPreset}
                onChange={(e) => onQualityChange(e.target.value as QualityPreset)}
                className="rounded-md border border-white/12 bg-white/8 px-2 py-1 text-xs text-stone-100 outline-none focus-visible:border-amber-400"
              >
                <option value="auto" className="bg-[#0b1012]">
                  Auto ({activeTier})
                </option>
                <option value="low" className="bg-[#0b1012]">
                  Low
                </option>
                <option value="medium" className="bg-[#0b1012]">
                  Medium
                </option>
                <option value="high" className="bg-[#0b1012]">
                  High
                </option>
                <option value="ultra" className="bg-[#0b1012]">
                  Ultra
                </option>
              </select>

              {qualityPreset === 'auto' && (
                <select
                  aria-label="Target FPS"
                  value={targetFps}
                  onChange={(e) => onTargetFpsChange(Number(e.target.value) as 30 | 60)}
                  className="font-mono-num rounded-md border border-white/12 bg-white/8 px-1.5 py-1 text-xs text-stone-200 outline-none focus-visible:border-amber-400"
                >
                  <option value={60} className="bg-[#0b1012]">
                    60 FPS
                  </option>
                  <option value={30} className="bg-[#0b1012]">
                    30 FPS
                  </option>
                </select>
              )}
              <button
                type="button"
                onClick={() => onMaxLodChange(!maxLod)}
                aria-pressed={maxLod}
                aria-label="Max LOD"
                data-testid="max-lod-toggle"
                title={
                  maxLod
                    ? 'Max LOD ON: all chunks locked to LOD 0 (no LOD switching)'
                    : 'Max LOD OFF: dynamic distance-based LOD switching'
                }
                className={`flex items-center gap-1.5 rounded-md border px-2.5 py-1 font-medium transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-amber-400 ${
                  maxLod
                    ? 'border-amber-400 bg-amber-400 text-stone-950'
                    : 'border-white/12 bg-white/8 text-stone-300 hover:bg-white/16 hover:text-white'
                }`}
              >
                <Layers className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Max LOD</span>
              </button>
            </div>

            {/* Seed Form (URL-Synced) */}
            <form onSubmit={handleSeedForm} className="flex items-center gap-1.5 shrink-0">
              <label htmlFor="rw-seed-input" className="text-stone-400 whitespace-nowrap">
                Seed
              </label>
              <input
                id="rw-seed-input"
                type="text"
                value={seedDraft}
                onChange={(e) => setSeedDraft(e.target.value)}
                maxLength={32}
                className="font-mono-num w-28 rounded-md border border-white/12 bg-white/8 px-2 py-1 text-xs text-stone-100 outline-none focus:border-amber-400"
              />
              <button
                type="submit"
                className="rounded-md border border-white/12 bg-white/10 px-2.5 py-1 font-medium text-stone-100 transition-colors hover:bg-white/18 whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-amber-400"
              >
                Go
              </button>
              <button
                type="button"
                onClick={onRandomSeed}
                aria-label="Randomize seed"
                title="Randomize seed"
                className="rounded-md border border-white/12 bg-white/8 p-1.5 text-stone-300 transition-colors hover:bg-white/16 hover:text-white focus-visible:outline-2 focus-visible:outline-amber-400"
              >
                <Shuffle className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            </form>

            {/* Utility Actions: Diagnostics, Help, Fullscreen */}
            <div className="flex items-center gap-1.5 shrink-0">
              <button
                type="button"
                onClick={onToggleDiagnostics}
                aria-pressed={showDiagnostics}
                aria-label="Toggle diagnostics"
                title="Diagnostics (I)"
                className={`flex items-center gap-1 rounded-md border px-2 py-1.5 transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-amber-400 ${
                  showDiagnostics
                    ? 'border-amber-400/60 bg-amber-400/20 text-amber-200'
                    : 'border-white/12 bg-white/8 text-stone-300 hover:bg-white/16 hover:text-white'
                }`}
              >
                <Activity className="h-3.5 w-3.5" aria-hidden="true" />
                <span className="hidden sm:inline">Stats</span>
              </button>

              <button
                type="button"
                onClick={onToggleHelp}
                aria-pressed={showHelp}
                aria-label="Toggle controls help"
                title="Controls Help (?)"
                className={`flex items-center gap-1 rounded-md border px-2 py-1.5 transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-amber-400 ${
                  showHelp
                    ? 'border-amber-400/60 bg-amber-400/20 text-amber-200'
                    : 'border-white/12 bg-white/8 text-stone-300 hover:bg-white/16 hover:text-white'
                }`}
              >
                <HelpCircle className="h-3.5 w-3.5" aria-hidden="true" />
                <span className="hidden sm:inline">Help</span>
              </button>

              {fullscreenSupported && (
                <button
                  type="button"
                  onClick={onToggleFullscreen}
                  aria-label={isFullscreen ? 'Exit fullscreen' : 'Enter fullscreen'}
                  title="Fullscreen (F)"
                  className="rounded-md border border-white/12 bg-white/8 p-1.5 text-stone-300 transition-colors hover:bg-white/16 hover:text-white focus-visible:outline-2 focus-visible:outline-amber-400"
                >
                  {isFullscreen ? (
                    <Minimize2 className="h-3.5 w-3.5" aria-hidden="true" />
                  ) : (
                    <Maximize2 className="h-3.5 w-3.5" aria-hidden="true" />
                  )}
                </button>
              )}
            </div>
            </div>

            {/* River Life, Tone & Optics Row */}
            <div className="flex w-full flex-wrap items-center justify-center gap-x-4 gap-y-1.5 border-t border-white/8 pt-1.5">
              <div className="flex items-center gap-1.5 shrink-0">
                <span className="text-stone-400 whitespace-nowrap">Tone</span>
                <div
                  role="group"
                  aria-label="Color tone"
                  data-testid="tone-mode-group"
                  className="flex items-center rounded-lg bg-white/6 p-0.5 border border-white/8 shrink-0"
                >
                  {TONE_OPTIONS.map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => onToneModeChange(opt.id)}
                      aria-pressed={toneMode === opt.id}
                      title={opt.title}
                      data-testid={`tone-${opt.id}`}
                      className={`rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-amber-400 ${
                        toneMode === opt.id
                          ? 'bg-amber-400 text-stone-950'
                          : 'text-stone-300 hover:text-white'
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>

              <label
                className={`flex items-center gap-1.5 shrink-0 ${
                  toneMode === 'raw' ? 'opacity-50' : ''
                }`}
                title="God Ray intensity (0.2x to 5.0x; default 1.0x)"
              >
                <Sun className="h-3.5 w-3.5 text-amber-300" aria-hidden="true" />
                <span className="text-stone-400 whitespace-nowrap">God Ray</span>
                <input
                  type="range"
                  min={GOD_RAY_MIN}
                  max={GOD_RAY_MAX}
                  step={GOD_RAY_STEP}
                  value={godRayIntensity}
                  onChange={(e) => onGodRayIntensityChange(Number(e.target.value))}
                  aria-label="God Ray intensity"
                  data-testid="god-ray-slider"
                  className="rw-slider w-20"
                />
                <span className="font-mono-num w-10 text-right text-stone-200 whitespace-nowrap">
                  {godRayIntensity.toFixed(1)}x
                </span>
              </label>

              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  onClick={() => onDofEnabledChange(!dofEnabled)}
                  aria-pressed={dofEnabled}
                  aria-label="Depth of Field"
                  data-testid="dof-toggle"
                  title={
                    dofEnabled
                      ? 'Depth of Field ON: center nearest-object autofocus'
                      : 'Depth of Field OFF'
                  }
                  className={`flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-medium transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-amber-400 ${
                    dofEnabled
                      ? 'border-amber-400 bg-amber-400 text-stone-950'
                      : 'border-white/12 bg-white/8 text-stone-300 hover:bg-white/16 hover:text-white'
                  }`}
                >
                  <Aperture className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>DoF</span>
                </button>
                <label
                  className={`flex items-center gap-1.5 shrink-0 ${
                    !dofEnabled ? 'opacity-45' : ''
                  }`}
                  title="Depth of Field blur intensity (0.1x to 3.0x; default 1.0x)"
                >
                  <input
                    type="range"
                    min={DOF_INTENSITY_MIN}
                    max={DOF_INTENSITY_MAX}
                    step={DOF_INTENSITY_STEP}
                    value={dofIntensity}
                    disabled={!dofEnabled}
                    onChange={(e) => onDofIntensityChange(Number(e.target.value))}
                    aria-label="Depth of Field intensity"
                    data-testid="dof-intensity-slider"
                    className="rw-slider w-20 disabled:cursor-not-allowed"
                  />
                  <span className="font-mono-num w-9 text-right text-stone-200 whitespace-nowrap">
                    {dofIntensity.toFixed(1)}x
                  </span>
                </label>
              </div>

              <button
                type="button"
                onClick={() => onVegetationEnabledChange(!vegetationEnabled)}
                aria-pressed={vegetationEnabled}
                aria-label="Trees and Grass"
                data-testid="vegetation-toggle"
                title={
                  vegetationEnabled
                    ? 'Trees & Grass ON: rendering all trees, palms, shrubs, grass & water plants'
                    : 'Trees & Grass OFF: all vegetation rendering hidden'
                }
                className={`flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-medium transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-amber-400 ${
                  vegetationEnabled
                    ? 'border-emerald-400 bg-emerald-400 text-stone-950'
                    : 'border-white/12 bg-white/8 text-stone-300 hover:bg-white/16 hover:text-white'
                }`}
              >
                <Trees className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Trees &amp; Grass</span>
              </button>

              <label
                className={`flex items-center gap-1.5 shrink-0 ${
                  !vegetationEnabled ? 'opacity-45' : ''
                }`}
              >
                <Leaf className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
                <span className="text-stone-400 whitespace-nowrap">Leaves &amp; Plants</span>
                <input
                  type="range"
                  min={FLORA_DENSITY_MIN}
                  max={FLORA_DENSITY_MAX}
                  step={5}
                  value={Math.round(floraDensity)}
                  disabled={!vegetationEnabled}
                  onChange={(e) => onFloraDensityChange(Number(e.target.value))}
                  aria-label="Floating leaves and water plants density per chunk"
                  data-testid="flora-density-slider"
                  className="rw-slider w-18 disabled:cursor-not-allowed"
                />
                <span className="font-mono-num w-20 text-right text-stone-200 whitespace-nowrap">
                  {Math.round(floraDensity)} /chunk
                </span>
              </label>

              <label className="flex items-center gap-1.5 shrink-0">
                <Fish className="h-3.5 w-3.5 text-amber-300" aria-hidden="true" />
                <span className="text-stone-400 whitespace-nowrap">River Fish</span>
                <input
                  type="range"
                  min={FISH_DENSITY_MIN}
                  max={FISH_DENSITY_MAX}
                  step={1}
                  value={Math.round(fishDensity)}
                  onChange={(e) => onFishDensityChange(Number(e.target.value))}
                  aria-label="Freshwater fish density per chunk"
                  data-testid="fish-density-slider"
                  className="rw-slider w-18"
                />
                <span className="font-mono-num w-18 text-right text-stone-200 whitespace-nowrap">
                  {Math.round(fishDensity)} /chunk
                </span>
              </label>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
