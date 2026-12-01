import { useCallback, useEffect, useRef, useState } from 'react';
import { ControlsHelpModal } from './components/ControlsHelpModal';
import { DiagnosticsPanel } from './components/DiagnosticsPanel';
import { HudOverlay } from './components/HudOverlay';
import type { FlightMode } from './engine/flightController';
import type { QualityPreset, QualityTier } from './engine/qualityManager';
import { RiverwildEngine, type EngineDiagnostics, type ToneMode } from './engine/riverwildEngine';
import { DEFAULT_DOF_ENABLED, DEFAULT_DOF_INTENSITY } from './engine/dofMath';
import { DEFAULT_GOD_RAY_INTENSITY } from './engine/shaders';
import { DEFAULT_SEED } from './world/math';
import { DEFAULT_FISH_DENSITY, DEFAULT_FLORA_DENSITY } from './world/riverLife';

const SEED_ADJECTIVES = [
  'emerald',
  'monsoon',
  'basalt',
  'canopy',
  'cascade',
  'obsidian',
  'mistral',
  'veridian',
];
const SEED_NOUNS = [
  'gorge',
  'basin',
  'ridge',
  'valley',
  'rapids',
  'divide',
  'watershed',
  'sierra',
];

function getInitialSeedFromUrl(): string {
  const params = new URLSearchParams(window.location.search);
  const s = params.get('seed')?.trim();
  return s && s.length > 0 ? s.slice(0, 32) : DEFAULT_SEED;
}

function syncSeedToUrl(seed: string): void {
  try {
    const url = new URL(window.location.href);
    url.searchParams.set('seed', seed);
    window.history.replaceState(null, '', url.toString());
  } catch {
    // Ignore history restrictions in sandboxed iframes
  }
}

export default function App() {
  const canvasMountRef = useRef<HTMLDivElement | null>(null);
  const engineRef = useRef<RiverwildEngine | null>(null);

  const [status, setStatus] = useState<'loading' | 'ready' | 'no-webgl2' | 'context-lost'>(
    'loading',
  );
  const [seed, setSeed] = useState<string>(() => getInitialSeedFromUrl());
  const [mode, setMode] = useState<FlightMode>('auto');
  const [speed, setSpeed] = useState<number>(38);
  const [qualityPreset, setQualityPreset] = useState<QualityPreset>('auto');
  const [activeTier, setActiveTier] = useState<QualityTier>('high');
  const [targetFps, setTargetFps] = useState<30 | 60>(60);
  const [maxLod, setMaxLod] = useState<boolean>(false);
  const [toneMode, setToneMode] = useState<ToneMode>('crysis');
  const [godRayIntensity, setGodRayIntensity] = useState<number>(DEFAULT_GOD_RAY_INTENSITY);
  const [dofEnabled, setDofEnabled] = useState<boolean>(DEFAULT_DOF_ENABLED);
  const [dofIntensity, setDofIntensity] = useState<number>(DEFAULT_DOF_INTENSITY);
  const [vegetationEnabled, setVegetationEnabled] = useState<boolean>(true);
  const [floraDensity, setFloraDensity] = useState<number>(DEFAULT_FLORA_DENSITY);
  const [fishDensity, setFishDensity] = useState<number>(DEFAULT_FISH_DENSITY);
  const [pointerLocked, setPointerLocked] = useState<boolean>(false);
  const [showDiagnostics, setShowDiagnostics] = useState<boolean>(false);
  const [showHelp, setShowHelp] = useState<boolean>(false);
  const [hudCollapsed, setHudCollapsed] = useState<boolean>(false);
  const [isFullscreen, setIsFullscreen] = useState<boolean>(false);
  const [diagnostics, setDiagnostics] = useState<EngineDiagnostics | null>(null);

  const fullscreenSupported =
    typeof document !== 'undefined' && Boolean(document.fullscreenEnabled);

  // Mount WebGL2 engine once outside React state churn
  useEffect(() => {
    const mountEl = canvasMountRef.current;
    if (!mountEl) return;

    const initialSeed = getInitialSeedFromUrl();
    syncSeedToUrl(initialSeed);

    const engine = new RiverwildEngine(mountEl, initialSeed, {
      onStatusChange: (nextStatus) => setStatus(nextStatus),
      onDiagnostics: (diag) => {
        setDiagnostics(diag);
        setActiveTier(diag.activeTier);
      },
      onModeChange: (nextMode) => setMode(nextMode),
      onSpeedChange: (nextSpeed) => setSpeed(nextSpeed),
      onPointerLockChange: (locked) => setPointerLocked(locked),
    });

    engineRef.current = engine;

    return () => {
      engine.dispose();
      engineRef.current = null;
    };
  }, []);

  const handleModeChange = useCallback((nextMode: FlightMode) => {
    setMode(nextMode);
    engineRef.current?.setMode(nextMode);
  }, []);

  const handleSpeedChange = useCallback((nextSpeed: number) => {
    setSpeed(nextSpeed);
    engineRef.current?.setCruiseSpeed(nextSpeed);
  }, []);

  const handleQualityChange = useCallback((preset: QualityPreset) => {
    setQualityPreset(preset);
    engineRef.current?.setQualityPreset(preset);
  }, []);

  const handleTargetFpsChange = useCallback((fps: 30 | 60) => {
    setTargetFps(fps);
    engineRef.current?.setTargetFps(fps);
  }, []);

  const handleMaxLodChange = useCallback((enabled: boolean) => {
    setMaxLod(enabled);
    engineRef.current?.setMaxLod(enabled);
  }, []);

  const handleToneModeChange = useCallback((nextTone: ToneMode) => {
    setToneMode(nextTone);
    engineRef.current?.setToneMode(nextTone);
  }, []);

  const handleGodRayIntensityChange = useCallback((nextIntensity: number) => {
    setGodRayIntensity(nextIntensity);
    engineRef.current?.setGodRayIntensity(nextIntensity);
  }, []);

  const handleDofEnabledChange = useCallback((enabled: boolean) => {
    setDofEnabled(enabled);
    engineRef.current?.setDofEnabled(enabled);
  }, []);

  const handleDofIntensityChange = useCallback((nextIntensity: number) => {
    setDofIntensity(nextIntensity);
    engineRef.current?.setDofIntensity(nextIntensity);
  }, []);

  const handleVegetationEnabledChange = useCallback((enabled: boolean) => {
    setVegetationEnabled(enabled);
    engineRef.current?.setVegetationEnabled(enabled);
  }, []);

  const handleFloraDensityChange = useCallback((density: number) => {
    setFloraDensity(density);
    engineRef.current?.setFloraDensity(density);
  }, []);

  const handleFishDensityChange = useCallback((density: number) => {
    setFishDensity(density);
    engineRef.current?.setFishDensity(density);
  }, []);

  const handleVisitLakesideNpc = useCallback(() => {
    engineRef.current?.visitLakesideNpc();
  }, []);

  const handleSeedSubmit = useCallback((nextSeed: string) => {
    const clean = nextSeed.trim() || DEFAULT_SEED;
    setSeed(clean);
    syncSeedToUrl(clean);
    engineRef.current?.setSeed(clean);
  }, []);

  const handleRandomSeed = useCallback(() => {
    const adj = SEED_ADJECTIVES[Math.floor(Math.random() * SEED_ADJECTIVES.length)];
    const noun = SEED_NOUNS[Math.floor(Math.random() * SEED_NOUNS.length)];
    const num = Math.floor(10 + Math.random() * 89);
    const next = `${adj}-${noun}-${num}`;
    handleSeedSubmit(next);
  }, [handleSeedSubmit]);

  const handleToggleFullscreen = useCallback(() => {
    if (!document.fullscreenEnabled) return;
    if (!document.fullscreenElement) {
      document.documentElement.requestFullscreen?.().catch(() => {});
    } else {
      document.exitFullscreen?.().catch(() => {});
    }
  }, []);

  // Global non-flight UI hotkeys (M, I, H, F, ?)
  useEffect(() => {
    const onFullscreenChange = () => setIsFullscreen(Boolean(document.fullscreenElement));
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

      if (e.code === 'KeyM') {
        setMode((prev) => {
          const next = prev === 'auto' ? 'manual' : 'auto';
          engineRef.current?.setMode(next);
          return next;
        });
      } else if (e.code === 'KeyI') {
        setShowDiagnostics((prev) => !prev);
      } else if (e.code === 'KeyH') {
        setHudCollapsed((prev) => !prev);
      } else if (e.code === 'KeyF') {
        handleToggleFullscreen();
      } else if (e.key === '?' || (e.code === 'Slash' && e.shiftKey)) {
        setShowHelp((prev) => !prev);
      } else if (e.code === 'Escape') {
        setShowHelp(false);
      }
    };

    document.addEventListener('fullscreenchange', onFullscreenChange);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('fullscreenchange', onFullscreenChange);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [handleToggleFullscreen]);

  return (
    <main
      className="relative h-screen w-screen overflow-hidden bg-[#0b1012]"
      data-state={status}
      data-flight-mode={mode}
    >
      {/* Dedicated isolated WebGL2 canvas mount container */}
      <div ref={canvasMountRef} className="h-full w-full" />

      {/* Graceful WebGL2 unavailable or context lost status */}
      {status === 'no-webgl2' && (
        <div
          role="alert"
          className="fixed inset-0 z-40 flex items-center justify-center bg-[#0b1012] p-6 text-center"
        >
          <div className="max-w-md rounded-xl border border-white/12 bg-[#121a1e] p-6">
            <h1 className="font-display text-xl font-semibold text-stone-100">
              WebGL2 Unavailable
            </h1>
            <p className="mt-2 text-sm text-stone-300">
              RIVERWILD requires a WebGL2-capable browser and graphics context to render
              procedural terrain, rivers, and volumetric lighting.
            </p>
          </div>
        </div>
      )}

      {status === 'context-lost' && (
        <div
          role="status"
          className="fixed inset-0 z-40 flex items-center justify-center bg-[#0b1012]/90 p-6 text-center"
        >
          <div className="max-w-sm rounded-xl border border-white/12 bg-[#121a1e] p-5">
            <h2 className="font-display text-base font-semibold text-amber-300">
              Graphics Context Interrupted
            </h2>
            <p className="mt-1.5 text-xs text-stone-300">
              Attempting to restore the WebGL2 renderer automatically.
            </p>
          </div>
        </div>
      )}

      {status === 'ready' && (
        <>
          <HudOverlay
            mode={mode}
            speed={speed}
            qualityPreset={qualityPreset}
            activeTier={activeTier}
            targetFps={targetFps}
            maxLod={maxLod}
            toneMode={toneMode}
            godRayIntensity={godRayIntensity}
            dofEnabled={dofEnabled}
            dofIntensity={dofIntensity}
            vegetationEnabled={vegetationEnabled}
            floraDensity={floraDensity}
            fishDensity={fishDensity}
            seed={seed}
            pointerLocked={pointerLocked}
            showDiagnostics={showDiagnostics}
            showHelp={showHelp}
            hudCollapsed={hudCollapsed}
            isFullscreen={isFullscreen}
            fullscreenSupported={fullscreenSupported}
            onModeChange={handleModeChange}
            onSpeedChange={handleSpeedChange}
            onQualityChange={handleQualityChange}
            onTargetFpsChange={handleTargetFpsChange}
            onMaxLodChange={handleMaxLodChange}
            onToneModeChange={handleToneModeChange}
            onGodRayIntensityChange={handleGodRayIntensityChange}
            onDofEnabledChange={handleDofEnabledChange}
            onDofIntensityChange={handleDofIntensityChange}
            onVegetationEnabledChange={handleVegetationEnabledChange}
            onFloraDensityChange={handleFloraDensityChange}
            onFishDensityChange={handleFishDensityChange}
            onSeedSubmit={handleSeedSubmit}
            onRandomSeed={handleRandomSeed}
            onToggleDiagnostics={() => setShowDiagnostics((v) => !v)}
            onToggleHelp={() => setShowHelp((v) => !v)}
            onToggleHudCollapsed={() => setHudCollapsed((v) => !v)}
            onToggleFullscreen={handleToggleFullscreen}
            onVisitLakesideNpc={handleVisitLakesideNpc}
          />

          {showDiagnostics && (
            <DiagnosticsPanel
              diagnostics={diagnostics}
              onClose={() => setShowDiagnostics(false)}
            />
          )}

          {showHelp && <ControlsHelpModal onClose={() => setShowHelp(false)} />}
        </>
      )}
    </main>
  );
}
