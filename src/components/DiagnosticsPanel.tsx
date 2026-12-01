import type { EngineDiagnostics } from '../engine/riverwildEngine';

interface DiagnosticsPanelProps {
  diagnostics: EngineDiagnostics | null;
  onClose: () => void;
}

export function DiagnosticsPanel({ diagnostics, onClose }: DiagnosticsPanelProps) {
  if (!diagnostics) return null;

  const gpuText =
    diagnostics.gpuMs !== null ? `${diagnostics.gpuMs.toFixed(1)} ms` : 'N/A';

  return (
    <aside
      aria-label="Performance diagnostics"
      data-testid="diagnostics-panel"
      className="pointer-events-auto fixed top-14 right-4 z-20 w-72 rounded-xl border border-white/12 bg-[#0b1012]/88 p-4 text-xs text-stone-200 shadow-xl"
    >
      <div className="mb-3 flex items-center justify-between border-b border-white/10 pb-2">
        <h2 className="font-display text-sm font-semibold tracking-tight text-stone-100">
          Diagnostics
        </h2>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close diagnostics"
          className="rounded px-1.5 py-0.5 text-stone-400 transition-colors hover:bg-white/10 hover:text-white focus-visible:outline-2 focus-visible:outline-amber-400"
        >
          Close
        </button>
      </div>

      <dl className="font-mono-num grid grid-cols-2 gap-x-3 gap-y-1.5">
        <dt className="text-stone-400">FPS</dt>
        <dd className="text-right font-medium text-amber-300">
          {diagnostics.fps.toFixed(1)}
        </dd>

        <dt className="text-stone-400">p95 Frame</dt>
        <dd className="text-right">{diagnostics.p95FrameMs.toFixed(1)} ms</dd>

        <dt className="text-stone-400">CPU / GPU</dt>
        <dd className="text-right">
          {diagnostics.cpuMs.toFixed(1)} ms / {gpuText}
        </dd>

        <dt className="text-stone-400">Render Size</dt>
        <dd className="text-right">
          {diagnostics.renderWidth}×{diagnostics.renderHeight} (
          {Math.round(diagnostics.renderScale * 100)}%)
        </dd>

        <dt className="text-stone-400">Quality Tier</dt>
        <dd className="text-right capitalize">
          {diagnostics.activeTier}
          {diagnostics.qualityPreset === 'auto' ? ` · ${diagnostics.targetFps}p` : ''}
        </dd>

        <dt className="text-stone-400">LOD Mode</dt>
        <dd className="text-right">
          {diagnostics.maxLod
            ? `Max (LOD 0 · ${diagnostics.detailLodCounts[0]})`
            : `Auto (${diagnostics.detailLodCounts[0]}/${diagnostics.detailLodCounts[1]}/${diagnostics.detailLodCounts[2]})`}
        </dd>

        <dt className="text-stone-400">Pipeline</dt>
        <dd className="text-right">
          {diagnostics.hdrEnabled ? 'HDR16F' : 'LDR8'}
          {diagnostics.isSoftwareGl ? ' · SW' : ''}
        </dd>

        <dt className="text-stone-400">Tone</dt>
        <dd className="text-right capitalize">{diagnostics.toneMode}</dd>

        <dt className="text-stone-400">Draw Calls</dt>
        <dd className="text-right">{diagnostics.drawCalls}</dd>

        <dt className="text-stone-400">Triangles</dt>
        <dd className="text-right">{diagnostics.triangles.toLocaleString()}</dd>

        <dt className="text-stone-400">Instances</dt>
        <dd className="text-right">
          {diagnostics.visibleInstances.toLocaleString()}
        </dd>

        <dt className="text-stone-400">River Life</dt>
        <dd className="text-right">
          {diagnostics.activeFloraInstances.toLocaleString()} flora · {diagnostics.activeFishCount.toLocaleString()} fish
        </dd>

        <dt className="text-stone-400">Chunks</dt>
        <dd className="text-right">
          {diagnostics.activeChunks} / {diagnostics.maxCachedChunks}
        </dd>

        <dt className="text-stone-400">Gen Queue</dt>
        <dd className="text-right">{diagnostics.queueLength}</dd>

        <dt className="text-stone-400">Origin Shifts</dt>
        <dd className="text-right">{diagnostics.originShifts}</dd>

        <dt className="text-stone-400">World Pos</dt>
        <dd className="text-right">
          {Math.round(diagnostics.worldX)}, {Math.round(diagnostics.worldY)},{' '}
          {Math.round(diagnostics.worldZ)}
        </dd>

        <dt className="text-stone-400">Speed</dt>
        <dd className="text-right">{diagnostics.speed.toFixed(1)} m/s</dd>
      </dl>

      <p
        className="mt-2.5 truncate border-t border-white/10 pt-2 text-[11px] text-stone-400"
        title={diagnostics.gpuRenderer}
      >
        {diagnostics.gpuRenderer}
      </p>
    </aside>
  );
}
