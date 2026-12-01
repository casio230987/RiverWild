interface ControlsHelpModalProps {
  onClose: () => void;
}

export function ControlsHelpModal({ onClose }: ControlsHelpModalProps) {
  return (
    <div
      role="dialog"
      aria-label="Flight controls help"
      data-testid="controls-help-dialog"
      className="pointer-events-auto fixed bottom-24 left-1/2 z-30 w-[min(420px,92vw)] -translate-x-1/2 rounded-xl border border-white/12 bg-[#0b1012]/94 p-5 text-sm text-stone-200 shadow-2xl"
    >
      <div className="mb-3 flex items-center justify-between border-b border-white/10 pb-2">
        <h2 className="font-display text-base font-semibold text-stone-100">
          Flight Controls
        </h2>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close controls help"
          className="rounded px-2 py-0.5 text-xs text-stone-400 transition-colors hover:bg-white/10 hover:text-white focus-visible:outline-2 focus-visible:outline-amber-400"
        >
          Close
        </button>
      </div>

      <dl className="grid grid-cols-[120px_1fr] gap-x-3 gap-y-2 text-xs">
        <dt className="font-mono-num text-amber-300">W A S D</dt>
        <dd className="text-stone-300">Fly forward, backward, and strafe in Manual mode</dd>

        <dt className="font-mono-num text-amber-300">Q / E</dt>
        <dd className="text-stone-300">Descend or ascend vertically</dd>

        <dt className="font-mono-num text-amber-300">Mouse / Drag</dt>
        <dd className="text-stone-300">
          Click viewport to lock pointer, or click and drag to steer look direction
        </dd>

        <dt className="font-mono-num text-amber-300">Shift</dt>
        <dd className="text-stone-300">Hold for speed boost</dd>

        <dt className="font-mono-num text-amber-300">Scroll Wheel</dt>
        <dd className="text-stone-300">Adjust cruise speed</dd>

        <dt className="font-mono-num text-amber-300">M</dt>
        <dd className="text-stone-300">Switch between Auto and Manual flight</dd>

        <dt className="font-mono-num text-amber-300">I / H / F</dt>
        <dd className="text-stone-300">Toggle Diagnostics, Hide HUD, or Fullscreen</dd>
      </dl>
    </div>
  );
}
