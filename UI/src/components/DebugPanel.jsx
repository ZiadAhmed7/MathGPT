const PANEL_LABELS = {
  raw: 'Raw camera capture',
  enhanced: 'Contrast enhanced',
  prepared: 'Letterboxed (draw-board size)',
  preprocessed: 'Binary (thresholded)',
  boxes_overlay: 'Segmentation + boxes',
};

export default function DebugPanel({ debug, debugError, title = 'Debug steps' }) {
  if (debugError) {
    return (
      <p className="text-sm text-amber-700 bg-amber-50 border border-amber-200 rounded-lg p-3">
        Debug visuals unavailable: {debugError}
      </p>
    );
  }

  if (!debug || Object.keys(debug).length === 0) return null;

  const entries = Object.entries(PANEL_LABELS).filter(([key]) => debug[key]);

  return (
    <details className="group rounded-lg border border-gray-200 bg-gray-50 open:bg-white">
      <summary className="cursor-pointer list-none px-4 py-3 text-sm font-semibold text-gray-700 flex items-center justify-between">
        {title}
        <span className="text-xs font-normal text-gray-400 group-open:hidden">Show</span>
        <span className="text-xs font-normal text-gray-400 hidden group-open:inline">Hide</span>
      </summary>
      <div className="px-4 pb-4 grid grid-cols-1 sm:grid-cols-2 gap-3">
        {entries.map(([key, label]) => (
          <figure key={key} className="rounded-lg border border-gray-200 overflow-hidden bg-white">
            <figcaption className="text-xs font-medium text-gray-500 px-2 py-1.5 border-b">
              {label}
            </figcaption>
            <img
              src={`data:image/png;base64,${debug[key]}`}
              alt={label}
              className="w-full h-auto max-h-44 object-contain bg-gray-100"
            />
          </figure>
        ))}
      </div>
    </details>
  );
}
