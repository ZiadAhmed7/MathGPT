const COLORS = ['#000000', '#2563EB', '#DC2626', '#16A34A'];
const WIDTHS = [
  { w: 2, label: 'Thin' },
  { w: 4, label: 'Norm' },
  { w: 8, label: 'Thick' },
];

export default function DrawToolbar({ strokeColor, strokeWidth, onColor, onWidth }) {
  return (
    <div className="flex items-center justify-between mb-3 px-2">
      <div className="flex items-center gap-3">
        <span className="text-xs text-gray-400 font-bold uppercase tracking-wider">Color:</span>
        {COLORS.map((color) => (
          <button
            key={color}
            type="button"
            onClick={() => onColor(color)}
            className={`w-6 h-6 rounded-full transition-transform ${
              strokeColor === color ? 'scale-125 ring-2 ring-offset-1 ring-blue-300' : ''
            }`}
            style={{ backgroundColor: color }}
            aria-label={`Stroke color ${color}`}
          />
        ))}
      </div>
      <div className="flex items-center gap-3">
        <span className="text-xs text-gray-400 font-bold uppercase tracking-wider">Width:</span>
        {WIDTHS.map((sz) => (
          <button
            key={sz.w}
            type="button"
            onClick={() => onWidth(sz.w)}
            className={`text-xs px-2 py-1 rounded transition-colors ${
              strokeWidth === sz.w ? 'bg-gray-200 font-bold' : 'text-gray-500 hover:bg-gray-100'
            }`}
          >
            {sz.label}
          </button>
        ))}
      </div>
    </div>
  );
}
