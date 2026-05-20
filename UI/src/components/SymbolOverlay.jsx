function displaySymbol(symbol) {
  if (symbol === 'letter_x') return 'x';
  return symbol;
}

export default function SymbolOverlay({ symbols, imageDims }) {
  if (!symbols?.length) return null;

  return (
    <div className="absolute inset-0 pointer-events-none flex items-center justify-center">
      <div className="relative w-full h-full">
        {symbols.map((s, idx) => {
          const leftStr = `${(s.box[0] / imageDims.w) * 100}%`;
          const topStr = `${(s.box[1] / imageDims.h) * 100}%`;
          const widthStr = `${(s.box[2] / imageDims.w) * 100}%`;
          const heightStr = `${(s.box[3] / imageDims.h) * 100}%`;

          return (
            <div
              key={idx}
              className="absolute border-2 border-green-500 bg-green-400/20 group pointer-events-auto transition-all hover:bg-green-400/40 hover:z-10 cursor-help rounded-sm"
              style={{ left: leftStr, top: topStr, width: widthStr, height: heightStr }}
            >
              <div className="absolute bottom-full left-1/2 -translate-x-1/2 mb-2 hidden group-hover:block bg-gray-900 text-white text-sm px-3 py-1 rounded shadow-xl whitespace-nowrap font-mono">
                {displaySymbol(s.symbol)}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
