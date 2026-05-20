import { AlertCircle, Loader2, Play } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import { BlockMath } from 'react-katex';
import DebugPanel from './DebugPanel';

export default function ResultsPanel({
  result,
  error,
  loading,
  showDebug,
}) {
  if (loading) {
    return (
      <div className="flex-1 flex flex-col items-center justify-center gap-4 py-12 text-center">
        <Loader2 className="animate-spin text-blue-600" size={40} />
        <div>
          <p className="font-semibold text-gray-700">Processing equation…</p>
          <p className="text-sm text-gray-500 mt-1">
            Segmenting symbols, running CNN, solving, and generating explanation.
          </p>
        </div>
      </div>
    );
  }

  if (!result && !error) {
    return (
      <div className="flex-1 flex flex-col items-center justify-center text-gray-400 text-center px-4">
        <div className="w-16 h-16 bg-gray-50 rounded-full flex items-center justify-center mb-4 border border-gray-100">
          <Play size={24} className="text-gray-300" />
        </div>
        <p className="font-medium text-gray-500">Ready when you are</p>
        <p className="text-sm mt-1">Draw, upload, or snap a photo, then press Solve.</p>
      </div>
    );
  }

  return (
    <div className="flex-1 flex flex-col gap-5 overflow-y-auto">
      {error && (
        <div className="bg-red-50 text-red-800 p-4 rounded-xl border border-red-200 flex gap-3">
          <AlertCircle className="shrink-0 mt-0.5" size={20} />
          <div className="text-sm">
            <p className="font-semibold mb-1">{error.message}</p>
            {error.hint && <p className="text-red-700/90">{error.hint}</p>}
          </div>
        </div>
      )}

      {result && (
        <>
          <section className="bg-gradient-to-b from-blue-50/60 to-white p-5 rounded-xl border border-blue-100">
            <p className="text-xs text-gray-500 uppercase tracking-widest mb-2 font-bold text-center">
              Recognized expression
            </p>
            <div className="text-gray-800 overflow-x-auto text-center py-1 min-h-[2.5rem] flex items-center justify-center">
              {result.recognized_expression ? (
                <BlockMath math={result.recognized_expression} />
              ) : (
                <span className="text-gray-400 text-sm">Nothing recognized</span>
              )}
            </div>
            <hr className="w-12 border-blue-200 mx-auto my-4" />
            <p className="text-xs text-blue-600 uppercase tracking-widest mb-2 font-bold text-center">
              Solution
            </p>
            <div className="text-2xl text-blue-700 overflow-x-auto text-center py-1">
              {result.solution ? (
                <BlockMath math={result.solution} />
              ) : (
                <span className="text-gray-400 text-sm font-normal">No solution computed</span>
              )}
            </div>
          </section>

          {result.explanation ? (
            <section className="prose prose-sm prose-blue max-w-none text-gray-700 bg-gray-50 p-5 rounded-xl border border-gray-100">
              <h3 className="text-base font-bold text-gray-800 mt-0 mb-3">Explanation</h3>
              <ReactMarkdown>{result.explanation}</ReactMarkdown>
            </section>
          ) : (
            <p className="text-sm text-gray-500 text-center italic">
              No step-by-step explanation was generated.
            </p>
          )}

          {result.symbols?.length > 0 && (
            <p className="text-xs text-gray-500 text-center">
              Detected {result.symbols.length} symbol
              {result.symbols.length === 1 ? '' : 's'}
              {result.source === 'camera' ? ' (camera-normalized input)' : ''}
            </p>
          )}

          {showDebug && (
            <DebugPanel
              debug={result.debug}
              debugError={result.debug_error}
              title="Show debug steps"
            />
          )}
        </>
      )}
    </div>
  );
}
