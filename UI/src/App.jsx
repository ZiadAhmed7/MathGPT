import { useCallback, useEffect, useState } from 'react';
import InputPanel from './components/InputPanel';
import ResultsPanel from './components/ResultsPanel';
import { CANVAS_HEIGHT, CANVAS_WIDTH } from './constants/canvas';
import { blobUrlToDataUrl, canvasToDataUrl } from './lib/imageCapture';
import { formatPipelineError } from './lib/errors';
import { pingBridge, runPipelineFromImageDataUrl } from './lib/pipelineBridge';

export default function App() {
  const [mode, setMode] = useState('draw');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [previewImage, setPreviewImage] = useState(null);
  const [bridgeReady, setBridgeReady] = useState(false);
  const [showDebug, setShowDebug] = useState(false);
  const [resetKey, setResetKey] = useState(0);
  const [sessionHistory, setSessionHistory] = useState([]);

  useEffect(() => {
    pingBridge().then((status) => setBridgeReady(status.ok));
  }, []);

  const handleReset = useCallback(() => {
    setResult(null);
    setError(null);
    setPreviewImage(null);
    setLoading(false);
    setResetKey((k) => k + 1);
  }, []);

  const handleSolve = useCallback(
    async ({ mode: inputMode, canvasRef, previewImage: preview, setImageDims }) => {
      setLoading(true);
      setError(null);
      setResult(null);

      try {
        let dataUrl;

        if (inputMode === 'draw') {
          const canvas = canvasRef.current;
          if (!canvas) throw new Error('Canvas not ready.');
          dataUrl = canvasToDataUrl(canvas);
          setImageDims({ w: CANVAS_WIDTH, h: CANVAS_HEIGHT });
        } else if (preview?.startsWith('data:')) {
          dataUrl = preview;
        } else if (preview?.startsWith('blob:')) {
          dataUrl = await blobUrlToDataUrl(preview);
        } else {
          throw new Error('No image selected. Upload or capture a photo first.');
        }

        const data = await runPipelineFromImageDataUrl(dataUrl, {
          includeDebug: showDebug,
          source: inputMode,
        });

        if (data.status === 'error') {
          throw new Error(data.error || 'Pipeline failed.');
        }

        if (!data.recognized_expression?.trim()) {
          throw new Error('No mathematical expression could be recognized.');
        }

        setResult(data);
        setSessionHistory((prev) => [
          {
            id: Date.now(),
            image: dataUrl,
            result: data,
          },
          ...prev.slice(0, 7),
        ]);
      } catch (err) {
        setError(formatPipelineError(err.message));
      } finally {
        setLoading(false);
      }
    },
    [showDebug],
  );

  const loadHistoryItem = useCallback((item) => {
    setMode('upload');
    setPreviewImage(item.image);
    setResult(item.result);
    setError(null);
  }, []);

  return (
    <div className="min-h-screen bg-gray-50 text-gray-800 font-sans p-4 md:p-8">
      <header className="max-w-4xl mx-auto mb-6 text-center">
        <h1 className="text-4xl font-extrabold text-blue-600 mb-2 tracking-tight">
          MathGPT
        </h1>
        <p className="text-gray-500 font-medium">
          Intelligent Equation Solver & Explainer
        </p>
        {!bridgeReady && (
          <p className="mt-3 text-sm text-amber-800 bg-amber-50 border border-amber-200 rounded-lg px-4 py-2 inline-block">
            Run <code className="font-mono text-xs">python run_ui.py</code> to connect the local
            pipeline.
          </p>
        )}
      </header>

      <main className="max-w-4xl mx-auto flex flex-col gap-6">
        <InputPanel
          mode={mode}
          onModeChange={setMode}
          loading={loading}
          onSolve={handleSolve}
          onReset={handleReset}
          previewImage={previewImage}
          setPreviewImage={setPreviewImage}
          result={result}
          resetKey={resetKey}
          showDebug={showDebug}
        />

        <div className="bg-white rounded-2xl shadow-sm border border-gray-200 p-5 md:p-6 flex flex-col min-h-[420px] lg:min-h-[500px]">
          <div className="flex items-center justify-between border-b border-gray-100 pb-4 mb-4 gap-3">
            <h2 className="text-lg font-bold text-gray-800">Results</h2>
            <label className="flex items-center gap-2 text-xs text-gray-600 cursor-pointer select-none shrink-0">
              <input
                type="checkbox"
                checked={showDebug}
                onChange={(e) => setShowDebug(e.target.checked)}
                className="rounded border-gray-300"
              />
              Show debug steps
            </label>
          </div>
          <ResultsPanel
            result={result}
            error={error}
            loading={loading}
            showDebug={showDebug}
          />
        </div>
      </main>
      {sessionHistory.length > 0 && (
        <section className="max-w-4xl mx-auto mt-6 bg-white rounded-2xl shadow-sm border border-gray-200 p-4">
          <h3 className="text-xs font-bold text-gray-400 uppercase tracking-wider mb-3">Recent</h3>
          <div className="flex gap-3 overflow-x-auto">
            {sessionHistory.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => loadHistoryItem(item)}
                className="shrink-0 w-28 h-20 rounded-lg overflow-hidden border hover:border-blue-400 transition-colors"
                title={item.result?.recognized_expression || 'History item'}
              >
                <img src={item.image} alt="history" className="w-full h-full object-cover bg-gray-100" />
              </button>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
