import {
  CirclePlay,
  Camera,
  Eraser,
  Image as ImageIcon,
  Loader2,
  Play,
  Redo2,
  RotateCcw,
  Undo,
} from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { CANVAS_HEIGHT, CANVAS_WIDTH } from '../constants/canvas';
import { useCamera } from '../hooks/useCamera';
import { useCanvasDrawing } from '../hooks/useCanvasDrawing';
import { previewCameraPreprocess } from '../lib/pipelineBridge';
import DebugPanel from './DebugPanel';
import DrawToolbar from './DrawToolbar';
import DrawingCanvas from './DrawingCanvas';
import ModeTabs from './ModeTabs';
import SymbolOverlay from './SymbolOverlay';

export default function InputPanel({
  mode,
  onModeChange,
  loading,
  onSolve,
  onReset,
  previewImage,
  setPreviewImage,
  result,
  resetKey,
  showDebug,
}) {
  const canvasRef = useRef(null);
  const [imageDims, setImageDims] = useState({ w: CANVAS_WIDTH, h: CANVAS_HEIGHT });
  const [cameraDebug, setCameraDebug] = useState(null);
  const [cameraDebugLoading, setCameraDebugLoading] = useState(false);

  const drawing = useCanvasDrawing(canvasRef);
  const camera = useCamera();

  useEffect(() => {
    if (mode === 'draw') {
      drawing.initCanvas();
    }
    if (mode !== 'camera') {
      camera.stopCamera();
      setCameraDebug(null);
    }
  }, [mode, resetKey]);

  const handleModeChange = (next) => {
    setPreviewImage(null);
    setCameraDebug(null);
    onModeChange(next);
  };

  const handleFileUpload = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setPreviewImage(URL.createObjectURL(file));
    if (e.target) e.target.value = '';
  };

  const handleImageLoad = (e) => {
    setImageDims({ w: e.target.naturalWidth, h: e.target.naturalHeight });
  };

  const handleCapture = () => {
    const dataUrl = camera.capturePhoto();
    if (dataUrl) {
      setPreviewImage(dataUrl);
      setCameraDebug(null);
    }
  };

  const handleRetake = () => {
    setPreviewImage(null);
    setCameraDebug(null);
    camera.startCamera();
  };

  const handleCameraDebugPreview = async () => {
    if (!previewImage) return;
    setCameraDebugLoading(true);
    try {
      let dataUrl = previewImage;
      if (previewImage.startsWith('blob:')) {
        const res = await fetch(previewImage);
        const blob = await res.blob();
        dataUrl = await new Promise((resolve, reject) => {
          const r = new FileReader();
          r.onload = () => resolve(r.result);
          r.onerror = reject;
          r.readAsDataURL(blob);
        });
      }
      const res = await previewCameraPreprocess(dataUrl);
      if (res.status === 'error') throw new Error(res.error);
      setCameraDebug(res.debug);
    } catch (err) {
      setCameraDebug({ _error: err.message });
    } finally {
      setCameraDebugLoading(false);
    }
  };

  const overlayDims =
    mode === 'draw'
      ? { w: CANVAS_WIDTH, h: CANVAS_HEIGHT }
      : imageDims;

  const showSymbolOverlay = result?.symbols?.length > 0 && (mode === 'draw' || previewImage);

  const canSolve =
    !loading && (mode === 'draw' || ((mode === 'upload' || mode === 'camera') && previewImage));

  return (
    <div className="bg-white rounded-2xl shadow-sm border border-gray-200 p-4 md:p-6 flex flex-col gap-4">
      <div className="flex items-center justify-between gap-2">
        <ModeTabs mode={mode} onChange={handleModeChange} />
        <button
          type="button"
          onClick={onReset}
          disabled={loading}
          className="shrink-0 flex items-center gap-1.5 text-xs font-medium text-gray-600 hover:text-gray-900 bg-gray-100 hover:bg-gray-200 disabled:opacity-50 px-3 py-2 rounded-lg transition-colors"
          title="Clear input and results"
        >
          <RotateCcw size={14} /> Reset
        </button>
      </div>

      {mode === 'draw' && (
        <DrawToolbar
          strokeColor={drawing.strokeColor}
          strokeWidth={drawing.strokeWidth}
          onColor={drawing.setStrokeColor}
          onWidth={drawing.setStrokeWidth}
        />
      )}

      {/* Fixed-height viewport — prevents flex growth after solve */}
      <div className={`relative h-[400px] md:h-[450px] shrink-0 rounded-xl overflow-hidden border-2 transition-colors ${mode === 'draw' ? 'bg-[size:20px_20px] bg-[linear-gradient(to_right,#e5e7eb_1px,transparent_1px),linear-gradient(to_bottom,#e5e7eb_1px,transparent_1px)] bg-white border-gray-300' : 'bg-gray-50 border-dashed border-gray-300'}`}>
        {mode === 'draw' && (
          <div className="w-full h-full flex items-center justify-center">
            <DrawingCanvas
              canvasRef={canvasRef}
              overlay={
                showSymbolOverlay ? (
                  <div className="absolute inset-0 pointer-events-none">
                    <SymbolOverlay symbols={result.symbols} imageDims={overlayDims} />
                  </div>
                ) : null
              }
              onMouseDown={drawing.startDrawing}
              onMouseMove={drawing.draw}
              onMouseUp={drawing.stopDrawing}
              onMouseLeave={drawing.stopDrawing}
              onTouchStart={drawing.startDrawing}
              onTouchMove={drawing.draw}
              onTouchEnd={drawing.stopDrawing}
            />
          </div>
        )}

        {mode === 'upload' && (
          <div className="w-full h-full flex items-center justify-center p-3">
            {previewImage ? (
              <div className="relative max-w-full max-h-full">
                <img
                  src={previewImage}
                  alt="Uploaded"
                  onLoad={handleImageLoad}
                  className="max-w-full max-h-[280px] object-contain rounded"
                />
                {showSymbolOverlay && (
                  <SymbolOverlay symbols={result.symbols} imageDims={overlayDims} />
                )}
              </div>
            ) : (
              <label className="cursor-pointer flex flex-col items-center text-gray-400 hover:text-blue-600 transition-colors p-6">
                <ImageIcon size={40} className="mb-2 opacity-50" />
                <span className="font-medium text-sm">Tap to upload an image</span>
                <input type="file" className="hidden" accept="image/*" onChange={handleFileUpload} />
              </label>
            )}
          </div>
        )}

        {mode === 'camera' && (
          <div className="w-full h-full flex items-center justify-center bg-black relative">
            {!previewImage ? (
              <>
                {camera.stream ? (
                  <>
                    <video
                      ref={camera.videoRef}
                      autoPlay
                      playsInline
                      muted
                      className="max-w-full max-h-full object-contain"
                    />
                    {/* Framing guide: shows user where to position the equation */}
                    <div
                      className="absolute pointer-events-none"
                      style={{
                        top: '12%', left: '8%', right: '8%', bottom: '20%',
                        border: '2px dashed rgba(96,165,250,0.85)',
                        borderRadius: '8px',
                        boxShadow: '0 0 0 9999px rgba(0,0,0,0.28)',
                      }}
                    />
                    <p className="absolute top-3 left-1/2 -translate-x-1/2 text-xs text-blue-200 font-medium bg-black/40 px-3 py-1 rounded-full whitespace-nowrap pointer-events-none">
                      Align equation inside the box
                    </p>
                    <button
                      type="button"
                      onClick={handleCapture}
                      className="absolute bottom-3 left-1/2 -translate-x-1/2 bg-white text-black px-5 py-2 rounded-full text-sm font-bold shadow-lg hover:bg-gray-100 flex items-center gap-2"
                    >
                      <Camera size={16} /> Capture
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    onClick={camera.startCamera}
                    disabled={camera.starting || loading}
                    className="bg-white text-black px-5 py-2 rounded-full text-sm font-bold shadow-lg hover:bg-gray-100 disabled:opacity-60 flex items-center gap-2"
                  >
                    {camera.starting ? <Loader2 size={16} className="animate-spin" /> : <CirclePlay size={16} />}
                    Start Camera
                  </button>
                )}
              </>
            ) : (
              <>
                <div className="relative max-w-full max-h-full">
                  <img
                    src={previewImage}
                    alt="Captured"
                    onLoad={handleImageLoad}
                    className="max-w-full max-h-[280px] object-contain"
                  />
                  {showSymbolOverlay && (
                    <SymbolOverlay symbols={result.symbols} imageDims={overlayDims} />
                  )}
                </div>
                <button
                  type="button"
                  onClick={handleRetake}
                  disabled={loading}
                  className="absolute top-2 right-2 bg-gray-900/80 text-white text-xs font-medium px-3 py-1.5 rounded-full hover:bg-red-600 transition-colors flex items-center gap-1"
                >
                  <Camera size={14} /> Retake
                </button>
              </>
            )}
          </div>
        )}
      </div>

      {mode === 'camera' && previewImage && showDebug && (
        <div className="space-y-2">
          <button
            type="button"
            onClick={handleCameraDebugPreview}
            disabled={cameraDebugLoading || loading}
            className="text-xs font-medium text-blue-700 hover:text-blue-900 disabled:opacity-50"
          >
            {cameraDebugLoading ? 'Building preview…' : 'Preview camera preprocessing'}
          </button>
          {cameraDebug?._error && (
            <p className="text-xs text-red-600">{cameraDebug._error}</p>
          )}
          {cameraDebug && !cameraDebug._error && (
            <DebugPanel debug={cameraDebug} title="Camera pipeline preview" />
          )}
        </div>
      )}

      {camera.error && mode === 'camera' && !previewImage && (
        <p className="text-sm text-red-600">{camera.error}</p>
      )}

      <div className="flex gap-2">
        {mode === 'draw' && (
          <>
            <button
              type="button"
              onClick={drawing.undo}
              disabled={loading || drawing.history.length === 0}
              className="p-2.5 text-gray-500 bg-gray-100 hover:bg-gray-200 disabled:opacity-50 rounded-xl"
              title="Undo"
            >
              <Undo size={18} />
            </button>
            <button
              type="button"
              onClick={drawing.redo}
              disabled={loading || drawing.redoStack.length === 0}
              className="p-2.5 text-gray-500 bg-gray-100 hover:bg-gray-200 disabled:opacity-50 rounded-xl"
              title="Redo"
            >
              <Redo2 size={18} />
            </button>
            <button
              type="button"
              onClick={() => drawing.clearCanvas()}
              disabled={loading}
              className="p-2.5 text-gray-500 bg-gray-100 hover:bg-gray-200 disabled:opacity-50 rounded-xl"
              title="Clear canvas"
            >
              <Eraser size={18} />
            </button>
          </>
        )}

        <button
          type="button"
          onClick={() =>
            onSolve({
              mode,
              canvasRef,
              previewImage,
              setImageDims,
            })
          }
          disabled={!canSolve}
          className="flex-1 flex items-center justify-center gap-2 bg-blue-600 hover:bg-blue-700 disabled:bg-blue-300 disabled:cursor-not-allowed text-white font-bold py-3 px-5 rounded-xl shadow-sm transition-colors"
        >
          {loading ? <Loader2 className="animate-spin" size={18} /> : <Play size={18} />}
          {loading ? 'Processing…' : 'Solve equation'}
        </button>
      </div>
    </div>
  );
}
