import React, { useState, useRef, useEffect } from 'react';
import { Upload, PenTool, Eraser, Play, Loader2, Image as ImageIcon, Camera, X, Undo, Redo, Download, Copy, Check, Grid3X3, Clock, Trash2 } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import { BlockMath } from 'react-katex';
import 'katex/dist/katex.min.css';

const API_URL = 'https://8a796223c49e4e.lhr.life/predict'; 

export default function App() {
  const [mode, setMode] = useState('draw'); 
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  
  // Image / Camera State
  const [uploadedImage, setUploadedImage] = useState(null);
  const [imageDims, setImageDims] = useState({ w: 800, h: 400 }); 
  const videoRef = useRef(null);
  const [cameraStream, setCameraStream] = useState(null);
  const [isDragging, setIsDragging] = useState(false);

  // Canvas State 
  const canvasRef = useRef(null);
  const [isDrawing, setIsDrawing] = useState(false);
  const [strokeColor, setStrokeColor] = useState('#000000');
  const [strokeWidth, setStrokeWidth] = useState(4);
  const [history, setHistory] = useState([]); 
  const [redoStack, setRedoStack] = useState([]);
  const [showGrid, setShowGrid] = useState(true);

  // Session History State (Saves past solves)
  const [sessionHistory, setSessionHistory] = useState([]);

  // UI Feedback State
  const [copiedId, setCopiedId] = useState(null);

  // --- Mode Change Cleanup ---
  useEffect(() => {
    if (mode !== 'camera') stopCamera();
    if (mode === 'draw' && canvasRef.current && history.length === 0) clearCanvas(true);
  }, [mode]);

  // --- Keyboard Shortcuts ---
  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.ctrlKey || e.metaKey) {
        // Ctrl+Z (Undo)
        if (e.key === 'z' && !e.shiftKey && mode === 'draw' && history.length > 0) {
          e.preventDefault(); handleUndo();
        }
        // Ctrl+Y or Ctrl+Shift+Z (Redo)
        if ((e.key === 'y' || (e.key === 'Z' && e.shiftKey)) && mode === 'draw' && redoStack.length > 0) {
          e.preventDefault(); handleRedo();
        }
        // Ctrl+Enter (Solve)
        if (e.key === 'Enter' && !loading) {
          e.preventDefault(); handleSolve();
        }
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [history, redoStack, mode, loading, uploadedImage]);

  // --- Canvas Drawing Logic ---
  const startDrawing = (e) => {
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    const currentState = ctx.getImageData(0, 0, canvas.width, canvas.height);
    
    setHistory((prev) => [...prev, currentState]);
    setRedoStack([]); // <-- NEW: Clear redo stack when new drawing starts

    const { offsetX, offsetY } = getCoordinates(e);
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = strokeWidth;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(offsetX, offsetY);
    setIsDrawing(true);
  };

  const draw = (e) => {
    if (!isDrawing) return;
    const { offsetX, offsetY } = getCoordinates(e);
    const ctx = canvasRef.current.getContext('2d');
    ctx.lineTo(offsetX, offsetY);
    ctx.stroke();
  };

  const stopDrawing = () => setIsDrawing(false);

  const clearCanvas = (force = false) => {
    if (!force && history.length > 0) {
      if (!window.confirm("Are you sure you want to clear your drawing?")) return;
    }
    const canvas = canvasRef.current;
    if(!canvas) return;
    const ctx = canvas.getContext('2d');
    
    // Save state before clearing so we can undo it
    const currentState = ctx.getImageData(0, 0, canvas.width, canvas.height);
    setHistory((prev) => [...prev, currentState]);
    setRedoStack([]); // <-- NEW: Clear redo stack on clear
    
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    setResult(null);
    setUploadedImage(null);
  };

  const handleUndo = () => {
    if (history.length === 0) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    
    // NEW: Save current state to redo stack before undoing
    const currentState = ctx.getImageData(0, 0, canvas.width, canvas.height);
    setRedoStack((prev) => [...prev, currentState]);

    // Apply previous state
    const previousState = history[history.length - 1];
    setHistory((prev) => prev.slice(0, -1));
    ctx.putImageData(previousState, 0, 0);
  };

  // NEW: Redo Function
  const handleRedo = () => {
    if (redoStack.length === 0) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    
    // Save current state to history before redoing
    const currentState = ctx.getImageData(0, 0, canvas.width, canvas.height);
    setHistory((prev) => [...prev, currentState]);

    // Apply next state from redo stack
    const nextState = redoStack[redoStack.length - 1];
    setRedoStack((prev) => prev.slice(0, -1));
    ctx.putImageData(nextState, 0, 0);
  };

  const getCoordinates = (e) => {
    const canvas = canvasRef.current;
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    let clientX, clientY;
    if (e.touches && e.touches.length > 0) {
      clientX = e.touches[0].clientX; clientY = e.touches[0].clientY;
    } else {
      clientX = e.clientX; clientY = e.clientY;
    }
    return { offsetX: (clientX - rect.left) * scaleX, offsetY: (clientY - rect.top) * scaleY };
  };

  // --- File/Camera Upload Logic ---
  const handleFileSelect = (file) => {
    if (file && file.type.startsWith('image/')) {
      setUploadedImage(URL.createObjectURL(file));
      setResult(null);
    }
  };

  const startCamera = async () => {
    setUploadedImage(null); setResult(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
      setCameraStream(stream);
      if (videoRef.current) videoRef.current.srcObject = stream;
    } catch (err) { setError("Camera access denied."); }
  };

  const stopCamera = () => {
    if (cameraStream) {
      cameraStream.getTracks().forEach(track => track.stop());
      setCameraStream(null);
    }
  };

  const capturePhoto = () => {
    const video = videoRef.current;
    if (!video) return;
    const snapCanvas = document.createElement('canvas');
    snapCanvas.width = video.videoWidth; snapCanvas.height = video.videoHeight;
    const ctx = snapCanvas.getContext('2d');
    ctx.drawImage(video, 0, 0, snapCanvas.width, snapCanvas.height);
    setUploadedImage(snapCanvas.toDataURL('image/png'));
    stopCamera();
  };

  // --- Utilities ---
  const handleCopy = (text, id) => {
    navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 2000);
  };

  const handleDownload = async () => {
    const link = document.createElement('a');
    link.download = 'mathgpt-equation.png';
    link.href = uploadedImage || generateWhiteCanvasBlob(false);
    link.click();
  };

  // Generates a clean white-background image for API & Download (ignoring the CSS grid)
  const generateWhiteCanvasBlob = async (asBlob = true) => {
    const exportCanvas = document.createElement('canvas');
    exportCanvas.width = canvasRef.current.width;
    exportCanvas.height = canvasRef.current.height;
    const eCtx = exportCanvas.getContext('2d');
    eCtx.fillStyle = 'white'; // Force white background
    eCtx.fillRect(0, 0, exportCanvas.width, exportCanvas.height);
    eCtx.drawImage(canvasRef.current, 0, 0); // Draw strokes on top
    
    if (!asBlob) return exportCanvas.toDataURL('image/png');
    return new Promise(resolve => exportCanvas.toBlob(resolve, 'image/png'));
  };

  // --- API Submission Logic ---
  const handleSolve = async () => {
    if ((mode === 'upload' || mode === 'camera') && !uploadedImage) return;
    if (mode === 'draw' && history.length === 0) return;

    setLoading(true); setError(null); setResult(null);

    try {
      const formData = new FormData();
      let displayImageUrl = '';

      if (mode === 'draw') {
        const blob = await generateWhiteCanvasBlob(true);
        formData.append("file", blob, "equation.png");
        displayImageUrl = URL.createObjectURL(blob);
        setUploadedImage(displayImageUrl);
        setImageDims({ w: canvasRef.current.width, h: canvasRef.current.height });
      } else {
        const response = await fetch(uploadedImage);
        const blob = await response.blob();
        formData.append("file", blob, "uploaded.png");
        displayImageUrl = uploadedImage;
      }

      const res = await fetch(API_URL, { method: "POST", body: formData });
      const data = await res.json();
      if (data.status === "error") throw new Error(data.error);
      
      setResult(data);
      
      // Feature: Save to Session History
      setSessionHistory(prev => [{
        id: Date.now(),
        image: displayImageUrl,
        result: data
      }, ...prev]);

    } catch (err) {
      setError(err.message || "Failed to connect to MathGPT Server.");
    } finally {
      setLoading(false);
    }
  };

  const loadHistoryItem = (item) => {
    setMode('upload');
    setUploadedImage(item.image);
    setResult(item.result);
    setError(null);
    const img = new Image();
    img.onload = () => setImageDims({ w: img.naturalWidth, h: img.naturalHeight });
    img.src = item.image;
  };

  // Define Grid CSS
  const gridCSS = showGrid ? "bg-[size:20px_20px] bg-[linear-gradient(to_right,#e5e7eb_1px,transparent_1px),linear-gradient(to_bottom,#e5e7eb_1px,transparent_1px)] bg-white" : "bg-white";

  return (
    <div className="min-h-screen bg-gray-100 text-gray-800 font-sans p-4 md:p-8 pb-20">
      <header className="max-w-4xl mx-auto mb-6 text-center">
        <h1 className="text-4xl font-extrabold text-blue-600 mb-2 tracking-tight">MathGPT</h1>
        <p className="text-gray-500 font-medium">Intelligent Equation Solver & Explainer</p>
      </header>

      <main className="max-w-4xl mx-auto flex flex-col gap-6">
        
        {/* TOP BOX: Input Area */}
        <div className="bg-white rounded-2xl shadow border border-gray-200 p-4 md:p-6 flex flex-col">
          
          <div className="flex justify-between items-center mb-4 border-b pb-4">
            <div className="flex gap-2 overflow-x-auto">
              {[
                { id: 'draw', icon: PenTool, label: 'Draw' },
                { id: 'upload', icon: Upload, label: 'Upload' },
                { id: 'camera', icon: Camera, label: 'Camera' }
              ].map((tab) => (
                <button 
                  key={tab.id}
                  onClick={() => { setMode(tab.id); if(tab.id === 'camera') startCamera(); }}
                  className={`flex items-center gap-2 px-4 py-2 rounded-xl font-medium transition-colors ${mode === tab.id ? 'bg-blue-100 text-blue-700' : 'text-gray-500 hover:bg-gray-100'}`}
                >
                  <tab.icon size={18}/> <span className="hidden sm:inline">{tab.label}</span>
                </button>
              ))}
            </div>
            
            {/* Feature: Grid Toggle */}
            {mode === 'draw' && (
              <button 
                onClick={() => setShowGrid(!showGrid)}
                className={`flex items-center gap-2 px-3 py-1.5 rounded-lg text-sm font-medium transition-colors ${showGrid ? 'bg-gray-800 text-white' : 'bg-gray-100 text-gray-500 hover:bg-gray-200'}`}
                title="Toggle Grid Paper"
              >
                <Grid3X3 size={16}/> <span className="hidden sm:inline">Grid</span>
              </button>
            )}
          </div>

          {/* Stroke Toolbar */}
          {mode === 'draw' && (
            <div className="flex items-center justify-between mb-3 px-2">
              <div className="flex items-center gap-3">
                <span className="text-xs text-gray-400 font-bold uppercase tracking-wider">Color:</span>
                {['#000000', '#2563EB', '#DC2626', '#16A34A'].map(color => (
                  <button 
                    key={color} onClick={() => setStrokeColor(color)}
                    className={`w-6 h-6 rounded-full transition-transform ${strokeColor === color ? 'scale-125 ring-2 ring-offset-1 ring-blue-300 shadow-sm' : ''}`}
                    style={{ backgroundColor: color }}
                  />
                ))}
              </div>
              <div className="flex items-center gap-2 bg-gray-50 p-1 rounded-lg border">
                {[
                  { w: 2, label: 'Thin' }, { w: 4, label: 'Norm' }, { w: 8, label: 'Thick' }
                ].map(sz => (
                  <button 
                    key={sz.w} onClick={() => setStrokeWidth(sz.w)}
                    className={`text-xs px-3 py-1 rounded-md transition-colors ${strokeWidth === sz.w ? 'bg-white shadow border font-bold text-blue-600' : 'text-gray-500 hover:bg-gray-200'}`}
                  >
                    {sz.label}
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Input Interface */}
          <div 
            className={`flex-1 relative rounded-xl overflow-hidden border-2 flex items-center justify-center h-[400px] md:h-[450px] transition-colors
              ${mode === 'draw' ? gridCSS + ' border-gray-300' : 'bg-gray-50 border-dashed border-gray-300'}
              ${isDragging ? 'border-blue-500 bg-blue-50' : ''}
            `}
            onDragOver={(e) => { e.preventDefault(); setIsDragging(true); }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => {
              e.preventDefault(); setIsDragging(false);
              if (mode === 'upload' && e.dataTransfer.files[0]) handleFileSelect(e.dataTransfer.files[0]);
            }}
          >
            
            {/* DRAW MODE */}
            <div className={mode === 'draw' ? 'w-full h-full' : 'hidden'}>
              <canvas
                ref={canvasRef}
                width={800} height={400}
                className="cursor-crosshair w-full h-full object-contain touch-none"
                onMouseDown={startDrawing} onMouseMove={draw} onMouseUp={stopDrawing} onMouseLeave={stopDrawing}
                onTouchStart={startDrawing} onTouchMove={draw} onTouchEnd={stopDrawing}
              />
            </div>

            {/* UPLOAD MODE */}
            {mode === 'upload' && (
              <div className="w-full h-full flex flex-col items-center justify-center p-4">
                {uploadedImage ? (
                  <img src={uploadedImage} alt="Uploaded math" onLoad={(e) => setImageDims({ w: e.target.naturalWidth, h: e.target.naturalHeight })} className="max-w-full max-h-[400px] object-contain rounded shadow-sm relative z-0" />
                ) : (
                  <label className="cursor-pointer flex flex-col items-center text-gray-500 p-8 hover:scale-105 transition-transform text-center">
                    <div className="w-20 h-20 bg-blue-100 rounded-full flex items-center justify-center mb-4 text-blue-600">
                      <Upload size={32} />
                    </div>
                    <span className="font-bold text-lg">Click or Drag Image Here</span>
                    <span className="text-sm mt-1 text-gray-400">Supports JPG, PNG</span>
                    <input type="file" className="hidden" accept="image/*" onChange={(e) => handleFileSelect(e.target.files[0])} />
                  </label>
                )}
              </div>
            )}

            {/* CAMERA MODE */}
            {mode === 'camera' && (
              <div className="w-full h-full flex flex-col items-center justify-center bg-black relative">
                {!uploadedImage ? (
                  <>
                    <video ref={videoRef} autoPlay playsInline className="w-full h-full object-cover" />
                    <button onClick={capturePhoto} className="absolute bottom-6 left-1/2 -translate-x-1/2 bg-white text-black px-8 py-3 rounded-full font-bold shadow-2xl hover:bg-gray-200 flex items-center gap-2">
                      <Camera size={20}/> Snap
                    </button>
                  </>
                ) : (
                  <>
                    <img src={uploadedImage} alt="Snapshot" onLoad={(e) => setImageDims({ w: e.target.naturalWidth, h: e.target.naturalHeight })} className="max-w-full max-h-[400px] object-contain relative z-0" />
                    <button onClick={startCamera} className="absolute top-4 right-4 bg-gray-900/70 text-white p-3 rounded-full hover:bg-red-500 transition-colors">
                      <X size={20}/>
                    </button>
                  </>
                )}
              </div>
            )}

            {/* Bounding Box Overlay */}
            {result?.symbols?.length > 0 && uploadedImage && mode !== 'draw' && (
              <div className="absolute inset-0 pointer-events-none flex items-center justify-center">
                <div className="relative" style={{ width: '100%', height: '100%' }}>
                  {result.symbols.map((s, idx) => (
                    <div
                      key={idx}
                      className="absolute border-2 border-green-500 bg-green-400/20 group pointer-events-auto hover:bg-green-400/40 cursor-help rounded-sm"
                      style={{ 
                        left: `${(s.box[0] / imageDims.w) * 100}%`, top: `${(s.box[1] / imageDims.h) * 100}%`, 
                        width: `${(s.box[2] / imageDims.w) * 100}%`, height: `${(s.box[3] / imageDims.h) * 100}%` 
                      }}
                    >
                      <div className="absolute bottom-full left-1/2 -translate-x-1/2 mb-2 hidden group-hover:block bg-gray-900 text-white text-sm px-3 py-1 rounded shadow-xl font-mono">
                        {s.symbol === 'letter_x' ? 'x' : s.symbol}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Action Buttons */}
          <div className="mt-4 flex gap-3">
            {mode === 'draw' && (
              <>
                <button onClick={handleUndo} disabled={history.length === 0} className="p-4 text-gray-500 bg-gray-100 hover:bg-gray-200 disabled:opacity-50 rounded-xl transition-colors" title="Undo (Ctrl+Z)">
                  <Undo size={24}/>
                </button>
                
                {/* NEW REDO BUTTON HERE */}
                <button onClick={handleRedo} disabled={redoStack.length === 0} className="p-4 text-gray-500 bg-gray-100 hover:bg-gray-200 disabled:opacity-50 rounded-xl transition-colors" title="Redo (Ctrl+Y)">
                  <Redo size={24}/>
                </button>

                <button onClick={() => clearCanvas(false)} disabled={history.length === 0} className="p-4 text-gray-500 bg-gray-100 hover:bg-red-100 hover:text-red-600 disabled:opacity-50 rounded-xl transition-colors" title="Clear">
                  <Trash2 size={24}/>
                </button>
              </>
            )}
            
            <button 
              onClick={handleDownload} 
              disabled={(mode === 'draw' && history.length === 0) || (mode !== 'draw' && !uploadedImage)}
              className="p-4 text-gray-500 bg-gray-100 hover:bg-gray-200 disabled:opacity-50 rounded-xl transition-colors hidden sm:block" 
              title="Download Image"
            >
              <Download size={24}/>
            </button>
            
            <button 
              onClick={handleSolve} 
              disabled={loading || ((mode === 'upload' || mode === 'camera') && !uploadedImage) || (mode === 'draw' && history.length === 0)}
              className="flex-1 flex items-center justify-center gap-2 bg-blue-600 hover:bg-blue-700 disabled:bg-blue-300 text-white font-bold py-4 px-6 rounded-xl transition-all shadow-md active:scale-95 text-lg"
            >
              {loading ? <Loader2 className="animate-spin" size={24} /> : <Play size={24} />}
              {loading ? 'Analyzing...' : 'Solve Equation'}
            </button>
          </div>
        </div>

        {/* BOTTOM BOX: Output Area */}
        <div className="bg-white rounded-2xl shadow border border-gray-200 p-6 flex flex-col min-h-[300px]">
          <h2 className="text-xl font-bold border-b pb-4 mb-4 text-gray-800 flex items-center justify-between">
            AI Analysis & Solution
          </h2>
          
          {loading && (
            <div className="flex-1 flex flex-col gap-4 animate-pulse">
              <div className="h-32 bg-gray-100 rounded-xl w-full"></div>
              <div className="h-6 bg-gray-100 rounded w-1/3 mt-4"></div>
              <div className="h-4 bg-gray-100 rounded w-full"></div>
            </div>
          )}

          {!result && !error && !loading && (
            <div className="flex-1 flex flex-col items-center justify-center text-gray-400 text-center py-12">
              <div className="w-16 h-16 bg-gray-50 rounded-full flex items-center justify-center mb-4 border border-gray-100">
                <Play size={24} className="text-gray-300" />
              </div>
              Submit an equation above to see the magic.
            </div>
          )}

          {error && !loading && (
            <div className="bg-red-50 text-red-700 p-4 rounded-xl border border-red-200 mb-4 font-medium">
              Error: {error}
            </div>
          )}

          {result && !loading && (
            <div className="flex-1 flex flex-col gap-6 animate-in fade-in duration-500">
              <div className="bg-gradient-to-b from-blue-50/50 to-white p-6 rounded-xl border border-blue-100 shadow-sm text-center relative group">
                <button onClick={() => handleCopy(result.recognized_expression, 'rec')} className="absolute top-4 right-4 p-2 text-gray-400 hover:text-blue-600 bg-white rounded-lg border shadow-sm">
                  {copiedId === 'rec' ? <Check size={16} className="text-green-500" /> : <Copy size={16} />}
                </button>
                <p className="text-xs text-gray-400 uppercase tracking-widest mb-3 font-bold">Recognized Input</p>
                <div className="text-gray-700 overflow-x-auto text-xl py-2"><BlockMath math={result.recognized_expression} /></div>
                
                <div className="h-px w-16 bg-blue-200 mx-auto my-5"></div>
                
                <button onClick={() => handleCopy(result.solution, 'sol')} className="absolute bottom-4 right-4 p-2 text-gray-400 hover:text-blue-600 bg-white rounded-lg border shadow-sm">
                  {copiedId === 'sol' ? <Check size={16} className="text-green-500" /> : <Copy size={16} />}
                </button>
                <p className="text-xs text-blue-500 uppercase tracking-widest mb-3 font-bold">Final Answer</p>
                <div className="text-4xl text-blue-700 overflow-x-auto font-bold drop-shadow-sm py-2 px-12"><BlockMath math={result.solution} /></div>
              </div>

              <div className="prose prose-blue max-w-none text-gray-700 bg-gray-50 p-6 rounded-xl border border-gray-100">
                <h3 className="text-lg font-bold text-gray-800 mb-4">Step-by-Step Breakdown</h3>
                <ReactMarkdown>{result.explanation}</ReactMarkdown>
              </div>
            </div>
          )}
        </div>

        {/* Feature: Session History */}
        {sessionHistory.length > 0 && (
          <div className="bg-white rounded-2xl shadow border border-gray-200 p-6">
            <h3 className="text-sm font-bold text-gray-400 uppercase tracking-wider mb-4 flex items-center gap-2">
              <Clock size={16}/> Recent Solves
            </h3>
            <div className="flex gap-4 overflow-x-auto pb-2">
              {sessionHistory.map((item) => (
                <button 
                  key={item.id} 
                  onClick={() => loadHistoryItem(item)}
                  className="shrink-0 w-32 h-24 rounded-lg overflow-hidden border-2 border-transparent hover:border-blue-500 hover:shadow-md transition-all relative group"
                >
                  <img src={item.image} alt="Previous solve" className="w-full h-full object-cover bg-gray-50" />
                  <div className="absolute inset-0 bg-black/50 flex items-center justify-center opacity-0 group-hover:opacity-100 transition-opacity">
                    <span className="text-white text-xs font-bold">View</span>
                  </div>
                </button>
              ))}
            </div>
          </div>
        )}
      </main>
    </div>
  );
}