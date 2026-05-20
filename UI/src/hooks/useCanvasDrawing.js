import { useCallback, useRef, useState } from 'react';

export function useCanvasDrawing(canvasRef) {
  const [isDrawing, setIsDrawing] = useState(false);
  const [strokeColor, setStrokeColor] = useState('#000000');
  const [strokeWidth, setStrokeWidth] = useState(4);
  const [history, setHistory] = useState([]);
  const [redoStack, setRedoStack] = useState([]);

  const getCoordinates = useCallback(
    (e) => {
      const canvas = canvasRef.current;
      const rect = canvas.getBoundingClientRect();
      const scaleX = canvas.width / rect.width;
      const scaleY = canvas.height / rect.height;

      let clientX;
      let clientY;
      if (e.touches?.length > 0) {
        clientX = e.touches[0].clientX;
        clientY = e.touches[0].clientY;
      } else {
        clientX = e.clientX;
        clientY = e.clientY;
      }

      return {
        offsetX: (clientX - rect.left) * scaleX,
        offsetY: (clientY - rect.top) * scaleY,
      };
    },
    [canvasRef],
  );

  const startDrawing = useCallback(
    (e) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      const currentState = ctx.getImageData(0, 0, canvas.width, canvas.height);
      setHistory((prev) => [...prev, currentState]);
      setRedoStack([]);

      const { offsetX, offsetY } = getCoordinates(e);
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = strokeWidth;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      ctx.moveTo(offsetX, offsetY);
      setIsDrawing(true);
    },
    [canvasRef, getCoordinates, strokeColor, strokeWidth],
  );

  const draw = useCallback(
    (e) => {
      if (!isDrawing) return;
      const { offsetX, offsetY } = getCoordinates(e);
      const ctx = canvasRef.current.getContext('2d');
      ctx.lineTo(offsetX, offsetY);
      ctx.stroke();
    },
    [canvasRef, getCoordinates, isDrawing],
  );

  const stopDrawing = useCallback(() => setIsDrawing(false), []);

  const clearCanvas = useCallback(
    (onClear) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      const currentState = ctx.getImageData(0, 0, canvas.width, canvas.height);
      setHistory((prev) => [...prev, currentState]);
      setRedoStack([]);
      ctx.fillStyle = 'white';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      onClear?.();
    },
    [canvasRef],
  );

  const initCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = 'white';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    setHistory([]);
    setRedoStack([]);
  }, [canvasRef]);

  const undo = useCallback(() => {
    if (history.length === 0) return;
    const ctx = canvasRef.current.getContext('2d');
    const currentState = ctx.getImageData(
      0,
      0,
      canvasRef.current.width,
      canvasRef.current.height,
    );
    setRedoStack((prev) => [...prev, currentState]);
    const previousState = history[history.length - 1];
    setHistory((prev) => prev.slice(0, -1));
    ctx.putImageData(previousState, 0, 0);
  }, [canvasRef, history]);

  const redo = useCallback(() => {
    if (redoStack.length === 0) return;
    const ctx = canvasRef.current.getContext('2d');
    const currentState = ctx.getImageData(
      0,
      0,
      canvasRef.current.width,
      canvasRef.current.height,
    );
    setHistory((prev) => [...prev, currentState]);
    const nextState = redoStack[redoStack.length - 1];
    setRedoStack((prev) => prev.slice(0, -1));
    ctx.putImageData(nextState, 0, 0);
  }, [canvasRef, redoStack]);

  return {
    strokeColor,
    setStrokeColor,
    strokeWidth,
    setStrokeWidth,
    history,
    redoStack,
    startDrawing,
    draw,
    stopDrawing,
    clearCanvas,
    initCanvas,
    undo,
    redo,
  };
}
