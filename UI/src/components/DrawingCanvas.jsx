import { CANVAS_HEIGHT, CANVAS_WIDTH } from '../constants/canvas';

/**
 * Fixed 500×300 drawing surface. Internal pixels match display size (no CSS stretch).
 */
export default function DrawingCanvas({
  canvasRef,
  overlay = null,
  onMouseDown,
  onMouseMove,
  onMouseUp,
  onMouseLeave,
  onTouchStart,
  onTouchMove,
  onTouchEnd,
}) {
  return (
    <div
      className="relative shrink-0 mx-auto bg-white border border-gray-200 rounded shadow-sm overflow-hidden"
      style={{ width: CANVAS_WIDTH, height: CANVAS_HEIGHT }}
    >
      <canvas
        ref={canvasRef}
        width={CANVAS_WIDTH}
        height={CANVAS_HEIGHT}
        className="block w-full h-full cursor-crosshair touch-none"
        onMouseDown={onMouseDown}
        onMouseMove={onMouseMove}
        onMouseUp={onMouseUp}
        onMouseLeave={onMouseLeave}
        onTouchStart={onTouchStart}
        onTouchMove={onTouchMove}
        onTouchEnd={onTouchEnd}
      />
      {overlay}
    </div>
  );
}
