import { useCallback, useEffect, useRef, useState } from 'react';
export function useCamera() {
  const videoRef = useRef(null);
  const captureCanvasRef = useRef(null);
  const streamRef = useRef(null);
  const [stream, setStream] = useState(null);
  const [error, setError] = useState(null);
  const [starting, setStarting] = useState(false);

  const stopCamera = useCallback(() => {
    const current = streamRef.current;
    if (current) {
      current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    setStream(null);
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, []);

  const startCamera = useCallback(async () => {
    setError(null);
    setStarting(true);
    try {
      stopCamera();
      const media = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: 'environment' },
          width: { ideal: 1920 },
          height: { ideal: 1080 },
        },
        audio: false,
      });
      streamRef.current = media;
      setStream(media);
      if (videoRef.current) {
        videoRef.current.srcObject = media;
        await videoRef.current.play().catch(() => {});
      }
    } catch (err) {
      setError('Camera access denied or unavailable. Check permissions and try again.');
      console.error('startCamera failed', err);
    } finally {
      setStarting(false);
    }
  }, [stopCamera]);

  const capturePhoto = useCallback(() => {
    const video = videoRef.current;
    if (!video || !video.videoWidth) return null;

    const vw = video.videoWidth;
    const vh = video.videoHeight;
    if (!captureCanvasRef.current) {
      captureCanvasRef.current = document.createElement('canvas');
    }
    const snapCanvas = captureCanvasRef.current;
    snapCanvas.width = vw;
    snapCanvas.height = vh;
    const ctx = snapCanvas.getContext('2d');
    ctx.drawImage(video, 0, 0, vw, vh);

    // Downscale very large captures for consistent pipeline input
    const maxEdge = 1920;
    let outW = vw;
    let outH = vh;
    if (Math.max(vw, vh) > maxEdge) {
      const scale = maxEdge / Math.max(vw, vh);
      outW = Math.round(vw * scale);
      outH = Math.round(vh * scale);
    }

    const outCanvas = document.createElement('canvas');
    outCanvas.width = outW;
    outCanvas.height = outH;
    outCanvas.getContext('2d').drawImage(snapCanvas, 0, 0, outW, outH);

    stopCamera();
    return outCanvas.toDataURL('image/jpeg', 0.92);
  }, [stopCamera]);

  useEffect(() => {
    if (videoRef.current && stream) {
      videoRef.current.srcObject = stream;
      videoRef.current.play().catch(() => {});
    }
  }, [stream]);

  useEffect(() => () => stopCamera(), [stopCamera]);

  return {
    videoRef,
    stream,
    error,
    starting,
    startCamera,
    stopCamera,
    capturePhoto,
  };
}
