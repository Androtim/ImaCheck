import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera,
  Check,
  Circle,
  Crop,
  FlipHorizontal2,
  Lasso,
  RotateCcw,
  Scan,
  Sparkles,
} from 'lucide-react';
import { detectScreenRectangle, type DetectedRect } from '../lib/forensics';

type CropMode = 'quad' | 'circle' | 'lasso';

interface Point {
  x: number; // normalized 0..1 relative to image frame
  y: number; // normalized 0..1 relative to image frame
}

interface CameraScannerProps {
  onCaptureAnalyzed: (bytes: Uint8Array, fileName: string, hintPhotoOfScreen: boolean) => void;
}

const DEFAULT_QUAD: [Point, Point, Point, Point] = [
  { x: 0.14, y: 0.14 },
  { x: 0.86, y: 0.14 },
  { x: 0.86, y: 0.86 },
  { x: 0.14, y: 0.86 },
];

function clamp(n: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, n));
}

export const CameraScanner: React.FC<CameraScannerProps> = ({ onCaptureAnalyzed }) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const detectCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const smoothRectRef = useRef<DetectedRect | null>(null);

  const [facingMode, setFacingMode] = useState<'environment' | 'user'>('environment');
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [cameraActive, setCameraActive] = useState(false);
  const [detectedRect, setDetectedRect] = useState<DetectedRect | null>(null);

  // Frozen capture + interactive crop state
  const [frozenImage, setFrozenImage] = useState<{
    canvas: HTMLCanvasElement;
    width: number;
    height: number;
    autoDetected: boolean;
  } | null>(null);
  const [cropMode, setCropMode] = useState<CropMode>('quad');
  const [quad, setQuad] = useState<[Point, Point, Point, Point]>(DEFAULT_QUAD);
  const [circle, setCircle] = useState<{ cx: number; cy: number; r: number }>({
    cx: 0.5,
    cy: 0.5,
    r: 0.3,
  });
  const [lassoPoints, setLassoPoints] = useState<Point[]>([]);
  const [activeDrag, setActiveDrag] = useState<
    | null
    | { type: 'quad-corner'; index: number }
    | { type: 'quad-move'; start: Point; orig: [Point, Point, Point, Point] }
    | { type: 'circle-move'; offsetX: number; offsetY: number }
    | { type: 'circle-resize' }
    | { type: 'lasso-draw' }
  >(null);

  const cropCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) track.stop();
      streamRef.current = null;
    }
    setCameraActive(false);
  }, []);

  const startCamera = useCallback(async () => {
    stopCamera();
    setCameraError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError('Camera access is not supported in this browser context (HTTPS or localhost required).');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: facingMode },
          width: { ideal: 1920 },
          height: { ideal: 1080 },
        },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setCameraActive(true);
    } catch (err: unknown) {
      setCameraError(
        err instanceof Error
          ? `Camera permission or hardware error: ${err.message}`
          : 'Unable to access camera.',
      );
    }
  }, [facingMode, stopCamera]);

  useEffect(() => {
    if (!frozenImage) {
      void startCamera();
    }
    return () => {
      stopCamera();
    };
  }, [facingMode, frozenImage, startCamera, stopCamera]);

  // Real-time Sobel edge bounding-box detection loop on live camera stream
  useEffect(() => {
    if (!cameraActive || frozenImage) return;
    const detectCanvas = detectCanvasRef.current ?? document.createElement('canvas');
    detectCanvasRef.current = detectCanvas;
    detectCanvas.width = 160;
    detectCanvas.height = 120;
    const dCtx = detectCanvas.getContext('2d', { willReadFrequently: true });

    let rafId = 0;
    let lastDetectTs = 0;

    const tick = (ts: number) => {
      const video = videoRef.current;
      const overlay = overlayCanvasRef.current;
      if (video && overlay && video.readyState >= 2 && dCtx) {
        const vw = video.videoWidth || 640;
        const vh = video.videoHeight || 480;
        if (overlay.width !== vw || overlay.height !== vh) {
          overlay.width = vw;
          overlay.height = vh;
        }

        if (ts - lastDetectTs > 170) {
          lastDetectTs = ts;
          dCtx.drawImage(video, 0, 0, 160, 120);
          const frame = dCtx.getImageData(0, 0, 160, 120);
          const rawRect = detectScreenRectangle(frame.data, 160, 120);
          if (rawRect) {
            const prev = smoothRectRef.current;
            const alpha = 0.32;
            const smoothed: DetectedRect = prev
              ? {
                  x: prev.x + (rawRect.x - prev.x) * alpha,
                  y: prev.y + (rawRect.y - prev.y) * alpha,
                  w: prev.w + (rawRect.w - prev.w) * alpha,
                  h: prev.h + (rawRect.h - prev.h) * alpha,
                  confidence: prev.confidence + (rawRect.confidence - prev.confidence) * alpha,
                }
              : rawRect;
            smoothRectRef.current = smoothed;
            setDetectedRect(smoothed);
          } else if (smoothRectRef.current) {
            smoothRectRef.current = {
              ...smoothRectRef.current,
              confidence: smoothRectRef.current.confidence * 0.72,
            };
            if (smoothRectRef.current.confidence < 0.14) {
              smoothRectRef.current = null;
              setDetectedRect(null);
            }
          }
        }

        const oCtx = overlay.getContext('2d');
        if (oCtx) {
          oCtx.clearRect(0, 0, overlay.width, overlay.height);
          const rect = smoothRectRef.current;
          if (rect) {
            const rx = rect.x * overlay.width;
            const ry = rect.y * overlay.height;
            const rw = rect.w * overlay.width;
            const rh = rect.h * overlay.height;

            // Subtle dim outside detected frame
            oCtx.fillStyle = 'rgba(4, 10, 18, 0.28)';
            oCtx.fillRect(0, 0, overlay.width, ry);
            oCtx.fillRect(0, ry + rh, overlay.width, overlay.height - (ry + rh));
            oCtx.fillRect(0, ry, rx, rh);
            oCtx.fillRect(rx + rw, ry, overlay.width - (rx + rw), rh);

            // Crisp forensic cyan brackets
            oCtx.strokeStyle = '#22d3ee';
            oCtx.lineWidth = Math.max(2, overlay.width * 0.004);
            oCtx.strokeRect(rx, ry, rw, rh);

            const cornerLen = Math.min(rw, rh) * 0.16;
            oCtx.lineWidth = Math.max(4, overlay.width * 0.0075);
            oCtx.lineCap = 'round';
            const drawCorner = (cx: number, cy: number, dx: number, dy: number) => {
              oCtx.beginPath();
              oCtx.moveTo(cx + dx * cornerLen, cy);
              oCtx.lineTo(cx, cy);
              oCtx.lineTo(cx, cy + dy * cornerLen);
              oCtx.stroke();
            };
            drawCorner(rx, ry, 1, 1);
            drawCorner(rx + rw, ry, -1, 1);
            drawCorner(rx + rw, ry + rh, -1, -1);
            drawCorner(rx, ry + rh, 1, -1);
          }
        }
      }
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [cameraActive, frozenImage]);

  const handleSnapFrame = () => {
    const video = videoRef.current;
    if (!video || video.readyState < 2) return;
    const vw = video.videoWidth || 1280;
    const vh = video.videoHeight || 720;
    const snap = document.createElement('canvas');
    snap.width = vw;
    snap.height = vh;
    const ctx = snap.getContext('2d');
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, vw, vh);

    const rect = smoothRectRef.current;
    if (rect && rect.confidence >= 0.2) {
      setQuad([
        { x: rect.x, y: rect.y },
        { x: rect.x + rect.w, y: rect.y },
        { x: rect.x + rect.w, y: rect.y + rect.h },
        { x: rect.x, y: rect.y + rect.h },
      ]);
      setCircle({
        cx: rect.x + rect.w / 2,
        cy: rect.y + rect.h / 2,
        r: Math.min(rect.w, rect.h) / 2,
      });
    } else {
      setQuad(DEFAULT_QUAD);
      setCircle({ cx: 0.5, cy: 0.5, r: 0.3 });
    }
    setLassoPoints([]);
    setFrozenImage({
      canvas: snap,
      width: vw,
      height: vh,
      autoDetected: Boolean(rect && rect.confidence >= 0.2),
    });
    stopCamera();
  };

  // Draw frozen image + active selection handles
  useEffect(() => {
    if (!frozenImage || !cropCanvasRef.current) return;
    const canvas = cropCanvasRef.current;
    canvas.width = frozenImage.width;
    canvas.height = frozenImage.height;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.drawImage(frozenImage.canvas, 0, 0, W, H);

    // Dim mask outside selection
    ctx.save();
    ctx.fillStyle = 'rgba(5, 8, 15, 0.52)';
    ctx.fillRect(0, 0, W, H);

    ctx.globalCompositeOperation = 'destination-out';
    ctx.beginPath();
    if (cropMode === 'quad') {
      ctx.moveTo(quad[0].x * W, quad[0].y * H);
      ctx.lineTo(quad[1].x * W, quad[1].y * H);
      ctx.lineTo(quad[2].x * W, quad[2].y * H);
      ctx.lineTo(quad[3].x * W, quad[3].y * H);
      ctx.closePath();
    } else if (cropMode === 'circle') {
      const rPx = circle.r * Math.min(W, H);
      ctx.arc(circle.cx * W, circle.cy * H, rPx, 0, Math.PI * 2);
    } else if (cropMode === 'lasso' && lassoPoints.length >= 3) {
      ctx.moveTo(lassoPoints[0]!.x * W, lassoPoints[0]!.y * H);
      for (let i = 1; i < lassoPoints.length; i++) {
        ctx.lineTo(lassoPoints[i]!.x * W, lassoPoints[i]!.y * H);
      }
      ctx.closePath();
    }
    ctx.fill();
    ctx.restore();

    // Redraw bright image underneath punched mask
    ctx.save();
    ctx.globalCompositeOperation = 'destination-over';
    ctx.drawImage(frozenImage.canvas, 0, 0, W, H);
    ctx.restore();

    // Draw crisp border & interactive handles
    ctx.save();
    ctx.strokeStyle = '#22d3ee';
    ctx.lineWidth = Math.max(2.5, W * 0.004);
    const handleR = Math.max(10, Math.min(W, H) * 0.022);

    if (cropMode === 'quad') {
      ctx.beginPath();
      ctx.moveTo(quad[0].x * W, quad[0].y * H);
      ctx.lineTo(quad[1].x * W, quad[1].y * H);
      ctx.lineTo(quad[2].x * W, quad[2].y * H);
      ctx.lineTo(quad[3].x * W, quad[3].y * H);
      ctx.closePath();
      ctx.stroke();

      for (const pt of quad) {
        ctx.beginPath();
        ctx.arc(pt.x * W, pt.y * H, handleR, 0, Math.PI * 2);
        ctx.fillStyle = '#090d14';
        ctx.fill();
        ctx.lineWidth = Math.max(3, W * 0.0045);
        ctx.strokeStyle = '#22d3ee';
        ctx.stroke();
      }
    } else if (cropMode === 'circle') {
      const rPx = circle.r * Math.min(W, H);
      ctx.beginPath();
      ctx.arc(circle.cx * W, circle.cy * H, rPx, 0, Math.PI * 2);
      ctx.stroke();

      // Center handle + radius edge handle
      const edgeX = circle.cx * W + rPx;
      const edgeY = circle.cy * H;
      for (const [hx, hy] of [
        [circle.cx * W, circle.cy * H],
        [edgeX, edgeY],
      ]) {
        ctx.beginPath();
        ctx.arc(hx, hy, handleR, 0, Math.PI * 2);
        ctx.fillStyle = '#090d14';
        ctx.fill();
        ctx.strokeStyle = '#22d3ee';
        ctx.stroke();
      }
    } else if (cropMode === 'lasso' && lassoPoints.length >= 2) {
      ctx.beginPath();
      ctx.moveTo(lassoPoints[0]!.x * W, lassoPoints[0]!.y * H);
      for (let i = 1; i < lassoPoints.length; i++) {
        ctx.lineTo(lassoPoints[i]!.x * W, lassoPoints[i]!.y * H);
      }
      if (lassoPoints.length >= 3) ctx.closePath();
      ctx.stroke();
    }
    ctx.restore();
  }, [circle, cropMode, frozenImage, lassoPoints, quad]);

  const pointerToNormalized = (e: React.PointerEvent<HTMLCanvasElement>): Point => {
    const canvas = cropCanvasRef.current;
    if (!canvas) return { x: 0.5, y: 0.5 };
    const rect = canvas.getBoundingClientRect();
    // Account for object-fit: contain letterboxing
    const imgRatio = canvas.width / canvas.height;
    const boxRatio = rect.width / rect.height;
    let drawW = rect.width;
    let drawH = rect.height;
    let offX = 0;
    let offY = 0;
    if (boxRatio > imgRatio) {
      drawW = rect.height * imgRatio;
      offX = (rect.width - drawW) / 2;
    } else {
      drawH = rect.width / imgRatio;
      offY = (rect.height - drawH) / 2;
    }
    return {
      x: clamp((e.clientX - rect.left - offX) / drawW, 0.01, 0.99),
      y: clamp((e.clientY - rect.top - offY) / drawH, 0.01, 0.99),
    };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!frozenImage) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    const pt = pointerToNormalized(e);

    if (cropMode === 'quad') {
      const hitIdx = quad.findIndex(
        (c) => Math.hypot(c.x - pt.x, c.y - pt.y) < 0.065,
      );
      if (hitIdx !== -1) {
        setActiveDrag({ type: 'quad-corner', index: hitIdx });
      } else {
        setActiveDrag({
          type: 'quad-move',
          start: pt,
          orig: [
            { ...quad[0] },
            { ...quad[1] },
            { ...quad[2] },
            { ...quad[3] },
          ],
        });
      }
    } else if (cropMode === 'circle') {
      const aspect = frozenImage.width / frozenImage.height;
      const rx = circle.r * (aspect > 1 ? 1 / aspect : 1);
      const distEdge = Math.hypot(pt.x - (circle.cx + rx), pt.y - circle.cy);
      if (distEdge < 0.08) {
        setActiveDrag({ type: 'circle-resize' });
      } else {
        setActiveDrag({
          type: 'circle-move',
          offsetX: pt.x - circle.cx,
          offsetY: pt.y - circle.cy,
        });
      }
    } else {
      setLassoPoints([pt]);
      setActiveDrag({ type: 'lasso-draw' });
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!activeDrag || !frozenImage) return;
    const pt = pointerToNormalized(e);

    if (activeDrag.type === 'quad-corner') {
      setQuad((prev) => {
        const next: [Point, Point, Point, Point] = [
          { ...prev[0] },
          { ...prev[1] },
          { ...prev[2] },
          { ...prev[3] },
        ];
        next[activeDrag.index] = pt;
        return next;
      });
    } else if (activeDrag.type === 'quad-move') {
      const dx = pt.x - activeDrag.start.x;
      const dy = pt.y - activeDrag.start.y;
      setQuad([
        { x: clamp(activeDrag.orig[0].x + dx, 0.01, 0.99), y: clamp(activeDrag.orig[0].y + dy, 0.01, 0.99) },
        { x: clamp(activeDrag.orig[1].x + dx, 0.01, 0.99), y: clamp(activeDrag.orig[1].y + dy, 0.01, 0.99) },
        { x: clamp(activeDrag.orig[2].x + dx, 0.01, 0.99), y: clamp(activeDrag.orig[2].y + dy, 0.01, 0.99) },
        { x: clamp(activeDrag.orig[3].x + dx, 0.01, 0.99), y: clamp(activeDrag.orig[3].y + dy, 0.01, 0.99) },
      ]);
    } else if (activeDrag.type === 'circle-move') {
      setCircle((prev) => ({
        ...prev,
        cx: clamp(pt.x - activeDrag.offsetX, 0.08, 0.92),
        cy: clamp(pt.y - activeDrag.offsetY, 0.08, 0.92),
      }));
    } else if (activeDrag.type === 'circle-resize') {
      const dist = Math.hypot(
        (pt.x - circle.cx) * frozenImage.width,
        (pt.y - circle.cy) * frozenImage.height,
      );
      const rNorm = clamp(dist / Math.min(frozenImage.width, frozenImage.height), 0.08, 0.48);
      setCircle((prev) => ({ ...prev, r: rNorm }));
    } else if (activeDrag.type === 'lasso-draw') {
      setLassoPoints((prev) => {
        const last = prev[prev.length - 1];
        if (!last || Math.hypot(last.x - pt.x, last.y - pt.y) > 0.012) {
          return [...prev, pt];
        }
        return prev;
      });
    }
  };

  const handlePointerUp = () => {
    setActiveDrag(null);
  };

  const handleAnalyzeCropped = async () => {
    if (!frozenImage) return;
    const W = frozenImage.width;
    const H = frozenImage.height;

    let minX = 0;
    let minY = 0;
    let maxX = W;
    let maxY = H;

    if (cropMode === 'quad') {
      minX = Math.max(0, Math.floor(Math.min(...quad.map((p) => p.x)) * W));
      maxX = Math.min(W, Math.ceil(Math.max(...quad.map((p) => p.x)) * W));
      minY = Math.max(0, Math.floor(Math.min(...quad.map((p) => p.y)) * H));
      maxY = Math.min(H, Math.ceil(Math.max(...quad.map((p) => p.y)) * H));
    } else if (cropMode === 'circle') {
      const rPx = circle.r * Math.min(W, H);
      minX = Math.max(0, Math.floor(circle.cx * W - rPx));
      maxX = Math.min(W, Math.ceil(circle.cx * W + rPx));
      minY = Math.max(0, Math.floor(circle.cy * H - rPx));
      maxY = Math.min(H, Math.ceil(circle.cy * H + rPx));
    } else if (cropMode === 'lasso' && lassoPoints.length >= 3) {
      minX = Math.max(0, Math.floor(Math.min(...lassoPoints.map((p) => p.x)) * W));
      maxX = Math.min(W, Math.ceil(Math.max(...lassoPoints.map((p) => p.x)) * W));
      minY = Math.max(0, Math.floor(Math.min(...lassoPoints.map((p) => p.y)) * H));
      maxY = Math.min(H, Math.ceil(Math.max(...lassoPoints.map((p) => p.y)) * H));
    }

    const outW = Math.max(48, maxX - minX);
    const outH = Math.max(48, maxY - minY);
    const out = document.createElement('canvas');
    out.width = outW;
    out.height = outH;
    const ctx = out.getContext('2d');
    if (!ctx) return;

    ctx.save();
    if (cropMode === 'quad') {
      ctx.beginPath();
      ctx.moveTo(quad[0].x * W - minX, quad[0].y * H - minY);
      ctx.lineTo(quad[1].x * W - minX, quad[1].y * H - minY);
      ctx.lineTo(quad[2].x * W - minX, quad[2].y * H - minY);
      ctx.lineTo(quad[3].x * W - minX, quad[3].y * H - minY);
      ctx.closePath();
      ctx.clip();
    } else if (cropMode === 'circle') {
      ctx.beginPath();
      ctx.arc(
        circle.cx * W - minX,
        circle.cy * H - minY,
        circle.r * Math.min(W, H),
        0,
        Math.PI * 2,
      );
      ctx.clip();
    } else if (cropMode === 'lasso' && lassoPoints.length >= 3) {
      ctx.beginPath();
      ctx.moveTo(lassoPoints[0]!.x * W - minX, lassoPoints[0]!.y * H - minY);
      for (let i = 1; i < lassoPoints.length; i++) {
        ctx.lineTo(lassoPoints[i]!.x * W - minX, lassoPoints[i]!.y * H - minY);
      }
      ctx.closePath();
      ctx.clip();
    }
    ctx.drawImage(frozenImage.canvas, minX, minY, outW, outH, 0, 0, outW, outH);
    ctx.restore();

    const blob = await new Promise<Blob | null>((resolve) =>
      out.toBlob(resolve, 'image/jpeg', 0.92),
    );
    if (!blob) return;
    const bytes = new Uint8Array(await blob.arrayBuffer());
    onCaptureAnalyzed(
      bytes,
      `camera-capture-${new Date().toISOString().slice(11, 19).replace(/:/g, '')}.jpg`,
      frozenImage.autoDetected,
    );
  };

  return (
    <div style={{ display: 'grid', gap: '0.9rem' }}>
      <div className="camera-viewport">
        {!frozenImage ? (
          <>
            <video ref={videoRef} playsInline muted autoPlay />
            <canvas ref={overlayCanvasRef} />
            <div className="camera-hud">
              <span className="hud-chip">
                <Scan size={14} style={{ color: '#22d3ee' }} />
                {detectedRect && detectedRect.confidence >= 0.2
                  ? `Screen / Frame locked (${Math.round(detectedRect.confidence * 100)}%)`
                  : 'Point at a photo or screen'}
              </span>
              <button
                type="button"
                className="hud-chip"
                onClick={() =>
                  setFacingMode((prev) => (prev === 'environment' ? 'user' : 'environment'))
                }
                style={{ cursor: 'pointer' }}
                title="Switch camera"
              >
                <FlipHorizontal2 size={14} /> Flip
              </button>
            </div>
            {cameraError && (
              <div
                style={{
                  position: 'absolute',
                  inset: 0,
                  display: 'grid',
                  placeItems: 'center',
                  padding: '1.5rem',
                  textAlign: 'center',
                  background: 'rgba(9, 13, 20, 0.9)',
                  color: '#f1f5f9',
                }}
              >
                <div style={{ maxWidth: '34ch', display: 'grid', gap: '0.75rem' }}>
                  <p style={{ margin: 0, fontWeight: 650 }}>{cameraError}</p>
                  <button
                    type="button"
                    className="btn btn-primary"
                    onClick={() => void startCamera()}
                  >
                    Retry Camera
                  </button>
                </div>
              </div>
            )}
          </>
        ) : (
          <>
            <canvas
              ref={cropCanvasRef}
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={handlePointerUp}
              onPointerCancel={handlePointerUp}
              style={{ cursor: cropMode === 'lasso' ? 'crosshair' : 'grab' }}
            />
            <div className="camera-hud">
              <span className="hud-chip">
                <Sparkles size={14} style={{ color: '#22d3ee' }} />
                {cropMode === 'quad'
                  ? 'Drag the 4 corners to isolate the picture'
                  : cropMode === 'circle'
                    ? 'Drag center or edge handle to resize circle'
                    : 'Draw freely around the subject'}
              </span>
            </div>
          </>
        )}
      </div>

      {!frozenImage ? (
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: '0.75rem',
          }}
        >
          <span style={{ fontSize: '0.83rem', color: 'var(--text-muted)' }}>
            Live Sobel edge detection auto-highlights screens & printed frames on-device.
          </span>
          <button
            type="button"
            className="btn btn-primary"
            disabled={!cameraActive}
            onClick={handleSnapFrame}
          >
            <Camera size={16} /> Freeze & Select Region
          </button>
        </div>
      ) : (
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: '0.75rem',
          }}
        >
          <div className="mode-switch" role="group" aria-label="Selection tool">
            <button
              type="button"
              aria-pressed={cropMode === 'quad'}
              onClick={() => setCropMode('quad')}
            >
              <Crop size={14} /> 4-Corner
            </button>
            <button
              type="button"
              aria-pressed={cropMode === 'circle'}
              onClick={() => setCropMode('circle')}
            >
              <Circle size={14} /> Circle
            </button>
            <button
              type="button"
              aria-pressed={cropMode === 'lasso'}
              onClick={() => {
                setCropMode('lasso');
                setLassoPoints([]);
              }}
            >
              <Lasso size={14} /> Lasso
            </button>
          </div>

          <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
            <button
              type="button"
              className="btn"
              onClick={() => {
                setFrozenImage(null);
                setLassoPoints([]);
              }}
            >
              <RotateCcw size={15} /> Retake
            </button>
            <button
              type="button"
              className="btn btn-primary"
              disabled={cropMode === 'lasso' && lassoPoints.length < 3}
              onClick={() => void handleAnalyzeCropped()}
            >
              <Check size={15} /> Crop & Analyze
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
