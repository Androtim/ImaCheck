import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Check,
  Circle,
  Crop,
  FlipHorizontal2,
  Lasso,
  RotateCcw,
  Scan,
  X,
} from 'lucide-react';
import { detectScreenRectangle, type DetectedRect } from '../lib/forensics';

type CropMode = 'quad' | 'circle' | 'lasso';

interface Point {
  x: number;
  y: number;
}

interface CameraScannerProps {
  onCaptureAnalyzed: (bytes: Uint8Array, fileName: string, hintPhotoOfScreen: boolean) => void;
  onCancel?: () => void;
}

const DEFAULT_QUAD: [Point, Point, Point, Point] = [
  { x: 0.14, y: 0.16 },
  { x: 0.86, y: 0.16 },
  { x: 0.86, y: 0.82 },
  { x: 0.14, y: 0.82 },
];

function clamp(n: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, n));
}

export const CameraScanner: React.FC<CameraScannerProps> = ({
  onCaptureAnalyzed,
  onCancel,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const detectCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const smoothRectRef = useRef<DetectedRect | null>(null);
  const cropCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const loupeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);

  const [facingMode, setFacingMode] = useState<'environment' | 'user'>('environment');
  const [autoFrameOn, setAutoFrameOn] = useState(true);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [cameraActive, setCameraActive] = useState(false);
  const [detectedRect, setDetectedRect] = useState<DetectedRect | null>(null);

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
    r: 0.28,
  });
  const [lassoPoints, setLassoPoints] = useState<Point[]>([]);
  const [loupePos, setLoupePos] = useState<{
    clientRelX: number;
    clientRelY: number;
    imgNormX: number;
    imgNormY: number;
  } | null>(null);

  const [activeDrag, setActiveDrag] = useState<
    | null
    | { type: 'quad-corner'; index: number }
    | { type: 'quad-move'; start: Point; orig: [Point, Point, Point, Point] }
    | { type: 'circle-move'; offsetX: number; offsetY: number }
    | { type: 'circle-resize' }
    | { type: 'lasso-draw' }
  >(null);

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
      setCameraError(
        'Camera capture requires a secure browser context (HTTPS or localhost) with camera hardware.',
      );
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
          ? `Camera unavailable: ${err.message}`
          : 'Camera permission was denied or no camera device was found.',
      );
    }
  }, [facingMode, stopCamera]);

  useEffect(() => {
    if (!frozenImage) void startCamera();
    return () => stopCamera();
  }, [facingMode, frozenImage, startCamera, stopCamera]);

  // Real-time Sobel edge bounding-box detector with crisp monochrome optical brackets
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

        if (autoFrameOn && ts - lastDetectTs > 170) {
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
        } else if (!autoFrameOn) {
          smoothRectRef.current = null;
        }

        const oCtx = overlay.getContext('2d');
        if (oCtx) {
          oCtx.clearRect(0, 0, overlay.width, overlay.height);
          const rect = autoFrameOn ? smoothRectRef.current : null;
          if (rect) {
            const rx = rect.x * overlay.width;
            const ry = rect.y * overlay.height;
            const rw = rect.w * overlay.width;
            const rh = rect.h * overlay.height;

            oCtx.fillStyle = 'rgba(11, 11, 10, 0.32)';
            oCtx.fillRect(0, 0, overlay.width, ry);
            oCtx.fillRect(0, ry + rh, overlay.width, overlay.height - (ry + rh));
            oCtx.fillRect(0, ry, rx, rh);
            oCtx.fillRect(rx + rw, ry, overlay.width - (rx + rw), rh);

            // Crisp optical hairline + white corner brackets with dark halo
            oCtx.strokeStyle = 'rgba(242, 240, 234, 0.5)';
            oCtx.lineWidth = Math.max(1.5, overlay.width * 0.002);
            oCtx.strokeRect(rx, ry, rw, rh);

            const cornerLen = Math.min(rw, rh) * 0.15;
            const drawCorner = (cx: number, cy: number, dx: number, dy: number) => {
              oCtx.beginPath();
              oCtx.moveTo(cx + dx * cornerLen, cy);
              oCtx.lineTo(cx, cy);
              oCtx.lineTo(cx, cy + dy * cornerLen);
              oCtx.strokeStyle = '#111110';
              oCtx.lineWidth = Math.max(5, overlay.width * 0.009);
              oCtx.stroke();
              oCtx.strokeStyle = '#F2F0EA';
              oCtx.lineWidth = Math.max(2.5, overlay.width * 0.0045);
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
  }, [autoFrameOn, cameraActive, frozenImage]);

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

    const rect = autoFrameOn ? smoothRectRef.current : null;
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
      setCircle({ cx: 0.5, cy: 0.5, r: 0.28 });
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

  // Draw frozen image + monochrome optical crop handles (white stroke + dark outer halo)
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

    ctx.save();
    ctx.fillStyle = 'rgba(11, 11, 10, 0.58)';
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

    ctx.save();
    ctx.globalCompositeOperation = 'destination-over';
    ctx.drawImage(frozenImage.canvas, 0, 0, W, H);
    ctx.restore();

    const drawHandle = (hx: number, hy: number) => {
      const r = Math.max(11, Math.min(W, H) * 0.02);
      ctx.beginPath();
      ctx.arc(hx, hy, r + 1.5, 0, Math.PI * 2);
      ctx.strokeStyle = '#111110';
      ctx.lineWidth = Math.max(3, W * 0.005);
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(hx, hy, r, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(17, 17, 16, 0.45)';
      ctx.fill();
      ctx.strokeStyle = '#F2F0EA';
      ctx.lineWidth = Math.max(2, W * 0.003);
      ctx.stroke();

      // Inner crosshair
      const tick = r * 0.45;
      ctx.beginPath();
      ctx.moveTo(hx - tick, hy);
      ctx.lineTo(hx + tick, hy);
      ctx.moveTo(hx, hy - tick);
      ctx.lineTo(hx, hy + tick);
      ctx.strokeStyle = '#F2F0EA';
      ctx.lineWidth = Math.max(1.5, W * 0.002);
      ctx.stroke();
    };

    ctx.save();
    if (cropMode === 'quad') {
      ctx.beginPath();
      ctx.moveTo(quad[0].x * W, quad[0].y * H);
      ctx.lineTo(quad[1].x * W, quad[1].y * H);
      ctx.lineTo(quad[2].x * W, quad[2].y * H);
      ctx.lineTo(quad[3].x * W, quad[3].y * H);
      ctx.closePath();
      ctx.strokeStyle = '#111110';
      ctx.lineWidth = Math.max(4, W * 0.0055);
      ctx.stroke();
      ctx.strokeStyle = '#F2F0EA';
      ctx.lineWidth = Math.max(2, W * 0.003);
      ctx.stroke();
      for (const pt of quad) drawHandle(pt.x * W, pt.y * H);
    } else if (cropMode === 'circle') {
      const rPx = circle.r * Math.min(W, H);
      ctx.beginPath();
      ctx.arc(circle.cx * W, circle.cy * H, rPx, 0, Math.PI * 2);
      ctx.strokeStyle = '#111110';
      ctx.lineWidth = Math.max(4, W * 0.0055);
      ctx.stroke();
      ctx.strokeStyle = '#F2F0EA';
      ctx.lineWidth = Math.max(2, W * 0.003);
      ctx.stroke();
      drawHandle(circle.cx * W, circle.cy * H);
      drawHandle(circle.cx * W + rPx, circle.cy * H);
    } else if (cropMode === 'lasso' && lassoPoints.length >= 2) {
      ctx.beginPath();
      ctx.moveTo(lassoPoints[0]!.x * W, lassoPoints[0]!.y * H);
      for (let i = 1; i < lassoPoints.length; i++) {
        ctx.lineTo(lassoPoints[i]!.x * W, lassoPoints[i]!.y * H);
      }
      if (lassoPoints.length >= 3) ctx.closePath();
      ctx.strokeStyle = '#111110';
      ctx.lineWidth = Math.max(4, W * 0.0055);
      ctx.stroke();
      ctx.strokeStyle = '#F2F0EA';
      ctx.lineWidth = Math.max(2, W * 0.003);
      ctx.stroke();
    }
    ctx.restore();
  }, [circle, cropMode, frozenImage, lassoPoints, quad]);

  // Draw 2x Touch Magnification Loupe when dragging a corner or lasso
  useEffect(() => {
    if (!loupePos || !frozenImage || !loupeCanvasRef.current) return;
    const lc = loupeCanvasRef.current;
    lc.width = 76;
    lc.height = 76;
    const ctx = lc.getContext('2d');
    if (!ctx) return;

    const srcSize = Math.min(frozenImage.width, frozenImage.height) * 0.16;
    const sx = clamp(loupePos.imgNormX * frozenImage.width - srcSize / 2, 0, frozenImage.width - srcSize);
    const sy = clamp(loupePos.imgNormY * frozenImage.height - srcSize / 2, 0, frozenImage.height - srcSize);
    ctx.clearRect(0, 0, 76, 76);
    ctx.drawImage(frozenImage.canvas, sx, sy, srcSize, srcSize, 0, 0, 76, 76);

    // 1px crosshair reticle
    ctx.strokeStyle = '#111110';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(38, 22);
    ctx.lineTo(38, 54);
    ctx.moveTo(22, 38);
    ctx.lineTo(54, 38);
    ctx.stroke();
    ctx.strokeStyle = '#F2F0EA';
    ctx.lineWidth = 1;
    ctx.stroke();
  }, [frozenImage, loupePos]);

  const pointerToNormalized = (
    e: React.PointerEvent<HTMLCanvasElement>,
  ): { pt: Point; relX: number; relY: number } => {
    const canvas = cropCanvasRef.current;
    const stage = stageRef.current;
    if (!canvas || !stage) return { pt: { x: 0.5, y: 0.5 }, relX: 0, relY: 0 };
    const rect = canvas.getBoundingClientRect();
    const stageRect = stage.getBoundingClientRect();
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
      pt: {
        x: clamp((e.clientX - rect.left - offX) / drawW, 0.01, 0.99),
        y: clamp((e.clientY - rect.top - offY) / drawH, 0.01, 0.99),
      },
      relX: e.clientX - stageRect.left,
      relY: e.clientY - stageRect.top,
    };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!frozenImage) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    const { pt, relX, relY } = pointerToNormalized(e);

    // 44px equivalent normalized hit threshold
    const canvas = cropCanvasRef.current;
    const hitNorm = canvas ? Math.max(0.06, 26 / Math.min(canvas.clientWidth || 400, canvas.clientHeight || 300)) : 0.08;

    if (cropMode === 'quad') {
      const hitIdx = quad.findIndex((c) => Math.hypot(c.x - pt.x, c.y - pt.y) < hitNorm);
      if (hitIdx !== -1) {
        setActiveDrag({ type: 'quad-corner', index: hitIdx });
        setLoupePos({ clientRelX: relX, clientRelY: relY, imgNormX: pt.x, imgNormY: pt.y });
      } else {
        setActiveDrag({
          type: 'quad-move',
          start: pt,
          orig: [{ ...quad[0] }, { ...quad[1] }, { ...quad[2] }, { ...quad[3] }],
        });
      }
    } else if (cropMode === 'circle') {
      const aspect = frozenImage.width / frozenImage.height;
      const rx = circle.r * (aspect > 1 ? 1 / aspect : 1);
      const distEdge = Math.hypot(pt.x - (circle.cx + rx), pt.y - circle.cy);
      if (distEdge < hitNorm) {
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
      setLoupePos({ clientRelX: relX, clientRelY: relY, imgNormX: pt.x, imgNormY: pt.y });
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!activeDrag || !frozenImage) return;
    const { pt, relX, relY } = pointerToNormalized(e);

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
      setLoupePos({ clientRelX: relX, clientRelY: relY, imgNormX: pt.x, imgNormY: pt.y });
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
      setCircle((prev) => ({
        ...prev,
        r: clamp(dist / Math.min(frozenImage.width, frozenImage.height), 0.08, 0.48),
      }));
    } else if (activeDrag.type === 'lasso-draw') {
      setLassoPoints((prev) => {
        const last = prev[prev.length - 1];
        if (!last || Math.hypot(last.x - pt.x, last.y - pt.y) > 0.012) {
          return [...prev, pt];
        }
        return prev;
      });
      setLoupePos({ clientRelX: relX, clientRelY: relY, imgNormX: pt.x, imgNormY: pt.y });
    }
  };

  const handlePointerUp = () => {
    setActiveDrag(null);
    setLoupePos(null);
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
    <div className="camera-frame">
      <div className="camera-stage" ref={stageRef}>
        {!frozenImage ? (
          <>
            <video ref={videoRef} playsInline muted autoPlay />
            <canvas ref={overlayCanvasRef} />

            {/* Top High-Contrast Scrim Bar (>= 7:1 contrast) */}
            <div className="camera-scrim-top">
              <button
                type="button"
                className={`scrim-btn ${autoFrameOn ? 'active' : ''}`}
                onClick={() => setAutoFrameOn((v) => !v)}
                aria-pressed={autoFrameOn}
              >
                <Scan size={14} strokeWidth={1.5} />
                <span className="mono" style={{ fontSize: '11.5px' }}>
                  Screen Lock: {autoFrameOn ? 'ON' : 'OFF'}
                </span>
              </button>

              <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                <button
                  type="button"
                  className="scrim-btn"
                  onClick={() =>
                    setFacingMode((prev) => (prev === 'environment' ? 'user' : 'environment'))
                  }
                  aria-label="Flip camera"
                >
                  <FlipHorizontal2 size={14} strokeWidth={1.5} /> Flip
                </button>
                {onCancel && (
                  <button
                    type="button"
                    className="scrim-btn"
                    onClick={() => {
                      stopCamera();
                      onCancel();
                    }}
                    aria-label="Close camera"
                  >
                    <X size={14} strokeWidth={1.5} /> Cancel
                  </button>
                )}
              </div>
            </div>

            {cameraError && (
              <div
                style={{
                  position: 'absolute',
                  inset: 0,
                  display: 'grid',
                  placeItems: 'center',
                  padding: '64px 20px 88px',
                  textAlign: 'center',
                  background: '#0B0B0A',
                  color: '#F2F0EA',
                }}
              >
                <div style={{ maxWidth: '38ch', display: 'grid', gap: '12px', justifyItems: 'center' }}>
                  <span className="mono" style={{ fontSize: '11px', color: '#B8B4AA', letterSpacing: '0.08em' }}>
                    VIEWFINDER OFFLINE
                  </span>
                  <p style={{ margin: 0, fontSize: '14px', lineHeight: 1.5 }}>{cameraError}</p>
                  <button
                    type="button"
                    className="scrim-btn scrim-btn-primary"
                    onClick={() => void startCamera()}
                  >
                    Retry Camera
                  </button>
                </div>
              </div>
            )}

            {/* Bottom High-Contrast Shutter Bar */}
            <div className="camera-scrim-bottom" style={{ justifyContent: 'space-between' }}>
              <span className="mono" style={{ fontSize: '11px', color: 'var(--scrim-muted)', letterSpacing: '0.06em' }}>
                {detectedRect && autoFrameOn && detectedRect.confidence >= 0.2
                  ? `FRAME LOCKED · ${Math.round(detectedRect.confidence * 100)}%`
                  : 'PHOTO-OF-SCREEN MODE'}
              </span>

              <button
                type="button"
                className="shutter-btn"
                disabled={!cameraActive}
                onClick={handleSnapFrame}
                aria-label="Freeze frame for cropping"
                title="Freeze frame"
              >
                <span className="shutter-btn-inner" />
              </button>

              <span className="mono" style={{ fontSize: '11px', color: 'var(--scrim-muted)' }}>
                FREEZE &amp; CROP
              </span>
            </div>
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

            {/* Top instruction scrim */}
            <div className="camera-scrim-top">
              <span className="mono" style={{ fontSize: '11.5px', color: 'var(--scrim-text)' }}>
                {cropMode === 'quad'
                  ? 'DRAG 4 CORNERS TO ISOLATE SPECIMEN'
                  : cropMode === 'circle'
                    ? 'DRAG CENTER OR EDGE TO RESIZE CIRCLE'
                    : 'DRAW FREEHAND LASSO AROUND SUBJECT'}
              </span>
              {onCancel && (
                <button
                  type="button"
                  className="scrim-btn"
                  onClick={() => {
                    setFrozenImage(null);
                    onCancel();
                  }}
                >
                  <X size={14} strokeWidth={1.5} /> Close
                </button>
              )}
            </div>

            {/* 2x Touch Magnification Loupe positioned 68px above active drag */}
            {loupePos && (
              <div
                className="camera-loupe"
                style={{
                  left: `${clamp(loupePos.clientRelX - 38, 8, (stageRef.current?.clientWidth || 300) - 84)}px`,
                  top: `${Math.max(54, loupePos.clientRelY - 106)}px`,
                }}
              >
                <canvas ref={loupeCanvasRef} width={76} height={76} />
              </div>
            )}

            {/* Bottom High-Contrast Crop Toolbar */}
            <div className="camera-scrim-bottom">
              <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap' }} role="group" aria-label="Crop mode">
                <button
                  type="button"
                  className={`scrim-btn ${cropMode === 'quad' ? 'active' : ''}`}
                  aria-pressed={cropMode === 'quad'}
                  onClick={() => setCropMode('quad')}
                >
                  <Crop size={14} strokeWidth={1.5} /> 4-Corner
                </button>
                <button
                  type="button"
                  className={`scrim-btn ${cropMode === 'circle' ? 'active' : ''}`}
                  aria-pressed={cropMode === 'circle'}
                  onClick={() => setCropMode('circle')}
                >
                  <Circle size={14} strokeWidth={1.5} /> Circle
                </button>
                <button
                  type="button"
                  className={`scrim-btn ${cropMode === 'lasso' ? 'active' : ''}`}
                  aria-pressed={cropMode === 'lasso'}
                  onClick={() => {
                    setCropMode('lasso');
                    setLassoPoints([]);
                  }}
                >
                  <Lasso size={14} strokeWidth={1.5} /> Lasso
                </button>
              </div>

              <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                <button
                  type="button"
                  className="scrim-btn"
                  onClick={() => {
                    setFrozenImage(null);
                    setLassoPoints([]);
                  }}
                >
                  <RotateCcw size={14} strokeWidth={1.5} /> Retake
                </button>
                <button
                  type="button"
                  className="scrim-btn scrim-btn-primary"
                  disabled={cropMode === 'lasso' && lassoPoints.length < 3}
                  onClick={() => void handleAnalyzeCropped()}
                >
                  <Check size={14} strokeWidth={1.5} /> Inspect Crop
                </button>
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
};
