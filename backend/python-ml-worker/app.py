"""
ImaCheck Self-Hosted Python ML Teacher Worker (FastAPI).

Processes uploaded images strictly in ephemeral RAM (never written to disk),
extracts 64-dimensional forensic features compatible with @imacheck/core
AnalyticOnlineHead, and runs either:
  1. A mounted ONNX Teacher model (`TEACHER_MODEL_PATH`, e.g. ConvNeXt/EVA02 ONNX), OR
  2. Built-in multi-scale Laplacian / spectral / noise-residual NumPy/Pillow forensic scorer
     so the self-hosted Docker Compose stack works immediately out of the box.
"""

from __future__ import annotations

import base64
import io
import math
import os
import re
import time
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, Header, HTTPException
from PIL import Image
from pydantic import BaseModel, Field

MAX_IMAGE_BYTES = 10 * 1024 * 1024
FEATURE_DIM = 64
WORKER_TOKEN = os.getenv("ML_WORKER_TOKEN", "").strip()
TEACHER_MODEL_PATH = os.getenv("TEACHER_MODEL_PATH", "").strip()
MODEL_VERSION = os.getenv("TEACHER_MODEL_VERSION", "python-teacher-0.1.0")

ort_session = None
if TEACHER_MODEL_PATH and os.path.exists(TEACHER_MODEL_PATH):
    try:
        import onnxruntime as ort  # type: ignore

        ort_session = ort.InferenceSession(
            TEACHER_MODEL_PATH,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
    except Exception:
        ort_session = None

app = FastAPI(
    title="ImaCheck Python ML Teacher Worker",
    version="0.1.0",
    docs_url="/docs",
    redoc_url=None,
)


class InferRequest(BaseModel):
    imageBase64: Optional[str] = None
    features: Optional[List[float]] = Field(default=None)
    filename: Optional[str] = None
    mediaType: Optional[str] = None


def _sigmoid(x: float) -> float:
    if x >= 20.0:
        return 1.0
    if x <= -20.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _decode_image_bytes(image_base64: str) -> bytes:
    payload = image_base64.strip()
    match = re.match(r"^data:image/[a-zA-Z0-9.+-]+;base64,(.+)$", payload, flags=re.S)
    if match:
        payload = match.group(1)
    payload = re.sub(r"\s+", "", payload)

    approx_bytes = (len(payload) * 3) // 4
    if approx_bytes > MAX_IMAGE_BYTES + 64:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB limit.")

    try:
        raw = base64.b64decode(payload, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 image payload.") from exc

    if len(raw) == 0 or len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=400, detail="Image size out of bounds.")
    return raw


def _extract_forensic_features(img: Image.Image) -> np.ndarray:
    """
    Deterministic 64-dim forensic feature extractor in RAM:
    - Multi-scale Laplacian & high-frequency residuals (16 dims)
    - RGB channel noise statistics & cross-channel correlations (12 dims)
    - Saturation & luminance 8-bin histograms (16 dims)
    - 8x8 JPEG blockiness, 4x4 periodicity, 2x2 checkerboard energy (12 dims)
    - 4x4 spatial patch heterogeneity & quantiles (8 dims)
    """
    rgb = img.convert("RGB")
    rgb.thumbnail((512, 512))
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    feats = np.zeros(FEATURE_DIM, dtype=np.float32)

    # 1) Multi-scale Laplacian / gradient stats (0..15)
    if h >= 4 and w >= 4:
        lap = (
            -4.0 * gray[1:-1, 1:-1]
            + gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
        )
        abs_lap = np.abs(lap)
        gx = np.abs(gray[:, 1:] - gray[:, :-1])
        gy = np.abs(gray[1:, :] - gray[:-1, :])
        feats[0] = float(np.mean(abs_lap))
        feats[1] = float(np.std(abs_lap))
        feats[2] = float(np.percentile(abs_lap, 50))
        feats[3] = float(np.percentile(abs_lap, 90))
        feats[4] = float(np.percentile(abs_lap, 99))
        feats[5] = float(np.mean(gx))
        feats[6] = float(np.mean(gy))
        feats[7] = float(np.std(gx))
        feats[8] = float(np.std(gy))
        feats[9] = float(np.mean(abs_lap < 0.01))
        feats[10] = float(np.mean(abs_lap > 0.15))

        # Downsampled 2x Laplacian
        g2 = gray[::2, ::2]
        if g2.shape[0] >= 4 and g2.shape[1] >= 4:
            lap2 = np.abs(
                -4.0 * g2[1:-1, 1:-1]
                + g2[:-2, 1:-1]
                + g2[2:, 1:-1]
                + g2[1:-1, :-2]
                + g2[1:-1, 2:]
            )
            feats[11] = float(np.mean(lap2))
            feats[12] = float(np.std(lap2))
            feats[13] = float(feats[0] / (feats[11] + 1e-4))
            feats[14] = float(np.percentile(lap2, 90))
            feats[15] = float(np.mean(lap2 < 0.01))

    # 2) RGB channel stats & correlations (16..27)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    feats[16] = float(np.mean(r))
    feats[17] = float(np.mean(g))
    feats[18] = float(np.mean(b))
    feats[19] = float(np.std(r))
    feats[20] = float(np.std(g))
    feats[21] = float(np.std(b))
    feats[22] = float(np.mean(np.abs(r - g)))
    feats[23] = float(np.mean(np.abs(g - b)))
    feats[24] = float(np.mean(np.abs(r - b)))
    feats[25] = float(np.std(r - g))
    feats[26] = float(np.std(g - b))
    feats[27] = float(np.std(r - b))

    # 3) Saturation & Luminance 8-bin histograms (28..43)
    cmax = np.max(arr, axis=2)
    cmin = np.min(arr, axis=2)
    sat = np.where(cmax > 1e-5, (cmax - cmin) / np.maximum(cmax, 1e-5), 0.0)
    sat_hist, _ = np.histogram(sat, bins=8, range=(0.0, 1.0))
    lum_hist, _ = np.histogram(gray, bins=8, range=(0.0, 1.0))
    feats[28:36] = sat_hist.astype(np.float32) / max(1, sat.size)
    feats[36:44] = lum_hist.astype(np.float32) / max(1, gray.size)

    # 4) Blockiness & FFT high-frequency ratio (44..55)
    if h >= 16 and w >= 16:
        b8_v = np.mean(np.abs(gray[:, 7::8] - gray[:, 8::8][:, : gray[:, 7::8].shape[1]])) if w > 8 else 0.0
        b8_h = np.mean(np.abs(gray[7::8, :] - gray[8::8, :][: gray[7::8, :].shape[0], :])) if h > 8 else 0.0
        feats[44] = float(b8_v)
        feats[45] = float(b8_h)

        fft2 = np.abs(np.fft.fftshift(np.fft.fft2(gray - np.mean(gray))))
        cy, cx = h // 2, w // 2
        yy, xx = np.ogrid[:h, :w]
        dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        max_r = max(1.0, math.hypot(cy, cx))
        total_energy = float(np.sum(fft2)) + 1e-6
        for idx, (lo, hi) in enumerate([(0.0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01)]):
            mask = (dist >= lo * max_r) & (dist < hi * max_r)
            feats[46 + idx] = float(np.sum(fft2[mask]) / total_energy)

        # 2x2 checkerboard residual
        cb = np.abs(gray[:-1, :-1] - gray[:-1, 1:] - gray[1:, :-1] + gray[1:, 1:])
        feats[51] = float(np.mean(cb))
        feats[52] = float(np.std(cb))
        feats[53] = float(np.percentile(cb, 95))
        feats[54] = float(w / max(1, h))
        feats[55] = float(min(1.0, (w * h) / (512.0 * 512.0)))

    # 5) 4x4 patch heterogeneity (56..63)
    ph, pw = max(1, h // 4), max(1, w // 4)
    patch_stds = []
    for py in range(4):
        for px in range(4):
            patch = gray[py * ph : (py + 1) * ph, px * pw : (px + 1) * pw]
            if patch.size > 0:
                patch_stds.append(float(np.std(patch)))
    if patch_stds:
        ps = np.array(patch_stds, dtype=np.float32)
        feats[56] = float(np.mean(ps))
        feats[57] = float(np.std(ps))
        feats[58] = float(np.min(ps))
        feats[59] = float(np.max(ps))
        feats[60] = float(np.percentile(ps, 25))
        feats[61] = float(np.percentile(ps, 75))
        feats[62] = float(np.mean(ps < 0.02))
        feats[63] = float(np.mean(ps > 0.20))

    return np.nan_to_num(feats, nan=0.0, posinf=1.0, neginf=-1.0)


def _run_onnx_teacher(img: Image.Image) -> Optional[float]:
    if ort_session is None:
        return None
    try:
        resized = img.convert("RGB").resize((224, 224))
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        norm = ((arr - mean) / std).transpose(2, 0, 1)[None, :, :, :]
        input_name = ort_session.get_inputs()[0].name
        outputs = ort_session.run(None, {input_name: norm})
        logit = float(np.ravel(outputs[0])[0])
        return max(0.0, min(1.0, _sigmoid(logit) if (logit < 0.0 or logit > 1.0) else logit))
    except Exception:
        return None


def _score_features(feats: np.ndarray) -> float:
    # Conservative calibrated forensic score in [0.10, 0.90]
    smooth_ratio = float(feats[9])
    high_freq_band = float(feats[49] + feats[50])
    checkerboard = float(feats[51])
    patch_flat = float(feats[62])
    logit = 1.1 * (smooth_ratio - 0.35) + 0.8 * (checkerboard - 0.05) + 0.6 * (patch_flat - 0.25) - 0.9 * (high_freq_band - 0.25)
    return float(max(0.10, min(0.90, _sigmoid(logit))))


@app.get("/health")
def health():
    return {
        "ok": True,
        "service": "imacheck-python-ml-worker",
        "modelVersion": MODEL_VERSION,
        "onnxTeacherLoaded": ort_session is not None,
    }


@app.post("/infer")
def infer(req: InferRequest, authorization: Optional[str] = Header(default=None)):
    if WORKER_TOKEN:
        expected = f"Bearer {WORKER_TOKEN}"
        if authorization != expected:
            raise HTTPException(status_code=401, detail="Unauthorized ML worker request.")

    started = time.perf_counter()

    if not req.imageBase64 and not req.features:
        raise HTTPException(status_code=400, detail="Provide imageBase64 or features.")

    feats: Optional[np.ndarray] = None
    onnx_prob: Optional[float] = None

    if req.imageBase64:
        raw_bytes = _decode_image_bytes(req.imageBase64)
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                feats = _extract_forensic_features(img)
                onnx_prob = _run_onnx_teacher(img)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Unable to decode image bytes.") from exc
        finally:
            del raw_bytes

    if feats is None:
        if not req.features or len(req.features) != FEATURE_DIM:
            raise HTTPException(status_code=400, detail=f"features must have length {FEATURE_DIM}.")
        feats = np.asarray(req.features, dtype=np.float32)

    ai_prob = onnx_prob if onnx_prob is not None else _score_features(feats)
    confidence = float(min(0.95, 0.45 + abs(ai_prob - 0.5) * 1.15))
    latency_ms = max(1, int((time.perf_counter() - started) * 1000))

    return {
        "ok": True,
        "aiProbability": ai_prob,
        "confidence": confidence,
        "mediaType": req.mediaType or "photo",
        "generatorFamily": "unknown_other",
        "features": [float(x) for x in feats.tolist()],
        "modelVersion": MODEL_VERSION,
        "modelTier": "teacher",
        "onnxTeacherUsed": onnx_prob is not None,
        "latencyMs": latency_ms,
    }
