"""Video keyframe temporal aggregator for ImaCheck ML.

Implements robust temporal aggregation over sampled video keyframes:
  - Trimmed mean across frames (resistant to isolated noisy/blurry frames)
  - Top-quartile peak suspicion (catches short AI clips spliced into real video)
  - Consecutive-frame temporal voting bonus for sustained suspicious runs
  - Suspicious segment extraction (`start_sec`, `end_sec`, peak & mean AI probability)
  - Container/frame cryptographic provenance override (`VERIFIED_AI`)

Pure Python/NumPy implementation with zero PyTorch dependency so it runs cleanly
in lightweight inference workers, unit tests, and full training environments.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Sequence

VerdictBand = Literal["VERIFIED_AI", "LIKELY_AI", "UNCERTAIN", "LIKELY_REAL"]

VIDEO_SUSPICIOUS_FRAME_THRESHOLD = 0.65
LIKELY_AI_THRESHOLD = 0.72
UNCERTAIN_LOWER_THRESHOLD = 0.35


def _clamp01(value: float) -> float:
    if not math.isfinite(value):
        return 0.5
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return float(value)


@dataclass(frozen=True)
class VideoFrameSample:
    """Single sampled video keyframe prediction."""

    frame_index: int
    timestamp_sec: float
    ai_probability: float
    media_type: str = "photo"
    verified_ai: bool = False
    confidence: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SuspiciousSegment:
    """Contiguous run of keyframes exceeding the suspicious AI threshold."""

    start_sec: float
    end_sec: float
    peak_ai_probability: float
    mean_ai_probability: float
    frame_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VideoAggregationConfig:
    """Hyperparameters governing video temporal aggregation."""

    suspicious_frame_threshold: float = VIDEO_SUSPICIOUS_FRAME_THRESHOLD
    trim_fraction: float = 0.15
    top_quartile_fraction: float = 0.25
    trimmed_mean_weight: float = 0.60
    peak_weight: float = 0.40
    max_consistency_bonus: float = 0.20
    likely_ai_threshold: float = LIKELY_AI_THRESHOLD
    uncertain_lower_threshold: float = UNCERTAIN_LOWER_THRESHOLD


@dataclass
class VideoAggregationResult:
    """Calibrated video-level detection result produced by `VideoTemporalAggregator`."""

    verdict: VerdictBand
    ai_probability: float
    confidence: float
    frame_count: int
    trimmed_mean: float
    top_quartile_mean: float
    consistency_bonus: float
    max_consecutive_suspicious: int
    dominant_media_type: str
    suspicious_segments: list[SuspiciousSegment] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "ai_probability": self.ai_probability,
            "confidence": self.confidence,
            "frame_count": self.frame_count,
            "trimmed_mean": self.trimmed_mean,
            "top_quartile_mean": self.top_quartile_mean,
            "consistency_bonus": self.consistency_bonus,
            "max_consecutive_suspicious": self.max_consecutive_suspicious,
            "dominant_media_type": self.dominant_media_type,
            "suspicious_segments": [seg.to_dict() for seg in self.suspicious_segments],
            "caveats": list(self.caveats),
            "summary": self.summary,
        }


def compute_trimmed_mean(probs: Sequence[float], trim_fraction: float = 0.15) -> float:
    """Compute symmetric trimmed mean over frame AI probabilities."""
    n = len(probs)
    if n == 0:
        return 0.5
    sorted_probs = sorted(_clamp01(p) for p in probs)
    if n <= 2:
        return sum(sorted_probs) / n

    trim = max(1, int(math.floor(n * trim_fraction)))
    start = min(trim, (n - 1) // 2)
    end = n - start
    kept = sorted_probs[start:end]
    return sum(kept) / max(1, len(kept))


def compute_top_quartile_mean(
    probs: Sequence[float], top_fraction: float = 0.25
) -> float:
    """Compute mean of the top `top_fraction` (default top-25%) highest frame scores."""
    n = len(probs)
    if n == 0:
        return 0.5
    sorted_desc = sorted((_clamp01(p) for p in probs), reverse=True)
    top_count = max(1, int(math.ceil(n * top_fraction)))
    return sum(sorted_desc[:top_count]) / top_count


def extract_suspicious_segments(
    sorted_frames: Sequence[VideoFrameSample],
    threshold: float = VIDEO_SUSPICIOUS_FRAME_THRESHOLD,
) -> tuple[list[SuspiciousSegment], int, float]:
    """Identify contiguous suspicious segments and the strongest consecutive run."""
    segments: list[SuspiciousSegment] = []
    max_consecutive = 0
    best_segment_mean = 0.0

    run_start_idx = -1
    run_peak = 0.0
    run_sum = 0.0

    def finalize_run(end_idx: int) -> None:
        nonlocal run_start_idx, run_peak, run_sum, max_consecutive, best_segment_mean
        if run_start_idx < 0:
            return
        length = end_idx - run_start_idx + 1
        run_mean = run_sum / length
        segments.append(
            SuspiciousSegment(
                start_sec=float(sorted_frames[run_start_idx].timestamp_sec),
                end_sec=float(sorted_frames[end_idx].timestamp_sec),
                peak_ai_probability=run_peak,
                mean_ai_probability=run_mean,
                frame_count=length,
            )
        )
        if length > max_consecutive or (
            length == max_consecutive and run_mean > best_segment_mean
        ):
            max_consecutive = length
            best_segment_mean = run_mean

        run_start_idx = -1
        run_peak = 0.0
        run_sum = 0.0

    for idx, frame in enumerate(sorted_frames):
        prob = _clamp01(frame.ai_probability)
        if prob >= threshold:
            if run_start_idx < 0:
                run_start_idx = idx
                run_peak = prob
                run_sum = prob
            else:
                if prob > run_peak:
                    run_peak = prob
                run_sum += prob
        else:
            finalize_run(idx - 1)

    finalize_run(len(sorted_frames) - 1)
    return segments, max_consecutive, best_segment_mean


class VideoTemporalAggregator:
    """Aggregates sampled video keyframe predictions into a calibrated video verdict."""

    def __init__(self, config: VideoAggregationConfig | None = None) -> None:
        self.config = config or VideoAggregationConfig()

    def _band_from_probability(self, ai_prob: float) -> VerdictBand:
        if ai_prob >= self.config.likely_ai_threshold:
            return "LIKELY_AI"
        if ai_prob >= self.config.uncertain_lower_threshold:
            return "UNCERTAIN"
        return "LIKELY_REAL"

    @staticmethod
    def _dominant_media_type(frames: Sequence[VideoFrameSample]) -> str:
        if not frames:
            return "photo"
        counts = Counter(f.media_type for f in frames)
        return counts.most_common(1)[0][0]

    @staticmethod
    def _build_media_caveats(dominant_media_type: str) -> list[str]:
        caveats: list[str] = []
        if dominant_media_type == "art_3d_game":
            caveats.append(
                "Video frames predominantly depict 3D renders, digital art, or game footage, "
                "which share smooth shading and synthetic texture statistics with AI video."
            )
        elif dominant_media_type == "screenshot_ui":
            caveats.append(
                "Video frames predominantly show UI/screen recordings with sharp vector text "
                "and flat fills, reducing camera-sensor forensic reliability."
            )
        elif dominant_media_type == "photo_of_screen":
            caveats.append(
                "Video appears to be recorded off a physical screen, introducing moire patterns "
                "and secondary camera noise that distort pixel forensics."
            )
        elif dominant_media_type == "meme_text":
            caveats.append(
                "Video frames contain heavy text overlays or social-media re-compression "
                "artifacts that obscure underlying forensic residuals."
            )
        return caveats

    def aggregate(
        self,
        frames: Sequence[VideoFrameSample],
        *,
        has_verified_ai_provenance: bool = False,
        has_strong_ai_metadata: bool = False,
    ) -> VideoAggregationResult:
        """Aggregate keyframes into a single `VideoAggregationResult`."""
        sorted_frames = sorted(
            frames, key=lambda f: (float(f.timestamp_sec), int(f.frame_index))
        )
        container_verified = bool(has_verified_ai_provenance or has_strong_ai_metadata)
        frame_verified = any(f.verified_ai for f in sorted_frames)

        if not sorted_frames:
            caveats: list[str] = []
            if container_verified:
                prob = 0.99 if has_verified_ai_provenance else 0.95
                caveats.append(
                    "No video frames were sampled; verdict is based on container provenance metadata."
                )
                return VideoAggregationResult(
                    verdict="VERIFIED_AI",
                    ai_probability=prob,
                    confidence=0.95,
                    frame_count=0,
                    trimmed_mean=prob,
                    top_quartile_mean=prob,
                    consistency_bonus=0.0,
                    max_consecutive_suspicious=0,
                    dominant_media_type="photo",
                    suspicious_segments=[],
                    caveats=caveats,
                    summary="Verified AI video provenance detected with 0 frames sampled.",
                )
            caveats.append("No video frames were sampled for temporal forensic analysis.")
            return VideoAggregationResult(
                verdict="UNCERTAIN",
                ai_probability=0.5,
                confidence=0.0,
                frame_count=0,
                trimmed_mean=0.5,
                top_quartile_mean=0.5,
                consistency_bonus=0.0,
                max_consecutive_suspicious=0,
                dominant_media_type="photo",
                suspicious_segments=[],
                caveats=caveats,
                summary="Unable to determine video authenticity: 0 frames analyzed.",
            )

        dominant_media_type = self._dominant_media_type(sorted_frames)
        caveats = self._build_media_caveats(dominant_media_type)
        probs = [_clamp01(f.ai_probability) for f in sorted_frames]

        segments, max_consecutive, best_segment_mean = extract_suspicious_segments(
            sorted_frames, threshold=self.config.suspicious_frame_threshold
        )
        trimmed_mean = compute_trimmed_mean(probs, trim_fraction=self.config.trim_fraction)
        top_quartile_mean = compute_top_quartile_mean(
            probs, top_fraction=self.config.top_quartile_fraction
        )

        consistency_bonus = 0.0
        if max_consecutive >= 2:
            strength = max(
                0.0,
                min(
                    1.0,
                    (best_segment_mean - self.config.suspicious_frame_threshold) / 0.25,
                ),
            )
            run_factor = min(1.0, (max_consecutive - 1) / 2.0)
            consistency_bonus = (
                self.config.max_consistency_bonus * run_factor * (0.4 + 0.6 * strength)
            )

        if container_verified or frame_verified:
            floor_prob = 0.97 if (has_verified_ai_provenance or frame_verified) else 0.95
            prob = _clamp01(max(floor_prob, top_quartile_mean))
            if has_strong_ai_metadata and not has_verified_ai_provenance and not frame_verified:
                caveats.append(
                    "AI provenance was read from unsigned container metadata rather than a cryptographic signature."
                )
            return VideoAggregationResult(
                verdict="VERIFIED_AI",
                ai_probability=prob,
                confidence=0.98,
                frame_count=len(sorted_frames),
                trimmed_mean=trimmed_mean,
                top_quartile_mean=top_quartile_mean,
                consistency_bonus=consistency_bonus,
                max_consecutive_suspicious=max_consecutive,
                dominant_media_type=dominant_media_type,
                suspicious_segments=segments,
                caveats=caveats,
                summary=(
                    f"Verified AI provenance detected across {len(sorted_frames)} sampled video frames."
                ),
            )

        ai_prob = _clamp01(
            self.config.trimmed_mean_weight * trimmed_mean
            + self.config.peak_weight * top_quartile_mean
            + consistency_bonus
        )
        verdict = self._band_from_probability(ai_prob)

        base_conf = min(0.96, 0.42 + abs(ai_prob - 0.5) * 1.1)
        coverage_boost = min(0.08, len(sorted_frames) * 0.01)
        confidence = _clamp01(base_conf + coverage_boost)

        if segments and trimmed_mean < 0.55:
            ranges = ", ".join(f"{s.start_sec:.1f}s-{s.end_sec:.1f}s" for s in segments)
            caveats.append(
                f"Suspicious AI-like segment(s) detected at {ranges} within otherwise "
                "lower-scoring footage (possible spliced or partially generated clip)."
            )

        if verdict == "UNCERTAIN":
            caveats.append(
                "Temporal forensic signals fall in the uncertain band (35%-72%); "
                "video compression, re-encoding, or mixed frames may reduce certainty."
            )

        pct = round(ai_prob * 100.0)
        if verdict == "LIKELY_AI":
            if segments and trimmed_mean < 0.55:
                summary = (
                    f"Likely AI or spliced AI segment(s) detected across {len(sorted_frames)} frames "
                    f"(aggregate {pct}%, {len(segments)} suspicious segment(s))."
                )
            else:
                summary = (
                    f"Likely AI-generated video across {len(sorted_frames)} sampled frames "
                    f"(aggregate {pct}%)."
                )
        elif verdict == "LIKELY_REAL":
            summary = (
                f"Likely real video across {len(sorted_frames)} sampled frames "
                f"(aggregate {pct}% AI likelihood)."
            )
        else:
            summary = (
                f"Uncertain video authenticity across {len(sorted_frames)} sampled frames "
                f"(aggregate {pct}% AI likelihood)."
            )

        return VideoAggregationResult(
            verdict=verdict,
            ai_probability=ai_prob,
            confidence=confidence,
            frame_count=len(sorted_frames),
            trimmed_mean=trimmed_mean,
            top_quartile_mean=top_quartile_mean,
            consistency_bonus=consistency_bonus,
            max_consecutive_suspicious=max_consecutive,
            dominant_media_type=dominant_media_type,
            suspicious_segments=segments,
            caveats=caveats,
            summary=summary,
        )


def aggregate_video_frames(
    frames: Sequence[VideoFrameSample],
    *,
    has_verified_ai_provenance: bool = False,
    has_strong_ai_metadata: bool = False,
    config: VideoAggregationConfig | None = None,
) -> VideoAggregationResult:
    """Convenience function wrapping `VideoTemporalAggregator.aggregate`."""
    return VideoTemporalAggregator(config=config).aggregate(
        frames,
        has_verified_ai_provenance=has_verified_ai_provenance,
        has_strong_ai_metadata=has_strong_ai_metadata,
    )
