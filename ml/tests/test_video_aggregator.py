"""Unit tests for VideoTemporalAggregator (trimmed-mean, peak suspicion, consecutive voting, segments)."""

from __future__ import annotations

import math

import pytest

from imacheck_ml.models.video_aggregator import (
    VideoFrameSample,
    VideoTemporalAggregator,
    aggregate_video_frames,
    compute_top_quartile_mean,
    compute_trimmed_mean,
    extract_suspicious_segments,
)


def _frames_from_probs(
    probs: list[float],
    *,
    dt: float = 1.0,
    media_type: str = "photo",
) -> list[VideoFrameSample]:
    return [
        VideoFrameSample(
            frame_index=i,
            timestamp_sec=i * dt,
            ai_probability=p,
            media_type=media_type,
        )
        for i, p in enumerate(probs)
    ]


def test_empty_frames_without_and_with_provenance() -> None:
    res_empty = aggregate_video_frames([])
    assert res_empty.verdict == "UNCERTAIN"
    assert res_empty.frame_count == 0
    assert res_empty.ai_probability == pytest.approx(0.5)
    assert res_empty.confidence == 0.0

    res_verified = aggregate_video_frames([], has_verified_ai_provenance=True)
    assert res_verified.verdict == "VERIFIED_AI"
    assert res_verified.ai_probability == pytest.approx(0.99)
    assert res_verified.confidence >= 0.95


def test_consistently_real_video_ignores_isolated_noisy_frame() -> None:
    # 9 strongly real frames + 1 isolated noisy false-positive spike
    probs = [0.08, 0.11, 0.09, 0.12, 0.78, 0.10, 0.07, 0.13, 0.09, 0.11]
    res = aggregate_video_frames(_frames_from_probs(probs))

    assert res.verdict == "LIKELY_REAL"
    assert res.ai_probability < 0.35
    # Trimmed mean drops the single high outlier and lowest value
    assert res.trimmed_mean < 0.15
    # Isolated single frame should not earn a consecutive-frame bonus
    assert res.max_consecutive_suspicious == 1
    assert res.consistency_bonus == 0.0
    assert len(res.suspicious_segments) == 1
    assert res.suspicious_segments[0].frame_count == 1
    assert res.suspicious_segments[0].start_sec == pytest.approx(4.0)
    assert res.suspicious_segments[0].end_sec == pytest.approx(4.0)


def test_consistently_ai_video_produces_likely_ai_with_full_segment() -> None:
    probs = [0.85, 0.89, 0.92, 0.88, 0.91, 0.86, 0.90, 0.87]
    res = aggregate_video_frames(_frames_from_probs(probs, dt=0.5))

    assert res.verdict == "LIKELY_AI"
    assert res.ai_probability >= 0.85
    assert res.max_consecutive_suspicious == 8
    assert res.consistency_bonus > 0.15
    assert len(res.suspicious_segments) == 1
    seg = res.suspicious_segments[0]
    assert seg.start_sec == pytest.approx(0.0)
    assert seg.end_sec == pytest.approx(3.5)
    assert seg.peak_ai_probability == pytest.approx(0.92)
    assert seg.frame_count == 8


def test_spliced_ai_clip_in_real_video_detected_via_peak_and_consecutive_voting() -> None:
    # Real footage with a 3-frame spliced AI clip at t=4..6s
    probs = [0.12, 0.15, 0.18, 0.14, 0.88, 0.93, 0.91, 0.16, 0.13, 0.15]
    res = aggregate_video_frames(_frames_from_probs(probs, dt=1.0))

    assert len(res.suspicious_segments) == 1
    seg = res.suspicious_segments[0]
    assert seg.start_sec == pytest.approx(4.0)
    assert seg.end_sec == pytest.approx(6.0)
    assert seg.frame_count == 3
    assert seg.peak_ai_probability == pytest.approx(0.93)
    assert res.max_consecutive_suspicious == 3
    assert res.consistency_bonus > 0.15
    # Spliced segment should elevate verdict out of LIKELY_REAL and add spliced caveat
    assert res.verdict in ("UNCERTAIN", "LIKELY_AI")
    assert res.ai_probability > 0.55
    assert any("spliced" in c.lower() for c in res.caveats)


def test_multiple_suspicious_segments_and_unsorted_timestamps() -> None:
    # Provide frames out of temporal order
    frames = [
        VideoFrameSample(frame_index=5, timestamp_sec=5.0, ai_probability=0.82),
        VideoFrameSample(frame_index=1, timestamp_sec=1.0, ai_probability=0.79),
        VideoFrameSample(frame_index=0, timestamp_sec=0.0, ai_probability=0.10),
        VideoFrameSample(frame_index=2, timestamp_sec=2.0, ai_probability=0.84),
        VideoFrameSample(frame_index=3, timestamp_sec=3.0, ai_probability=0.12),
        VideoFrameSample(frame_index=4, timestamp_sec=4.0, ai_probability=0.75),
    ]
    res = VideoTemporalAggregator().aggregate(frames)

    assert len(res.suspicious_segments) == 2
    assert (res.suspicious_segments[0].start_sec, res.suspicious_segments[0].end_sec) == (1.0, 2.0)
    assert (res.suspicious_segments[1].start_sec, res.suspicious_segments[1].end_sec) == (4.0, 5.0)
    assert res.max_consecutive_suspicious == 2


def test_frame_verified_ai_and_media_type_caveats() -> None:
    frames = [
        VideoFrameSample(0, 0.0, 0.25, media_type="photo_of_screen"),
        VideoFrameSample(1, 1.0, 0.30, media_type="photo_of_screen", verified_ai=True),
        VideoFrameSample(2, 2.0, 0.20, media_type="photo"),
    ]
    res = aggregate_video_frames(frames)

    assert res.verdict == "VERIFIED_AI"
    assert res.ai_probability >= 0.97
    assert res.dominant_media_type == "photo_of_screen"
    assert any("screen" in c.lower() for c in res.caveats)

    serialized = res.to_dict()
    assert serialized["verdict"] == "VERIFIED_AI"
    assert serialized["dominant_media_type"] == "photo_of_screen"
    assert isinstance(serialized["suspicious_segments"], list)


def test_helpers_handle_nan_and_bounds() -> None:
    assert compute_trimmed_mean([math.nan, 0.2, 0.8]) == pytest.approx(0.5)
    assert compute_top_quartile_mean([-0.5, 1.5, 0.1, 0.2]) == pytest.approx(1.0)
    segs, max_consec, best_mean = extract_suspicious_segments(
        _frames_from_probs([0.1, 0.2, 0.3])
    )
    assert segs == []
    assert max_consec == 0
    assert best_mean == 0.0
