"""Tests for domain augmentations, Stage-1 UI gatekeeper, and OpenFake streaming/Drive cache."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from imacheck_ml.config import MEDIA_TYPE_TO_INDEX, AugmentationConfig
from imacheck_ml.data.augmentations import (
    ImaCheckAugmentationPipeline,
    apply_social_media_compression,
    simulate_camera_of_screen,
    synthesize_meme_overlay,
    synthesize_screenshot_frame,
)
from imacheck_ml.data.openfake_stream import (
    OpenFakeStreamingDataset,
    normalize_generator_family,
)
from imacheck_ml.models.gatekeeper import UIHeuristicGatekeeper


def _make_textured_photo(width: int = 256, height: int = 192, seed: int = 42) -> Image.Image:
    """Create a rich natural-like synthetic photograph with smooth gradients + multi-scale texture."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, height, dtype=np.float32),
        np.linspace(0.0, 1.0, width, dtype=np.float32),
        indexing="ij",
    )
    r = 0.45 + 0.30 * np.sin(5.0 * xx + 2.0 * yy) + 0.12 * rng.normal(size=(height, width))
    g = 0.40 + 0.28 * np.cos(4.0 * xx - 3.0 * yy) + 0.12 * rng.normal(size=(height, width))
    b = 0.50 + 0.25 * np.sin(6.0 * yy) + 0.12 * rng.normal(size=(height, width))
    arr = np.clip(np.stack([r, g, b], axis=-1) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _make_flat_ui_homescreen(width: int = 240, height: int = 420) -> Image.Image:
    """Create a clean flat mobile homescreen/settings UI with sharp rectangular boxes."""
    img = Image.new("RGB", (width, height), (245, 246, 248))
    draw = ImageDraw.Draw(img)
    # Top bar
    draw.rectangle([0, 0, width, 44], fill=(230, 232, 236))
    # Settings rows / app icon cards
    for row in range(5):
        y1 = 64 + row * 64
        draw.rectangle([16, y1, width - 16, y1 + 48], fill=(255, 255, 255), outline=(210, 214, 220))
        draw.rectangle([28, y1 + 12, 52, y1 + 36], fill=(66, 133, 244))
    return img


def test_social_media_compression_preserves_dimensions_and_modifies_pixels() -> None:
    photo = _make_textured_photo(240, 180, seed=1)
    compressed = apply_social_media_compression(photo, rng=10, min_passes=2, max_passes=2)
    assert compressed.size == photo.size
    assert compressed.mode == "RGB"
    diff = np.mean(np.abs(np.asarray(compressed, dtype=np.float32) - np.asarray(photo, dtype=np.float32)))
    assert diff > 1.0


def test_meme_and_screenshot_synthesis_preserve_dimensions() -> None:
    photo = _make_textured_photo(224, 224, seed=2)
    for seed in (0, 1, 2, 3):
        meme = synthesize_meme_overlay(photo, rng=seed)
        assert meme.size == photo.size
        assert meme.mode == "RGB"
        assert not np.array_equal(np.asarray(meme), np.asarray(photo))

        ss = synthesize_screenshot_frame(photo, rng=seed)
        assert ss.size == photo.size
        assert ss.mode == "RGB"
        assert not np.array_equal(np.asarray(ss), np.asarray(photo))


def test_camera_of_screen_simulator_preserves_dimensions_across_aspect_ratios() -> None:
    for w, h in ((224, 224), (320, 180), (180, 320)):
        photo = _make_textured_photo(w, h, seed=w + h)
        rephoto = simulate_camera_of_screen(photo, rng=42)
        assert rephoto.size == (w, h)
        assert rephoto.mode == "RGB"
        diff = np.mean(
            np.abs(np.asarray(rephoto, dtype=np.float32) - np.asarray(photo, dtype=np.float32))
        )
        assert diff > 2.0


def test_augmentation_pipeline_updates_media_type_labels() -> None:
    photo = _make_textured_photo(256, 256, seed=9)

    # Force camera-of-screen only
    cfg_rephoto = AugmentationConfig(
        social_compression_prob=0.0,
        meme_overlay_prob=0.0,
        screenshot_frame_prob=0.0,
        camera_rephoto_prob=1.0,
    )
    out_img, mt = ImaCheckAugmentationPipeline(cfg_rephoto)(photo, media_type=0, rng=7)
    assert out_img.size == photo.size
    assert mt == MEDIA_TYPE_TO_INDEX["photo_of_screen"]

    # Force meme overlay only
    cfg_meme = AugmentationConfig(
        social_compression_prob=0.0,
        meme_overlay_prob=1.0,
        screenshot_frame_prob=0.0,
        camera_rephoto_prob=0.0,
    )
    out_meme, mt_meme = ImaCheckAugmentationPipeline(cfg_meme)(photo, media_type=0, rng=7)
    assert out_meme.size == photo.size
    assert mt_meme == MEDIA_TYPE_TO_INDEX["meme_text"]

    # Force screenshot frame only
    cfg_ss = AugmentationConfig(
        social_compression_prob=0.0,
        meme_overlay_prob=0.0,
        screenshot_frame_prob=1.0,
        camera_rephoto_prob=0.0,
    )
    out_ss, mt_ss = ImaCheckAugmentationPipeline(cfg_ss)(photo, media_type=0, rng=7)
    assert out_ss.size == photo.size
    assert mt_ss == MEDIA_TYPE_TO_INDEX["screenshot_ui"]


def test_gatekeeper_separates_ui_from_photo_and_extracts_media_bbox() -> None:
    gatekeeper = UIHeuristicGatekeeper()

    ui_screen = _make_flat_ui_homescreen(240, 420)
    ui_decision = gatekeeper.assess_frame(ui_screen)
    assert ui_decision.should_analyze is False
    assert ui_decision.predicted_category in ("ui_homescreen", "text_screen")
    assert ui_decision.media_bbox is None

    photo = _make_textured_photo(320, 240, seed=11)
    photo_decision = gatekeeper.assess_frame(photo)
    assert photo_decision.should_analyze is True
    assert photo_decision.predicted_category == "photo_content"
    assert photo_decision.media_bbox == (0, 0, 320, 240)

    # Mixed screenshot: flat UI chrome wrapping an embedded textured photograph
    mixed = synthesize_screenshot_frame(_make_textured_photo(240, 320, seed=15), rng=3)
    cropped, mixed_decision = gatekeeper.crop_media_region(mixed)
    assert mixed_decision.should_analyze is True
    assert mixed_decision.media_bbox is not None
    assert cropped.size[0] >= 64 and cropped.size[1] >= 64


def test_openfake_streaming_balanced_and_drive_subset(tmp_path: Path) -> None:
    # Build mock OpenFake records with imbalanced 3:1 fake-to-real stream
    mock_records = []
    for i in range(12):
        is_fake = 0 if i % 4 == 0 else 1
        model_name = "real" if is_fake == 0 else ("flux-1.1-pro" if i % 2 == 0 else "midjourney-v6")
        mock_records.append(
            {
                "id": f"rec_{i}",
                "image": _make_textured_photo(64, 64, seed=i),
                "label": "fake" if is_fake else "real",
                "model": model_name,
            }
        )

    assert normalize_generator_family("Flux-1.1-Pro", is_fake=True) == "flux"
    assert normalize_generator_family("Midjourney-v6", is_fake=True) == "midjourney"
    assert normalize_generator_family("anything", is_fake=False) == "real"

    ds = OpenFakeStreamingDataset(
        subsets=("core",),
        stream_factory=lambda repo, subset, split: iter(mock_records),
    )
    assert ds.license_spdx == "CC-BY-NC-4.0"
    assert ds.commercial_safe is False

    samples = list(ds.iter_samples(split="train", limit=6, balanced=True))
    assert len(samples) == 6
    assert sum(s.label == 0 for s in samples) == 3
    assert sum(s.label == 1 for s in samples) == 3

    # Test Drive shard subset builder
    manifest_path = ds.build_drive_subset(
        output_dir=tmp_path / "drive_cache",
        max_samples=4,
        split="train",
        balanced=True,
        shard_size=2,
    )
    assert manifest_path.exists()
    lines = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 4
    for entry in lines:
        assert (tmp_path / "drive_cache" / entry["image_relpath"]).exists()
