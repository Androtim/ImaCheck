"""Pure NumPy/Pillow domain augmentations for social media, born-digital UI/memes, and camera-of-screen re-photography."""

from __future__ import annotations

import io
from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from imacheck_ml.config import MEDIA_TYPE_TO_INDEX, AugmentationConfig

_SAMPLE_MEME_TOP_TEXTS: tuple[str, ...] = (
    "WHEN YOU REALIZE",
    "WAIT A SECOND",
    "NO WAY THIS IS REAL",
    "POV: MONDAY MORNING",
    "BREAKING NEWS",
    "CAN SOMEONE EXPLAIN",
)

_SAMPLE_MEME_BOTTOM_TEXTS: tuple[str, ...] = (
    "IS THIS ACTUALLY REAL?!",
    "CHECK THE SOURCE FIRST",
    "CANT UNSEE THIS NOW",
    "HAPPENS EVERY SINGLE TIME",
    "SEND THIS TO YOUR GROUP CHAT",
    "WILD IF TRUE",
)

_SAMPLE_HANDLES: tuple[str, ...] = (
    "@daily_capture",
    "@streetlens_co",
    "@news_feed_24",
    "@pixel_journal",
    "@weekend_shots",
)


def _get_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


def pil_to_float_rgb(image: Image.Image) -> np.ndarray:
    """Convert PIL image to float32 RGB array normalized to [0.0, 1.0]."""
    return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def float_rgb_to_pil(arr: np.ndarray) -> Image.Image:
    """Convert float32/float64 RGB array in [0.0, 1.0] back to RGB PIL.Image."""
    clipped = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(clipped, mode="RGB")


def apply_social_media_compression(
    image: Image.Image,
    rng: np.random.Generator | int | None = None,
    min_passes: int = 1,
    max_passes: int = 3,
    jpeg_quality_range: tuple[int, int] = (38, 88),
    webp_quality_range: tuple[int, int] = (40, 88),
    downscale_ratio_range: tuple[float, float] = (0.55, 0.95),
) -> Image.Image:
    """Simulate multi-pass social media platform re-encoding (JPEG/WebP + resize roundtrip).

    Always returns an RGB image matching the exact original `(width, height)`.
    """
    gen = _get_rng(rng)
    img = image.convert("RGB")
    orig_w, orig_h = img.size

    passes = int(gen.integers(min_passes, max(min_passes, max_passes) + 1))
    current = img
    for _ in range(passes):
        ratio = float(gen.uniform(downscale_ratio_range[0], downscale_ratio_range[1]))
        scaled_w = max(32, int(round(orig_w * ratio)))
        scaled_h = max(32, int(round(orig_h * ratio)))

        resample_down = (
            Image.Resampling.BILINEAR
            if float(gen.random()) < 0.5
            else Image.Resampling.BICUBIC
        )
        resized = current.resize((scaled_w, scaled_h), resample=resample_down)

        use_webp = float(gen.random()) < 0.35
        buf = io.BytesIO()
        if use_webp:
            quality = int(gen.integers(webp_quality_range[0], webp_quality_range[1] + 1))
            try:
                resized.save(buf, format="WEBP", quality=quality)
            except Exception:
                quality = int(gen.integers(jpeg_quality_range[0], jpeg_quality_range[1] + 1))
                resized.save(buf, format="JPEG", quality=quality, subsampling="4:2:0")
        else:
            quality = int(gen.integers(jpeg_quality_range[0], jpeg_quality_range[1] + 1))
            resized.save(buf, format="JPEG", quality=quality, subsampling="4:2:0")

        buf.seek(0)
        decoded = Image.open(buf).convert("RGB")
        current = decoded.resize((orig_w, orig_h), resample=Image.Resampling.BICUBIC)

    return current


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _draw_outlined_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    fill: tuple[int, int, int] = (255, 255, 255),
    outline: tuple[int, int, int] = (0, 0, 0),
    stroke: int = 2,
) -> None:
    x, y = xy
    for dx in range(-stroke, stroke + 1):
        for dy in range(-stroke, stroke + 1):
            if dx != 0 or dy != 0:
                draw.text((x + dx, y + dy), text, font=font, fill=outline)
    draw.text((x, y), text, font=font, fill=fill)


def synthesize_meme_overlay(
    image: Image.Image,
    rng: np.random.Generator | int | None = None,
) -> Image.Image:
    """Synthesize classic caption-banner or Impact-style text meme overlays.

    Mitigates born-digital false positives on real photos turned into memes.
    Preserves exact `(width, height)`.
    """
    gen = _get_rng(rng)
    img = image.convert("RGB")
    w, h = img.size

    top_text = _SAMPLE_MEME_TOP_TEXTS[int(gen.integers(0, len(_SAMPLE_MEME_TOP_TEXTS)))]
    bottom_text = _SAMPLE_MEME_BOTTOM_TEXTS[
        int(gen.integers(0, len(_SAMPLE_MEME_BOTTOM_TEXTS)))
    ]
    font_size = max(12, int(min(w, h) * float(gen.uniform(0.06, 0.095))))
    font = _load_font(font_size)

    style = int(gen.integers(0, 2))
    if style == 0:
        # Style A: White or dark top caption bar + cropped/fitted image below
        bar_h = max(24, int(h * float(gen.uniform(0.16, 0.24))))
        dark_mode = bool(gen.random() < 0.35)
        bg = (22, 24, 28) if dark_mode else (248, 248, 250)
        fg = (245, 245, 248) if dark_mode else (18, 18, 22)

        canvas = Image.new("RGB", (w, h), bg)
        inner_h = max(16, h - bar_h)
        resized = img.resize((w, inner_h), resample=Image.Resampling.BICUBIC)
        canvas.paste(resized, (0, bar_h))

        draw = ImageDraw.Draw(canvas)
        draw.text((max(8, int(w * 0.05)), max(4, int(bar_h * 0.28))), top_text, font=font, fill=fg)
        # Subtle divider line
        divider = (55, 58, 66) if dark_mode else (215, 218, 224)
        draw.line([(0, bar_h - 1), (w, bar_h - 1)], fill=divider, width=1)
        return canvas

    # Style B: Outlined text directly overlaid at top & bottom of image
    canvas = img.copy()
    draw = ImageDraw.Draw(canvas)
    pad_x = max(8, int(w * 0.06))
    _draw_outlined_text(draw, (pad_x, max(6, int(h * 0.04))), top_text, font=font)
    _draw_outlined_text(
        draw, (pad_x, max(6, int(h * 0.84))), bottom_text, font=font
    )
    return canvas


def synthesize_screenshot_frame(
    image: Image.Image,
    rng: np.random.Generator | int | None = None,
) -> Image.Image:
    """Wrap an image inside a realistic mobile/social app screenshot chrome.

    Adds status bar, header handle bar, side margins, and bottom action/caption bar
    while preserving exact `(width, height)`.
    """
    gen = _get_rng(rng)
    img = image.convert("RGB")
    w, h = img.size

    dark_mode = bool(gen.random() < 0.5)
    bg = (16, 18, 22) if dark_mode else (250, 250, 252)
    chrome_bg = (24, 27, 33) if dark_mode else (240, 242, 246)
    fg = (235, 238, 242) if dark_mode else (24, 26, 30)
    muted = (138, 145, 158) if dark_mode else (110, 118, 130)
    accent = (58, 134, 255)

    canvas = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(canvas)

    status_h = max(12, int(h * 0.06))
    header_h = max(18, int(h * 0.10))
    footer_h = max(24, int(h * 0.15))
    margin_x = max(2, int(w * float(gen.uniform(0.015, 0.05))))

    top_y = status_h + header_h
    media_h = max(24, h - top_y - footer_h)
    media_w = max(24, w - 2 * margin_x)

    # Status bar
    draw.rectangle([0, 0, w, status_h], fill=chrome_bg)
    small_font = _load_font(max(9, int(status_h * 0.65)))
    draw.text((max(6, margin_x), max(1, int(status_h * 0.12))), "9:41", font=small_font, fill=fg)
    # Battery icon on top-right
    batt_w = max(12, int(w * 0.06))
    batt_h = max(6, int(status_h * 0.45))
    bx2 = w - max(6, margin_x)
    bx1 = bx2 - batt_w
    by1 = max(2, (status_h - batt_h) // 2)
    draw.rectangle([bx1, by1, bx2, by1 + batt_h], outline=fg, width=1)
    draw.rectangle([bx1 + 2, by1 + 2, bx2 - 3, by1 + batt_h - 2], fill=fg)

    # App header bar with avatar + handle
    draw.rectangle([0, status_h, w, top_y], fill=bg)
    avatar_r = max(5, int(header_h * 0.30))
    ax = margin_x + avatar_r + 2
    ay = status_h + header_h // 2
    draw.ellipse([ax - avatar_r, ay - avatar_r, ax + avatar_r, ay + avatar_r], fill=accent)
    handle = _SAMPLE_HANDLES[int(gen.integers(0, len(_SAMPLE_HANDLES)))]
    header_font = _load_font(max(10, int(header_h * 0.42)))
    draw.text((ax + avatar_r + 6, status_h + max(2, int(header_h * 0.24))), handle, font=header_font, fill=fg)

    # Paste embedded media viewport
    embedded = img.resize((media_w, media_h), resample=Image.Resampling.BICUBIC)
    canvas.paste(embedded, (margin_x, top_y))

    # Footer engagement icons & caption line
    foot_y = top_y + media_h
    draw.rectangle([0, foot_y, w, h], fill=chrome_bg)
    icon_r = max(4, int(footer_h * 0.14))
    for i in range(3):
        cx = margin_x + icon_r + 4 + i * (icon_r * 3 + 6)
        cy = foot_y + max(icon_r + 3, int(footer_h * 0.30))
        draw.ellipse([cx - icon_r, cy - icon_r, cx + icon_r, cy + icon_r], outline=fg, width=1)
    draw.text(
        (margin_x + 4, foot_y + max(10, int(footer_h * 0.56))),
        "Liked by 1,248 others  •  2h ago",
        font=small_font,
        fill=muted,
    )
    return canvas


def _solve_perspective_coeffs(
    src_pts: list[tuple[float, float]],
    dst_pts: list[tuple[float, float]],
) -> tuple[float, ...]:
    """Solve 8-coefficient perspective transform mapping dst -> src for Pillow."""
    matrix = []
    rhs = []
    for (sx, sy), (dx, dy) in zip(src_pts, dst_pts):
        matrix.append([dx, dy, 1.0, 0.0, 0.0, 0.0, -sx * dx, -sx * dy])
        rhs.append(sx)
        matrix.append([0.0, 0.0, 0.0, dx, dy, 1.0, -sy * dx, -sy * dy])
        rhs.append(sy)
    coeffs = np.linalg.solve(np.asarray(matrix, dtype=np.float64), np.asarray(rhs, dtype=np.float64))
    return tuple(float(c) for c in coeffs)


def simulate_camera_of_screen(
    image: Image.Image,
    rng: np.random.Generator | int | None = None,
    moire_strength_range: tuple[float, float] = (0.04, 0.18),
    subpixel_strength_range: tuple[float, float] = (0.03, 0.12),
    glare_strength_range: tuple[float, float] = (0.05, 0.25),
    perspective_jitter: float = 0.06,
    defocus_blur_range: tuple[float, float] = (0.3, 1.5),
    white_balance_shift: float = 0.12,
    sensor_noise_std: float = 0.015,
) -> Image.Image:
    """Simulate taking a phone/DSLR photo of a digital display (re-photography).

    Applies:
      1. RGB subpixel grid attenuation (LCD/OLED vertical stripe pitch)
      2. Sinusoidal chromatic moiré interference pattern
      3. Specular screen glare gradient across display glass
      4. Slight 3D perspective keystone warp (zoomed slightly so no black borders appear)
      5. Optical Gaussian defocus blur
      6. Camera white-balance color-temperature shift + sensor shot noise

    Preserves exact `(width, height)` and RGB mode.
    """
    gen = _get_rng(rng)
    img = image.convert("RGB")
    w, h = img.size

    arr = pil_to_float_rgb(img)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, dtype=np.float32),
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )

    # 1. RGB subpixel grid attenuation (vertical R/G/B subpixel pitch + horizontal scanline)
    subpixel_strength = float(gen.uniform(subpixel_strength_range[0], subpixel_strength_range[1]))
    pixel_pitch = float(gen.uniform(2.5, 4.5))
    x_px = np.arange(w, dtype=np.float32)[None, :]
    y_px = np.arange(h, dtype=np.float32)[:, None]
    scanline = 1.0 - 0.5 * subpixel_strength * (0.5 + 0.5 * np.cos(2.0 * np.pi * y_px / pixel_pitch))
    for ch in range(3):
        phase = (2.0 * np.pi / 3.0) * ch
        sub_grid = 1.0 - subpixel_strength * (
            0.5 + 0.5 * np.cos(2.0 * np.pi * x_px / pixel_pitch + phase)
        )
        arr[:, :, ch] *= sub_grid * scanline

    # 2. Dual-frequency sinusoidal chromatic moiré interference
    moire_amp = float(gen.uniform(moire_strength_range[0], moire_strength_range[1]))
    freq1 = float(gen.uniform(14.0, 38.0))
    freq2 = float(gen.uniform(16.0, 42.0))
    theta1 = float(gen.uniform(0.0, np.pi))
    theta2 = theta1 + float(gen.uniform(0.15, 0.95))
    base_phase = float(gen.uniform(0.0, 2.0 * np.pi))

    u1 = xx * np.cos(theta1) + yy * np.sin(theta1)
    u2 = xx * np.cos(theta2) + yy * np.sin(theta2)
    for ch in range(3):
        ch_shift = ch * float(gen.uniform(0.25, 0.55))
        wave = 0.5 * np.sin(2.0 * np.pi * freq1 * u1 + base_phase + ch_shift) + 0.5 * np.sin(
            2.0 * np.pi * freq2 * u2 - base_phase + 0.7 * ch_shift
        )
        arr[:, :, ch] = arr[:, :, ch] * (1.0 + moire_amp * wave)

    # 3. Specular screen glare gradient (off-axis soft glossy highlight + diagonal reflection band)
    glare_amp = float(gen.uniform(glare_strength_range[0], glare_strength_range[1]))
    gx = float(gen.uniform(0.1, 0.9))
    gy = float(gen.uniform(0.1, 0.9))
    sigma_x = float(gen.uniform(0.22, 0.55))
    sigma_y = float(gen.uniform(0.22, 0.55))
    radial_glare = np.exp(-(((xx - gx) / sigma_x) ** 2 + ((yy - gy) / sigma_y) ** 2))
    angle = float(gen.uniform(0.0, np.pi))
    band_proj = (xx - 0.5) * np.cos(angle) + (yy - 0.5) * np.sin(angle)
    linear_glare = np.clip(0.5 + band_proj, 0.0, 1.0) ** 2
    glare = glare_amp * (0.65 * radial_glare + 0.35 * linear_glare)
    arr = arr + glare[:, :, None]

    # 4. White-balance shift & slight display-ambient contrast lift + sensor noise
    wb_gains = np.array(
        [
            1.0 + float(gen.uniform(-white_balance_shift, white_balance_shift)),
            1.0 + float(gen.uniform(-0.35 * white_balance_shift, 0.35 * white_balance_shift)),
            1.0 + float(gen.uniform(-white_balance_shift, white_balance_shift)),
        ],
        dtype=np.float32,
    )
    ambient_lift = float(gen.uniform(0.01, 0.04))
    arr = arr * wb_gains[None, None, :] + ambient_lift
    if sensor_noise_std > 0:
        arr = arr + gen.normal(0.0, sensor_noise_std, size=arr.shape).astype(np.float32)

    warped = float_rgb_to_pil(arr)

    # 5. Perspective keystone warp (sample inside [0, w] x [0, h] so output stays border-free)
    if perspective_jitter > 0.0 and min(w, h) >= 32:
        max_dx = w * perspective_jitter
        max_dy = h * perspective_jitter
        src_pts = [
            (float(gen.uniform(0.0, max_dx)), float(gen.uniform(0.0, max_dy))),
            (w - float(gen.uniform(0.0, max_dx)), float(gen.uniform(0.0, max_dy))),
            (w - float(gen.uniform(0.0, max_dx)), h - float(gen.uniform(0.0, max_dy))),
            (float(gen.uniform(0.0, max_dx)), h - float(gen.uniform(0.0, max_dy))),
        ]
        dst_pts = [(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))]
        coeffs = _solve_perspective_coeffs(src_pts, dst_pts)
        warped = warped.transform(
            (w, h),
            Image.Transform.PERSPECTIVE,
            coeffs,
            resample=Image.Resampling.BICUBIC,
        )

    # 6. Camera optical defocus blur
    blur_radius = float(gen.uniform(defocus_blur_range[0], defocus_blur_range[1]))
    if blur_radius > 0.05:
        warped = warped.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    return warped


class ImaCheckAugmentationPipeline:
    """Configurable domain augmentation pipeline that keeps media_type labels consistent."""

    def __init__(self, config: AugmentationConfig | None = None) -> None:
        self.config = config or AugmentationConfig()

    def __call__(
        self,
        image: Image.Image,
        media_type: int = 0,
        rng: np.random.Generator | int | None = None,
    ) -> Tuple[Image.Image, int]:
        """Apply realistic social/UI/meme/re-photography augmentations.

        Returns `(augmented_image, updated_media_type_index)`.
        """
        gen = _get_rng(rng)
        img = image.convert("RGB")
        current_media_type = int(media_type)
        cfg = self.config

        # Mutually exclusive structural domain transforms on photos
        roll = float(gen.random())
        if roll < cfg.meme_overlay_prob:
            img = synthesize_meme_overlay(img, rng=gen)
            current_media_type = MEDIA_TYPE_TO_INDEX["meme_text"]
        elif roll < cfg.meme_overlay_prob + cfg.screenshot_frame_prob:
            img = synthesize_screenshot_frame(img, rng=gen)
            current_media_type = MEDIA_TYPE_TO_INDEX["screenshot_ui"]

        # Optional physical camera-of-screen re-photography (can happen to photos, memes, or UI!)
        if float(gen.random()) < cfg.camera_rephoto_prob:
            img = simulate_camera_of_screen(
                img,
                rng=gen,
                moire_strength_range=cfg.moire_strength_range,
                subpixel_strength_range=cfg.subpixel_strength_range,
                glare_strength_range=cfg.glare_strength_range,
                perspective_jitter=cfg.perspective_jitter,
                defocus_blur_range=cfg.defocus_blur_range,
                white_balance_shift=cfg.white_balance_shift,
                sensor_noise_std=cfg.sensor_noise_std,
            )
            current_media_type = MEDIA_TYPE_TO_INDEX["photo_of_screen"]

        # Social media compression / resize degradation
        if float(gen.random()) < cfg.social_compression_prob:
            img = apply_social_media_compression(
                img,
                rng=gen,
                min_passes=cfg.social_min_passes,
                max_passes=cfg.social_max_passes,
                jpeg_quality_range=cfg.jpeg_quality_range,
                webp_quality_range=cfg.webp_quality_range,
                downscale_ratio_range=cfg.downscale_ratio_range,
            )

        return img, current_media_type
