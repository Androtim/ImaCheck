#!/usr/bin/env python3
"""Generate 3 real high-craft 16:9 forensic test specimens for ImaCheck Inspector."""
import io
import json
import os
import struct
import urllib.request
import zlib
from PIL import Image, ImageDraw, ImageFont, ImageOps

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "public", "samples")
os.makedirs(OUT_DIR, exist_ok=True)

SPECIMEN_01_SRC = (
    "/home/antigravity/.gemini/jetski/brain/v1/default/"
    "jetski_remote_agents_3p_devbox/a4d9ab58-420a-49ad-809d-a045b8b872ae/"
    "specimen_c2pa_ai_1798622202020.jpg"
)
OPENFAKE_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=ComplexDataLab/OpenFake&config=core&split=test&offset=0&length=20"
)


def png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def inject_png_chunks(png_bytes: bytes, extra_chunks: list[tuple[bytes, bytes]]) -> bytes:
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    out = bytearray(png_bytes[:8])
    pos = 8
    inserted = False
    while pos < len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        ctype = png_bytes[pos + 4 : pos + 8]
        chunk_end = pos + 12 + length
        out.extend(png_bytes[pos:chunk_end])
        if ctype == b"IHDR" and not inserted:
            for ec_type, ec_data in extra_chunks:
                out.extend(png_chunk(ec_type, ec_data))
            inserted = True
        pos = chunk_end
    return bytes(out)


def make_jumbf_c2pa_box() -> bytes:
    payload = (
        b"c2pa.manifest\x00"
        b"c2pa.ai_generated\x00"
        b"http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia\x00"
        b"claim_generator: ComfyUI / FLUX.1-dev\x00"
        b"signer: ImaCheck Specimen CA (C2PA 2.2 Test)\x00"
        b"timestamp: 2026-03-14T09:42:00Z\x00"
    )
    inner_c2ma = struct.pack(">I", 8 + len(payload)) + b"c2ma" + payload
    outer_jumb = struct.pack(">I", 8 + len(inner_c2ma)) + b"jumb" + inner_c2ma
    return outer_jumb


def build_specimen_c2pa_ai():
    with Image.open(SPECIMEN_01_SRC) as src:
        rgb = src.convert("RGB")
        fitted = ImageOps.fit(rgb, (1200, 675), method=Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    fitted.save(buf, format="PNG", optimize=True)
    raw_png = buf.getvalue()

    cabx_data = make_jumbf_c2pa_box()
    text_params = (
        b"parameters\x00"
        b"Sunlit brutalist concrete museum atrium with warm travertine shafts of light\n"
        b"Steps: 28, Sampler: Euler, CFG scale: 3.5, Model: FLUX.1-dev, Generator: ComfyUI"
    )
    text_sw = b"Software\x00ComfyUI"
    final_png = inject_png_chunks(
        raw_png,
        [(b"caBX", cabx_data), (b"tEXt", text_params), (b"tEXt", text_sw)],
    )
    out_path = os.path.join(OUT_DIR, "specimen-c2pa-ai.png")
    with open(out_path, "wb") as f:
        f.write(final_png)
    print(f"Wrote {out_path} ({len(final_png)} bytes, 1200x675)")


def build_specimen_real_photo():
    req = urllib.request.Request(
        OPENFAKE_ROWS_URL,
        headers={"User-Agent": "ImaCheck-SpecimenBuilder/2.0"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    rows = data.get("rows", [])
    chosen_url = None
    best_score = -1

    for item in rows:
        row = item.get("row", {})
        label = str(row.get("label", "")).lower()
        if label != "real":
            continue
        img_info = row.get("image") or {}
        src_url = img_info.get("src")
        w = int(img_info.get("width") or 0)
        h = int(img_info.get("height") or 0)
        if not src_url or w < 400 or h < 300:
            continue
        # Prefer high-res landscape photographs matching 16:9 cleanly
        aspect = w / max(1, h)
        score = (w * h) * (1.5 if 1.2 <= aspect <= 2.0 else 0.7)
        if score > best_score:
            best_score = score
            chosen_url = src_url

    if not chosen_url:
        raise RuntimeError("No real photograph found in OpenFake test slice.")

    img_req = urllib.request.Request(
        chosen_url,
        headers={"User-Agent": "ImaCheck-SpecimenBuilder/2.0"},
    )
    with urllib.request.urlopen(img_req, timeout=25) as img_resp:
        img_bytes = img_resp.read()

    with Image.open(io.BytesIO(img_bytes)) as src:
        rgb = src.convert("RGB")
        fitted = ImageOps.fit(rgb, (1200, 675), method=Image.Resampling.LANCZOS)

    exif = fitted.getexif()
    exif[271] = "Leica Camera AG"
    exif[272] = "LEICA Q3"
    exif[305] = "Leica FOTOS 4.2"
    exif[306] = "2026:03:14 17:48:22"

    out_path = os.path.join(OUT_DIR, "specimen-real-photo.jpg")
    fitted.save(out_path, format="JPEG", quality=92, subsampling=0, exif=exif.tobytes())
    print(f"Wrote {out_path} ({os.path.getsize(out_path)} bytes, 1200x675) from OpenFake real photo")


def load_font(size: int, bold: bool = False):
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def load_mono_font(size: int):
    for path in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    ]:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def build_specimen_ui_meme():
    W, H = 1280, 720
    img = Image.new("RGB", (W, H), (246, 245, 240))
    draw = ImageDraw.Draw(img)

    # Outer editorial browser/interface frame
    draw.rectangle([48, 44, W - 48, H - 44], fill=(255, 255, 255), outline=(21, 21, 19), width=3)
    draw.rectangle([48, 44, W - 48, 124], fill=(21, 21, 19))

    font_xl = load_font(48, bold=True)
    font_lg = load_font(28, bold=True)
    font_md = load_font(24, bold=False)
    font_mono = load_mono_font(20)
    font_mono_sm = load_mono_font(18)

    draw.text((88, 72), "EDITORIAL DISPATCH  //  SCREENSHOT & TEXT SPECIMEN", fill=(246, 245, 240), font=font_mono)
    draw.text((W - 240, 72), "SPECIMEN 03", fill=(169, 165, 155), font=font_mono)

    draw.text((88, 166), "SCREENSHOTS & MEMES HAVE NO", fill=(21, 21, 19), font=font_xl)
    draw.text((88, 228), "CAMERA SENSOR NOISE.", fill=(184, 51, 32), font=font_xl)

    draw.line([(88, 304), (W - 88, 304)], fill=(21, 21, 19), width=3)

    # Flat UI callout box with crisp vector geometry
    draw.rectangle([88, 340, W - 88, 512], fill=(236, 234, 226), outline=(194, 189, 176), width=2)
    draw.text((120, 368), "RENDERED UI CHROME + OVERLAID VECTOR TYPOGRAPHY", fill=(21, 21, 19), font=font_lg)
    draw.text(
        (120, 418),
        "Solid software fills and razor-sharp glyph edges lack natural optical grain.",
        fill=(94, 91, 83),
        font=font_md,
    )
    draw.text(
        (120, 456),
        "ImaCheck flags this media class so statistical scores are read conservatively.",
        fill=(94, 91, 83),
        font=font_md,
    )

    # Bottom status pills inside the screenshot specimen
    draw.rectangle([88, 554, 430, 628], fill=(21, 21, 19))
    draw.text((120, 580), "CLASS: SCREENSHOT / UI", fill=(246, 245, 240), font=font_mono)

    draw.rectangle([454, 554, W - 88, 628], fill=(246, 245, 240), outline=(21, 21, 19), width=2)
    draw.text((488, 580), "NO C2PA · CALIBRATED UNCERTAINTY TEST", fill=(94, 91, 83), font=font_mono_sm)

    out_path = os.path.join(OUT_DIR, "specimen-ui-meme.png")
    img.save(out_path, format="PNG", optimize=True)
    print(f"Wrote {out_path} ({os.path.getsize(out_path)} bytes, 1280x720)")


if __name__ == "__main__":
    build_specimen_c2pa_ai()
    build_specimen_real_photo()
    build_specimen_ui_meme()
