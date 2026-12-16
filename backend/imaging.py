"""Decode uploads once and derive bounded, metadata-free display images."""

from contextlib import nullcontext
from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps
from werkzeug.exceptions import RequestEntityTooLarge

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
LARGE_IMAGE_PIXELS = 4_000_000
DISPLAY_SIZE = 512
FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}
MIME_TYPES = {"JPEG": "image/jpeg", "PNG": "image/png"}
OVERLAY_OPACITY = 0.55


@dataclass(frozen=True)
class Scan:
    model_input: np.ndarray
    display: Image.Image
    format: str
    dimensions: tuple[int, int]
    size: int


def prepare_scan(upload, expected_format, *, before_large_decode=None):
    if upload.mimetype not in ("", "application/octet-stream", MIME_TYPES[expected_format]):
        raise ValueError("Image MIME type mismatch")
    data = upload.stream.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise RequestEntityTooLarge()
    with Image.open(BytesIO(data), formats=[expected_format]) as image:
        if image.width * image.height > MAX_IMAGE_PIXELS or getattr(image, "n_frames", 1) != 1:
            raise ValueError("Unsupported image dimensions or frame count")
        pixels = image.width * image.height
        image.verify()

    if pixels > LARGE_IMAGE_PIXELS and before_large_decode is not None:
        before_large_decode()

    with Image.open(BytesIO(data), formats=[expected_format]) as image:
        ImageOps.exif_transpose(image, in_place=True)
        rgb_source = nullcontext(image) if image.mode == "RGB" else image.convert("RGB")
        with rgb_source as rgb:
            dimensions = rgb.size
            with rgb.resize((224, 224)) as model_image:
                model_input = np.asarray(model_image, dtype=np.float32)[np.newaxis, ...]
            rgb.thumbnail((DISPLAY_SIZE, DISPLAY_SIZE), Image.Resampling.LANCZOS)
            # A new image strips inherited EXIF, text chunks and color profile.
            display = Image.frombytes("RGB", rgb.size, rgb.tobytes())
    return Scan(model_input, display, expected_format, dimensions, len(data))


def image_bytes(image, format="PNG"):
    with BytesIO() as buffer:
        image.save(buffer, format, **({"quality": 90} if format == "JPEG" else {}))
        return buffer.getvalue()


def heatmap_images(heatmap, display):
    field = Image.fromarray(heatmap.astype(np.float32))
    values = np.clip(np.asarray(field.resize(display.size, Image.Resampling.BILINEAR)), 0, 1)
    # Sequential palette with transparent zero influence.
    stops = (0.0, 0.35, 0.7, 1.0)
    palette = ((22, 39, 109), (36, 109, 170), (224, 93, 52), (255, 236, 140))
    channels = [np.interp(values, stops, channel) for channel in zip(*palette)]
    rgba = np.stack([*channels, values * 255], axis=-1).astype(np.uint8)
    heatmap_png = image_bytes(Image.fromarray(rgba))
    rgba[..., 3] = (rgba[..., 3] * OVERLAY_OPACITY).astype(np.uint8)
    overlay = Image.alpha_composite(display.convert("RGBA"), Image.fromarray(rgba)).convert("RGB")
    return heatmap_png, image_bytes(overlay, "JPEG")
