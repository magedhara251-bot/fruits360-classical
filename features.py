"""Small, deterministic, handcrafted image descriptors. No learned image encoder."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog

IMAGE_SIZE = 32
FEATURE_BLOCKS = {"HSV color": (0, 128), "HOG texture": (128, 452), "RGB pixels": (452, 644)}
FEATURE_VERSION = "hsv8x4x4-hog32-rgb8-v1"


def foreground_mask(rgb: np.ndarray, hsv: np.ndarray | None = None) -> np.ndarray:
    """Return the shared near-white-background mask for normalized RGB pixels."""
    hsv = rgb2hsv(rgb) if hsv is None else hsv
    return (hsv[..., 1] > .08) | (hsv[..., 2] < .92)


def open_rgb(source: str | Path | bytes) -> Image.Image:
    """Decode fully, apply EXIF orientation, and return a detached RGB image."""
    handle = io.BytesIO(source) if isinstance(source, bytes) else source
    with Image.open(handle) as image:
        image.load()  # Truncated or corrupt images must fail here, not at inference.
        return ImageOps.exif_transpose(image).convert("RGB")


def describe(image: Image.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return 644 features, an 8x8 RGB fingerprint, and a 64-bit difference hash."""
    rgb = np.asarray(image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS), dtype=np.float32) / 255
    hsv = rgb2hsv(rgb)
    # Exclude the nearly white background where possible; fall back for white fruits.
    foreground = foreground_mask(rgb, hsv)
    points = hsv[foreground] if foreground.sum() >= 20 else hsv.reshape(-1, 3)
    hist = np.histogramdd(points, bins=(8, 4, 4), range=((0, 1), (0, 1), (0, 1)))[0].ravel()
    hist = np.sqrt(hist / max(hist.sum(), 1))
    texture = hog(rgb2gray(rgb), orientations=9, pixels_per_cell=(8, 8),
                  cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True)
    thumbnail = np.asarray(image.resize((8, 8), Image.Resampling.LANCZOS), dtype=np.float32).ravel() / 255
    # Give each descriptor family equal initial L2 weight before global standardization.
    blocks = [hist, texture, thumbnail]
    vector = np.concatenate([b / max(np.linalg.norm(b), 1e-12) for b in blocks]).astype(np.float32)
    gray = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    dhash = (gray[:, 1:] > gray[:, :-1]).ravel()
    return vector, thumbnail, dhash


def extract(source: str | Path | bytes) -> np.ndarray:
    """Extract exactly the same features for training and dashboard uploads."""
    return describe(open_rgb(source))[0]
