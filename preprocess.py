"""Optional classical foreground segmentation for uploads/external photos only."""
from __future__ import annotations

from threading import Lock

import cv2
import numpy as np
from PIL import Image

from config import SEED

_GRABCUT_LOCK = Lock()


def mask_size_warning(fraction: float | None) -> str | None:
    """Warn on the requested strict <10% or >95% retained-pixel boundaries."""
    if fraction is not None and (fraction < .10 or fraction > .95):
        return f"Segmentation mask keeps {fraction:.1%} of pixels (expected 10–95%); the isolation may be unreliable."
    return None


def _largest_object(mask: np.ndarray) -> np.ndarray:
    """Select one large component, mildly favoring an object near the image center."""
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if count <= 1:
        return np.zeros_like(mask, dtype=bool)
    height, width = mask.shape
    distance = np.linalg.norm((centers[1:] - [width / 2, height / 2]) / [width, height], axis=1)
    scores = stats[1:, cv2.CC_STAT_AREA] / (1 + distance)
    return labels == (1 + int(np.argmax(scores)))


def isolate_fruit(image: Image.Image, max_edge: int = 512) -> tuple[Image.Image, dict]:
    """Use border color + GrabCut, crop foreground, square-pad and whiten background.

    This detects a foreground object, not fruit semantics. A single prominent fruit
    contrasting with the border works best. Unreliable/empty masks return the original
    image with an explicit fallback status. No model or training image is modified.
    """
    original = image.convert("RGB")
    working = original.copy(); working.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    rgb = np.asarray(working).copy()
    height, width = rgb.shape[:2]
    details = {"status": "fallback", "method": "classical border color + GrabCut",
               "input_size": list(original.size), "detection_size": [width, height],
               "foreground_fraction": None, "crop_box": None, "mask_warning": None}

    def fallback(reason):
        return original.copy(), {**details, "mask_warning": mask_size_warning(details["foreground_fraction"]),
                                 "message": reason + " Original image used."}

    if min(height, width) < 16:
        return fallback("Image too small for reliable foreground segmentation.")
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    if np.max(lab.std(axis=(0, 1))) < 2:
        details["foreground_fraction"] = 0.
        return fallback("No reliable foreground contrast detected.")
    band = max(2, int(min(height, width) * .025))
    border = np.zeros((height, width), bool)
    border[:band] = True; border[-band:] = True; border[:, :band] = True; border[:, -band:] = True
    background = np.median(lab[border], axis=0)
    distance = np.linalg.norm(lab - background, axis=2)
    border_dist = distance[border]
    median = np.median(border_dist)
    threshold = float(np.clip(median + 2.5 * np.median(abs(border_dist - median)), 18, 55))
    candidate = (distance > threshold) & ~border
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    candidate = cv2.morphologyEx(candidate.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel)
    candidate = _largest_object(candidate)
    coverage = float(candidate.mean())
    if .005 <= coverage <= .94:
        mask = np.full((height, width), cv2.GC_PR_BGD, dtype=np.uint8)
        probable = cv2.dilate(candidate.astype(np.uint8), kernel, iterations=2).astype(bool)
        sure = cv2.erode(candidate.astype(np.uint8), kernel, iterations=1).astype(bool)
        mask[probable] = cv2.GC_PR_FGD
        mask[sure] = cv2.GC_FGD
        mask[border] = cv2.GC_BGD
        mode, rect = cv2.GC_INIT_WITH_MASK, None
    else:
        # A rectangle is a conservative second initialization when border color is
        # textured. All pixels outside the rectangle are known background.
        mask = np.zeros((height, width), dtype=np.uint8)
        rect = (band, band, width - 2 * band, height - 2 * band)
        mode = cv2.GC_INIT_WITH_RECT
    try:
        with _GRABCUT_LOCK:
            cv2.setRNGSeed(SEED)
            cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), mask, rect,
                        np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64), 3, mode)
        foreground = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    except cv2.error:
        if not .005 <= coverage <= .94:
            return fallback("GrabCut could not separate foreground from background.")
        foreground = candidate
        details["method"] = "classical border-color threshold (GrabCut fallback)"
    foreground = _largest_object(foreground)
    contours, _ = cv2.findContours(foreground.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        details["foreground_fraction"] = 0.
        return fallback("No foreground object found.")
    filled = np.zeros((height, width), np.uint8)
    cv2.drawContours(filled, [max(contours, key=cv2.contourArea)], -1, 1, cv2.FILLED)
    foreground = filled.astype(bool)
    fraction = float(foreground.mean())
    details.update(foreground_fraction=fraction, mask_warning=mask_size_warning(fraction))
    if not .005 <= fraction <= .95:
        return fallback("Foreground mask was too small or covered almost the whole image.")
    x, y, w, h = cv2.boundingRect(filled)
    if min(w, h) < 8:
        return fallback("Foreground object was too small to crop reliably.")
    white = np.full_like(rgb, 255); white[foreground] = rgb[foreground]
    crop = Image.fromarray(white[y:y + h, x:x + w])
    side = max(w, h) + 2 * max(2, int(max(w, h) * .04))
    square = Image.new("RGB", (side, side), "white")
    square.paste(crop, ((side - w) // 2, (side - h) // 2))
    details.update(status="applied", foreground_fraction=fraction, crop_box=[x, y, w, h],
                   message="Foreground cropped, background replaced with white, and centered on a square.")
    return square, details


def prepare_input(image: Image.Image, enabled: bool = False) -> tuple[Image.Image, dict]:
    """Preserve original RGB pixels exactly when preprocessing is switched off."""
    if enabled:
        return isolate_fruit(image)
    return image.convert("RGB"), {"status": "off", "method": "none", "message": "Upload preprocessing is off.",
                                 "foreground_fraction": None, "mask_warning": None}
