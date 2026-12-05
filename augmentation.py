"""Seeded classical background/appearance augmentation, cached by source parent."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageOps
from skimage import data as example_data
from skimage.color import hsv2rgb, rgb2hsv

from config import SEED, ROOT, PHONE_HOLDOUT
from features import FEATURE_VERSION, describe, foreground_mask, open_rgb

AUGMENTATION_VERSION = "shared-mask-bg-hue15-sv25-blur1.5-scale40-100-v1"


def photo_backgrounds(folder: Path | None = None) -> tuple[list[Image.Image], list[dict]]:
    """Load dedicated background photos, never user holdouts or fruit Test images."""
    images, sources = [], []
    if folder is not None:
        selected = folder.resolve()
        for protected in (PHONE_HOLDOUT.resolve(), (ROOT / "data/web_holdout").resolve()):
            if selected == protected or selected in protected.parents or protected in selected.parents:
                raise ValueError("Phone/web holdout photos cannot supply training backgrounds")
        for file in sorted(folder.rglob("*")):
            if file.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                images.append(open_rgb(file))
                sources.append({"name": str(file.resolve()), "sha256": hashlib.sha256(file.read_bytes()).hexdigest(), "license": "user-supplied background"})
        if not images:
            raise ValueError("The background folder contains no readable photographic backgrounds.")
    else:
        # Actual photographic textures, not generated noise. These are CC0 sample
        # photographs documented by scikit-image; no fruit labels or holdouts enter.
        for name in ("grass", "gravel"):
            array = getattr(example_data, name)()
            image = Image.fromarray(array).convert("RGB")
            images.append(image)
            sources.append({"name": f"skimage.data.{name}", "sha256": hashlib.sha256(np.asarray(image).tobytes()).hexdigest(),
                            "license": "CC0", "source": "https://scikit-image.org/docs/stable/api/skimage.data.html"})
    return images, sources


def cutout(image: Image.Image) -> tuple[Image.Image, Image.Image, bool]:
    """Segment a studio fruit using the SAME HSV mask as features.describe."""
    rgb = np.asarray(image.convert("RGB"))
    binary = foreground_mask(rgb.astype(np.float32) / 255).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fallback = not contours
    mask = np.zeros(binary.shape, np.uint8)
    if contours:
        cv2.drawContours(mask, [max(contours, key=cv2.contourArea)], -1, 255, cv2.FILLED)
        fallback = mask.mean() / 255 < .005
    if fallback:
        # Preserve an explicitly logged central cutout rather than silently drop
        # a label. Dataset studio fruits normally have a clear nonwhite outline.
        border = max(1, min(mask.shape) // 20)
        mask[border:-border, border:-border] = 255
    x, y, w, h = cv2.boundingRect(mask)
    return Image.fromarray(rgb[y:y + h, x:x + w]), Image.fromarray(mask[y:y + h, x:x + w]), fallback


def augmented_copies(image: Image.Image, parent_key: str, backgrounds: list[Image.Image], copies: int = 5):
    """Return five source-linked scenes with fixed ranges and recorded parameters."""
    seed = int.from_bytes(hashlib.sha256(f"{SEED}:{parent_key}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    fruit, alpha, fallback = cutout(image)
    result, records = [], []
    frame = 100
    for copy in range(copies):
        hue = float(rng.uniform(-15, 15))  # Degrees, not OpenCV half-degree bins.
        saturation, brightness = rng.uniform(.75, 1.25, 2)
        hsv = rgb2hsv(np.asarray(fruit).astype(np.float32) / 255)
        hsv[..., 0] = (hsv[..., 0] + hue / 360) % 1
        hsv[..., 1] = np.clip(hsv[..., 1] * saturation, 0, 1)
        hsv[..., 2] = np.clip(hsv[..., 2] * brightness, 0, 1)
        changed = Image.fromarray(np.uint8(np.clip(hsv2rgb(hsv) * 255, 0, 255)))
        scale = float(rng.uniform(.4 + .6 * copy / copies, .4 + .6 * (copy + 1) / copies))
        factor = frame * scale / max(fruit.size)
        size = (max(1, round(fruit.width * factor)), max(1, round(fruit.height * factor)))
        changed = changed.resize(size, Image.Resampling.LANCZOS)
        opacity = alpha.resize(size, Image.Resampling.LANCZOS)
        if copy % 2 == 0:
            background_id = int(rng.integers(len(backgrounds)))
            photo = backgrounds[background_id]
            edge = int(rng.integers(min(photo.size) // 3, min(photo.size) + 1))
            x = int(rng.integers(0, photo.width - edge + 1)); y = int(rng.integers(0, photo.height - edge + 1))
            canvas = photo.crop((x, y, x + edge, y + edge)).resize((frame, frame), Image.Resampling.LANCZOS)
            if rng.random() < .5:
                canvas = ImageOps.mirror(canvas)
            background_type = "real photo"
        else:
            background_id = None
            canvas = Image.new("RGB", (frame, frame), tuple(int(v) for v in rng.integers(0, 256, 3)))
            background_type = "solid color"
        tx = int(rng.integers(0, frame - size[0] + 1)); ty = int(rng.integers(0, frame - size[1] + 1))
        canvas.paste(changed, (tx, ty), opacity)
        sigma = float(rng.uniform(0, 1.5))
        canvas = canvas.filter(ImageFilter.GaussianBlur(sigma))
        result.append(canvas)
        records.append({"copy": copy + 1, "hue_degrees": hue, "saturation_factor": float(saturation),
                        "brightness_factor": float(brightness), "blur_sigma": sigma, "scale_longest_side": scale,
                        "translation": [tx, ty], "background": background_type, "background_id": background_id,
                        "mask_fallback": fallback})
    return result, records


def build_bank(table, original_features: np.ndarray, cache: Path, copies=5, workers=4,
               background_folder: Path | None = None, preview: Path | None = None,
               previous_bank: Path | None = None, previous_table=None) -> tuple[Path, dict]:
    """Cache [parent, original+copies, 644]; split indices always refer to parents."""
    backgrounds, sources = photo_backgrounds(background_folder)
    payload = {"version": AUGMENTATION_VERSION, "feature_version": FEATURE_VERSION, "copies": copies,
               "parents": table.sha256.tolist(), "sources": sources, "seed": SEED}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"augmented_{digest[:16]}.npy"; metadata = path.with_suffix(".json")
    if metadata.exists() and path.exists():
        return path, json.loads(metadata.read_text())
    bank = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                   shape=(len(table), copies + 1, original_features.shape[1]))
    previous = np.load(previous_bank, mmap_mode="r", allow_pickle=False) if previous_bank and previous_bank.exists() else None
    if previous is not None:
        prior_info = json.loads(previous_bank.with_suffix(".json").read_text())
        if (previous.shape[1] != copies + 1 or prior_info.get("version") != AUGMENTATION_VERSION or
                prior_info.get("sources") != sources or prior_info.get("feature_version") != FEATURE_VERSION):
            raise ValueError("Previous augmentation cache has a different policy or background set; rebuild from original Training images")
    old_ids = {sha: i for i, sha in enumerate(previous_table.sha256)} if previous is not None and previous_table is not None else {}
    fallback_count = 0; preview_rows = []

    def make(item):
        i, row = item
        if row.sha256 in old_ids:
            return i, previous[old_ids[row.sha256]].copy(), None, []
        image = open_rgb(row.path)
        images, parameters = augmented_copies(image, row.sha256, backgrounds, copies)
        features = np.stack([original_features[i], *[describe(augmented)[0] for augmented in images]])
        return i, features, ([image.resize((100, 100)), *images] if i < 6 else None), parameters

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, values, images, parameters in pool.map(make, enumerate(table.itertuples(index=False))):
            bank[i] = values
            fallback_count += bool(parameters and parameters[0]["mask_fallback"])
            if images:
                preview_rows.append(images)
            if (i + 1) % 2000 == 0:
                print(f"Augmentation cache: {i + 1:,}/{len(table):,} parents", flush=True)
    bank.flush(); del bank
    info = {**{k: v for k, v in payload.items() if k != "parents"}, "fingerprint": digest,
            "parent_images": len(table), "augmented_copies": len(table) * copies,
            "effective_training_rows": len(table) * (copies + 1), "mask_fallback_parents": fallback_count,
            "bank_path": str(path.resolve()), "shape": [len(table), copies + 1, original_features.shape[1]],
            "leakage_rule": "fit() expands only the source-parent IDs present in its own purged Training fold; validation sees originals only."}
    metadata.write_text(json.dumps(info, indent=2), encoding="utf-8")
    if preview and preview_rows:
        sheet = Image.new("RGB", (100 * (copies + 1), 100 * len(preview_rows)), "white")
        for row, images in enumerate(preview_rows):
            for column, image in enumerate(images):
                sheet.paste(image, (column * 100, row * 100))
        sheet.save(preview)
    return path, info
