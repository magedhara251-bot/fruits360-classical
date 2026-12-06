"""Read-only official Test selection for dashboard demonstrations; never fits a model."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from features import open_rgb


def official_test_catalog(artifacts: Path, classes: list[str], dataset_root: Path | None = None) -> list[dict]:
    """Prefer available official Test files, falling back to the shipped verified sample pool."""
    supported = set(classes)
    rows = []
    manifest = artifacts / "test_manifest.csv"
    if manifest.exists():
        table = pd.read_csv(manifest, keep_default_na=False)
        for row in table.to_dict("records"):
            relative = PurePosixPath(row["relative_path"])
            if len(relative.parts) != 3 or relative.parts[0] != "Test" or relative.parts[1] != row["label"] or row["label"] not in supported:
                continue
            candidates = [Path(row["path"])]
            if dataset_root is not None:
                candidates.insert(0, dataset_root / Path(*relative.parts))
            path = next((file for file in candidates if file.is_file()), None)
            if path is not None:
                rows.append({"path": str(path), "label": row["label"], "relative_path": relative.as_posix(), "sha256": row["sha256"]})
    if rows:
        return rows
    index = artifacts.parent / "data/test_samples/index.json"
    if index.exists():
        for row in json.loads(index.read_text(encoding="utf-8"))["samples"]:
            relative = PurePosixPath(row["relative_path"])
            if relative.parts[:2] != ("Test", row["label"]) or row["label"] not in supported:
                continue
            sample = (index.parent / row["file"]).resolve()
            if sample.is_relative_to(index.parent.resolve()) and sample.is_file():
                rows.append({**row, "path": str(sample)})
    return rows


def random_test_image(catalog: list[dict], previous: str | None = None, rng=None) -> dict:
    """Choose a different Test file, verify its official manifest hash, then decode it."""
    if not catalog:
        raise ValueError("Official Test images are unavailable. Restore the dataset or the bundled Test sample folder.")
    rng = np.random.default_rng() if rng is None else rng
    eligible = [row for row in catalog if row["relative_path"] != previous] or catalog
    # Randomness here is for the live demonstration only, after all models are frozen.
    # No Test image or label is passed to fitting, tuning, scaling or PCA.
    for index in rng.permutation(len(eligible)):
        row = eligible[int(index)]
        try:
            data = Path(row["path"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                continue
            open_rgb(data)
            return {"name": Path(row["relative_path"]).name, "data": data,
                    "label": row["label"], "relative_path": row["relative_path"]}
        except (OSError, ValueError):
            continue
    raise ValueError("No verified, readable official Test image was found.")


def prepare_test_samples(artifacts: Path, destination: Path, per_class: int = 2, seed: int = 42) -> dict:
    """Bundle a seeded, score-independent Test subset for portable demonstrations."""
    import shutil

    table = pd.read_csv(artifacts / "test_manifest.csv", keep_default_na=False)
    destination.mkdir(parents=True, exist_ok=True)
    samples = []
    for label, group in table.groupby("label", sort=True):
        for row in group.sample(n=min(per_class, len(group)), random_state=seed).to_dict("records"):
            relative = PurePosixPath(row["relative_path"])
            if relative.parts[:2] != ("Test", label):
                raise ValueError("Only official Test files may enter the demonstration pool.")
            source = Path(row["path"])
            if hashlib.sha256(source.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError("Test source checksum differs from the frozen manifest.")
            name = f"{len(samples):03d}{source.suffix.lower()}"
            shutil.copy2(source, destination / name)
            samples.append({"file": name, "label": label, "relative_path": relative.as_posix(), "sha256": row["sha256"]})
    result = {"split": "official Test", "role": "demonstration only; never training or tuning",
              "selection": f"{per_class} per supported class; seed {seed}; independent of predictions",
              "source": "https://www.kaggle.com/datasets/moltean/fruits",
              "license": "CC BY-SA 4.0", "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
              "credit": "Fruits-360, Mihai Oltean", "modifications": "None; exact original JPEG bytes",
              "samples": samples}
    (destination / "index.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
