"""Dataset inspection, corruption handling, and audited group-aware splits."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import StratifiedGroupKFold

from features import describe, open_rgb
from config import SEED

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def resolve_root(path: str | Path) -> Path:
    """Find an unambiguous folder with official Training and Test subfolders."""
    root = Path(path).expanduser().resolve()
    if (root / "Training").is_dir() and (root / "Test").is_dir():
        return root
    candidates = [p.parent for p in root.glob("**/Training") if (p.parent / "Test").is_dir()]
    if len(candidates) != 1:
        raise ValueError(f"Expected one Training/Test root in {root}; found {len(candidates)}. Pass the exact 100x100 folder.")
    return candidates[0]


def inspect_dataset(path: str | Path, out: str | Path | None = None) -> tuple[Path, pd.DataFrame, dict]:
    """Count file paths only; do not decode Test images during structural inspection."""
    root = resolve_root(path)
    counts = {}
    for split in ("Training", "Test"):
        counts[split] = {p.name: sum(f.suffix.lower() in EXTENSIONS for f in p.rglob("*") if f.is_file())
                         for p in sorted((root / split).iterdir()) if p.is_dir()}
    if set(counts["Training"]) != set(counts["Test"]):
        raise ValueError("Training/Test class folders differ; resolve this explicitly before training.")
    balance = pd.DataFrame(counts).fillna(0).astype(int).rename_axis("class")
    if (balance == 0).any().any():
        raise ValueError("Empty class folder detected.")
    summary = {"root": str(root), "class_count": len(balance),
               "training_images": int(balance.Training.sum()), "test_images": int(balance.Test.sum()),
               "training_min_per_class": int(balance.Training.min()),
               "training_max_per_class": int(balance.Training.max()),
               "training_imbalance_ratio": float(balance.Training.max() / balance.Training.min()),
               "test_pixels_read_during_inspection": False,
               "structure": "Training/<class>/*.{jpg,png}; Test/<class>/*.{jpg,png}"}
    if out:
        folder = Path(out); folder.mkdir(parents=True, exist_ok=True)
        balance.to_csv(folder / "class_balance.csv")
        (folder / "dataset_inspection.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return root, balance, summary


def manifest(root: Path, split: str, classes: list[str] | None = None) -> pd.DataFrame:
    """Parse rotation prefixes and make contiguous temporal blocks within each class."""
    rows, excluded = [], []
    for folder in sorted((root / split).iterdir()):
        if not folder.is_dir():
            continue
        if classes is not None and folder.name not in classes:
            continue
        for file in sorted(folder.rglob("*")):
            if file.suffix.lower() not in EXTENSIONS or not file.is_file():
                continue
            match = re.fullmatch(r"(?:(r\d*)_)?(\d+)_\d+", file.stem)
            if match is None:
                if split == "Training":
                    # A missing frame number cannot support temporal independence.
                    # Quarantine it explicitly rather than inventing a capture ID.
                    excluded.append({"path": str(file), "reason": "Unparseable temporal frame filename"})
                    continue
                # Test is never resplit: retain every readable official Test file.
                prefix, frame = "unparsed_test", -1
            else:
                prefix, frame = match.groups()
            rows.append({"path": str(file), "relative_path": file.relative_to(root).as_posix(),
                         "label": folder.name, "sequence": f"{folder.name}/{prefix or 'base'}", "frame": int(frame)})
    table = pd.DataFrame(rows).sort_values(["label", "sequence", "frame"]).reset_index(drop=True)
    table["group"] = ""
    # Fruits-360 has no dependable specimen ID. Prefixes denote rotation views, not
    # necessarily different specimens. Where >=6 sequences exist we keep each whole.
    # Otherwise use 8 large contiguous blocks per sequence, an embargo, and an image
    # similarity purge. This is an audited temporal proxy, NOT a specimen-independence
    # guarantee. A random image split would put adjacent movie frames on both sides.
    for label, class_rows in table.groupby("label", sort=False):
        whole_sequence = class_rows.sequence.nunique() >= 6
        for seq, frames in class_rows.groupby("sequence", sort=False):
            ids = frames.index.to_numpy()
            blocks = np.zeros(len(ids), dtype=int) if whole_sequence else np.minimum(np.arange(len(ids)) * 8 // len(ids), 7)
            table.loc[ids, "group"] = [f"{seq}/block{b}" for b in blocks]
    table.attrs["filename_exclusions"] = excluded
    return table


def select_training(table: pd.DataFrame, max_per_class: int, seed: int = SEED) -> pd.DataFrame:
    """Optionally cap training examples without using any Test data or test scores."""
    if max_per_class <= 0:
        return table.reset_index(drop=True)
    # Class-stratified sampling with a seeded shuffle inside each temporal group.
    # Round-robin groups preserves block coverage and makes caps nested: the first
    # 150 samples are also in the first 400 when called on the same source table.
    selected = []
    rng = np.random.default_rng(seed)
    for _, rows in table.groupby("label", sort=True):
        take = min(max_per_class, len(rows))
        buckets = [rng.permutation(group.index.to_numpy()) for _, group in rows.groupby("group", sort=True)]
        order = [b[i] for i in range(max(map(len, buckets))) for b in buckets if i < len(b)]
        selected.append(table.loc[order[:take]])
    return pd.concat(selected).sort_values(["label", "sequence", "frame"]).reset_index(drop=True)


def cached_load(table: pd.DataFrame, cache_dir: Path, key: str, workers=4):
    """Cache raw features and fingerprints as .npy, keyed by file metadata/version."""
    from features import FEATURE_VERSION
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(FEATURE_VERSION.encode())
    for path in table.path:
        file = Path(path); stat = file.stat()
        digest.update(f"{path}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    token = digest.hexdigest()
    prefix = cache_dir / key
    stamp = prefix.with_suffix(".json")
    if stamp.exists() and json.loads(stamp.read_text()).get("fingerprint") == token:
        valid = pd.read_csv(prefix.with_suffix(".csv"), keep_default_na=False)
        arrays = [np.load(cache_dir / f"{key}_{name}.npy", allow_pickle=False) for name in ("features", "thumbnails", "hashes")]
        bad = pd.read_csv(cache_dir / f"{key}_corrupt.csv")
        return valid, *arrays, bad
    valid, X, thumbs, hashes, bad = load_images(table, workers)
    valid.to_csv(prefix.with_suffix(".csv"), index=False)
    for name, array in [("features", X), ("thumbnails", thumbs), ("hashes", hashes)]:
        np.save(cache_dir / f"{key}_{name}.npy", array, allow_pickle=False)
    bad.to_csv(cache_dir / f"{key}_corrupt.csv", index=False)
    stamp.write_text(json.dumps({"fingerprint": token, "rows": len(valid), "feature_version": FEATURE_VERSION}), encoding="utf-8")
    return valid, X, thumbs, hashes, bad


def load_images(table: pd.DataFrame, workers: int = 4) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Validate bytes, skip corrupt images with a log, and compute fixed descriptors."""
    def read(row):
        try:
            blob = Path(row.path).read_bytes()
            image = open_rgb(blob)
            vector, thumb, dhash = describe(image)
            return vector, thumb, dhash, hashlib.sha256(blob).hexdigest(), image.size, None
        except (OSError, ValueError, SyntaxError) as exc:
            return None, None, None, None, None, f"{type(exc).__name__}: {exc}"
    features, thumbs, hashes, records, bad = [], [], [], [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row, result in zip(table.itertuples(index=False), pool.map(read, table.itertuples(index=False))):
            vector, thumb, dhash, sha, size, error = result
            item = row._asdict()
            if error:
                bad.append({"path": row.path, "error": error})
                continue
            item.update(sha256=sha, width=size[0], height=size[1])
            records.append(item); features.append(vector); thumbs.append(thumb); hashes.append(dhash)
    if not records:
        raise ValueError("No readable images.")
    valid = pd.DataFrame(records).reset_index(drop=True)
    missing = set(table.label) - set(valid.label)
    if missing:
        raise ValueError(f"All images corrupt for classes: {sorted(missing)}")
    return valid, np.stack(features), np.stack(thumbs), np.stack(hashes), pd.DataFrame(bad, columns=["path", "error"])


def find_near_duplicates(a: np.ndarray, b: np.ndarray, ah: np.ndarray, bh: np.ndarray,
                         rmse: float = .025, hamming: int = 4) -> np.ndarray:
    """Mark rows of a near b using BOTH RGB thumbnail RMSE and dHash distance."""
    marked = np.zeros(len(a), dtype=bool)
    if len(a) == 0 or len(b) == 0:
        return marked
    for start in range(0, len(a), 256):
        # Normalized RGB RMSE <= .025 and <=4/64 differing edge bits are the
        # declared operational definition; this is not a semantic duplicate oracle.
        d = pairwise_distances(a[start:start + 256], b, metric="euclidean", n_jobs=1)
        ii, jj = np.where(d <= rmse * np.sqrt(a.shape[1]) + 1e-6)
        if len(ii):
            near = np.sum(ah[start + ii] != bh[jj], axis=1) <= hamming
            marked[start + ii[near]] = True
    return marked


def purge_split(table: pd.DataFrame, thumbs: np.ndarray, hashes: np.ndarray,
                train: np.ndarray, valid: np.ndarray, embargo: int = 12) -> tuple[np.ndarray, dict]:
    """Purge exact duplicates, adjacent frames and measured near-duplicates from train."""
    keep = np.ones(len(train), dtype=bool)
    tr = table.iloc[train]; va = table.iloc[valid]
    exact = tr.sha256.isin(set(va.sha256)).to_numpy()
    keep &= ~exact
    temporal = np.zeros(len(train), dtype=bool)
    for seq in set(tr.sequence) & set(va.sequence):
        ii = np.flatnonzero(tr.sequence.to_numpy() == seq)
        frames = np.sort(va.loc[va.sequence == seq, "frame"].to_numpy())
        values = tr.iloc[ii].frame.to_numpy()
        insert = np.searchsorted(frames, values)
        left = np.maximum(insert - 1, 0); right = np.minimum(insert, len(frames) - 1)
        temporal[ii] = np.minimum(abs(values - frames[left]), abs(values - frames[right])) <= embargo
    keep &= ~temporal
    visual = np.zeros(len(train), dtype=bool)
    # Per-class visual audit catches nonadjacent repeated views; exact bytes are
    # checked globally above. Different-label visual ambiguity remains documented.
    for label in sorted(set(tr.label) & set(va.label)):
        ii = np.flatnonzero((tr.label.to_numpy() == label) & keep)
        jj = valid[va.label.to_numpy() == label]
        visual[ii] = find_near_duplicates(thumbs[train[ii]], thumbs[jj], hashes[train[ii]], hashes[jj])
    keep &= ~visual
    remaining = train[keep]
    assert not set(table.iloc[remaining].group) & set(va.group), "Group leakage"
    assert not set(table.iloc[remaining].sha256) & set(va.sha256), "Exact duplicate leakage"
    missing = set(table.label) - set(table.iloc[remaining].label)
    if missing:
        raise ValueError(f"Purging removed every training example for {sorted(missing)}. Increase --max-per-class or use 0; do not relax leakage checks.")
    audit = {"before": len(train), "after": len(remaining), "validation": len(valid),
             "exact_duplicate_rows": int(exact.sum()), "temporal_rows": int(temporal.sum()),
             "additional_visual_rows": int(visual.sum()), "group_overlap": 0,
             "remaining_exact_overlap": 0, "remaining_measured_near_overlap": 0,
             "embargo_frame_indices": embargo, "visual_rmse": .025, "dhash_bits": 4,
             "visual_scope": "same class; exact duplicates checked across all classes"}
    return remaining, audit


def grouped_folds(table: pd.DataFrame, thumbs: np.ndarray, hashes: np.ndarray,
                  n_splits: int, seed: int = SEED) -> tuple[list, list]:
    """Return stratified group folds with train-side purging and per-fold audit logs."""
    counts = table.groupby("label").group.nunique()
    if counts.min() < n_splits:
        raise ValueError(f"Need >={n_splits} groups per class; minimum is {counts.min()}.")
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds, audits = [], []
    for tr, va in cv.split(np.zeros(len(table)), table.label, table.group):
        if set(table.iloc[va].label) != set(table.label):
            raise ValueError("A grouped validation fold lacks classes. Increase data or change the seed explicitly.")
        clean, audit = purge_split(table, thumbs, hashes, tr, va)
        folds.append((clean, va)); audits.append(audit)
    return folds, audits


def audit_official_overlap(training: pd.DataFrame, test: pd.DataFrame,
                           train_thumbs: np.ndarray, test_thumbs: np.ndarray,
                           train_hashes: np.ndarray, test_hashes: np.ndarray) -> dict:
    """Audit the released split ONCE after models are frozen; do not change the test."""
    visual = 0
    for label in sorted(set(training.label) & set(test.label)):
        ii = np.flatnonzero(training.label.to_numpy() == label)
        jj = np.flatnonzero(test.label.to_numpy() == label)
        visual += int(find_near_duplicates(test_thumbs[jj], train_thumbs[ii], test_hashes[jj], train_hashes[ii]).sum())
    return {"test_rows_with_exact_training_bytes": int(test.sha256.isin(set(training.sha256)).sum()),
            "test_rows_with_measured_near_training_match": visual,
            "action": "Reported only after model freeze; official Test kept intact; no retuning.",
            "interpretation": "Official Test may share capture sequences. These scores are not evidence of unseen-specimen generalization."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="artifacts")
    args = parser.parse_args()
    _, _, found = inspect_dataset(args.data, args.out)
    print(json.dumps(found, indent=2))
