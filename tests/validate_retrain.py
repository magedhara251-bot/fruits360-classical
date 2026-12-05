"""Run a real retrain transaction in an isolated copy using unused Training fixtures."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import sys

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ARTIFACTS
from data import manifest, resolve_root
from retrain import retrain_best


def validate(data: Path, scratch: Path):
    """Verify backup bytes, saved version, row counts and unchanged live deployment."""
    target = scratch / "artifacts"; new = scratch / "new"; phone = scratch / "empty_phone"
    if target.exists():
        raise ValueError("Use a fresh scratch folder for an independent retrain integration check.")
    target.mkdir(parents=True)
    for name in ("best_model.joblib", "final_features.npy", "final_thumbnails.npy", "final_hashes.npy", "final_training_manifest.csv"):
        shutil.copy2(ARTIFACTS / name, target / name)
    original = hashlib.sha256((target / "best_model.joblib").read_bytes()).hexdigest()
    base = pd.read_csv(ARTIFACTS / "final_training_manifest.csv")
    classes = json.loads((ARTIFACTS / "class_list.json").read_text())
    full = manifest(resolve_root(data), "Training", classes)
    unused = full[~full.relative_path.isin(set(base.relative_path))]
    chosen = [label for label in sorted(unused.label.unique()) if (unused.label == label).sum() >= 4][:2]
    if len(chosen) < 2:
        raise ValueError("Need two classes with >=4 unused Training images for this fixture check.")
    for label in chosen:
        folder = new / label; folder.mkdir(parents=True, exist_ok=True)
        for i, row in unused[unused.label == label].head(4).reset_index(drop=True).iterrows():
            shutil.copy2(row.path, folder / f"fixture_session__view{i}.jpg")
    result = retrain_best(target, new, phone)
    assert hashlib.sha256((Path(result["backup"]) / "best_model.joblib").read_bytes()).hexdigest() == original
    assert result["new_unique_images"] == 8
    assert result["total_training_images"] == len(base) + 8
    assert joblib.load(target / "best_model.joblib")["version"] == result["version"]
    assert not (target / ".retrain.lock").exists()
    assert result["phone_holdout"]["status"] == "not provided"
    assert hashlib.sha256((ARTIFACTS / "best_model.joblib").read_bytes()).hexdigest() == original
    evidence = {"status": "passed", "test": f"Real isolated fixed-setting {result['model']} retrain with 8 unused official Training images as software fixtures",
        "model": result["model"], "augmentation_copies_per_parent": result.get("augmentation_copies_per_parent", 0),
        "backup_bytes_match_old_model": True, "baseline_deployment_unchanged": True,
        "new_images": result["new_unique_images"], "final_fit_seconds": result["final_fit_seconds"],
        "updated_validation_metrics": result["validation_metrics"],
        "fixture_note": "Software fixtures, not new phone photos or a claimed real-world performance improvement."}
    (ARTIFACTS / "retrain_integration_check.json").write_text(json.dumps(evidence, indent=2))
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    validate(args.data, args.scratch)
