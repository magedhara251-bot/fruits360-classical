"""Retrain a fixed selected model with new labels, independent checks, and backups."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from config import ARTIFACTS, NEW_IMAGES, PHONE_HOLDOUT
from data import EXTENSIONS, cached_load, grouped_folds, load_images, purge_split
from evaluate import metrics
from models import fitted_pipeline, refit_model


def load_labeled_folder(folder: Path, classes: list[str], purpose="new"):
    """Load class subfolders; item01__front.jpg groups views of the same new fruit."""
    rows = []
    if folder.exists():
        for directory in sorted(folder.iterdir()):
            if not directory.is_dir():
                continue
            files = sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
            if files and directory.name not in classes:
                raise ValueError(f"Unknown class folder '{directory.name}'. Use an exact name from artifacts/class_list.json.")
            for i, file in enumerate(files):
                # All ungrouped files of a class remain in ONE conservative group.
                # Use specimen/session IDs before '__' to add independent groups.
                group = file.stem.split("__", 1)[0] if "__" in file.stem else "ungrouped_import"
                sequence = f"{directory.name}/{purpose}/{group}"
                rows.append({"path": str(file.resolve()), "relative_path": str(file.relative_to(folder)),
                             "label": directory.name, "sequence": sequence, "frame": i,
                             "group": sequence, "source": purpose})
    if not rows:
        return (pd.DataFrame(columns=["path", "label", "group", "sequence", "frame", "source", "sha256"]),
                np.empty((0, 644), np.float32), np.empty((0, 192), np.float32),
                np.empty((0, 64), bool), pd.DataFrame(columns=["path", "error"]))
    return load_images(pd.DataFrame(rows))


def check_separate_folders(new_folder: Path, phone_folder: Path):
    """Reject phone photos mixed into retraining, including copies with new names."""
    a, b = new_folder.resolve(), phone_folder.resolve()
    if a == b or a in b.parents or b in a.parents:
        raise ValueError("New training images and phone holdout must be separate, non-nested folders.")
    phone_hashes = set()
    for file in b.rglob("*") if b.exists() else []:
        if file.is_file() and file.suffix.lower() in EXTENSIONS:
            phone_hashes.add(hashlib.sha256(file.read_bytes()).hexdigest())
    for file in a.rglob("*") if a.exists() else []:
        if file.is_file() and file.suffix.lower() in EXTENSIONS:
            if hashlib.sha256(file.read_bytes()).hexdigest() in phone_hashes:
                raise ValueError(f"Phone holdout image was copied into training: {file.name}. Remove the training copy.")


def retrain_best(artifacts: Path = ARTIFACTS, new_folder: Path = NEW_IMAGES,
                 phone_folder: Path = PHONE_HOLDOUT, progress=None) -> dict:
    """Fit fixed settings, evaluate without tuning, back up old model, atomically promote."""
    from train import evaluate_phone, json_write, prototypes
    def report(text):
        if progress:
            progress(text)
        print(text, flush=True)
    artifacts = artifacts.resolve(); new_folder = new_folder.resolve(); phone_folder = phone_folder.resolve()
    lock = artifacts / ".retrain.lock"
    try:
        handle = lock.open("x")
        handle.write(datetime.now(timezone.utc).isoformat()); handle.close()
    except FileExistsError as exc:
        raise RuntimeError("A retraining run is already active. If a previous process crashed, remove artifacts/.retrain.lock after checking it is stopped.") from exc
    try:
        with threadpool_limits(limits=2):
            started = perf_counter()
            check_separate_folders(new_folder, phone_folder)
            old = joblib.load(artifacts / "best_model.joblib")
            name, classes = old["name"], old["classes"]
            new, new_X, new_t, new_h, corrupt = load_labeled_folder(new_folder, classes)
            if len(new) == 0:
                raise ValueError("No readable new images. Add files under data/new_labeled/<exact class name>/ first.")
            official_manifest = artifacts / "test_manifest.csv"
            if official_manifest.exists():
                protected = set(pd.read_csv(official_manifest, usecols=["sha256"]).sha256)
                if new.sha256.isin(protected).any():
                    raise ValueError("New images contain an official Test file. Remove that training copy to keep Test separate.")
            from config import ROOT
            web_sources = ROOT / "data/web_holdout/SOURCES.csv"
            if web_sources.exists():
                protected_web = set(pd.read_csv(web_sources).download_sha256)
                if new.sha256.isin(protected_web).any():
                    raise ValueError("New Training images contain a protected web-test photo; remove that copy. Web photos are testing only.")
            needed = ["final_features.npy", "final_thumbnails.npy", "final_hashes.npy"]
            if not all((artifacts / file).is_file() for file in needed):
                raise ValueError("The baseline feature cache is missing. Run python train.py --data data/fruits-360 first to rebuild the local .npy arrays before retraining. GitHub excludes these large rebuildable caches.")
            base = pd.read_csv(artifacts / "final_training_manifest.csv", keep_default_na=False)
            base["source"] = "baseline"
            base_X = np.load(artifacts / "final_features.npy", allow_pickle=False)
            base_t = np.load(artifacts / "final_thumbnails.npy", allow_pickle=False)
            base_h = np.load(artifacts / "final_hashes.npy", allow_pickle=False)
            table = pd.concat([base, new], ignore_index=True)
            X = np.concatenate([base_X, new_X]); thumbs = np.concatenate([base_t, new_t]); hashes = np.concatenate([base_h, new_h])
            keep = ~table.sha256.duplicated().to_numpy()
            table = table.loc[keep].reset_index(drop=True); X, thumbs, hashes = X[keep], thumbs[keep], hashes[keep]
            added = int((table.source == "new").sum())
            if added == 0:
                raise ValueError("All new images are exact duplicates of existing training images.")
            # Phone fingerprints may be read only to enforce independence, never to
            # select settings. Reject measured same-class near copies as well.
            phone_table, _, pt, ph, _ = load_labeled_folder(phone_folder, classes, purpose="phone")
            if len(phone_table):
                from data import find_near_duplicates
                for label in set(phone_table.label) & set(table.label):
                    ii = np.flatnonzero(table.label.to_numpy() == label)
                    jj = np.flatnonzero(phone_table.label.to_numpy() == label)
                    if find_near_duplicates(thumbs[ii], pt[jj], hashes[ii], ph[jj]).any():
                        raise ValueError(f"Measured near-duplicate overlap with phone holdout for {label}; keep independent specimens/sessions.")
            report(f"Loaded {added} new unique images plus {len(base):,} baseline examples.")
            outer, audits = grouped_folds(table, thumbs, hashes, 5)
            dev_ids, val_ids = outer[0]
            dev = table.iloc[dev_ids].reset_index(drop=True)
            cv, cv_audits = grouped_folds(dev, thumbs[dev_ids], hashes[dev_ids], 3)
            # These few model fits use different parent subsets. Caching their
            # full matrices adds little reuse and can exceed Windows path limits.
            # Raw descriptors and the augmentation bank remain cached as .npy.
            template = clone(fitted_pipeline(old["estimator"])).set_params(memory=None)
            policy = old.get("training_policy", {})
            augmented_bank = None
            if policy.get("augment_copies", 0):
                from augmentation import build_bank
                from augmented_model import AugmentedTrainingClassifier
                previous_path = Path(policy["bank_path"])
                if not previous_path.is_file():
                    raise ValueError("This model uses training augmentation, but its source augmentation cache is missing. Run the augmented train.py command using the original Training folder to rebuild it before Retrain.")
                report("Reusing baseline augmentations and generating five views for each new Training image ...")
                augmented_bank, _ = build_bank(table, X, artifacts / ".retrain_cache" / "augmentation",
                    copies=policy["augment_copies"], background_folder=Path(policy["backgrounds_dir"]) if policy.get("backgrounds_dir") else None,
                    previous_bank=previous_path, previous_table=base)
                wrapped_template = AugmentedTrainingClassifier(template, str(augmented_bank))

            def fit_rows(ids, labels, folds):
                """Preserve fit-only parent expansion for the updated model and control."""
                if augmented_bank is not None:
                    return refit_model(name, wrapped_template, np.asarray(ids)[:, None], labels, folds)
                return refit_model(name, template, X[ids], labels, folds)

            report("Measuring new grouped validation performance with unchanged hyperparameters ...")
            t = perf_counter()
            candidate = fit_rows(dev_ids, dev.label.to_numpy(), cv)
            candidate_seconds = perf_counter() - t
            val_metrics = metrics(table.iloc[val_ids].label, candidate.predict(X[val_ids]), labels=classes)
            train_metrics = metrics(dev.label, candidate.predict(X[dev_ids]), labels=classes)
            # A refitted baseline control avoids comparing against an old deployed
            # model that already saw baseline validation images in its final fit.
            control_ids = dev_ids[table.iloc[dev_ids].source.to_numpy() == "baseline"]
            control_ids, control_purge = purge_split(table, thumbs, hashes, control_ids, val_ids)
            control_table = table.iloc[control_ids].reset_index(drop=True)
            control_cv, _ = grouped_folds(control_table, thumbs[control_ids], hashes[control_ids], 3)
            control = fit_rows(control_ids, control_table.label.to_numpy(), control_cv)
            control_metrics = metrics(table.iloc[val_ids].label, control.predict(X[val_ids]), labels=classes)
            report("Refitting on all baseline and new training images ...")
            final_cv, final_audits = grouped_folds(table, thumbs, hashes, 3)
            t = perf_counter(); updated = fit_rows(np.arange(len(table)), table.label.to_numpy(), final_cv)
            fit_seconds = perf_counter() - t
            version = datetime.now(timezone.utc).strftime("retrain_%Y%m%dT%H%M%S_%fZ")
            run_dir = artifacts / "retraining" / version; run_dir.mkdir(parents=True)
            new_bundle = {**old, "estimator": updated, "version": version,
                          "prototypes": prototypes(updated, X, table,
                              fallback_previews={p["class"]: p["preview"] for p in old["prototypes"]}), "training_rows": len(table)}
            from ood import fit_ood_reference
            if augmented_bank is not None:
                bank_values = np.load(augmented_bank, mmap_mode="r", allow_pickle=False)
                new_bundle["ood"] = fit_ood_reference(updated, bank_values.reshape(-1, X.shape[1]),
                    np.repeat(table.label.to_numpy(), bank_values.shape[1]))
                new_bundle["training_policy"] = {**policy, "bank_path": str(augmented_bank)}
                new_bundle["effective_training_rows"] = len(table) * bank_values.shape[1]
            else:
                new_bundle["ood"] = fit_ood_reference(updated, X, table.label.to_numpy())
            # Freeze updated model before independent monitoring reports. No metric
            # below decides hyperparameters, whether to promote, or when to retrain.
            phone_result = evaluate_phone(updated, phone_folder, classes, run_dir)
            official = {"status": "unavailable", "note": "Official data paths are not available on this machine."}
            test_manifest = artifacts / "test_manifest.csv"
            if test_manifest.exists():
                test_table = pd.read_csv(test_manifest, keep_default_na=False)
                if all(Path(p).is_file() for p in test_table.path):
                    test_table, Xt, _, _, _ = cached_load(test_table, artifacts / ".retrain_cache", "Test")
                    official = {"status": "monitoring only", "images": len(test_table),
                                "metrics": metrics(test_table.label, updated.predict(Xt), labels=classes),
                                "note": "Repeated Test measurement after fixed-setting retraining; never used for automatic selection."}
            backup = artifacts / "backups" / version; backup.mkdir(parents=True)
            shutil.copy2(artifacts / "best_model.joblib", backup / "best_model.joblib")
            for file in ("retrain_latest.json", "summary.json", "model_comparison.csv"):
                if (artifacts / file).exists():
                    shutil.copy2(artifacts / file, backup / file)
            pending = artifacts / "best_model.pending.joblib"
            joblib.dump(new_bundle, pending, compress=3)
            result = {"version": version, "model": name, "new_unique_images": added,
                      "total_training_images": len(table), "development_after_purge": len(dev),
                      "effective_training_rows": new_bundle.get("effective_training_rows", len(table)),
                      "augmentation_copies_per_parent": policy.get("augment_copies", 0),
                      "validation_images": len(val_ids), "validation_metrics": val_metrics,
                      "training_metrics": train_metrics, "baseline_refit_control_metrics": control_metrics,
                      "control_note": "Same grouped validation set; baseline control is refitted without new training images, excluding validation and its duplicates.",
                      "final_fit_seconds": fit_seconds, "development_fit_seconds": candidate_seconds,
                      "total_seconds": perf_counter() - started, "official_test": official,
                      "phone_holdout": phone_result, "backup": str(backup),
                      "hyperparameters": "unchanged from the frozen recommended model",
                      "cluster_model": "Unchanged baseline K-means; cluster IDs remain comparable.",
                      "holdout_note": "Do not repeatedly choose models or settings using official Test or phone-photo scores."}
            json_write(run_dir / "metrics.json", result)
            json_write(run_dir / "split_audit.json", {"held_out": audits[0], "cv": cv_audits, "final_cv": final_audits, "control_purge": control_purge})
            table.to_csv(run_dir / "training_manifest.csv", index=False)
            corrupt.to_csv(run_dir / "corrupt_new_images.csv", index=False)
            pending.replace(artifacts / "best_model.joblib")
            json_write(artifacts / "retrain_latest.json", result)
            report(f"Deployed {version}; old model backed up at {backup}.")
            return result
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--new", type=Path, default=NEW_IMAGES)
    parser.add_argument("--phone", type=Path, default=PHONE_HOLDOUT)
    args = parser.parse_args()
    print(json.dumps(retrain_best(args.artifacts, args.new, args.phone), indent=2))
