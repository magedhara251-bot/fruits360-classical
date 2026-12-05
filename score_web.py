"""Evaluate a frozen WEB PHOTO holdout, separately from phone/official Test data."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report

from config import ARTIFACTS, ROOT
from evaluate import metrics, confusion_plots
from features import open_rgb, describe
from ood import assess_ood
from preprocess import prepare_input

WEB_TYPES = ["Kiwi", "Pineapple", "Strawberry", "Pomegranate", "Fig", "Avocado", "Orange", "Plum"]


def fruit_type(label: str) -> str:
    """Map supported numbered varieties to clear types; other predictions stay errors."""
    for kind in WEB_TYPES:
        if label == kind or label.startswith(kind + " "):
            return kind
    return "Other predicted class"


def score_web(folder: Path = ROOT / "data/web_holdout", artifacts: Path = ARTIFACTS):
    """Score both modes on one frozen cohort; never fit or select a model here."""
    source = pd.read_csv(folder / "SOURCES.csv", keep_default_na=False)
    manifest = json.loads((folder / "DATASET.json").read_text())
    if manifest.get("role") != "test_only" or not manifest.get("frozen_before_evaluation"):
        raise ValueError("This web cohort must be explicitly frozen for testing before evaluation")
    if hashlib.sha256((folder / "SOURCES.csv").read_bytes()).hexdigest() != manifest["sources_sha256"]:
        raise ValueError("The frozen web-source manifest has changed")
    bundle = joblib.load(artifacts / "best_model.joblib")
    model = bundle["estimator"]
    originals = []
    for row in source.itertuples(index=False):
        file = folder / row.relative_path
        if hashlib.sha256(file.read_bytes()).hexdigest() != row.download_sha256:
            raise ValueError(f"A frozen web image changed: {row.id}")
        originals.append(open_rgb(file))
    rows, all_predictions = [], []
    for enabled in (False, True):
        features, processing = [], []
        for image in originals:
            prepared, details = prepare_input(image, enabled)
            features.append(describe(prepared)[0]); processing.append(details)
        X = np.stack(features)
        predicted_class = model.predict(X)
        predicted_type = np.array([fruit_type(label) for label in predicted_class])
        result = metrics(source.type, predicted_type, labels=WEB_TYPES)
        distance, flags = assess_ood(model, X, bundle["ood"]) if bundle.get("ood") else (np.full(len(X), np.nan), np.zeros(len(X), bool))
        rows.append({"preprocessing": "on" if enabled else "off", "images": len(source), **result,
                     "ood_warnings": int(flags.sum()), "mask_warnings": sum(bool(d.get("mask_warning")) for d in processing),
                     "original_image_fallbacks": sum(d["status"] == "fallback" for d in processing)})
        predictions = pd.DataFrame({"id": source.id, "true_type": source.type, "predicted_class": predicted_class,
            "predicted_type": predicted_type, "preprocessing": "on" if enabled else "off",
            "ood_distance": distance, "ood_warning": flags,
            "mask_fraction": [d.get("foreground_fraction") for d in processing],
            "mask_warning": [d.get("mask_warning") for d in processing],
            "preprocessing_status": [d["status"] for d in processing]})
        all_predictions.append(predictions)
        confusion_plots(source.type, predicted_type, WEB_TYPES + ["Other predicted class"], artifacts,
                        "WEB_" + ("on" if enabled else "off"))
        # The confusion plot needs an extra prediction column; primary macro scores
        # average the eight TRUE target types, not an empty ninth ground-truth class.
        pd.DataFrame(classification_report(source.type, predicted_type, labels=WEB_TYPES,
            output_dict=True, zero_division=0)).T.to_csv(artifacts / ("classification_report_WEB_" + ("on" if enabled else "off") + ".csv"))
    comparison = pd.DataFrame(rows)
    comparison.to_csv(artifacts / "web_photo_comparison.csv", index=False)
    pd.DataFrame([record for frame in all_predictions for record in frame.to_dict("records")]).to_csv(artifacts / "web_photo_predictions.csv", index=False)
    result = {"status": "evaluated", "dataset_kind": "web photos, not phone photos", "images": len(source),
              "types": WEB_TYPES, "images_per_type": source.groupby("type").size().to_dict(),
              "label_granularity": "type-level; numbered Fruits-360 varieties cannot be verified in these web photographs",
              "mapping_rule": "Map the unchanged 50-class prediction to its fruit type. All other predicted types count as errors.",
              "model": bundle["name"], "model_version": bundle["version"],
              "model_sha256": hashlib.sha256((artifacts / "best_model.joblib").read_bytes()).hexdigest(),
              "source_manifest_sha256": manifest["sources_sha256"], "comparison": rows,
              "independence": "Collected and visually selected after model fitting; frozen before predictions; never used for tuning, training or augmentation backgrounds.",
              "limitations": "Small curated sample, not a random real-world benchmark. Do not tune using these results. No phone-photo score is claimed."}
    (artifacts / "web_holdout_current.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("INDEPENDENT WEB PHOTOS — TYPE-LEVEL, NOT PHONE PHOTOS\n" + comparison.to_string(index=False), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "data/web_holdout")
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    score_web(args.folder, args.artifacts)
