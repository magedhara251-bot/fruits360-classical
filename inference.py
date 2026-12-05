"""Batch inference shared by the dashboard and automated smoke checks."""
from __future__ import annotations

import numpy as np
import pandas as pd

from features import describe, open_rgb
from preprocess import prepare_input
from ood import assess_ood


def predict_images(estimator, clusterer, files: list[tuple[str, bytes]], preprocess_uploads: bool = False,
                   ood_reference: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Predict valid files together; report invalid uploads individually without crashing."""
    vectors, names, errors, preparation = [], [], {}, []
    for name, data in files:
        try:
            processed, details = prepare_input(open_rgb(data), enabled=preprocess_uploads)
            vectors.append(describe(processed)[0]); names.append(name); preparation.append(details)
        except (OSError, ValueError, SyntaxError) as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
    if not vectors:
        return pd.DataFrame(), errors
    X = np.stack(vectors)
    predictions = estimator.predict(X)
    probabilities = estimator.predict_proba(X)
    assignments = clusterer.predict(X)
    distances, ood_flags = assess_ood(estimator, X, ood_reference) if ood_reference is not None else (None, None)
    classes = np.asarray(estimator.classes_)
    rows = []
    for i, name in enumerate(names):
        top = np.argsort(-probabilities[i], kind="stable")[:3]
        # Predict is canonical; calibrated SVM's prediction is probability-based.
        rows.append({"file": name, "prediction": str(predictions[i]),
                     "confidence": float(probabilities[i, np.flatnonzero(classes == predictions[i])[0]]),
                     "cluster": int(assignments[i]),
                     "preprocessing": preparation[i]["status"],
                     "preprocessing_note": preparation[i]["message"],
                     "mask_fraction": preparation[i].get("foreground_fraction"),
                     "mask_warning": preparation[i].get("mask_warning"),
                     "ood_distance": float(distances[i]) if distances is not None else None,
                     "ood_threshold": float(ood_reference["threshold"]) if ood_reference is not None else None,
                     "out_of_distribution": bool(ood_flags[i]) if ood_flags is not None else False,
                     **{f"top_{j + 1}_class": str(classes[k]) for j, k in enumerate(top)},
                     **{f"top_{j + 1}_probability": float(probabilities[i, k]) for j, k in enumerate(top)}})
    return pd.DataFrame(rows), errors
