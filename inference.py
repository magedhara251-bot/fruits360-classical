"""Batch inference shared by the dashboard and automated smoke checks."""
from __future__ import annotations

import numpy as np
import pandas as pd

from features import describe, open_rgb
from preprocess import prepare_input


def predict_images(estimator, clusterer, files: list[tuple[str, bytes]], preprocess_uploads: bool = False) -> tuple[pd.DataFrame, dict]:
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
                     **{f"top_{j + 1}_class": str(classes[k]) for j, k in enumerate(top)},
                     **{f"top_{j + 1}_probability": float(probabilities[i, k]) for j, k in enumerate(top)}})
    return pd.DataFrame(rows), errors
