"""Training-only PCA prototype-distance warning; never a correctness guarantee."""
import numpy as np
from sklearn.metrics import pairwise_distances_argmin_min

from models import fitted_pipeline

OOD_MESSAGE = "this photo looks very different from the training data, the prediction may be unreliable"


def fit_ood_reference(estimator, features, labels, quantile=.99):
    """Fit class means and a global 99th-percentile nearest-prototype distance."""
    embedding = fitted_pipeline(estimator)[:-1].transform(features)
    labels = np.asarray(labels)
    classes = np.unique(labels)
    centers = np.stack([embedding[labels == label].mean(axis=0) for label in classes])
    _, distances = pairwise_distances_argmin_min(embedding, centers)
    threshold = float(np.quantile(distances, quantile, method="higher"))
    return {"classes": classes.tolist(), "centers": centers.astype(np.float32), "threshold": threshold,
            "quantile": quantile, "training_rows": len(labels), "training_exceedance_rate": float((distances > threshold).mean()),
            "space": "the classifier's own Training-fitted normalized/scaled PCA space",
            "fit_data": "Training only, including its five augmentations per source; no validation or holdout statistics"}


def assess_ood(estimator, features, reference):
    """Compare the actual model-input vectors against the frozen training cutoff."""
    embedding = fitted_pipeline(estimator)[:-1].transform(features)
    _, distances = pairwise_distances_argmin_min(embedding, np.asarray(reference["centers"]))
    return distances, distances > reference["threshold"]
