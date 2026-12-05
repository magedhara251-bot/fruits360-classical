"""Classical estimators with fold-local scaling/PCA and group-safe calibration."""
from __future__ import annotations

from pathlib import Path

from joblib import Memory
import numpy as np
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC

from data import SEED


def make_pipeline(estimator, pca_components: int = 32, cache: Path | None = None) -> Pipeline:
    """Learn standardization and PCA inside each fit; normalization is per image."""
    return Pipeline([
        ("normalize", Normalizer(norm="l2")),
        ("scale", StandardScaler()),
        ("pca", PCA(n_components=pca_components, svd_solver="randomized", random_state=SEED)),
        ("model", estimator),
    ], memory=Memory(cache, verbose=0) if cache else None)


def searches(cv: list, cache: Path, thorough: bool = False) -> dict:
    """Construct reproducible searches scored by macro F1 on purged grouped folds."""
    dimensions = [32, 64] if thorough else [32]
    common = dict(cv=cv, scoring="f1_macro", n_jobs=1, return_train_score=True,
                  error_score="raise", refit=True)
    # SVC(probability=True) uses hidden image-wise folds. Calibrate explicitly later
    # using the SAME purged group folds instead, so rotation neighbors cannot leak.
    return {
        "KNN": GridSearchCV(make_pipeline(KNeighborsClassifier(n_jobs=1), cache=cache),
                            {"pca__n_components": dimensions, "model__n_neighbors": [3, 7, 11],
                             "model__weights": ["uniform", "distance"]}, **common),
        "SVM": RandomizedSearchCV(make_pipeline(SVC(probability=False, cache_size=512, random_state=SEED), cache=cache),
                                   {"pca__n_components": dimensions, "model__C": loguniform(.1, 100),
                                    "model__gamma": loguniform(1e-4, .1), "model__kernel": ["rbf", "linear"]},
                                   n_iter=12 if thorough else 5, random_state=SEED, **common),
        "Random Forest": RandomizedSearchCV(make_pipeline(RandomForestClassifier(n_jobs=1, random_state=SEED), cache=cache),
                                             {"pca__n_components": dimensions, "model__n_estimators": [100, 160],
                                              "model__max_depth": [12, 24, None],
                                              "model__min_samples_leaf": [1, 3], "model__max_features": ["sqrt", .5]},
                                             n_iter=8 if thorough else 4, random_state=SEED, **common),
        "Gaussian NB": GridSearchCV(make_pipeline(GaussianNB(), cache=cache),
                                    {"pca__n_components": dimensions,
                                     "model__var_smoothing": [1e-9, 1e-5, .01]}, **common),
    }


def refit_model(name: str, tuned: Pipeline, X: np.ndarray, y: np.ndarray, cv: list):
    """Fit selected settings; SVM probabilities use out-of-fold group-safe sigmoid calibration."""
    estimator = clone(tuned)
    if name == "SVM":
        estimator = CalibratedClassifierCV(estimator, method="sigmoid", cv=cv, ensemble=False, n_jobs=1)
    return estimator.fit(X, y)


def fitted_pipeline(estimator) -> Pipeline:
    """Find the fitted feature pipeline inside either a plain or calibrated model."""
    if isinstance(estimator, CalibratedClassifierCV):
        estimator = estimator.calibrated_classifiers_[0].estimator
    if hasattr(estimator, "effective_training_rows_"):
        estimator = estimator.estimator_
    return estimator


def make_clusterer(n_classes: int, cache: Path | None = None) -> Pipeline:
    """K-means uses the same fold-safe transformations; labels never fit centroids."""
    return make_pipeline(KMeans(n_clusters=n_classes, n_init=10, max_iter=250,
                                random_state=SEED, algorithm="lloyd"), cache=cache)


def recommendation(table) -> tuple[str, str]:
    """Recommend by validation macro F1 only; break near-ties with validation latency."""
    best = float(table.validation_f1_macro.max())
    candidates = table[table.validation_f1_macro >= best - .002].copy()
    selected = candidates.sort_values(["validation_predict_ms_per_image", "model"]).iloc[0]
    reason = (f"{selected['model']} is within 0.002 macro F1 of the best held-out validation score "
              f"({best:.4f}) and has the lowest measured prediction latency in that band. "
              "Official Test results were not available when this choice was frozen.")
    return str(selected["model"]), reason
