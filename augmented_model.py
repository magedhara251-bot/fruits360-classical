"""Fit-only source-parent expansion; inference always accepts normal 644-D features."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.metaestimators import available_if


class AugmentedTrainingClassifier(ClassifierMixin, BaseEstimator):
    """Keep all six versions of a parent inside the same Training/calibration fold.

    Training X is a one-column array of parent IDs. Prediction accepts either those
    IDs (for CV) or the ordinary descriptor matrix (for uploads). The persisted
    inference pipeline does not need the cache when given normal descriptors.
    """

    def __init__(self, estimator, bank_path):
        self.estimator = estimator
        self.bank_path = bank_path

    def fit(self, X, y):
        """Expand only these fitting parents, then fit the entire sklearn Pipeline."""
        ids = self._ids(X)
        bank = np.load(self.bank_path, mmap_mode="r", allow_pickle=False)
        if ids.min() < 0 or ids.max() >= len(bank):
            raise ValueError("Parent ID outside the augmentation cache")
        values = bank[ids].reshape(-1, bank.shape[-1])
        labels = np.repeat(np.asarray(y), bank.shape[1])
        self.estimator_ = clone(self.estimator).fit(values, labels)
        self.classes_ = self.estimator_.classes_
        self.parent_count_ = len(ids)
        self.effective_training_rows_ = len(values)
        return self

    @staticmethod
    def _ids(X):
        """Reject implicit rounding or unrecognized training inputs."""
        values = np.asarray(X)
        if values.ndim != 2 or values.shape[1] != 1 or not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
            raise ValueError("Augmented fit requires an explicit one-column array of integer source-parent IDs")
        return values[:, 0].astype(np.int64)

    def _features(self, X):
        """Resolve source IDs only during CV; production descriptors need no bank."""
        X = np.asarray(X)
        if X.ndim == 2 and X.shape[1] == 1:
            return np.load(self.bank_path, mmap_mode="r", allow_pickle=False)[self._ids(X), 0]
        return X

    def predict(self, X):
        """Predict with the fitted feature pipeline."""
        return self.estimator_.predict(self._features(X))

    @available_if(lambda self: hasattr(self.estimator, "predict_proba"))
    def predict_proba(self, X):
        """Expose native probabilities only when the wrapped estimator has them."""
        return self.estimator_.predict_proba(self._features(X))

    @available_if(lambda self: hasattr(self.estimator, "decision_function"))
    def decision_function(self, X):
        """Expose SVM margins for group-safe out-of-fold sigmoid calibration."""
        return self.estimator_.decision_function(self._features(X))
