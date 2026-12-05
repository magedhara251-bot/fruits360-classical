"""Leakage/transform invariants for fit-only augmentation and training-only OOD."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from augmentation import augmented_copies, photo_backgrounds
from augmented_model import AugmentedTrainingClassifier
from features import foreground_mask
from models import make_pipeline, fitted_pipeline
from ood import fit_ood_reference, assess_ood
from preprocess import mask_size_warning


class AugmentationTests(unittest.TestCase):
    def test_five_deterministic_variants_use_declared_ranges_and_both_background_types(self):
        source = Image.new("RGB", (100, 100), "white")
        ImageDraw.Draw(source).ellipse((20, 10, 80, 90), fill=(180, 30, 20))
        before = np.asarray(source).copy()
        backgrounds, _ = photo_backgrounds()
        images, params = augmented_copies(source, "same-source", backgrounds)
        repeated, _ = augmented_copies(source, "same-source", backgrounds)
        self.assertEqual(len(images), 5)
        self.assertEqual({item["background"] for item in params}, {"real photo", "solid color"})
        for a, b, record in zip(images, repeated, params):
            np.testing.assert_array_equal(a, b)
            self.assertTrue(-15 <= record["hue_degrees"] <= 15)
            self.assertTrue(.75 <= record["saturation_factor"] <= 1.25)
            self.assertTrue(.75 <= record["brightness_factor"] <= 1.25)
            self.assertTrue(0 <= record["blur_sigma"] <= 1.5)
            self.assertTrue(.4 <= record["scale_longest_side"] <= 1.)
        np.testing.assert_array_equal(source, before)
        self.assertFalse(foreground_mask(np.ones((5, 5, 3), np.float32)).any())

    def test_only_selected_parent_children_fit_scaler_and_portable_inference_needs_no_cache(self):
        rng = np.random.default_rng(42)
        bank = rng.normal(size=(12, 6, 8)).astype(np.float32)
        ids = np.array([0, 1, 6, 7])[:, None]; labels = np.array(["a", "a", "b", "b"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bank.npy"; np.save(path, bank)
            fitted = AugmentedTrainingClassifier(make_pipeline(GaussianNB(), 3), str(path)).fit(ids, labels)
            pipeline = fitted_pipeline(fitted)
            self.assertEqual(pipeline.named_steps["scale"].n_samples_seen_, 24)
            expected = pipeline.named_steps["normalize"].transform(bank[ids[:, 0]].reshape(-1, 8)).mean(axis=0)
            np.testing.assert_allclose(pipeline.named_steps["scale"].mean_, expected, atol=1e-7)
            by_id = fitted.predict(ids)
            np.testing.assert_array_equal(by_id, fitted.predict(bank[ids[:, 0], 0]))
        self.assertEqual(len(fitted.predict(bank[:2, 0])), 2)

    def test_group_calibration_accepts_parent_ids_and_production_features(self):
        rng = np.random.default_rng(42)
        bank = rng.normal(size=(18, 6, 8)).astype(np.float32)
        labels = np.array(["a"] * 9 + ["b"] * 9); ids = np.arange(18)[:, None]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bank.npy"; np.save(path, bank)
            base = AugmentedTrainingClassifier(make_pipeline(SVC(), 3), str(path))
            folds = list(StratifiedKFold(3).split(ids, labels))
            fitted = CalibratedClassifierCV(base, cv=folds, ensemble=False).fit(ids, labels)
            self.assertEqual(fitted_pipeline(fitted).named_steps["scale"].n_samples_seen_, 108)
            probabilities = fitted.predict_proba(bank[:2, 0])
            self.assertEqual(probabilities.shape, (2, 2))
            np.testing.assert_allclose(probabilities.sum(axis=1), 1.)


class OodAndMaskTests(unittest.TestCase):
    def test_cutoff_is_the_training_only_99th_percentile(self):
        rng = np.random.default_rng(42); X = rng.normal(size=(300, 8)); y = np.tile(["a", "b", "c"], 100)
        estimator = make_pipeline(GaussianNB(), 3).fit(X, y)
        reference = fit_ood_reference(estimator, X, y)
        distances, flags = assess_ood(estimator, X, reference)
        self.assertEqual(reference["training_rows"], 300)
        self.assertAlmostEqual(reference["threshold"], float(np.quantile(distances, .99, method="higher")), places=5)
        self.assertLessEqual(flags.mean(), .01 + 1e-6)
        _, all_ood = assess_ood(estimator, X, {**reference, "threshold": -1.})
        self.assertTrue(all_ood.all())

    def test_mask_warning_strict_boundaries(self):
        self.assertIsNotNone(mask_size_warning(.099))
        self.assertIsNotNone(mask_size_warning(.951))
        self.assertIsNone(mask_size_warning(.10))
        self.assertIsNone(mask_size_warning(.95))
        self.assertIsNone(mask_size_warning(None))


if __name__ == "__main__":
    unittest.main(verbosity=2)
