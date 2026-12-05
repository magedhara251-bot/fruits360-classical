"""Meaningful invariants: feature parity, independent splits, persistence, and uploads."""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ARTIFACTS, N_CLASSES
from data import find_near_duplicates, purge_split
from features import describe, extract
from inference import predict_images
from models import fitted_pipeline, make_pipeline
from retrain import check_separate_folders, retrain_best
from sklearn.naive_bayes import GaussianNB


class FeatureTests(unittest.TestCase):
    def test_training_and_upload_descriptor_parity(self):
        rng = np.random.default_rng(42)
        image = Image.fromarray(rng.integers(0, 255, (61, 87, 3), dtype=np.uint8))
        stream = io.BytesIO(); image.save(stream, format="PNG")
        actual = extract(stream.getvalue())
        np.testing.assert_array_equal(actual, describe(image)[0])
        self.assertEqual(actual.shape, (644,)); self.assertTrue(np.isfinite(actual).all())

    def test_corrupt_file_rejected(self):
        with self.assertRaises(OSError):
            extract(b"not an image")

    def test_scaler_is_fit_on_training_only(self):
        rng = np.random.default_rng(42)
        train = rng.normal(size=(40, 10)); validation = rng.normal(1000, 1, (10, 10))
        pipeline = make_pipeline(GaussianNB(), pca_components=3)
        pipeline.fit(train, np.tile([0, 1], 20))
        expected = pipeline.named_steps["normalize"].transform(train).mean(axis=0)
        np.testing.assert_allclose(pipeline.named_steps["scale"].mean_, expected)
        before = pipeline.named_steps["scale"].mean_.copy()
        pipeline.predict(validation)
        np.testing.assert_array_equal(pipeline.named_steps["scale"].mean_, before)


class SplitTests(unittest.TestCase):
    def test_visual_and_temporal_overlaps_are_purged(self):
        table = pd.DataFrame({"label": ["a"] * 4, "sequence": ["s"] * 4,
                              "frame": [10, 100, 295, 300], "group": ["train"] * 3 + ["valid"],
                              "sha256": ["1", "2", "3", "4"]})
        thumbs = np.array([[.0] * 192, [.8] * 192, [.4] * 192, [.8] * 192], dtype=np.float32)
        hashes = np.zeros((4, 64), bool)
        ids, audit = purge_split(table, thumbs, hashes, np.array([0, 1, 2]), np.array([3]))
        self.assertEqual(ids.tolist(), [0]); self.assertEqual(audit["additional_visual_rows"], 1)
        self.assertEqual(audit["temporal_rows"], 1)

    def test_duplicate_requires_color_and_hash_agreement(self):
        a = np.zeros((2, 192), np.float32); b = np.zeros((1, 192), np.float32)
        ah = np.zeros((2, 64), bool); ah[1, :10] = True
        result = find_near_duplicates(a, b, ah, np.zeros((1, 64), bool))
        self.assertEqual(result.tolist(), [True, False])

    def test_holdout_copies_and_nested_folders_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); new = root / "new"; phone = root / "phone"
            (new / "a").mkdir(parents=True); (phone / "a").mkdir(parents=True)
            (new / "a" / "renamed.jpg").write_bytes(b"same photo")
            (phone / "a" / "original.jpg").write_bytes(b"same photo")
            with self.assertRaisesRegex(ValueError, "copied"):
                check_separate_folders(new, phone)
            with self.assertRaisesRegex(ValueError, "non-nested"):
                check_separate_folders(new, new / "holdout")


@unittest.skipUnless((ARTIFACTS / "best_model.joblib").exists(), "Run train.py first for artifact integration tests")
class ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = joblib.load(ARTIFACTS / "best_model.joblib")
        cls.kmeans = joblib.load(ARTIFACTS / "kmeans.joblib")

    def test_final_training_size_and_class_list(self):
        classes = json.loads((ARTIFACTS / "class_list.json").read_text())
        self.assertEqual(len(classes), N_CLASSES)
        n = len(pd.read_csv(ARTIFACTS / "final_training_manifest.csv"))
        multiplier = self.bundle.get("training_policy", {}).get("augment_copies", 0) + 1
        self.assertEqual(fitted_pipeline(self.bundle["estimator"]).named_steps["scale"].n_samples_seen_, n * multiplier)
        self.assertEqual(self.bundle["estimator"].classes_.tolist(), classes)

    def test_batch_corrupt_upload_isolated(self):
        image = Image.fromarray(self.bundle["prototypes"][0]["preview"])
        stream = io.BytesIO(); image.save(stream, format="PNG")
        result, errors = predict_images(self.bundle["estimator"], self.kmeans,
            [("one.png", stream.getvalue()), ("two.png", stream.getvalue()), ("bad.jpg", b"bad")])
        self.assertEqual(len(result), 2); self.assertIn("bad.jpg", errors)
        self.assertEqual(result.iloc[0].prediction, result.iloc[1].prediction)
        self.assertTrue(result.confidence.between(0, 1).all())
        self.assertTrue((result.top_1_probability >= result.top_2_probability).all())

    def test_saved_internal_split_has_no_group_or_exact_overlap(self):
        train = pd.read_csv(ARTIFACTS / "development_manifest.csv")
        valid = pd.read_csv(ARTIFACTS / "validation_manifest.csv")
        self.assertFalse(set(train.group) & set(valid.group))
        self.assertFalse(set(train.sha256) & set(valid.sha256))

    @unittest.skipUnless((ARTIFACTS / "final_features.npy").exists(), "Run train.py to build the local .npy cache")
    def test_relocated_training_references_use_saved_previews(self):
        from train import prototypes
        table = pd.read_csv(ARTIFACTS / "final_training_manifest.csv").iloc[:6].copy()
        X = np.load(ARTIFACTS / "final_features.npy", mmap_mode="r", allow_pickle=False)[:6]
        table["path"] = [f"Z:/missing_machine_reference/image_{i}.jpg" for i in range(len(table))]
        fallback = {p["class"]: p["preview"] for p in self.bundle["prototypes"]}
        result = prototypes(self.bundle["estimator"], X, table, fallback_previews=fallback)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["preview"].shape, (100, 100, 3))

    def test_phone_scoring_is_separate_and_lists_observed_labels(self):
        from train import evaluate_phone
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); holdout = root / "fixture_holdout"; out = root / "results"; out.mkdir()
            empty = evaluate_phone(self.bundle["estimator"], holdout, self.bundle["classes"], out)
            self.assertEqual(empty["status"], "not provided"); self.assertIsNone(empty["metrics"])
            for item in self.bundle["prototypes"][:2]:
                label = holdout / item["class"]; label.mkdir(parents=True)
                Image.fromarray(item["preview"]).save(label / "software_fixture.png")
            measured = evaluate_phone(self.bundle["estimator"], holdout, self.bundle["classes"], out)
            self.assertEqual(measured["images"], 2)
            self.assertEqual(len(measured["classes_present"]), 2)
            self.assertIn("macro_over_all_project_classes", measured)

    def test_failed_retrain_preserves_model_and_releases_lock(self):
        import shutil
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); artifacts = root / "artifacts"; artifacts.mkdir()
            shutil.copy2(ARTIFACTS / "best_model.joblib", artifacts / "best_model.joblib")
            before = (artifacts / "best_model.joblib").read_bytes()
            with self.assertRaisesRegex(ValueError, "No readable new images"):
                retrain_best(artifacts, root / "empty_new", root / "empty_phone")
            self.assertEqual((artifacts / "best_model.joblib").read_bytes(), before)
            self.assertFalse((artifacts / ".retrain.lock").exists())
            new_class = root / "new" / self.bundle["classes"][0]
            new_class.mkdir(parents=True)
            image = new_class / "protected_test_fixture.png"
            Image.fromarray(self.bundle["prototypes"][0]["preview"]).save(image)
            import hashlib
            pd.DataFrame({"sha256": [hashlib.sha256(image.read_bytes()).hexdigest()]}).to_csv(artifacts / "test_manifest.csv", index=False)
            with self.assertRaisesRegex(ValueError, "official Test file"):
                retrain_best(artifacts, root / "new", root / "empty_phone")
            self.assertEqual((artifacts / "best_model.joblib").read_bytes(), before)
            self.assertFalse((artifacts / ".retrain.lock").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
