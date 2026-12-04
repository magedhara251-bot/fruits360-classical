"""Verify classical segmentation geometry, safe fallbacks, and exact feature reuse."""
from pathlib import Path
import io
import sys
import unittest

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features import describe, extract
from inference import predict_images
from preprocess import isolate_fruit, prepare_input


def sample():
    """A synthetic foreground fixture, not a claimed phone-holdout photograph."""
    image = Image.new("RGB", (320, 220), (35, 95, 170))
    ImageDraw.Draw(image).ellipse((100, 35, 225, 190), fill=(215, 40, 35))
    return image


class PreprocessingTests(unittest.TestCase):
    def test_crops_pads_square_and_whitens_background(self):
        image = sample(); before = np.asarray(image).copy()
        processed, details = isolate_fruit(image)
        self.assertEqual(details["status"], "applied")
        self.assertEqual(processed.width, processed.height)
        self.assertLess(processed.width, image.width)
        self.assertTrue(np.all(np.asarray(processed)[0] == 255))
        self.assertTrue(np.all(np.asarray(processed)[:, 0] == 255))
        center = np.asarray(processed)[processed.height // 2, processed.width // 2]
        self.assertGreater(int(center[0]), int(center[2]) + 100)
        np.testing.assert_array_equal(np.asarray(image), before)

    def test_off_preserves_original_and_feature_values(self):
        image = sample(); processed, details = prepare_input(image, enabled=False)
        self.assertEqual(details["status"], "off")
        np.testing.assert_array_equal(np.asarray(image), np.asarray(processed))
        stream = io.BytesIO(); image.save(stream, format="PNG")
        np.testing.assert_array_equal(describe(processed)[0], extract(stream.getvalue()))

    def test_uniform_and_tiny_inputs_fall_back_safely(self):
        for image in [Image.new("RGB", (180, 100), "white"), Image.new("RGB", (8, 8), "red")]:
            processed, details = isolate_fruit(image)
            self.assertEqual(details["status"], "fallback")
            np.testing.assert_array_equal(np.asarray(processed), np.asarray(image))

    def test_upload_inference_uses_the_unchanged_descriptor(self):
        class Estimator:
            classes_ = np.array(["a", "b", "c"])
            def predict(self, X):
                self.seen = X.copy(); return np.array(["a"] * len(X))
            def predict_proba(self, X):
                return np.tile([.8, .15, .05], (len(X), 1))
        class Cluster:
            def predict(self, X):
                return np.zeros(len(X), int)
        image = sample(); stream = io.BytesIO(); image.save(stream, format="PNG")
        estimator = Estimator()
        result, errors = predict_images(estimator, Cluster(), [("fixture.png", stream.getvalue())], preprocess_uploads=True)
        processed, _ = prepare_input(image, enabled=True)
        np.testing.assert_array_equal(estimator.seen[0], describe(processed)[0])
        self.assertEqual(result.iloc[0].preprocessing, "applied")
        self.assertFalse(errors)


if __name__ == "__main__":
    unittest.main(verbosity=2)
