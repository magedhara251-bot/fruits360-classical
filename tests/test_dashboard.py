"""Exercise Streamlit rendering, every baseline model, and batch upload handling."""
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import joblib
import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ARTIFACTS, ROOT


@unittest.skipUnless((ARTIFACTS / "best_model.joblib").exists(), "Run train.py first")
class DashboardTests(unittest.TestCase):
    def test_random_test_button_shows_true_class_and_retains_input(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        next(button for button in app.button if button.label == "Load a random Test image").click().run()
        self.assertEqual(len(app.exception), 0, [e.message for e in app.exception])
        sample = app.session_state["test_image"]
        self.assertTrue(sample["relative_path"].startswith("Test/"))
        self.assertTrue(any(f"True class: <strong>{sample['label']}</strong>" in item.value for item in app.markdown))
        app.sidebar.selectbox[0].select("Gaussian NB").run()
        self.assertEqual(len(app.exception), 0, [e.message for e in app.exception])
        self.assertEqual(app.session_state["test_image"]["relative_path"], sample["relative_path"])
        next(button for button in app.button if button.label == "Load a random Test image").click().run()
        self.assertNotEqual(app.session_state["test_image"]["relative_path"], sample["relative_path"])

    def test_all_model_choices_render(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        self.assertEqual(len(app.exception), 0, [e.message for e in app.exception])
        for choice in ["KNN", "Random Forest", "Gaussian NB", "SVM"]:
            app.sidebar.selectbox[0].select(choice).run()
            self.assertEqual(len(app.exception), 0, [e.message for e in app.exception])

    def test_batch_upload_and_corrupt_image(self):
        bundle = joblib.load(ARTIFACTS / "best_model.joblib")
        image = Image.fromarray(bundle["prototypes"][0]["preview"])
        stream = io.BytesIO(); image.save(stream, format="PNG")
        class Uploaded(io.BytesIO):
            def __init__(self, name, data):
                super().__init__(data); self.name = name
        files = [Uploaded("one.png", stream.getvalue()), Uploaded("two.png", stream.getvalue()), Uploaded("bad.jpg", b"corrupt")]
        with patch("streamlit.file_uploader", return_value=files):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
            app.toggle[0].set_value(True).run()
        self.assertEqual(len(app.exception), 0, [e.message for e in app.exception])
        self.assertTrue(any("bad.jpg" in item.value for item in app.warning))
        self.assertTrue(any("Batch results" in item.value for item in app.subheader))

    def test_supported_fruits_gallery_has_every_saved_class(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        self.assertEqual(len(app.exception), 0, [e.message for e in app.exception])
        gallery = next(item for item in app.sidebar.expander if item.label.startswith("Supported fruits"))
        images = gallery.get("image")
        bundle = joblib.load(ARTIFACTS / "best_model.joblib")
        self.assertEqual(len(images), len(bundle["classes"]))
        captions = " ".join(str(item.proto) for item in images)
        for label in bundle["classes"]:
            self.assertIn(label, captions)
        app.sidebar.text_input(key="supported_fruit_query").set_value("Mango").run()
        gallery = next(item for item in app.sidebar.expander if item.label.startswith("Supported fruits"))
        self.assertEqual(len(gallery.get("image")), 2)

    def test_ood_warning_is_visible_for_a_flagged_upload(self):
        from ood import OOD_MESSAGE
        bundle = joblib.load(ARTIFACTS / "best_model.joblib")
        if "ood" not in bundle:
            self.skipTest("Run augmented training to create the OOD reference")
        buffer = io.BytesIO(); Image.fromarray(bundle["prototypes"][0]["preview"]).save(buffer,format="PNG")
        uploaded = io.BytesIO(buffer.getvalue()); uploaded.name = "warning_fixture.png"
        with patch("streamlit.file_uploader", return_value=[uploaded]), patch("inference.assess_ood", return_value=(np.array([1e5]), np.array([True]))):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
        self.assertEqual(len(app.exception),0,[e.message for e in app.exception])
        self.assertTrue(any(OOD_MESSAGE in warning.value for warning in app.warning))


if __name__ == "__main__":
    unittest.main(verbosity=2)
