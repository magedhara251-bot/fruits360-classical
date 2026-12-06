"""Verify official Test provenance, portable samples and safe input replacement."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ROOT
from demo_data import official_test_catalog, random_test_image


class TestImageTests(unittest.TestCase):
    def test_test_only_catalog_and_no_immediate_repeat(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); artifacts = root / "artifacts"; artifacts.mkdir()
            rows = []
            for i, split in enumerate(["Test", "Test", "Training"]):
                path = root / split / "Kiwi 1" / f"{i}.png"; path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (20, 20), (20, 120, 10 + i)).save(path)
                rows.append({"path": str(path), "relative_path": f"{split}/Kiwi 1/{path.name}", "label": "Kiwi 1",
                             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
            pd.DataFrame(rows).to_csv(artifacts / "test_manifest.csv", index=False)
            catalog = official_test_catalog(artifacts, ["Kiwi 1"])
            self.assertEqual(len(catalog), 2)
            first = random_test_image(catalog, rng=np.random.default_rng(42))
            second = random_test_image(catalog, first["relative_path"], rng=np.random.default_rng(42))
            self.assertNotEqual(first["relative_path"], second["relative_path"])
            self.assertEqual(first["label"], "Kiwi 1")
            self.assertTrue(first["relative_path"].startswith("Test/"))

    def test_changed_test_bytes_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "image.png"; Image.new("RGB", (20, 20)).save(path)
            with self.assertRaisesRegex(ValueError, "verified"):
                random_test_image([{"path": str(path), "relative_path": "Test/Kiwi 1/image.png", "label": "Kiwi 1", "sha256": "wrong"}])

    def test_portable_pool_has_two_exact_test_images_per_supported_class(self):
        index = ROOT / "data/test_samples/index.json"
        if not index.exists():
            self.skipTest("Bundled Test samples are unavailable")
        info = json.loads(index.read_text())
        labels = json.loads((ROOT / "artifacts/class_list.json").read_text())
        catalog = official_test_catalog(ROOT / "missing_artifacts", labels)
        self.assertEqual(len(catalog), 100)
        # Validate the packaged pool directly, independently of local absolute paths.
        counts = {}
        for sample in info["samples"]:
            data = (index.parent / sample["file"]).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), sample["sha256"])
            self.assertTrue(sample["relative_path"].startswith(f"Test/{sample['label']}/"))
            Image.open(io.BytesIO(data)).verify()
            counts[sample["label"]] = counts.get(sample["label"], 0) + 1
        self.assertEqual(set(counts), set(labels))
        self.assertTrue(all(count == 2 for count in counts.values()))
        self.assertEqual(info["license"], "CC BY-SA 4.0")


if __name__ == "__main__":
    unittest.main(verbosity=2)
