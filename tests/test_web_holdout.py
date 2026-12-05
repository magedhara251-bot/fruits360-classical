"""Protect the independent web cohort and its deliberately coarse label semantics."""
from pathlib import Path
import hashlib
import json
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from augmentation import photo_backgrounds
from config import ROOT
from score_web import fruit_type, WEB_TYPES


class WebTypeTests(unittest.TestCase):
    def test_type_mapping_does_not_pretend_numbered_varieties_are_known(self):
        self.assertEqual(fruit_type("Strawberry 3"), "Strawberry")
        self.assertEqual(fruit_type("Kiwi 2"), "Kiwi")
        self.assertEqual(fruit_type("Tomato Cherry Orange 1"), "Other predicted class")
        self.assertEqual(fruit_type("Mango 1"), "Other predicted class")

    def test_web_holdout_cannot_supply_training_backgrounds(self):
        with self.assertRaisesRegex(ValueError, "holdout"):
            photo_backgrounds(ROOT / "data/web_holdout")


@unittest.skipUnless((ROOT / "data/web_holdout/SOURCES.csv").exists(), "Restore the frozen web metadata first")
class FrozenWebTests(unittest.TestCase):
    def test_frozen_provenance_has_five_open_license_photos_per_type(self):
        folder = ROOT / "data/web_holdout"
        table = pd.read_csv(folder / "SOURCES.csv")
        manifest = json.loads((folder / "DATASET.json").read_text())
        self.assertEqual(len(table), 40); self.assertEqual(set(table.type), set(WEB_TYPES))
        self.assertTrue((table.groupby("type").size() == 5).all())
        self.assertEqual(table.original_sha1.nunique(), 40)
        self.assertTrue(table.source_url.str.startswith("https://commons.wikimedia.org/wiki/").all())
        self.assertTrue(table.license.str.lower().str.contains("cc by|cc0|public domain", regex=True).all())
        self.assertTrue((table.role == "test_only").all())
        self.assertTrue(manifest["frozen_before_evaluation"])
        self.assertEqual(hashlib.sha256((folder / "SOURCES.csv").read_bytes()).hexdigest(), manifest["sources_sha256"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
