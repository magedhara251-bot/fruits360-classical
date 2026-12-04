"""Score the deployed classifier on real phone photos without retraining anything."""
import argparse
import json
from pathlib import Path

import joblib

from config import ARTIFACTS, PHONE_HOLDOUT
from train import evaluate_phone, json_write


def score(folder: Path, artifacts: Path = ARTIFACTS):
    """Keep this external-domain score separate from official Test and validation."""
    bundle = joblib.load(artifacts / "best_model.joblib")
    result = evaluate_phone(bundle["estimator"], folder, bundle["classes"], artifacts, suffix="phone_holdout_current")
    result["model_version"] = bundle["version"]
    json_write(artifacts / "phone_holdout_current.json", result)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=PHONE_HOLDOUT)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    score(args.folder, args.artifacts)
