"""Publish a completed local training run with backups and the model bundle last."""
from datetime import datetime, timezone
from pathlib import Path
import shutil


def deploy_artifacts(source: Path, destination: Path) -> Path:
    """Copy only a completed, reviewable run; never remove original images or caches."""
    source, destination = source.resolve(), destination.resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("Use separate staging and deployment folders")
    for required in ("best_model.joblib", "summary.json", "model_comparison.csv", "kmeans.joblib"):
        if not (source / required).is_file():
            raise ValueError(f"Training run is incomplete: missing {required}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    backup = destination.parent / ".cache" / "deployment_backups" / stamp
    if destination.exists():
        shutil.copytree(destination, backup, ignore=shutil.ignore_patterns(".retrain_cache", "backups", "retraining"))
    files = sorted((file for file in source.rglob("*") if file.is_file()), key=lambda file: file.name == "best_model.joblib")
    for file in files:
        target = destination / file.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".pending")
        shutil.copy2(file, temporary)
        temporary.replace(target)
    return backup
