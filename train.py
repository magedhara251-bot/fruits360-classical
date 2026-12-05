"""Run the complete classical Fruits-360 experiment, from audit to final report."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from config import (ARTIFACTS, FINAL_PER_CLASS, N_CLASSES, PHONE_HOLDOUT, SEED,
                    TUNING_PER_CLASS, choose_classes)
from data import (audit_official_overlap, cached_load, grouped_folds, inspect_dataset,
                  manifest, select_training)
from evaluate import (block_importance, cluster_plot, clustering_metrics, comparison_plot,
                      confusion_plots, curves, diagnose, metrics, plot_balance, write_report)
from features import FEATURE_VERSION
from features import open_rgb
from models import fitted_pipeline, make_clusterer, recommendation, refit_model, searches


def json_write(path: Path, value):
    """Write reproducible readable metadata with support for numpy scalar values."""
    path.write_text(json.dumps(value, indent=2, default=lambda v: v.item() if isinstance(v, np.generic) else str(v)), encoding="utf-8")


def prototypes(estimator, X: np.ndarray, table: pd.DataFrame, fallback_previews: dict | None = None) -> list[dict]:
    """Pick one real training image closest to each predicted-class centroid."""
    space = fitted_pipeline(estimator)[:-1].transform(X)
    result = []
    for label in sorted(table.label.unique()):
        ids = np.flatnonzero(table.label.to_numpy() == label)
        centroid = space[ids].mean(axis=0)
        closest = ids[np.argmin(np.linalg.norm(space[ids] - centroid, axis=1))]
        path = Path(table.iloc[closest].path)
        if path.is_file():
            preview = np.asarray(open_rgb(path).resize((100, 100)))
        elif fallback_previews and label in fallback_previews:
            # A relocated project can retrain from the supplied .npy features;
            # saved reference pixels avoid requiring the old machine's file paths.
            preview = fallback_previews[label]
        else:
            raise FileNotFoundError(f"Training reference missing for {label}: {path}")
        result.append({"class": label, "path": table.iloc[closest].path,
                       "centroid": centroid.astype(np.float32),
                       "preview": preview})
    return result


def evaluate_phone(estimator, folder: Path, classes: list[str], out: Path, suffix="phone_holdout") -> dict:
    """Score real user photos separately; never use them for selection or retraining."""
    from retrain import load_labeled_folder
    from features import describe
    from preprocess import prepare_input
    table, X, _, _, bad = load_labeled_folder(folder, classes, purpose="phone")
    bad.to_csv(out / f"{suffix}_corrupt.csv", index=False)
    if len(table) == 0:
        result = {"status": "not provided", "images": 0, "metrics": None,
                  "preprocessing_comparison": {
                      "off": {"status": "not provided", "images": 0, "metrics": None},
                      "on": {"status": "not provided", "images": 0, "metrics": None}},
                  "note": "Add your own phone photos under phone_holdout/<exact class name>/. No score is fabricated."}
    else:
        predicted = estimator.predict(X)
        observed = sorted(table.label.unique())
        processed_features, processing_details = [], []
        for file in table.path:
            processed, details = prepare_input(open_rgb(file), enabled=True)
            processed_features.append(describe(processed)[0]); processing_details.append(details)
        processed_predictions = estimator.predict(np.stack(processed_features))
        comparison = {
            "off": {"status": "evaluated", "images": len(table),
                    "metrics": metrics(table.label, predicted, labels=observed),
                    "macro_over_all_project_classes": metrics(table.label, predicted, labels=classes)},
            "on": {"status": "evaluated", "images": len(table),
                   "metrics": metrics(table.label, processed_predictions, labels=observed),
                   "macro_over_all_project_classes": metrics(table.label, processed_predictions, labels=classes),
                   "segmentation_applied": sum(d["status"] == "applied" for d in processing_details),
                   "original_image_fallbacks": sum(d["status"] == "fallback" for d in processing_details)}}
        # Macro over observed labels; also report fixed-50 macro for full transparency.
        result = {"status": "evaluated", "images": len(table), "classes_present": observed,
                  "metrics": metrics(table.label, predicted, labels=observed),
                  "macro_over_all_project_classes": metrics(table.label, predicted, labels=classes),
                  "preprocessing_comparison": comparison,
                  "note": "Separate user-photo holdout; not used for training, recommendation or tuning."}
        pd.DataFrame({"path": table.path, "true_class": table.label, "prediction_preprocessing_off": predicted,
                      "prediction_preprocessing_on": processed_predictions,
                      "segmentation_status": [d["status"] for d in processing_details],
                      "mask_fraction": [d.get("foreground_fraction") for d in processing_details],
                      "mask_warning": [d.get("mask_warning") for d in processing_details]}).to_csv(out / f"{suffix}_predictions.csv", index=False)
    comparison_rows = [{"preprocessing": mode, "status": item["status"], "images": item["images"],
                        **(item["metrics"] or {"accuracy": None, "precision_macro": None, "recall_macro": None, "f1_macro": None}),
                        "segmentation_fallbacks": item.get("original_image_fallbacks", 0)}
                       for mode, item in result["preprocessing_comparison"].items()]
    pd.DataFrame(comparison_rows).to_csv(out / f"{suffix}_preprocessing_comparison.csv", index=False)
    json_write(out / f"{suffix}.json", result)
    return result


def run(args):
    """Tune only within Training, freeze choices, refit larger subsets, then open Test."""
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir(exist_ok=True)
    cache = args.cache.resolve(); cache.mkdir(parents=True, exist_ok=True)
    begin = perf_counter()
    root, source_balance, inspection = inspect_dataset(args.data, out)
    print("DATASET INSPECTION (before loading features):", json.dumps(inspection), flush=True)
    class_file = out / "class_list.json"
    classes = json.loads(class_file.read_text()) if class_file.exists() else choose_classes(source_balance.Training.to_dict())
    if len(classes) != N_CLASSES or not set(classes) <= set(source_balance.index):
        raise ValueError("Saved class list conflicts with N_CLASSES or dataset. Choose a fresh --out directory after changing class count.")
    json_write(class_file, classes)
    balance = source_balance.loc[classes]
    balance.to_csv(out / "selected_class_balance.csv"); plot_balance(balance, out)
    training = manifest(root, "Training", classes)
    excluded_names = training.attrs.get("filename_exclusions", [])
    for item in excluded_names:
        try:
            image = open_rgb(item["path"])
            item["image_status"] = f"readable RGB {image.size}; excluded only because frame identity is ambiguous"
        except (OSError, ValueError, SyntaxError) as exc:
            item["image_status"] = f"corrupt: {exc}"
    pd.DataFrame(excluded_names, columns=["path", "reason", "image_status"]).to_csv(out / "filename_exclusions.csv", index=False)
    print(f"Decoding/auditing all {len(training):,} selected-class Training images; Test remains closed.", flush=True)
    t = perf_counter()
    table, all_X, all_thumbs, all_hashes, corrupt = cached_load(training, cache, "Training", args.workers)
    feature_seconds = perf_counter() - t
    corrupt.to_csv(out / "corrupt_training.csv", index=False)
    # Both samplers use the same seeded per-group ordering, hence the tuning sample
    # is nested inside the larger final sample. No image-wise random split occurs.
    tune_table = select_training(table, args.tuning_per_class)
    final_table = select_training(table, args.final_per_class)
    if not set(tune_table.path) <= set(final_table.path):
        raise ValueError("Final subset must contain all tuning examples. Increase --final-per-class.")
    lookup = {path: i for i, path in enumerate(table.path)}
    tune_ids = np.array([lookup[path] for path in tune_table.path])
    final_ids = np.array([lookup[path] for path in final_table.path])
    tune_X, tune_thumbs, tune_hashes = all_X[tune_ids], all_thumbs[tune_ids], all_hashes[tune_ids]
    final_X, final_thumbs, final_hashes = all_X[final_ids], all_thumbs[final_ids], all_hashes[final_ids]
    outer, outer_audit = grouped_folds(tune_table, tune_thumbs, tune_hashes, 5)
    dev_ids, validation_ids = outer[0]
    dev = tune_table.iloc[dev_ids].reset_index(drop=True)
    validation = tune_table.iloc[validation_ids].reset_index(drop=True)
    X, y = tune_X[dev_ids], dev.label.to_numpy()
    Xv, yv = tune_X[validation_ids], validation.label.to_numpy()
    folds, cv_audit = grouped_folds(dev, tune_thumbs[dev_ids], tune_hashes[dev_ids], 3)
    final_folds, final_cv_audit = grouped_folds(final_table, final_thumbs, final_hashes, 3)
    tune_table.to_csv(out / "tuning_manifest.csv", index=False)
    final_table.to_csv(out / "final_training_manifest.csv", index=False)
    dev.to_csv(out / "development_manifest.csv", index=False)
    validation.to_csv(out / "validation_manifest.csv", index=False)
    json_write(out / "split_audit.json", {"held_out_validation": outer_audit[0], "tuning_cv": cv_audit,
        "final_calibration_cv": final_cv_audit, "seed": SEED,
        "limitation": "Temporal blocks and defined visual duplicate checks are proxies; no specimen IDs are available."})
    sample_sizes = {"classes": len(classes), "training_images_audited": len(training), "readable_training_images": len(table),
                    "ambiguous_training_filenames_excluded": len(excluded_names),
                    "corrupt_training_images": len(corrupt), "tuning_pool": len(tune_table),
                    "tuning_target_per_class": args.tuning_per_class, "development_after_purge": len(dev),
                    "held_out_validation": len(validation), "final_training_subset": len(final_table),
                    "final_target_per_class": args.final_per_class,
                    "feature_extraction_or_cache_seconds": feature_seconds}
    pd.DataFrame({"tuning": tune_table.groupby("label").size(), "development": dev.groupby("label").size(),
                  "validation": validation.groupby("label").size(), "final_training": final_table.groupby("label").size()}).to_csv(out / "sample_sizes_by_class.csv")
    print("SAMPLE SIZES:", json.dumps(sample_sizes), flush=True)
    rows, settings, development_models = [], {}, {}
    for name, search in searches(folds, cache / "pipeline", args.thorough).items():
        print(f"TUNING {name} ...", flush=True)
        start = perf_counter(); search.fit(X, y); search_seconds = perf_counter() - start
        settings[name] = search.best_estimator_
        pd.DataFrame(search.cv_results_).to_csv(out / f"search_{name.replace(' ', '_')}.csv", index=False)
        start = perf_counter(); fitted = refit_model(name, search.best_estimator_, X, y, folds)
        dev_fit_seconds = perf_counter() - start
        development_models[name] = fitted
        train_metric = metrics(y, fitted.predict(X), labels=classes)
        start = perf_counter(); pred = fitted.predict(Xv); elapsed = perf_counter() - start
        val_metric = metrics(yv, pred, labels=classes)
        flag, fix = diagnose(train_metric["f1_macro"], val_metric["f1_macro"])
        row = {"model": name, "cv_f1_macro": search.best_score_,
               "cv_std": search.cv_results_["std_test_score"][search.best_index_],
               "cv_train_f1_macro": search.cv_results_["mean_train_score"][search.best_index_],
               "train_f1_macro": train_metric["f1_macro"],
               **{f"validation_{k}": v for k, v in val_metric.items()},
               "train_validation_gap": train_metric["f1_macro"] - val_metric["f1_macro"],
               "search_seconds": search_seconds, "development_fit_seconds": dev_fit_seconds,
               "validation_predict_ms_per_image": elapsed / len(yv) * 1000,
               "diagnosis": flag, "suggested_fix": fix, "best_parameters": json.dumps(search.best_params_)}
        rows.append(row)
        print(f"  CV F1={search.best_score_:.4f}; train={row['train_f1_macro']:.4f}; validation={row['validation_f1_macro']:.4f}; {flag}; search={search_seconds:.1f}s", flush=True)
    comparison = pd.DataFrame(rows)
    best, reason = recommendation(comparison)
    # Freeze model selection BEFORE final fitting, Test feature extraction or metrics.
    json_write(out / "frozen_selection.json", {"best_model": best, "reason": reason, "seed": SEED,
        "best_parameters": {n: p.get_params(deep=False) for n, p in settings.items()},
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(), "test_opened": False})
    print(f"FROZEN RECOMMENDATION: {best}. {reason}", flush=True)
    comparison.to_csv(out / "development_comparison.csv", index=False)
    print("Generating group-safe learning/validation curves and feature-family importance ...", flush=True)
    curve_parameter = curves(settings[best], X, y, folds, out, best, args.thorough)
    block_importance(development_models[best], Xv, yv, out)
    final_models = {}
    for name, tuned in settings.items():
        print(f"FINAL FIT {name} on {len(final_table):,} Training examples ...", flush=True)
        start = perf_counter(); final_models[name] = refit_model(name, tuned, final_X, final_table.label.to_numpy(), final_folds)
        duration = perf_counter() - start
        comparison.loc[comparison.model == name, "final_fit_seconds"] = duration
        joblib.dump(final_models[name], out / "models" / f"{name.replace(' ', '_')}.joblib",
                    compress=("xz", 3) if name == "Random Forest" else 3)
    clusterer = make_clusterer(len(classes))
    start = perf_counter(); clusterer.fit(final_X); cluster_fit_seconds = perf_counter() - start
    profiles = pd.crosstab(clusterer.named_steps["model"].labels_, final_table.label)
    profiles.index.name = "cluster"; profiles.to_csv(out / "cluster_profiles.csv")
    joblib.dump(clusterer, out / "kmeans.joblib", compress=3)
    best_estimator = final_models[best]
    bundle = {"schema_version": 1, "name": best, "estimator": best_estimator, "classes": classes,
              "feature_version": FEATURE_VERSION, "prototypes": prototypes(best_estimator, final_X, final_table),
              "version": "baseline", "recommended_reason": reason}
    joblib.dump(bundle, out / "best_model.joblib", compress=3)
    # Raw handcrafted features are retained for reproducible dashboard retraining.
    for name, array in [("final_features", final_X), ("final_thumbnails", final_thumbs), ("final_hashes", final_hashes)]:
        np.save(out / f"{name}.npy", array, allow_pickle=False)
    print("All models/settings frozen. Opening official Test for the one final evaluation ...", flush=True)
    test_table, Xt, tt, th, bad_test = cached_load(manifest(root, "Test", classes), cache, "Test", args.workers)
    bad_test.to_csv(out / "corrupt_test.csv", index=False)
    test_table.to_csv(out / "test_manifest.csv", index=False)
    yt = test_table.label.to_numpy()
    for name, estimator in final_models.items():
        start = perf_counter(); predicted = estimator.predict(Xt); elapsed = perf_counter() - start
        result = metrics(yt, predicted, labels=classes)
        mask = comparison.model == name
        for metric, value in result.items():
            comparison.loc[mask, f"test_{metric}"] = value
        comparison.loc[mask, "test_predict_seconds"] = elapsed
        comparison.loc[mask, "test_predict_ms_per_image"] = elapsed / len(yt) * 1000
        slug = name.replace(" ", "_")
        confusion_plots(yt, predicted, classes, out, slug)
        pd.DataFrame({"relative_path": test_table.relative_path, "true_class": yt, "predicted_class": predicted}).to_csv(out / f"test_predictions_{slug}.csv", index=False)
    cluster_labels = clusterer.predict(Xt)
    embedding = clusterer[:-1].transform(Xt)
    clustering = clustering_metrics(embedding, cluster_labels, yt)
    clustering.update(fit_seconds=cluster_fit_seconds, requested_clusters=len(classes),
                      interpretation="Cluster IDs are arbitrary; ARI compares partitions without relabeling. K equals the configured class count, not a tuned Test optimum.")
    json_write(out / "clustering_metrics.json", clustering)
    cluster_plot(embedding, cluster_labels, clusterer.named_steps["model"].cluster_centers_, out)
    overlap = audit_official_overlap(final_table, test_table, final_thumbs, tt, final_hashes, th)
    json_write(out / "official_split_overlap.json", overlap)
    phone = evaluate_phone(best_estimator, args.phone_holdout, classes, out)
    comparison.to_csv(out / "model_comparison.csv", index=False)
    comparison_plot(comparison, out)
    sample_sizes.update(official_test_readable=len(test_table), official_test_corrupt=len(bad_test))
    json_write(out / "sample_sizes.json", sample_sizes)
    summary = {"best_model": best, "recommendation": reason, "sample_sizes": sample_sizes,
               "clustering": clustering, "official_overlap_audit": overlap, "phone_holdout": phone,
               "curve_parameter": curve_parameter, "total_seconds": perf_counter() - begin,
               "probability_note": "SVM uses sigmoid calibration on purged group folds. Other model probabilities are uncalibrated. No score is a guarantee.",
               "data_root": str(root), "feature_version": FEATURE_VERSION, "seed": SEED,
               "scope": f"{len(classes)} selected classes; tuning sample and larger final sample from Training only. Official Test is reported once after selection."}
    json_write(out / "summary.json", summary)
    write_report(comparison, summary, out)
    print("\nFINAL RESULTS\n" + comparison[["model", "cv_f1_macro", "train_f1_macro", "validation_f1_macro", "test_accuracy", "test_precision_macro", "test_recall_macro", "test_f1_macro", "final_fit_seconds", "test_predict_seconds", "diagnosis"]].to_string(index=False), flush=True)
    print("CLUSTERING:", json.dumps(clustering), flush=True)
    print("PHONE HOLDOUT:", json.dumps(phone), flush=True)
    print(f"Results saved to {out}; total elapsed {summary['total_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=ARTIFACTS)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--tuning-per-class", type=int, default=TUNING_PER_CLASS)
    parser.add_argument("--final-per-class", type=int, default=FINAL_PER_CLASS)
    parser.add_argument("--phone-holdout", type=Path, default=PHONE_HOLDOUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--thorough", action="store_true", help="More candidates and PCA component choices")
    parser.add_argument("--augment-copies", type=int, default=5, help="Training-only copies per source; 0 reproduces the original studio experiment")
    parser.add_argument("--frozen-artifacts", type=Path, default=ARTIFACTS, help="Existing baseline class list, models and identical parent manifests")
    parser.add_argument("--backgrounds-dir", type=Path, default=None, help="Dedicated background photos; defaults to two CC0 photographic textures")
    arguments = parser.parse_args()
    if arguments.tuning_per_class <= 0 or (arguments.final_per_class > 0 and arguments.final_per_class <= arguments.tuning_per_class):
        parser.error("Use a positive tuning cap and a larger final cap (or --final-per-class 0).")
    if arguments.augment_copies < 0:
        parser.error("--augment-copies cannot be negative")
    if arguments.augment_copies and not (arguments.frozen_artifacts / "models" / "SVM.joblib").exists():
        parser.error("First build the frozen studio baseline using --augment-copies 0, then rerun with --augment-copies 5 and the same class list and data.")
    with threadpool_limits(limits=2):
        if arguments.augment_copies:
            from train_augmented import run_augmented
            if arguments.out.resolve() == arguments.frozen_artifacts.resolve():
                from deploy_artifacts import deploy_artifacts
                target = arguments.out
                arguments.out = arguments.cache / ("run_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")) / "artifacts"
                run_augmented(arguments)
                print("Previous model backup:", deploy_artifacts(arguments.out, target), flush=True)
            else:
                run_augmented(arguments)
        else:
            run(arguments)
