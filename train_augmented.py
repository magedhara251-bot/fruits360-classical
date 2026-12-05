"""Retrain frozen classical settings on six scenes per source, with original splits."""
from pathlib import Path
from datetime import datetime, timezone
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import cross_validate

from augmentation import build_bank
from augmented_model import AugmentedTrainingClassifier
from config import N_CLASSES, SEED
from data import cached_load, grouped_folds, inspect_dataset, manifest, select_training, audit_official_overlap
from evaluate import (metrics, diagnose, curves, block_importance, confusion_plots,
                      comparison_plot, plot_balance, clustering_metrics, cluster_plot, write_report)
from features import FEATURE_VERSION
from models import fitted_pipeline, refit_model, recommendation, make_clusterer
from ood import fit_ood_reference


def run_augmented(args):
    """Augment inside fit only; all validation/calibration predictions use originals."""
    from train import json_write, prototypes, evaluate_phone
    started = perf_counter()
    out, frozen, cache = args.out.resolve(), args.frozen_artifacts.resolve(), args.cache.resolve()
    out.mkdir(parents=True, exist_ok=True); (out / "models").mkdir(exist_ok=True)
    classes = json.loads((frozen / "class_list.json").read_text())
    if len(classes) != N_CLASSES:
        raise ValueError("Frozen class list conflicts with N_CLASSES")
    # Read settings before any files can be replaced. Test/phone scores never
    # choose a new C/gamma/kernel after the baseline experiment has seen Test.
    templates = {name: clone(fitted_pipeline(joblib.load(frozen / "models" / f"{name.replace(' ', '_')}.joblib")))
                 for name in ("KNN", "SVM", "Random Forest", "Gaussian NB")}
    previous_scores = pd.read_csv(frozen / "model_comparison.csv")
    json_write(out / "class_list.json", classes)
    root, balance, inspection = inspect_dataset(args.data, out)
    print("DATASET:", json.dumps(inspection), flush=True)
    plot_balance(balance.loc[classes], out)
    original = manifest(root, "Training", classes)
    pd.DataFrame(original.attrs.get("filename_exclusions", []), columns=["path", "reason"]).to_csv(out / "filename_exclusions.csv", index=False)
    t = perf_counter()
    all_table, all_X, thumbs, hashes, bad = cached_load(original, cache, "Training", args.workers)
    raw_seconds = perf_counter() - t
    bad.to_csv(out / "corrupt_training.csv", index=False)
    tuning = select_training(all_table, args.tuning_per_class)
    final = select_training(all_table, args.final_per_class)
    positions = {path: i for i, path in enumerate(all_table.path)}
    final_positions = {path: i for i, path in enumerate(final.path)}
    ti = np.array([positions[path] for path in tuning.path]); fi = np.array([positions[path] for path in final.path])
    tune_X, tune_t, tune_h = all_X[ti], thumbs[ti], hashes[ti]
    final_X, final_t, final_h = all_X[fi], thumbs[fi], hashes[fi]
    outer, outer_audits = grouped_folds(tuning, tune_t, tune_h, 5)
    dev_i, val_i = outer[0]
    dev = tuning.iloc[dev_i].reset_index(drop=True); valid = tuning.iloc[val_i].reset_index(drop=True)
    folds, cv_audits = grouped_folds(dev, tune_t[dev_i], tune_h[dev_i], 3)
    final_cv, final_audits = grouped_folds(final, final_t, final_h, 3)
    for file, table in [("tuning_manifest.csv", tuning), ("final_training_manifest.csv", final),
                        ("development_manifest.csv", dev), ("validation_manifest.csv", valid)]:
        prior = frozen / file
        if prior.exists() and set(pd.read_csv(prior).path) != set(table.path):
            raise ValueError(f"Original parent split changed: {file}. Refusing to claim the same split.")
        table.to_csv(out / file, index=False)
    print(f"IDENTICAL PARENT SPLITS: {len(dev):,} development; {len(valid):,} validation; {len(final):,} final.", flush=True)
    if args.backgrounds_dir:
        for protected in (args.phone_holdout.resolve(), root / "Test"):
            selected = args.backgrounds_dir.resolve()
            if selected == protected or protected in selected.parents or selected in protected.parents:
                raise ValueError("A holdout/Test folder cannot supply augmentation backgrounds")
    t = perf_counter()
    bank_path, augmentation = build_bank(final, final_X, cache / "augmentation", args.augment_copies,
        args.workers, args.backgrounds_dir, out / "augmentation_examples.png")
    augmentation["generation_or_cache_seconds"] = perf_counter() - t
    json_write(out / "augmentation.json", augmentation)
    bank = np.load(bank_path, mmap_mode="r", allow_pickle=False)
    multiplier = bank.shape[1]
    fit_ids = np.array([final_positions[path] for path in dev.path])[:, None]
    valid_ids = np.array([final_positions[path] for path in valid.path])
    final_ids = np.arange(len(final))[:, None]
    y, yv = dev.label.to_numpy(), valid.label.to_numpy()
    X, Xv = tune_X[dev_i], tune_X[val_i]
    json_write(out / "split_audit.json", {"held_out_validation": outer_audits[0], "tuning_cv": cv_audits,
        "final_calibration_cv": final_audits, "same_parent_splits_as_baseline": True,
        "augmentation": "fit-only expansion of each selected Training parent; calibration and validation see only original held-out parents",
        "development_effective_rows": len(dev) * multiplier, "seed": SEED})
    sample_sizes = {"classes": len(classes), "training_images_audited": len(original), "readable_training_images": len(all_table),
        "corrupt_training_images": len(bad), "ambiguous_training_filenames_excluded": len(original.attrs.get("filename_exclusions", [])),
        "tuning_pool": len(tuning), "tuning_target_per_class": args.tuning_per_class,
        "development_after_purge": len(dev), "development_effective_rows": len(dev) * multiplier,
        "held_out_validation": len(valid), "final_training_subset": len(final), "final_target_per_class": args.final_per_class,
        "final_training_effective_rows": len(final) * multiplier, "feature_extraction_or_cache_seconds": raw_seconds}
    print("SAMPLES:", json.dumps(sample_sizes), flush=True)
    rows, development, wrapped = [], {}, {}
    for name, template in templates.items():
        template.set_params(memory=None)
        wrapped[name] = AugmentedTrainingClassifier(template, str(bank_path))
        print(f"AUGMENTED GROUPED CV {name} ...", flush=True)
        t = perf_counter()
        scores = cross_validate(wrapped[name], fit_ids, y, cv=folds, scoring="f1_macro", return_train_score=True,
                                n_jobs=1, error_score="raise")
        cv_seconds = perf_counter() - t
        t = perf_counter(); fitted = refit_model(name, wrapped[name], fit_ids, y, folds)
        fit_seconds = perf_counter() - t; development[name] = fitted
        train_score = metrics(y, fitted.predict(X), labels=classes)
        t = perf_counter(); predicted = fitted.predict(Xv); prediction_seconds = perf_counter() - t
        val_score = metrics(yv, predicted, labels=classes)
        diagnosis, fix = diagnose(train_score["f1_macro"], val_score["f1_macro"])
        old = previous_scores.loc[previous_scores.model == name].iloc[0]
        rows.append({"model": name, "cv_f1_macro": scores["test_score"].mean(), "cv_std": scores["test_score"].std(),
            "cv_train_f1_macro": scores["train_score"].mean(), "train_f1_macro": train_score["f1_macro"],
            **{f"validation_{k}": v for k, v in val_score.items()}, "train_validation_gap": train_score["f1_macro"] - val_score["f1_macro"],
            "search_seconds": 0., "cv_seconds": cv_seconds, "development_fit_seconds": fit_seconds,
            "validation_predict_ms_per_image": prediction_seconds / len(valid) * 1000, "diagnosis": diagnosis,
            "suggested_fix": fix, "best_parameters": old.best_parameters,
            "baseline_validation_f1_macro": old.validation_f1_macro,
            "parameter_selection": "Frozen baseline settings, no new search on official Test or phone photos"})
        print(f"  {name}: train F1={train_score['f1_macro']:.4f}; validation F1={val_score['f1_macro']:.4f}; CV={scores['test_score'].mean():.4f}; fit={fit_seconds:.1f}s", flush=True)
    comparison = pd.DataFrame(rows); best, reason = recommendation(comparison)
    json_write(out / "frozen_selection.json", {"best_model": best, "reason": reason, "test_opened": False,
        "settings": "Frozen baseline hyperparameters", "augmentation": augmentation, "parent_splits": "identical to baseline"})
    print(f"FROZEN AUGMENTED RECOMMENDATION: {best}", flush=True)
    # One additional diagnostic uses the same never-fitted validation parents.
    # It is synthetic stress testing, not a substitute for actual phone photos.
    stress_X = bank[valid_ids, 1:].reshape(-1, final_X.shape[1])
    stress_y = np.repeat(yv, args.augment_copies)
    baseline = refit_model(best, templates[best], X, y, folds)
    ablation = pd.DataFrame([
        {"training": "studio only, same frozen settings", "validation_macro_f1": metrics(yv, baseline.predict(Xv), classes)["f1_macro"],
         "synthetic_stress_macro_f1": metrics(stress_y, baseline.predict(stress_X), classes)["f1_macro"]},
        {"training": "original plus five source-linked augmentations", "validation_macro_f1": comparison.loc[comparison.model == best, "validation_f1_macro"].iloc[0],
         "synthetic_stress_macro_f1": metrics(stress_y, development[best].predict(stress_X), classes)["f1_macro"]}])
    ablation.to_csv(out / "augmentation_ablation.csv", index=False)
    print("ABLATION (phone-independent synthetic stress):\n" + ablation.to_string(index=False), flush=True)
    curve_parameter = curves(wrapped[best], fit_ids, y, folds, out, best)
    block_importance(development[best], Xv, yv, out)
    final_models, references = {}, {}
    flat_bank = bank.reshape(-1, final_X.shape[1]); repeated_labels = np.repeat(final.label.to_numpy(), multiplier)
    for name in templates:
        print(f"FINAL AUGMENTED FIT {name}: {len(final):,} parents / {len(flat_bank):,} rows ...", flush=True)
        t = perf_counter(); final_models[name] = refit_model(name, wrapped[name], final_ids, final.label.to_numpy(), final_cv)
        comparison.loc[comparison.model == name, "final_fit_seconds"] = perf_counter() - t
        references[name] = fit_ood_reference(final_models[name], flat_bank, repeated_labels)
        joblib.dump(final_models[name], out / "models" / f"{name.replace(' ', '_')}.joblib", compress=("xz", 3) if name == "Random Forest" else 3)
    joblib.dump(references, out / "ood_references.joblib", compress=3)
    json_write(out / "ood_thresholds.json", {name: {k: v for k, v in ref.items() if k != "centers"} for name, ref in references.items()})
    clusterer = make_clusterer(len(classes))
    t = perf_counter(); clusterer.fit(flat_bank); cluster_seconds = perf_counter() - t
    profiles = pd.crosstab(clusterer.named_steps["model"].labels_, repeated_labels)
    profiles.index.name = "cluster"; profiles.to_csv(out / "cluster_profiles.csv")
    joblib.dump(clusterer, out / "kmeans.joblib", compress=3)
    bundle = {"schema_version": 2, "name": best, "estimator": final_models[best], "classes": classes,
        "feature_version": FEATURE_VERSION, "prototypes": prototypes(final_models[best], final_X, final),
        "version": "augmented_v1_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S"), "recommended_reason": reason, "ood": references[best],
        "training_policy": {"augment_copies": args.augment_copies, "bank_path": str(bank_path),
                            "backgrounds_dir": str(args.backgrounds_dir) if args.backgrounds_dir else None},
        "effective_training_rows": len(flat_bank)}
    joblib.dump(bundle, out / "best_model.joblib", compress=3)
    for name, array in [("final_features", final_X), ("final_thumbnails", final_t), ("final_hashes", final_h)]:
        np.save(out / f"{name}.npy", array, allow_pickle=False)
    print("Models and augmentation choices frozen. Official Test is repeated monitoring only.", flush=True)
    test, Xt, tt, th, bad_test = cached_load(manifest(root, "Test", classes), cache, "Test", args.workers)
    test.to_csv(out / "test_manifest.csv", index=False); bad_test.to_csv(out / "corrupt_test.csv", index=False)
    for name, model in final_models.items():
        t = perf_counter(); prediction = model.predict(Xt); elapsed = perf_counter() - t
        for key, value in metrics(test.label, prediction, classes).items():
            comparison.loc[comparison.model == name, f"test_{key}"] = value
        comparison.loc[comparison.model == name, "test_predict_seconds"] = elapsed
        confusion_plots(test.label, prediction, classes, out, name.replace(" ", "_"))
        pd.DataFrame({"relative_path": test.relative_path, "true_class": test.label, "predicted_class": prediction}).to_csv(
            out / f"test_predictions_{name.replace(' ', '_')}.csv", index=False)
    clusters = clusterer.predict(Xt); embedding = clusterer[:-1].transform(Xt)
    cluster_result = clustering_metrics(embedding, clusters, test.label.to_numpy())
    cluster_result.update(fit_seconds=cluster_seconds, requested_clusters=len(classes))
    json_write(out / "clustering_metrics.json", cluster_result)
    cluster_plot(embedding, clusters, clusterer.named_steps["model"].cluster_centers_, out)
    overlap = audit_official_overlap(final, test, final_t, tt, final_h, th)
    json_write(out / "official_split_overlap.json", overlap)
    phone = evaluate_phone(final_models[best], args.phone_holdout, classes, out)
    sample_sizes.update(official_test_readable=len(test), official_test_corrupt=len(bad_test))
    comparison.to_csv(out / "model_comparison.csv", index=False)
    comparison_plot(comparison, out); json_write(out / "sample_sizes.json", sample_sizes)
    summary = {"best_model": best, "model_version": bundle["version"], "recommendation": reason, "sample_sizes": sample_sizes, "augmentation": augmentation,
        "clustering": cluster_result, "official_overlap_audit": overlap, "phone_holdout": phone,
        "curve_parameter": curve_parameter, "total_seconds": perf_counter() - started, "data_root": str(root),
        "feature_version": FEATURE_VERSION, "seed": SEED,
        "probability_note": "SVM calibration holds out original parent groups; their augmentations never enter fitting for that fold.",
        "scope": "Identical parent splits; five augmentations per fitting source; frozen hyperparameters. Repeated official Test monitoring, not a new untouched test."}
    json_write(out / "summary.json", summary); write_report(comparison, summary, out)
    print("FINAL AUGMENTED RESULTS\n" + comparison[["model", "validation_f1_macro", "test_f1_macro", "final_fit_seconds"]].to_string(index=False), flush=True)
    print("PHONE HOLDOUT:", json.dumps(phone), flush=True)
    print(f"Complete: {out}; elapsed {summary['total_seconds']:.1f}s", flush=True)
