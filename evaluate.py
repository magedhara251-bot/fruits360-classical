"""Metrics, useful diagnostics, plots, and a portable HTML/CSV results report."""
from __future__ import annotations

import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, adjusted_rand_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support, silhouette_score)
from sklearn.model_selection import learning_curve, validation_curve

from data import SEED
from features import FEATURE_BLOCKS

plt.rcParams.update({"figure.facecolor": "#f7fafc", "axes.facecolor": "#ffffff",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "font.size": 10, "savefig.dpi": 150})


def metrics(y, predicted, labels=None) -> dict:
    """Report accuracy and macro metrics with explicit zero-division behavior."""
    p, r, f, _ = precision_recall_fscore_support(y, predicted, labels=labels, average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y, predicted)), "precision_macro": float(p),
            "recall_macro": float(r), "f1_macro": float(f)}


def diagnose(train: float, valid: float, large_gap: float = .08, low: float = .70) -> tuple[str, str]:
    """Apply declared, illustrative thresholds to macro F1, not a statistical test."""
    if train - valid >= large_gap:
        return "Overfitting", "Use stronger regularization (lower SVM C), fewer PCs, a larger k, or more independent training groups."
    if train < low and valid < low:
        return "Underfitting", "Increase model capacity (higher SVM C or deeper trees), retain more PCs, or improve descriptors."
    return "Balanced", "No large gap by the declared rule; inspect per-class errors and collect independent specimens."


def confusion_plots(y, predicted, classes: list[str], out: Path, name: str) -> pd.DataFrame:
    """Save the full numeric confusion matrix and a readable top-confused-class view."""
    cm = confusion_matrix(y, predicted, labels=classes)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(out / f"confusion_{name}.csv")
    off = cm.copy(); np.fill_diagonal(off, 0)
    pairs = [(classes[i], classes[j], int(off[i, j])) for i, j in zip(*np.where(off > 0))]
    table = pd.DataFrame(sorted(pairs, key=lambda p: -p[2]), columns=["true_class", "predicted_class", "count"])
    table.to_csv(out / f"confused_pairs_{name}.csv", index=False)
    n = min(16, len(classes))
    ids = np.argsort(-(off.sum(axis=0) + off.sum(axis=1)), kind="stable")[:n]
    subset = cm[np.ix_(ids, ids)]
    # Normalize by ALL examples of the true class, including predictions omitted
    # from this cropped plot. Its row sums can be <100%; this is intentional.
    norm = subset / np.maximum(cm.sum(axis=1)[ids, None], 1)
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(norm, cmap="YlGnBu", vmin=0, vmax=1)
    ax.set(xticks=np.arange(n), yticks=np.arange(n), xticklabels=np.array(classes)[ids],
           yticklabels=np.array(classes)[ids], xlabel="Predicted class", ylabel="True class",
           title=f"{name}: classes involved in the most errors")
    plt.setp(ax.get_xticklabels(), rotation=65, ha="right")
    fig.colorbar(im, ax=ax, label="Fraction of all examples of true class")
    fig.tight_layout(); fig.savefig(out / f"confusion_{name}.png"); plt.close(fig)
    report = pd.DataFrame(classification_report(y, predicted, labels=classes, output_dict=True, zero_division=0)).T
    report.to_csv(out / f"classification_report_{name}.csv")
    return table


def plot_balance(balance: pd.DataFrame, out: Path):
    """Display a readable sorted class-count chart and imbalance distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for column, color in [("Training", "#0d9488"), ("Test", "#4f46e5")]:
        axes[0].plot(np.sort(balance[column].to_numpy()), label=column, color=color)
    axes[0].set(xlabel="Classes sorted by split size", ylabel="Images", title="Class balance")
    axes[0].legend()
    axes[1].hist(balance.Training, bins=25, color="#0d9488", edgecolor="white")
    axes[1].set(xlabel="Training images per class", ylabel="Classes", title="Original training distribution")
    fig.tight_layout(); fig.savefig(out / "class_balance.png"); plt.close(fig)


def curves(pipeline, X, y, cv: list, out: Path, model_name: str, thoroughly: bool = False):
    """Use grouped, purged folds; each curve point refits its entire pipeline."""
    # Class-balanced reordering ensures early learning-curve subsets contain every
    # class. The validation folds and purged train memberships stay unchanged.
    ordered = []
    for tr, va in cv:
        buckets = [tr[y[tr] == label] for label in np.unique(y)]
        interleaved = [b[i] for i in range(max(map(len, buckets))) for b in buckets if i < len(b)]
        ordered.append((np.asarray(interleaved), va))
    sizes, train_scores, val_scores = learning_curve(clone(pipeline), X, y, cv=ordered,
        train_sizes=np.array([.35, .65, 1.0]), scoring="f1_macro", n_jobs=1, error_score="raise")
    frame = pd.DataFrame({"training_examples": sizes, "train_mean": train_scores.mean(axis=1),
                          "train_std": train_scores.std(axis=1), "validation_mean": val_scores.mean(axis=1),
                          "validation_std": val_scores.std(axis=1)})
    frame.to_csv(out / "learning_curve.csv", index=False)
    _curve_plot(frame, "training_examples", out / "learning_curve.png", f"{model_name}: learning curve", "Training examples")
    base_pipeline = pipeline.estimator if hasattr(pipeline, "bank_path") else pipeline
    kind = type(base_pipeline.named_steps["model"]).__name__
    if kind == "SVC":
        parameter, values = "model__C", [.1, 1., 10., 100.]
    elif kind == "KNeighborsClassifier":
        parameter, values = "model__n_neighbors", [1, 3, 7, 15]
    elif kind == "RandomForestClassifier":
        parameter, values = "model__min_samples_leaf", [1, 3, 8, 16]
    else:
        parameter, values = "model__var_smoothing", [1e-9, 1e-5, .001, .1]
    if hasattr(pipeline, "bank_path"):
        parameter = "estimator__" + parameter
    ts, vs = validation_curve(clone(pipeline), X, y, param_name=parameter, param_range=values,
                              cv=cv, scoring="f1_macro", n_jobs=1, error_score="raise")
    vf = pd.DataFrame({"parameter_value": values, "train_mean": ts.mean(axis=1), "train_std": ts.std(axis=1),
                       "validation_mean": vs.mean(axis=1), "validation_std": vs.std(axis=1)})
    vf.to_csv(out / "validation_curve.csv", index=False)
    _curve_plot(vf, "parameter_value", out / "validation_curve.png", f"{model_name}: {parameter}", parameter,
                log=kind in {"SVC", "GaussianNB"})
    return parameter


def _curve_plot(frame, x, path, title, xlabel, log=False):
    """Plot mean and one fold-standard-deviation band."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for prefix, color in [("train", "#0d9488"), ("validation", "#4f46e5")]:
        mean, std = frame[f"{prefix}_mean"], frame[f"{prefix}_std"]
        ax.plot(frame[x], mean, "o-", color=color, label=prefix.title())
        ax.fill_between(frame[x], mean - std, mean + std, alpha=.12, color=color)
    if log:
        ax.set_xscale("log")
    ax.set(title=title, xlabel=xlabel, ylabel="Macro F1", ylim=(0, 1.03)); ax.legend()
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def block_importance(estimator, X, y, out: Path, repeats=3) -> pd.DataFrame:
    """Jointly permute each descriptor block on validation; retain correlated columns."""
    rng = np.random.default_rng(SEED)
    # A deterministic label-balanced cap keeps explanation costs predictable.
    ids = np.concatenate([np.flatnonzero(y == c)[:4] for c in np.unique(y)])
    sample = X[ids]; labels = y[ids]
    base = metrics(labels, estimator.predict(sample))["f1_macro"]
    rows = []
    for block, (start, end) in FEATURE_BLOCKS.items():
        drops = []
        for _ in range(repeats):
            changed = sample.copy()
            changed[:, start:end] = sample[rng.permutation(len(sample)), start:end]
            drops.append(base - metrics(labels, estimator.predict(changed))["f1_macro"])
        rows.append({"feature_family": block, "macro_f1_drop": np.mean(drops),
                     "std": np.std(drops), "baseline_macro_f1": base, "examples": len(ids)})
    table = pd.DataFrame(rows).sort_values("macro_f1_drop", ascending=False)
    table.to_csv(out / "feature_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(table.feature_family, table.macro_f1_drop, xerr=table["std"], color="#0d9488")
    ax.set(title="Validation permutation importance by feature family", xlabel="Decrease in macro F1 (negative is possible)")
    ax.invert_yaxis(); fig.tight_layout(); fig.savefig(out / "feature_importance.png"); plt.close(fig)
    return table


def clustering_metrics(embedding: np.ndarray, clusters: np.ndarray, labels: np.ndarray) -> dict:
    """ARI uses all rows; silhouette uses a fixed sample and needs no true labels."""
    result = {"adjusted_rand_index": float(adjusted_rand_score(labels, clusters)),
              "silhouette": None, "silhouette_sample_size": min(2500, len(labels)),
              "observed_clusters": int(len(np.unique(clusters)))}
    if 1 < len(np.unique(clusters)) < len(clusters):
        rng = np.random.default_rng(SEED)
        ids = rng.choice(len(clusters), min(2500, len(clusters)), replace=False)
        if 1 < len(np.unique(clusters[ids])) < len(ids):
            result["silhouette"] = float(silhouette_score(embedding[ids], clusters[ids]))
    return result


def cluster_plot(embedding, clusters, centers, out: Path):
    """First two training-fitted PCA axes, without fitting a projection on Test."""
    rng = np.random.default_rng(SEED)
    ids = rng.choice(len(clusters), min(4000, len(clusters)), replace=False)
    frame = pd.DataFrame({"PC1": embedding[ids, 0], "PC2": embedding[ids, 1], "cluster": clusters[ids]})
    frame.to_csv(out / "cluster_projection.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(frame.PC1, frame.PC2, c=frame.cluster, cmap="turbo", s=8, alpha=.5, rasterized=True)
    ax.scatter(centers[:, 0], centers[:, 1], c="#0f172a", marker="x", s=15)
    ax.set(title="Official Test in the training-fitted K-means PCA space", xlabel="Principal component 1", ylabel="Principal component 2")
    fig.tight_layout(); fig.savefig(out / "clusters.png"); plt.close(fig)


def comparison_plot(table: pd.DataFrame, out: Path):
    """Compare development-fit training/validation scores with frozen final Test scores."""
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(table)); width = .25
    for offset, key, label, color in [(-1, "train_f1_macro", "Train (development)", "#94a3b8"),
                                      (0, "validation_f1_macro", "Validation", "#0d9488"),
                                      (1, "test_f1_macro", "Official Test (final refit)", "#4f46e5")]:
        ax.bar(x + offset * width, table[key], width, label=label, color=color)
    ax.set(xticks=x, xticklabels=table.model, ylabel="Macro F1", ylim=(0, 1.08), title="Classical model comparison")
    ax.legend(loc="lower right"); fig.tight_layout(); fig.savefig(out / "model_comparison.png"); plt.close(fig)


def write_report(table: pd.DataFrame, summary: dict, out: Path):
    """Export a self-contained HTML text report plus linked PNGs and CSV metrics."""
    rows = table[["model", "cv_f1_macro", "train_f1_macro", "validation_f1_macro", "test_accuracy",
                  "test_precision_macro", "test_recall_macro", "test_f1_macro", "final_fit_seconds",
                  "test_predict_seconds", "diagnosis"]]
    text = f"""<!doctype html><html lang='en'><meta charset='utf-8'><title>Fruits-360 | Results</title>
<style>body{{font:16px system-ui;background:#f5f8fc;color:#102335;margin:3rem auto;max-width:1200px;padding:0 1rem}}h1{{color:#087f73}}table{{border-collapse:collapse;background:white;font-size:13px}}td,th{{padding:10px;border-bottom:1px solid #ddd}}img{{max-width:100%}}pre{{white-space:pre-wrap;background:white;padding:20px}}.card{{background:white;padding:24px;border-radius:16px;margin:20px 0}}</style>
<h1>Fruits-360 · Classical pattern recognition</h1><p>Best validation-based model: <b>{html.escape(summary['best_model'])}</b></p>
<p>{html.escape(summary['recommendation'])}</p><div class='card'>{rows.to_html(index=False, float_format=lambda v: f'{v:.4f}')}</div>
<div class='card'><h2>Evaluation scope and limitations</h2><pre>{html.escape(json.dumps(summary, indent=2))}</pre></div>
<h2>Diagnostics</h2>"""
    for file in ("model_comparison.png", "learning_curve.png", "validation_curve.png", "feature_importance.png", "clusters.png", "class_balance.png"):
        text += f"<p><img src='{file}' alt='{file}'></p>"
    if summary.get("web_holdout"):
        web = summary["web_holdout"]
        text += ("<h2>Independent web photos — not phone photos</h2><p>"
                 + html.escape(web["label_granularity"]) + "</p>"
                 + pd.DataFrame(web["comparison"]).to_html(index=False, float_format=lambda value: f"{value:.4f}")
                 + "<p>" + html.escape(web["independence"]) + "</p><p>" + html.escape(web["limitations"]) + "</p>"
                 + "<p><a href='../data/web_holdout/SOURCES.csv'>Photo sources, credits and licenses</a></p>")
    text += "<p>Dataset: Mihai Oltean, Fruits-360. CC BY-SA 4.0. See README for attribution and methodology.</p></html>"
    (out / "results_report.html").write_text(text, encoding="utf-8")
    final_text = ("FRUITLAB — FINAL RESULTS\n\n" + rows.to_string(index=False) +
                  "\n\n" + summary["recommendation"] + "\n\nSAMPLE SIZES\n" +
                  json.dumps(summary["sample_sizes"], indent=2) + "\n\nCLUSTERING\n" +
                  json.dumps(summary["clustering"], indent=2) + "\n\nOFFICIAL SPLIT LIMITATION\n" +
                  json.dumps(summary["official_overlap_audit"], indent=2) + "\n\nPHONE HOLDOUT\n" +
                  json.dumps(summary["phone_holdout"], indent=2))
    (out / "FINAL_RESULTS.txt").write_text(final_text, encoding="utf-8")
    if summary.get("web_holdout"):
        with (out / "FINAL_RESULTS.txt").open("a", encoding="utf-8") as handle:
            handle.write("\n\nINDEPENDENT WEB PHOTOS — TYPE-LEVEL, NOT PHONE PHOTOS\n" +
                         pd.DataFrame(summary["web_holdout"]["comparison"]).to_string(index=False))
