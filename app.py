"""A polished Streamlit dashboard for an entirely classical recognition project."""
from __future__ import annotations

import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
import plotly.express as px
import streamlit as st

from config import ARTIFACTS, NEW_IMAGES, PHONE_HOLDOUT
from features import open_rgb
from inference import predict_images
from preprocess import prepare_input
from ood import OOD_MESSAGE
from retrain import retrain_best

st.set_page_config(page_title="FruitLab · Pattern Recognition", page_icon="🍐", layout="wide", initial_sidebar_state="expanded")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:#f5f7fb;color:#12263a}.block-container{padding-top:2rem;padding-bottom:3rem;max-width:1500px}
[data-testid="stSidebar"]{background:#fff;border-right:1px solid #e5ebf1}
[data-testid="stSidebar"] .block-container{padding-top:2rem}
h1,h2,h3{letter-spacing:-.035em;color:#132b3c}h1{font-size:2.8rem!important}
.eyebrow{letter-spacing:.18em;text-transform:uppercase;font-size:11px;font-weight:700;color:#098878;margin-bottom:8px}
.hero{background:linear-gradient(115deg,#e6f6ee 0%,#eef0ff 100%);padding:28px 32px;border:1px solid #dae9e5;border-radius:20px;margin-bottom:22px}
.hero h1{margin:0;padding:0 0 7px}.hero p{color:#536677;margin:0;font-size:15px}
.pill{display:inline-block;background:white;border:1px solid #dce8e3;padding:5px 12px;border-radius:20px;font-size:11px;font-weight:600;margin:16px 7px 0 0;color:#326452}
[data-testid="stMetric"]{background:#fff;border:1px solid #e3e9f0;border-radius:14px;padding:16px 18px;border-top:3px solid #10a28b}
[data-testid="stMetricLabel"]{font-size:12px;color:#617384}
[data-testid="stMetricValue"]{font-size:26px;font-weight:700;color:#173b4c}
[data-testid="stTabs"] button{font-weight:600;padding:12px 18px}
[data-testid="stFileUploader"]{border-radius:14px}.stButton>button{border-radius:9px;font-weight:600}
.result-label{font-size:12px;text-transform:uppercase;letter-spacing:.12em;color:#6a7c8c;margin:8px 0}
.result-name{font-size:30px;font-weight:700;letter-spacing:-.04em;color:#113c36;margin-bottom:6px}
.note{background:#fff;border:1px solid #dfe8ed;border-radius:12px;padding:14px 18px;color:#526877;font-size:13px;margin:12px 0}
.brand{font-size:25px;font-weight:700;letter-spacing:-.05em;color:#0c6f60}.muted{font-size:12px;color:#7b8995}
footer{visibility:hidden}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def resources(signature: tuple):
    """Reload deployed artifacts only when file modification times change."""
    bundle = joblib.load(ARTIFACTS / "best_model.joblib")
    clusterer = joblib.load(ARTIFACTS / "kmeans.joblib")
    comparison = pd.read_csv(ARTIFACTS / "model_comparison.csv")
    summary = json.loads((ARTIFACTS / "summary.json").read_text())
    return bundle, clusterer, comparison, summary


@st.cache_resource(show_spinner=False, max_entries=1)
def other_model(path: str, stamp: int):
    """Load one alternative baseline classifier on demand."""
    return joblib.load(path)


@st.cache_resource(show_spinner=False)
def ood_models(path: str, stamp: int):
    """Load per-model references in each estimator's own frozen PCA space."""
    return joblib.load(path)


def probabilities_plot(row):
    """Draw top-three probabilities without converting margins into fake confidence."""
    frame = pd.DataFrame({"Class": [row[f"top_{i}_class"] for i in range(1, 4)],
                          "Probability": [row[f"top_{i}_probability"] for i in range(1, 4)]})
    fig = px.bar(frame.iloc[::-1], x="Probability", y="Class", orientation="h", text="Probability",
                 color="Class", color_discrete_sequence=["#c1d4e8", "#7bcabc", "#0d9488"])
    fig.update_traces(texttemplate="%{x:.1%}", textposition="outside", marker_line_width=0)
    fig.update_layout(showlegend=False, height=245, margin=dict(l=0, r=45, t=8, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#294255",
                      xaxis=dict(range=[0, 1.14], tickformat=".0%", title=None, gridcolor="#e5ebf0"), yaxis_title=None)
    return fig


required_artifacts = ["summary.json", "best_model.joblib", "kmeans.joblib", "model_comparison.csv"]
if not all((ARTIFACTS / file).is_file() for file in required_artifacts):
    st.title("🍐 FruitLab")
    st.info("Train the project first, or use the complete project ZIP with its saved models. The GitHub source checkout omits large generated artifacts.")
    st.code("python download_data.py --dest data/fruits-360\npython train.py --data data/fruits-360\nstreamlit run app.py", language="bash")
    st.stop()

signature = tuple((ARTIFACTS / name).stat().st_mtime_ns for name in ("best_model.joblib", "kmeans.joblib", "model_comparison.csv", "summary.json"))
bundle, clusterer, comparison, summary = resources(signature)
classes = bundle["classes"]
latest_path = ARTIFACTS / "retrain_latest.json"
latest = json.loads(latest_path.read_text()) if latest_path.exists() else None

with st.sidebar:
    st.markdown('<div class="brand">🍐 FruitLab<span style="color:#83939c"> /</span></div><div class="muted">PATTERN RECOGNITION STUDIO</div>', unsafe_allow_html=True)
    st.divider()
    choice = st.selectbox("Classification model", comparison.model.tolist(), index=comparison.model.tolist().index(bundle["name"]),
                          format_func=lambda name: f"{name} · recommended" if name == bundle["name"] else name)
    st.caption("Chosen with held-out validation macro F1 and prediction latency.")
    st.markdown(f"**{len(classes)} classes** · Seed 42")
    st.caption(f"Deployed version: {bundle['version']}")
    with st.expander(f"Supported fruits ({len(classes)})", expanded=False):
        st.caption("Exact supported labels with real Training references. Numbered varieties are distinct dataset classes.")
        query = st.text_input("Find a supported fruit", placeholder="Apple, mango, tomato…", key="supported_fruit_query")
        visible = [label for label in classes if query.casefold() in label.casefold()]
        references = {item["class"]: item for item in bundle["prototypes"]}
        st.caption(f"Showing {len(visible)} of {len(classes)} classes")
        gallery = st.columns(2)
        for i, label in enumerate(visible):
            reference = references[label]
            preview = reference.get("preview")
            if preview is None:
                preview = open_rgb(reference["path"])
            gallery[i % 2].image(preview, caption=label, width="stretch")
        if not visible:
            st.info("No supported class matches that search.")
        st.download_button("Download supported class names", "\n".join(classes) + "\n", "supported_fruits.txt", "text/plain", width="stretch")
    st.divider()
    with st.expander("Retrain with new labeled images", expanded=False):
        st.caption("Use one subfolder per exact class name. Prefix related views with item01__ to keep them grouped.")
        new_folder = st.text_input("New labeled folder", str(NEW_IMAGES))
        phone_folder = st.text_input("Separate phone holdout folder", str(PHONE_HOLDOUT))
        st.caption("Fixed hyperparameters. A successful run backs up the old model before replacing it. Holdouts never fit the model.")
        if st.button("↻ Retrain best model", type="primary", width="stretch"):
            try:
                with st.status("Retraining and checking independent metrics…", expanded=True) as status:
                    result = retrain_best(ARTIFACTS, Path(new_folder), Path(phone_folder), progress=st.write)
                    status.update(label="New model deployed; previous version backed up", state="complete")
                resources.clear(); st.rerun()
            except (ValueError, RuntimeError, OSError) as exc:
                st.error(str(exc))
    if latest:
        st.success(f"Latest retrain: +{latest['new_unique_images']} images")
        st.caption(f"Validation F1: {latest['validation_metrics']['f1_macro']:.3f} · final fit {latest['final_fit_seconds']:.1f}s")
    st.divider()
    st.caption("HSV color · HOG texture · RGB pixels\n\nNormalization → scaling → PCA → classical estimator")
    st.markdown("[Dataset · Kaggle](https://www.kaggle.com/datasets/moltean/fruits)")

if choice == bundle["name"]:
    estimator = bundle["estimator"]
else:
    model_path = ARTIFACTS / "models" / f"{choice.replace(' ', '_')}.joblib"
    estimator = other_model(str(model_path), model_path.stat().st_mtime_ns)
selected_row = comparison.loc[comparison.model == choice].iloc[0]
ood_file = ARTIFACTS / "ood_references.joblib"
ood_reference = bundle.get("ood") if choice == bundle["name"] else None
if ood_reference is None and ood_file.exists():
    ood_reference = ood_models(str(ood_file), ood_file.stat().st_mtime_ns).get(choice)
experiment = "augmented" if summary.get("augmentation") else "baseline"

st.markdown(f'<div class="hero"><div class="eyebrow">Classical machine learning, made visible</div><h1>A fresh look at recognition.</h1><p>Explore fruit predictions, compare models, and discover structure in handcrafted features.</p><span class="pill">{len(classes)} SELECTED CLASSES</span><span class="pill">644 HANDCRAFTED FEATURES</span><span class="pill">GROUP-AWARE EVALUATION</span></div>', unsafe_allow_html=True)

a, b, c, d = st.columns(4)
a.metric(f"Validation macro F1 · {experiment}", f"{selected_row.validation_f1_macro:.1%}")
b.metric(f"Official test accuracy · {experiment}", f"{selected_row.test_accuracy:.1%}")
c.metric(f"Fitting examples · {experiment}", f"{summary['sample_sizes'].get('final_training_effective_rows', summary['sample_sizes']['final_training_subset']):,}")
d.metric(f"Final fit time · {experiment}", f"{selected_row.final_fit_seconds:.1f} s")
if summary.get("augmentation"):
    st.caption(f"{summary['sample_sizes']['final_training_subset']:,} source images plus {summary['augmentation']['augmented_copies']:,} source-linked augmentations. Held-out validation images are original photographs.")
st.write("")
prediction_tab, comparison_tab, clustering_tab = st.tabs(["◉  Prediction", "▥  Model Comparison", "⠿  Clustering"])

with prediction_tab:
    current_web = ARTIFACTS / "web_holdout_current.json"
    if current_web.exists():
        web_note = json.loads(current_web.read_text())
        if web_note.get("model_version") == bundle["version"]:
            paired_web = {row["preprocessing"]: row for row in web_note["comparison"]}
            st.info(f"Independent web-photo benchmark ({web_note['images']} images): {paired_web['off']['accuracy']:.1%} accuracy with isolation off; {paired_web['on']['accuracy']:.1%} with it on. These are web photos, not phone photos. Probabilities and the PCA-distance check do not guarantee a correct real-world prediction.")
    left, right = st.columns([1.05, 1.45], gap="large")
    with left:
        st.subheader("Meet your next prediction")
        uploads = st.file_uploader("Drop one image or a batch", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True,
                                   help="Best results come from a single centered fruit on a light background.")
        requested_preprocessing = st.toggle("Isolate fruit before prediction", value=False, key="preprocess_uploads",
            disabled=not bool(uploads), help="Classical color segmentation and GrabCut, then crop, white background and square padding. Applies only to uploads.")
        use_preprocessing = bool(uploads) and requested_preprocessing
        if uploads:
            files = [(f"{i + 1:02d} · {file.name}", file.getvalue()) for i, file in enumerate(uploads)]
        else:
            demo_class = st.selectbox("Or explore a saved training example", classes, index=0)
            prototype = next(p for p in bundle["prototypes"] if p["class"] == demo_class)
            image = Image.fromarray(prototype["preview"]) if "preview" in prototype else open_rgb(prototype["path"])
            buffer = io.BytesIO(); image.save(buffer, format="PNG")
            files = [(f"Training example · {demo_class}", buffer.getvalue())]
            st.caption("This is a training example for demonstration; it does not measure generalization.")
        with st.spinner("Extracting handcrafted features…"):
            predictions, errors = predict_images(estimator, clusterer, files, preprocess_uploads=use_preprocessing,
                                                 ood_reference=ood_reference)
        for file, error in errors.items():
            st.warning(f"{file}: {error}")
        if not predictions.empty:
            selected_name = st.selectbox("Preview image", predictions.file.tolist()) if len(predictions) > 1 else predictions.iloc[0]["file"]
            selected_bytes = dict(files)[selected_name]
            original = open_rgb(selected_bytes)
            if uploads:
                processed, processing = prepare_input(original, enabled=use_preprocessing)
                before, after = st.columns(2)
                before.image(original, caption="Original upload", width="stretch")
                after.image(processed, caption="Processed input" if use_preprocessing else "Model input · preprocessing off", width="stretch")
                if use_preprocessing:
                    if processing.get("mask_warning"):
                        st.warning(processing["mask_warning"])
                    if processing["status"] == "fallback":
                        st.warning(processing["message"])
                    else:
                        st.caption(processing["message"])
                    st.caption("Classical foreground detection may fail on clutter, multiple objects or similar foreground/background colors. Check the preview.")
            else:
                st.image(original, caption=selected_name, width=300)
    with right:
        if not predictions.empty:
            prediction = predictions.loc[predictions.file == selected_name].iloc[0]
            st.caption(f"PREDICTED WITH {choice.upper()}")
            st.subheader(prediction.prediction)
            if uploads and bool(prediction.out_of_distribution):
                st.warning(OOD_MESSAGE)
                st.caption(f"PCA distance to nearest class prototype: {prediction.ood_distance:.2f}; Training-only 99th-percentile cutoff: {prediction.ood_threshold:.2f}.")
            m1, m2 = st.columns(2)
            m1.metric("Model probability", f"{prediction.confidence:.1%}")
            m2.metric("K-means cluster", f"#{int(prediction.cluster):02d}")
            st.markdown("**Top three classes**")
            st.plotly_chart(probabilities_plot(prediction), width="stretch")
            st.caption("SVM probabilities use grouped out-of-fold sigmoid calibration; other models are uncalibrated. Probability is not a guarantee.")
            with st.expander("Why this prediction?", expanded=False):
                st.write("The model combines color distribution, local edge patterns, and a small RGB image. The reference below is a real training example from the predicted class.")
                if ood_reference is not None:
                    st.caption(f"OOD check: nearest-prototype distance {prediction.ood_distance:.2f}, cutoff {prediction.ood_threshold:.2f}. This cutoff uses Training images and their augmentations only; an in-range distance does not guarantee the label is correct.")
                prototype = next((p for p in bundle["prototypes"] if p["class"] == prediction.prediction), None)
                if prototype:
                    ref = prototype.get("preview")
                    if ref is not None:
                        st.image(ref, caption=f"Training reference · {prediction.prediction}", width=130)
                if (ARTIFACTS / "feature_importance.csv").exists():
                    importance = pd.read_csv(ARTIFACTS / "feature_importance.csv")
                    st.dataframe(importance[["feature_family", "macro_f1_drop"]], hide_index=True, width="stretch")
                    st.caption("Global importance for the baseline recommended model: validation macro F1 lost when a feature family is shuffled. This is not a per-image causal explanation.")
    if not predictions.empty and len(predictions) > 1:
        st.divider(); st.subheader("Batch results")
        st.dataframe(predictions, hide_index=True, width="stretch",
                     column_config={"confidence": st.column_config.ProgressColumn("Probability", min_value=0, max_value=1, format="percent")})
        st.download_button("Download batch predictions · CSV", predictions.to_csv(index=False), "batch_predictions.csv", "text/csv")
    st.info("Phone-photo holdout: add labeled photos to data/phone_holdout/<class>/. Its score is reported separately in Model Comparison.", icon="📷")

with comparison_tab:
    st.subheader("Four models. One consistent evaluation.")
    if summary.get("augmentation"):
        st.caption("Train/validation score original images from the unchanged parent groups. Final models fit originals plus augmentations. Official Test is repeated monitoring; web photos never select settings or the recommended model.")
    else:
        st.caption("Train/validation use the development fit. Official Test uses the larger final fit. Recommendation was frozen before opening Test.")
    chart_data = comparison.melt(id_vars="model", value_vars=["train_f1_macro", "validation_f1_macro", "test_f1_macro"], var_name="Split", value_name="Macro F1")
    fig = px.bar(chart_data, x="model", y="Macro F1", color="Split", barmode="group",
                 color_discrete_sequence=["#a1b0c3", "#0d9488", "#6366f1"])
    fig.update_layout(height=380, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", yaxis_range=[0, 1.04],
                      legend=dict(orientation="h", y=1.16), margin=dict(l=0, r=0, t=40, b=0), xaxis_title=None)
    st.plotly_chart(fig, width="stretch")
    columns = ["model", "cv_f1_macro", "train_f1_macro", "validation_f1_macro", "test_accuracy", "test_precision_macro", "test_recall_macro", "test_f1_macro", "search_seconds", "final_fit_seconds", "test_predict_seconds", "diagnosis"]
    st.dataframe(comparison[columns].style.format({c: "{:.3f}" for c in columns if c not in ("model", "diagnosis")}), hide_index=True, width="stretch")
    st.success(summary["recommendation"])
    if (ARTIFACTS / "augmentation_ablation.csv").exists():
        st.write("**Training augmentation comparison on identical held-out parents**")
        st.dataframe(pd.read_csv(ARTIFACTS / "augmentation_ablation.csv"), hide_index=True, width="stretch")
        st.caption("Synthetic stress images are generated from held-out parent photographs. They are not real phone photos and do not establish phone-camera accuracy.")
        if (ARTIFACTS / "augmentation_examples.png").exists():
            with st.expander("See Training augmentation examples"):
                st.image(str(ARTIFACTS / "augmentation_examples.png"), caption="Each row: original source, then its five augmentations. All copies share their source's split.")
    with st.expander("Overfitting and underfitting diagnoses"):
        st.caption("Overfitting: train minus validation macro F1 ≥ 0.08. Underfitting: both below 0.70. These are classroom rules, not significance tests.")
        st.dataframe(comparison[["model", "train_validation_gap", "diagnosis", "suggested_fix"]], hide_index=True, width="stretch")
    dl1, dl2 = st.columns(2)
    dl1.download_button("Export comparison · CSV", comparison.to_csv(index=False), "model_comparison.csv", "text/csv", width="stretch")
    dl2.download_button("Export run summary · JSON", json.dumps(summary, indent=2), "run_summary.json", "application/json", width="stretch")
    sub1, sub2, sub3 = st.tabs(["Learning & validation", "Feature importance", "Data & external tests"])
    with sub1:
        ca, cb = st.columns(2)
        ca.image(str(ARTIFACTS / "learning_curve.png"), width="stretch")
        cb.image(str(ARTIFACTS / "validation_curve.png"), width="stretch")
        st.caption("Every point refits normalization, scaling and PCA inside the purged grouped CV folds. Shading is one fold standard deviation.")
    with sub2:
        st.image(str(ARTIFACTS / "feature_importance.png"), width=800)
        st.caption("Feature-family permutation importance is measured on held-out validation images, before the official Test is decoded.")
    with sub3:
        st.json(summary["sample_sizes"], expanded=True)
        st.image(str(ARTIFACTS / "class_balance.png"), width="stretch")
        phone_current_path = ARTIFACTS / "phone_holdout_current.json"
        phone_current = json.loads(phone_current_path.read_text()) if phone_current_path.exists() else None
        phone = phone_current if phone_current and phone_current.get("model_version") == bundle["version"] else (latest["phone_holdout"] if latest else summary["phone_holdout"])
        if phone["status"] == "evaluated":
            st.write(f"**Independent phone-photo holdout:** {phone['images']} images")
            modes = phone.get("preprocessing_comparison", {})
            if modes:
                paired = pd.DataFrame([{"Upload preprocessing": "On" if mode == "on" else "Off", "Images": item["images"],
                                       **item["metrics"], "Segmentation fallbacks": item.get("original_image_fallbacks", 0)}
                                       for mode, item in modes.items()])
                st.dataframe(paired, hide_index=True, width="stretch")
                st.caption("The same labeled phone photos and frozen model are used in both rows. Segmentation settings are fixed; these scores do not select or fit a model.")
                st.download_button("Download phone preprocessing comparison", paired.to_csv(index=False), "phone_preprocessing_comparison.csv", "text/csv")
            st.json(phone, expanded=False)
        else:
            st.warning("Phone-photo holdout not provided. Add your own labeled photos; no phone-photo accuracy has been claimed.")
            st.dataframe(pd.DataFrame({"Upload preprocessing": ["Off", "On"], "Phone images": [0, 0],
                                       "Accuracy": ["Not provided", "Not provided"], "Macro F1": ["Not provided", "Not provided"]}),
                         hide_index=True, width="stretch")
        st.code("python score_phone.py", language="bash")
        web_path = ARTIFACTS / "web_holdout_current.json"
        if web_path.exists():
            web = json.loads(web_path.read_text())
            st.write("**Independent WEB PHOTOS — not phone photos**")
            if web.get("model_version") == bundle["version"]:
                st.caption(f"{web['images']} openly licensed photos; five per clear fruit type. Scores are type-level, not numbered-variety accuracy.")
                st.dataframe(pd.DataFrame(web["comparison"]), hide_index=True, width="stretch")
                st.caption(web["independence"])
                st.caption(web["limitations"])
                st.download_button("Download web-photo results", pd.DataFrame(web["comparison"]).to_csv(index=False), "web_photo_comparison.csv", "text/csv")
                sources = ARTIFACTS.parent / "data/web_holdout/SOURCES.csv"
                if sources.exists():
                    st.download_button("Download photo sources and licenses", sources.read_bytes(), "web_photo_sources_and_licenses.csv", "text/csv")
            else:
                st.info("The web report belongs to a previous model version. Run python score_web.py to score this frozen cohort with the deployed model; do not use it to tune the model.")
        st.write("**Official split overlap audit**")
        st.json(summary["official_overlap_audit"])
        st.caption("Internal splits exclude measured overlaps. The supplied official Test can contain related capture sequences; results do not establish unseen-specimen accuracy.")
    st.subheader("Where do the errors happen?")
    st.image(str(ARTIFACTS / f"confusion_{choice.replace(' ', '_')}.png"), width=900)
    if latest:
        st.subheader("Latest retraining run")
        ra, rb, rc = st.columns(3)
        ra.metric("Updated validation macro F1", f"{latest['validation_metrics']['f1_macro']:.1%}",
                  delta=f"{latest['validation_metrics']['f1_macro'] - latest['baseline_refit_control_metrics']['f1_macro']:+.1%} vs refitted control")
        rb.metric("Updated training examples", f"{latest['total_training_images']:,}")
        rc.metric("Updated final fit time", f"{latest['final_fit_seconds']:.1f} s")
        st.caption(latest["control_note"])
        st.json(latest, expanded=False)
        st.caption("The comparison table above is the original frozen baseline experiment. Retrained results are shown separately here.")

with clustering_tab:
    st.subheader("Discover structure without class labels")
    cluster_metrics = summary["clustering"]
    ca, cb, cc = st.columns(3)
    ca.metric("K-means clusters", cluster_metrics["requested_clusters"])
    cb.metric("Silhouette · sampled Test", f"{cluster_metrics['silhouette']:.3f}" if cluster_metrics["silhouette"] is not None else "N/A")
    cc.metric("Adjusted Rand index · Test", f"{cluster_metrics['adjusted_rand_index']:.3f}")
    st.caption("K is the configured class count. K-means and PCA fit Training only. Silhouette measures geometry; ARI compares clusters with true labels after fitting.")
    projection = pd.read_csv(ARTIFACTS / "cluster_projection.csv")
    projection["cluster"] = projection.cluster.astype(str)
    fig = px.scatter(projection, x="PC1", y="PC2", color="cluster", opacity=.55,
                     color_discrete_sequence=px.colors.qualitative.Alphabet, render_mode="webgl")
    fig.update_traces(marker_size=5)
    fig.update_layout(height=450, showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#fff", margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, width="stretch")
    profile = pd.read_csv(ARTIFACTS / "cluster_profiles.csv", index_col=0)
    default_cluster = int(predictions.iloc[0].cluster) if not predictions.empty else int(profile.index[0])
    cluster_choice = st.selectbox("Inspect a cluster's Training composition", profile.index.tolist(), index=profile.index.tolist().index(default_cluster))
    composition = profile.loc[cluster_choice].sort_values(ascending=False).head(8)
    st.bar_chart(composition[composition > 0], color="#0d9488", horizontal=True)
    st.caption("Cluster numbers are arbitrary identifiers. Composition uses Training labels only for explanation; it does not turn K-means into a classifier.")
    if latest:
        st.caption("Retraining updates the classifier. Baseline K-means remains fixed so cluster IDs remain comparable.")
