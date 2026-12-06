"""Streamlit application for the classical fruit recognition project."""
from __future__ import annotations

from html import escape
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from config import ARTIFACTS, ROOT, PROJECT_NAME, COURSE_NAME, TEAM_NAMES
from dashboard_ui import (comparison_plot, comparison_table_html, current_cluster_point, curve_plot,
                          clustering_plot, image_html, probabilities_plot, public_message)
from demo_data import official_test_catalog, random_test_image
from features import open_rgb
from inference import predict_images
from ood import OOD_MESSAGE
from preprocess import prepare_input
from retrain import retrain_best

st.set_page_config(page_title=PROJECT_NAME, page_icon=":material/nutrition:", layout="wide", initial_sidebar_state="expanded")
st.markdown("<style>" + (ROOT / "assets/styles.css").read_text(encoding="utf-8") + "</style>", unsafe_allow_html=True)
team_line = " • ".join(f'<span class="team-member">{escape(name)}</span>' for name in TEAM_NAMES)
st.markdown(f'<header class="project-header"><h1>{escape(PROJECT_NAME)}</h1><p class="course-line">{escape(COURSE_NAME)} · Course project</p><div class="team-names" lang="ar" dir="rtl">{team_line}</div></header>', unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def resources(signature: tuple):
    """Reload deployed artifacts only when their modification times change."""
    return (joblib.load(ARTIFACTS / "best_model.joblib"), joblib.load(ARTIFACTS / "kmeans.joblib"),
            pd.read_csv(ARTIFACTS / "model_comparison.csv"), json.loads((ARTIFACTS / "summary.json").read_text()))


@st.cache_resource(show_spinner=False, max_entries=1)
def other_model(path: str, stamp: int):
    """Load one alternative classifier on demand."""
    return joblib.load(path)


@st.cache_resource(show_spinner=False)
def ood_models(path: str, stamp: int):
    """Read references in each estimator's own frozen PCA space."""
    return joblib.load(path)


@st.cache_data(show_spinner=False, ttl=300)
def test_catalog(signature, labels):
    """Cache a read-only catalog of available official Test images."""
    return official_test_catalog(ARTIFACTS, list(labels), ROOT / "data/fruits-360")


@st.cache_data(show_spinner=False)
def projection_data(stamp: int):
    """Read the saved official Test embedding without refitting PCA."""
    return pd.read_csv(ARTIFACTS / "cluster_projection.csv")


def project_path(value: str) -> Path:
    """Resolve relative folder inputs against the project, independently of launch directory."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


required_artifacts = ["summary.json", "best_model.joblib", "kmeans.joblib", "model_comparison.csv"]
if not all((ARTIFACTS / file).is_file() for file in required_artifacts):
    st.info("Saved models are unavailable. Use the complete project package or run the training commands in the README.")
    st.stop()
signature = tuple((ARTIFACTS / name).stat().st_mtime_ns for name in required_artifacts)
bundle, clusterer, comparison, summary = resources(signature)
classes = bundle["classes"]
latest_path = ARTIFACTS / "retrain_latest.json"
latest = json.loads(latest_path.read_text()) if latest_path.exists() else None

with st.sidebar:
    st.markdown('<div class="sidebar-label">Project controls</div>', unsafe_allow_html=True)
    choices = comparison.sort_values("validation_f1_macro", ascending=False).model.tolist()
    choice = st.selectbox("Classification model", choices, index=choices.index(bundle["name"]),
                          format_func=lambda name: f"{name} · recommended" if name == bundle["name"] else name)
    st.caption("Recommendation uses held-out validation F1 and prediction time.")
    with st.expander(f"Supported fruits ({len(classes)})"):
        st.caption("Exact class labels and reference images from Training.")
        query = st.text_input("Find a supported fruit", placeholder="Search class names", key="supported_fruit_query")
        visible = [label for label in classes if query.casefold() in label.casefold()]
        st.caption(f"Showing {len(visible)} of {len(classes)} classes")
        references = {item["class"]: item for item in bundle["prototypes"]}
        gallery = st.columns(2)
        for i, label in enumerate(visible):
            reference = references[label]
            preview = reference.get("preview")
            if preview is None:
                preview = open_rgb(reference["path"])
            gallery[i % 2].image(preview, caption=label, width="stretch")
        if not visible:
            st.info("No matching supported class.")
        st.download_button("Download class names", "\n".join(classes) + "\n", "supported_fruits.txt", "text/plain", width="stretch")
    with st.expander("Retrain with labeled images"):
        st.caption("One subfolder per supported class. Related views share a prefix such as item01__.")
        new_folder = st.text_input("New labeled folder", "data/new_labeled")
        phone_folder = st.text_input("Separate phone holdout folder", "data/phone_holdout")
        st.caption("Fixed settings. A successful run backs up the old model; holdouts never fit it.")
        if st.button("Retrain best model", type="primary", width="stretch"):
            try:
                with st.status("Retraining and checking metrics", expanded=True) as status:
                    retrain_best(ARTIFACTS, project_path(new_folder), project_path(phone_folder),
                                 progress=lambda value: st.write(public_message(value)))
                    status.update(label="Model updated; previous version backed up", state="complete")
                resources.clear(); st.rerun()
            except (ValueError, RuntimeError, OSError) as exc:
                st.error(public_message(exc))
    with st.expander("Model details"):
        st.caption(f"{len(classes)} classes · Seed 42 · 644 handcrafted features")
        st.caption(f"Version: {bundle['version']}")
        st.caption("HSV color, HOG texture and downsampled pixels; normalization, scaling and PCA.")
        if latest:
            st.caption(f"Latest retrain: {latest['new_unique_images']} added images; validation F1 {latest['validation_metrics']['f1_macro']:.3f}.")
    st.markdown("[Fruits-360 dataset](https://www.kaggle.com/datasets/moltean/fruits)")

if choice == bundle["name"]:
    estimator = bundle["estimator"]
else:
    model_path = ARTIFACTS / "models" / f"{choice.replace(' ', '_')}.joblib"
    estimator = other_model(str(model_path), model_path.stat().st_mtime_ns)
ood_file = ARTIFACTS / "ood_references.joblib"
ood_reference = bundle.get("ood") if choice == bundle["name"] else None
if ood_reference is None and ood_file.exists():
    ood_reference = ood_models(str(ood_file), ood_file.stat().st_mtime_ns).get(choice)

prediction_tab, comparison_tab, clustering_tab = st.tabs(["Prediction", "Model Comparison", "Clustering"])
predictions = pd.DataFrame()
selected_prediction = None
selected_point = None
processed_image = None
web_path = ARTIFACTS / "web_holdout_current.json"
benchmark_note = None
if web_path.exists():
    web = json.loads(web_path.read_text())
    if web.get("model_version") == bundle["version"]:
        modes = {row["preprocessing"]: row for row in web["comparison"]}
        benchmark_note = f'Real-photo limitation: {modes["off"]["accuracy"]:.1%} accuracy with isolation off and {modes["on"]["accuracy"]:.1%} with it on across {web["images"]} independent web photos. These are not phone-photo results.'

with prediction_tab:
    catalog_paths = [ARTIFACTS / "test_manifest.csv", ROOT / "data/test_samples/index.json"]
    catalog_signature = tuple(path.stat().st_mtime_ns if path.exists() else 0 for path in catalog_paths)
    catalog = test_catalog(catalog_signature, tuple(classes))

    def load_test():
        """Replace the active input with a verified official Test image and reset uploads."""
        try:
            previous = st.session_state.get("test_image", {}).get("relative_path")
            st.session_state["test_image"] = random_test_image(catalog, previous)
            st.session_state["upload_generation"] = st.session_state.get("upload_generation", 0) + 1
            st.session_state["preprocess_uploads"] = False
            st.session_state.pop("input_error", None)
        except (ValueError, OSError) as exc:
            st.session_state["input_error"] = public_message(exc)

    upload_controls, image_controls = st.columns(2, gap="large")
    with upload_controls:
        uploads = st.file_uploader("Upload images", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True,
                                   key=f"uploads_{st.session_state.get('upload_generation', 0)}",
                                   help="Upload one image or a batch. Loading a Test image clears this selection.")
    if uploads:
        st.session_state.pop("test_image", None)
        files = [(f"{i + 1:02d} · {file.name}", file.getvalue()) for i, file in enumerate(uploads)]
        true_class, input_source = None, "Uploaded image"
    elif st.session_state.get("test_image"):
        sample = st.session_state["test_image"]
        files = [(sample["name"], sample["data"])]
        true_class, input_source = sample["label"], "Official Test image"
    else:
        files = []
        true_class, input_source = None, ""
    with image_controls:
        st.button("Load a random Test image", on_click=load_test, width="stretch", type="secondary", disabled=not bool(catalog))
        use_preprocessing = st.toggle("Isolate fruit before prediction", key="preprocess_uploads", disabled=not bool(files),
            help="Classical GrabCut segmentation, a tight crop, white background and square padding.")
        if not catalog:
            st.caption("Restore the official dataset or bundled Test samples to enable the button.")
    if st.session_state.get("input_error"):
        st.warning(st.session_state["input_error"])
    if files:
        with st.spinner("Extracting features and predicting"):
            predictions, errors = predict_images(estimator, clusterer, files, preprocess_uploads=use_preprocessing,
                                                 ood_reference=ood_reference)
        for file, error in errors.items():
            st.warning(public_message(f"{file}: {error}"))
        if not predictions.empty:
            selected_name = st.selectbox("Preview image", predictions.file.tolist()) if len(predictions) > 1 else predictions.iloc[0]["file"]
            selected_prediction = predictions.loc[predictions.file == selected_name].iloc[0]
            original = open_rgb(dict(files)[selected_name])
            processed_image, processing = prepare_input(original, enabled=use_preprocessing)
            selected_point = current_cluster_point(clusterer, processed_image)

    left, right = st.columns(2, gap="large")
    with left:
        if selected_prediction is not None:
            if use_preprocessing:
                before, after = st.columns(2)
                before.markdown(image_html(original, "Original image", paired=True), unsafe_allow_html=True)
                after.markdown(image_html(processed_image, "Processed image", paired=True), unsafe_allow_html=True)
            else:
                st.markdown(image_html(original, input_source), unsafe_allow_html=True)
            st.caption(f"{input_source} · {selected_name}")
            if true_class:
                st.caption("Official Test demonstration. This image never updates the model.")
        else:
            st.markdown('<div class="empty-preview">Upload a fruit photo or load a Test image.</div>', unsafe_allow_html=True)
    with right:
        if selected_prediction is not None:
            prediction = selected_prediction
            if true_class:
                matches = prediction.prediction == true_class
                truth_note = f'True class: <strong>{escape(true_class)}</strong> · <span class="{"match-status" if matches else "mismatch-status"}">{"Match" if matches else "Mismatch"}</span>'
            else:
                truth_note = "True class not supplied"
            with st.container(key="prediction_panel"):
                st.markdown(f'<div class="prediction-summary"><div class="prediction-heading"><div><div class="card-label">Prediction</div><div class="card-value">{escape(prediction.prediction)}</div></div><div><div class="card-label">Confidence</div><div class="card-value confidence-value">{prediction.confidence:.1%}</div></div></div><div class="card-note">{truth_note}</div></div>', unsafe_allow_html=True)
                chart = probabilities_plot(prediction)
                chart.update_layout(height=180, title=dict(text="Top 3 classes", font=dict(size=12)),
                                    margin=dict(l=0, r=36, t=26, b=24), font_size=11)
                st.plotly_chart(chart, width="stretch", config={"displayModeBar": False})
        else:
            st.markdown('<div class="empty-result">Prediction and confidence will appear here.</div>', unsafe_allow_html=True)
        if benchmark_note:
            st.markdown(f'<div class="benchmark-note">{escape(benchmark_note)}</div>', unsafe_allow_html=True)
        if selected_prediction is not None:
            st.caption(f"K-means cluster {int(prediction.cluster)} · Model: {choice}. Probabilities are not accuracy guarantees.")
            if bool(prediction.out_of_distribution):
                st.warning(OOD_MESSAGE)
            if prediction.mask_warning:
                st.warning(public_message(prediction.mask_warning))
            if processing["status"] == "fallback":
                st.warning(public_message(processing["message"]))
            with st.expander("Prediction details"):
                st.caption("Color histograms, local edges and downsampled pixels form the shared feature vector.")
                if ood_reference is not None:
                    st.caption(f"PCA distance {prediction.ood_distance:.2f}; training 99th-percentile cutoff {prediction.ood_threshold:.2f}. An in-range value does not establish reliability.")
                if use_preprocessing:
                    st.caption(public_message(processing["message"]))
                reference = next((item for item in bundle["prototypes"] if item["class"] == prediction.prediction), None)
                if reference and reference.get("preview") is not None:
                    st.image(reference["preview"], caption="Training reference for predicted class", width=130)
    if len(predictions) > 1:
        st.subheader("Batch results")
        st.dataframe(predictions[["file", "prediction", "confidence", "cluster", "out_of_distribution"]], hide_index=True, width="stretch",
                     column_config={"confidence": st.column_config.ProgressColumn("Probability", min_value=0, max_value=1, format="percent")})
        st.download_button("Download batch predictions · CSV", predictions.to_csv(index=False), "batch_predictions.csv", "text/csv")

with comparison_tab:
    selected_row = comparison.loc[comparison.model == choice].iloc[0]
    a, b, c, d = st.columns(4)
    a.metric("Validation macro F1", f"{selected_row.validation_f1_macro:.1%}")
    b.metric("Official Test accuracy", f"{selected_row.test_accuracy:.1%}")
    c.metric("Training rows", f"{summary['sample_sizes'].get('final_training_effective_rows', summary['sample_sizes']['final_training_subset']):,}")
    d.metric("Final fit time", f"{selected_row.final_fit_seconds:.1f} s")
    st.markdown(comparison_table_html(comparison, summary["sample_sizes"]["official_test_readable"]), unsafe_allow_html=True)
    st.markdown('<p class="table-note">Sorted by validation macro F1. Highlighted cells are column maxima for scores and minima for times. Prediction time excludes feature extraction.</p>', unsafe_allow_html=True)
    st.plotly_chart(comparison_plot(comparison), width="stretch", config={"displayModeBar": False})
    st.caption(f"Recommended model: {bundle['name']}, selected using validation F1 and prediction latency. Official Test is repeated monitoring. Web and phone photos never select or fit a model.")
    dl1, dl2 = st.columns(2)
    dl1.download_button("Export comparison · CSV", comparison.to_csv(index=False), "model_comparison.csv", "text/csv", width="stretch")
    dl2.download_button("Export run summary · JSON", json.dumps(summary, indent=2), "run_summary.json", "application/json", width="stretch")
    with st.expander("All metrics and model diagnoses"):
        metric_names = {"cv_f1_macro": "CV macro F1", "train_f1_macro": "Train macro F1", "validation_f1_macro": "Validation macro F1",
                        "test_accuracy": "Test accuracy", "test_precision_macro": "Test macro precision", "test_recall_macro": "Test macro recall",
                        "test_f1_macro": "Test macro F1", "train_validation_gap": "Train–validation F1 gap"}
        details = comparison.set_index("model")[list(metric_names)].rename(columns=metric_names).T
        st.dataframe(details.style.format("{:.3f}"), width="stretch")
        st.caption("Overfitting: train–validation macro F1 gap ≥ 0.08. Underfitting: both below 0.70. These are course heuristics.")
        for row in comparison.itertuples():
            st.markdown(f"**{row.model}: {row.diagnosis}.** {public_message(row.suggested_fix)}")
    if (ARTIFACTS / "augmentation_ablation.csv").exists():
        with st.expander("Training augmentation comparison"):
            st.dataframe(pd.read_csv(ARTIFACTS / "augmentation_ablation.csv"), hide_index=True, width="stretch")
            st.caption("The same held-out parents are evaluated before and after synthetic changes. This is separate from the real web-photo test.")
            if (ARTIFACTS / "augmentation_examples.png").exists():
                st.image(str(ARTIFACTS / "augmentation_examples.png"), width="stretch")
    sub1, sub2, sub3 = st.tabs(["Learning & validation", "Feature importance", "Data & external tests"])
    with sub1:
        ca, cb = st.columns(2)
        curve_model = summary["best_model"]
        parameter_label = {"KNN": "Number of neighbors (k)", "SVM": "Regularization C", "Random Forest": "Minimum leaf size", "Gaussian NB": "Variance smoothing"}[curve_model]
        ca.plotly_chart(curve_plot(pd.read_csv(ARTIFACTS / "learning_curve.csv"), "training_examples", f"{curve_model} learning curve", "Original training images"), width="stretch", config={"displayModeBar": False})
        cb.plotly_chart(curve_plot(pd.read_csv(ARTIFACTS / "validation_curve.csv"), "parameter_value", f"{curve_model} validation curve", parameter_label, log=curve_model in {"SVM", "Gaussian NB"}), width="stretch", config={"displayModeBar": False})
        st.caption("Each point refits the full Pipeline inside grouped, purged CV. Shading is one fold standard deviation.")
    with sub2:
        st.image(str(ARTIFACTS / "feature_importance.png"), width="stretch")
        st.caption("Global feature-family permutation importance: validation macro F1 lost when one feature family is shuffled.")
    with sub3:
        st.dataframe(pd.DataFrame({"Sample": ["Tuning originals", "Development originals", "Validation originals", "Final source images", "Final fit rows", "Official Test images"],
                                  "Images / rows": [summary["sample_sizes"][key] for key in ["tuning_pool", "development_after_purge", "held_out_validation", "final_training_subset", "final_training_effective_rows", "official_test_readable"]]}), hide_index=True, width="stretch")
        phone_current_path = ARTIFACTS / "phone_holdout_current.json"
        phone_current = json.loads(phone_current_path.read_text()) if phone_current_path.exists() else None
        phone = phone_current if phone_current and phone_current.get("model_version") == bundle["version"] else (latest["phone_holdout"] if latest else summary["phone_holdout"])
        st.markdown("**Independent phone photos**")
        if phone["status"] == "evaluated":
            paired = pd.DataFrame([{"Preprocessing": mode, "Images": item["images"], "Accuracy": item["metrics"]["accuracy"], "Macro F1": item["metrics"]["f1_macro"]} for mode, item in phone.get("preprocessing_comparison", {}).items()])
            st.dataframe(paired, hide_index=True, width="stretch")
        else:
            st.info("No labeled phone holdout supplied. Add images to data/phone_holdout/<class>/ and run python score_phone.py.")
        if web_path.exists():
            web = json.loads(web_path.read_text())
            st.markdown("**Independent web photos**")
            if web.get("model_version") == bundle["version"]:
                st.caption(f"{web['images']} openly licensed photos, five per fruit type. These are type-level web scores, not numbered-variety or phone-photo scores.")
                frame = pd.DataFrame(web["comparison"])[["preprocessing", "images", "accuracy", "f1_macro", "ood_warnings", "mask_warnings"]]
                frame.columns = ["Isolation", "Images", "Accuracy", "Macro F1", "OOD alerts", "Mask alerts"]
                st.dataframe(frame.style.format({"Accuracy": "{:.1%}", "Macro F1": "{:.4f}"}), hide_index=True, width="stretch")
                st.caption("Frozen before prediction; excluded from training, tuning and backgrounds. This is a small curated check, not a random real-world benchmark.")
                st.download_button("Download web-photo results", pd.DataFrame(web["comparison"]).to_csv(index=False), "web_photo_comparison.csv", "text/csv")
                sources = ROOT / "data/web_holdout/SOURCES.csv"
                if sources.exists():
                    st.download_button("Download photo sources and licenses", sources.read_bytes(), "web_photo_sources_and_licenses.csv", "text/csv")
            else:
                st.info("Web scores belong to an older model. Run python score_web.py to evaluate the frozen cohort; do not tune with it.")
        st.image(str(ARTIFACTS / "class_balance.png"), width="stretch")
        audit = summary["official_overlap_audit"]
        st.caption(f"Official split audit: {audit['test_rows_with_exact_training_bytes']} byte-identical and {audit['test_rows_with_measured_near_training_match']:,} measured near-matches to final Training. Scores do not establish unseen-specimen accuracy.")
    with st.expander("Confusion matrix"):
        st.image(str(ARTIFACTS / f"confusion_{choice.replace(' ', '_')}.png"), width="stretch")
    if latest:
        with st.expander("Latest retraining metrics"):
            ra, rb, rc = st.columns(3)
            ra.metric("Validation macro F1", f"{latest['validation_metrics']['f1_macro']:.1%}")
            rb.metric("Training images", f"{latest['total_training_images']:,}")
            rc.metric("Final fit time", f"{latest['final_fit_seconds']:.1f} s")
            st.caption("The comparison above is the original frozen experiment. This retraining result is shown separately.")

with clustering_tab:
    metrics = summary["clustering"]
    ca, cb, cc = st.columns(3)
    ca.metric("K-means clusters", metrics["requested_clusters"])
    cb.metric("Silhouette score", f"{metrics['silhouette']:.3f}" if metrics["silhouette"] is not None else "N/A")
    cc.metric("Adjusted Rand index", f"{metrics['adjusted_rand_index']:.3f}")
    projection_path = ARTIFACTS / "cluster_projection.csv"
    projection = projection_data(projection_path.stat().st_mtime_ns)
    active_cluster = int(selected_prediction.cluster) if selected_prediction is not None else None
    if selected_prediction is not None:
        st.caption(f"Current image: {selected_prediction['file']} · predicted {selected_prediction.prediction} · cluster {active_cluster}. The diamond marks its actual processed input.")
    else:
        st.caption("Load an image in Prediction to highlight its position here.")
    st.plotly_chart(clustering_plot(projection, selected_point, active_cluster), width="stretch", config={"displayModeBar": False})
    st.caption("The plot shows the first two components of the frozen K-means PCA space. Assignments use all retained components; overlap in this view is expected.")
    profile = pd.read_csv(ARTIFACTS / "cluster_profiles.csv", index_col=0)
    default_cluster = active_cluster if active_cluster in profile.index else int(profile.index[0])
    cluster_choice = st.selectbox("Cluster composition", profile.index.tolist(), index=profile.index.tolist().index(default_cluster))
    composition = profile.loc[cluster_choice].sort_values(ascending=False).head(8)
    st.bar_chart(composition[composition > 0], color="#0F766E", horizontal=True)
    st.caption("Training labels explain cluster composition after fitting. Cluster IDs are arbitrary; retraining the classifier keeps K-means fixed.")
