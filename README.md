# Fruit Recognition System

This Python course project uses 50 Fruits-360 classes, HSV histograms, HOG, downsampled RGB pixels, sklearn Pipelines and classical classifiers. It contains no neural networks, pretrained image encoders or transfer learning.

**Current result:** training augmentation is implemented and the models were refitted. The selected KNN reaches **0.8927 macro F1 on the unchanged grouped studio validation set**. On the independent, frozen **40-image web-photo test set**, it gets **7.5% accuracy both with and without GrabCut**. The requested PCA-distance warning flags none of those 40 images. **These mechanisms have not made this model reliable on real-world photographs.** The dashboard shows this limitation explicitly; high studio scores or individual probabilities must not be treated as proof of real-photo reliability.

The complete ZIP contains saved models, plots, feature arrays, screenshots and all 40 attributed web test photos. The GitHub source edition includes code, small results and the source/license manifest; regenerate the large artifacts using the commands below.

## Run the dashboard

On the supplied Windows machine or from the complete ZIP, double-click **`START_DASHBOARD.cmd`** and keep its window open. Open `http://127.0.0.1:8501`. If the server is already running, open that address directly.

Alternatively, open a terminal inside this project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Python **3.13.2** on Windows is the tested environment. Dependencies are pinned to match the saved sklearn/joblib models. On macOS/Linux, use `source .venv/bin/activate`. A GitHub source checkout without model files displays setup instructions rather than an inference error.

Expand **Supported fruits (50)** in the sidebar for a real Training reference of every class. Search by name, press Enter, or download the exact names. Upload one image or a batch on the Prediction tab. The optional **Isolate fruit before prediction** switch shows original and processed inputs side by side. Prediction uploads do not become training data automatically.

Press **Load a random Test image** in Prediction for a live demonstration with a known label. It replaces any previous upload, shows the true class alongside the prediction, and marks the same input in Clustering. The button samples available official Test files; a portable pool of **100 exact official Test JPEGs, two per supported class**, is included when the full dataset is unavailable. `data/test_samples/index.json` records the original Test paths, checksums and dataset attribution. Pool selection uses seed 42 and never uses model predictions. Demo labels never update or tune models.

The header and browser tab use **Fruit Recognition System**. The course subtitle and exact Arabic team names are configured in `config.py`. Names appear on their own muted RTL line, separated by **•**, with whole names wrapping when needed. The title is heavier and sits above a thin accent rule. `.streamlit/config.toml` defines the light theme, and `assets/styles.css` centers content within **1100px**. Prediction has two aligned columns: compact **160px empty panels** and **320px loaded image/result panels**. Its real-photo limitation note appears directly under the result panel. Model Comparison highlights column score maxima and timing minima, and Clustering highlights the actual input in its frozen PCA coordinates. Empty and loaded screenshots are checked at **1366×768 and 1280×800**; centering is also checked at **1920×900**. Longer content scrolls vertically.

## Dataset inspection and selected classes

Before the initial implementation, the author's live repository was inspected and its 279 class folders were reported because no local dataset was available. The requested Kaggle archive was then indexed directly. Its 100×100 section contained **278 classes, 149,465 Training images and 49,785 Test images**. Source README counts and other snapshots differed, so the actual ZIP inventory is saved in `artifacts/source_inventory.csv` and `source_inspection.json` with its archive-version path and index fingerprint.

The project uses only this structure:

```text
fruits-360_100x100/fruits-360/
├── Training/<class>/*.jpg
└── Test/<class>/*.jpg
```

`config.py` has the single class-count setting **`N_CLASSES = 50`**, seed 42, a 150-per-class tuning cap and a 400-per-class final cap. Selection deliberately includes similar Apple, Pear, Cherry, Peach and Tomato varieties, then fills the remainder with a seeded draw. Eligible classes have at least 300 Training images. The exact list is in `artifacts/class_list.json` and `supported_fruits.txt`; it is preserved across this retraining comparison.

The selected folders contain **29,126 Training files and 9,702 Test files**, at 100×100 pixels. Class sizes range from 300 to 928. All usable files decode successfully. One readable Training file, `Avocado 2/r_100.jpg`, has an ambiguous frame index and is quarantined in `filename_exclusions.csv`; 29,125 remain eligible. Original files are not deleted.

## Reproduce training

For a fresh source checkout, first build the original studio baseline. Its Training-only searches produce the frozen hyperparameters reused by augmentation:

```powershell
python download_data.py --dest data/fruits-360
python data.py --data data/fruits-360 --out artifacts
python train.py --data data/fruits-360 --cache .cache --augment-copies 0
python train.py --data data/fruits-360 --cache .cache --augment-copies 5
python setup_folders.py
python -m unittest discover -s tests -v
python -m streamlit run app.py
```

The second command to `train.py` runs in a staging folder, then backs up and publishes the completed run. To keep separate output explicitly:

```powershell
python train.py --data data/fruits-360 --augment-copies 5 --frozen-artifacts artifacts --out artifacts_augmented --cache .cache
```

The supplied local dashboard already has the completed augmented artifacts; it does not need to train again. Optional `--backgrounds-dir path/to/dedicated_background_photos` provides a broader independent background collection. Never use phone or web holdout images for that folder. `--final-per-class 0` fits every eligible selected-class Training image. Use a fresh experiment directory if changing class count or sample caps, because this comparison deliberately verifies identical parent splits.

`download_data.py` reads the Kaggle ZIP directory and fetches only the selected 100×100 class folders with byte ranges, checking ZIP CRCs. It can resume. If those downloads are unavailable, extract Kaggle yourself and pass the exact 100×100 Training/Test root. No credentials are distributed.

## Leakage control and augmentation

The balanced tuning pool contains **7,500 original images**, 150 per class. The same nested final source subset has **19,840 originals**, up to 400 per class. The held-out validation set has **1,505 originals**. The development fit uses **5,278 originals** after purging. These parent memberships match the initial baseline exactly; the code fails if they change.

Fruits-360 consists of rotation-movie frames. Where a class has at least six filename rotation sequences, an entire sequence is a group. Otherwise each sequence is divided into eight consecutive temporal blocks. `StratifiedGroupKFold` creates the held-out split and three development CV folds. Training rows within 12 frame indices of validation rows in the same sequence are purged. Exact byte matches are removed globally; measured same-class visual matches are removed using **8×8 RGB RMSE ≤0.025 and dHash distance ≤4/64 bits**. The held-out split loses 604 temporal neighbors and another 113 visual neighbors, leaving 5,278 fitting parents.

These are audited proxies. Rotation prefixes do not reliably identify physical specimens; zero measured overlap does not prove specimen independence or detect every cross-label semantic duplicate. See `split_audit.json`.

For **each fitting source**, the new pipeline retains the original plus **five** augmented scenes:

- Segment the near-white studio background using the shared `features.foreground_mask` rule; keep/fill the main fruit outline. None of the 19,840 parents needed the recorded mask fallback.
- Paste onto random solid RGB colors and random crops of real photographic backgrounds. Defaults use the CC0 grass and gravel photographs supplied by scikit-image, documented in `augmentation.json`. They are separate from every fruit holdout.
- Hue shift **±15 degrees**, brightness and saturation factors **0.75–1.25**, Gaussian blur sigma **0–1.5**.
- Scale the fruit's **longest side** to **40–100% of the 100×100 frame**, with random translation while retaining the object. This is a linear-size fraction, not an area fraction.

The final fit therefore uses **119,040 rows: 19,840 originals plus 99,200 augmentations**. The development fit uses 31,668 rows. Augmentations are deterministic from the source hash and seed; raw features are cached as `.npy` by parent. They are not additional independent fruit specimens.

`AugmentedTrainingClassifier.fit()` receives explicit parent IDs and expands **only its own Training parents**. Every validation or calibration prediction uses original held-out parents. All six versions of a parent stay on the same side, including inside SVM calibration and curves. The descriptor bank can be precomputed because it contains fixed per-image transformations, not learned statistics. The scaler and PCA are still fitted separately inside each fold's sklearn Pipeline.

The baseline searches covered KNN k/weighting; SVM C/gamma/linear-RBF kernel; Random Forest depth, leaf size and feature subsampling; and Gaussian NB smoothing. This retraining keeps those hyperparameters fixed. Recommendation uses the new original-image validation macro F1, with latency breaking ties within 0.002, before any web prediction. Official Test is now **repeated monitoring**, not a newly untouched test. No web image, label, score or distance changes model settings.

## Features and classifiers

Every inference input uses the same 644-value extractor:

| Family | Values | Information |
|---|---:|---|
| 8×4×4 HSV histogram | 128 | Color distribution |
| HOG on 32×32 RGB converted to gray | 324 | Local edges and texture |
| Flattened 8×8 RGB | 192 | Coarse spatial appearance |

Descriptor families receive unit-length normalization, then the sklearn Pipeline is **Normalizer → StandardScaler → PCA → classifier**. The delivered model uses 32 PCs. Fitted transforms never see their fold's validation rows. SVM uses explicit purged-group sigmoid calibration rather than `SVC(probability=True)` with hidden image-wise folds. KNN, Random Forest and NB expose native uncalibrated probabilities.

K-means also fits the augmented Training feature space, without labels in its fitting objective. K=50 comes from the configured class count. Labels are used only after fitting for ARI and cluster composition.

## Measured results

| Model | CV macro F1 | Train macro F1 | Original validation macro F1 | Repeated Test accuracy | Test macro F1 | Final fit, seconds |
|---|---:|---:|---:|---:|---:|---:|
| **KNN** | **0.8637** | **1.0000** | **0.8927** | **0.9674** | **0.9679** | **5.41** |
| SVM | 0.8228 | 0.9550 | 0.8385 | 0.9386 | 0.9377 | 324.42 |
| Random Forest | 0.8660 | 1.0000 | 0.8767 | 0.9777 | 0.9788 | 144.60 |
| Gaussian NB | 0.7625 | 0.8709 | 0.7796 | 0.8047 | 0.8006 | 2.36 |

KNN is selected by validation, even though Random Forest has a higher repeated Test score. The default augmentation run took **1,178.1 seconds**, including **360.1 seconds** to build the augmentation cache on this machine. Timings vary with hardware. Fit timing excludes feature generation and checkpoint compression. Prediction times use precomputed features; uploads add extraction/segmentation time.

A controlled KNN comparison on identical held-out parents gives:

| Fitting data | Original validation macro F1 | Synthetic shifted-validation macro F1 |
|---|---:|---:|
| Studio originals, same fixed settings | 0.8930 | 0.1139 |
| Originals plus five augmentations | 0.8927 | 0.4652 |

The synthetic stress images come from held-out parents and are never used to fit that development model. This improvement demonstrates robustness to the simulated transformations, **not phone-photo accuracy**. The old studio SVM's 0.9371 validation and 99.28% official Test accuracy are retained as historical results in `studio_model_comparison.csv`; they do not establish real-photo reliability either.

The official released split still has 6,638 measured near-matches to final Training out of 9,702 Test images and no byte-identical overlaps. It does not establish unseen-specimen accuracy. K-means gives **silhouette 0.1320** on a fixed 2,500-image Test sample and **ARI 0.1880** on all Test images; only 23 of the 50 clusters are occupied by original studio Test images. Background augmentation changes geometry, so clusters do not correspond one-to-one with fruit labels.

Complete accuracy, macro precision/recall/F1, train/validation gaps, CV results and fit/prediction times are in `artifacts/model_comparison.csv`. Train–validation macro F1 gaps ≥0.08 trigger the declared overfitting heuristic; both below 0.70 trigger underfitting. The current models all trigger the gap rule. These are teaching heuristics, not statistical proofs. Group-safe learning/validation curves, family permutation importance, readable top-confusion plots and full matrices are included.

## Independent web-photo test — not phone photos

The frozen cohort contains **40 openly licensed Wikimedia Commons photos**, five each for **Kiwi, Pineapple, Strawberry, Pomegranate, Fig, Avocado, Orange and Plum**. `data/web_holdout/SOURCES.csv` records every source page, download URL, license/link, photographer/credit and checksum. `FULL_PROVENANCE.json` preserves extended metadata. Retain each photograph's own license and attribution when sharing it.

Selection was based on visual identity, licensing and image diversity after the model was fitted. Illustrations, unrelated search hits, baked products and near-identical Strawberry frames were excluded. Some scenes contain several fruits, branches, containers or whole-and-cut pairs; the cohort is a small curated domain-shift check rather than a random benchmark. The 40-image list was **frozen before predictions**. Checks found no byte or declared visual near-overlap with selected-class Fruits-360 Training or Test images. The set is excluded from training, tuning and augmentation backgrounds.

Web photos cannot verify Fruits-360's numbered varieties. The unchanged 50-class predictions are mapped to eight **fruit types**; all other predicted types count as errors. Both supported Strawberry labels count as Strawberry. These are type-level metrics, not numbered-class accuracy.

| GrabCut preprocessing | Images | Type accuracy | Macro precision | Macro recall | Macro F1 | PCA alarms | Mask warnings |
|---|---:|---:|---:|---:|---:|---:|---:|
| Off | 40 | **7.5% (3/40)** | 0.1116 | 0.0750 | **0.0843** | 0 | 0 |
| On | 40 | **7.5% (3/40)** | 0.0500 | 0.0750 | **0.0580** | 0 | 6 |

GrabCut does not improve accuracy on this cohort and reduces macro F1. None of the images used a failed-mask fallback. No photos are excluded from scoring because they are difficult or trigger warnings. The model and thresholds remain unchanged after these results; the web cohort is not used to tune a better result.

```powershell
# In a source checkout, restore this EXACT frozen photo list first:
python collect_web_photos.py --restore --dest data/web_holdout
python score_web.py
```

`score_web.py` checks cohort hashes, evaluates both modes without fitting anything, and writes `web_photo_comparison.csv`, per-image predictions, per-type reports, confusion plots and `web_holdout_current.json`. These reports are shown separately in the dashboard. A changed model version makes the previous report visibly stale. Repeated scores must not become a model-selection process.

## GrabCut and distance warnings

The upload toggle estimates border color in Lab space, initializes classical GrabCut, keeps a prominent connected component, crops it, replaces the background with white and pads to a square. Detection uses at most 512 pixels per side, then the unchanged descriptor and classifier pipeline run. Training images are segmented separately with the shared studio HSV mask.

The original and processed images are shown side by side. A mask retaining **under 10% or over 95%** of detection pixels produces a warning. Very small, uniform or unreliable masks fall back to the original. These checks find a foreground object, not fruit semantics; hands, leaves, containers and clutter can be selected incorrectly. The implementation follows [OpenCV's GrabCut interface](https://docs.opencv.org/4.x/d8/d83/tutorial_py_grabcut.html).

For the OOD rule, class prototypes are means in the classifier's own normalized/scaled PCA space. Euclidean distance to the **nearest** class mean is measured for all 119,040 fitting rows. Their **99th percentile is 29.8106**; approximately 1% of fitting rows exceed it. Each uploaded input, after the selected preprocessing, is compared to that frozen cutoff. Above it the dashboard displays:

> this photo looks very different from the training data, the prediction may be unreliable

Neither validation nor web/phone statistics set the threshold. This exact rule misses the web domain shift: **0/40 photos trigger it despite poor accuracy**. PCA discards information, and an in-range distance is not evidence that an image or prediction is safe. The dashboard displays the web benchmark alongside predictions for this reason.

## Separate phone photos and retraining

`setup_folders.py` creates two empty labeled roots:

```text
data/new_labeled/Apple 10/item01__front.jpg   # Additional Training
data/phone_holdout/Apple 10/sessionA__1.jpg   # Independent phone evaluation
```

Use exact supported class names. Related training views share a stable prefix before `__`; ungrouped new images are conservatively grouped together within a class. Phone holdout specimens/sessions must differ from new Training. No phone photos were supplied, so phone scores correctly remain **not provided**; web scores are not relabeled as phone results.

```powershell
python score_phone.py
python retrain.py
```

Phone scoring reports the same photos with preprocessing off/on, including masks/fallbacks. Retraining keeps fixed settings, preserves parent-level augmentation, refreshes Training-only OOD references, and compares a candidate with a baseline-only control refitted on the same purged split. It rejects protected official Test/web copies and overlaps with the phone holdout. Successful fitting backs up and atomically replaces the deployed bundle; a lock prevents concurrent runs. Baseline K-means remains fixed during button retraining so its IDs stay comparable.

The baseline raw `.npy` arrays are supplied. The larger source-linked augmentation bank lives in the local feature cache; on a different machine, regenerate it using the original Training folder before augmented retraining. Prediction on ordinary 644-D features does **not** need that bank, so the exported model works without the old machine's paths. Failed retraining keeps the deployed model intact. Never choose versions or settings using the web/phone test scores.

## Files, verification and reports

| File | Purpose |
|---|---|
| `config.py`, `data.py` | Class count/seed, inspection, raw caches and split safeguards |
| `features.py` | Shared studio foreground rule and 644-D descriptors |
| `augmentation.py`, `augmented_model.py` | Deterministic scenes and fit-only parent expansion |
| `models.py`, `train.py`, `train_augmented.py` | Classical pipelines, baseline searches and augmented refitting |
| `ood.py`, `preprocess.py`, `inference.py` | Training-only cutoff, GrabCut and batch predictions |
| `evaluate.py`, `score_phone.py`, `score_web.py` | Metrics, plots and independent evaluations |
| `collect_web_photos.py` | Licensed candidate collection and exact frozen-cohort restoration |
| `app.py`, `dashboard_ui.py`, `assets/styles.css`, `.streamlit/config.toml` | Dashboard layout, theme and charts |
| `demo_data.py`, `data/test_samples/` | Read-only official Test demonstrations with verified labels |
| `START_DASHBOARD.cmd` | Windows launcher |
| `retrain.py`, `deploy_artifacts.py` | Fixed-setting retraining, backup and local deployment |
| `REPORT_NOTES.md` | Oral discussion explanations and limitations |

Raw descriptors, fingerprints and augmentations are `.npy` caches with source/version fingerprints. Update `FEATURE_VERSION` if descriptor values change, and `AUGMENTATION_VERSION` if scene generation changes. The shared-mask refactor preserves the original descriptor values. The current tests include fit-only scaler statistics, child/parent split behavior, SVM calibration, portable inference without a bank, 99th-percentile arithmetic, mask boundaries, gallery/batch rendering and protected web metadata.

```powershell
python -m unittest discover -s tests -v
python -m pip install -r requirements-dev.txt
python tests/validate_browser.py --channel msedge
python tests/validate_retrain.py --data data/fruits-360 --scratch .cache/independent_retrain_check
```

Use a fresh scratch directory for a full isolated retrain. The completed real integration check adds eight unused official Training fixtures, expands them with the same policy, verifies backup bytes and reloads the new version while leaving the shipped model unchanged. Fixtures are not claimed as new phone photos. Evidence is in `test_results.txt`, `retrain_integration_check.json` and browser-check JSON files under `artifacts/`.

Open `artifacts/results_report.html` with its neighboring PNGs, or read `FINAL_RESULTS.txt`. The web report and source/license CSV are separate, clearly labeled outputs. [scikit-image's data documentation](https://scikit-image.org/docs/stable/api/skimage.data.html) records the CC0 photographic background sources.

## Screenshots and attribution

![Dashboard preview](screenshots/github_preview.png)

The complete ZIP has full-resolution prediction, comparison, clustering, supported-gallery and segmentation screenshots. Browser QA regenerates them after models exist.

<!-- Optional presentation placeholder: add a screenshot of your separate phone-photo results when photos are supplied. -->
<!-- Optional presentation placeholder: add a screenshot of your own independent new-label retraining run. -->

Fruits-360: Mihai Oltean, 2017–. [Kaggle dataset](https://www.kaggle.com/datasets/moltean/fruits), [author repositories](https://github.com/fruits-360), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The project selects classes, resizes images, derives features, augments Training scenes and includes small Training references. Dataset terms are in `DATA_LICENSE.txt`. The independent web photographs retain their individual licenses and credits in `data/web_holdout/SOURCES.csv`.
