# FracAtlas Bone Fracture AI

**Research prototype for fracture classification, fracture-associated region localization, model explainability, and evidence-assisted review of musculoskeletal radiographs.**

> **Research-use disclaimer:** This is an experimental research and educational prototype, not a medical device. It must not be used to diagnose, rule out fractures, or make treatment decisions. All model outputs can be incorrect.

## 1. Project overview

This repository consolidates the FracAtlas rebuild and selected source code and audit history from the earlier project.

The work covers:

- Dataset inventory, annotation and geometry audits.
- Frozen train, validation and reserved-test manifests.
- COCO/VGG annotation processing and derived localization masks.
- Deep learning classification and multi-task model experiments.
- Random Forest image classification using engineered image features.
- Experimental multi-scale patch-based localization.
- Grad-CAM explainability and localization visualizations.
- Validation analysis, model comparisons and research reporting.
- A Streamlit application combining independent model outputs.

The project investigates image-level fracture classification and prediction of fracture-associated regions. Classification and localization are separate tasks and are not interchangeable.

## 2. Streamlit application

Run from the repository root:

```powershell
python -m streamlit run .\app.py
```

The application uses four independently trained model components.

| Component | Model | Main purpose | Checkpoint |
|---|---|---|---|
| Main classifier | MobileNetV3-Small multi-task GradNorm, seed 42 | Image-level fracture classification | `results/experiments/fracture_evidence_study_gradnorm_windowed_v1_retry1/windowed_gradnorm_seed_42/best_checkpoint.pt` |
| Legacy segmenter | DeepLabV3-MobileNetV3-Large, Stage 6.109 | Pixel-level fracture-associated region probabilities | `results/legacy_models/stage_6_109_deeplabv3_mobilenetv3_large/best_validation_checkpoint.pt` |
| Auxiliary classifier | Random Forest with HOG, LBP, GLCM and image statistics | Independent image-level classification comparison | `results/experiments/random_forest_hog_lbp_glcm_v1/random_forest_model.joblib` |
| Experimental localizer | Random Forest V3 multi-scale patch localizer with hard-negative mining | Candidate-region probability response | `results/experiments/rf_patch_localizer_v3_hard_negative_20261113_211429_340453/rf_patch_localizer_v3.joblib` |

The application also provides:

- Grad-CAM for the main classifier's Fractured-class prediction.
- Segmentation probability maps, binary masks and threshold diagnostics.
- Random Forest classification and V3 localization visualizations.
- Model disagreement reporting and downloadable analysis outputs.
- Optional Groq-powered anatomy estimation and fracture-evidence assistance, subject to local API configuration and user consent.

### Important interpretation

These components were trained under different protocols and evaluated on different validation cohorts. They are independent research models, not a jointly trained or independently validated diagnostic ensemble.

Grad-CAM explains classifier activation; it is not a fracture boundary. DeepLabV3 produces candidate region probabilities, not clinical ground truth. The RF V3 heatmap is experimental and can highlight normal bone texture or miss fracture-associated regions.

An image can be classified as Fractured while an independent segmentation model produces an empty mask. This is a possible model disagreement, not proof that either output is correct.

## 3. Research results and limitations

### 3.1 Multi-task GradNorm study

The main study used a MobileNetV3-Small encoder with a binary classification head and a localization decoder.

The final windowed bounded EMA GradNorm runs used seeds 42, 123 and 2026.

| Seed | Validation AUROC |
|---|---:|
| 42 | 0.9317 |
| 123 | 0.9245 |
| 2026 | 0.9146 |

Three-seed summary:

- Mean AUROC: 0.9236
- Sample standard deviation: 0.0086
- Mean average precision: 0.7952
- Mean positive-image Dice: 0.2548

The method is a window-averaged bounded EMA GradNorm approximation. Task weights are constrained to [0.2, 1.8] and sum to 2.0. It should not be described as an exact implementation of canonical GradNorm.

The existing research comparison also includes classification-only controls, fixed-weight multi-task runs, per-minibatch GradNorm and an epochwise EMA pilot. Their individual run summaries and configurations are retained under `results/experiments/`.

These are validation results. They do not establish external generalization or clinical performance.

### 3.2 Random Forest image classifier

The engineered-feature classifier uses approximately 1,900 features:

- HOG: 1,764 features.
- LBP: 10 features.
- GLCM: 30 features.
- Pixel intensity and gradient statistics: 96 features.

Recorded validation results:

| Metric | Result |
|---|---:|
| AUROC | 0.8320 |
| Average precision | 0.5874 |
| Accuracy | 0.8413 |
| Sensitivity | 0.1359 |
| Specificity | 0.9917 |

At the recorded 0.50 threshold, sensitivity was low. Accuracy alone therefore gives an incomplete view of its performance.

### 3.3 Random Forest V3 candidate-region localizer

The V3 patch localizer uses 293 engineered patch features and multi-scale candidate extraction with hard-negative mining.

Recorded full-validation pixel results:

| Metric | Result |
|---|---:|
| Pixel ROC-AUC | 0.9669 |
| Pixel average precision | 0.0595 |
| Pixel Dice at 0.50 | 0.0232 |
| Mean Dice, top 1% region selection | 0.2167 |
| Mean Dice, top 2% region selection | 0.1861 |
| Mean Dice, top 5% region selection | 0.1242 |

The high ROC-AUC does not imply reliable localization. The low average precision and Dice indicate substantial limitations under severe pixel-level class imbalance. The application thresholds 0.725 and 0.825 are display cutoffs for experimental review, not clinically validated operating points.

V1 and V2 patch-localization experiments are also retained for comparison.

### 3.4 Legacy DeepLabV3 segmentation

The legacy Stage 6.109 DeepLabV3-MobileNetV3-Large model was imported from the earlier project.

Its historical validation analysis reported a positive-image mean Dice of approximately 0.328 and mean IoU of approximately 0.235. These results came from a different cohort and protocol than the rebuild GradNorm experiments and must not be interpreted as a direct head-to-head comparison.

### 3.5 Overall assessment

The classification experiments are more promising than the current spatial-localization results. The localization components remain experimental and require substantial improvement and independent review.

No result in this repository establishes clinical readiness.

## 4. Dataset and split governance

The local source CSV contains 4,083 unique image records. The published FracAtlas dataset descriptor reports 4,083 radiographs, 717 fracture-positive images and 922 fracture instances. The local CSV contains 719 positive labels. This discrepancy is documented and has not been silently reconciled.

Experiment Split V1 contains 3,900 image IDs:

| Partition | Images | Negative | Positive | Role |
|---|---:|---:|---:|---|
| Train | 2,730 | 2,252 | 478 | Model fitting |
| Validation | 586 | 483 | 103 | Checkpoint selection and validation analysis |
| Reserved test | 584 | 482 | 102 | Reserved partition |

The multi-task development cohort contains 3,316 train-plus-validation images. The split is image-level; patient-level independence cannot be established from the available manifests.

Two ambiguous file/folder IDs, `IMG0003375` and `IMG0003376`, were held outside the rebuild cohort pending adjudication.

Annotation checks include EXIF-aware image geometry, COCO/VGG polygon consistency, mask integrity and mask-resolution analysis. Technical checks do not replace independent human or clinical annotation review.

Do not reshuffle the frozen split or use historical candidate splits as approved replacements. Do not perform additional test evaluation as part of routine application checks.

The original FracAtlas image dataset is not redistributed in this repository. Refer to the dataset source and licence before obtaining or using it.

## 5. Repository structure

```text
FracAtlas_Bone_Fracture_AI_Rebuild/
│
├── app.py
├── requirements.txt
├── README.md
├── INSTALL_NOTE.txt
├── PROJECT_INFO.docx
│
├── code/
│   ├── assistant/
│   ├── config/
│   ├── data/
│   ├── evaluation/
│   ├── models/
│   ├── scripts/
│   └── training/
│
├── data/
│   ├── portable/
│   │   ├── manifests/
│   │   ├── derived/
│   │   ├── audit/
│   │   └── portable_manifest_provenance.json
│   ├── derived/
│   └── audit/
│
├── results/
│   ├── architecture_probe/
│   ├── audits/
│   ├── development_analysis/
│   ├── experiments/
│   ├── explainability/
│   ├── legacy_models/
│   ├── test_evaluation/
│   └── validation_analysis/
│
├── legacy/
│   └── previous_project/
│       ├── app/
│       ├── deployment_source/
│       └── audit_evidence/
│
├── paper/
└── slides/
```

The `legacy/previous_project/` directory preserves selected historical application, deployment source and audit evidence. Historical scripts and machine-specific split CSVs are excluded from the Git upload but retained locally.

## 6. Environment and installation

The recorded development environment was Windows 11 with CPU-based PyTorch.

Recorded package versions include:

- Python 3.14.6
- PyTorch 2.13.0+cpu
- TorchVision 0.28.0+cpu
- NumPy 2.5.1
- pandas 3.0.3
- Pillow 12.3.0
- scikit-learn 1.9.0
- matplotlib 3.11.1
- Streamlit 1.59.1

### Dataset setup

The original FracAtlas dataset is not included in this repository. Obtain it separately.

Your dataset root must contain:
- dataset.csv
- images/Fractured/
- images/Non_fractured/
- Annotations/

Configure the location in PowerShell:

```powershell
$env:FRACATLAS_DATASET_ROOT = "D:\datasets\FracAtlas"
```

Replace the example path with your actual dataset location.

Alternatively, copy data/dataset_link.example.txt to data/dataset_link.txt and edit the DATASET ROOT entry.

The portable manifests are in data/portable/manifests/. Their original and portable hashes are recorded in data/portable/portable_manifest_provenance.json.
### Environment setup

Create an environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install CPU PyTorch, then the remaining requirements:

```powershell
python -m pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r .\requirements.txt
```

If the working environment is already installed, do not reinstall PyTorch unnecessarily.

Optional Groq features require separately configured API credentials. Keep `.streamlit/secrets.toml` local and never commit it. Do not enable external AI services for sensitive images unless their use is permitted by applicable data policies.

## 7. Reproducibility and artifact policy

- Portable Split V1 manifests are retained under `data/portable/manifests/`.
- Derived localization masks and technical audit evidence are retained under `data/`.
- Model architectures, data processing, training and evaluation scripts are retained under `code/`.
- Checkpoints, run configurations, summaries, metrics and visualizations are retained under `results/`.
- The application verifies model checkpoint hashes before loading.
- Large `.npy` and `.npz` intermediate arrays are excluded from Git because they are derived caches; preserve local copies when needed.
- Original radiographs, private credentials, local environments and temporary review archives are not included in the Git repository.

The full original project and dataset remain separate from this rebuild. The repository contains selected historical source and audit evidence, not a complete copy of the original dataset or every historical generated output.

## 8. Reference

Abedeen, I., Rahman, M. A., Prottyasha, F. Z., Ahmed, T., Chowdhury, T. M., & Shatabda, S. (2023). FracAtlas: A Dataset for Fracture Classification, Localization and Segmentation of Musculoskeletal Radiographs. *Scientific Data*, 10, 521. https://doi.org/10.1038/s41597-023-02432-4





