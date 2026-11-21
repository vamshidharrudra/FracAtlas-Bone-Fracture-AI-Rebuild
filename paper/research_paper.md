---
title: "A Data-Governed, Multi-Task Study of Bone-Fracture Classification and Region Localization in FracAtlas Radiographs"
author:
  - "[Insert author name]"
affiliation: "[Insert department, institution, and location]"
date: "Manuscript draft | 11 November 2026"
lang: en-US
geometry: margin=0.85in
fontsize: 10pt
numbersections: true
colorlinks: true
linkcolor: blue
urlcolor: blue
header-includes:
  - \usepackage{booktabs}
  - \usepackage{longtable}
  - \usepackage{tabularx}
  - \usepackage{float}
  - \usepackage{caption}
  - \usepackage{microtype}
  - \usepackage{enumitem}
  - \setlist{nosep}
  - \setlength{\parskip}{4pt}
  - \setlength{\parindent}{0pt}
abstract: |
  Reliable fracture analysis from radiographs requires both image-level discrimination and spatially meaningful localization. This study reports a data-governed, exploratory comparison of classification-only and shared-encoder multi-task approaches on a controlled FracAtlas development cohort. A frozen Experiment Split V1 cohort contains 3,900 images, with 2,730 training images, 586 validation images, and a 584-image reserved test partition. Annotation geometry and image/mask alignment were audited before model development. A MobileNetV3-Small encoder with a lightweight multi-scale localization decoder was trained for binary classification and 96 x 96 region prediction. Fixed-weight multi-task learning was compared with classification-only controls and several adaptive task-balancing variants over three random seeds. The fixed-weight multi-task arm did not improve mean validation classification metrics over its matched control. A per-minibatch GradNorm implementation attained higher mean validation scores but showed task-weight collapse in two of three seeds. A bounded, window-averaged EMA GradNorm variant produced mean validation AUROC 0.9236 +/- 0.0086, average precision 0.7952 +/- 0.0189, and positive-image Dice 0.2548 +/- 0.0274 across three seeds. These results indicate that adaptive loss balancing is sensitive to its update schedule and does not establish a robust segmentation improvement. A validation-only threshold analysis further showed limited Dice sensitivity to threshold adjustment. The accompanying demonstration application uses a separately trained legacy DeepLabV3 segmenter; its outputs are not a jointly trained or validated fusion with the GradNorm classifier. No test results are reported for the multi-task or GradNorm variants.
keywords: "FracAtlas; bone fracture; radiograph; multi-task learning; GradNorm; semantic segmentation; data governance; explainability"
---

> **Draft status.** This is a technical manuscript draft prepared from the recorded project artifacts. Author and affiliation fields are placeholders. It is not a clinical validation report, and the numerical results should be checked against the local CSV/JSON run summaries before external submission.

# Introduction

Bone fractures are common findings on musculoskeletal radiographs, but their appearances vary with anatomy, projection, fracture morphology, acquisition conditions, and image quality. Deep-learning systems have therefore been studied for image-level fracture classification, object localization, and pixel-level segmentation. The FracAtlas dataset was introduced to support these tasks using 4,083 radiographs, with global fracture labels and instance-level boxes and masks for fracture-bearing images [1]. The published dataset descriptor reports 717 fracture-positive images and 922 fracture instances [1].

Image-level classification and spatial localization are related but distinct objectives. A classifier can learn global or contextual patterns that discriminate the labels without identifying the annotated fracture-associated region. Conversely, a segmentation branch can produce a localized response even when an image-level classifier predicts the negative class. A multi-task architecture shares features between these objectives, but the tasks may contribute gradients with very different magnitudes or directions. GradNorm was proposed as a general method for adaptive multi-task loss balancing by adjusting task weights according to gradient magnitudes and relative training rates [3]. Its use in a specific radiograph task still requires empirical validation; a task-balancing method is not itself evidence that the localization output is clinically meaningful.

Recent FracAtlas work reinforces the need for careful interpretation. FAD-MIL uses a global-local multiple-instance learning design with fracture-aware gating and top-K tile selection, reporting an AUROC of 0.833 on 4,068 FracAtlas radiographs [5]. A 2026 instance-segmentation study investigates ground-truth-anchored, trust-region refinement of fracture masks and emphasizes the difficulty of thin, low-contrast fracture structures [6]. These studies are not directly comparable with the present validation experiments because their splits, tasks, architectures, and evaluation protocols differ.

This work focuses on a narrower question: **under a controlled image cohort and matched initialization, how do fixed-weight and adaptive task-balancing strategies behave when a MobileNetV3-Small model is trained jointly for binary fracture classification and fracture-associated region localization?** The goals are to document the data and annotation controls, compare the validation behavior of the training variants, and characterize failure modes rather than claim a new clinical diagnostic method.

The contributions of this project are deliberately empirical and methodological:

1. A governed Experiment Split V1 cohort and EXIF-aware annotation-alignment audit were used before the multi-task experiments.
2. Classification-only controls and fixed-weight multi-task models were compared using matched seeds and shared initialization.
3. Several GradNorm schedules were studied, including per-minibatch, epochwise bounded EMA, and windowed bounded EMA updates.
4. The study reports both classification discrimination and segmentation behavior, including false foreground predictions on negative images and validation threshold sensitivity.

# Materials and Methods

## Dataset and experimental cohort

FracAtlas is a public musculoskeletal radiograph dataset assembled from three hospitals in Bangladesh. Its dataset descriptor reports 4,083 images, 717 fracture-positive images, and 922 fracture instances, each annotated with a bounding box and mask [1]. The local project CSV contains 4,083 unique image records and 719 positive labels. This difference from the published descriptor was retained as a provenance discrepancy rather than silently reconciled. Two image IDs (`IMG0003375` and `IMG0003376`) were associated with byte-identical physical copies in different class folders and conflicting file/folder evidence; both were held from the rebuild cohort pending adjudication.

A governed Candidate V1 experimental cohort contained 3,900 image IDs; 183 source records were held outside the cohort. Retained records were required to have a verified source path and hash, a successful image decode, one physical image match, and no unresolved integrity exception. The cohort was stratified into training, validation, and reserved test partitions using seed 42. The split is image-level; patient identifiers were not available in the working manifests, so patient-level independence cannot be established.

| Partition | Images | Negative | Positive | Role |
|---|---:|---:|---:|---|
| Train | 2,730 | 2,252 | 478 | Fit |
| Validation | 586 | 483 | 103 | Select |
| Reserved test | 584 | 482 | 102 | Reserved |
| **Total** | **3,900** | **3,217** | **683** | |

The present comparative experiments use only the train and validation partitions. No test-set results are reported for the fixed-weight multi-task or GradNorm variants. A separate earlier baseline workflow contains a one-time recorded test evaluation; it is not used as evidence for the experiments reported here and is not repeated.

## Annotation and image-integrity audit

The development portion (train plus validation; 3,316 images) was checked against the available Pascal VOC, YOLO, COCO, VGG, and derived-mask records. All 3,316 development image IDs had matching VOC XML records, with no XML parse errors in the audit. The development annotations contained 581 positive images and 748 fracture-associated polygon instances; the 2,735 negative images had empty masks.

Annotation geometry was checked with EXIF-aware dimensions. VOC and YOLO boxes were compared over 747 comparable instances (mean IoU 0.9643; median 0.9671; minimum 0.8695). A set of 19 apparent dimension mismatches was explained by EXIF orientation: XML coordinates matched the EXIF-transposed display dimensions. COCO and VGG polygon geometry matched exactly across 748 development instances, with zero coordinate, bounding-box, area, category, or polygon-validity mismatches in the final comparison. These are technical consistency checks; they do not constitute independent clinical review of the annotations.

The derived multi-task mask pipeline verified source-image hashes and mask integrity. Positive images were required to have non-empty masks and negative images empty masks. The classifier/segmenter dataset applies EXIF correction, aspect-preserving letterboxing to 384 x 384, bilinear interpolation for images, and nearest-neighbor interpolation for masks. The mask targets are then reduced to 96 x 96 using nearest-neighbor interpolation.

## Architecture

The multi-task network uses a MobileNetV3-Small encoder initialized from the selected frozen classification baseline [2]. The classification head operates on the deepest encoder feature map. A multi-scale, FPN-like decoder receives feature maps at strides 4, 8, 16, and 32 (16, 24, 48, and 576 channels, respectively) and returns a one-channel 96 x 96 localization logit map. The full multi-task model has approximately 2.08 million trainable parameters. The classification-only control uses the same encoder initialization and binary classification head without the localization decoder.

The model receives three-channel 384 x 384 inputs. The localization head therefore predicts a coarse 96 x 96 grid rather than native-resolution fracture boundaries. Upsampling this output for display cannot recreate spatial detail that is absent from the model output.

![Study workflow and model outputs](figures/study_workflow.png){ width=95% }

## Loss functions and optimization

The classification loss is weighted binary cross-entropy with logits. The positive weight is the training negative-to-positive ratio, 2,252 / 478 = 4.7113. The segmentation loss combines per-image binary cross-entropy and soft Dice loss with equal coefficients (0.5 each). Positive and negative image contributions are balanced using weights derived from the training class frequencies: 2.8556 for positive images and 0.6061 for negative images. In the fixed-weight multi-task reference, the segmentation task loss is multiplied by 0.5 and added to the classification loss.

All V2 and GradNorm experiments use AdamW with learning rate 1e-4, weight decay 1e-4, gradient clipping at 1.0, batch size 8, validation batch size 16, a maximum of 12 epochs, and early-stopping patience of 4. Training uses CPU execution with eight PyTorch threads. The three seeds are 42, 123, and 2026. Paired control and multi-task runs use the same seed-derived data order and the same baseline initialization.

Training augmentation is applied synchronously to images and masks: rotation within +/-5 degrees, scale 0.95-1.05, and translation within +/-3% of the 384-pixel input. Positive masks are checked after conversion to the actual 96 x 96 target. A transformation that would erase a positive mask is rejected, with up to eight attempts before falling back to the original aligned image-mask pair. This mask-safe behavior was introduced after an earlier V1 augmentation attempt caused a positive mask to disappear for one image; the failed attempt was preserved and is not included in the reported V2 results.

## Experimental variants

### Initial classification baseline screening

Three classifier configurations were compared using the existing baseline workflow: frozen MobileNetV3-Small, fine-tuned MobileNetV3-Small, and frozen ResNet-18. Model selection prioritized validation AUROC, with average precision as the secondary criterion. The frozen MobileNetV3-Small was selected and its checkpoint was frozen before the earlier baseline test workflow. Its checkpoint initialization was then reused by the multi-task architecture.

### Fixed-weight multi-task reference

The V2 study compared a classification-only control with the multi-task classifier/localizer for each of the three seeds. The segmentation task weight was fixed at 0.5. Per-seed best checkpoints were selected using validation AUROC, then average precision, then lower validation classification loss.

### Per-minibatch GradNorm V1

The first adaptive experiment used positive task weights normalized to sum to 2 and updated them at each minibatch. The task-weight optimizer used learning rate 0.025 and GradNorm asymmetry parameter alpha = 1.5. Gradient norms were measured at the shared encoder layer `encoder.features[12]`. This implementation is treated as an exploratory GradNorm variant because its training histories showed strong task-weight imbalance and near-collapse of the segmentation weight in two seeds.

### Bounded epochwise EMA GradNorm V2 pilot

A bounded EMA pilot was run for seed 42 only. Task weights were constrained to [0.2, 1.8] and sum to 2, the loss EMA coefficient was 0.90, alpha was 1.5, and the task-weight optimizer learning rate was 0.005. Weights were updated once per epoch. This was a single-seed pilot and is not a three-seed comparison.

### Windowed bounded EMA GradNorm

The final adaptive variant updates task weights after each 25-batch window. Weights are bounded to [0.2, 1.8] and sum to 2. The task-weight optimizer is Adam with learning rate 0.005; alpha = 1.5; and the task-loss EMA coefficient is 0.90. The first completed window establishes the reference task losses. Gradient norms are measured at `encoder.features[12]`.

**Estimator qualification:** within each window, the implementation uses the sample-weighted mean of per-batch unweighted shared-layer gradient norms. It does not compute the norm of a single gradient accumulated over all batches in the window. The method is therefore described as a *window-averaged bounded EMA GradNorm approximation*, not canonical GradNorm without qualification. Model parameters are updated on every batch using the task weights held during that window; the weight update applies to subsequent batches.

## Evaluation metrics and selection

Classification is assessed with AUROC and average precision (AP) as threshold-independent metrics, alongside thresholded accuracy, balanced accuracy, sensitivity, specificity, precision, and F1 at 0.50. Segmentation is evaluated on positive images using per-image Dice and IoU, while predicted foreground on negative images is reported separately. The primary multi-task validation segmentation threshold is 0.50. Model checkpoints are selected using validation AUROC, then AP, then the lowest validation classification loss. No statistical significance tests are performed; three-seed mean and sample standard deviation are descriptive summaries only.

A separate validation-only threshold sensitivity analysis evaluated the seed-42 GradNorm localization branch at thresholds from 0.005 to 0.80. This analysis did not change the checkpoint and is exploratory because the same validation partition had already been used for checkpoint selection. A separate GradNorm classification threshold calibration has not yet been completed; therefore, the application retains 0.50 as a default classification operating point.

# Results

## Initial classification baseline screening

| Model | Validation AUROC | Validation AP |
|---|---:|---:|
| Frozen MobileNetV3-Small | 0.9117 | 0.7231 |
| Fine-tuned MobileNetV3-Small | 0.9069 | 0.7403 |
| Frozen ResNet-18 | 0.8717 | 0.6379 |

The frozen MobileNetV3-Small was selected because AUROC was the primary selection criterion. Fine-tuned MobileNetV3-Small had a slightly higher AP but lower AUROC. The selected checkpoint was used as the shared initialization for the subsequent multi-task experiments.

## Fixed-weight multi-task comparison

| Seed | Control AUROC | Control AP | Multi-task AUROC | Multi-task AP | Multi-task positive Dice |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.9246 | 0.7832 | 0.9015 | 0.7330 | 0.1705 |
| 123 | 0.9170 | 0.7751 | 0.9276 | 0.7950 | 0.2694 |
| 2026 | 0.9271 | 0.8148 | 0.9315 | 0.8244 | 0.2911 |
| **Mean** | **0.9229** | **0.7910** | **0.9202** | **0.7841** | **0.2436** |

The fixed-weight multi-task arm did not improve mean AUROC or AP over its matched classification-only controls. Results varied by seed: the multi-task arm was weaker for seed 42 but stronger for seeds 123 and 2026. The mean positive-image Dice was 0.2436 at the 0.50 segmentation threshold.

## Adaptive task-balancing experiments

| Variant | n | AUROC | AP | Positive Dice | Note |
|---|---:|---:|---:|---:|---|
| Classifier control | 3 | 0.9229 +/- 0.0053 | 0.7910 +/- 0.0210 | -- | Reference |
| Fixed multi-task | 3 | 0.9202 +/- 0.0163 | 0.7841 +/- 0.0466 | 0.2436 +/- 0.0643 | No mean classification gain |
| GradNorm V1, per-batch | 3 | 0.9310 +/- 0.0061 | 0.8170 +/- 0.0223 | 0.3125 +/- 0.0524 | Weight collapse in 2/3 seeds |
| EMA GradNorm V2, epoch | 1 | 0.9282 | 0.8176 | 0.2513 | Single-seed pilot |
| Bounded EMA GradNorm, windowed | 3 | 0.9236 +/- 0.0086 | 0.7952 +/- 0.0189 | 0.2548 +/- 0.0274 | Modest change vs control |

Values for three-seed variants are mean +/- sample standard deviation across seeds. The epochwise V2 row is one seed and has no standard deviation. Dice is the mean per-image Dice among positive validation images at the variant's primary 0.50 threshold.

The per-minibatch GradNorm V1 variant produced the highest mean validation AUROC, AP, and Dice among the listed multi-task variants. However, its task weights approached a classification-dominant solution in seeds 42 and 123 (selected weights approximately 1.95 for classification and 0.05 for segmentation). This indicates that higher validation scores did not coincide with balanced optimization across the two objectives. Seed 2026 did not show the same degree of collapse, illustrating substantial seed dependence.

The windowed bounded EMA variant constrained this behavior by construction. Its per-seed results were:

| Seed | Best epoch | Validation AUROC | Validation AP | Positive Dice |
|---:|---:|---:|---:|---:|
| 42 | 8 | 0.9317 | 0.8100 | 0.2809 |
| 123 | 5 | 0.9245 | 0.8017 | 0.2573 |
| 2026 | 3 | 0.9146 | 0.7739 | 0.2263 |

![Validation comparison across adaptive variants](figures/variant_comparison.png){ width=95% }

Relative to the three-seed fixed-weight classification-only control, the windowed variant changed mean AUROC from 0.9229 to 0.9236 and mean AP from 0.7910 to 0.7952. These small descriptive differences should not be interpreted as a demonstrated improvement. No paired statistical test or independent test-set evaluation was performed.

## GradNorm localization threshold sensitivity

For seed 42, a validation-only threshold analysis of the 96 x 96 localization branch evaluated 16 thresholds. The best mean positive-image Dice among the tested values occurred at threshold 0.03, but the improvement over 0.50 was small and was accompanied by more false-positive negative images.

| Metric | Threshold 0.50 | Threshold 0.03 |
|---|---:|---:|
| Positive mean Dice | 0.2809 | 0.2888 |
| Positive mean IoU | 0.2000 | 0.2068 |
| Positive pixel recall | 0.4354 | 0.5227 |
| Negative-image false-positive rate | 4.14% | 5.38% |
| Positive images with zero Dice | 44/103 | 43/103 |

This sensitivity analysis shows that threshold adjustment alone does not resolve localization failure: at threshold 0.03, 43 of 103 positive validation images still had zero Dice overlap. The threshold was not adopted as a claim of independently validated segmentation performance.

## Legacy segmentation model used in the demonstration application

The current Streamlit demonstration uses a separate legacy Stage 6.109 DeepLabV3-MobileNetV3-Large checkpoint for full-resolution segmentation, while the GradNorm seed-42 checkpoint provides image-level classification and classification Grad-CAM. The legacy checkpoint was copied into the rebuild project after its SHA-256 was verified. Its own earlier validation analysis used a different cohort of 598 images (107 positive and 491 negative) and reported positive mean Dice 0.3283 at a validation-derived threshold of 0.10, with 55 negative images producing a non-empty predicted region.

These legacy segmentation figures are not directly comparable with the rebuild V1 validation results. The two models were trained under different protocols and evaluated on different validation cohorts. The application therefore presents their outputs as separate model predictions and flags disagreement; it does not claim a jointly trained or independently validated fusion system.

# Discussion

The experiments do not show that adding a localization task with a fixed weight automatically improves fracture classification. In the matched V2 study, the multi-task arm had slightly lower three-seed mean AUROC and AP than the classification-only control, and its segmentation Dice varied substantially by seed. This is consistent with the practical difficulty of balancing image-level and pixel-level objectives when their gradient scales and learning dynamics differ.

Per-minibatch GradNorm V1 improved mean validation metrics in this small experiment, but the task weights collapsed toward classification in two seeds. This is a critical qualification: a multi-task model can appear to perform well on the validation classification objective while effectively reducing the contribution of localization. The bounded epochwise EMA pilot reduced weight movement and was only run for one seed. The windowed bounded EMA variant produced bounded weights and modest mean validation classification metrics close to the control, but did not produce a decisive gain in localization. Its three-seed Dice mean (0.2548) was close to the fixed-weight multi-task mean (0.2436), with overlapping descriptive variability.

The localization branch operates at 96 x 96. This output resolution limits the spatial precision available to the model, especially for thin, low-contrast fracture-associated structures. Upsampling the map for display preserves the coarse prediction but does not recover fine boundaries. FracAtlas masks are fracture-associated annotations and should not automatically be interpreted as exact fracture-line delineations. Recent FracAtlas segmentation research explicitly treats thin-structure geometry and constrained mask refinement as important challenges [6].

The Grad-CAM visualizations in the application provide qualitative attribution for the classifier. They are not segmentation labels and do not confirm a fracture location. In the current app, a fracture-positive Grad-CAM is displayed only when the classifier predicts the positive class. The independent legacy segmenter may still produce a non-empty region on an image classified as non-fractured; this is surfaced as model disagreement rather than hidden.

The FAD-MIL study provides another example of global and local feature aggregation for fracture classification [5]. Its reported AUROC and AP cannot be used as a direct benchmark for the present work because the split, method, and evaluation protocol differ. Similarly, the legacy Stage 6.109 segmentation result and the current GradNorm localization result come from different cohorts and must not be ranked as if they were a single controlled comparison.

# Limitations

1. **Single public dataset and image-level splitting.** The study uses FracAtlas only. Patient identifiers were unavailable in the working manifests, so patient-level independence cannot be verified. Near-duplicate or repeated-examination leakage cannot be ruled out solely through image-level split checks.
2. **Source-label provenance discrepancy.** The published dataset descriptor reports 717 positive images, whereas the local CSV contains 719 positive labels. Two ambiguous folder-copy IDs were held, but the discrepancy should be resolved with dataset maintainers or authoritative source metadata before a final public benchmark claim.
3. **Annotation scope.** The masks are fracture-associated regions and do not necessarily trace exact fracture fissures or complete bone boundaries. Technical polygon consistency does not replace independent expert review.
4. **Low-resolution multi-task localization.** The current decoder outputs 96 x 96 masks from 384 x 384 inputs. This is coarse for thin structures and contributes to missed or imprecise regions.
5. **Limited seeds and no inferential testing.** Three seeds provide only a small descriptive estimate of variability. No confidence intervals, paired tests, or external replication were generated for the reported multi-task comparisons.
6. **Validation reuse.** Validation data were used for early stopping and checkpoint selection; the localization threshold sweep also used the same validation partition. Those threshold metrics are exploratory and not independent estimates.
7. **No new test evaluation for the multi-task variants.** The GradNorm and V2 experiments did not use the reserved test partition. No held-out test performance is claimed for them.
8. **Prototype application is not a fused model.** The current application combines a GradNorm classifier with a separately trained legacy segmentation model. The models have different training histories and validation cohorts, and no fusion rule has been validated.
9. **No clinical reader or prospective evaluation.** The project does not include radiologist-reader studies, clinical workflow validation, or prospective assessment. It must not be used for medical decisions.

# Conclusion

This project developed a governed FracAtlas experiment cohort and evaluated shared-encoder multi-task fracture classification/localization using fixed-weight and adaptive task-balancing variants. Fixed-weight multi-task learning did not produce a consistent classification benefit over matched controls. Per-minibatch GradNorm produced higher mean validation metrics but showed task-weight collapse in two seeds. The windowed bounded EMA variant constrained task weights and yielded validation AUROC 0.9236 +/- 0.0086, AP 0.7952 +/- 0.0189, and positive-image Dice 0.2548 +/- 0.0274 across three seeds, representing only a modest descriptive change relative to the classification-only control.

The principal conclusion is therefore cautious: adaptive task balancing is sensitive to update schedule and seed, and classification discrimination does not guarantee useful pixel-level localization. The current results support further controlled investigation, not a claim of clinically reliable fracture detection or accurate fracture-boundary segmentation. The application demonstrates separate classification and segmentation outputs while exposing their disagreement and limitations.

# Reproducibility and project artifacts

The rebuild was run in a CPU-only Windows environment using Python 3.14.6, PyTorch 2.13.0+cpu, TorchVision 0.28.0+cpu, NumPy 2.5.1, pandas 3.0.3, Pillow 12.3.0, scikit-learn 1.9.0, Matplotlib 3.11.1, and Streamlit 1.59.1. The principal experiment scripts and configuration records are retained in the project repository. The core artifacts include the frozen V1 manifests, derived localization masks, multi-task architecture and dataset implementation, fixed-weight V2 histories, GradNorm V1/V2/windowed histories, per-seed checkpoints, and validation threshold-analysis outputs.

The original source dataset and original legacy project were kept read-only during rebuild experiments. The imported Stage 6.109 checkpoint was copied into the rebuild project and verified against SHA-256 `393e5852ea7f5e7a7c29b297cfd071deecbae8a9473b3830c282093756401756`. The GradNorm seed-42 checkpoint was verified against its saved run summary in the application. No training or evaluation in this manuscript uses the reserved test partition for the V2 or GradNorm variants.

# References

1. Abedeen, I., Rahman, M. A., Prottyasha, F. Z., Ahmed, T., Chowdhury, T. M., and Shatabda, S. (2023). FracAtlas: A Dataset for Fracture Classification, Localization and Segmentation of Musculoskeletal Radiographs. *Scientific Data*, 10, 521. https://doi.org/10.1038/s41597-023-02432-4
2. Howard, A., Sandler, M., Chu, G., Chen, L.-C., Chen, B., Tan, M., Wang, W., Zhu, Y., Pang, R., Vasudevan, V., Le, Q. V., and Adam, H. (2019). Searching for MobileNetV3. *Proceedings of the IEEE/CVF International Conference on Computer Vision*, 1314-1324.
3. Chen, Z., Badrinarayanan, V., Lee, C.-Y., and Rabinovich, A. (2018). GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks. *Proceedings of the 35th International Conference on Machine Learning*, PMLR 80, 794-803.
4. Chen, L.-C., Papandreou, G., Schroff, F., and Adam, H. (2017). Rethinking Atrous Convolution for Semantic Image Segmentation. arXiv:1706.05587.
5. Xue, F., Zhang, Y., Zhao, W., Wang, Z., Maimaiti, A., Zhang, J., et al. (2026). FAD-MIL: A weakly supervised fracture detection model based on X-ray images. *Scientific Reports*, 16, 13868. https://doi.org/10.1038/s41598-026-44675-2
6. Ahmed, A., Imran, A. S., Kastrati, Z., and Daudpota, S. M. (2026). Beyond prompt-only segmentation: Foundation model-guided trust-region label refinement for single-stage bone fracture instance segmentation. *Engineering Applications of Artificial Intelligence*, 182, 115849. https://doi.org/10.1016/j.engappai.2026.115849
7. Loshchilov, I., and Hutter, F. (2019). Decoupled Weight Decay Regularization. *International Conference on Learning Representations*.

---

**Before external submission:** replace author/affiliation placeholders; check every metric against the local CSV and JSON artifacts; add any required institutional ethics/data-use statement; confirm the final bibliography style; and obtain supervisor/clinical review of the claims and figures.
