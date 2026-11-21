from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from torch.utils.data import DataLoader


# ============================================================
# PROJECT IMPORTS AND PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "code"))

from data.fracatlas_multitask_dataset_v2 import (
    FracAtlasMultiTaskDataset,
)

from models.multitask_architecture_v1 import (
    MobileNetV3SmallMultiTask384,
)


# ============================================================
# VERSIONED EXPERIMENT CONFIGURATION
# ============================================================

RUN_ROOT = (
    ROOT
    / "results"
    / "experiments"
    / "fracture_evidence_study_gradnorm_windowed_v1_retry1"
)

PROTOCOL_ID = "windowed_bounded_ema_gradnorm_v1_retry1"

PLANNED_SEEDS = [42, 123, 2026]

BATCH_SIZE = 8
VALIDATION_BATCH_SIZE = 16

MAX_EPOCHS = 12
EARLY_STOPPING_PATIENCE = 4

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
GRADIENT_CLIP = 1.0

CPU_THREADS = 8

INPUT_SIZE = 384
MASK_SIZE = 96

TRAIN_POSITIVE_COUNT = 478
TRAIN_NEGATIVE_COUNT = 2252
TRAIN_COUNT = TRAIN_POSITIVE_COUNT + TRAIN_NEGATIVE_COUNT

POSITIVE_PRIOR = TRAIN_POSITIVE_COUNT / TRAIN_COUNT
NEGATIVE_PRIOR = TRAIN_NEGATIVE_COUNT / TRAIN_COUNT

CLASSIFICATION_POS_WEIGHT = (
    TRAIN_NEGATIVE_COUNT / TRAIN_POSITIVE_COUNT
)

SEGMENTATION_POSITIVE_WEIGHT = 0.5 / POSITIVE_PRIOR
SEGMENTATION_NEGATIVE_WEIGHT = 0.5 / NEGATIVE_PRIOR

SEGMENTATION_BCE_WEIGHT = 0.5
SEGMENTATION_DICE_WEIGHT = 0.5

CLASSIFICATION_THRESHOLD = 0.5
SEGMENTATION_THRESHOLD = 0.5


# Windowed GradNorm configuration.

SHARED_LAYER_NAME = "encoder.features[12]"

WINDOW_BATCHES = 25

TASK_WEIGHT_LEARNING_RATE = 0.005

GRADNORM_ALPHA = 1.5

LOSS_EMA_BETA = 0.90

TASK_WEIGHT_MIN = 0.20
TASK_WEIGHT_MAX = 1.80
TASK_WEIGHT_SUM = 2.0


EXPECTED_BASELINE_SHA256 = (
    "ecb711054d471b27c31bf0119c0cdecd6324f48280c007"
    "f8e3140906839f86c5"
)


# ============================================================
# FINITE-VALUE HELPERS
# ============================================================

def finite_values(
    values: Iterable,
    description: str,
) -> None:

    """
    Validate any iterable of numeric values.

    Supports lists, tuples, generators and dict_values.
    """

    try:
        array = np.asarray(
            list(values),
            dtype=np.float64,
        )

    except TypeError:
        array = np.asarray(
            [values],
            dtype=np.float64,
        )

    if array.size == 0:
        raise RuntimeError(
            f"No values supplied for finite check: {description}"
        )

    if not np.isfinite(array).all():
        raise RuntimeError(
            f"Non-finite values detected: {description}: {array}"
        )


# ============================================================
# FILE HELPERS
# ============================================================

def sha256_file(path: Path) -> str:

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def save_json(
    path: Path,
    content: dict,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_name(
        path.name + ".tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            content,
            file,
            indent=4,
            ensure_ascii=False,
        )

    temporary.replace(path)


def save_csv(
    path: Path,
    fields: list[str],
    rows: list[dict],
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_name(
        path.name + ".tmp"
    )

    with temporary.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="raise",
        )

        writer.writeheader()
        writer.writerows(rows)

    temporary.replace(path)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed: int) -> None:

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():

        raise RuntimeError(
            "This experiment is configured for CPU-only execution."
        )


def make_loader(
    dataset,
    batch_size: int,
    shuffle: bool,
    seed: int | None = None,
) -> DataLoader:

    generator = None

    if seed is not None:

        generator = torch.Generator()
        generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
        generator=generator,
    )


# ============================================================
# LOSS FUNCTIONS — MATCHED TO STUDY V2
# ============================================================

def classification_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:

    pos_weight = torch.tensor(
        CLASSIFICATION_POS_WEIGHT,
        dtype=torch.float32,
        device=logits.device,
    )

    return F.binary_cross_entropy_with_logits(
        logits,
        labels,
        pos_weight=pos_weight,
    )


def segmentation_loss(
    logits: torch.Tensor,
    masks: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:

    """
    Per-image BCE + soft Dice loss.

    Positive and negative contributions are balanced
    using the fixed training class frequencies.
    """

    if logits.shape != masks.shape:

        raise ValueError(
            f"Segmentation shape mismatch: "
            f"{logits.shape} vs {masks.shape}"
        )

    bce_map = F.binary_cross_entropy_with_logits(
        logits,
        masks,
        reduction="none",
    )

    bce_per_image = (
        bce_map.flatten(start_dim=1)
        .mean(dim=1)
    )

    probabilities = torch.sigmoid(
        logits
    ).flatten(start_dim=1)

    targets = masks.flatten(start_dim=1)

    intersection = (
        probabilities * targets
    ).sum(dim=1)

    denominator = (
        probabilities.sum(dim=1)
        + targets.sum(dim=1)
    )

    dice_score = (
        2.0 * intersection + 1.0
    ) / (
        denominator + 1.0
    )

    dice_per_image = 1.0 - dice_score

    per_image_loss = (
        SEGMENTATION_BCE_WEIGHT * bce_per_image
        + SEGMENTATION_DICE_WEIGHT * dice_per_image
    )

    sample_weights = torch.where(
        labels >= 0.5,
        torch.full_like(
            labels,
            SEGMENTATION_POSITIVE_WEIGHT,
        ),
        torch.full_like(
            labels,
            SEGMENTATION_NEGATIVE_WEIGHT,
        ),
    )

    return (
        per_image_loss * sample_weights
    ).mean()


# ============================================================
# SHARED-LAYER GRADIENT NORM
# ============================================================

def gradient_norm_from_autograd(
    loss: torch.Tensor,
    shared_parameters: list[nn.Parameter],
) -> float:

    """
    Calculate the norm of the task gradient at the shared layer.

    The graph is retained for the final weighted backward pass.
    """

    gradients = torch.autograd.grad(
        outputs=loss,
        inputs=shared_parameters,
        retain_graph=True,
        create_graph=False,
        allow_unused=True,
    )

    squared_norm = 0.0
    used_tensors = 0

    for gradient in gradients:

        if gradient is not None:

            gradient_float = gradient.detach().float()

            squared_norm += float(
                gradient_float.pow(2).sum().item()
            )

            used_tensors += 1

    if used_tensors == 0:

        raise RuntimeError(
            "Selected shared layer received no gradient from a task."
        )

    result = math.sqrt(
        max(squared_norm, 0.0)
    )

    if not math.isfinite(result) or result <= 0.0:

        raise RuntimeError(
            f"Invalid shared-layer gradient norm: {result}"
        )

    return result


# ============================================================
# WINDOWED BOUNDED EMA GRADNORM CONTROLLER
# ============================================================

class WindowedGradNormController:

    """
    Two-task bounded EMA GradNorm controller.

    Classification and segmentation weights:

        0.20 <= weight <= 1.80

        classification_weight + segmentation_weight = 2.0

    Updates occur once per completed 25-batch window.

    The first completed window establishes the initial task-loss
    reference. Later window losses update their EMA values.

    IMPORTANT:
    The gradient estimator is the sample-weighted mean of
    per-batch gradient norms. It is not the gradient norm of
    one accumulated batch-window gradient.
    """

    def __init__(self):

        # Scalar parameterization:
        #
        # w_cls = 0.20 + 1.60 * sigmoid(logit)
        # w_seg = 2.00 - w_cls
        #
        # This guarantees both weights stay bounded and sum to 2.

        self.logit = nn.Parameter(
            torch.tensor(
                0.0,
                dtype=torch.float32,
            )
        )

        self.optimizer = torch.optim.Adam(
            [self.logit],
            lr=TASK_WEIGHT_LEARNING_RATE,
        )

        self.initial_losses = None
        self.ema_losses = None

        self.update_count = 0

    def weights_tensor(self) -> torch.Tensor:

        classification_weight = (
            TASK_WEIGHT_MIN
            + (
                TASK_WEIGHT_MAX - TASK_WEIGHT_MIN
            ) * torch.sigmoid(self.logit)
        )

        segmentation_weight = (
            TASK_WEIGHT_SUM - classification_weight
        )

        return torch.stack(
            [
                classification_weight,
                segmentation_weight,
            ]
        )

    def weights(self) -> tuple[float, float]:

        with torch.no_grad():

            values = (
                self.weights_tensor()
                .cpu()
                .numpy()
                .astype(float)
            )

        return (
            float(values[0]),
            float(values[1]),
        )

    def update_window(
        self,
        mean_classification_loss: float,
        mean_segmentation_loss: float,
        mean_classification_gradient_norm: float,
        mean_segmentation_gradient_norm: float,
        epoch: int,
        window_index: int,
        global_batch_end: int,
        window_sample_count: int,
    ) -> dict:

        values = [
            mean_classification_loss,
            mean_segmentation_loss,
            mean_classification_gradient_norm,
            mean_segmentation_gradient_norm,
        ]

        finite_values(
            values,
            "window inputs",
        )

        if (
            mean_classification_loss <= 0
            or mean_segmentation_loss <= 0
        ):

            raise RuntimeError(
                "GradNorm requires strictly positive task losses."
            )

        if (
            mean_classification_gradient_norm <= 0
            or mean_segmentation_gradient_norm <= 0
        ):

            raise RuntimeError(
                "GradNorm requires positive task gradient norms."
            )

        current_losses = torch.tensor(
            [
                mean_classification_loss,
                mean_segmentation_loss,
            ],
            dtype=torch.float32,
        )

        # First completed window defines the initial reference.
        if self.initial_losses is None:

            self.initial_losses = current_losses.clone()
            self.ema_losses = current_losses.clone()

        else:

            self.ema_losses = (
                LOSS_EMA_BETA * self.ema_losses
                + (1.0 - LOSS_EMA_BETA) * current_losses
            )

        base_norms = torch.tensor(
            [
                mean_classification_gradient_norm,
                mean_segmentation_gradient_norm,
            ],
            dtype=torch.float32,
        )

        self.optimizer.zero_grad(
            set_to_none=True
        )

        weights_before_tensor = self.weights_tensor()

        weighted_norms = (
            weights_before_tensor * base_norms
        )

        # Relative inverse training rates from EMA losses.
        loss_ratios = (
            self.ema_losses
            / self.initial_losses.clamp_min(1e-12)
        )

        relative_inverse_rates = (
            loss_ratios
            / loss_ratios.mean().clamp_min(1e-12)
        )

        # GradNorm target norms are detached from the
        # task-weight optimization graph.
        mean_weighted_norm = (
            weighted_norms.detach().mean()
        )

        target_norms = (
            mean_weighted_norm
            * relative_inverse_rates.pow(GRADNORM_ALPHA)
        ).detach()

        gradnorm_objective = torch.abs(
            weighted_norms - target_norms
        ).sum()

        if not torch.isfinite(gradnorm_objective):

            raise RuntimeError(
                "Non-finite GradNorm objective."
            )

        gradnorm_objective.backward()

        self.optimizer.step()

        # Prevent extreme logits and numerical saturation.
        with torch.no_grad():

            self.logit.clamp_(
                -12.0,
                12.0,
            )

        weights_after = self.weights()

        if not (
            TASK_WEIGHT_MIN - 1e-6
            <= weights_after[0]
            <= TASK_WEIGHT_MAX + 1e-6
        ):

            raise RuntimeError(
                f"Classification task weight escaped bounds: {weights_after}"
            )

        if not (
            TASK_WEIGHT_MIN - 1e-6
            <= weights_after[1]
            <= TASK_WEIGHT_MAX + 1e-6
        ):

            raise RuntimeError(
                f"Segmentation task weight escaped bounds: {weights_after}"
            )

        if abs(sum(weights_after) - TASK_WEIGHT_SUM) > 1e-5:

            raise RuntimeError(
                f"Task weights do not sum to 2: {weights_after}"
            )

        self.update_count += 1

        ema_cls, ema_seg = [
            float(x)
            for x in self.ema_losses.tolist()
        ]

        initial_cls, initial_seg = [
            float(x)
            for x in self.initial_losses.tolist()
        ]

        rate_cls, rate_seg = [
            float(x)
            for x in relative_inverse_rates.tolist()
        ]

        base_cls, base_seg = [
            float(x)
            for x in base_norms.tolist()
        ]

        weighted_cls, weighted_seg = [
            float(x)
            for x in weighted_norms.detach().tolist()
        ]

        target_cls, target_seg = [
            float(x)
            for x in target_norms.tolist()
        ]

        return {
            "epoch": int(epoch),
            "window_index": int(window_index),
            "global_batch_end": int(global_batch_end),
            "window_sample_count": int(window_sample_count),

            "window_classification_loss": float(
                mean_classification_loss
            ),

            "window_segmentation_loss": float(
                mean_segmentation_loss
            ),

            "initial_classification_loss": initial_cls,
            "initial_segmentation_loss": initial_seg,

            "ema_classification_loss": ema_cls,
            "ema_segmentation_loss": ema_seg,

            "relative_inverse_rate_classification": rate_cls,
            "relative_inverse_rate_segmentation": rate_seg,

            "base_classification_gradient_norm": base_cls,
            "base_segmentation_gradient_norm": base_seg,

            "weighted_classification_gradient_norm_before_update": weighted_cls,
            "weighted_segmentation_gradient_norm_before_update": weighted_seg,

            "target_classification_gradient_norm": target_cls,
            "target_segmentation_gradient_norm": target_seg,

            "gradnorm_objective": float(
                gradnorm_objective.detach().item()
            ),

            "classification_weight_before_update": float(
                weights_before_tensor[0].detach().item()
            ),

            "segmentation_weight_before_update": float(
                weights_before_tensor[1].detach().item()
            ),

            "classification_weight_after_update": weights_after[0],
            "segmentation_weight_after_update": weights_after[1],

            "weight_update_number": int(
                self.update_count
            ),
        }


# ============================================================
# CLASSIFICATION METRICS
# ============================================================

def classification_metrics(
    labels,
    probabilities,
) -> dict:

    labels = np.asarray(
        labels,
        dtype=np.int64,
    )

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if len(labels) == 0:

        raise ValueError(
            "Cannot calculate metrics on empty labels."
        )

    if len(np.unique(labels)) != 2:

        raise ValueError(
            "Validation metrics require both classes."
        )

    if len(labels) != len(probabilities):

        raise ValueError(
            "Labels/probabilities length mismatch."
        )

    if not np.isfinite(probabilities).all():

        raise ValueError(
            "Non-finite validation probabilities."
        )

    predictions = (
        probabilities >= CLASSIFICATION_THRESHOLD
    ).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp)
        else 0.0
    )

    return {
        "n": int(len(labels)),

        "positive_count": int(labels.sum()),

        "negative_count": int(
            len(labels) - labels.sum()
        ),

        "auroc": float(
            roc_auc_score(
                labels,
                probabilities,
            )
        ),

        "average_precision": float(
            average_precision_score(
                labels,
                probabilities,
            )
        ),

        "accuracy_at_0_5": float(
            np.mean(predictions == labels)
        ),

        "balanced_accuracy_at_0_5": float(
            balanced_accuracy_score(
                labels,
                predictions,
            )
        ),

        "precision_at_0_5": float(
            precision_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),

        "sensitivity_at_0_5": float(
            recall_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),

        "specificity_at_0_5": float(
            specificity
        ),

        "f1_at_0_5": float(
            f1_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),

        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


# ============================================================
# SEGMENTATION METRICS
# ============================================================

def segmentation_metrics(
    prediction_records: list[dict],
) -> dict:

    positive_dice = []
    positive_iou = []

    total_tp = 0
    total_fp = 0
    total_fn = 0

    negative_foreground_fractions = []

    for record in prediction_records:

        prediction = record["prediction"].astype(bool)
        target = record["target"].astype(bool)

        label = int(record["label"])

        intersection = int(
            np.logical_and(
                prediction,
                target,
            ).sum()
        )

        predicted_pixels = int(
            prediction.sum()
        )

        target_pixels = int(
            target.sum()
        )

        false_positive = (
            predicted_pixels - intersection
        )

        false_negative = (
            target_pixels - intersection
        )

        if label == 1:

            dice = (
                2.0 * intersection + 1e-8
            ) / (
                predicted_pixels
                + target_pixels
                + 1e-8
            )

            iou = (
                intersection + 1e-8
            ) / (
                predicted_pixels
                + target_pixels
                - intersection
                + 1e-8
            )

            positive_dice.append(dice)
            positive_iou.append(iou)

            total_tp += intersection
            total_fp += false_positive
            total_fn += false_negative

        else:

            negative_foreground_fractions.append(
                predicted_pixels / prediction.size
            )

    pixel_precision = (
        total_tp / (total_tp + total_fp)
        if (total_tp + total_fp)
        else 0.0
    )

    pixel_recall = (
        total_tp / (total_tp + total_fn)
        if (total_tp + total_fn)
        else 0.0
    )

    pixel_f1 = (
        2.0
        * pixel_precision
        * pixel_recall
        / (pixel_precision + pixel_recall)
        if (pixel_precision + pixel_recall)
        else 0.0
    )

    return {
        "positive_images_evaluated": int(
            len(positive_dice)
        ),

        "mean_dice_positive_images": (
            float(np.mean(positive_dice))
            if positive_dice else 0.0
        ),

        "median_dice_positive_images": (
            float(np.median(positive_dice))
            if positive_dice else 0.0
        ),

        "mean_iou_positive_images": (
            float(np.mean(positive_iou))
            if positive_iou else 0.0
        ),

        "pixel_precision_positive_images": float(
            pixel_precision
        ),

        "pixel_recall_positive_images": float(
            pixel_recall
        ),

        "pixel_f1_positive_images": float(
            pixel_f1
        ),

        "negative_images_evaluated": int(
            len(negative_foreground_fractions)
        ),

        "mean_negative_predicted_foreground_fraction": (
            float(np.mean(negative_foreground_fractions))
            if negative_foreground_fractions else 0.0
        ),

        "median_negative_predicted_foreground_fraction": (
            float(np.median(negative_foreground_fractions))
            if negative_foreground_fractions else 0.0
        ),
    }


# ============================================================
# VALIDATION — TRAIN AND VALIDATION ONLY
# ============================================================

def validate(
    model,
    loader,
) -> dict:

    model.eval()

    labels_all = []
    probabilities_all = []

    prediction_rows = []
    segmentation_records = []

    classification_loss_total = 0.0
    segmentation_loss_total = 0.0

    total_samples = 0

    with torch.inference_mode():

        for batch in loader:

            images = batch["image"]
            labels = batch["label"]
            masks = batch["mask"]

            output = model(images)

            logits = output["classification_logits"]

            cls_loss = classification_loss(
                logits,
                labels,
            )

            probabilities = torch.sigmoid(logits)

            batch_count = len(labels)

            classification_loss_total += (
                float(cls_loss.item()) * batch_count
            )

            total_samples += batch_count

            labels_np = labels.numpy().astype(
                np.int64
            )

            probabilities_np = probabilities.numpy().astype(
                np.float64
            )

            labels_all.extend(
                labels_np.tolist()
            )

            probabilities_all.extend(
                probabilities_np.tolist()
            )

            for index, image_id in enumerate(
                batch["image_id"]
            ):

                prediction_rows.append({
                    "image_id": image_id,

                    "label": int(
                        labels_np[index]
                    ),

                    "probability": float(
                        probabilities_np[index]
                    ),

                    "predicted_at_0_5": int(
                        probabilities_np[index]
                        >= CLASSIFICATION_THRESHOLD
                    ),
                })

            seg_logits = output["localization_logits"]

            seg_loss = segmentation_loss(
                seg_logits,
                masks,
                labels,
            )

            segmentation_loss_total += (
                float(seg_loss.item()) * batch_count
            )

            predicted_masks = (
                torch.sigmoid(seg_logits)
                >= SEGMENTATION_THRESHOLD
            ).squeeze(1).cpu().numpy()

            targets = (
                masks >= 0.5
            ).squeeze(1).cpu().numpy()

            for index in range(batch_count):

                segmentation_records.append({
                    "label": int(
                        labels_np[index]
                    ),

                    "prediction": predicted_masks[index],

                    "target": targets[index],
                })

    if total_samples == 0:

        raise RuntimeError(
            "Validation loader returned no samples."
        )

    cls_metrics = classification_metrics(
        labels_all,
        probabilities_all,
    )

    cls_metrics["classification_loss"] = (
        classification_loss_total / total_samples
    )

    seg_metrics = segmentation_metrics(
        segmentation_records
    )

    seg_metrics["segmentation_loss"] = (
        segmentation_loss_total / total_samples
    )

    finite_values(
        [
            cls_metrics["auroc"],
            cls_metrics["average_precision"],
            cls_metrics["classification_loss"],
            seg_metrics["segmentation_loss"],
        ],
        "validation metrics",
    )

    return {
        "classification": cls_metrics,
        "segmentation": seg_metrics,
        "prediction_rows": prediction_rows,
    }


# ============================================================
# WINDOWED TRAINING EPOCH
# ============================================================

def train_windowed_epoch(
    model,
    loader,
    optimizer,
    controller: WindowedGradNormController,
    shared_parameters: list[nn.Parameter],
    epoch: int,
    global_batch_start: int,
) -> tuple[dict, list[dict], int]:

    model.train()

    total_loss_sum = 0.0
    classification_loss_sum = 0.0
    segmentation_loss_sum = 0.0

    total_samples = 0

    global_batch = global_batch_start

    window_batches = 0
    window_sample_count = 0

    window_cls_loss_sum = 0.0
    window_seg_loss_sum = 0.0

    window_cls_grad_sum = 0.0
    window_seg_grad_sum = 0.0

    window_index = 0

    window_history = []

    def close_window() -> None:

        nonlocal window_batches
        nonlocal window_sample_count

        nonlocal window_cls_loss_sum
        nonlocal window_seg_loss_sum

        nonlocal window_cls_grad_sum
        nonlocal window_seg_grad_sum

        nonlocal window_index

        if window_batches == 0:
            return

        if window_sample_count <= 0:

            raise RuntimeError(
                "Window contains no samples."
            )

        window_index += 1

        mean_cls_loss = (
            window_cls_loss_sum / window_sample_count
        )

        mean_seg_loss = (
            window_seg_loss_sum / window_sample_count
        )

        mean_cls_grad = (
            window_cls_grad_sum / window_sample_count
        )

        mean_seg_grad = (
            window_seg_grad_sum / window_sample_count
        )

        update = controller.update_window(
            mean_classification_loss=mean_cls_loss,
            mean_segmentation_loss=mean_seg_loss,

            mean_classification_gradient_norm=mean_cls_grad,
            mean_segmentation_gradient_norm=mean_seg_grad,

            epoch=epoch,
            window_index=window_index,

            global_batch_end=global_batch,
            window_sample_count=window_sample_count,
        )

        update["window_batches"] = int(
            window_batches
        )

        window_history.append(update)

        print(
            f"  Window {window_index:02d} "
            f"| batches={window_batches:02d} "
            f"| G_cls={mean_cls_grad:.6f} "
            f"| G_seg={mean_seg_grad:.6f} "
            f"| w_cls={update['classification_weight_after_update']:.4f} "
            f"| w_seg={update['segmentation_weight_after_update']:.4f} "
            f"| L_grad={update['gradnorm_objective']:.6f}"
        )

        # Reset accumulators for the next window.
        window_batches = 0
        window_sample_count = 0

        window_cls_loss_sum = 0.0
        window_seg_loss_sum = 0.0

        window_cls_grad_sum = 0.0
        window_seg_grad_sum = 0.0

    for batch in loader:

        global_batch += 1

        images = batch["image"]
        labels = batch["label"]
        masks = batch["mask"]

        batch_count = len(labels)

        optimizer.zero_grad(
            set_to_none=True
        )

        output = model(images)

        cls_loss = classification_loss(
            output["classification_logits"],
            labels,
        )

        seg_loss = segmentation_loss(
            output["localization_logits"],
            masks,
            labels,
        )

        # Measure both unweighted task gradients at the same layer.
        cls_gradient_norm = gradient_norm_from_autograd(
            cls_loss,
            shared_parameters,
        )

        seg_gradient_norm = gradient_norm_from_autograd(
            seg_loss,
            shared_parameters,
        )

        weights_before = (
            controller.weights_tensor().detach()
        )

        total_loss = (
            weights_before[0] * cls_loss
            + weights_before[1] * seg_loss
        )

        finite_values(
            [
                float(cls_loss.detach().item()),
                float(seg_loss.detach().item()),
                float(total_loss.detach().item()),
                cls_gradient_norm,
                seg_gradient_norm,
            ],
            "batch training values",
        )

        if not torch.isfinite(total_loss):

            raise RuntimeError(
                "Non-finite weighted training loss detected."
            )

        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=GRADIENT_CLIP,
        )

        optimizer.step()

        cls_value = float(
            cls_loss.detach().item()
        )

        seg_value = float(
            seg_loss.detach().item()
        )

        total_value = float(
            total_loss.detach().item()
        )

        total_loss_sum += (
            total_value * batch_count
        )

        classification_loss_sum += (
            cls_value * batch_count
        )

        segmentation_loss_sum += (
            seg_value * batch_count
        )

        total_samples += batch_count

        # Accumulate sample-weighted window statistics.
        window_batches += 1
        window_sample_count += batch_count

        window_cls_loss_sum += (
            cls_value * batch_count
        )

        window_seg_loss_sum += (
            seg_value * batch_count
        )

        window_cls_grad_sum += (
            cls_gradient_norm * batch_count
        )

        window_seg_grad_sum += (
            seg_gradient_norm * batch_count
        )

        if window_batches >= WINDOW_BATCHES:

            close_window()

    # The last window may contain fewer than 25 batches.
    # Its updated weights apply from the next epoch onward.
    close_window()

    if total_samples == 0:

        raise RuntimeError(
            "Training loader returned no samples."
        )

    epoch_metrics = {
        "train_total_loss": (
            total_loss_sum / total_samples
        ),

        "train_classification_loss": (
            classification_loss_sum / total_samples
        ),

        "train_segmentation_loss": (
            segmentation_loss_sum / total_samples
        ),
    }

    # This is the corrected iterable-safe finite check.
    finite_values(
        epoch_metrics.values(),
        "epoch metrics",
    )

    return (
        epoch_metrics,
        window_history,
        global_batch,
    )


# ============================================================
# CHECKPOINT SAVING
# ============================================================

def save_checkpoint(
    path: Path,
    model,
    epoch: int,
    seed: int,
    validation_metrics: dict,
    task_weights: tuple[float, float],
    controller: WindowedGradNormController,
) -> None:

    """
    Save tensors and primitive metadata only.
    Compatible with weights_only=True loading.
    """

    checkpoint = {
        "model_state_dict": {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        },

        "epoch": int(epoch),
        "seed": int(seed),

        "model_type": "windowed_gradnorm_multitask",

        "best_validation_classification": validation_metrics,

        "task_weights": {
            "classification": float(task_weights[0]),
            "segmentation": float(task_weights[1]),
        },

        "gradnorm_controller_logit": float(
            controller.logit.detach().item()
        ),

        "input_resolution": int(INPUT_SIZE),
        "mask_resolution": int(MASK_SIZE),

        "checkpoint_source_sha256": EXPECTED_BASELINE_SHA256,

        "protocol_id": PROTOCOL_ID,
    }

    temporary = path.with_name(
        path.name + ".tmp"
    )

    torch.save(
        checkpoint,
        temporary,
    )

    temporary.replace(path)


# ============================================================
# STUDY CONFIGURATION
# ============================================================

def study_config() -> dict:

    return {
        "study": "FracAtlas Fracture-Evidence Windowed GradNorm",

        "protocol_id": PROTOCOL_ID,

        "model": (
            "MobileNetV3-Small shared encoder "
            "+ fracture localization decoder"
        ),

        "source_training_protocol": (
            "fracture_evidence_study_v2 multitask arm"
        ),

        "planned_seeds": PLANNED_SEEDS,

        "input_resolution": INPUT_SIZE,
        "localization_resolution": MASK_SIZE,

        "batch_size": BATCH_SIZE,
        "validation_batch_size": VALIDATION_BATCH_SIZE,

        "maximum_epochs": MAX_EPOCHS,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,

        "optimizer": "AdamW",
        "model_learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "gradient_clip": GRADIENT_CLIP,

        "classification_positive_weight": CLASSIFICATION_POS_WEIGHT,

        "segmentation_positive_sample_weight": (
            SEGMENTATION_POSITIVE_WEIGHT
        ),

        "segmentation_negative_sample_weight": (
            SEGMENTATION_NEGATIVE_WEIGHT
        ),

        "segmentation_loss": "0.5 BCE + 0.5 soft Dice",

        "classification_threshold": CLASSIFICATION_THRESHOLD,
        "segmentation_threshold": SEGMENTATION_THRESHOLD,

        "gradnorm_variant": (
            "window-averaged bounded EMA GradNorm approximation"
        ),

        "shared_layer": SHARED_LAYER_NAME,

        "window_batches": WINDOW_BATCHES,

        "task_weight_learning_rate": TASK_WEIGHT_LEARNING_RATE,

        "gradnorm_alpha": GRADNORM_ALPHA,

        "loss_ema_beta": LOSS_EMA_BETA,

        "task_weight_bounds": [
            TASK_WEIGHT_MIN,
            TASK_WEIGHT_MAX,
        ],

        "task_weight_sum": TASK_WEIGHT_SUM,

        "initial_loss_reference": (
            "First completed 25-batch window "
            "(or first partial window if loader is shorter)"
        ),

        "window_gradient_estimator": (
            "Sample-weighted mean of per-batch unweighted "
            "shared-layer gradient norms; not the norm of "
            "a single accumulated window gradient"
        ),

        "model_selection": (
            "Highest validation AUROC, then validation average "
            "precision, then lowest validation classification loss"
        ),

        "baseline_checkpoint_sha256": EXPECTED_BASELINE_SHA256,

        "device": "CPU",

        "test_data_used": False,
        "test_evaluation_performed": False,

        "original_dataset_modified": False,
        "frozen_split_modified": False,
        "frozen_baseline_modified": False,
    }


def prepare_run_root() -> None:

    expected = study_config()

    config_path = (
        RUN_ROOT / "study_config.json"
    )

    if RUN_ROOT.exists():

        if not RUN_ROOT.is_dir():
            raise NotADirectoryError(RUN_ROOT)

        if not config_path.is_file():

            raise FileExistsError(
                "Retry output root exists without matching study_config.json. "
                "Refusing to reuse or overwrite it:\n"
                + str(RUN_ROOT)
            )

        with config_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            existing = json.load(file)

        if existing != expected:

            raise RuntimeError(
                "Existing study_config.json does not match this script. "
                "Use a new versioned output root; nothing was overwritten."
            )

    else:

        RUN_ROOT.mkdir(
            parents=True,
            exist_ok=False,
        )

        save_json(
            config_path,
            expected,
        )


def load_completed_run_summaries() -> list[dict]:

    summaries = []

    summary_paths = sorted(
        RUN_ROOT.glob(
            "windowed_gradnorm_seed_*/run_summary.json"
        )
    )

    for summary_path in summary_paths:

        with summary_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            summary = json.load(file)

        if summary.get("status") == "COMPLETED":

            summaries.append(summary)

    return sorted(
        summaries,
        key=lambda item: int(item["seed"]),
    )


# ============================================================
# SINGLE-SEED EXPERIMENT
# ============================================================

def run_seed(
    seed: int,
    train_dataset,
    valid_dataset,
) -> dict:

    run_name = f"windowed_gradnorm_seed_{seed}"

    run_dir = RUN_ROOT / run_name

    if run_dir.exists():

        raise FileExistsError(
            "Run directory already exists; refusing to overwrite "
            "or resume it:\n"
            + str(run_dir)
        )

    run_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    print("\n" + "=" * 76)
    print("STARTING", run_name)
    print("=" * 76)

    set_seed(seed)

    # Reset augmentation counters for this seed.
    train_dataset.augmentation_attempts = 0
    train_dataset.augmentation_rejections = 0
    train_dataset.augmentation_fallbacks = 0

    # Exact multi-task architecture and frozen baseline initialization.
    model = MobileNetV3SmallMultiTask384()

    if model.checkpoint_sha256 != EXPECTED_BASELINE_SHA256:

        raise RuntimeError(
            "Frozen baseline checkpoint provenance mismatch."
        )

    shared_module = model.encoder.features[12]

    shared_parameters = [
        parameter
        for parameter in shared_module.parameters()
        if parameter.requires_grad
    ]

    if not shared_parameters:

        raise RuntimeError(
            f"No trainable parameters in {SHARED_LAYER_NAME}."
        )

    train_loader = make_loader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=seed + 1000,
    )

    valid_loader = make_loader(
        valid_dataset,
        batch_size=VALIDATION_BATCH_SIZE,
        shuffle=False,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    controller = WindowedGradNormController()

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    run_config = {
        "run_name": run_name,
        "protocol_id": PROTOCOL_ID,
        "seed": seed,

        "model_type": "windowed_gradnorm_multitask",

        "input_resolution": INPUT_SIZE,
        "localization_resolution": MASK_SIZE,

        "batch_size": BATCH_SIZE,
        "validation_batch_size": VALIDATION_BATCH_SIZE,

        "maximum_epochs": MAX_EPOCHS,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,

        "model_optimizer": "AdamW",
        "model_learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "gradient_clip": GRADIENT_CLIP,

        "classification_positive_weight": CLASSIFICATION_POS_WEIGHT,

        "segmentation_positive_sample_weight": (
            SEGMENTATION_POSITIVE_WEIGHT
        ),

        "segmentation_negative_sample_weight": (
            SEGMENTATION_NEGATIVE_WEIGHT
        ),

        "segmentation_loss": "0.5 BCE + 0.5 soft Dice",

        "shared_layer": SHARED_LAYER_NAME,

        "window_batches": WINDOW_BATCHES,

        "task_weight_optimizer": "Adam",
        "task_weight_learning_rate": TASK_WEIGHT_LEARNING_RATE,

        "gradnorm_alpha": GRADNORM_ALPHA,
        "loss_ema_beta": LOSS_EMA_BETA,

        "task_weight_bounds": [
            TASK_WEIGHT_MIN,
            TASK_WEIGHT_MAX,
        ],

        "task_weight_sum": TASK_WEIGHT_SUM,

        "initial_task_weights": {
            "classification": 1.0,
            "segmentation": 1.0,
        },

        "train_samples": len(train_dataset),
        "validation_samples": len(valid_dataset),

        "augmentation": (
            "Dataset V2 synchronized rotation +/-5 degrees, "
            "scale 0.95-1.05, translation +/-3%; "
            "positive-mask-safe retry, max 8 attempts"
        ),

        "encoder_initialization": (
            "Exact frozen MobileNetV3-Small baseline checkpoint"
        ),

        "encoder_checkpoint_sha256": EXPECTED_BASELINE_SHA256,

        "trainable_parameters": trainable_parameters,

        "model_selection": (
            "Validation AUROC, then AP, "
            "then lowest validation classification loss"
        ),

        "test_data_used": False,
    }

    save_json(
        run_dir / "run_config.json",
        run_config,
    )

    history = []
    all_window_history = []

    best_auc = -float("inf")
    best_ap = -float("inf")
    best_loss = float("inf")

    best_epoch = 0

    best_state = None
    best_validation = None
    best_task_weights = None

    epochs_without_improvement = 0

    run_start = time.perf_counter()

    global_batch = 0

    for epoch in range(
        1,
        MAX_EPOCHS + 1,
    ):

        epoch_start = time.perf_counter()

        augmentation_before = (
            train_dataset.augmentation_attempts,
            train_dataset.augmentation_rejections,
            train_dataset.augmentation_fallbacks,
        )

        (
            train_metrics,
            window_rows,
            global_batch,
        ) = train_windowed_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            controller=controller,
            shared_parameters=shared_parameters,
            epoch=epoch,
            global_batch_start=global_batch,
        )

        all_window_history.extend(
            window_rows
        )

        augmentation_after = (
            train_dataset.augmentation_attempts,
            train_dataset.augmentation_rejections,
            train_dataset.augmentation_fallbacks,
        )

        augmentation_epoch = {
            "augmentation_attempts": (
                augmentation_after[0] - augmentation_before[0]
            ),

            "augmentation_rejections": (
                augmentation_after[1] - augmentation_before[1]
            ),

            "augmentation_fallbacks": (
                augmentation_after[2] - augmentation_before[2]
            ),
        }

        validation = validate(
            model,
            valid_loader,
        )

        cls = validation["classification"]
        seg = validation["segmentation"]

        auc = cls["auroc"]
        ap = cls["average_precision"]
        val_loss = cls["classification_loss"]

        # Predeclared validation-only selection:
        # 1. AUROC
        # 2. Average precision
        # 3. Classification loss

        improved = (
            auc > best_auc + 1e-7

            or (
                abs(auc - best_auc) <= 1e-7
                and ap > best_ap + 1e-7
            )

            or (
                abs(auc - best_auc) <= 1e-7
                and abs(ap - best_ap) <= 1e-7
                and val_loss < best_loss - 1e-7
            )
        )

        if improved:

            best_auc = auc
            best_ap = ap
            best_loss = val_loss

            best_epoch = epoch

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            best_validation = validation
            best_task_weights = controller.weights()

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        current_weights = controller.weights()

        history_row = {
            "epoch": epoch,

            **train_metrics,

            "validation_classification_loss": val_loss,

            "validation_auroc": auc,

            "validation_average_precision": ap,

            "validation_accuracy_at_0_5": (
                cls["accuracy_at_0_5"]
            ),

            "validation_balanced_accuracy_at_0_5": (
                cls["balanced_accuracy_at_0_5"]
            ),

            "validation_sensitivity_at_0_5": (
                cls["sensitivity_at_0_5"]
            ),

            "validation_specificity_at_0_5": (
                cls["specificity_at_0_5"]
            ),

            "validation_f1_at_0_5": (
                cls["f1_at_0_5"]
            ),

            "validation_segmentation_loss": (
                seg["segmentation_loss"]
            ),

            "validation_positive_mean_dice": (
                seg["mean_dice_positive_images"]
            ),

            "validation_positive_mean_iou": (
                seg["mean_iou_positive_images"]
            ),

            "validation_negative_foreground_fraction": (
                seg["mean_negative_predicted_foreground_fraction"]
            ),

            "classification_task_weight_after_epoch": (
                current_weights[0]
            ),

            "segmentation_task_weight_after_epoch": (
                current_weights[1]
            ),

            "gradnorm_updates_this_epoch": (
                len(window_rows)
            ),

            "gradnorm_updates_cumulative": (
                controller.update_count
            ),

            **augmentation_epoch,

            "is_best_checkpoint": bool(improved),

            "epoch_seconds": round(
                time.perf_counter() - epoch_start,
                3,
            ),
        }

        finite_values(
            [
                value
                for value in history_row.values()
                if isinstance(
                    value,
                    (int, float, np.number),
                )
            ],
            "history row",
        )

        history.append(history_row)

        # Persist diagnostics after every completed epoch.
        save_csv(
            run_dir / "training_history.csv",
            list(history[0].keys()),
            history,
        )

        if all_window_history:

            save_csv(
                run_dir / "gradnorm_window_history.csv",
                list(all_window_history[0].keys()),
                all_window_history,
            )

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} "
            f"| train_loss={train_metrics['train_total_loss']:.4f} "
            f"| val_AUROC={auc:.4f} "
            f"| val_AP={ap:.4f} "
            f"| Dice={seg['mean_dice_positive_images']:.4f} "
            f"| w_cls={current_weights[0]:.4f} "
            f"| w_seg={current_weights[1]:.4f} "
            f"| aug_rejected={augmentation_epoch['augmentation_rejections']} "
            f"| fallbacks={augmentation_epoch['augmentation_fallbacks']} "
            f"| {'BEST' if improved else 'no improvement'}"
        )

        if (
            epochs_without_improvement
            >= EARLY_STOPPING_PATIENCE
        ):

            print(
                f"Early stopping after epoch {epoch}; "
                f"best epoch={best_epoch}."
            )

            break

    if (
        best_state is None
        or best_validation is None
        or best_task_weights is None
    ):

        raise RuntimeError(
            f"No validation-selected checkpoint for {run_name}."
        )

    # Restore the validation-selected model.
    model.load_state_dict(
        best_state,
        strict=True,
    )

    checkpoint_path = (
        run_dir / "best_checkpoint.pt"
    )

    save_checkpoint(
        checkpoint_path,
        model,
        best_epoch,
        seed,
        best_validation["classification"],
        best_task_weights,
        controller,
    )

    save_csv(
        run_dir / "validation_predictions.csv",

        [
            "image_id",
            "label",
            "probability",
            "predicted_at_0_5",
        ],

        best_validation["prediction_rows"],
    )

    weights_array = [
        row["classification_weight_after_update"]
        for row in all_window_history
    ]

    seg_weights_array = [
        row["segmentation_weight_after_update"]
        for row in all_window_history
    ]

    summary = {
        "run_name": run_name,

        "protocol_id": PROTOCOL_ID,

        "model_type": "windowed_gradnorm_multitask",

        "seed": seed,

        "status": "COMPLETED",

        "best_epoch": int(best_epoch),

        "epochs_completed": int(len(history)),

        "early_stopping_used": bool(
            len(history) < MAX_EPOCHS
        ),

        "training_seconds": round(
            time.perf_counter() - run_start,
            3,
        ),

        "trainable_parameters": int(
            trainable_parameters
        ),

        "checkpoint_path": str(
            checkpoint_path
        ),

        "checkpoint_sha256": sha256_file(
            checkpoint_path
        ),

        "checkpoint_source_sha256": EXPECTED_BASELINE_SHA256,

        "best_validation_classification": (
            best_validation["classification"]
        ),

        "best_validation_segmentation": (
            best_validation["segmentation"]
        ),

        "best_task_weights": {
            "classification": float(best_task_weights[0]),
            "segmentation": float(best_task_weights[1]),
        },

        "final_task_weights": {
            "classification": float(controller.weights()[0]),
            "segmentation": float(controller.weights()[1]),
        },

        "task_weight_update_count": int(
            controller.update_count
        ),

        "classification_weight_update_range": (
            [
                float(min(weights_array)),
                float(max(weights_array)),
            ]
            if weights_array else None
        ),

        "segmentation_weight_update_range": (
            [
                float(min(seg_weights_array)),
                float(max(seg_weights_array)),
            ]
            if seg_weights_array else None
        ),

        "window_batches": WINDOW_BATCHES,

        "window_gradient_estimator": (
            "Sample-weighted mean of per-batch unweighted shared-layer norms"
        ),

        "initial_loss_reference": (
            "First completed window"
        ),

        "augmentation_totals": {
            "attempts": int(
                train_dataset.augmentation_attempts
            ),

            "rejections": int(
                train_dataset.augmentation_rejections
            ),

            "fallbacks": int(
                train_dataset.augmentation_fallbacks
            ),
        },

        "classification_threshold": CLASSIFICATION_THRESHOLD,

        "segmentation_threshold": SEGMENTATION_THRESHOLD,

        "test_data_used": False,

        "test_evaluation_performed": False,
    }

    save_json(
        run_dir / "run_summary.json",
        summary,
    )

    print("\nCompleted:", run_name)

    print("Best epoch:", best_epoch)

    print("Validation AUROC:", round(best_auc, 6))

    print("Validation AP:", round(best_ap, 6))

    print("Best task weights:", best_task_weights)

    print("Task-weight updates:", controller.update_count)

    print("Run directory:", run_dir)

    del model
    del optimizer
    del controller
    del train_loader
    del valid_loader

    return summary


# ============================================================
# STUDY INDEX AND SUMMARY
# ============================================================

def write_completed_index_and_summary(
    requested_seeds: list[int],
) -> tuple[Path, Path]:

    summaries = load_completed_run_summaries()

    if not summaries:

        raise RuntimeError(
            "No completed run summaries found."
        )

    completed_seeds = [
        int(item["seed"])
        for item in summaries
    ]

    seed_suffix = "_".join(
        str(seed)
        for seed in completed_seeds
    )

    index_path = (
        RUN_ROOT
        / f"study_results_index_seeds_{seed_suffix}.csv"
    )

    summary_path = (
        RUN_ROOT
        / f"study_summary_seeds_{seed_suffix}.json"
    )

    if index_path.exists() or summary_path.exists():

        raise FileExistsError(
            "Aggregate index/summary for these completed seeds "
            "already exists. No existing file will be overwritten."
        )

    rows = []

    for item in summaries:

        cls = item["best_validation_classification"]
        seg = item["best_validation_segmentation"]

        rows.append({
            "run_name": item["run_name"],

            "seed": int(item["seed"]),

            "best_epoch": int(item["best_epoch"]),

            "epochs_completed": int(item["epochs_completed"]),

            "training_seconds": float(item["training_seconds"]),

            "validation_auroc": float(cls["auroc"]),

            "validation_average_precision": float(
                cls["average_precision"]
            ),

            "validation_classification_loss": float(
                cls["classification_loss"]
            ),

            "validation_accuracy_at_0_5": float(
                cls["accuracy_at_0_5"]
            ),

            "validation_balanced_accuracy_at_0_5": float(
                cls["balanced_accuracy_at_0_5"]
            ),

            "validation_sensitivity_at_0_5": float(
                cls["sensitivity_at_0_5"]
            ),

            "validation_specificity_at_0_5": float(
                cls["specificity_at_0_5"]
            ),

            "validation_f1_at_0_5": float(
                cls["f1_at_0_5"]
            ),

            "validation_positive_mean_dice": float(
                seg["mean_dice_positive_images"]
            ),

            "validation_positive_mean_iou": float(
                seg["mean_iou_positive_images"]
            ),

            "validation_negative_foreground_fraction": float(
                seg["mean_negative_predicted_foreground_fraction"]
            ),

            "best_classification_task_weight": float(
                item["best_task_weights"]["classification"]
            ),

            "best_segmentation_task_weight": float(
                item["best_task_weights"]["segmentation"]
            ),

            "task_weight_update_count": int(
                item["task_weight_update_count"]
            ),

            "augmentation_rejections": int(
                item["augmentation_totals"]["rejections"]
            ),

            "augmentation_fallbacks": int(
                item["augmentation_totals"]["fallbacks"]
            ),
        })

    fields = list(
        rows[0].keys()
    )

    save_csv(
        index_path,
        fields,
        rows,
    )

    complete = all(
        seed in completed_seeds
        for seed in PLANNED_SEEDS
    )

    study_summary = {
        "study": "FracAtlas Fracture-Evidence Windowed GradNorm",

        "protocol_id": PROTOCOL_ID,

        "status": (
            "COMPLETED"
            if complete
            else "PARTIAL"
        ),

        "planned_seeds": PLANNED_SEEDS,

        "completed_seeds": completed_seeds,

        "requested_seeds_in_this_execution": requested_seeds,

        "completed_runs": len(summaries),

        "model": (
            "MobileNetV3-Small multi-task classifier/localizer"
        ),

        "gradnorm_variant": (
            "Window-averaged bounded EMA GradNorm approximation"
        ),

        "shared_layer": SHARED_LAYER_NAME,

        "window_batches": WINDOW_BATCHES,

        "gradnorm_alpha": GRADNORM_ALPHA,

        "loss_ema_beta": LOSS_EMA_BETA,

        "task_weight_learning_rate": TASK_WEIGHT_LEARNING_RATE,

        "task_weight_bounds": [
            TASK_WEIGHT_MIN,
            TASK_WEIGHT_MAX,
        ],

        "task_weight_sum": TASK_WEIGHT_SUM,

        "model_selection_policy": (
            "Validation AUROC, then AP, "
            "then lowest validation classification loss"
        ),

        "test_data_used": False,

        "test_evaluation_performed": False,

        "frozen_baseline_modified": False,

        "original_dataset_modified": False,

        "frozen_split_modified": False,

        "results_index": str(index_path),
    }

    save_json(
        summary_path,
        study_summary,
    )

    return (
        index_path,
        summary_path,
    )


# ============================================================
# COMMAND-LINE ARGUMENTS
# ============================================================

def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=(
            "Train FracAtlas windowed bounded EMA GradNorm "
            "on the frozen V1 train/validation splits."
        )
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 123, 2026],
        help=(
            "Planned seeds. Run seed 42 first; "
            "run 123 and 2026 after reviewing seed 42."
        ),
    )

    return parser.parse_args()


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    args = parse_args()

    requested_seeds = args.seeds

    if not requested_seeds:

        raise ValueError(
            "At least one seed must be supplied."
        )

    if len(set(requested_seeds)) != len(requested_seeds):

        raise ValueError(
            "Duplicate seeds were supplied."
        )

    if any(
        seed not in PLANNED_SEEDS
        for seed in requested_seeds
    ):

        raise ValueError(
            f"Seeds must be selected from {PLANNED_SEEDS}."
        )

    if torch.cuda.is_available():

        raise RuntimeError(
            "This experiment is configured for CPU-only execution."
        )

    torch.set_num_threads(
        CPU_THREADS
    )

    print("=" * 76)

    print(
        "FRACATLAS FRACTURE-EVIDENCE STUDY "
        "— WINDOWED BOUNDED EMA GRADNORM V1"
    )

    print("=" * 76)

    print("Protocol:", PROTOCOL_ID)

    print("Device: CPU")

    print("PyTorch:", torch.__version__)

    print("Threads:", torch.get_num_threads())

    print("Requested seeds:", requested_seeds)

    print("Batch size:", BATCH_SIZE)

    print("Validation batch size:", VALIDATION_BATCH_SIZE)

    print(
        "Epochs / patience:",
        MAX_EPOCHS,
        "/",
        EARLY_STOPPING_PATIENCE,
    )

    print(
        "Window size:",
        WINDOW_BATCHES,
        "batches",
    )

    print(
        "Task-weight LR:",
        TASK_WEIGHT_LEARNING_RATE,
    )

    print(
        "GradNorm alpha:",
        GRADNORM_ALPHA,
    )

    print(
        "Loss EMA beta:",
        LOSS_EMA_BETA,
    )

    print(
        "Task-weight bounds:",
        (TASK_WEIGHT_MIN, TASK_WEIGHT_MAX),
    )

    print(
        "Shared layer:",
        SHARED_LAYER_NAME,
    )

    print(
        "Output root:",
        RUN_ROOT,
    )

    # Create or verify this versioned output root.
    prepare_run_root()

    # Validate all requested run directories before loading data.
    for seed in requested_seeds:

        run_dir = (
            RUN_ROOT
            / f"windowed_gradnorm_seed_{seed}"
        )

        if run_dir.exists():

            raise FileExistsError(
                "This seed already has an output directory. "
                "Refusing to overwrite:\n"
                + str(run_dir)
            )

    print("\nLoss configuration:")

    print(
        "Classification positive weight:",
        CLASSIFICATION_POS_WEIGHT,
    )

    print(
        "Segmentation positive image weight:",
        SEGMENTATION_POSITIVE_WEIGHT,
    )

    print(
        "Segmentation negative image weight:",
        SEGMENTATION_NEGATIVE_WEIGHT,
    )

    print(
        "\nLoading development datasets "
        "(train + validation only)..."
    )

    train_dataset = FracAtlasMultiTaskDataset(
        split="train",
        augment=True,
    )

    valid_dataset = FracAtlasMultiTaskDataset(
        split="valid",
        augment=False,
    )

    completed_this_execution = []

    for seed in requested_seeds:

        summary = run_seed(
            seed,
            train_dataset,
            valid_dataset,
        )

        completed_this_execution.append(
            summary
        )

    index_path, summary_path = (
        write_completed_index_and_summary(
            requested_seeds
        )
    )

    print("\n" + "=" * 76)

    print(
        "WINDOWED BOUNDED EMA GRADNORM EXECUTION FINISHED"
    )

    print("=" * 76)

    print(
        "Runs completed in this execution:",
        len(completed_this_execution),
    )

    print(
        "Results index:",
        index_path,
    )

    print(
        "Study summary:",
        summary_path,
    )

    print("\nTest data used: NO")

    print("Test evaluation performed: NO")

    print("Frozen split modified: NO")

    print("Original dataset modified: NO")

    print("Frozen baseline modified: NO")


if __name__ == "__main__":
    main()