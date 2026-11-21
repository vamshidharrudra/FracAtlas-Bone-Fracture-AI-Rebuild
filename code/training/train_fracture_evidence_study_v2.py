
from __future__ import annotations

import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from torch.utils.data import DataLoader


# ============================================================
# PROJECT IMPORTS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "code"))

from data.fracatlas_multitask_dataset_v2 import (
    FracAtlasMultiTaskDataset,
)

from models.multitask_architecture_v1 import (
    MobileNetV3SmallClassifier384,
    MobileNetV3SmallMultiTask384,
)


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

RUN_ROOT = (
    ROOT
    / "results"
    / "experiments"
    / "fracture_evidence_study_v2"
)

SEEDS = [42, 123, 2026]

MODEL_TYPES = [
    "control",
    "multitask",
]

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

# Class-balanced segmentation contributions.
SEGMENTATION_POSITIVE_WEIGHT = 0.5 / POSITIVE_PRIOR
SEGMENTATION_NEGATIVE_WEIGHT = 0.5 / NEGATIVE_PRIOR

SEGMENTATION_BCE_WEIGHT = 0.5
SEGMENTATION_DICE_WEIGHT = 0.5
SEGMENTATION_TASK_WEIGHT = 0.5

CLASSIFICATION_THRESHOLD = 0.5
SEGMENTATION_THRESHOLD = 0.5

EXPECTED_BASELINE_SHA256 = (
    "ecb711054d471b27c31bf0119c0cdecd6324f48280c007"
    "f8e3140906839f86c5"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        raise RuntimeError(
            "This study is configured for CPU-only execution."
        )


def make_loader(
    dataset,
    batch_size: int,
    shuffle: bool,
    seed: int | None = None,
):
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
# LOSS FUNCTIONS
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
    Per-image binary cross-entropy and soft Dice loss.

    Positive and negative image-level contributions are
    balanced using the fixed training class frequencies.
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
        bce_map.flatten(start_dim=1).mean(dim=1)
    )

    probabilities = torch.sigmoid(logits).flatten(start_dim=1)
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
# CLASSIFICATION METRICS
# ============================================================

def classification_metrics(
    labels,
    probabilities,
):
    labels = np.asarray(
        labels,
        dtype=np.int64,
    )

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if len(labels) == 0:
        raise ValueError("Cannot calculate metrics on empty labels.")

    if len(np.unique(labels)) != 2:
        raise ValueError(
            "Validation metrics require both classes."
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
        if (tn + fp) else 0.0
    )

    return {
        "n": int(len(labels)),
        "positive_count": int(labels.sum()),
        "negative_count": int(len(labels) - labels.sum()),
        "auroc": float(
            roc_auc_score(labels, probabilities)
        ),
        "average_precision": float(
            average_precision_score(labels, probabilities)
        ),
        "accuracy_at_0_5": float(
            np.mean(predictions == labels)
        ),
        "balanced_accuracy_at_0_5": float(
            balanced_accuracy_score(labels, predictions)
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
        "specificity_at_0_5": float(specificity),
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
):
    """
    Report positive-image Dice and IoU separately from
    false foreground prediction on negative images.
    """

    positive_dice = []
    positive_iou = []

    total_tp = 0
    total_fp = 0
    total_fn = 0

    negative_foreground_fractions = []

    for record in prediction_records:
        prediction = record["prediction"].astype(bool)
        target = record["target"].astype(bool)
        label = record["label"]

        intersection = int(
            np.logical_and(
                prediction,
                target,
            ).sum()
        )

        predicted_pixels = int(prediction.sum())
        target_pixels = int(target.sum())

        false_positive = predicted_pixels - intersection
        false_negative = target_pixels - intersection

        if label == 1:
            dice = (
                2.0 * intersection + 1e-8
            ) / (
                predicted_pixels + target_pixels + 1e-8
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
        if (total_tp + total_fp) else 0.0
    )

    pixel_recall = (
        total_tp / (total_tp + total_fn)
        if (total_tp + total_fn) else 0.0
    )

    pixel_f1 = (
        2.0 * pixel_precision * pixel_recall
        / (pixel_precision + pixel_recall)
        if (pixel_precision + pixel_recall) else 0.0
    )

    return {
        "positive_images_evaluated": len(positive_dice),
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
        "pixel_f1_positive_images": float(pixel_f1),
        "negative_images_evaluated": len(
            negative_foreground_fractions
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
# VALIDATION
# ============================================================

def validate(
    model,
    loader,
    model_type: str,
):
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
                float(cls_loss) * batch_count
            )

            total_samples += batch_count

            labels_np = labels.numpy().astype(np.int64)
            probabilities_np = probabilities.numpy()

            labels_all.extend(labels_np.tolist())
            probabilities_all.extend(
                probabilities_np.tolist()
            )

            for index, image_id in enumerate(batch["image_id"]):
                prediction_rows.append({
                    "image_id": image_id,
                    "label": int(labels_np[index]),
                    "probability": float(
                        probabilities_np[index]
                    ),
                    "predicted_at_0_5": int(
                        probabilities_np[index] >= 0.5
                    ),
                })

            if model_type == "multitask":
                seg_logits = output["localization_logits"]

                seg_loss = segmentation_loss(
                    seg_logits,
                    masks,
                    labels,
                )

                segmentation_loss_total += (
                    float(seg_loss) * batch_count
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
                        "label": int(labels_np[index]),
                        "prediction": predicted_masks[index],
                        "target": targets[index],
                    })

    if total_samples == 0:
        raise RuntimeError("Validation loader returned no samples.")

    cls_metrics = classification_metrics(
        labels_all,
        probabilities_all,
    )

    cls_metrics["classification_loss"] = (
        classification_loss_total / total_samples
    )

    seg_metrics = None

    if model_type == "multitask":
        seg_metrics = segmentation_metrics(
            segmentation_records
        )

        seg_metrics["segmentation_loss"] = (
            segmentation_loss_total / total_samples
        )

    return {
        "classification": cls_metrics,
        "segmentation": seg_metrics,
        "prediction_rows": prediction_rows,
    }


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    model_type: str,
):
    model.train()

    total_loss_sum = 0.0
    classification_loss_sum = 0.0
    segmentation_loss_sum = 0.0

    total_samples = 0

    for batch in loader:
        images = batch["image"]
        labels = batch["label"]
        masks = batch["mask"]

        optimizer.zero_grad(set_to_none=True)

        output = model(images)

        cls_loss = classification_loss(
            output["classification_logits"],
            labels,
        )

        if model_type == "multitask":
            seg_loss = segmentation_loss(
                output["localization_logits"],
                masks,
                labels,
            )

            total_loss = (
                cls_loss
                + SEGMENTATION_TASK_WEIGHT * seg_loss
            )

            segmentation_loss_sum += (
                float(seg_loss.detach()) * len(labels)
            )

        else:
            total_loss = cls_loss

        if not torch.isfinite(total_loss):
            raise RuntimeError(
                "Non-finite training loss detected."
            )

        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=GRADIENT_CLIP,
        )

        optimizer.step()

        batch_count = len(labels)

        total_loss_sum += (
            float(total_loss.detach()) * batch_count
        )

        classification_loss_sum += (
            float(cls_loss.detach()) * batch_count
        )

        total_samples += batch_count

    if total_samples == 0:
        raise RuntimeError("Training loader returned no samples.")

    return {
        "train_total_loss": (
            total_loss_sum / total_samples
        ),
        "train_classification_loss": (
            classification_loss_sum / total_samples
        ),
        "train_segmentation_loss": (
            segmentation_loss_sum / total_samples
            if model_type == "multitask"
            else None
        ),
    }


# ============================================================
# FILE HELPERS
# ============================================================

def save_csv(
    path: Path,
    fields: list[str],
    rows: list[dict],
):
    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(rows)


def save_checkpoint(
    path: Path,
    model,
    epoch: int,
    seed: int,
    model_type: str,
    validation_metrics: dict,
):
    """
    Store only tensors and primitive metadata.
    The checkpoint can be safely loaded with weights_only=True.
    """

    checkpoint = {
        "model_state_dict": {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        },
        "epoch": int(epoch),
        "seed": int(seed),
        "model_type": str(model_type),
        "best_validation_metrics": validation_metrics,
        "input_resolution": int(INPUT_SIZE),
        "mask_resolution": int(MASK_SIZE),
        "checkpoint_source_sha256": EXPECTED_BASELINE_SHA256,
    }

    torch.save(checkpoint, path)


def save_json(path: Path, content: dict):
    with path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(content, file, indent=4)


# ============================================================
# EXPERIMENT RUN
# ============================================================

def run_experiment(
    model_type: str,
    seed: int,
    train_dataset,
    valid_dataset,
):
    run_name = f"{model_type}_seed_{seed}"
    run_dir = RUN_ROOT / run_name

    if run_dir.exists():
        raise FileExistsError(
            f"Run directory already exists; refusing to overwrite:\n"
            f"{run_dir}"
        )

    run_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    print("\n" + "=" * 76)
    print(f"STARTING {run_name}")
    print("=" * 76)

    set_seed(seed)

    # Reset augmentation counters for this experiment.
    train_dataset.augmentation_attempts = 0
    train_dataset.augmentation_rejections = 0
    train_dataset.augmentation_fallbacks = 0

    # Same baseline checkpoint initializes both model arms.
    if model_type == "control":
        model = MobileNetV3SmallClassifier384()

    elif model_type == "multitask":
        model = MobileNetV3SmallMultiTask384()

    else:
        raise ValueError(f"Unknown model type: {model_type}")

    if model.checkpoint_sha256 != EXPECTED_BASELINE_SHA256:
        raise RuntimeError(
            "Frozen checkpoint provenance mismatch."
        )

    # Each paired run uses the same seed-derived sample order.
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

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    config = {
        "run_name": run_name,
        "model_type": model_type,
        "seed": seed,
        "input_resolution": INPUT_SIZE,
        "localization_resolution": MASK_SIZE,
        "batch_size": BATCH_SIZE,
        "validation_batch_size": VALIDATION_BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "gradient_clip": GRADIENT_CLIP,
        "classification_positive_weight": (
            CLASSIFICATION_POS_WEIGHT
        ),
        "segmentation_positive_sample_weight": (
            SEGMENTATION_POSITIVE_WEIGHT
        ),
        "segmentation_negative_sample_weight": (
            SEGMENTATION_NEGATIVE_WEIGHT
        ),
        "segmentation_loss": "0.5 BCE + 0.5 soft Dice",
        "segmentation_task_weight": SEGMENTATION_TASK_WEIGHT,
        "classification_threshold": CLASSIFICATION_THRESHOLD,
        "segmentation_threshold": SEGMENTATION_THRESHOLD,
        "train_samples": len(train_dataset),
        "validation_samples": len(valid_dataset),
        "augmentation": (
            "Synchronized rotation +/-5 degrees, "
            "scale 0.95-1.05, translation +/-3%; "
            "positive-mask-safe retry, max 8 attempts"
        ),
        "augmentation_fallback": (
            "Original aligned image/mask pair"
        ),
        "encoder_initialization": (
            "Exact frozen baseline checkpoint"
        ),
        "encoder_checkpoint_sha256": EXPECTED_BASELINE_SHA256,
        "trainable_parameters": trainable_parameters,
        "model_selection": (
            "Highest validation AUROC, then AP, then "
            "lowest validation classification loss"
        ),
    }

    save_json(
        run_dir / "run_config.json",
        config,
    )

    history = []

    best_auc = -float("inf")
    best_ap = -float("inf")
    best_loss = float("inf")

    best_epoch = 0
    best_state = None
    best_validation = None

    epochs_without_improvement = 0

    run_start = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.perf_counter()

        # Record counters before this epoch.
        augmentation_before = (
            train_dataset.augmentation_attempts,
            train_dataset.augmentation_rejections,
            train_dataset.augmentation_fallbacks,
        )

        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            model_type,
        )

        # Record counters after this epoch.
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
            model_type,
        )

        cls = validation["classification"]

        auc = cls["auroc"]
        ap = cls["average_precision"]
        val_loss = cls["classification_loss"]

        # Predeclared lexicographic selection.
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
            epochs_without_improvement = 0

        else:
            epochs_without_improvement += 1

        seg = validation["segmentation"]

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
            "validation_segmentation_loss": (
                seg["segmentation_loss"] if seg else None
            ),
            "validation_positive_mean_dice": (
                seg["mean_dice_positive_images"] if seg else None
            ),
            "validation_positive_mean_iou": (
                seg["mean_iou_positive_images"] if seg else None
            ),
            "validation_negative_foreground_fraction": (
                seg["mean_negative_predicted_foreground_fraction"]
                if seg else None
            ),
            **augmentation_epoch,
            "is_best_checkpoint": improved,
            "epoch_seconds": round(
                time.perf_counter() - epoch_start,
                3,
            ),
        }

        history.append(history_row)

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"train_loss={train_metrics['train_total_loss']:.4f} | "
            f"val_AUROC={auc:.4f} | "
            f"val_AP={ap:.4f} | "
            f"aug_rejected={augmentation_epoch['augmentation_rejections']} | "
            f"fallbacks={augmentation_epoch['augmentation_fallbacks']} | "
            f"{'BEST' if improved else 'no improvement'}"
        )

        if seg is not None:
            print(
                f"  Localization: "
                f"Dice={seg['mean_dice_positive_images']:.4f} | "
                f"IoU={seg['mean_iou_positive_images']:.4f} | "
                f"Negative foreground="
                f"{seg['mean_negative_predicted_foreground_fraction']:.6f}"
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

    if best_state is None or best_validation is None:
        raise RuntimeError(
            f"No best checkpoint selected for {run_name}."
        )

    # Restore best validation-selected state.
    model.load_state_dict(
        best_state,
        strict=True,
    )

    checkpoint_path = run_dir / "best_checkpoint.pt"

    save_checkpoint(
        checkpoint_path,
        model,
        best_epoch,
        seed,
        model_type,
        best_validation["classification"],
    )

    save_csv(
        run_dir / "training_history.csv",
        list(history[0].keys()),
        history,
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

    summary = {
        "run_name": run_name,
        "model_type": model_type,
        "seed": seed,
        "status": "COMPLETED",
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "early_stopping_used": len(history) < MAX_EPOCHS,
        "training_seconds": round(
            time.perf_counter() - run_start,
            3,
        ),
        "trainable_parameters": trainable_parameters,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_source_sha256": EXPECTED_BASELINE_SHA256,
        "best_validation_classification": (
            best_validation["classification"]
        ),
        "best_validation_segmentation": (
            best_validation["segmentation"]
        ),
        "augmentation_totals": {
            "attempts": train_dataset.augmentation_attempts,
            "rejections": train_dataset.augmentation_rejections,
            "fallbacks": train_dataset.augmentation_fallbacks,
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
    print("Augmentation rejections:", (
        train_dataset.augmentation_rejections
    ))
    print("Augmentation fallbacks:", (
        train_dataset.augmentation_fallbacks
    ))
    print("Run directory:", run_dir)

    del model
    del optimizer
    del train_loader
    del valid_loader

    return summary


# ============================================================
# MAIN STUDY
# ============================================================

def main():
    print("=" * 76)
    print("FRACATLAS FRACTURE-EVIDENCE STUDY V2")
    print("=" * 76)

    # Never overwrite an interrupted or completed V2 study.
    if RUN_ROOT.exists():
        raise FileExistsError(
            "Study output directory already exists. "
            "No files will be overwritten:\n"
            f"{RUN_ROOT}"
        )

    torch.set_num_threads(CPU_THREADS)

    if torch.cuda.is_available():
        raise RuntimeError(
            "This study is configured for CPU-only execution."
        )

    print("\nDevice: CPU")
    print("Threads:", torch.get_num_threads())
    print("Batch size:", BATCH_SIZE)
    print("Validation batch size:", VALIDATION_BATCH_SIZE)
    print("Maximum epochs:", MAX_EPOCHS)
    print("Early stopping patience:", EARLY_STOPPING_PATIENCE)
    print("Seeds:", SEEDS)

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
        "Segmentation task weight:",
        SEGMENTATION_TASK_WEIGHT,
    )

    print("\nLoading development datasets...")

    train_dataset = FracAtlasMultiTaskDataset(
        split="train",
        augment=True,
    )

    valid_dataset = FracAtlasMultiTaskDataset(
        split="valid",
        augment=False,
    )

    RUN_ROOT.mkdir(
        parents=True,
        exist_ok=False,
    )

    completed_runs = []

    for seed in SEEDS:
        print("\n" + "#" * 76)
        print(f"SEED {seed}: MATCHED EXPERIMENT PAIR")
        print("#" * 76)

        for model_type in MODEL_TYPES:
            summary = run_experiment(
                model_type=model_type,
                seed=seed,
                train_dataset=train_dataset,
                valid_dataset=valid_dataset,
            )

            completed_runs.append(summary)

    # --------------------------------------------------------
    # Study index
    # --------------------------------------------------------

    index_rows = []

    for summary in completed_runs:
        cls = summary["best_validation_classification"]
        seg = summary["best_validation_segmentation"]

        index_rows.append({
            "run_name": summary["run_name"],
            "model_type": summary["model_type"],
            "seed": summary["seed"],
            "best_epoch": summary["best_epoch"],
            "epochs_completed": summary["epochs_completed"],
            "training_seconds": summary["training_seconds"],
            "validation_auroc": cls["auroc"],
            "validation_average_precision": (
                cls["average_precision"]
            ),
            "validation_accuracy": cls["accuracy_at_0_5"],
            "validation_balanced_accuracy": (
                cls["balanced_accuracy_at_0_5"]
            ),
            "validation_sensitivity": (
                cls["sensitivity_at_0_5"]
            ),
            "validation_specificity": (
                cls["specificity_at_0_5"]
            ),
            "validation_f1": cls["f1_at_0_5"],
            "validation_dice": (
                seg["mean_dice_positive_images"]
                if seg else None
            ),
            "validation_iou": (
                seg["mean_iou_positive_images"]
                if seg else None
            ),
            "negative_foreground_fraction": (
                seg["mean_negative_predicted_foreground_fraction"]
                if seg else None
            ),
            "augmentation_rejections": (
                summary["augmentation_totals"]["rejections"]
            ),
            "augmentation_fallbacks": (
                summary["augmentation_totals"]["fallbacks"]
            ),
        })

    save_csv(
        RUN_ROOT / "study_results_index.csv",
        list(index_rows[0].keys()),
        index_rows,
    )

    study_summary = {
        "study": "FracAtlas Fracture-Evidence Study V2",
        "status": "COMPLETED",
        "matched_pairs": len(SEEDS),
        "seeds": SEEDS,
        "models_per_seed": MODEL_TYPES,
        "total_runs": len(completed_runs),
        "input_resolution": INPUT_SIZE,
        "localization_resolution": MASK_SIZE,
        "batch_size": BATCH_SIZE,
        "maximum_epochs": MAX_EPOCHS,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "classification_threshold": CLASSIFICATION_THRESHOLD,
        "segmentation_threshold": SEGMENTATION_THRESHOLD,
        "segmentation_loss": "0.5 BCE + 0.5 soft Dice",
        "segmentation_task_weight": SEGMENTATION_TASK_WEIGHT,
        "positive_mask_safe_augmentation": True,
        "augmentation_max_attempts": 8,
        "model_selection_policy": (
            "Validation AUROC, followed by AP, followed by "
            "lowest validation classification loss"
        ),
        "test_data_used": False,
        "test_evaluation_performed": False,
        "frozen_baseline_modified": False,
        "original_dataset_modified": False,
        "results_index": str(
            RUN_ROOT / "study_results_index.csv"
        ),
    }

    save_json(
        RUN_ROOT / "study_summary.json",
        study_summary,
    )

    print("\n" + "=" * 76)
    print("FRACTURE-EVIDENCE STUDY V2 COMPLETED")
    print("=" * 76)

    print("Matched pairs:", len(SEEDS))
    print("Completed experiments:", len(completed_runs))

    print(
        "\nResults index:",
        RUN_ROOT / "study_results_index.csv",
    )

    print(
        "Study summary:",
        RUN_ROOT / "study_summary.json",
    )

    print("\nTest data used: NO")
    print("Existing baseline modified: NO")
    print("Original dataset modified: NO")


if __name__ == "__main__":
    main()
