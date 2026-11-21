
from __future__ import annotations

import csv
import json
import random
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

import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from data.fracatlas_multitask_dataset import (
    FracAtlasMultiTaskDataset,
)

from models.multitask_architecture_v1 import (
    MobileNetV3SmallClassifier384,
    MobileNetV3SmallMultiTask384,
)


# ============================================================
# FROZEN EXPERIMENT CONFIGURATION
# ============================================================

RUN_ROOT = (
    ROOT
    / "results"
    / "experiments"
    / "fracture_evidence_study_v1"
)

SEEDS = [42, 123, 2026]

MODEL_TYPES = ["control", "multitask"]

BATCH_SIZE = 8
MAX_EPOCHS = 12
EARLY_STOPPING_PATIENCE = 4

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
GRADIENT_CLIP = 1.0

CPU_THREADS = 8

INPUT_SIZE = 384
MASK_SIZE = 96

POSITIVE_COUNT = 478
NEGATIVE_COUNT = 2252
TRAIN_COUNT = POSITIVE_COUNT + NEGATIVE_COUNT

POSITIVE_PRIOR = POSITIVE_COUNT / TRAIN_COUNT
NEGATIVE_PRIOR = NEGATIVE_COUNT / TRAIN_COUNT

CLASSIFICATION_POS_WEIGHT = NEGATIVE_COUNT / POSITIVE_COUNT

# Expected class-balanced segmentation contributions.
SEGMENTATION_POS_WEIGHT = 0.5 / POSITIVE_PRIOR
SEGMENTATION_NEG_WEIGHT = 0.5 / NEGATIVE_PRIOR

SEGMENTATION_LOSS_WEIGHT = 0.5
SEGMENTATION_BCE_WEIGHT = 0.5
SEGMENTATION_DICE_WEIGHT = 0.5

VALIDATION_BATCH_SIZE = 16

# Fixed during all matched runs.
CLASSIFICATION_THRESHOLD = 0.5
SEGMENTATION_THRESHOLD = 0.5


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        raise RuntimeError(
            "This protocol is configured for CPU-only execution."
        )


def create_loader(dataset, batch_size, shuffle, seed=None):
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
# LOSSES
# ============================================================

def classification_loss(logits, labels):
    pos_weight = torch.tensor(
        CLASSIFICATION_POS_WEIGHT,
        dtype=torch.float32,
    )

    return F.binary_cross_entropy_with_logits(
        logits,
        labels,
        pos_weight=pos_weight,
    )


def segmentation_loss(logits, masks, labels):
    """
    Computes per-image BCE + soft Dice.

    Positive and negative image contributions are balanced
    using the frozen training-set class frequencies.

    This avoids allowing the large number of empty negative
    masks to dominate the localization objective.
    """

    if logits.shape != masks.shape:
        raise ValueError(
            f"Segmentation shape mismatch: {logits.shape} vs {masks.shape}"
        )

    bce_map = F.binary_cross_entropy_with_logits(
        logits,
        masks,
        reduction="none",
    )

    bce_per_image = bce_map.flatten(start_dim=1).mean(dim=1)

    probabilities = torch.sigmoid(logits).flatten(start_dim=1)
    targets = masks.flatten(start_dim=1)

    intersection = (probabilities * targets).sum(dim=1)

    denominator = (
        probabilities.sum(dim=1)
        + targets.sum(dim=1)
    )

    dice = (
        2.0 * intersection + 1.0
    ) / (
        denominator + 1.0
    )

    dice_per_image = 1.0 - dice

    per_image_loss = (
        SEGMENTATION_BCE_WEIGHT * bce_per_image
        + SEGMENTATION_DICE_WEIGHT * dice_per_image
    )

    sample_weights = torch.where(
        labels >= 0.5,
        torch.full_like(
            labels,
            SEGMENTATION_POS_WEIGHT,
        ),
        torch.full_like(
            labels,
            SEGMENTATION_NEG_WEIGHT,
        ),
    )

    return (per_image_loss * sample_weights).mean()


# ============================================================
# METRICS
# ============================================================

def calculate_classification_metrics(labels, probabilities):
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)

    predictions = (
        probabilities >= CLASSIFICATION_THRESHOLD
    ).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    specificity = (
        tn / (tn + fp) if (tn + fp) else 0.0
    )

    return {
        "n": int(len(labels)),
        "positive_count": int(labels.sum()),
        "negative_count": int(len(labels) - labels.sum()),
        "auroc": float(roc_auc_score(labels, probabilities)),
        "average_precision": float(
            average_precision_score(labels, probabilities)
        ),
        "accuracy_at_0_5": float((predictions == labels).mean()),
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


def calculate_segmentation_metrics(
    prediction_records,
):
    positive_dice = []
    positive_iou = []

    total_tp = 0
    total_fp = 0
    total_fn = 0

    negative_foreground_fractions = []

    for record in prediction_records:
        prediction = record["prediction"]
        target = record["target"]
        label = record["label"]

        intersection = int(
            np.logical_and(prediction, target).sum()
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
                predicted_pixels + target_pixels
                - intersection + 1e-8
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

    precision = (
        total_tp / (total_tp + total_fp)
        if (total_tp + total_fp) else 0.0
    )

    recall = (
        total_tp / (total_tp + total_fn)
        if (total_tp + total_fn) else 0.0
    )

    pixel_f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) else 0.0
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
        "pixel_precision_positive_images": float(precision),
        "pixel_recall_positive_images": float(recall),
        "pixel_f1_positive_images": float(pixel_f1),
        "negative_images_evaluated": len(
            negative_foreground_fractions
        ),
        "mean_negative_predicted_foreground_fraction": (
            float(np.mean(negative_foreground_fractions))
            if negative_foreground_fractions else 0.0
        ),
    }


# ============================================================
# VALIDATION
# ============================================================

def validate(model, loader, model_type):
    model.eval()

    labels_all = []
    probabilities_all = []
    prediction_rows = []

    classification_loss_total = 0.0
    segmentation_loss_total = 0.0
    total_samples = 0

    segmentation_records = []

    with torch.inference_mode():
        for batch in loader:
            images = batch["image"]
            labels = batch["label"]
            masks = batch["mask"]

            output = model(images)

            logits = output["classification_logits"]

            cls_loss = classification_loss(logits, labels)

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

    classification_metrics = calculate_classification_metrics(
        labels_all,
        probabilities_all,
    )

    classification_metrics["classification_loss"] = (
        classification_loss_total / total_samples
    )

    segmentation_metrics = None

    if model_type == "multitask":
        segmentation_metrics = calculate_segmentation_metrics(
            segmentation_records
        )

        segmentation_metrics["segmentation_loss"] = (
            segmentation_loss_total / total_samples
        )

    return {
        "classification": classification_metrics,
        "segmentation": segmentation_metrics,
        "prediction_rows": prediction_rows,
    }


# ============================================================
# TRAINING
# ============================================================

def train_one_epoch(model, loader, optimizer, model_type):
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
                + SEGMENTATION_LOSS_WEIGHT * seg_loss
            )

            segmentation_loss_sum += (
                float(seg_loss.detach()) * len(labels)
            )

        else:
            seg_loss = None
            total_loss = cls_loss

        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=GRADIENT_CLIP,
        )

        optimizer.step()

        batch_count = len(labels)

        total_loss_sum += float(total_loss.detach()) * batch_count
        classification_loss_sum += (
            float(cls_loss.detach()) * batch_count
        )

        total_samples += batch_count

    return {
        "train_total_loss": total_loss_sum / total_samples,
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
# CHECKPOINT AND REPORTS
# ============================================================

def save_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_checkpoint(path, model, epoch, seed, model_type, metrics):
    # Simple tensor/primitives-only checkpoint for safe loading.
    torch.save({
        "model_state_dict": {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        },
        "epoch": int(epoch),
        "seed": int(seed),
        "model_type": str(model_type),
        "best_validation_metrics": metrics,
        "input_resolution": INPUT_SIZE,
        "checkpoint_source_sha256": (
            model.checkpoint_sha256
        ),
    }, path)


# ============================================================
# RUN EXPERIMENT
# ============================================================

def run_experiment(
    model_type,
    seed,
    train_dataset,
    valid_dataset,
):
    run_name = f"{model_type}_seed_{seed}"
    run_dir = RUN_ROOT / run_name

    # A completed or partial run must never be overwritten.
    if run_dir.exists():
        raise FileExistsError(
            f"Run directory already exists; refusing to overwrite:\n"
            f"{run_dir}"
        )

    run_dir.mkdir(parents=True, exist_ok=False)

    print("\n" + "=" * 76)
    print(f"STARTING {run_name}")
    print("=" * 76)

    set_seed(seed)

    if model_type == "control":
        model = MobileNetV3SmallClassifier384()
    elif model_type == "multitask":
        model = MobileNetV3SmallMultiTask384()
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    if model.checkpoint_sha256 != (
        "ecb711054d471b27c31bf0119c0cdecd6324f48280c007"
        "f8e3140906839f86c5"
    ):
        raise RuntimeError("Encoder checkpoint provenance mismatch.")

    train_loader = create_loader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=seed + 1000,
    )

    valid_loader = create_loader(
        valid_dataset,
        batch_size=VALIDATION_BATCH_SIZE,
        shuffle=False,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    config = {
        "run_name": run_name,
        "model_type": model_type,
        "seed": seed,
        "input_resolution": INPUT_SIZE,
        "mask_resolution": MASK_SIZE,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "gradient_clip": GRADIENT_CLIP,
        "classification_pos_weight": CLASSIFICATION_POS_WEIGHT,
        "segmentation_positive_sample_weight": (
            SEGMENTATION_POS_WEIGHT
        ),
        "segmentation_negative_sample_weight": (
            SEGMENTATION_NEG_WEIGHT
        ),
        "segmentation_loss": "0.5 BCE + 0.5 soft Dice",
        "segmentation_task_coefficient": (
            SEGMENTATION_LOSS_WEIGHT
        ),
        "classification_threshold": CLASSIFICATION_THRESHOLD,
        "segmentation_threshold": SEGMENTATION_THRESHOLD,
        "train_samples": len(train_dataset),
        "validation_samples": len(valid_dataset),
        "train_augmentation": (
            "Synchronized rotation, scale and translation"
        ),
        "checkpoint_sha256": model.checkpoint_sha256,
        "parameter_count": parameter_count,
        "selection_metric": "Validation AUROC, then AP, then loss",
    }

    with (run_dir / "run_config.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(config, file, indent=4)

    history = []

    best_auc = -float("inf")
    best_ap = -float("inf")
    best_loss = float("inf")

    best_epoch = 0
    best_state = None
    best_validation = None

    epochs_without_improvement = 0

    start_run = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        start_epoch = time.perf_counter()

        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            model_type,
        )

        validation = validate(
            model,
            valid_loader,
            model_type,
        )

        classification_metrics = validation["classification"]

        auc = classification_metrics["auroc"]
        ap = classification_metrics["average_precision"]
        val_loss = classification_metrics["classification_loss"]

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

        record = {
            "epoch": epoch,
            **train_metrics,
            "validation_classification_loss": val_loss,
            "validation_auroc": auc,
            "validation_average_precision": ap,
            "validation_balanced_accuracy": (
                classification_metrics["balanced_accuracy_at_0_5"]
            ),
            "validation_sensitivity": (
                classification_metrics["sensitivity_at_0_5"]
            ),
            "validation_specificity": (
                classification_metrics["specificity_at_0_5"]
            ),
            "validation_segmentation_loss": (
                validation["segmentation"]["segmentation_loss"]
                if validation["segmentation"] is not None
                else None
            ),
            "is_best_checkpoint": improved,
            "epoch_seconds": round(
                time.perf_counter() - start_epoch,
                3,
            ),
        }

        history.append(record)

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"train_loss={train_metrics['train_total_loss']:.4f} | "
            f"val_AUROC={auc:.4f} | "
            f"val_AP={ap:.4f} | "
            f"{'BEST' if improved else 'no improvement'}"
        )

        if model_type == "multitask":
            seg = validation["segmentation"]

            print(
                f"  Segmentation: "
                f"Dice={seg['mean_dice_positive_images']:.4f} | "
                f"IoU={seg['mean_iou_positive_images']:.4f} | "
                f"negative foreground="
                f"{seg['mean_negative_predicted_foreground_fraction']:.6f}"
            )

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print(
                f"Early stopping after epoch {epoch}; "
                f"best epoch={best_epoch}."
            )
            break

    if best_state is None or best_validation is None:
        raise RuntimeError(f"No best checkpoint was selected: {run_name}")

    # Restore best model in memory, then save once.
    model.load_state_dict(best_state, strict=True)

    checkpoint_path = run_dir / "best_checkpoint.pt"

    save_checkpoint(
        checkpoint_path,
        model,
        best_epoch,
        seed,
        model_type,
        best_validation["classification"],
    )

    # Save training history.
    save_csv(
        run_dir / "training_history.csv",
        list(history[0].keys()),
        history,
    )

    # Save best-epoch validation predictions.
    prediction_fields = [
        "image_id",
        "label",
        "probability",
        "predicted_at_0_5",
    ]

    save_csv(
        run_dir / "validation_predictions.csv",
        prediction_fields,
        best_validation["prediction_rows"],
    )

    summary = {
        "run_name": run_name,
        "model_type": model_type,
        "seed": seed,
        "status": "COMPLETED",
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "early_stopping_used": (
            len(history) < MAX_EPOCHS
        ),
        "training_seconds": round(
            time.perf_counter() - start_run,
            3,
        ),
        "trainable_parameters": parameter_count,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_source_sha256": model.checkpoint_sha256,
        "best_validation_classification": (
            best_validation["classification"]
        ),
        "best_validation_segmentation": (
            best_validation["segmentation"]
        ),
        "validation_threshold": CLASSIFICATION_THRESHOLD,
        "test_data_used": False,
        "test_evaluation_performed": False,
    }

    with (run_dir / "run_summary.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nCompleted:", run_name)
    print("Best epoch:", best_epoch)
    print("Best validation AUROC:", round(best_auc, 6))
    print("Best validation AP:", round(best_ap, 6))
    print("Run directory:", run_dir)

    del model
    del optimizer
    del train_loader
    del valid_loader

    return summary


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 76)
    print("FRACATLAS FRACTURE-EVIDENCE STUDY V1")
    print("=" * 76)

    if RUN_ROOT.exists():
        raise FileExistsError(
            f"Study output directory already exists. "
            f"No files will be overwritten:\n{RUN_ROOT}"
        )

    torch.set_num_threads(CPU_THREADS)

    print("\nDevice: CPU")
    print("Threads:", torch.get_num_threads())
    print("Batch size:", BATCH_SIZE)
    print("Maximum epochs:", MAX_EPOCHS)
    print("Patience:", EARLY_STOPPING_PATIENCE)
    print("Seeds:", SEEDS)

    print("\nLoss configuration:")
    print("Classification positive weight:", CLASSIFICATION_POS_WEIGHT)
    print("Segmentation positive sample weight:", SEGMENTATION_POS_WEIGHT)
    print("Segmentation negative sample weight:", SEGMENTATION_NEG_WEIGHT)
    print("Segmentation task coefficient:", SEGMENTATION_LOSS_WEIGHT)

    print("\nLoading frozen development datasets...")

    train_dataset = FracAtlasMultiTaskDataset(
        split="train",
        augment=True,
    )

    valid_dataset = FracAtlasMultiTaskDataset(
        split="valid",
        augment=False,
    )

    RUN_ROOT.mkdir(parents=True, exist_ok=False)

    study_summaries = []

    for seed in SEEDS:
        print("\n" + "#" * 76)
        print(f"SEED {seed}: MATCHED EXPERIMENT PAIR")
        print("#" * 76)

        # Same seed, data order, augmentation RNG and initialization
        # policy for the control and multi-task model.
        for model_type in MODEL_TYPES:
            summary = run_experiment(
                model_type=model_type,
                seed=seed,
                train_dataset=train_dataset,
                valid_dataset=valid_dataset,
            )

            study_summaries.append(summary)

    # --------------------------------------------------------
    # Final study index
    # --------------------------------------------------------

    index_rows = []

    for summary in study_summaries:
        classification = summary["best_validation_classification"]
        segmentation = summary["best_validation_segmentation"]

        index_rows.append({
            "run_name": summary["run_name"],
            "model_type": summary["model_type"],
            "seed": summary["seed"],
            "best_epoch": summary["best_epoch"],
            "epochs_completed": summary["epochs_completed"],
            "training_seconds": summary["training_seconds"],
            "validation_auroc": classification["auroc"],
            "validation_average_precision": (
                classification["average_precision"]
            ),
            "validation_balanced_accuracy": (
                classification["balanced_accuracy_at_0_5"]
            ),
            "validation_sensitivity": (
                classification["sensitivity_at_0_5"]
            ),
            "validation_specificity": (
                classification["specificity_at_0_5"]
            ),
            "validation_dice": (
                segmentation["mean_dice_positive_images"]
                if segmentation else None
            ),
            "validation_iou": (
                segmentation["mean_iou_positive_images"]
                if segmentation else None
            ),
            "negative_foreground_fraction": (
                segmentation[
                    "mean_negative_predicted_foreground_fraction"
                ]
                if segmentation else None
            ),
        })

    save_csv(
        RUN_ROOT / "study_results_index.csv",
        list(index_rows[0].keys()),
        index_rows,
    )

    study_summary = {
        "study": "FracAtlas Fracture-Evidence Study V1",
        "status": "COMPLETED",
        "matched_pairs": len(SEEDS),
        "seeds": SEEDS,
        "models_per_seed": MODEL_TYPES,
        "total_runs": len(study_summaries),
        "input_resolution": INPUT_SIZE,
        "batch_size": BATCH_SIZE,
        "maximum_epochs": MAX_EPOCHS,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "selection_metric": (
            "Validation AUROC, then average precision, then classification loss"
        ),
        "classification_threshold": CLASSIFICATION_THRESHOLD,
        "classification_pos_weight": CLASSIFICATION_POS_WEIGHT,
        "segmentation_class_balanced": True,
        "segmentation_loss_weight": SEGMENTATION_LOSS_WEIGHT,
        "test_data_used": False,
        "test_evaluation_performed": False,
        "frozen_baseline_modified": False,
        "original_dataset_modified": False,
        "results_index": str(
            RUN_ROOT / "study_results_index.csv"
        ),
    }

    with (RUN_ROOT / "study_summary.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(study_summary, file, indent=4)

    print("\n" + "=" * 76)
    print("FRACTURE-EVIDENCE STUDY V1 COMPLETED")
    print("=" * 76)

    print("Matched pairs:", len(SEEDS))
    print("Total experiments:", len(study_summaries))
    print("Results index:", RUN_ROOT / "study_results_index.csv")
    print("Study summary:", RUN_ROOT / "study_summary.json")

    print("\nTest data used: NO")
    print("Existing baseline modified: NO")
    print("Original dataset modified: NO")


if __name__ == "__main__":
    main()
