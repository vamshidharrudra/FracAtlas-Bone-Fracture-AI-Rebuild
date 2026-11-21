
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "code"))

from data.fracatlas_multitask_dataset_v2 import (
    FracAtlasMultiTaskDataset,
)

from models.multitask_architecture_v1 import (
    MobileNetV3SmallMultiTask384,
)


# ============================================================
# CONFIGURATION
# ============================================================

RUN_ROOT = (
    ROOT
    / "results"
    / "experiments"
    / "fracture_evidence_study_v2"
)

OUTPUT = (
    ROOT
    / "results"
    / "validation_analysis"
    / "localization_threshold_diagnostic_v1"
)

SEEDS = [42, 123, 2026]

THRESHOLDS = [
    round(value, 2)
    for value in np.arange(0.05, 1.00, 0.05)
]

BATCH_SIZE = 16
CPU_THREADS = 8

EXPECTED_VALIDATION = 586
EXPECTED_POSITIVES = 103
EXPECTED_NEGATIVES = 483

EXPECTED_SOURCE_SHA256 = (
    "ecb711054d471b27c31bf0119c0cdecd6324f48280c007"
    "f8e3140906839f86c5"
)


# ============================================================
# HELPERS
# ============================================================

def read_csv(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        raise ValueError(f"No records to write: {path}")

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


def load_saved_model(seed: int):
    run_dir = RUN_ROOT / f"multitask_seed_{seed}"

    summary_path = run_dir / "run_summary.json"
    checkpoint_path = run_dir / "best_checkpoint.pt"

    if not summary_path.is_file():
        raise FileNotFoundError(summary_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    with summary_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        run_summary = json.load(file)

    if run_summary["status"] != "COMPLETED":
        raise ValueError(
            f"Incomplete run: multitask_seed_{seed}"
        )

    if run_summary["model_type"] != "multitask":
        raise ValueError(
            f"Unexpected model type for seed {seed}"
        )

    if (
        run_summary["checkpoint_source_sha256"]
        != EXPECTED_SOURCE_SHA256
    ):
        raise ValueError(
            f"Baseline checkpoint provenance mismatch: seed {seed}"
        )

    # All checkpoint contents are tensors/primitives.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if (
        checkpoint["checkpoint_source_sha256"]
        != EXPECTED_SOURCE_SHA256
    ):
        raise ValueError(
            f"Checkpoint source mismatch: seed {seed}"
        )

    model = MobileNetV3SmallMultiTask384()

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    return model, run_summary


# ============================================================
# VALIDATION PREDICTION
# ============================================================

def predict_validation(model, loader):
    probabilities = []
    targets = []
    labels = []
    image_ids = []

    with torch.inference_mode():
        for batch in loader:
            output = model(batch["image"])

            mask_probabilities = torch.sigmoid(
                output["localization_logits"]
            )

            probabilities.append(
                mask_probabilities[:, 0].cpu().numpy()
            )

            targets.append(
                batch["mask"][:, 0].cpu().numpy()
            )

            labels.extend(
                batch["label"].numpy().astype(int).tolist()
            )

            image_ids.extend(batch["image_id"])

    probabilities = np.concatenate(
        probabilities,
        axis=0,
    )

    targets = np.concatenate(
        targets,
        axis=0,
    )

    labels = np.asarray(labels, dtype=np.int64)

    if len(labels) != EXPECTED_VALIDATION:
        raise ValueError(
            f"Expected {EXPECTED_VALIDATION} predictions, "
            f"found {len(labels)}"
        )

    if int((labels == 1).sum()) != EXPECTED_POSITIVES:
        raise ValueError("Validation positive count mismatch.")

    if int((labels == 0).sum()) != EXPECTED_NEGATIVES:
        raise ValueError("Validation negative count mismatch.")

    if probabilities.shape != (EXPECTED_VALIDATION, 96, 96):
        raise ValueError(
            f"Unexpected probability shape: {probabilities.shape}"
        )

    if targets.shape != probabilities.shape:
        raise ValueError("Prediction/target shape mismatch.")

    return probabilities, targets.astype(bool), labels, image_ids


# ============================================================
# THRESHOLD METRICS
# ============================================================

def evaluate_threshold(
    probabilities,
    targets,
    labels,
    threshold,
):
    positive_indices = np.flatnonzero(labels == 1)
    negative_indices = np.flatnonzero(labels == 0)

    positive_dice = []
    positive_iou = []

    total_intersection = 0
    total_predicted_pixels = 0
    total_target_pixels = 0

    for index in positive_indices:
        prediction = probabilities[index] >= threshold
        target = targets[index]

        intersection = int(
            np.logical_and(prediction, target).sum()
        )

        predicted_pixels = int(prediction.sum())
        target_pixels = int(target.sum())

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

        positive_dice.append(float(dice))
        positive_iou.append(float(iou))

        total_intersection += intersection
        total_predicted_pixels += predicted_pixels
        total_target_pixels += target_pixels

    negative_fractions = []
    negative_nonempty = 0

    for index in negative_indices:
        prediction = probabilities[index] >= threshold

        fraction = float(prediction.mean())

        negative_fractions.append(fraction)

        if prediction.any():
            negative_nonempty += 1

    pixel_precision = (
        total_intersection / total_predicted_pixels
        if total_predicted_pixels else 0.0
    )

    pixel_recall = (
        total_intersection / total_target_pixels
        if total_target_pixels else 0.0
    )

    pixel_f1 = (
        2.0 * pixel_precision * pixel_recall
        / (pixel_precision + pixel_recall)
        if (pixel_precision + pixel_recall) else 0.0
    )

    return {
        "threshold": threshold,
        "positive_mean_dice": float(np.mean(positive_dice)),
        "positive_median_dice": float(np.median(positive_dice)),
        "positive_mean_iou": float(np.mean(positive_iou)),
        "positive_pixel_precision": float(pixel_precision),
        "positive_pixel_recall": float(pixel_recall),
        "positive_pixel_f1": float(pixel_f1),
        "negative_mean_foreground_fraction": float(
            np.mean(negative_fractions)
        ),
        "negative_nonempty_mask_count": negative_nonempty,
        "negative_nonempty_mask_rate": (
            negative_nonempty / len(negative_indices)
        ),
    }


def soft_dice_score(probabilities, targets, labels):
    scores = []

    for index in np.flatnonzero(labels == 1):
        prediction = probabilities[index].astype(np.float64)
        target = targets[index].astype(np.float64)

        intersection = float(
            (prediction * target).sum()
        )

        score = (
            2.0 * intersection + 1.0
        ) / (
            prediction.sum() + target.sum() + 1.0
        )

        scores.append(score)

    return float(np.mean(scores))


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 76)
    print("FRACATLAS LOCALIZATION THRESHOLD DIAGNOSTIC V1")
    print("=" * 76)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output exists; refusing to overwrite:\n{OUTPUT}"
        )

    torch.set_num_threads(CPU_THREADS)

    dataset = FracAtlasMultiTaskDataset(
        split="valid",
        augment=False,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    threshold_rows = []
    seed_summaries = []

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False,
    )

    for seed in SEEDS:
        print(f"\nAnalyzing multi-task seed {seed}...")

        model, run_summary = load_saved_model(seed)

        probabilities, targets, labels, image_ids = (
            predict_validation(model, loader)
        )

        del model

        soft_dice = soft_dice_score(
            probabilities,
            targets,
            labels,
        )

        per_seed_rows = []

        for threshold in THRESHOLDS:
            metrics = evaluate_threshold(
                probabilities,
                targets,
                labels,
                threshold,
            )

            row = {
                "seed": seed,
                **metrics,
            }

            threshold_rows.append(row)
            per_seed_rows.append(row)

        # Highest validation Dice is reported only as an
        # exploratory threshold sensitivity diagnostic.
        best_dice_row = max(
            per_seed_rows,
            key=lambda row: (
                row["positive_mean_dice"],
                row["positive_mean_iou"],
            ),
        )

        fixed_half = next(
            row
            for row in per_seed_rows
            if row["threshold"] == 0.5
        )

        seed_summaries.append({
            "seed": seed,
            "best_classification_epoch": (
                run_summary["best_epoch"]
            ),
            "best_classification_auroc": (
                run_summary["best_validation_classification"]["auroc"]
            ),
            "best_classification_ap": (
                run_summary["best_validation_classification"][
                    "average_precision"
                ]
            ),
            "soft_dice": soft_dice,
            "dice_at_threshold_0_5": (
                fixed_half["positive_mean_dice"]
            ),
            "iou_at_threshold_0_5": (
                fixed_half["positive_mean_iou"]
            ),
            "best_exploratory_dice": (
                best_dice_row["positive_mean_dice"]
            ),
            "best_exploratory_iou": (
                best_dice_row["positive_mean_iou"]
            ),
            "exploratory_threshold": (
                best_dice_row["threshold"]
            ),
            "negative_foreground_at_exploratory_threshold": (
                best_dice_row["negative_mean_foreground_fraction"]
            ),
            "negative_nonempty_rate_at_exploratory_threshold": (
                best_dice_row["negative_nonempty_mask_rate"]
            ),
            "threshold_0_5_negative_foreground": (
                fixed_half["negative_mean_foreground_fraction"]
            ),
            "threshold_0_5_negative_nonempty_rate": (
                fixed_half["negative_nonempty_mask_rate"]
            ),
        })

        print(
            f"  AUROC={run_summary['best_validation_classification']['auroc']:.4f}"
        )

        print(
            f"  Soft Dice={soft_dice:.4f}"
        )

        print(
            f"  Dice @ 0.5={fixed_half['positive_mean_dice']:.4f}"
        )

        print(
            f"  Best exploratory Dice="
            f"{best_dice_row['positive_mean_dice']:.4f} "
            f"at threshold={best_dice_row['threshold']:.2f}"
        )

        print(
            f"  Negative foreground fraction="
            f"{best_dice_row['negative_mean_foreground_fraction']:.6f}"
        )

    # --------------------------------------------------------
    # Save reports
    # --------------------------------------------------------

    write_csv(
        OUTPUT / "threshold_sweep.csv",
        threshold_rows,
    )

    write_csv(
        OUTPUT / "seed_localization_summary.csv",
        seed_summaries,
    )

    mean_summary = {}

    for key in (
        "soft_dice",
        "dice_at_threshold_0_5",
        "best_exploratory_dice",
        "best_exploratory_iou",
    ):
        values = [
            row[key] for row in seed_summaries
        ]

        mean_summary[key] = float(np.mean(values))

    summary = {
        "stage": "34A",
        "status": "COMPLETED",
        "seeds": SEEDS,
        "validation_images_per_seed": EXPECTED_VALIDATION,
        "validation_positive_images": EXPECTED_POSITIVES,
        "validation_negative_images": EXPECTED_NEGATIVES,
        "thresholds": THRESHOLDS,
        "seed_results": seed_summaries,
        "mean_results": mean_summary,
        "threshold_selection_status": (
            "EXPLORATORY_ONLY_NOT_FINAL_CALIBRATION"
        ),
        "checkpoint_policy": (
            "Existing classification-AUROC-selected checkpoints"
        ),
        "test_data_used": False,
        "training_performed": False,
        "checkpoint_modified": False,
        "original_dataset_modified": False,
        "output_directory": str(OUTPUT),
    }

    with (OUTPUT / "localization_threshold_summary.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 76)
    print("LOCALIZATION THRESHOLD DIAGNOSTIC COMPLETED")
    print("=" * 76)

    for row in seed_summaries:
        print(
            f"Seed {row['seed']} | "
            f"Dice@0.5={row['dice_at_threshold_0_5']:.4f} | "
            f"Best diagnostic Dice="
            f"{row['best_exploratory_dice']:.4f} | "
            f"threshold={row['exploratory_threshold']:.2f}"
        )

    print("\nMean results:")
    print(json.dumps(mean_summary, indent=2))

    print("\nOutput:")
    print(OUTPUT)

    print("\nTest data used: NO")
    print("Training performed: NO")
    print("Checkpoint modified: NO")


if __name__ == "__main__":
    main()
