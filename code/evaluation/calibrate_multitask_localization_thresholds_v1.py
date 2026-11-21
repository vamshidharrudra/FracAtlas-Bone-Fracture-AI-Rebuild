
from __future__ import annotations

import csv
import hashlib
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

RUN_DIR = (
    ROOT
    / "results"
    / "experiments"
    / "fracture_evidence_study_gradnorm_windowed_v1_retry1"
    / "windowed_gradnorm_seed_42"
)

CHECKPOINT_PATH = RUN_DIR / "best_checkpoint.pt"
SUMMARY_PATH = RUN_DIR / "run_summary.json"

OUTPUT_DIR = (
    ROOT
    / "results"
    / "validation_analysis"
    / "multitask_gradnorm_localization_threshold_calibration_v1"
)

SEED = 42

PROTOCOL_ID = "windowed_bounded_ema_gradnorm_v1_retry1"

BASELINE_SHA256 = (
    "ecb711054d471b27c31bf0119c0cdecd6324f48280c007"
    "f8e3140906839f86c5"
)

BATCH_SIZE = 16
CPU_THREADS = 8

IMAGE_SIZE = 384
MASK_SIZE = 96

THRESHOLDS = [
    0.005,
    0.01,
    0.02,
    0.03,
    0.05,
    0.075,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
]


# ============================================================
# UTILITIES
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


def save_json(path: Path, content: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")

    with temporary.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(content, file, indent=4)

    temporary.replace(path)


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"No rows to save: {path}")

    temporary = path.with_name(path.name + ".tmp")

    with temporary.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
            extrasaction="raise",
        )

        writer.writeheader()
        writer.writerows(rows)

    temporary.replace(path)


# ============================================================
# CHECKPOINT VERIFICATION
# ============================================================

def load_model():

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(CHECKPOINT_PATH)

    if not SUMMARY_PATH.is_file():
        raise FileNotFoundError(SUMMARY_PATH)

    with SUMMARY_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        summary = json.load(file)

    if summary.get("status") != "COMPLETED":
        raise RuntimeError("Seed-42 run is not completed.")

    if int(summary.get("seed", -1)) != SEED:
        raise RuntimeError("Unexpected seed.")

    if summary.get("protocol_id") != PROTOCOL_ID:
        raise RuntimeError("Protocol mismatch.")

    if summary.get("checkpoint_source_sha256") != BASELINE_SHA256:
        raise RuntimeError("Unexpected source baseline hash.")

    recorded_path = Path(
        summary["checkpoint_path"]
    ).resolve()

    if recorded_path != CHECKPOINT_PATH.resolve():
        raise RuntimeError("Checkpoint path mismatch.")

    actual_hash = sha256_file(CHECKPOINT_PATH)

    if actual_hash != str(
        summary.get("checkpoint_sha256", "")
    ).lower():
        raise RuntimeError("Checkpoint SHA-256 mismatch.")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    if int(checkpoint.get("seed", -1)) != SEED:
        raise RuntimeError("Checkpoint seed mismatch.")

    if checkpoint.get("protocol_id") != PROTOCOL_ID:
        raise RuntimeError("Checkpoint protocol mismatch.")

    if checkpoint.get("model_type") != "windowed_gradnorm_multitask":
        raise RuntimeError("Unexpected checkpoint model type.")

    if checkpoint.get("checkpoint_source_sha256") != BASELINE_SHA256:
        raise RuntimeError("Checkpoint source hash mismatch.")

    if int(checkpoint.get("input_resolution", -1)) != IMAGE_SIZE:
        raise RuntimeError("Unexpected input resolution.")

    if int(checkpoint.get("mask_resolution", -1)) != MASK_SIZE:
        raise RuntimeError("Unexpected mask resolution.")

    model = MobileNetV3SmallMultiTask384()

    if model.checkpoint_sha256 != BASELINE_SHA256:
        raise RuntimeError("Baseline initialization verification failed.")

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    return model, summary, actual_hash


# ============================================================
# VALIDATION DATASET
# ============================================================

def load_validation_dataset():

    dataset = FracAtlasMultiTaskDataset(
        split="valid",
        augment=False,
    )

    counts = {0: 0, 1: 0}

    for record in dataset.records:
        counts[int(record["label"])] += 1

    if counts != {0: 483, 1: 103}:
        raise RuntimeError(
            f"Unexpected validation composition: {counts}"
        )

    return dataset


# ============================================================
# MAIN CALIBRATION
# ============================================================

def main():

    print("=" * 76)
    print("GRADNORM LOCALIZATION THRESHOLD ANALYSIS")
    print("=" * 76)

    print("Device: CPU")
    print("Seed:", SEED)
    print("Input resolution:", IMAGE_SIZE)
    print("Mask resolution:", MASK_SIZE)
    print("Thresholds:", THRESHOLDS)

    if torch.cuda.is_available():
        raise RuntimeError("CPU-only calibration expected.")

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            "Calibration output already exists. "
            "Nothing will be overwritten:\n"
            f"{OUTPUT_DIR}"
        )

    torch.set_num_threads(CPU_THREADS)

    model, run_summary, checkpoint_hash = load_model()

    print("\nCheckpoint verification: PASS")
    print("Checkpoint SHA-256:", checkpoint_hash)

    dataset = load_validation_dataset()

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )

    print("\nValidation images:", len(dataset))
    print("Validation positives: 103")
    print("Validation negatives: 483")

    # Retain probabilities and targets only for validation images.
    probability_records = []

    with torch.inference_mode():

        for batch_index, batch in enumerate(loader, start=1):

            images = batch["image"]
            labels = batch["label"]
            masks = batch["mask"]

            output = model(images)

            logits = output["localization_logits"]

            expected_shape = (
                len(labels),
                1,
                MASK_SIZE,
                MASK_SIZE,
            )

            if tuple(logits.shape) != expected_shape:
                raise RuntimeError(
                    f"Unexpected localization shape: {logits.shape}"
                )

            probabilities = torch.sigmoid(
                logits
            ).squeeze(1).cpu().numpy()

            targets = (
                masks >= 0.5
            ).squeeze(1).cpu().numpy()

            labels_np = labels.numpy().astype(np.int64)

            if not np.isfinite(probabilities).all():
                raise RuntimeError("Non-finite localization probabilities.")

            for index, image_id in enumerate(batch["image_id"]):

                label = int(labels_np[index])

                probability_records.append({
                    "image_id": str(image_id),
                    "label": label,
                    "probability": probabilities[index].copy(),
                    "target": targets[index].astype(bool, copy=True),
                })

            if batch_index % 10 == 0:
                print(
                    f"Processed validation batches: {batch_index}"
                )

    if len(probability_records) != 586:
        raise RuntimeError(
            f"Expected 586 predictions; found {len(probability_records)}"
        )

    # --------------------------------------------------------
    # Evaluate each threshold
    # --------------------------------------------------------

    threshold_rows = []
    per_image_rows = []

    for threshold in THRESHOLDS:

        positive_dice = []
        positive_iou = []

        positive_zero_dice = 0

        positive_tp = 0
        positive_fp = 0
        positive_fn = 0

        negative_images_with_prediction = 0
        negative_predicted_pixels = 0
        negative_foreground_fractions = []

        for record in probability_records:

            image_id = record["image_id"]
            label = record["label"]

            probability = record["probability"]
            target = record["target"]

            prediction = (
                probability >= threshold
            )

            predicted_pixels = int(
                prediction.sum()
            )

            target_pixels = int(
                target.sum()
            )

            intersection = int(
                np.logical_and(
                    prediction,
                    target,
                ).sum()
            )

            if label == 1:

                if target_pixels <= 0:
                    raise RuntimeError(
                        f"Positive image has empty target: {image_id}"
                    )

                false_positive = (
                    predicted_pixels - intersection
                )

                false_negative = (
                    target_pixels - intersection
                )

                dice = (
                    2.0 * intersection
                    / (predicted_pixels + target_pixels)
                    if (
                        predicted_pixels + target_pixels
                    ) > 0
                    else 0.0
                )

                iou = (
                    intersection
                    / (
                        predicted_pixels
                        + target_pixels
                        - intersection
                    )
                    if (
                        predicted_pixels
                        + target_pixels
                        - intersection
                    ) > 0
                    else 0.0
                )

                positive_dice.append(dice)
                positive_iou.append(iou)

                if dice == 0.0:
                    positive_zero_dice += 1

                positive_tp += intersection
                positive_fp += false_positive
                positive_fn += false_negative

                per_image_rows.append({
                    "image_id": image_id,
                    "label": label,
                    "threshold": threshold,
                    "target_pixels": target_pixels,
                    "predicted_pixels": predicted_pixels,
                    "intersection_pixels": intersection,
                    "dice": dice,
                    "iou": iou,
                    "predicted_foreground_fraction": (
                        predicted_pixels / prediction.size
                    ),
                })

            else:

                if target_pixels != 0:
                    raise RuntimeError(
                        f"Negative image has nonempty target: {image_id}"
                    )

                negative_predicted_pixels += predicted_pixels

                foreground_fraction = (
                    predicted_pixels / prediction.size
                )

                negative_foreground_fractions.append(
                    foreground_fraction
                )

                has_prediction = (
                    predicted_pixels > 0
                )

                if has_prediction:
                    negative_images_with_prediction += 1

                per_image_rows.append({
                    "image_id": image_id,
                    "label": label,
                    "threshold": threshold,
                    "target_pixels": 0,
                    "predicted_pixels": predicted_pixels,
                    "intersection_pixels": 0,
                    "dice": None,
                    "iou": None,
                    "predicted_foreground_fraction": foreground_fraction,
                })

        # Aggregate positive-image metrics.
        mean_dice = float(
            np.mean(positive_dice)
        )

        median_dice = float(
            np.median(positive_dice)
        )

        mean_iou = float(
            np.mean(positive_iou)
        )

        # Pixel recall on positive images.
        positive_pixel_recall = (
            positive_tp / (positive_tp + positive_fn)
            if (positive_tp + positive_fn) > 0
            else 0.0
        )

        positive_pixel_precision = (
            positive_tp / (positive_tp + positive_fp)
            if (positive_tp + positive_fp) > 0
            else 0.0
        )

        negative_fpr = (
            negative_images_with_prediction / 483
        )

        negative_mean_fraction = float(
            np.mean(negative_foreground_fractions)
        )

        negative_pixel_fraction = (
            negative_predicted_pixels
            / (483 * MASK_SIZE * MASK_SIZE)
        )

        threshold_rows.append({
            "threshold": threshold,
            "positive_mean_dice": mean_dice,
            "positive_median_dice": median_dice,
            "positive_mean_iou": mean_iou,
            "positive_zero_dice_images": positive_zero_dice,
            "positive_pixel_precision": positive_pixel_precision,
            "positive_pixel_recall": positive_pixel_recall,
            "negative_images_with_prediction": (
                negative_images_with_prediction
            ),
            "negative_image_false_positive_rate": negative_fpr,
            "negative_mean_predicted_foreground_fraction": (
                negative_mean_fraction
            ),
            "negative_pixel_fraction": negative_pixel_fraction,
        })

        print(
            f"Threshold={threshold:>5.3f} | "
            f"Dice={mean_dice:.4f} | "
            f"IoU={mean_iou:.4f} | "
            f"Positive recall={positive_pixel_recall:.4f} | "
            f"Negative image FPR={negative_fpr:.4f} | "
            f"Zero-Dice positives={positive_zero_dice}"
        )

    # --------------------------------------------------------
    # Save results to a new versioned directory
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    save_csv(
        OUTPUT_DIR / "threshold_metrics.csv",
        threshold_rows,
    )

    save_csv(
        OUTPUT_DIR / "per_image_threshold_metrics.csv",
        per_image_rows,
    )

    result_summary = {
        "stage": "GradNorm localization threshold analysis V1",
        "status": "COMPLETED",
        "seed": SEED,
        "protocol_id": PROTOCOL_ID,
        "checkpoint_sha256": checkpoint_hash,
        "input_resolution": IMAGE_SIZE,
        "localization_resolution": MASK_SIZE,
        "validation_images": 586,
        "validation_positive_images": 103,
        "validation_negative_images": 483,
        "thresholds_evaluated": THRESHOLDS,
        "threshold_selection_performed": False,
        "training_performed": False,
        "test_data_used": False,
        "test_evaluation_performed": False,
        "original_dataset_modified": False,
        "frozen_split_modified": False,
        "checkpoint_modified": False,
        "interpretation": (
            "Exploratory validation-only threshold analysis. "
            "No threshold is automatically selected. "
            "Review positive localization agreement against "
            "negative-image false-positive behavior."
        ),
        "threshold_metrics_csv": str(
            OUTPUT_DIR / "threshold_metrics.csv"
        ),
        "per_image_metrics_csv": str(
            OUTPUT_DIR / "per_image_threshold_metrics.csv"
        ),
    }

    save_json(
        OUTPUT_DIR / "calibration_summary.json",
        result_summary,
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n" + "=" * 76)
    print("LOCALIZATION THRESHOLD ANALYSIS COMPLETED")
    print("=" * 76)

    print("Results:", OUTPUT_DIR)

    print("\nThreshold summary:")
    print(
        f"{'Threshold':>10} "
        f"{'Dice':>10} "
        f"{'IoU':>10} "
        f"{'Neg FPR':>10} "
        f"{'Zero Dice':>12}"
    )

    for row in threshold_rows:

        print(
            f"{row['threshold']:>10.3f} "
            f"{row['positive_mean_dice']:>10.4f} "
            f"{row['positive_mean_iou']:>10.4f} "
            f"{row['negative_image_false_positive_rate']:>10.4f} "
            f"{row['positive_zero_dice_images']:>12}"
        )

    print("\nThreshold automatically selected: NO")
    print("Training performed: NO")
    print("Test data used: NO")
    print("Checkpoint modified: NO")


if __name__ == "__main__":
    main()
