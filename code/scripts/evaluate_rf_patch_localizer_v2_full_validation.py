from pathlib import Path
from datetime import datetime, timezone
import csv
import json
import sys

import joblib
import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "scripts"))

import train_rf_patch_localizer_v2_multiscale as v2

RUN = ROOT / "results/experiments/rf_patch_localizer_v2_multiscale_20261113_204506_421274"
MODEL_PATH = RUN / "rf_patch_localizer_v2.joblib"

VALID = ROOT / "data/manifests/split_v1_valid.csv"
MASK_ROOT = ROOT / "data/derived/localization_masks_v2"
MASK_MANIFEST = MASK_ROOT / "mask_manifest.csv"

THRESHOLDS = [0.25, 0.50, 0.75, 0.90]
TOP_FRACTIONS = [0.01, 0.02, 0.05]


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    valid_rows = read_csv(VALID)
    mask_rows = read_csv(MASK_MANIFEST)

    if len(valid_rows) != 586:
        raise ValueError("Expected 586 validation images.")

    valid = {r["image_id"].lower(): r for r in valid_rows}
    masks = {
        r["image_id"].lower(): r
        for r in mask_rows
        if r["split"].lower() == "valid"
    }

    if set(valid) != set(masks):
        raise ValueError("Validation image/mask ID mismatch.")

    if sum(int(r["label"]) == 1 for r in valid_rows) != 103:
        raise ValueError("Unexpected positive validation count.")

    if sum(int(r["label"]) == 0 for r in valid_rows) != 483:
        raise ValueError("Unexpected negative validation count.")

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]

    if bundle["version"] != "v2_multiscale_hog_gradient":
        raise ValueError("Unexpected model version.")

    if model.n_features_in_ != 293:
        raise ValueError("Unexpected model feature dimensions.")

    output = RUN / (
        "full_validation_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    output.mkdir(parents=True)

    image_ids = sorted(valid)
    maps = np.zeros((586, 192, 192), dtype=np.float16)

    all_labels = []
    all_scores = []
    image_results = []
    topk_results = []
    negative_fp_fractions = []

    print("=" * 68)
    print("V2 FULL VALIDATION EVALUATION")
    print("=" * 68)
    print("Validation images:", len(image_ids))
    print("Model:", MODEL_PATH)

    for index, image_id in enumerate(image_ids):
        row = valid[image_id]
        mask_row = masks[image_id]
        label = int(row["label"])

        gray, mask, content = v2.load_image_and_mask(mask_row)

        context = v2.prepare_context(gray)
        probability = v2.predict_map(model, context, content)

        if probability.shape != (192, 192):
            raise ValueError(f"Unexpected map dimensions: {image_id}")

        if not np.isfinite(probability).all():
            raise ValueError(f"Non-finite probability map: {image_id}")

        y = mask[content].astype(bool)
        p = probability[content].astype(np.float32)

        if label == 1 and not y.any():
            raise ValueError(f"Positive validation mask empty: {image_id}")

        if label == 0 and y.any():
            raise ValueError(f"Negative validation mask non-empty: {image_id}")

        maps[index] = probability.astype(np.float16)

        all_labels.append(y.astype(np.uint8))
        all_scores.append(p)

        pred = p >= 0.50
        tp = int(np.sum(pred & y))
        fp = int(np.sum(pred & ~y))
        fn = int(np.sum(~pred & y))

        dice = (
            2 * tp / (2 * tp + fp + fn)
            if 2 * tp + fp + fn else 0.0
        )

        image_auc = (
            float(roc_auc_score(y, p))
            if y.any() and (~y).any() else None
        )

        image_ap = (
            float(average_precision_score(y, p))
            if y.any() else None
        )

        image_results.append({
            "image_id": row["image_id"],
            "label": label,
            "content_pixels": len(y),
            "ground_truth_positive_pixels": int(y.sum()),
            "mean_probability_inside_mask": (
                float(probability[mask].mean()) if mask.any() else None
            ),
            "mean_probability_outside_mask": float(
                probability[content & ~mask].mean()
            ),
            "dice_at_0_50": dice,
            "precision_at_0_50": float(
                precision_score(y, pred, zero_division=0)
            ),
            "recall_at_0_50": float(
                recall_score(y, pred, zero_division=0)
            ),
            "pixel_auc": image_auc,
            "pixel_ap": image_ap,
        })

        if label == 1:
            indices = np.arange(len(p))

            for fraction in TOP_FRACTIONS:
                k = max(1, int(np.ceil(fraction * len(p))))
                chosen = np.argpartition(p, -k)[-k:]

                selected = np.zeros(len(p), dtype=bool)
                selected[chosen] = True

                t = int(np.sum(selected & y))
                f = int(np.sum(selected & ~y))
                missed = int(np.sum(~selected & y))

                topk_results.append({
                    "image_id": row["image_id"],
                    "top_fraction": fraction,
                    "precision": t / k,
                    "recall": t / int(y.sum()),
                    "dice": (
                        2 * t / (2 * t + f + missed)
                        if 2 * t + f + missed else 0.0
                    ),
                })

        else:
            negative_fp_fractions.append(float(pred.mean()))

        if (index + 1) % 50 == 0 or index == 0:
            print(f"Evaluated {index + 1}/586 images")

    y_all = np.concatenate(all_labels)
    p_all = np.concatenate(all_scores).astype(np.float64)

    threshold_results = []

    for threshold in THRESHOLDS:
        pred = p_all >= threshold

        tp = int(np.sum(pred & (y_all == 1)))
        fp = int(np.sum(pred & (y_all == 0)))
        fn = int(np.sum((~pred) & (y_all == 1)))
        tn = int(np.sum((~pred) & (y_all == 0)))

        threshold_results.append({
            "threshold": threshold,
            "precision": float(
                precision_score(y_all, pred, zero_division=0)
            ),
            "recall": float(
                recall_score(y_all, pred, zero_division=0)
            ),
            "dice": (
                2 * tp / (2 * tp + fp + fn)
                if 2 * tp + fp + fn else 0.0
            ),
            "iou": (
                tp / (tp + fp + fn)
                if tp + fp + fn else 0.0
            ),
            "specificity": tn / (tn + fp) if tn + fp else 0.0,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        })

    topk_summary = {}

    for fraction in TOP_FRACTIONS:
        subset = [
            r for r in topk_results
            if r["top_fraction"] == fraction
        ]

        tp = sum(
            r["precision"] *
            max(1, int(np.ceil(
                fraction * next(
                    row["content_pixels"] for row in image_results
                    if row["image_id"] == r["image_id"]
                )
            )))
            for r in subset
        )

        macro_dice = float(np.mean([r["dice"] for r in subset]))

        topk_summary[str(fraction)] = {
            "positive_images": len(subset),
            "mean_precision": float(np.mean([
                r["precision"] for r in subset
            ])),
            "mean_recall": float(np.mean([
                r["recall"] for r in subset
            ])),
            "mean_dice": macro_dice,
        }

    maps_path = output / "validation_probability_maps.npz"
    np.savez_compressed(
        maps_path,
        image_ids=np.asarray(image_ids, dtype=str),
        probability_maps=maps,
    )

    def write_csv(path, rows):
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(output / "per_image_metrics.csv", image_results)
    write_csv(output / "topk_positive_metrics.csv", topk_results)
    write_csv(output / "threshold_metrics.csv", threshold_results)

    summary = {
        "status": "COMPLETED",
        "experiment": "rf_patch_localizer_v2_full_validation",
        "validation_images": len(image_results),
        "positive_images": 103,
        "negative_images": 483,
        "evaluated_pixels": int(len(y_all)),
        "positive_pixels": int(y_all.sum()),
        "pixel_roc_auc": float(roc_auc_score(y_all, p_all)),
        "pixel_average_precision": float(
            average_precision_score(y_all, p_all)
        ),
        "threshold_metrics": threshold_results,
        "topk_positive_image_metrics": topk_summary,
        "mean_negative_image_predicted_area_at_0_50": float(
            np.mean(negative_fp_fractions)
        ),
        "model_retrained": False,
        "test_data_accessed": False,
        "existing_image_classifier_modified": False,
        "probability_maps_file": str(maps_path),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 68)
    print("FULL VALIDATION RESULTS")
    print("=" * 68)
    print("Pixel ROC-AUC:", summary["pixel_roc_auc"])
    print("Pixel AP:", summary["pixel_average_precision"])

    for item in threshold_results:
        print(
            f'Threshold {item["threshold"]:.2f} | '
            f'Precision={item["precision"]:.4f} | '
            f'Recall={item["recall"]:.4f} | '
            f'Dice={item["dice"]:.4f} | '
            f'IoU={item["iou"]:.4f}'
        )

    print("\nTOP-K POSITIVE IMAGE RESULTS")

    for fraction, item in topk_summary.items():
        print(
            f'Top {float(fraction):.0%} | '
            f'Precision={item["mean_precision"]:.4f} | '
            f'Recall={item["mean_recall"]:.4f} | '
            f'Dice={item["mean_dice"]:.4f}'
        )

    print(
        "\nMean predicted area in normal images @0.50:",
        summary["mean_negative_image_predicted_area_at_0_50"],
    )
    print("Test data accessed: NO")
    print("Model retrained: NO")
    print("Output:", output)
    print("=" * 68)


if __name__ == "__main__":
    main()
