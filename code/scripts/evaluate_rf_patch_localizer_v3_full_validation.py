from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import sys

import joblib
import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "scripts"))

import train_rf_patch_localizer_v2_multiscale as v2


V3_RUN = ROOT / "results/experiments/rf_patch_localizer_v3_hard_negative_20261113_211429_340453"
V3_MODEL_PATH = V3_RUN / "rf_patch_localizer_v3.joblib"

V2_FULL = ROOT / "results/experiments/rf_patch_localizer_v2_multiscale_20261113_204506_421274/full_validation_20261113_205125_999790"
V2_SUMMARY = V2_FULL / "summary.json"

VALID = ROOT / "data/portable/manifests/split_v1_valid.csv"
MASK_ROOT = ROOT / "data/derived/localization_masks_v2"
MASK_MANIFEST = ROOT / "data/portable/derived/localization_masks_v2/mask_manifest.csv"

THRESHOLDS = [0.25, 0.50, 0.75, 0.90]
TOP_FRACTIONS = [0.01, 0.02, 0.05]


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path, rows):
    if not rows:
        return

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def calculate_topk(cases):
    rows = []

    for case in cases:
        if case["label"] != 1:
            continue

        y = case["y"]
        scores = case["scores"]

        for fraction in TOP_FRACTIONS:
            k = max(1, int(np.ceil(fraction * len(scores))))
            selected = np.argpartition(scores, -k)[-k:]

            prediction = np.zeros(len(scores), dtype=bool)
            prediction[selected] = True

            tp = int(np.sum(prediction & y))
            fp = int(np.sum(prediction & ~y))
            fn = int(np.sum(~prediction & y))

            rows.append({
                "image_id": case["image_id"],
                "top_fraction": fraction,
                "selected_pixels": k,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": tp / k,
                "recall": tp / int(y.sum()),
                "dice": (
                    2 * tp / (2 * tp + fp + fn)
                    if 2 * tp + fp + fn else 0.0
                ),
            })

    summary = {}

    for fraction in TOP_FRACTIONS:
        subset = [
            r for r in rows
            if r["top_fraction"] == fraction
        ]

        tp = sum(r["tp"] for r in subset)
        fp = sum(r["fp"] for r in subset)
        fn = sum(r["fn"] for r in subset)

        summary[str(fraction)] = {
            "positive_images": len(subset),
            "mean_precision": float(np.mean([
                r["precision"] for r in subset
            ])),
            "mean_recall": float(np.mean([
                r["recall"] for r in subset
            ])),
            "mean_dice": float(np.mean([
                r["dice"] for r in subset
            ])),
            "pooled_precision": tp / (tp + fp) if tp + fp else 0.0,
            "pooled_recall": tp / (tp + fn) if tp + fn else 0.0,
            "pooled_dice": (
                2 * tp / (2 * tp + fp + fn)
                if 2 * tp + fp + fn else 0.0
            ),
        }

    return rows, summary


def main():
    for path in [
        V3_MODEL_PATH,
        V2_SUMMARY,
        VALID,
        MASK_MANIFEST,
    ]:
        if not path.is_file():
            raise FileNotFoundError(path)

    model_hash_before = sha256_file(V3_MODEL_PATH)

    bundle = joblib.load(V3_MODEL_PATH)
    model = bundle["model"]

    if bundle.get("version") != "v3_hard_negative_mining":
        raise ValueError("Unexpected V3 model version.")

    if model.n_features_in_ != 293:
        raise ValueError("Unexpected V3 feature count.")

    if len(model.estimators_) != 120:
        raise ValueError("Unexpected V3 tree count.")

    with V2_SUMMARY.open("r", encoding="utf-8") as f:
        v2_summary = json.load(f)

    valid_rows = read_csv(VALID)
    mask_rows = read_csv(MASK_MANIFEST)

    if len(valid_rows) != 586:
        raise ValueError("Expected 586 validation images.")

    valid = {
        row["image_id"].lower(): row
        for row in valid_rows
    }

    masks = {
        row["image_id"].lower(): row
        for row in mask_rows
        if row["split"].lower() == "valid"
    }

    if set(valid) != set(masks):
        raise ValueError("Validation image/mask ID mismatch.")

    positive_count = sum(
        int(row["label"]) == 1 for row in valid_rows
    )
    negative_count = sum(
        int(row["label"]) == 0 for row in valid_rows
    )

    if positive_count != 103 or negative_count != 483:
        raise ValueError("Unexpected validation class counts.")

    output = V3_RUN / (
        "full_validation_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    output.mkdir(parents=True)

    image_ids = sorted(valid)

    probability_maps = np.zeros(
        (len(image_ids), 192, 192),
        dtype=np.float16,
    )

    all_labels = []
    all_scores = []
    image_results = []
    negative_area_rows = []
    positive_cases = []

    print("=" * 70)
    print("V3 HARD-NEGATIVE LOCALIZER: FULL VALIDATION")
    print("=" * 70)
    print("Validation images:", len(image_ids))
    print("Positive:", positive_count)
    print("Negative:", negative_count)
    print("V3 model:", V3_MODEL_PATH)

    for index, image_id in enumerate(image_ids):
        row = valid[image_id]
        mask_row = masks[image_id]
        label = int(row["label"])

        gray, mask, content = v2.load_image_and_mask(mask_row)

        context = v2.prepare_context(gray)
        probability = v2.predict_map(model, context, content)

        if probability.shape != (192, 192):
            raise ValueError(f"Unexpected map size: {image_id}")

        if not np.isfinite(probability).all():
            raise ValueError(f"Non-finite prediction: {image_id}")

        y = mask[content].astype(bool)
        scores = probability[content].astype(np.float64)

        if label == 1 and not y.any():
            raise ValueError(f"Positive mask empty: {image_id}")

        if label == 0 and y.any():
            raise ValueError(f"Negative mask has foreground: {image_id}")

        probability_maps[index] = probability.astype(np.float16)

        all_labels.append(y.astype(np.uint8))
        all_scores.append(scores)

        predicted = scores >= 0.50

        tp = int(np.sum(predicted & y))
        fp = int(np.sum(predicted & ~y))
        fn = int(np.sum(~predicted & y))

        dice = (
            2 * tp / (2 * tp + fp + fn)
            if 2 * tp + fp + fn else 0.0
        )

        pixel_auc = (
            float(roc_auc_score(y, scores))
            if y.any() and (~y).any() else None
        )

        pixel_ap = (
            float(average_precision_score(y, scores))
            if y.any() else None
        )

        mean_inside = (
            float(probability[mask].mean())
            if mask.any() else None
        )

        mean_outside = float(
            probability[content & ~mask].mean()
        )

        image_results.append({
            "image_id": row["image_id"],
            "label": label,
            "content_pixels": int(len(y)),
            "ground_truth_positive_pixels": int(y.sum()),
            "mean_probability_inside_mask": mean_inside,
            "mean_probability_outside_mask": mean_outside,
            "probability_gap_inside_minus_outside": (
                mean_inside - mean_outside
                if mean_inside is not None else None
            ),
            "predicted_positive_pixels_at_0_50": int(predicted.sum()),
            "dice_at_0_50": dice,
            "precision_at_0_50": float(
                precision_score(y, predicted, zero_division=0)
            ),
            "recall_at_0_50": float(
                recall_score(y, predicted, zero_division=0)
            ),
            "pixel_auc": pixel_auc,
            "pixel_ap": pixel_ap,
        })

        if label == 1:
            positive_cases.append({
                "image_id": row["image_id"],
                "label": label,
                "y": y,
                "scores": scores,
            })

        if label == 0:
            negative_area_rows.append({
                "image_id": row["image_id"],
                **{
                    f"predicted_area_fraction_at_{t:.2f}": float(
                        np.mean(scores >= t)
                    )
                    for t in THRESHOLDS
                },
            })

        if (index + 1) % 50 == 0 or index == 0:
            print(f"Evaluated {index + 1}/586 images")

    y_all = np.concatenate(all_labels)
    scores_all = np.concatenate(all_scores)

    if len(y_all) != len(scores_all):
        raise RuntimeError("Pixel evaluation length mismatch.")

    threshold_results = []

    for threshold in THRESHOLDS:
        predicted = scores_all >= threshold

        tp = int(np.sum(predicted & (y_all == 1)))
        fp = int(np.sum(predicted & (y_all == 0)))
        fn = int(np.sum((~predicted) & (y_all == 1)))
        tn = int(np.sum((~predicted) & (y_all == 0)))

        negative_fp_fraction = float(np.mean([
            np.mean(c["scores"] >= threshold)
            for c in [
                {
                    "scores": scores
                }
                for key, row in valid.items()
                if int(row["label"]) == 0
                for scores in [
                    # Reuse per-image probability means for the
                    # 0.50 result; full per-threshold values are
                    # computed below from the saved maps.
                    np.empty(0)
                ]
            ]
        ])) if False else None

        threshold_results.append({
            "threshold": threshold,
            "precision": float(
                precision_score(y_all, predicted, zero_division=0)
            ),
            "recall": float(
                recall_score(y_all, predicted, zero_division=0)
            ),
            "f1": float(
                f1_score(y_all, predicted, zero_division=0)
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

    topk_rows, topk_summary = calculate_topk(positive_cases)

    v2_threshold = next(
        r for r in v2_summary["threshold_metrics"]
        if abs(float(r["threshold"]) - 0.50) < 1e-9
    )

    v2_topk = v2_summary["topk_positive_image_metrics"]

    comparison = {
        "pixel_roc_auc": {
            "V2": float(v2_summary["pixel_roc_auc"]),
            "V3": float(roc_auc_score(y_all, scores_all)),
        },
        "pixel_average_precision": {
            "V2": float(v2_summary["pixel_average_precision"]),
            "V3": float(average_precision_score(y_all, scores_all)),
        },
        "dice_at_0_50": {
            "V2": float(v2_threshold["dice"]),
            "V3": float(next(
                r["dice"] for r in threshold_results
                if r["threshold"] == 0.50
            )),
        },
        "iou_at_0_50": {
            "V2": float(v2_threshold["iou"]),
            "V3": float(next(
                r["iou"] for r in threshold_results
                if r["threshold"] == 0.50
            )),
        },
        "topk_mean_dice": {
            fraction: {
                "V2": float(v2_topk[fraction]["mean_dice"]),
                "V3": float(topk_summary[fraction]["mean_dice"]),
            }
            for fraction in ["0.01", "0.02", "0.05"]
        },
        "topk_mean_precision": {
            fraction: {
                "V2": float(v2_topk[fraction]["mean_precision"]),
                "V3": float(topk_summary[fraction]["mean_precision"]),
            }
            for fraction in ["0.01", "0.02", "0.05"]
        },
        "topk_mean_recall": {
            fraction: {
                "V2": float(v2_topk[fraction]["mean_recall"]),
                "V3": float(topk_summary[fraction]["mean_recall"]),
            }
            for fraction in ["0.01", "0.02", "0.05"]
        },
    }

    maps_path = output / "v3_validation_probability_maps.npz"

    np.savez_compressed(
        maps_path,
        image_ids=np.asarray(image_ids, dtype=str),
        probability_maps=probability_maps,
    )

    write_csv(output / "per_image_metrics.csv", image_results)
    write_csv(output / "topk_positive_metrics.csv", topk_rows)
    write_csv(output / "threshold_metrics.csv", threshold_results)
    write_csv(output / "normal_image_false_positive_area.csv", negative_area_rows)

    v3_auc = float(roc_auc_score(y_all, scores_all))
    v3_ap = float(average_precision_score(y_all, scores_all))

    summary = {
        "status": "COMPLETED",
        "experiment": "rf_patch_localizer_v3_full_validation",
        "validation_images": len(image_results),
        "positive_images": positive_count,
        "negative_images": negative_count,
        "evaluated_pixels": int(len(y_all)),
        "positive_pixels": int(y_all.sum()),
        "negative_pixels": int((y_all == 0).sum()),
        "pixel_roc_auc": v3_auc,
        "pixel_average_precision": v3_ap,
        "threshold_metrics": threshold_results,
        "topk_positive_image_metrics": topk_summary,
        "mean_probability_gap_positive_images": float(np.mean([
            r["probability_gap_inside_minus_outside"]
            for r in image_results if r["label"] == 1
        ])),
        "positive_images_with_higher_inside_probability": sum(
            r["probability_gap_inside_minus_outside"] > 0
            for r in image_results if r["label"] == 1
        ),
        "v2_full_validation_comparison": comparison,
        "model_sha256": model_hash_before,
        "model_retrained": False,
        "test_data_accessed": False,
        "v2_model_modified": False,
        "image_level_rf_modified": False,
        "probability_maps": str(maps_path),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    if sha256_file(V3_MODEL_PATH) != model_hash_before:
        raise RuntimeError("V3 model changed during evaluation.")

    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("V3 FULL VALIDATION RESULTS")
    print("=" * 70)
    print("Pixel ROC-AUC:", v3_auc)
    print("Pixel AP:", v3_ap)

    print("\nTHRESHOLD RESULTS")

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
            f'Mean precision={item["mean_precision"]:.4f} | '
            f'Mean recall={item["mean_recall"]:.4f} | '
            f'Mean Dice={item["mean_dice"]:.4f}'
        )

    print("\nV2 VS V3 FULL VALIDATION")

    for metric, values in comparison.items():
        print(metric, values)

    print(
        "\nPositive images with higher inside-mask probability:",
        summary["positive_images_with_higher_inside_probability"],
        "/ 103",
    )

    print("Test data accessed: NO")
    print("V3 model modified: NO")
    print("Output:", output)
    print("=" * 70)


if __name__ == "__main__":
    main()
