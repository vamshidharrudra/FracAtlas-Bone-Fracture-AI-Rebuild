from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[2]

GRAD_DIR = (
    ROOT / "results" / "experiments"
    / "fracture_evidence_study_gradnorm_windowed_v1_retry1"
    / "windowed_gradnorm_seed_42"
)

RF_DIR = (
    ROOT / "results" / "experiments"
    / "random_forest_hog_lbp_glcm_v1"
    / "hog_glcm_statistics_oof_candidate_20261113_072605"
)

MANIFEST = ROOT / "data" / "manifests" / "split_v1_valid.csv"

OUT_DIR = (
    ROOT / "results" / "experiments"
    / "random_forest_hog_lbp_glcm_v1"
    / (
        "head_to_head_validation_comparison_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
)

EXPECTED_COUNTS = {0: 483, 1: 103}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def normalized_id(value):
    return str(value).replace("\\", "/").strip().lower()


def validate_rows(rows, name, expected_count=586):
    if len(rows) != expected_count:
        raise ValueError(
            f"{name}: expected {expected_count} rows, got {len(rows)}"
        )

    ids = [normalized_id(row["image_id"]) for row in rows]

    if len(set(ids)) != len(ids):
        raise ValueError(f"{name}: duplicate image IDs detected.")

    labels = np.asarray(
        [int(row.get("label", row.get("true_label"))) for row in rows],
        dtype=np.int64,
    )

    if not np.isin(labels, [0, 1]).all():
        raise ValueError(f"{name}: invalid labels detected.")

    counts = {
        0: int(np.sum(labels == 0)),
        1: int(np.sum(labels == 1)),
    }

    if counts != EXPECTED_COUNTS:
        raise ValueError(f"{name}: unexpected class counts {counts}")

    probabilities = np.asarray(
        [
            float(row.get("probability", row.get("fracture_score")))
            for row in rows
        ],
        dtype=np.float64,
    )

    if not np.isfinite(probabilities).all():
        raise ValueError(f"{name}: non-finite probabilities detected.")

    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError(f"{name}: probabilities outside [0, 1].")

    return ids, labels, probabilities


def calculate_metrics(y, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "average_precision": float(
            average_precision_score(y, probabilities)
        ),
        "accuracy": float(accuracy_score(y, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, predictions)
        ),
        "precision": float(
            precision_score(y, predictions, zero_division=0)
        ),
        "sensitivity": float(
            recall_score(y, predictions, zero_division=0)
        ),
        "specificity": float(
            tn / (tn + fp) if tn + fp else 0.0
        ),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def check_close(actual, expected, description, tolerance=1e-6):
    if not np.isclose(
        float(actual),
        float(expected),
        atol=tolerance,
        rtol=0,
    ):
        raise ValueError(
            f"{description} mismatch: saved={expected}, recomputed={actual}"
        )


def main():
    required = [
        MANIFEST,
        GRAD_DIR / "run_config.json",
        GRAD_DIR / "run_summary.json",
        GRAD_DIR / "validation_predictions.csv",
        GRAD_DIR / "best_checkpoint.pt",
        RF_DIR / "candidate_summary.json",
        RF_DIR / "validation_predictions_at_oof_f2_threshold.csv",
        RF_DIR / "validation_predictions_at_0_50.csv",
    ]

    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUT_DIR}")

    print("=" * 70)
    print("GRADNORM vs RANDOM FOREST — VALIDATION COMPARISON")
    print("=" * 70)

    with MANIFEST.open(
        "r", encoding="utf-8-sig", newline=""
    ) as handle:
        manifest_rows = list(csv.DictReader(handle))

    manifest_ids = [
        normalized_id(row["image_id"]) for row in manifest_rows
    ]
    manifest_labels = np.asarray(
        [int(row["label"]) for row in manifest_rows],
        dtype=np.int64,
    )

    if len(manifest_rows) != 586:
        raise ValueError("Validation manifest row count is not 586.")

    if len(set(manifest_ids)) != len(manifest_ids):
        raise ValueError("Duplicate IDs in validation manifest.")

    manifest_counts = {
        0: int(np.sum(manifest_labels == 0)),
        1: int(np.sum(manifest_labels == 1)),
    }

    if manifest_counts != EXPECTED_COUNTS:
        raise ValueError(
            f"Unexpected validation manifest counts: {manifest_counts}"
        )

    manifest_hash = sha256_file(MANIFEST)

    with (GRAD_DIR / "run_config.json").open(
        "r", encoding="utf-8"
    ) as handle:
        grad_config = json.load(handle)

    with (GRAD_DIR / "run_summary.json").open(
        "r", encoding="utf-8"
    ) as handle:
        grad_summary = json.load(handle)

    with (RF_DIR / "candidate_summary.json").open(
        "r", encoding="utf-8"
    ) as handle:
        rf_summary = json.load(handle)

    # Verify RF candidate was evaluated against this exact manifest.
    if rf_summary.get("valid_manifest_sha256", "").lower() != manifest_hash.lower():
        raise ValueError(
            "RF candidate validation manifest hash does not match current manifest."
        )

    if rf_summary.get("test_manifest_opened") is not False:
        raise ValueError("RF candidate test-data status is unexpected.")

    if rf_summary.get("test_images_loaded") is not False:
        raise ValueError("RF candidate test-image status is unexpected.")

    # Verify GradNorm checkpoint against the recorded checkpoint hash.
    checkpoint_hash = sha256_file(GRAD_DIR / "best_checkpoint.pt")

    if checkpoint_hash.lower() != grad_summary.get(
        "checkpoint_sha256", ""
    ).lower():
        raise ValueError("GradNorm checkpoint SHA-256 mismatch.")

    if grad_summary.get("status") != "COMPLETED":
        raise ValueError("GradNorm run is not marked COMPLETED.")

    if grad_summary.get("test_data_used") is not False:
        raise ValueError("GradNorm test-data status is unexpected.")

    if grad_summary.get("test_evaluation_performed") is not False:
        raise ValueError("GradNorm test-evaluation status is unexpected.")

    # Load and validate all prediction files.
    grad_rows = read_csv(GRAD_DIR / "validation_predictions.csv")
    rf_oof_rows = read_csv(
        RF_DIR / "validation_predictions_at_oof_f2_threshold.csv"
    )
    rf_050_rows = read_csv(
        RF_DIR / "validation_predictions_at_0_50.csv"
    )

    grad_ids, grad_y, grad_prob = validate_rows(
        grad_rows, "GradNorm predictions"
    )

    rf_ids, rf_y, rf_prob = validate_rows(
        rf_oof_rows, "RF OOF-threshold predictions"
    )

    rf_050_ids, rf_050_y, rf_050_prob = validate_rows(
        rf_050_rows, "RF 0.50 predictions"
    )

    # Require exact validation order and label alignment.
    for name, ids, labels in (
        ("GradNorm", grad_ids, grad_y),
        ("RF OOF", rf_ids, rf_y),
        ("RF 0.50", rf_050_ids, rf_050_y),
    ):
        if ids != manifest_ids:
            raise ValueError(
                f"{name} prediction IDs/order do not match the manifest."
            )

        if not np.array_equal(labels, manifest_labels):
            raise ValueError(
                f"{name} prediction labels do not match the manifest."
            )

    if not np.allclose(rf_prob, rf_050_prob, atol=1e-9, rtol=0):
        raise ValueError(
            "RF probabilities differ between its two saved threshold files."
        )

    if not np.array_equal(rf_y, rf_050_y):
        raise ValueError("RF prediction labels differ between files.")

    grad_threshold = float(
        grad_summary["classification_threshold"]
    )

    rf_threshold = float(
        rf_summary["oof_threshold_selection"]["locked_threshold"]
    )

    # Verify stored predicted labels.
    for index, row in enumerate(grad_rows):
        stored = int(row["predicted_at_0_5"])
        expected = int(grad_prob[index] >= grad_threshold)
        if stored != expected:
            raise ValueError(
                f"GradNorm stored prediction mismatch at row {index}."
            )

    for index, row in enumerate(rf_oof_rows):
        stored = int(row["predicted_label"])
        expected = int(rf_prob[index] >= rf_threshold)
        if stored != expected:
            raise ValueError(
                f"RF OOF stored prediction mismatch at row {index}."
            )

    # Compute descriptive validation metrics.
    grad_metrics = calculate_metrics(
        manifest_labels, grad_prob, grad_threshold
    )

    rf_native_metrics = calculate_metrics(
        manifest_labels, rf_prob, rf_threshold
    )

    rf_fixed_metrics = calculate_metrics(
        manifest_labels, rf_prob, 0.50
    )

    # Cross-check GradNorm recomputed metrics against its run summary.
    grad_saved = grad_summary["best_validation_classification"]

    check_close(
        grad_metrics["roc_auc"], grad_saved["auroc"], "GradNorm AUROC"
    )
    check_close(
        grad_metrics["average_precision"],
        grad_saved["average_precision"],
        "GradNorm AP",
    )
    check_close(
        grad_metrics["sensitivity"],
        grad_saved["sensitivity_at_0_5"],
        "GradNorm sensitivity",
    )
    check_close(
        grad_metrics["specificity"],
        grad_saved["specificity_at_0_5"],
        "GradNorm specificity",
    )

    # Compare saved predictions.
    grad_predictions = (grad_prob >= grad_threshold).astype(np.int64)
    rf_predictions = (rf_prob >= rf_threshold).astype(np.int64)

    disagreements = grad_predictions != rf_predictions

    paired_rows = []
    for index in range(len(manifest_ids)):
        paired_rows.append({
            "image_id": manifest_rows[index]["image_id"],
            "true_label": int(manifest_labels[index]),
            "gradnorm_probability": float(grad_prob[index]),
            "gradnorm_prediction": int(grad_predictions[index]),
            "rf_probability": float(rf_prob[index]),
            "rf_prediction_at_oof_threshold": int(rf_predictions[index]),
            "prediction_disagreement": bool(disagreements[index]),
        })

    OUT_DIR.mkdir(parents=True)

    with (OUT_DIR / "paired_validation_predictions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(paired_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(paired_rows)

    result_rows = [
        {
            "model": "GradNorm windowed seed 42",
            **grad_metrics,
        },
        {
            "model": "RF HOG+GLCM+statistics, OOF-F2 threshold",
            **rf_native_metrics,
        },
        {
            "model": "RF HOG+GLCM+statistics, threshold 0.50",
            **rf_fixed_metrics,
        },
    ]

    with (OUT_DIR / "head_to_head_metrics.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(result_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(result_rows)

    delta = {
        "gradnorm_minus_rf_auroc": (
            grad_metrics["roc_auc"] - rf_native_metrics["roc_auc"]
        ),
        "gradnorm_minus_rf_average_precision": (
            grad_metrics["average_precision"]
            - rf_native_metrics["average_precision"]
        ),
        "gradnorm_minus_rf_sensitivity": (
            grad_metrics["sensitivity"]
            - rf_native_metrics["sensitivity"]
        ),
        "gradnorm_minus_rf_specificity": (
            grad_metrics["specificity"]
            - rf_native_metrics["specificity"]
        ),
        "gradnorm_minus_rf_f1": (
            grad_metrics["f1"] - rf_native_metrics["f1"]
        ),
    }

    report = {
        "status": "COMPLETED",
        "analysis": "saved_prediction_head_to_head_validation_only",
        "validation_manifest_sha256": manifest_hash,
        "validation_count": len(manifest_rows),
        "validation_class_counts": {
            "negative": manifest_counts[0],
            "positive": manifest_counts[1],
        },
        "gradnorm": {
            "run_name": grad_summary["run_name"],
            "protocol_id": grad_summary["protocol_id"],
            "seed": grad_summary["seed"],
            "checkpoint_sha256_verified": checkpoint_hash,
            "threshold": grad_threshold,
            "metrics": grad_metrics,
        },
        "random_forest": {
            "experiment": rf_summary["experiment"],
            "features": rf_summary["selected_feature_count"],
            "threshold_selection": "5-fold stratified training OOF maximum F2",
            "threshold": rf_threshold,
            "metrics_at_oof_threshold": rf_native_metrics,
            "metrics_at_0_50": rf_fixed_metrics,
        },
        "paired_prediction_disagreements": int(disagreements.sum()),
        "paired_prediction_agreements": int((~disagreements).sum()),
        "metric_differences_gradnorm_minus_rf_at_native_thresholds": delta,
        "validation_manifest_and_row_alignment_verified": True,
        "gradnorm_metrics_cross_checked_against_run_summary": True,
        "test_manifest_opened": False,
        "test_images_loaded": False,
        "models_retrained": False,
        "existing_models_modified": False,
        "source_data_modified": False,
        "interpretation_warning": (
            "Descriptive same-validation comparison. Both models have "
            "validation-informed development histories, and RF feature "
            "selection used this validation set. These results are not an "
            "independent final benchmark."
        ),
    }

    (OUT_DIR / "head_to_head_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\nValidation manifest SHA-256: VERIFIED")
    print("GradNorm checkpoint SHA-256: VERIFIED")
    print("All prediction IDs and labels aligned: PASS")
    print("Validation count:", len(manifest_rows))
    print("Class counts:", manifest_counts)

    print("\n" + "=" * 70)
    print("HEAD-TO-HEAD VALIDATION RESULTS")
    print("=" * 70)

    for row in result_rows:
        print(f"\n{row['model']}")
        print(f"  Threshold:    {row['threshold']:.6f}")
        print(f"  AUROC:        {row['roc_auc']:.4f}")
        print(f"  AP:           {row['average_precision']:.4f}")
        print(f"  Sensitivity:  {row['sensitivity']:.4f}")
        print(f"  Specificity:  {row['specificity']:.4f}")
        print(f"  Precision:    {row['precision']:.4f}")
        print(f"  F1:           {row['f1']:.4f}")
        print(f"  F2:           {(
            5 * row['tp']
        ) / (
            5 * row['tp'] + 4 * row['fn'] + row['fp']
        ) if (5 * row['tp'] + 4 * row['fn'] + row['fp']) else 0:.4f}")

    print("\nGradNorm vs RF at native thresholds:")
    for name, value in delta.items():
        print(f"  {name}: {value:+.4f}")

    print("\nPrediction disagreements:", int(disagreements.sum()))
    print("Prediction agreements:", int((~disagreements).sum()))
    print("\nComparison outputs:", OUT_DIR)
    print("Models retrained: NO")
    print("Test data used: NO")
    print("Existing model files modified: NO")
    print("=" * 70)


if __name__ == "__main__":
    main()
