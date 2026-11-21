from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    ConfusionMatrixDisplay,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[2]

RUN_NAME = "random_forest_hog_lbp_glcm_v1"
RUN_DIR = ROOT / "results" / "experiments" / RUN_NAME

TRAIN_CSV = ROOT / "data" / "manifests" / "split_v1_train.csv"
VALID_CSV = ROOT / "data" / "manifests" / "split_v1_valid.csv"

EXPECTED_TRAIN = {0: 2252, 1: 478}
EXPECTED_VALID = {0: 483, 1: 103}

THRESHOLD = 0.50
SEED = 42
WORKERS = min(8, max(1, os.cpu_count() or 1))


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, data):
    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def read_manifest(path, expected_counts):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        rows = list(csv.DictReader(handle))

    counts = {0: 0, 1: 0}

    for row in rows:
        label = int(row["label"])
        if label not in (0, 1):
            raise ValueError(f"Invalid label: {row['image_id']}")
        counts[label] += 1

    if counts != expected_counts:
        raise ValueError(
            f"Manifest class-count mismatch: {counts}"
        )

    return rows


def load_feature_cache(path, expected_rows):
    if not path.is_file():
        raise FileNotFoundError(path)

    with np.load(path, allow_pickle=False) as data:
        X = data["X"].astype(np.float32, copy=True)
        y = data["y"].astype(np.int64, copy=True)
        ids = data["image_ids"].astype(str)
        feature_names = data["feature_names"].astype(str)

    if X.ndim != 2:
        raise ValueError(f"Invalid feature matrix: {X.shape}")

    if X.shape[0] != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} feature rows, got {X.shape[0]}"
        )

    if y.shape != (expected_rows,) or ids.shape != (expected_rows,):
        raise ValueError("Feature cache row alignment is invalid.")

    if X.shape[1] != len(feature_names):
        raise ValueError("Feature names do not match feature count.")

    if not np.isfinite(X).all():
        raise ValueError("Feature cache contains non-finite values.")

    return X, y, ids, feature_names


def verify_cache_against_manifest(ids, y, rows, split_name):
    manifest_ids = np.asarray(
        [str(row["image_id"]) for row in rows],
        dtype=str,
    )

    manifest_labels = np.asarray(
        [int(row["label"]) for row in rows],
        dtype=np.int64,
    )

    if not np.array_equal(ids, manifest_ids):
        raise ValueError(
            f"{split_name} feature-cache IDs do not match manifest order."
        )

    if not np.array_equal(y, manifest_labels):
        raise ValueError(
            f"{split_name} feature-cache labels do not match manifest."
        )


def main():
    start = time.perf_counter()

    if not RUN_DIR.is_dir():
        raise FileNotFoundError(
            f"Expected incomplete experiment directory: {RUN_DIR}"
        )

    model_path = RUN_DIR / "random_forest_model.joblib"

    if model_path.exists():
        raise FileExistsError(
            f"Model already exists; refusing to overwrite: {model_path}"
        )

    train_rows = read_manifest(TRAIN_CSV, EXPECTED_TRAIN)
    valid_rows = read_manifest(VALID_CSV, EXPECTED_VALID)

    train_ids_manifest = {
        str(row["image_id"]).replace("\\", "/").lower()
        for row in train_rows
    }
    valid_ids_manifest = {
        str(row["image_id"]).replace("\\", "/").lower()
        for row in valid_rows
    }

    if train_ids_manifest & valid_ids_manifest:
        raise ValueError("Train/validation image ID overlap detected.")

    train_hashes = {str(row["sha256"]).lower() for row in train_rows}
    valid_hashes = {str(row["sha256"]).lower() for row in valid_rows}

    if train_hashes & valid_hashes:
        raise ValueError("Train/validation content-hash overlap detected.")

    print("Loading previously extracted feature matrices...")

    X_train, y_train, train_ids, feature_names = load_feature_cache(
        RUN_DIR / "train_features.npz",
        len(train_rows),
    )

    X_valid, y_valid, valid_ids, valid_feature_names = load_feature_cache(
        RUN_DIR / "valid_features.npz",
        len(valid_rows),
    )

    verify_cache_against_manifest(
        train_ids, y_train, train_rows, "train"
    )
    verify_cache_against_manifest(
        valid_ids, y_valid, valid_rows, "valid"
    )

    if not np.array_equal(feature_names, valid_feature_names):
        raise ValueError("Train/validation feature schemas differ.")

    if X_train.shape[1] != 1900:
        raise ValueError(
            f"Expected 1900 features from this experiment, got {X_train.shape[1]}"
        )

    print("Train feature matrix:", X_train.shape)
    print("Validation feature matrix:", X_valid.shape)
    print("Cached feature and manifest alignment: PASS")
    print("Test manifest: NOT OPENED")

    # Train on training features only.
    print("\nFitting Random Forest from cached training features...")

    model = RandomForestClassifier(
        n_estimators=500,
        criterion="gini",
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        bootstrap=True,
        random_state=SEED,
        n_jobs=WORKERS,
    )

    fit_start = time.perf_counter()
    model.fit(X_train, y_train)
    training_seconds = time.perf_counter() - fit_start

    # Validation predictions only.
    print("Generating validation predictions...")

    positive_index = list(model.classes_).index(1)

    probabilities = model.predict_proba(X_valid)[:, positive_index]

    if not np.isfinite(probabilities).all():
        raise RuntimeError("Non-finite validation probabilities.")

    predictions = (probabilities >= THRESHOLD).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        y_valid,
        predictions,
        labels=[0, 1],
    ).ravel()

    metrics = {
        "sample_count": int(len(y_valid)),
        "positive_count": int((y_valid == 1).sum()),
        "negative_count": int((y_valid == 0).sum()),
        "roc_auc": float(roc_auc_score(y_valid, probabilities)),
        "average_precision": float(
            average_precision_score(y_valid, probabilities)
        ),
        "accuracy_at_0_50": float(
            accuracy_score(y_valid, predictions)
        ),
        "balanced_accuracy_at_0_50": float(
            balanced_accuracy_score(y_valid, predictions)
        ),
        "precision_at_0_50": float(
            precision_score(y_valid, predictions, zero_division=0)
        ),
        "sensitivity_at_0_50": float(
            recall_score(y_valid, predictions, zero_division=0)
        ),
        "specificity_at_0_50": float(
            tn / (tn + fp) if tn + fp else 0.0
        ),
        "f1_at_0_50": float(
            f1_score(y_valid, predictions, zero_division=0)
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": THRESHOLD,
        "threshold_tuned_on_validation": False,
        "training_seconds": float(training_seconds),
    }

    write_json(
        RUN_DIR / "validation_metrics.json",
        metrics,
    )

    # Recreate the validation-prediction CSV that failed previously.
    with (RUN_DIR / "validation_predictions.csv").open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as handle:

        writer = csv.writer(handle)

        writer.writerow([
            "image_id",
            "true_label",
            "fracture_score",
            "predicted_label_at_0_50",
        ])

        writer.writerows([
            [
                image_id,
                int(label),
                f"{float(probability):.10f}",
                int(prediction),
            ]
            for image_id, label, probability, prediction in zip(
                valid_ids,
                y_valid,
                probabilities,
                predictions,
            )
        ])

    # Feature importance.
    importance_order = np.argsort(
        model.feature_importances_
    )[::-1]

    with (RUN_DIR / "feature_importance.csv").open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as handle:

        writer = csv.writer(handle)
        writer.writerow(["rank", "feature", "importance"])

        writer.writerows([
            [
                rank,
                str(feature_names[index]),
                float(model.feature_importances_[index]),
            ]
            for rank, index in enumerate(importance_order, start=1)
        ])

    report = classification_report(
        y_valid,
        predictions,
        labels=[0, 1],
        target_names=["Non-fractured", "Fractured"],
        output_dict=True,
        zero_division=0,
    )

    write_json(
        RUN_DIR / "validation_classification_report.json",
        report,
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay.from_predictions(
        y_valid,
        predictions,
        labels=[0, 1],
        display_labels=["Non-fractured", "Fractured"],
        cmap="Blues",
        values_format="d",
        ax=ax,
        colorbar=False,
    )

    ax.set_title("Random Forest — validation confusion matrix")
    fig.tight_layout()

    fig.savefig(
        RUN_DIR / "validation_confusion_matrix.png",
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Save model and exact feature order.
    bundle = {
        "model": model,
        "feature_names": feature_names.tolist(),
        "threshold": THRESHOLD,
        "experiment": "random_forest_hog_lbp_glcm_v1",
        "feature_config": {
            "image_size": 192,
            "texture_size": 128,
            "lbp_points": 8,
            "lbp_radius": 1,
            "glcm_levels": 16,
            "glcm_distances": [1, 2, 4],
            "glcm_angles": [
                0.0,
                float(np.pi / 4),
                float(np.pi / 2),
                float(3 * np.pi / 4),
            ],
        },
    }

    joblib.dump(
        bundle,
        model_path,
        compress=3,
    )

    config = {
        "experiment": "random_forest_hog_lbp_glcm_v1",
        "status": "COMPLETED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "train_manifest_sha256": sha256_file(TRAIN_CSV),
        "valid_manifest_sha256": sha256_file(VALID_CSV),
        "train_count": len(train_rows),
        "valid_count": len(valid_rows),
        "train_class_counts": EXPECTED_TRAIN,
        "valid_class_counts": EXPECTED_VALID,
        "feature_count": int(X_train.shape[1]),
        "random_forest_parameters": model.get_params(),
        "threshold": THRESHOLD,
        "threshold_tuned_on_validation": False,
        "test_manifest_opened": False,
        "test_images_loaded": False,
        "test_evaluation_performed": False,
        "source_images_modified": False,
        "original_manifests_modified": False,
        "existing_checkpoints_modified": False,
        "feature_extraction_reused_from_existing_cache": True,
    }

    write_json(
        RUN_DIR / "experiment_config.json",
        config,
    )

    summary = {
        "experiment": "random_forest_hog_lbp_glcm_v1",
        "status": "COMPLETED",
        "train_images": len(train_rows),
        "validation_images": len(valid_rows),
        "feature_count": int(X_train.shape[1]),
        "validation_metrics": metrics,
        "training_seconds": float(training_seconds),
        "total_recovery_seconds": float(time.perf_counter() - start),
        "cached_features_reused": True,
        "test_data_used": False,
        "prior_models_modified": False,
        "source_data_modified": False,
    }

    write_json(
        RUN_DIR / "run_summary.json",
        summary,
    )

    print("\n" + "=" * 68)
    print("RANDOM FOREST BASELINE RECOVERY COMPLETED")
    print("=" * 68)

    print("Validation AUROC:", f"{metrics['roc_auc']:.4f}")
    print("Validation AP:", f"{metrics['average_precision']:.4f}")
    print("Sensitivity:", f"{metrics['sensitivity_at_0_50']:.4f}")
    print("Specificity:", f"{metrics['specificity_at_0_50']:.4f}")
    print("F1:", f"{metrics['f1_at_0_50']:.4f}")
    print("Feature count:", X_train.shape[1])
    print("Model:", model_path)
    print("Results:", RUN_DIR)
    print("Test set used: NO")
    print("Existing checkpoints modified: NO")


if __name__ == "__main__":
    main()
