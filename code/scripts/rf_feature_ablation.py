from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import os

import joblib
import numpy as np
import sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = ROOT / "results" / "experiments" / "random_forest_hog_lbp_glcm_v1"

TRAIN_CACHE = RUN_DIR / "train_features.npz"
VALID_CACHE = RUN_DIR / "valid_features.npz"
MODEL_PATH = RUN_DIR / "random_forest_model.joblib"

TRAIN_CSV = ROOT / "data" / "manifests" / "split_v1_train.csv"
VALID_CSV = ROOT / "data" / "manifests" / "split_v1_valid.csv"

OUT_DIR = RUN_DIR / (
    "feature_ablation_validation_only_"
    + datetime.now().strftime("%Y%m%d_%H%M%S")
)

EXPECTED_TRAIN = {0: 2252, 1: 478}
EXPECTED_VALID = {0: 483, 1: 103}
THRESHOLD = 0.50


def read_manifest(path, expected_counts):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    counts = {0: 0, 1: 0}
    for row in rows:
        label = int(row["label"])
        if label not in (0, 1):
            raise ValueError(f"Invalid label in {path}: {row}")
        counts[label] += 1

    if counts != expected_counts:
        raise ValueError(
            f"Unexpected class counts in {path}: {counts}"
        )

    return rows


def load_cache(path, expected_rows):
    if not path.is_file():
        raise FileNotFoundError(path)

    with np.load(path, allow_pickle=False) as data:
        X = data["X"].astype(np.float32, copy=True)
        y = data["y"].astype(np.int64, copy=True)
        ids = data["image_ids"].astype(str)
        names = data["feature_names"].astype(str)

    if X.ndim != 2:
        raise ValueError(f"Invalid matrix shape: {X.shape}")

    if X.shape[0] != expected_rows or len(y) != expected_rows:
        raise ValueError(f"Unexpected row count in {path}: {X.shape}")

    if ids.shape != (expected_rows,):
        raise ValueError("Image-ID alignment is invalid.")

    if X.shape[1] != len(names):
        raise ValueError("Feature-name count does not match matrix.")

    if not np.isfinite(X).all():
        raise ValueError("Feature matrix contains non-finite values.")

    return X, y, ids, names


def verify_cache(ids, labels, rows, split_name):
    manifest_ids = np.asarray(
        [str(row["image_id"]) for row in rows],
        dtype=str,
    )
    manifest_labels = np.asarray(
        [int(row["label"]) for row in rows],
        dtype=np.int64,
    )

    if not np.array_equal(ids, manifest_ids):
        raise ValueError(f"{split_name} IDs do not match manifest order.")

    if not np.array_equal(labels, manifest_labels):
        raise ValueError(f"{split_name} labels do not match manifest.")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def calculate_metrics(y, probabilities):
    predictions = (probabilities >= THRESHOLD).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "average_precision": float(average_precision_score(y, probabilities)),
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
        "f1": float(
            f1_score(y, predictions, zero_division=0)
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": THRESHOLD,
        "threshold_tuned_on_validation": False,
    }


def save_predictions(path, ids, labels, probabilities):
    predictions = (probabilities >= THRESHOLD).astype(np.int64)

    with path.open("w", encoding="utf-8-sig", newline="") as handle:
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
                ids, labels, probabilities, predictions
            )
        ])


def main():
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUT_DIR}")

    for path in (
        TRAIN_CACHE, VALID_CACHE, MODEL_PATH, TRAIN_CSV, VALID_CSV
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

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
        raise ValueError("Train/validation ID overlap detected.")

    train_hashes = {str(row["sha256"]).lower() for row in train_rows}
    valid_hashes = {str(row["sha256"]).lower() for row in valid_rows}

    if train_hashes & valid_hashes:
        raise ValueError("Train/validation content-hash overlap detected.")

    X_train, y_train, train_ids, train_names = load_cache(
        TRAIN_CACHE, 2730
    )
    X_valid, y_valid, valid_ids, valid_names = load_cache(
        VALID_CACHE, 586
    )

    verify_cache(train_ids, y_train, train_rows, "Training")
    verify_cache(valid_ids, y_valid, valid_rows, "Validation")

    if not np.array_equal(train_names, valid_names):
        raise ValueError("Train/validation feature schemas differ.")

    if X_train.shape != (2730, 1900):
        raise ValueError(f"Unexpected training feature shape: {X_train.shape}")

    if X_valid.shape != (586, 1900):
        raise ValueError(f"Unexpected validation feature shape: {X_valid.shape}")

    existing_bundle = joblib.load(MODEL_PATH)
    existing_model = existing_bundle["model"]

    feature_names = train_names
    existing_feature_names = np.asarray(
        existing_bundle["feature_names"],
        dtype=str,
    )

    if not np.array_equal(feature_names, existing_feature_names):
        raise ValueError("Existing model feature schema does not match caches.")

    if existing_model.n_features_in_ != X_train.shape[1]:
        raise ValueError("Existing model input dimension mismatch.")

    groups = {
        "HOG": [],
        "GLCM": [],
        "Pixel_statistics": [],
        "LBP": [],
    }

    for index, name in enumerate(feature_names):
        name = str(name).lower()

        if name.startswith("hog_"):
            groups["HOG"].append(index)
        elif name.startswith("glcm_"):
            groups["GLCM"].append(index)
        elif name.startswith("lbp_"):
            groups["LBP"].append(index)
        else:
            groups["Pixel_statistics"].append(index)

    expected_group_counts = {
        "HOG": 1764,
        "GLCM": 30,
        "Pixel_statistics": 96,
        "LBP": 10,
    }

    actual_group_counts = {
        key: len(value) for key, value in groups.items()
    }

    if actual_group_counts != expected_group_counts:
        raise ValueError(
            f"Unexpected feature grouping: {actual_group_counts}"
        )

    configurations = {
        "HOG_only": groups["HOG"],
        "HOG_GLCM": groups["HOG"] + groups["GLCM"],
        "HOG_GLCM_statistics": (
            groups["HOG"]
            + groups["GLCM"]
            + groups["Pixel_statistics"]
        ),
        "GLCM_statistics_no_HOG": (
            groups["GLCM"] + groups["Pixel_statistics"]
        ),
    }

    OUT_DIR.mkdir(parents=True)

    print("=" * 68)
    print("RANDOM FOREST — FEATURE ABLATION")
    print("=" * 68)
    print("Training samples:", len(y_train))
    print("Validation samples:", len(y_valid))
    print("Original features:", X_train.shape[1])
    print("Feature grouping:", actual_group_counts)
    print("Train/validation separation: PASS")
    print("Test manifest: NOT OPENED")
    print("\nRandom Forest parameters copied from the existing baseline.")

    model_parameters = existing_model.get_params()
    positive_index = list(existing_model.classes_).index(1)

    results = []

    # Existing full-feature model is the reference. It is not refitted.
    print("\nEvaluating existing full-feature reference...")

    full_probabilities = existing_model.predict_proba(
        X_valid
    )[:, positive_index]

    full_metrics = calculate_metrics(y_valid, full_probabilities)

    results.append({
        "configuration": "Full_existing_reference",
        "feature_count": X_train.shape[1],
        **full_metrics,
    })

    save_predictions(
        OUT_DIR / "predictions_Full_existing_reference.csv",
        valid_ids,
        y_valid,
        full_probabilities,
    )

    # New ablation models: fit using training rows only.
    for config_name, indices in configurations.items():
        print(
            f"\nTraining {config_name}: "
            f"{len(indices)} features..."
        )

        selected = np.asarray(indices, dtype=np.int64)

        model = RandomForestClassifier(**model_parameters)
        model.fit(X_train[:, selected], y_train)

        probabilities = model.predict_proba(
            X_valid[:, selected]
        )[:, list(model.classes_).index(1)]

        metrics = calculate_metrics(y_valid, probabilities)

        results.append({
            "configuration": config_name,
            "feature_count": len(indices),
            **metrics,
        })

        save_predictions(
            OUT_DIR / f"predictions_{config_name}.csv",
            valid_ids,
            y_valid,
            probabilities,
        )

        bundle = {
            "model": model,
            "feature_names": feature_names[selected].tolist(),
            "feature_indices": selected.tolist(),
            "threshold": THRESHOLD,
            "experiment": "random_forest_feature_ablation_validation_only",
            "configuration": config_name,
            "training_split": "split_v1_train",
            "validation_split": "split_v1_valid",
            "test_data_used": False,
        }

        joblib.dump(
            bundle,
            OUT_DIR / f"model_{config_name}.joblib",
            compress=3,
        )

        del model

    # Save comparison table.
    with (OUT_DIR / "feature_ablation_metrics.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(results)

    summary = {
        "experiment": "random_forest_feature_ablation",
        "status": "COMPLETED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python_sklearn_version": sklearn.__version__,
        "train_count": len(y_train),
        "validation_count": len(y_valid),
        "train_class_counts": EXPECTED_TRAIN,
        "validation_class_counts": EXPECTED_VALID,
        "feature_group_counts": actual_group_counts,
        "random_forest_parameters": model_parameters,
        "threshold": THRESHOLD,
        "threshold_tuned_on_validation": False,
        "results": results,
        "train_manifest_sha256": sha256_file(TRAIN_CSV),
        "valid_manifest_sha256": sha256_file(VALID_CSV),
        "feature_cache_reused": True,
        "source_images_reopened": False,
        "test_manifest_opened": False,
        "test_images_loaded": False,
        "existing_model_modified": False,
        "existing_checkpoints_modified": False,
        "source_data_modified": False,
    }

    (OUT_DIR / "feature_ablation_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 68)
    print("FEATURE ABLATION RESULTS — VALIDATION")
    print("=" * 68)

    for row in results:
        print(
            f"\n{row['configuration']} "
            f"({row['feature_count']} features)"
            f"\n  AUROC:       {row['roc_auc']:.4f}"
            f"\n  AP:          {row['average_precision']:.4f}"
            f"\n  Sensitivity: {row['sensitivity']:.4f}"
            f"\n  Specificity: {row['specificity']:.4f}"
            f"\n  Precision:   {row['precision']:.4f}"
            f"\n  F1:          {row['f1']:.4f}"
        )

    print("\nResults:", OUT_DIR)
    print("Existing reference model modified: NO")
    print("Test data used: NO")
    print("Source images modified: NO")
    print("=" * 68)


if __name__ == "__main__":
    main()
