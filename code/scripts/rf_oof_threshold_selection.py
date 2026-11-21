from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json

import joblib
import numpy as np
import sklearn

from sklearn.ensemble import RandomForestClassifier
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
from sklearn.model_selection import StratifiedKFold


ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = ROOT / "results" / "experiments" / "random_forest_hog_lbp_glcm_v1"

TRAIN_CACHE = RUN_DIR / "train_features.npz"
VALID_CACHE = RUN_DIR / "valid_features.npz"
BASELINE_MODEL = RUN_DIR / "random_forest_model.joblib"

TRAIN_CSV = ROOT / "data" / "manifests" / "split_v1_train.csv"
VALID_CSV = ROOT / "data" / "manifests" / "split_v1_valid.csv"

OUT_DIR = RUN_DIR / (
    "hog_glcm_statistics_oof_candidate_"
    + datetime.now().strftime("%Y%m%d_%H%M%S")
)

EXPECTED_TRAIN = {0: 2252, 1: 478}
EXPECTED_VALID = {0: 483, 1: 103}

N_SPLITS = 5
SEED = 42


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path, expected_counts):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    counts = {0: 0, 1: 0}
    for row in rows:
        label = int(row["label"])
        if label not in (0, 1):
            raise ValueError(f"Invalid label in {path}")
        counts[label] += 1

    if counts != expected_counts:
        raise ValueError(
            f"Unexpected class counts in {path}: {counts}"
        )

    return rows


def load_cache(path, expected_rows):
    with np.load(path, allow_pickle=False) as data:
        X = data["X"].astype(np.float32, copy=True)
        y = data["y"].astype(np.int64, copy=True)
        ids = data["image_ids"].astype(str)
        names = data["feature_names"].astype(str)

    if X.ndim != 2 or X.shape[0] != expected_rows:
        raise ValueError(f"Unexpected feature matrix shape: {X.shape}")

    if y.shape != (expected_rows,) or ids.shape != (expected_rows,):
        raise ValueError("Feature cache row alignment is invalid.")

    if X.shape[1] != len(names):
        raise ValueError("Feature-name count mismatch.")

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


def calculate_metrics(y, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1],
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
        "f1": float(
            f1_score(y, predictions, zero_division=0)
        ),
        "f2": float(
            (5 * tp) / (5 * tp + 4 * fn + fp)
            if (5 * tp + 4 * fn + fp) else 0.0
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "predicted_positive": int(predictions.sum()),
    }


def save_predictions(path, ids, labels, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(np.int64)

    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "image_id",
            "true_label",
            "fracture_score",
            "predicted_label",
            "threshold",
        ])

        writer.writerows([
            [
                image_id,
                int(label),
                f"{float(probability):.10f}",
                int(prediction),
                f"{threshold:.10f}",
            ]
            for image_id, label, probability, prediction in zip(
                ids, labels, probabilities, predictions
            )
        ])


def main():
    required = [
        TRAIN_CACHE,
        VALID_CACHE,
        BASELINE_MODEL,
        TRAIN_CSV,
        VALID_CSV,
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUT_DIR}")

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
        raise ValueError(f"Unexpected training shape: {X_train.shape}")

    if X_valid.shape != (586, 1900):
        raise ValueError(f"Unexpected validation shape: {X_valid.shape}")

    baseline_bundle = joblib.load(BASELINE_MODEL)
    baseline_model = baseline_bundle["model"]

    if not np.array_equal(
        train_names,
        np.asarray(baseline_bundle["feature_names"], dtype=str),
    ):
        raise ValueError("Baseline model feature schema mismatch.")

    # Candidate: HOG + GLCM + pixel/regional/gradient statistics.
    # LBP is excluded.
    selected_indices = []
    group_counts = {
        "HOG": 0,
        "GLCM": 0,
        "Pixel_statistics": 0,
        "LBP_excluded": 0,
    }

    for index, feature_name in enumerate(train_names):
        name = str(feature_name).lower()

        if name.startswith("hog_"):
            selected_indices.append(index)
            group_counts["HOG"] += 1
        elif name.startswith("glcm_"):
            selected_indices.append(index)
            group_counts["GLCM"] += 1
        elif name.startswith("lbp_"):
            group_counts["LBP_excluded"] += 1
        else:
            selected_indices.append(index)
            group_counts["Pixel_statistics"] += 1

    if group_counts != {
        "HOG": 1764,
        "GLCM": 30,
        "Pixel_statistics": 96,
        "LBP_excluded": 10,
    }:
        raise ValueError(f"Unexpected feature grouping: {group_counts}")

    selected_indices = np.asarray(selected_indices, dtype=np.int64)

    if len(selected_indices) != 1890:
        raise ValueError("Expected 1890 selected features.")

    X_train_selected = X_train[:, selected_indices]
    X_valid_selected = X_valid[:, selected_indices]

    # Copy the exact hyperparameters from the original full-feature RF.
    model_parameters = baseline_model.get_params()

    print("=" * 68)
    print("RF — FIVE-FOLD TRAINING OOF THRESHOLD SELECTION")
    print("=" * 68)
    print("Training samples:", len(y_train))
    print("Validation samples:", len(y_valid))
    print("Selected features:", len(selected_indices))
    print("Feature groups:", group_counts)
    print("Train/validation separation: PASS")
    print("Test manifest: NOT OPENED")
    print("\nGenerating out-of-fold training probabilities...")

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED,
    )

    oof_probabilities = np.full(len(y_train), np.nan, dtype=np.float64)
    fold_numbers = np.zeros(len(y_train), dtype=np.int64)
    fold_results = []

    for fold_number, (fit_indices, holdout_indices) in enumerate(
        cv.split(X_train_selected, y_train),
        start=1,
    ):
        print(
            f"Fold {fold_number}/{N_SPLITS}: "
            f"fit={len(fit_indices)}, "
            f"OOF={len(holdout_indices)}"
        )

        fold_model = RandomForestClassifier(**model_parameters)

        fold_model.fit(
            X_train_selected[fit_indices],
            y_train[fit_indices],
        )

        positive_index = list(fold_model.classes_).index(1)
        fold_probabilities = fold_model.predict_proba(
            X_train_selected[holdout_indices]
        )[:, positive_index]

        oof_probabilities[holdout_indices] = fold_probabilities
        fold_numbers[holdout_indices] = fold_number

        fold_results.append({
            "fold": fold_number,
            "fit_count": int(len(fit_indices)),
            "oof_count": int(len(holdout_indices)),
            "oof_positive_count": int(
                np.sum(y_train[holdout_indices] == 1)
            ),
        })

        del fold_model

    if not np.isfinite(oof_probabilities).all():
        raise ValueError("OOF predictions are incomplete or non-finite.")

    if np.any(fold_numbers == 0):
        raise ValueError("Some training rows did not receive OOF predictions.")

    # Select threshold using training OOF predictions only.
    thresholds = np.unique(
        np.concatenate((
            oof_probabilities,
            np.asarray([0.50]),
        ))
    )

    oof_sweep = [
        calculate_metrics(y_train, oof_probabilities, float(threshold))
        for threshold in thresholds
    ]

    best_f2 = max(
        oof_sweep,
        key=lambda row: (
            row["f2"],
            row["specificity"],
            row["threshold"],
        ),
    )

    best_f1 = max(
        oof_sweep,
        key=lambda row: (
            row["f1"],
            row["specificity"],
            row["threshold"],
        ),
    )

    target_80 = [
        row for row in oof_sweep
        if row["sensitivity"] >= 0.80
    ]

    target_80_point = (
        max(target_80, key=lambda row: row["threshold"])
        if target_80 else None
    )

    locked_threshold = float(best_f2["threshold"])

    OUT_DIR.mkdir(parents=True)

    with (OUT_DIR / "training_oof_predictions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "image_id",
            "true_label",
            "oof_probability",
            "fold",
            "predicted_at_oof_f2_threshold",
        ])

        oof_predictions = (
            oof_probabilities >= locked_threshold
        ).astype(np.int64)

        writer.writerows([
            [
                train_ids[i],
                int(y_train[i]),
                f"{oof_probabilities[i]:.10f}",
                int(fold_numbers[i]),
                int(oof_predictions[i]),
            ]
            for i in range(len(y_train))
        ])

    with (OUT_DIR / "training_oof_threshold_sweep.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(oof_sweep[0].keys()),
        )
        writer.writeheader()
        writer.writerows(sorted(
            oof_sweep,
            key=lambda row: row["threshold"],
            reverse=True,
        ))

    # Fit one candidate using all training rows only.
    print("\nFitting final candidate on all training rows...")

    candidate_model = RandomForestClassifier(**model_parameters)
    candidate_model.fit(X_train_selected, y_train)

    positive_index = list(candidate_model.classes_).index(1)
    valid_probabilities = candidate_model.predict_proba(
        X_valid_selected
    )[:, positive_index]

    if not np.isfinite(valid_probabilities).all():
        raise ValueError("Validation probabilities are non-finite.")

    validation_at_050 = calculate_metrics(
        y_valid, valid_probabilities, 0.50
    )
    validation_at_oof_f2 = calculate_metrics(
        y_valid, valid_probabilities, locked_threshold
    )

    save_predictions(
        OUT_DIR / "validation_predictions_at_0_50.csv",
        valid_ids,
        y_valid,
        valid_probabilities,
        0.50,
    )
    save_predictions(
        OUT_DIR / "validation_predictions_at_oof_f2_threshold.csv",
        valid_ids,
        y_valid,
        valid_probabilities,
        locked_threshold,
    )

    candidate_bundle = {
        "model": candidate_model,
        "feature_names": train_names[selected_indices].tolist(),
        "feature_indices": selected_indices.tolist(),
        "threshold": locked_threshold,
        "threshold_selection": "5-fold stratified training OOF F2",
        "experiment": "rf_hog_glcm_statistics_oof_candidate",
        "configuration": "HOG_GLCM_statistics_without_LBP",
        "training_split": "split_v1_train",
        "validation_split": "split_v1_valid",
        "test_data_used": False,
    }

    candidate_path = OUT_DIR / "candidate_model.joblib"
    joblib.dump(candidate_bundle, candidate_path, compress=3)

    summary = {
        "experiment": "rf_hog_glcm_statistics_oof_candidate",
        "status": "COMPLETED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scikit_learn_version": sklearn.__version__,
        "train_count": len(y_train),
        "validation_count": len(y_valid),
        "train_class_counts": EXPECTED_TRAIN,
        "validation_class_counts": EXPECTED_VALID,
        "feature_group_counts": group_counts,
        "selected_feature_count": int(len(selected_indices)),
        "fold_count": N_SPLITS,
        "fold_seed": SEED,
        "random_forest_parameters": model_parameters,
        "oof_threshold_selection": {
            "criterion": "maximum F2",
            "locked_threshold": locked_threshold,
            "best_f2_point": best_f2,
            "best_f1_point": best_f1,
            "sensitivity_at_least_0_80": target_80_point,
            "threshold_selected_using_validation": False,
        },
        "training_oof_roc_auc": float(
            roc_auc_score(y_train, oof_probabilities)
        ),
        "training_oof_average_precision": float(
            average_precision_score(y_train, oof_probabilities)
        ),
        "validation_metrics_at_0_50": validation_at_050,
        "validation_metrics_at_oof_f2_threshold": validation_at_oof_f2,
        "folds": fold_results,
        "train_manifest_sha256": sha256_file(TRAIN_CSV),
        "valid_manifest_sha256": sha256_file(VALID_CSV),
        "feature_cache_reused": True,
        "source_images_reopened": False,
        "test_manifest_opened": False,
        "test_images_loaded": False,
        "existing_baseline_model_modified": False,
        "existing_checkpoints_modified": False,
        "source_data_modified": False,
        "interpretation_warning": (
            "The candidate feature configuration was selected after earlier "
            "validation comparisons. Therefore these validation results are "
            "model-selection results, not an independent final test estimate. "
            "The test split remains untouched."
        ),
    }

    (OUT_DIR / "candidate_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 68)
    print("TRAINING OOF THRESHOLD SELECTION")
    print("=" * 68)
    print(f"OOF AUROC: {summary['training_oof_roc_auc']:.4f}")
    print(f"OOF AP:    {summary['training_oof_average_precision']:.4f}")
    print(f"Best OOF F2 threshold: {locked_threshold:.6f}")
    print(
        f"OOF at selected threshold: "
        f"Sensitivity={best_f2['sensitivity']:.4f}, "
        f"Specificity={best_f2['specificity']:.4f}, "
        f"Precision={best_f2['precision']:.4f}, "
        f"F2={best_f2['f2']:.4f}"
    )

    print("\n--- Validation at fixed threshold 0.50 ---")
    for key in ("roc_auc", "average_precision", "sensitivity",
                "specificity", "precision", "f1", "f2"):
        print(f"{key}: {validation_at_050[key]:.4f}")

    print("\n--- Validation at training-OOF F2 threshold ---")
    for key in ("roc_auc", "average_precision", "sensitivity",
                "specificity", "precision", "f1", "f2"):
        print(f"{key}: {validation_at_oof_f2[key]:.4f}")

    print("\nCandidate model:", candidate_path)
    print("Results:", OUT_DIR)
    print("Threshold selected on validation: NO")
    print("Test data used: NO")
    print("Existing baseline model modified: NO")
    print("=" * 68)


if __name__ == "__main__":
    main()
