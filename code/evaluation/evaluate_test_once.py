
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader


# ============================================================
# PROJECT PATHS
# ============================================================

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_ROOT.parent

import sys
sys.path.insert(0, str(CODE_ROOT))

from data.fracatlas_dataset import FracAtlasDataset
from models.model_factory import create_model


RESULTS_DIR = PROJECT_ROOT / "results"

MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"

VALIDATION_CSV = MANIFEST_DIR / "split_v1_valid.csv"
TEST_CSV = MANIFEST_DIR / "split_v1_test.csv"

SELECTION_RECORD = (
    RESULTS_DIR
    / "validation_analysis"
    / "final_model_selection_v1.json"
)

RUN_NAME = "mobilenet_frozen_full_v1"
MODEL_NAME = "mobilenet_v3_small"

OUTPUT_DIR = (
    RESULTS_DIR
    / "test_evaluation"
    / "final_test_v1"
)

BATCH_SIZE = 8
CPU_THREADS = 8

EXPECTED_TEST_COUNT = 584
EXPECTED_POSITIVE_COUNT = 102
EXPECTED_NEGATIVE_COUNT = 482

BOOTSTRAP_ITERATIONS = 2000
BOOTSTRAP_SEED = 42


# ============================================================
# FILE UTILITIES
# ============================================================

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object: {path}")

    return data


def write_json_exclusive(
    path: Path,
    data: dict[str, Any],
) -> None:
    # Exclusive creation prevents overwriting an existing record.
    with path.open(
        "x",
        encoding="utf-8",
    ) as handle:
        json.dump(
            data,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:

    if not rows:
        raise ValueError(
            f"Refusing to write an empty CSV: {path}"
        )

    columns = list(rows[0].keys())

    with path.open(
        "x",
        encoding="utf-8-sig",
        newline="",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=columns,
            extrasaction="raise",
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# ENVIRONMENT
# ============================================================

def configure_cpu() -> None:

    available = os.cpu_count() or 1
    selected = min(CPU_THREADS, available)

    torch.set_num_threads(selected)

    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    print("Available CPU threads:", available)
    print("PyTorch CPU threads:", torch.get_num_threads())
    print("Device: CPU")


# ============================================================
# PRE-TEST SELECTION VERIFICATION
# ============================================================

def verify_selection() -> dict[str, Any]:

    if not SELECTION_RECORD.is_file():
        raise FileNotFoundError(SELECTION_RECORD)

    if not VALIDATION_CSV.is_file():
        raise FileNotFoundError(VALIDATION_CSV)

    if not TEST_CSV.is_file():
        raise FileNotFoundError(TEST_CSV)

    selection = read_json(SELECTION_RECORD)

    if selection.get("status") != "FROZEN_BEFORE_TEST_ACCESS":
        raise ValueError(
            "Model selection is not frozen before test access."
        )

    if selection.get("test_data_loaded") is not False:
        raise ValueError(
            "Selection record does not confirm test data was untouched."
        )

    if selection.get("test_evaluation_performed") is not False:
        raise ValueError(
            "Selection record reports a previous test evaluation."
        )

    if selection.get("model_or_threshold_changes_after_test") != "PROHIBITED":
        raise ValueError(
            "Selection record does not prohibit post-test changes."
        )

    selected_model = selection.get("selected_model")

    if not isinstance(selected_model, dict):
        raise ValueError("Selected model details are missing.")

    if selected_model.get("run_name") != RUN_NAME:
        raise ValueError("Selected run-name mismatch.")

    if selected_model.get("model_name") != MODEL_NAME:
        raise ValueError("Selected architecture mismatch.")

    if selected_model.get("freeze_backbone") is not True:
        raise ValueError("Selected backbone is not frozen.")

    threshold = selection.get("classification_threshold")

    if (
        not isinstance(threshold, (int, float))
        or not np.isfinite(float(threshold))
        or not 0.0 <= float(threshold) <= 1.0
    ):
        raise ValueError("Invalid frozen classification threshold.")

    validation_hash = sha256_file(VALIDATION_CSV)

    expected_validation_hash = (
        selection.get("validation_provenance", {})
        .get("csv_sha256")
    )

    if validation_hash != expected_validation_hash:
        raise ValueError(
            "Validation split hash differs from the frozen "
            "selection record."
        )

    checkpoint_path = Path(
        selected_model.get("checkpoint_path", "")
    )

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    checkpoint_hash = sha256_file(checkpoint_path)

    if checkpoint_hash != selected_model.get("checkpoint_sha256"):
        raise ValueError(
            "Selected checkpoint SHA-256 mismatch."
        )

    run_dir = RESULTS_DIR / "experiments" / RUN_NAME

    config = read_json(run_dir / "run_config.json")
    run_summary = read_json(run_dir / "run_summary.json")

    if config.get("run_name") != RUN_NAME:
        raise ValueError("Training run configuration mismatch.")

    if config.get("model") != MODEL_NAME:
        raise ValueError("Training architecture mismatch.")

    if config.get("freeze_backbone") is not True:
        raise ValueError("Training configuration is not frozen.")

    if config.get("image_size") != 224:
        raise ValueError("Unexpected training image size.")

    if config.get("validation_data_sha256") != validation_hash:
        raise ValueError(
            "Training run validation provenance mismatch."
        )

    if config.get("test_data_loaded") is not False:
        raise ValueError(
            "Training configuration reports test data loaded."
        )

    if config.get("test_evaluation_performed") is not False:
        raise ValueError(
            "Training configuration reports test evaluation."
        )

    if run_summary.get("status") != "COMPLETED":
        raise ValueError("Selected training run is not completed.")

    if run_summary.get("best_epoch") != selected_model.get("best_epoch"):
        raise ValueError("Selected best-epoch record mismatch.")

    print("\nFrozen model selection verified.")
    print("Run:", RUN_NAME)
    print("Best epoch:", selected_model.get("best_epoch"))
    print("Threshold:", f"{float(threshold):.8f}")
    print("Checkpoint SHA-256:", checkpoint_hash)
    print("Validation SHA-256:", validation_hash)

    return {
        "selection": selection,
        "threshold": float(threshold),
        "checkpoint_path": checkpoint_path,
        "checkpoint_sha256": checkpoint_hash,
        "validation_sha256": validation_hash,
        "run_config": config,
    }


# ============================================================
# MODEL LOADING
# ============================================================

def load_selected_model(
    verified: dict[str, Any],
) -> torch.nn.Module:

    checkpoint_path = verified["checkpoint_path"]

    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
        )

    if not isinstance(checkpoint, dict):
        raise ValueError("Invalid checkpoint structure.")

    if checkpoint.get("model_name") != MODEL_NAME:
        raise ValueError("Checkpoint model-name mismatch.")

    checkpoint_config = checkpoint.get("run_config")

    if not isinstance(checkpoint_config, dict):
        raise ValueError("Checkpoint run configuration missing.")

    if checkpoint_config.get("run_name") != RUN_NAME:
        raise ValueError("Checkpoint run-name mismatch.")

    if (
        checkpoint_config.get("validation_data_sha256")
        != verified["validation_sha256"]
    ):
        raise ValueError(
            "Checkpoint validation provenance mismatch."
        )

    state_dict = checkpoint.get("model_state_dict")

    if not isinstance(state_dict, dict):
        raise ValueError("Checkpoint model state is missing.")

    model = create_model(
        model_name=MODEL_NAME,
        pretrained=False,
        freeze_backbone=True,
    )

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model.eval()

    return model


# ============================================================
# TEST METRICS — FIXED THRESHOLD ONLY
# ============================================================

def calculate_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:

    y_pred = (
        y_prob >= threshold
    ).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    return {
        "sample_count": int(len(y_true)),
        "positive_count": int(np.sum(y_true == 1)),
        "negative_count": int(np.sum(y_true == 0)),
        "threshold": float(threshold),

        "roc_auc": float(
            roc_auc_score(y_true, y_prob)
        ),

        "average_precision": float(
            average_precision_score(y_true, y_prob)
        ),

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),

        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "sensitivity": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "specificity": float(
            tn / (tn + fp)
            if (tn + fp) > 0
            else 0.0
        ),

        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


# ============================================================
# STRATIFIED BOOTSTRAP CONFIDENCE INTERVALS
# ============================================================

def bootstrap_confidence_intervals(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:

    rng = np.random.default_rng(BOOTSTRAP_SEED)

    positive_indices = np.flatnonzero(y_true == 1)
    negative_indices = np.flatnonzero(y_true == 0)

    if len(positive_indices) == 0 or len(negative_indices) == 0:
        raise ValueError(
            "Bootstrap requires both test classes."
        )

    metric_names = [
        "roc_auc",
        "average_precision",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "sensitivity",
        "specificity",
        "f1",
    ]

    samples = {
        name: []
        for name in metric_names
    }

    for iteration in range(BOOTSTRAP_ITERATIONS):

        sampled_positive = rng.choice(
            positive_indices,
            size=len(positive_indices),
            replace=True,
        )

        sampled_negative = rng.choice(
            negative_indices,
            size=len(negative_indices),
            replace=True,
        )

        sampled_indices = np.concatenate(
            [
                sampled_positive,
                sampled_negative,
            ]
        )

        bootstrap_y = y_true[sampled_indices]
        bootstrap_prob = y_prob[sampled_indices]

        metrics = calculate_metrics(
            bootstrap_y,
            bootstrap_prob,
            threshold,
        )

        for name in metric_names:
            samples[name].append(metrics[name])

    intervals = {}

    for name, values in samples.items():

        lower, upper = np.percentile(
            np.asarray(values, dtype=np.float64),
            [2.5, 97.5],
        )

        intervals[name] = {
            "lower_95_percent": float(lower),
            "upper_95_percent": float(upper),
        }

    return {
        "method": "Stratified percentile bootstrap",
        "iterations": BOOTSTRAP_ITERATIONS,
        "random_seed": BOOTSTRAP_SEED,
        "class_sampling": (
            "Positive and negative test observations sampled "
            "independently with replacement, retaining their "
            "original class counts."
        ),
        "confidence_level": 0.95,
        "intervals": intervals,
    }


# ============================================================
# TEST INFERENCE — ONE PASS
# ============================================================

@torch.inference_mode()
def predict_test_once(
    model: torch.nn.Module,
    loader: DataLoader,
) -> tuple[list[str], list[int], list[float]]:

    image_ids: list[str] = []
    labels: list[int] = []
    probabilities: list[float] = []

    model.eval()

    total_batches = len(loader)
    start_time = time.perf_counter()

    print("\nStarting the single test inference pass.")
    print("Test batches:", total_batches)

    for batch_index, batch in enumerate(loader, start=1):

        images = batch["image"]
        batch_labels = batch["label"]
        batch_ids = list(batch["image_id"])

        logits = model(images).squeeze(1)
        batch_probabilities = torch.sigmoid(logits)

        if not torch.isfinite(batch_probabilities).all():
            raise RuntimeError(
                f"Non-finite test probabilities in batch {batch_index}."
            )

        image_ids.extend(batch_ids)

        labels.extend(
            batch_labels.numpy().astype(int).tolist()
        )

        probabilities.extend(
            batch_probabilities.numpy().astype(float).tolist()
        )

        if batch_index == 1 or batch_index % 25 == 0:
            elapsed = time.perf_counter() - start_time

            print(
                f"Test batch {batch_index}/{total_batches} "
                f"| elapsed {elapsed:.1f}s"
            )

    if not image_ids:
        raise RuntimeError("No test predictions were generated.")

    if not (
        len(image_ids)
        == len(labels)
        == len(probabilities)
    ):
        raise RuntimeError("Test prediction length mismatch.")

    if len(set(image_ids)) != len(image_ids):
        raise RuntimeError("Duplicate test image IDs detected.")

    return image_ids, labels, probabilities


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print("=" * 76)
    print("FRACATLAS FINAL ONE-TIME TEST EVALUATION")
    print("=" * 76)

    print("Python:", platform.python_version())
    print("PyTorch:", torch.__version__)

    # --------------------------------------------------------
    # PRE-TEST VERIFICATION
    # --------------------------------------------------------

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            "The final test evaluation directory already exists. "
            "The test script will not run again or overwrite it:\n"
            f"{OUTPUT_DIR}"
        )

    verified = verify_selection()

    model = load_selected_model(verified)

    # --------------------------------------------------------
    # BEGIN ONE-TIME TEST ACCESS
    # --------------------------------------------------------

    # Create the output directory and immutable start marker
    # before reading the test CSV or loading any test image.
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    access_marker = {
        "status": "TEST_ACCESS_STARTED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": RUN_NAME,
        "model_name": MODEL_NAME,
        "threshold": verified["threshold"],
        "checkpoint_sha256": verified["checkpoint_sha256"],
        "selection_record_sha256": sha256_file(SELECTION_RECORD),
        "test_csv_path": str(TEST_CSV),
        "test_csv_sha256": None,
        "test_inference_completed": False,
        "note": (
            "This marker is created before reading test CSV content "
            "or test images. Do not rerun the evaluation if this "
            "directory exists."
        ),
    }

    write_json_exclusive(
        OUTPUT_DIR / "test_access_started.json",
        access_marker,
    )

    print("\nOne-time test access marker created.")
    print("Output directory:", OUTPUT_DIR)

    # --------------------------------------------------------
    # TEST CSV AND DATASET
    # --------------------------------------------------------

    test_hash = sha256_file(TEST_CSV)

    print("\nTest split SHA-256:", test_hash)

    validation_rows = read_json(SELECTION_RECORD)

    validation_hash_recorded = (
        validation_rows["validation_provenance"]["csv_sha256"]
    )

    if validation_hash_recorded != verified["validation_sha256"]:
        raise RuntimeError("Validation provenance changed.")

    test_dataset = FracAtlasDataset(
        csv_path=TEST_CSV,
        image_size=224,
        augment=False,
        expected_split="test",
    )

    labels_from_csv = [
        int(row["label"])
        for row in test_dataset.records
    ]

    test_ids_from_csv = [
        str(row["image_id_normalized"]).strip().casefold()
        for row in test_dataset.records
    ]

    positive_count = sum(labels_from_csv)
    negative_count = len(labels_from_csv) - positive_count

    if len(test_dataset) != EXPECTED_TEST_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_TEST_COUNT} test images, "
            f"found {len(test_dataset)}."
        )

    if positive_count != EXPECTED_POSITIVE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_POSITIVE_COUNT} positive test images, "
            f"found {positive_count}."
        )

    if negative_count != EXPECTED_NEGATIVE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_NEGATIVE_COUNT} negative test images, "
            f"found {negative_count}."
        )

    if len(set(test_ids_from_csv)) != len(test_ids_from_csv):
        raise ValueError("Duplicate test image IDs in test CSV.")

    print("\nTest dataset verified:")
    print("Total images:", len(test_dataset))
    print("Fractured:", positive_count)
    print("Non-fractured:", negative_count)

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )

    # --------------------------------------------------------
    # SINGLE TEST INFERENCE PASS
    # --------------------------------------------------------

    image_ids, labels, probabilities = predict_test_once(
        model=model,
        loader=test_loader,
    )

    del model

    if image_ids != test_ids_from_csv:
        raise RuntimeError(
            "Test prediction IDs do not match the test CSV order."
        )

    if labels != labels_from_csv:
        raise RuntimeError(
            "Test prediction labels do not match the test CSV."
        )

    y_true = np.asarray(labels, dtype=np.int64)
    y_prob = np.asarray(probabilities, dtype=np.float64)

    threshold = verified["threshold"]

    # --------------------------------------------------------
    # FINAL TEST METRICS — THRESHOLD IS FIXED
    # --------------------------------------------------------

    metrics = calculate_metrics(
        y_true,
        y_prob,
        threshold,
    )

    confidence_intervals = bootstrap_confidence_intervals(
        y_true,
        y_prob,
        threshold,
    )

    # --------------------------------------------------------
    # SAVE PER-IMAGE PREDICTIONS
    # --------------------------------------------------------

    y_pred = (
        y_prob >= threshold
    ).astype(np.int64)

    prediction_rows = []

    for index, image_id in enumerate(image_ids):

        prediction_rows.append(
            {
                "image_id": image_id,
                "true_label": int(y_true[index]),
                "fracture_probability": float(y_prob[index]),
                "predicted_label": int(y_pred[index]),
                "threshold": float(threshold),
            }
        )

    write_csv(
        OUTPUT_DIR / "test_predictions.csv",
        prediction_rows,
    )

    # --------------------------------------------------------
    # SAVE ROC CURVE DATA
    # --------------------------------------------------------

    fpr, tpr, roc_thresholds = roc_curve(
        y_true,
        y_prob,
    )

    roc_rows = []

    for index in range(len(fpr)):
        roc_rows.append(
            {
                "false_positive_rate": float(fpr[index]),
                "true_positive_rate": float(tpr[index]),
                "threshold": float(roc_thresholds[index]),
            }
        )

    write_csv(
        OUTPUT_DIR / "test_roc_curve.csv",
        roc_rows,
    )

    # --------------------------------------------------------
    # SAVE PRECISION-RECALL CURVE DATA
    # --------------------------------------------------------

    precision_values, recall_values, pr_thresholds = (
        precision_recall_curve(
            y_true,
            y_prob,
        )
    )

    pr_rows = []

    for index in range(len(precision_values)):

        curve_threshold = (
            float(pr_thresholds[index])
            if index < len(pr_thresholds)
            else None
        )

        pr_rows.append(
            {
                "precision": float(precision_values[index]),
                "recall": float(recall_values[index]),
                "threshold": curve_threshold,
            }
        )

    write_csv(
        OUTPUT_DIR / "test_precision_recall_curve.csv",
        pr_rows,
    )

    # --------------------------------------------------------
    # SAVE CONFUSION MATRIX
    # --------------------------------------------------------

    tn = metrics["true_negative"]
    fp = metrics["false_positive"]
    fn = metrics["false_negative"]
    tp = metrics["true_positive"]

    confusion_rows = [
        {
            "true_label": 0,
            "predicted_0": tn,
            "predicted_1": fp,
        },
        {
            "true_label": 1,
            "predicted_0": fn,
            "predicted_1": tp,
        },
    ]

    write_csv(
        OUTPUT_DIR / "test_confusion_matrix.csv",
        confusion_rows,
    )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    summary = {
        "status": "COMPLETED",
        "evaluation_name": "final_test_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),

        "environment": {
            "python_version": platform.python_version(),
            "pytorch_version": torch.__version__,
            "device": "cpu",
            "cpu_threads": torch.get_num_threads(),
        },

        "selected_model": {
            "run_name": RUN_NAME,
            "model_name": MODEL_NAME,
            "freeze_backbone": True,
            "best_epoch": 10,
            "checkpoint_path": str(
                verified["checkpoint_path"]
            ),
            "checkpoint_sha256": (
                verified["checkpoint_sha256"]
            ),
        },

        "threshold": {
            "value": float(threshold),
            "source": (
                "Frozen validation calibration record; "
                "not selected or changed using test data."
            ),
            "test_threshold_tuning_performed": False,
        },

        "test_data": {
            "csv_path": str(TEST_CSV),
            "csv_sha256": test_hash,
            "sample_count": len(test_dataset),
            "positive_count": positive_count,
            "negative_count": negative_count,
            "augmentation": "None",
            "preprocessing": (
                "RGB conversion, aspect-ratio-preserving resize, "
                "square padding to 224x224, ImageNet normalization."
            ),
        },

        "metrics": metrics,
        "confidence_intervals": confidence_intervals,

        "confusion_matrix_layout": {
            "rows": "True labels [0, 1]",
            "columns": "Predicted labels [0, 1]",
            "values": [
                [tn, fp],
                [fn, tp],
            ],
        },

        "test_evaluation_policy": {
            "test_evaluation_performed_once": True,
            "test_threshold_tuning_performed": False,
            "model_selection_after_test": False,
            "threshold_changes_after_test": False,
            "test_results_used_for_model_selection": False,
        },

        "outputs": [
            "test_access_started.json",
            "test_predictions.csv",
            "test_roc_curve.csv",
            "test_precision_recall_curve.csv",
            "test_confusion_matrix.csv",
            "test_evaluation_summary.json",
        ],
    }

    write_json_exclusive(
        OUTPUT_DIR / "test_evaluation_summary.json",
        summary,
    )

    # --------------------------------------------------------
    # COMPLETION
    # --------------------------------------------------------

    print("\n" + "=" * 76)
    print("FINAL TEST EVALUATION COMPLETED")
    print("=" * 76)

    print("\nSelected model:", RUN_NAME)
    print("Fixed threshold:", f"{threshold:.8f}")
    print("Test samples:", metrics["sample_count"])

    print("\nFinal test metrics:")
    for name in [
        "roc_auc",
        "average_precision",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "sensitivity",
        "specificity",
        "f1",
    ]:
        print(f"{name}: {metrics[name]:.6f}")

    print("\nConfusion matrix:")
    print("[[TN, FP], [FN, TP]]")
    print([[tn, fp], [fn, tp]])

    print("\n95% bootstrap confidence intervals:")
    for name, interval in confidence_intervals["intervals"].items():
        print(
            f"{name}: "
            f"[{interval['lower_95_percent']:.6f}, "
            f"{interval['upper_95_percent']:.6f}]"
        )

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nTest evaluation completed.")
    print("Test threshold tuning: NO")
    print("Model selection after test: NO")
    print("Training performed: NO")
    print("Existing checkpoints modified: NO")


if __name__ == "__main__":
    configure_cpu()
    main()
