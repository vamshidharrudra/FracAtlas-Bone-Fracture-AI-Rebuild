
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader


# ============================================================
# PROJECT PATHS
# ============================================================

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_ROOT.parent

sys.path.insert(0, str(CODE_ROOT))

from data.fracatlas_dataset import FracAtlasDataset
from models.model_factory import create_model


MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"
EXPERIMENT_ROOT = PROJECT_ROOT / "results" / "experiments"

VALID_CSV = MANIFEST_DIR / "split_v1_valid.csv"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "validation_analysis"
    / "validation_calibration_v1"
)

RUNS = [
    {
        "run_name": "mobilenet_frozen_full_v1",
        "model_name": "mobilenet_v3_small",
    },
    {
        "run_name": "resnet18_frozen_full_v1",
        "model_name": "resnet18",
    },
    {
        "run_name": "mobilenet_finetuned_full_v1",
        "model_name": "mobilenet_v3_small",
    },
]

BATCH_SIZE = 8
CPU_THREADS = 8

EXPECTED_VALIDATION_COUNT = 586
EXPECTED_POSITIVE_COUNT = 103
EXPECTED_NEGATIVE_COUNT = 483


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


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")

    columns = list(rows[0].keys())

    with path.open(
        "w",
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
# RUN AND CHECKPOINT VALIDATION
# ============================================================

def load_and_validate_run(
    run_name: str,
    expected_model_name: str,
    validation_hash: str,
) -> dict[str, Any]:

    run_dir = EXPERIMENT_ROOT / run_name

    config_path = run_dir / "run_config.json"
    summary_path = run_dir / "run_summary.json"
    checkpoint_path = run_dir / "best_checkpoint.pt"

    config = read_json(config_path)
    summary = read_json(summary_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    if config.get("run_name") != run_name:
        raise ValueError(
            f"Run-name mismatch in configuration: {run_name}"
        )

    if config.get("run_type") != "FULL_TRAINING_EXPERIMENT":
        raise ValueError(
            f"{run_name} is not recorded as a full experiment."
        )

    if config.get("model") != expected_model_name:
        raise ValueError(
            f"Model mismatch in configuration for {run_name}: "
            f"{config.get('model')}"
        )

    if config.get("validation_data_sha256") != validation_hash:
        raise ValueError(
            f"Validation split SHA-256 mismatch for {run_name}. "
            "The checkpoint was not trained against the current "
            "validation CSV. Stopping without inference."
        )

    if config.get("test_data_loaded") is not False:
        raise ValueError(
            f"Unexpected test-data status in {run_name}."
        )

    if config.get("test_evaluation_performed") is not False:
        raise ValueError(
            f"Unexpected test-evaluation status in {run_name}."
        )

    if summary.get("status") != "COMPLETED":
        raise ValueError(
            f"Training run is not marked COMPLETED: {run_name}"
        )

    if summary.get("run_name") != run_name:
        raise ValueError(
            f"Run summary name mismatch: {run_name}"
        )

    if summary.get("model") != expected_model_name:
        raise ValueError(
            f"Run summary model mismatch: {run_name}"
        )

    if summary.get("test_data_loaded") is not False:
        raise ValueError(
            f"Run summary reports test data loaded: {run_name}"
        )

    if summary.get("test_evaluation_performed") is not False:
        raise ValueError(
            f"Run summary reports test evaluation: {run_name}"
        )

    image_size = int(config.get("image_size", 0))

    if image_size != 224:
        raise ValueError(
            f"Unexpected image size for {run_name}: {image_size}"
        )

    checkpoint_sha256 = sha256_file(checkpoint_path)

    print(f"\nValidated run: {run_name}")
    print("Model:", expected_model_name)
    print("Best epoch:", summary.get("best_epoch"))
    print("Checkpoint SHA-256:", checkpoint_sha256)

    return {
        "run_name": run_name,
        "model_name": expected_model_name,
        "run_dir": run_dir,
        "config": config,
        "summary": summary,
        "checkpoint_path": checkpoint_path,
        "checkpoint_sha256": checkpoint_sha256,
        "image_size": image_size,
    }


# ============================================================
# CHECKPOINT LOADING
# ============================================================

def load_model(
    run_info: dict[str, Any],
) -> torch.nn.Module:

    checkpoint_path = run_info["checkpoint_path"]
    config = run_info["config"]
    model_name = run_info["model_name"]

    # These are our own local checkpoints produced by train_model.py.
    # pretrained=False avoids unnecessary ImageNet initialization:
    # the checkpoint contains the complete trained model state.
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        # Compatibility fallback for PyTorch versions without
        # the weights_only parameter.
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
        )

    if not isinstance(checkpoint, dict):
        raise ValueError(
            f"Invalid checkpoint structure: {checkpoint_path}"
        )

    if checkpoint.get("model_name") != model_name:
        raise ValueError(
            f"Checkpoint architecture mismatch: {checkpoint_path}"
        )

    checkpoint_config = checkpoint.get("run_config")

    if not isinstance(checkpoint_config, dict):
        raise ValueError(
            f"Checkpoint run configuration missing: {checkpoint_path}"
        )

    if checkpoint_config.get("run_name") != run_info["run_name"]:
        raise ValueError(
            f"Checkpoint run-name mismatch: {checkpoint_path}"
        )

    if (
        checkpoint_config.get("validation_data_sha256")
        != config.get("validation_data_sha256")
    ):
        raise ValueError(
            f"Checkpoint validation provenance mismatch: "
            f"{checkpoint_path}"
        )

    state_dict = checkpoint.get("model_state_dict")

    if not isinstance(state_dict, dict):
        raise ValueError(
            f"Model state dictionary missing: {checkpoint_path}"
        )

    model = create_model(
        model_name=model_name,
        pretrained=False,
        freeze_backbone=bool(config.get("freeze_backbone", False)),
    )

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model.eval()

    return model


# ============================================================
# VALIDATION PREDICTIONS
# ============================================================

@torch.inference_mode()
def predict_validation(
    model: torch.nn.Module,
    loader: DataLoader,
    run_name: str,
) -> tuple[list[str], list[int], list[float]]:

    model.eval()

    image_ids: list[str] = []
    labels: list[int] = []
    probabilities: list[float] = []

    start_time = time.perf_counter()

    total_batches = len(loader)

    print(f"\nGenerating validation predictions: {run_name}")
    print("Validation batches:", total_batches)

    for batch_index, batch in enumerate(loader, start=1):

        images = batch["image"]
        batch_labels = batch["label"]
        batch_ids = list(batch["image_id"])

        logits = model(images).squeeze(1)

        batch_probabilities = torch.sigmoid(logits)

        if not torch.isfinite(batch_probabilities).all():
            raise RuntimeError(
                f"Non-finite probabilities in {run_name}, "
                f"batch {batch_index}"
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
                f"{run_name}: batch {batch_index}/{total_batches} "
                f"| elapsed {elapsed:.1f}s"
            )

    if not image_ids:
        raise RuntimeError(
            f"No validation predictions produced for {run_name}"
        )

    if not (
        len(image_ids)
        == len(labels)
        == len(probabilities)
    ):
        raise RuntimeError(
            f"Prediction array length mismatch for {run_name}"
        )

    if len(set(image_ids)) != len(image_ids):
        raise RuntimeError(
            f"Duplicate prediction image IDs for {run_name}"
        )

    return image_ids, labels, probabilities


# ============================================================
# METRICS
# ============================================================

def calculate_threshold_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:

    y_pred = (y_prob >= threshold).astype(np.int64)

    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))

    sensitivity = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0.0
    )

    f1 = (
        2.0 * precision * sensitivity
        / (precision + sensitivity)
        if (precision + sensitivity) > 0
        else 0.0
    )

    accuracy = (tp + tn) / len(y_true)

    balanced_accuracy = (
        sensitivity + specificity
    ) / 2.0

    youden_j = (
        sensitivity + specificity - 1.0
    )

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "precision": float(precision),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "f1": float(f1),
        "youden_j": float(youden_j),
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
    }


def calculate_threshold_independent_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, float]:

    return {
        "roc_auc": float(
            roc_auc_score(y_true, y_prob)
        ),
        "average_precision": float(
            average_precision_score(y_true, y_prob)
        ),
    }


# ============================================================
# THRESHOLD CALIBRATION
# ============================================================

def get_threshold_candidates(
    probabilities: np.ndarray,
) -> list[float]:

    unique_probabilities = np.unique(probabilities)

    # Every unique probability creates a possible decision boundary.
    # 0.0 predicts all images as positive.
    # The value immediately above the maximum predicts all as negative.
    above_maximum = np.nextafter(
        float(np.max(probabilities)),
        np.inf,
    )

    candidates = np.concatenate(
        [
            np.asarray([0.0]),
            unique_probabilities.astype(np.float64),
            np.asarray([above_maximum]),
        ]
    )

    return sorted(
        set(float(value) for value in candidates)
    )


def calibrate_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    run_name: str,
) -> tuple[float, list[dict[str, Any]], dict[str, Any]]:

    candidates = get_threshold_candidates(y_prob)

    sweep_rows: list[dict[str, Any]] = []

    for threshold in candidates:

        metrics = calculate_threshold_metrics(
            y_true,
            y_prob,
            threshold,
        )

        sweep_rows.append(
            {
                "run_name": run_name,
                **metrics,
            }
        )

    best_balanced_accuracy = max(
        row["balanced_accuracy"]
        for row in sweep_rows
    )

    # Exact ties are resolved by choosing the threshold closest
    # to 0.5. If still tied, choose the higher threshold.
    tied_rows = [
        row
        for row in sweep_rows
        if abs(
            row["balanced_accuracy"]
            - best_balanced_accuracy
        ) <= 1e-12
    ]

    selected_row = min(
        tied_rows,
        key=lambda row: (
            abs(row["threshold"] - 0.5),
            -row["threshold"],
        ),
    )

    selected_threshold = float(
        selected_row["threshold"]
    )

    metrics_at_05 = calculate_threshold_metrics(
        y_true,
        y_prob,
        0.5,
    )

    return (
        selected_threshold,
        sweep_rows,
        {
            "metrics_at_threshold_0_5": metrics_at_05,
            "selected_threshold": selected_threshold,
            "metrics_at_selected_threshold": selected_row,
            "threshold_candidates_tested": len(candidates),
            "selection_criterion": (
                "Maximum validation balanced accuracy "
                "(equivalent to maximum Youden's J)."
            ),
            "tie_breaking": (
                "Closest threshold to 0.5; if still tied, "
                "choose the higher threshold."
            ),
        },
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print("=" * 76)
    print("FRACATLAS VALIDATION PREDICTION AND CALIBRATION")
    print("=" * 76)

    print("Python:", platform.python_version())
    print("PyTorch:", torch.__version__)

    # --------------------------------------------------------
    # SAFETY CHECKS
    # --------------------------------------------------------

    if not VALID_CSV.is_file():
        raise FileNotFoundError(VALID_CSV)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            "Output directory already exists. Nothing will be "
            f"overwritten:\n{OUTPUT_DIR}"
        )

    validation_hash = sha256_file(VALID_CSV)

    print("\nValidation split:")
    print(VALID_CSV)
    print("SHA-256:", validation_hash)

    # Validate all three run configurations and checkpoints
    # before performing inference.
    run_infos = []

    for run in RUNS:
        run_infos.append(
            load_and_validate_run(
                run_name=run["run_name"],
                expected_model_name=run["model_name"],
                validation_hash=validation_hash,
            )
        )

    image_sizes = {
        info["image_size"]
        for info in run_infos
    }

    if len(image_sizes) != 1:
        raise ValueError(
            "The three runs do not share the same image size."
        )

    image_size = image_sizes.pop()

    # --------------------------------------------------------
    # VALIDATION DATASET
    # --------------------------------------------------------

    print("\nLoading validation dataset...")

    validation_dataset = FracAtlasDataset(
        csv_path=VALID_CSV,
        image_size=image_size,
        augment=False,
        expected_split="valid",
    )

    expected_image_ids = [
        str(row["image_id_normalized"]).strip().casefold()
        for row in validation_dataset.records
    ]

    expected_labels = [
        int(row["label"])
        for row in validation_dataset.records
    ]

    if len(validation_dataset) != EXPECTED_VALIDATION_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_VALIDATION_COUNT} validation images, "
            f"found {len(validation_dataset)}."
        )

    positive_count = sum(expected_labels)
    negative_count = len(expected_labels) - positive_count

    if positive_count != EXPECTED_POSITIVE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_POSITIVE_COUNT} positive validation "
            f"images, found {positive_count}."
        )

    if negative_count != EXPECTED_NEGATIVE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_NEGATIVE_COUNT} negative validation "
            f"images, found {negative_count}."
        )

    if len(set(expected_image_ids)) != len(expected_image_ids):
        raise ValueError(
            "Validation split contains duplicate normalized image IDs."
        )

    print("Validation images:", len(validation_dataset))
    print("Fractured:", positive_count)
    print("Non-fractured:", negative_count)

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )

    # --------------------------------------------------------
    # MODEL PREDICTIONS AND CALIBRATION
    # --------------------------------------------------------

    prediction_columns: dict[str, list[float]] = {}
    model_results: list[dict[str, Any]] = []
    all_sweep_rows: list[dict[str, Any]] = []

    reference_ids: list[str] | None = None
    reference_labels: list[int] | None = None

    for run_info in run_infos:

        run_name = run_info["run_name"]

        model = load_model(run_info)

        ids, labels, probabilities = predict_validation(
            model=model,
            loader=validation_loader,
            run_name=run_name,
        )

        del model

        # Verify exact prediction-to-image alignment.
        if ids != expected_image_ids:
            raise RuntimeError(
                f"Image ID/order mismatch for {run_name}."
            )

        if labels != expected_labels:
            raise RuntimeError(
                f"Label mismatch for {run_name}."
            )

        if reference_ids is None:
            reference_ids = ids
            reference_labels = labels
        else:
            if ids != reference_ids or labels != reference_labels:
                raise RuntimeError(
                    "Validation prediction alignment differs "
                    "between model runs."
                )

        y_true = np.asarray(labels, dtype=np.int64)
        y_prob = np.asarray(probabilities, dtype=np.float64)

        if not np.isfinite(y_prob).all():
            raise RuntimeError(
                f"Non-finite probabilities for {run_name}."
            )

        independent_metrics = (
            calculate_threshold_independent_metrics(
                y_true,
                y_prob,
            )
        )

        (
            selected_threshold,
            sweep_rows,
            threshold_results,
        ) = calibrate_threshold(
            y_true,
            y_prob,
            run_name,
        )

        all_sweep_rows.extend(sweep_rows)

        prediction_columns[run_name] = probabilities

        result = {
            "run_name": run_name,
            "model_name": run_info["model_name"],
            "best_epoch": run_info["summary"].get("best_epoch"),
            "checkpoint_path": str(run_info["checkpoint_path"]),
            "checkpoint_sha256": run_info["checkpoint_sha256"],
            "validation_sample_count": len(labels),
            "validation_positive_count": positive_count,
            "validation_negative_count": negative_count,
            "validation_metrics_threshold_independent": (
                independent_metrics
            ),
            "threshold_calibration": threshold_results,
        }

        model_results.append(result)

        print("\nModel validation results:", run_name)
        print(
            "AUROC:",
            f"{independent_metrics['roc_auc']:.6f}",
        )
        print(
            "Average Precision:",
            f"{independent_metrics['average_precision']:.6f}",
        )
        print(
            "Balanced accuracy @ 0.5:",
            f"{threshold_results['metrics_at_threshold_0_5']['balanced_accuracy']:.6f}",
        )
        print(
            "Selected threshold:",
            f"{selected_threshold:.8f}",
        )
        print(
            "Balanced accuracy at selected threshold:",
            f"{threshold_results['metrics_at_selected_threshold']['balanced_accuracy']:.6f}",
        )

    # --------------------------------------------------------
    # RANKING
    # --------------------------------------------------------

    ranked_results = sorted(
        model_results,
        key=lambda result: (
            -result[
                "validation_metrics_threshold_independent"
            ]["roc_auc"],
            -result[
                "validation_metrics_threshold_independent"
            ]["average_precision"],
            result["run_name"],
        ),
    )

    ranking = [
        {
            "rank": index + 1,
            "run_name": result["run_name"],
            "model_name": result["model_name"],
            "validation_roc_auc": (
                result[
                    "validation_metrics_threshold_independent"
                ]["roc_auc"]
            ),
            "validation_average_precision": (
                result[
                    "validation_metrics_threshold_independent"
                ]["average_precision"]
            ),
        }
        for index, result in enumerate(ranked_results)
    ]

    # --------------------------------------------------------
    # OUTPUT PREPARATION
    # --------------------------------------------------------

    OUTPUT_DIR.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_DIR.mkdir(
        parents=False,
        exist_ok=False,
    )

    # Combined probability file.
    prediction_rows = []

    for index, image_id in enumerate(expected_image_ids):

        row = {
            "image_id": image_id,
            "label": expected_labels[index],
        }

        for run_name in prediction_columns:
            row[f"probability_{run_name}"] = (
                prediction_columns[run_name][index]
            )

        prediction_rows.append(row)

    write_csv(
        OUTPUT_DIR / "validation_predictions.csv",
        prediction_rows,
    )

    # Threshold sweep for all three models.
    write_csv(
        OUTPUT_DIR / "threshold_sweep.csv",
        all_sweep_rows,
    )

    # Model comparison table.
    comparison_rows = []

    for result in model_results:

        independent = result[
            "validation_metrics_threshold_independent"
        ]

        threshold_results = result["threshold_calibration"]

        at_05 = threshold_results[
            "metrics_at_threshold_0_5"
        ]

        selected = threshold_results[
            "metrics_at_selected_threshold"
        ]

        comparison_rows.append(
            {
                "run_name": result["run_name"],
                "model_name": result["model_name"],
                "best_epoch": result["best_epoch"],
                "validation_roc_auc": independent["roc_auc"],
                "validation_average_precision": (
                    independent["average_precision"]
                ),
                "accuracy_at_0_5": at_05["accuracy"],
                "balanced_accuracy_at_0_5": (
                    at_05["balanced_accuracy"]
                ),
                "sensitivity_at_0_5": at_05["sensitivity"],
                "specificity_at_0_5": at_05["specificity"],
                "f1_at_0_5": at_05["f1"],
                "calibrated_threshold": (
                    threshold_results["selected_threshold"]
                ),
                "accuracy_at_calibrated_threshold": (
                    selected["accuracy"]
                ),
                "balanced_accuracy_at_calibrated_threshold": (
                    selected["balanced_accuracy"]
                ),
                "sensitivity_at_calibrated_threshold": (
                    selected["sensitivity"]
                ),
                "specificity_at_calibrated_threshold": (
                    selected["specificity"]
                ),
                "f1_at_calibrated_threshold": (
                    selected["f1"]
                ),
                "youden_j_at_calibrated_threshold": (
                    selected["youden_j"]
                ),
            }
        )

    write_csv(
        OUTPUT_DIR / "validation_model_comparison.csv",
        comparison_rows,
    )

    # --------------------------------------------------------
    # FINAL VALIDATION CALIBRATION SUMMARY
    # --------------------------------------------------------

    summary = {
        "status": "COMPLETED",
        "analysis_name": "validation_calibration_v1",
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "device": "cpu",
        "validation_csv": str(VALID_CSV),
        "validation_csv_sha256": validation_hash,
        "validation_sample_count": len(validation_dataset),
        "validation_positive_count": positive_count,
        "validation_negative_count": negative_count,
        "image_size": image_size,
        "batch_size": BATCH_SIZE,
        "models": model_results,
        "ranking_by_validation_roc_auc_then_ap": ranking,
        "selection_policy": {
            "primary_model_ranking_metric": "Validation ROC-AUC",
            "secondary_model_ranking_metric": (
                "Validation Average Precision"
            ),
            "threshold_criterion": (
                "Maximize validation balanced accuracy "
                "(equivalent to maximizing Youden's J)."
            ),
            "threshold_tie_break": (
                "Choose threshold closest to 0.5; if still tied, "
                "choose the higher threshold."
            ),
            "important_limitation": (
                "Threshold metrics are calculated on the same "
                "validation set used to select the threshold. "
                "They are calibration results and may be optimistic. "
                "They are not independent estimates of generalization."
            ),
        },
        "test_data_loaded": False,
        "test_evaluation_performed": False,
        "output_files": [
            "validation_predictions.csv",
            "validation_model_comparison.csv",
            "threshold_sweep.csv",
            "validation_calibration_summary.json",
        ],
    }

    write_json(
        OUTPUT_DIR / "validation_calibration_summary.json",
        summary,
    )

    # --------------------------------------------------------
    # COMPLETION
    # --------------------------------------------------------

    print("\n" + "=" * 76)
    print("VALIDATION CALIBRATION COMPLETED")
    print("=" * 76)

    print("\nModel ranking (validation AUROC, then AP):")

    for item in ranking:
        print(
            f"{item['rank']}. {item['run_name']} | "
            f"AUROC={item['validation_roc_auc']:.6f} | "
            f"AP={item['validation_average_precision']:.6f}"
        )

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nCreated files:")
    for filename in summary["output_files"]:
        print(OUTPUT_DIR / filename)

    print("\nTest data loaded: NO")
    print("Test evaluation performed: NO")
    print("\nNo training, checkpoint modification, or split modification.")


if __name__ == "__main__":
    configure_cpu()
    main()
