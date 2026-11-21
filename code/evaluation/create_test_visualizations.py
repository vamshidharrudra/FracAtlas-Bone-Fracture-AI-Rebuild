
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# PATHS
# ============================================================

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_ROOT.parent

TEST_OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "test_evaluation"
    / "final_test_v1"
)

PREDICTIONS_FILE = TEST_OUTPUT_DIR / "test_predictions.csv"
ROC_FILE = TEST_OUTPUT_DIR / "test_roc_curve.csv"
PR_FILE = TEST_OUTPUT_DIR / "test_precision_recall_curve.csv"
CONFUSION_FILE = TEST_OUTPUT_DIR / "test_confusion_matrix.csv"
SUMMARY_FILE = TEST_OUTPUT_DIR / "test_evaluation_summary.json"

OUTPUT_DIR = TEST_OUTPUT_DIR / "analysis_v1"


# ============================================================
# FILE UTILITIES
# ============================================================

def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object: {path}")

    return data


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError(f"CSV contains no records: {path}")

    return rows


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:

    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")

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


def write_json(
    path: Path,
    data: dict[str, Any],
) -> None:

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


def save_figure(
    figure: plt.Figure,
    output_path: Path,
) -> None:

    figure.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(figure)


# ============================================================
# VERIFY EXISTING FINAL TEST OUTPUTS
# ============================================================

def verify_test_outputs() -> dict[str, Any]:

    required_files = [
        PREDICTIONS_FILE,
        ROC_FILE,
        PR_FILE,
        CONFUSION_FILE,
        SUMMARY_FILE,
        TEST_OUTPUT_DIR / "test_access_started.json",
    ]

    missing = [
        path
        for path in required_files
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Required completed test output is missing:\n"
            + "\n".join(str(path) for path in missing)
        )

    summary = read_json(SUMMARY_FILE)
    marker = read_json(
        TEST_OUTPUT_DIR / "test_access_started.json"
    )

    if summary.get("status") != "COMPLETED":
        raise ValueError("Test evaluation is not marked completed.")

    if marker.get("status") != "TEST_ACCESS_STARTED":
        raise ValueError("Test access marker is invalid.")

    if summary.get("evaluation_name") != "final_test_v1":
        raise ValueError("Unexpected test evaluation name.")

    policy = summary.get("test_evaluation_policy", {})

    if policy.get("test_evaluation_performed_once") is not True:
        raise ValueError("Test evaluation is not recorded as one-time.")

    if policy.get("test_threshold_tuning_performed") is not False:
        raise ValueError("Test threshold tuning is not confirmed false.")

    if policy.get("model_selection_after_test") is not False:
        raise ValueError("Post-test model selection is not confirmed false.")

    if policy.get("threshold_changes_after_test") is not False:
        raise ValueError("Post-test threshold changes are not confirmed false.")

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            "Visualization output already exists. Nothing will be "
            f"overwritten:\n{OUTPUT_DIR}"
        )

    return summary


# ============================================================
# LOAD AND CHECK PREDICTIONS
# ============================================================

def load_predictions(
    summary: dict[str, Any],
) -> tuple[list[dict[str, str]], np.ndarray, np.ndarray, np.ndarray]:

    rows = read_csv(PREDICTIONS_FILE)

    required_columns = {
        "image_id",
        "true_label",
        "fracture_probability",
        "predicted_label",
        "threshold",
    }

    missing = required_columns - set(rows[0].keys())

    if missing:
        raise ValueError(
            f"Prediction CSV missing columns: {sorted(missing)}"
        )

    image_ids = [
        row["image_id"].strip().casefold()
        for row in rows
    ]

    if len(set(image_ids)) != len(image_ids):
        raise ValueError("Duplicate image IDs in saved predictions.")

    y_true = np.asarray(
        [int(row["true_label"]) for row in rows],
        dtype=np.int64,
    )

    y_prob = np.asarray(
        [float(row["fracture_probability"]) for row in rows],
        dtype=np.float64,
    )

    y_pred = np.asarray(
        [int(row["predicted_label"]) for row in rows],
        dtype=np.int64,
    )

    threshold = float(
        summary["threshold"]["value"]
    )

    recorded_thresholds = np.asarray(
        [float(row["threshold"]) for row in rows],
        dtype=np.float64,
    )

    if not np.allclose(
        recorded_thresholds,
        threshold,
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError(
            "Prediction CSV contains inconsistent thresholds."
        )

    if not np.isfinite(y_prob).all():
        raise ValueError("Non-finite saved test probabilities.")

    if np.any((y_prob < 0) | (y_prob > 1)):
        raise ValueError("Probability outside [0, 1].")

    expected_predictions = (
        y_prob >= threshold
    ).astype(np.int64)

    if not np.array_equal(y_pred, expected_predictions):
        raise ValueError(
            "Saved predicted labels do not match the frozen threshold."
        )

    if len(rows) != summary["metrics"]["sample_count"]:
        raise ValueError(
            "Prediction count differs from the final test summary."
        )

    if int(np.sum(y_true == 1)) != summary["metrics"]["positive_count"]:
        raise ValueError("Positive test count mismatch.")

    if int(np.sum(y_true == 0)) != summary["metrics"]["negative_count"]:
        raise ValueError("Negative test count mismatch.")

    return rows, y_true, y_prob, y_pred


# ============================================================
# VERIFY CONFUSION MATRIX
# ============================================================

def verify_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    summary: dict[str, Any],
) -> tuple[int, int, int, int]:

    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))

    metrics = summary["metrics"]

    expected = (
        metrics["true_negative"],
        metrics["false_positive"],
        metrics["false_negative"],
        metrics["true_positive"],
    )

    actual = (tn, fp, fn, tp)

    if actual != expected:
        raise ValueError(
            f"Confusion matrix mismatch: saved={expected}, "
            f"recomputed={actual}"
        )

    rows = read_csv(CONFUSION_FILE)

    expected_rows = [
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

    actual_rows = [
        {
            "true_label": int(row["true_label"]),
            "predicted_0": int(row["predicted_0"]),
            "predicted_1": int(row["predicted_1"]),
        }
        for row in rows
    ]

    if actual_rows != expected_rows:
        raise ValueError(
            "Saved confusion matrix CSV does not match predictions."
        )

    return tn, fp, fn, tp


# ============================================================
# LOAD SAVED ROC AND PRECISION-RECALL CURVES
# ============================================================

def load_roc_curve() -> tuple[np.ndarray, np.ndarray]:

    rows = read_csv(ROC_FILE)

    fpr = np.asarray(
        [float(row["false_positive_rate"]) for row in rows],
        dtype=np.float64,
    )

    tpr = np.asarray(
        [float(row["true_positive_rate"]) for row in rows],
        dtype=np.float64,
    )

    if not np.isfinite(fpr).all() or not np.isfinite(tpr).all():
        raise ValueError("Invalid ROC curve coordinates.")

    return fpr, tpr


def load_pr_curve() -> tuple[np.ndarray, np.ndarray]:

    rows = read_csv(PR_FILE)

    precision = np.asarray(
        [float(row["precision"]) for row in rows],
        dtype=np.float64,
    )

    recall = np.asarray(
        [float(row["recall"]) for row in rows],
        dtype=np.float64,
    )

    if (
        not np.isfinite(precision).all()
        or not np.isfinite(recall).all()
    ):
        raise ValueError("Invalid precision-recall coordinates.")

    return recall, precision


# ============================================================
# FIGURE 1 — ROC CURVE
# ============================================================

def create_roc_figure(
    fpr: np.ndarray,
    tpr: np.ndarray,
    auc_value: float,
) -> plt.Figure:

    fig, ax = plt.subplots(figsize=(7.2, 6.0))

    ax.plot(
        fpr,
        tpr,
        linewidth=2.4,
        label=f"Frozen MobileNetV3-Small (AUROC = {auc_value:.3f})",
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1.4,
        label="Chance level",
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")

    ax.set_title("ROC Curve — Final Test Set")

    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=True)

    fig.tight_layout()

    return fig


# ============================================================
# FIGURE 2 — PRECISION-RECALL CURVE
# ============================================================

def create_pr_figure(
    recall: np.ndarray,
    precision: np.ndarray,
    average_precision: float,
    prevalence: float,
) -> plt.Figure:

    fig, ax = plt.subplots(figsize=(7.2, 6.0))

    ax.plot(
        recall,
        precision,
        linewidth=2.4,
        label=f"Frozen MobileNetV3-Small (AP = {average_precision:.3f})",
    )

    ax.axhline(
        prevalence,
        linestyle="--",
        linewidth=1.4,
        label=f"Positive prevalence = {prevalence:.3f}",
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision")

    ax.set_title("Precision–Recall Curve — Final Test Set")

    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()

    return fig


# ============================================================
# FIGURE 3 — CONFUSION MATRIX
# ============================================================

def create_confusion_figure(
    tn: int,
    fp: int,
    fn: int,
    tp: int,
) -> plt.Figure:

    matrix = np.asarray(
        [
            [tn, fp],
            [fn, tp],
        ],
        dtype=np.int64,
    )

    fig, ax = plt.subplots(figsize=(7.0, 5.8))

    image = ax.imshow(
        matrix,
        interpolation="nearest",
        cmap="Blues",
    )

    fig.colorbar(
        image,
        ax=ax,
        fraction=0.046,
        pad=0.04,
        label="Number of images",
    )

    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=[
            "Non-fracture (0)",
            "Fracture (1)",
        ],
        yticklabels=[
            "Non-fracture (0)",
            "Fracture (1)",
        ],
        xlabel="Predicted label",
        ylabel="True label",
        title="Confusion Matrix — Final Test Set",
    )

    midpoint = matrix.max() / 2.0

    for row in range(2):
        for column in range(2):

            color = (
                "white"
                if matrix[row, column] > midpoint
                else "black"
            )

            ax.text(
                column,
                row,
                f"{matrix[row, column]}\n",
                ha="center",
                va="center",
                color=color,
                fontsize=15,
                fontweight="bold",
            )

    ax.set_ylim(1.5, -0.5)

    fig.tight_layout()

    return fig


# ============================================================
# FIGURE 4 — SCORE DISTRIBUTION BY TRUE CLASS
# ============================================================

def create_score_distribution_figure(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> plt.Figure:

    negative_scores = y_prob[y_true == 0]
    positive_scores = y_prob[y_true == 1]

    fig, ax = plt.subplots(figsize=(8.0, 5.8))

    bins = np.linspace(0, 1, 26)

    ax.hist(
        negative_scores,
        bins=bins,
        alpha=0.62,
        label=f"Non-fractured (n={len(negative_scores)})",
        density=True,
    )

    ax.hist(
        positive_scores,
        bins=bins,
        alpha=0.62,
        label=f"Fractured (n={len(positive_scores)})",
        density=True,
    )

    ax.axvline(
        threshold,
        linestyle="--",
        linewidth=2,
        label=f"Fixed threshold = {threshold:.4f}",
    )

    ax.set_xlim(0, 1)

    ax.set_xlabel("Predicted fracture probability")
    ax.set_ylabel("Density")

    ax.set_title(
        "Prediction Score Distribution by True Class"
    )

    ax.grid(alpha=0.22)
    ax.legend(frameon=True)

    fig.tight_layout()

    return fig


# ============================================================
# ERROR ANALYSIS
# ============================================================

def create_error_analysis(
    rows: list[dict[str, str]],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
    threshold: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:

    errors = []

    for index, row in enumerate(rows):

        actual = int(y_true[index])
        predicted = int(y_pred[index])

        if actual == predicted:
            continue

        if actual == 1 and predicted == 0:
            error_type = "FALSE_NEGATIVE"
        elif actual == 0 and predicted == 1:
            error_type = "FALSE_POSITIVE"
        else:
            raise RuntimeError("Unexpected classification error.")

        errors.append(
            {
                "image_id": row["image_id"],
                "true_label": actual,
                "fracture_probability": float(y_prob[index]),
                "predicted_label": predicted,
                "fixed_threshold": float(threshold),
                "error_type": error_type,
                "absolute_distance_from_threshold": float(
                    abs(y_prob[index] - threshold)
                ),
            }
        )

    # Rank by distance from the fixed decision boundary.
    # This is a score-distance ranking, not a calibrated confidence.
    errors.sort(
        key=lambda item: (
            -item["absolute_distance_from_threshold"],
            item["image_id"],
        )
    )

    false_negatives = sum(
        item["error_type"] == "FALSE_NEGATIVE"
        for item in errors
    )

    false_positives = sum(
        item["error_type"] == "FALSE_POSITIVE"
        for item in errors
    )

    total_positive = int(np.sum(y_true == 1))
    total_negative = int(np.sum(y_true == 0))

    summary = {
        "analysis_name": "final_test_error_analysis_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": (
            "Saved final test predictions only. "
            "No test images were reopened and no new inference was run."
        ),
        "sample_count": int(len(y_true)),
        "total_errors": int(len(errors)),
        "false_negatives": int(false_negatives),
        "false_positives": int(false_positives),
        "false_negative_rate": float(
            false_negatives / total_positive
        ),
        "false_positive_rate": float(
            false_positives / total_negative
        ),
        "threshold": float(threshold),
        "ranking_note": (
            "Error cases are ordered by absolute distance from the fixed "
            "threshold. This is not a calibrated confidence or severity "
            "measure."
        ),
        "interpretation_limit": (
            "Error counts identify prediction disagreements only. "
            "They do not establish the clinical or radiological cause "
            "of an error."
        ),
    }

    return errors, summary


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print("=" * 76)
    print("FRACATLAS TEST VISUALIZATIONS AND ERROR ANALYSIS")
    print("=" * 76)

    summary = verify_test_outputs()

    print("\nVerified completed final test outputs.")

    rows, y_true, y_prob, y_pred = load_predictions(summary)

    threshold = float(summary["threshold"]["value"])

    tn, fp, fn, tp = verify_confusion_matrix(
        y_true,
        y_pred,
        summary,
    )

    fpr, tpr = load_roc_curve()
    recall, precision = load_pr_curve()

    # Create the destination only after all input checks pass.
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    metrics = summary["metrics"]

    # --------------------------------------------------------
    # GENERATE FIGURES
    # --------------------------------------------------------

    figures = [
        (
            "test_roc_curve.png",
            create_roc_figure(
                fpr,
                tpr,
                float(metrics["roc_auc"]),
            ),
        ),
        (
            "test_precision_recall_curve.png",
            create_pr_figure(
                recall,
                precision,
                float(metrics["average_precision"]),
                float(metrics["positive_count"])
                / float(metrics["sample_count"]),
            ),
        ),
        (
            "test_confusion_matrix.png",
            create_confusion_figure(
                tn,
                fp,
                fn,
                tp,
            ),
        ),
        (
            "test_score_distribution.png",
            create_score_distribution_figure(
                y_true,
                y_prob,
                threshold,
            ),
        ),
    ]

    for filename, figure in figures:
        save_figure(
            figure,
            OUTPUT_DIR / filename,
        )
        print("Created:", filename)

    # --------------------------------------------------------
    # ERROR ANALYSIS FILES
    # --------------------------------------------------------

    errors, error_summary = create_error_analysis(
        rows,
        y_true,
        y_prob,
        y_pred,
        threshold,
    )

    if errors:
        write_csv(
            OUTPUT_DIR / "test_error_cases.csv",
            errors,
        )

    error_summary["error_case_file"] = (
        "test_error_cases.csv"
        if errors
        else None
    )

    write_json(
        OUTPUT_DIR / "test_error_analysis_summary.json",
        error_summary,
    )

    # --------------------------------------------------------
    # VISUALIZATION PROVENANCE
    # --------------------------------------------------------

    provenance = {
        "status": "COMPLETED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_directory": str(TEST_OUTPUT_DIR),
        "source_files": [
            PREDICTIONS_FILE.name,
            ROC_FILE.name,
            PR_FILE.name,
            CONFUSION_FILE.name,
            SUMMARY_FILE.name,
        ],
        "test_inference_performed": False,
        "test_images_loaded": False,
        "threshold_tuning_performed": False,
        "model_selection_performed": False,
        "model_training_performed": False,
        "fixed_threshold": threshold,
        "sample_count": int(len(y_true)),
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
        "outputs": [
            filename
            for filename, _ in figures
        ] + [
            "test_error_analysis_summary.json",
        ] + (
            ["test_error_cases.csv"]
            if errors
            else []
        ),
    }

    write_json(
        OUTPUT_DIR / "visualization_provenance.json",
        provenance,
    )

    # --------------------------------------------------------
    # COMPLETION
    # --------------------------------------------------------

    print("\n" + "=" * 76)
    print("VISUALIZATION AND ERROR ANALYSIS COMPLETED")
    print("=" * 76)

    print("Test samples:", len(y_true))
    print("False negatives:", fn)
    print("False positives:", fp)
    print("Total errors:", len(errors))
    print("Fixed threshold:", f"{threshold:.8f}")

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nNo new test inference was performed.")
    print("No test images were reopened.")
    print("No threshold or model changes were made.")


if __name__ == "__main__":
    main()
