from pathlib import Path
from datetime import datetime
import csv
import json

import joblib
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
)

ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = ROOT / "results" / "experiments" / "random_forest_hog_lbp_glcm_v1"

MODEL_PATH = RUN_DIR / "random_forest_model.joblib"
CACHE_PATH = RUN_DIR / "valid_features.npz"
VALID_CSV = ROOT / "data" / "manifests" / "split_v1_valid.csv"

OUT_DIR = RUN_DIR / (
    "analysis_validation_only_" + datetime.now().strftime("%Y%m%d_%H%M%S")
)

EXPECTED_VALID = {0: 483, 1: 103}


def feature_group(name):
    value = str(name).lower()

    if "hog" in value:
        return "HOG"
    if "lbp" in value:
        return "LBP"
    if "glcm" in value:
        return "GLCM"

    pixel_tokens = (
        "mean", "std", "median", "percentile", "hist",
        "intensity", "pixel", "gray", "grey", "gradient",
        "edge", "quadrant", "variance", "skew", "kurtosis",
        "minimum", "maximum",
    )

    if any(token in value for token in pixel_tokens):
        return "Pixel / intensity statistics"

    return "Other / inspect naming"


def calculate_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(np.int64)

    tp = int(np.sum((y_true == 1) & (predictions == 1)))
    tn = int(np.sum((y_true == 0) & (predictions == 0)))
    fp = int(np.sum((y_true == 0) & (predictions == 1)))
    fn = int(np.sum((y_true == 1) & (predictions == 0)))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    f2 = (
        5 * precision * recall / (4 * precision + recall)
        if 4 * precision + recall else 0.0
    )

    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "sensitivity": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "f2": float(f2),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "predicted_positive": int(predictions.sum()),
        "predicted_positive_rate": float(predictions.mean()),
    }


def main():
    required = [MODEL_PATH, CACHE_PATH, VALID_CSV]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUT_DIR}")
    OUT_DIR.mkdir(parents=True)

    print("=" * 68)
    print("RANDOM FOREST — VALIDATION-ONLY ANALYSIS")
    print("=" * 68)

    # Load the existing model and validation feature cache.
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]

    with np.load(CACHE_PATH, allow_pickle=False) as data:
        X_valid = data["X"].astype(np.float32, copy=True)
        y_valid = data["y"].astype(np.int64, copy=True)
        valid_ids = data["image_ids"].astype(str)
        feature_names = data["feature_names"].astype(str)

    if X_valid.ndim != 2 or X_valid.shape[0] != len(y_valid):
        raise ValueError("Invalid validation feature matrix.")

    if X_valid.shape[1] != len(feature_names):
        raise ValueError("Feature-name count does not match matrix.")

    if len(y_valid) != 586:
        raise ValueError(f"Expected 586 validation rows, got {len(y_valid)}")

    if not np.isfinite(X_valid).all():
        raise ValueError("Validation features contain non-finite values.")

    if not np.array_equal(
        feature_names,
        np.asarray(bundle["feature_names"], dtype=str),
    ):
        raise ValueError("Model and validation feature schemas differ.")

    # Verify cached IDs and labels against the validation manifest.
    with VALID_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        manifest_rows = list(csv.DictReader(handle))

    manifest_ids = np.asarray(
        [str(row["image_id"]) for row in manifest_rows],
        dtype=str,
    )
    manifest_labels = np.asarray(
        [int(row["label"]) for row in manifest_rows],
        dtype=np.int64,
    )

    if not np.array_equal(valid_ids, manifest_ids):
        raise ValueError("Validation IDs do not match the manifest order.")

    if not np.array_equal(y_valid, manifest_labels):
        raise ValueError("Validation labels do not match the manifest.")

    counts = {
        0: int(np.sum(y_valid == 0)),
        1: int(np.sum(y_valid == 1)),
    }
    if counts != EXPECTED_VALID:
        raise ValueError(f"Unexpected validation class counts: {counts}")

    if X_valid.shape[1] != model.n_features_in_:
        raise ValueError("Model input dimension does not match validation data.")

    print("Validation rows:", len(y_valid))
    print("Validation features:", X_valid.shape[1])
    print("Class counts:", counts)
    print("Validation cache/manifest alignment: PASS")
    print("Test manifest: NOT OPENED")

    # Generate validation probabilities; no fitting or threshold tuning
    # is performed on the model itself.
    positive_index = list(model.classes_).index(1)
    probabilities = model.predict_proba(X_valid)[:, positive_index]

    if not np.isfinite(probabilities).all():
        raise ValueError("Model returned non-finite probabilities.")

    roc_auc = float(roc_auc_score(y_valid, probabilities))
    average_precision = float(average_precision_score(y_valid, probabilities))

    # Evaluate every distinct validation probability plus the fixed 0.50.
    thresholds = np.unique(
        np.concatenate((probabilities, np.asarray([0.50])))
    )

    sweep = [
        calculate_metrics(y_valid, probabilities, float(threshold))
        for threshold in thresholds
    ]

    sweep.sort(key=lambda row: row["threshold"], reverse=True)

    sweep_path = OUT_DIR / "validation_threshold_sweep.csv"
    with sweep_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sweep[0].keys()))
        writer.writeheader()
        writer.writerows(sweep)

    fixed_050 = calculate_metrics(y_valid, probabilities, 0.50)

    best_f1 = max(
        sweep,
        key=lambda row: (row["f1"], row["specificity"], row["threshold"]),
    )

    best_f2 = max(
        sweep,
        key=lambda row: (row["f2"], row["sensitivity"], row["threshold"]),
    )

    def sensitivity_target(target):
        eligible = [
            row for row in sweep
            if row["sensitivity"] >= target
        ]
        if not eligible:
            return None
        # Highest threshold meeting the requested sensitivity.
        return max(eligible, key=lambda row: row["threshold"])

    operating_points = {
        "fixed_threshold_0_50": fixed_050,
        "best_validation_f1": best_f1,
        "best_validation_f2": best_f2,
        "sensitivity_at_least_0_80": sensitivity_target(0.80),
        "sensitivity_at_least_0_90": sensitivity_target(0.90),
    }

    summary = {
        "experiment": "random_forest_hog_lbp_glcm_v1",
        "analysis_scope": "validation_only",
        "validation_count": len(y_valid),
        "validation_class_counts": {
            "negative": counts[0],
            "positive": counts[1],
        },
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "operating_points": operating_points,
        "threshold_selection_warning": (
            "Operating points selected on this validation set are exploratory "
            "and their reported validation performance may be optimistic."
        ),
        "test_manifest_opened": False,
        "test_images_loaded": False,
        "model_retrained": False,
        "existing_model_modified": False,
        "source_data_modified": False,
    }

    (OUT_DIR / "validation_operating_points.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    # Validation precision-recall curve.
    precision, recall, _ = precision_recall_curve(y_valid, probabilities)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recall, precision)
    ax.set_xlabel("Sensitivity / Recall")
    ax.set_ylabel("Precision")
    ax.set_title(
        f"Random Forest Validation Precision–Recall\n"
        f"AP = {average_precision:.4f}"
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(
        OUT_DIR / "validation_precision_recall_curve.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)

    # Existing model's impurity-based feature importance.
    importances = np.asarray(model.feature_importances_, dtype=float)

    if len(importances) != len(feature_names):
        raise ValueError("Feature importance count does not match feature names.")

    order = np.argsort(importances)[::-1]

    feature_rows = []
    for rank, index in enumerate(order, start=1):
        feature_rows.append({
            "rank": rank,
            "feature": str(feature_names[index]),
            "importance": float(importances[index]),
            "group": feature_group(feature_names[index]),
        })

    with (OUT_DIR / "top_30_features.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["rank", "feature", "importance", "group"],
        )
        writer.writeheader()
        writer.writerows(feature_rows[:30])

    # Aggregate feature importance by identifiable feature family.
    group_totals = {}
    for row in feature_rows:
        group = row["group"]
        current = group_totals.setdefault(
            group,
            {"feature_count": 0, "total_importance": 0.0, "top_feature": ""},
        )
        current["feature_count"] += 1
        current["total_importance"] += row["importance"]

        if not current["top_feature"]:
            current["top_feature"] = row["feature"]

    grouped_rows = [
        {
            "group": group,
            "feature_count": values["feature_count"],
            "total_importance": values["total_importance"],
            "top_feature": values["top_feature"],
        }
        for group, values in group_totals.items()
    ]
    grouped_rows.sort(
        key=lambda row: row["total_importance"],
        reverse=True,
    )

    with (OUT_DIR / "feature_group_importance.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "group", "feature_count", "total_importance", "top_feature"
            ],
        )
        writer.writeheader()
        writer.writerows(grouped_rows)

    # Plot top 20 features.
    top = feature_rows[:20]
    labels = [row["feature"] for row in reversed(top)]
    values = [row["importance"] for row in reversed(top)]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(labels, values)
    ax.set_xlabel("Impurity-based importance")
    ax.set_title("Random Forest — Top 20 Features")
    fig.tight_layout()
    fig.savefig(
        OUT_DIR / "top_20_feature_importance.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)

    print("\n--- Baseline ranking metrics ---")
    print(f"Validation AUROC: {roc_auc:.4f}")
    print(f"Validation AP:    {average_precision:.4f}")

    print("\n--- Operating points ---")
    for name, point in operating_points.items():
        if point is None:
            print(f"{name}: target not reached")
            continue

        print(
            f"{name}: "
            f"threshold={point['threshold']:.6f}, "
            f"sensitivity={point['sensitivity']:.4f}, "
            f"specificity={point['specificity']:.4f}, "
            f"precision={point['precision']:.4f}, "
            f"F1={point['f1']:.4f}, "
            f"F2={point['f2']:.4f}"
        )

    print("\n--- Feature groups ---")
    for row in grouped_rows:
        print(
            f"{row['group']}: "
            f"{row['feature_count']} features, "
            f"importance={row['total_importance']:.4f}, "
            f"top={row['top_feature']}"
        )

    print("\n--- Top 15 individual features ---")
    for row in feature_rows[:15]:
        print(
            f"{row['rank']:>2}. {row['feature']} "
            f"({row['importance']:.6f})"
        )

    print("\n" + "=" * 68)
    print("VALIDATION ANALYSIS COMPLETED")
    print("Analysis outputs:", OUT_DIR)
    print("Model retrained: NO")
    print("Test data used: NO")
    print("Existing model modified: NO")
    print("=" * 68)


if __name__ == "__main__":
    main()
