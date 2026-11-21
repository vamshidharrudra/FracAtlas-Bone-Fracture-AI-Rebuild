from pathlib import Path
from datetime import datetime
import csv
import json

import joblib
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score, average_precision_score


ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = ROOT / "results" / "experiments" / "random_forest_hog_lbp_glcm_v1"

MODEL_PATH = RUN_DIR / "random_forest_model.joblib"
CACHE_PATH = RUN_DIR / "valid_features.npz"
VALID_CSV = ROOT / "data" / "manifests" / "split_v1_valid.csv"

OUT_DIR = RUN_DIR / (
    "group_permutation_validation_only_"
    + datetime.now().strftime("%Y%m%d_%H%M%S")
)

N_REPEATS = 20
SEED = 20261113
EXPECTED_VALID = {0: 483, 1: 103}


def assign_group(feature_name):
    name = str(feature_name).lower()

    if name.startswith("hog_"):
        return "HOG"
    if name.startswith("lbp_"):
        return "LBP"
    if name.startswith("glcm_"):
        return "GLCM"

    # Remaining features belong to the pixel, regional and
    # gradient-statistics families in this experiment.
    return "Pixel / regional / gradient statistics"


def main():
    for path in (MODEL_PATH, CACHE_PATH, VALID_CSV):
        if not path.is_file():
            raise FileNotFoundError(path)

    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUT_DIR}")

    OUT_DIR.mkdir(parents=True)

    print("=" * 68)
    print("RANDOM FOREST — GROUP-WISE PERMUTATION IMPORTANCE")
    print("=" * 68)

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]

    with np.load(CACHE_PATH, allow_pickle=False) as data:
        X = data["X"].astype(np.float32, copy=True)
        y = data["y"].astype(np.int64, copy=True)
        image_ids = data["image_ids"].astype(str)
        feature_names = data["feature_names"].astype(str)

    if X.ndim != 2 or X.shape != (586, 1900):
        raise ValueError(f"Unexpected validation feature shape: {X.shape}")

    if len(y) != 586 or len(image_ids) != 586:
        raise ValueError("Validation row alignment is invalid.")

    if not np.isfinite(X).all():
        raise ValueError("Non-finite validation features detected.")

    if not np.array_equal(
        feature_names,
        np.asarray(bundle["feature_names"], dtype=str),
    ):
        raise ValueError("Model and cache feature schemas differ.")

    if X.shape[1] != model.n_features_in_:
        raise ValueError("Model input dimension mismatch.")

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

    if not np.array_equal(image_ids, manifest_ids):
        raise ValueError("Validation IDs do not match manifest order.")

    if not np.array_equal(y, manifest_labels):
        raise ValueError("Validation labels do not match manifest.")

    counts = {
        0: int(np.sum(y == 0)),
        1: int(np.sum(y == 1)),
    }
    if counts != EXPECTED_VALID:
        raise ValueError(f"Unexpected validation class counts: {counts}")

    groups = {}
    feature_map = []

    for index, name in enumerate(feature_names):
        group = assign_group(name)
        groups.setdefault(group, []).append(index)
        feature_map.append({
            "feature_index": index,
            "feature_name": str(name),
            "group": group,
        })

    if sum(len(indices) for indices in groups.values()) != X.shape[1]:
        raise ValueError("Feature grouping did not account for every column.")

    with (OUT_DIR / "feature_group_mapping.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["feature_index", "feature_name", "group"],
        )
        writer.writeheader()
        writer.writerows(feature_map)

    print("Validation samples:", len(y))
    print("Features:", X.shape[1])
    print("Class counts:", counts)
    print("Feature grouping:")
    for group, indices in groups.items():
        print(f"  {group}: {len(indices)} features")

    positive_index = list(model.classes_).index(1)

    baseline_probabilities = model.predict_proba(X)[:, positive_index]
    baseline_auc = float(roc_auc_score(y, baseline_probabilities))
    baseline_ap = float(average_precision_score(y, baseline_probabilities))

    print(f"\nBaseline validation AUROC: {baseline_auc:.4f}")
    print(f"Baseline validation AP:    {baseline_ap:.4f}")
    print(f"\nRunning {N_REPEATS} permutations per group...")

    rng = np.random.default_rng(SEED)
    repeat_rows = []

    for group, indices in groups.items():
        print(f"\nPermuting {group} ({len(indices)} features)...")

        for repeat in range(1, N_REPEATS + 1):
            permutation = rng.permutation(len(y))
            X_permuted = X.copy()

            # Apply the same row permutation to every feature in this
            # group, preserving relationships within the feature family.
            X_permuted[:, indices] = X[permutation][:, indices]

            probabilities = model.predict_proba(
                X_permuted
            )[:, positive_index]

            permuted_auc = float(roc_auc_score(y, probabilities))
            permuted_ap = float(average_precision_score(y, probabilities))

            repeat_rows.append({
                "group": group,
                "repeat": repeat,
                "permuted_auroc": permuted_auc,
                "auroc_drop": baseline_auc - permuted_auc,
                "permuted_average_precision": permuted_ap,
                "average_precision_drop": baseline_ap - permuted_ap,
            })

    with (OUT_DIR / "permutation_repeat_scores.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(repeat_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(repeat_rows)

    summary_rows = []

    for group, indices in groups.items():
        rows = [r for r in repeat_rows if r["group"] == group]

        auc_drops = np.asarray(
            [r["auroc_drop"] for r in rows],
            dtype=float,
        )
        ap_drops = np.asarray(
            [r["average_precision_drop"] for r in rows],
            dtype=float,
        )

        summary_rows.append({
            "group": group,
            "feature_count": len(indices),
            "mean_auroc_drop": float(auc_drops.mean()),
            "std_auroc_drop": float(auc_drops.std(ddof=1)),
            "mean_average_precision_drop": float(ap_drops.mean()),
            "std_average_precision_drop": float(ap_drops.std(ddof=1)),
        })

    summary_rows.sort(
        key=lambda row: row["mean_average_precision_drop"],
        reverse=True,
    )

    with (OUT_DIR / "group_permutation_importance.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(summary_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    summary = {
        "experiment": "random_forest_hog_lbp_glcm_v1",
        "analysis": "group_wise_permutation_importance",
        "scope": "validation_only",
        "validation_count": len(y),
        "feature_count": X.shape[1],
        "baseline_validation_auroc": baseline_auc,
        "baseline_validation_average_precision": baseline_ap,
        "permutations_per_group": N_REPEATS,
        "random_seed": SEED,
        "group_results": summary_rows,
        "test_manifest_opened": False,
        "test_images_loaded": False,
        "model_retrained": False,
        "existing_model_modified": False,
        "source_data_modified": False,
        "interpretation_note": (
            "Positive metric drop means the trained model relied on that "
            "feature group for validation performance. Negative drop means "
            "permutation improved the metric. This is model-reliance analysis, "
            "not proof of causal or clinical importance."
        ),
    }

    (OUT_DIR / "group_permutation_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    # AUROC permutation-drop plot.
    plot_rows = sorted(
        summary_rows,
        key=lambda row: row["mean_auroc_drop"],
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(
        [row["group"] for row in plot_rows],
        [row["mean_auroc_drop"] for row in plot_rows],
        xerr=[row["std_auroc_drop"] for row in plot_rows],
        capsize=4,
    )
    ax.axvline(0, linewidth=1)
    ax.set_xlabel("Decrease in validation AUROC after permutation")
    ax.set_title("Group-wise permutation importance — AUROC")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "group_permutation_auroc.png", dpi=160)
    plt.close(fig)

    # Average-precision permutation-drop plot.
    plot_rows = sorted(
        summary_rows,
        key=lambda row: row["mean_average_precision_drop"],
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(
        [row["group"] for row in plot_rows],
        [row["mean_average_precision_drop"] for row in plot_rows],
        xerr=[row["std_average_precision_drop"] for row in plot_rows],
        capsize=4,
    )
    ax.axvline(0, linewidth=1)
    ax.set_xlabel("Decrease in validation average precision after permutation")
    ax.set_title("Group-wise permutation importance — Average Precision")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "group_permutation_ap.png", dpi=160)
    plt.close(fig)

    print("\n" + "=" * 68)
    print("GROUP-WISE PERMUTATION RESULTS")
    print("=" * 68)

    for row in summary_rows:
        print(
            f"\n{row['group']} ({row['feature_count']} features)"
            f"\n  AUROC drop: {row['mean_auroc_drop']:+.5f}"
            f" +/- {row['std_auroc_drop']:.5f}"
            f"\n  AP drop:    {row['mean_average_precision_drop']:+.5f}"
            f" +/- {row['std_average_precision_drop']:.5f}"
        )

    print("\nAnalysis directory:", OUT_DIR)
    print("Model retrained: NO")
    print("Test data used: NO")
    print("Existing model modified: NO")
    print("=" * 68)


if __name__ == "__main__":
    main()
