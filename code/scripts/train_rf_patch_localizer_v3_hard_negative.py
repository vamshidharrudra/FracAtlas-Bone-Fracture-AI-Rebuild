from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter
import csv
import hashlib
import json
import sys

import joblib
import numpy as np
from PIL import Image
from scipy import ndimage

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "scripts"))

import train_rf_patch_localizer_v2_multiscale as v2


V2_RUN = ROOT / "results/experiments/rf_patch_localizer_v2_multiscale_20261113_204506_421274"
V2_MODEL_PATH = V2_RUN / "rf_patch_localizer_v2.joblib"
V2_SMOKE_METRICS = V2_RUN / "validation_image_metrics.csv"

TRAIN_MANIFEST = ROOT / "data/portable/manifests/split_v1_train.csv"
VALID_MANIFEST = ROOT / "data/portable/manifests/split_v1_valid.csv"

MASK_ROOT = ROOT / "data/derived/localization_masks_v2"
MASK_MANIFEST = ROOT / "data/portable/derived/localization_masks_v2/mask_manifest.csv"

SEED = 42
MINING_SEED = 2027

MINING_IMAGE_COUNT = 800
MAX_HARD_NEGATIVES_PER_IMAGE = 24
MIN_HARD_NEGATIVE_PROBABILITY = 0.50
MIN_HARD_NEGATIVE_SPACING = 8
MIN_DISTANCE_FROM_BASE_NEGATIVE = 8
CANDIDATE_GRID_STEP = 4

N_TREES = 120
MAX_DEPTH = 18
MIN_SAMPLES_LEAF = 3

CHUNK = 4096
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
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def mine_candidates(v2_model, context, content, base_negative_coords):
    size = v2.SIZE
    radius = v2.RADIUS

    # Coarse grid reduces inference cost.
    coords = np.arange(radius, size - radius, CANDIDATE_GRID_STEP)
    gy, gx = np.meshgrid(coords, coords, indexing="ij")

    candidate_y = gy.ravel()
    candidate_x = gx.ravel()

    allowed = content[candidate_y, candidate_x]

    # Avoid reusing or sampling immediately beside the original
    # randomly selected negative centres.
    if len(base_negative_coords):
        sampled_map = np.zeros((size, size), dtype=bool)
        sampled_map[
            base_negative_coords[:, 0],
            base_negative_coords[:, 1],
        ] = True

        distance = ndimage.distance_transform_edt(~sampled_map)

        allowed &= (
            distance[candidate_y, candidate_x]
            >= MIN_DISTANCE_FROM_BASE_NEGATIVE
        )

    candidate_y = candidate_y[allowed]
    candidate_x = candidate_x[allowed]

    if len(candidate_y) == 0:
        return np.empty((0, 2), dtype=np.int64), np.empty(0)

    scores = np.empty(len(candidate_y), dtype=np.float32)

    for start in range(0, len(candidate_y), CHUNK):
        end = min(start + CHUNK, len(candidate_y))

        features = v2.extract_features(
            context,
            candidate_y[start:end],
            candidate_x[start:end],
        )

        scores[start:end] = v2_model.predict_proba(features)[:, 1]

    # Sort by predicted fracture probability.
    order = np.argsort(scores)[::-1]

    selected = []

    min_score_squared = MIN_HARD_NEGATIVE_SPACING ** 2

    for idx in order:
        score = float(scores[idx])

        if score < MIN_HARD_NEGATIVE_PROBABILITY:
            break

        y = int(candidate_y[idx])
        x = int(candidate_x[idx])

        # Non-maximum suppression: avoid repeatedly selecting
        # almost identical patches from the same hotspot.
        too_close = False

        for old_y, old_x, _ in selected:
            if (
                (y - old_y) ** 2 + (x - old_x) ** 2
                < min_score_squared
            ):
                too_close = True
                break

        if not too_close:
            selected.append((y, x, score))

        if len(selected) >= MAX_HARD_NEGATIVES_PER_IMAGE:
            break

    if not selected:
        return np.empty((0, 2), dtype=np.int64), np.empty(0)

    selected_coords = np.asarray(
        [[y, x] for y, x, _ in selected],
        dtype=np.int64,
    )

    selected_scores = np.asarray(
        [score for _, _, score in selected],
        dtype=np.float32,
    )

    return selected_coords, selected_scores


def score_metrics(y, scores):
    y = np.asarray(y, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)

    pred = scores >= 0.50

    tp = int(np.sum(pred & y))
    fp = int(np.sum(pred & ~y))
    fn = int(np.sum(~pred & y))
    tn = int(np.sum(~pred & ~y))

    result = {
        "pixel_roc_auc": (
            float(roc_auc_score(y, scores))
            if y.any() and (~y).any() else None
        ),
        "pixel_average_precision": (
            float(average_precision_score(y, scores))
            if y.any() else None
        ),
        "precision_at_0_50": float(
            precision_score(y, pred, zero_division=0)
        ),
        "recall_at_0_50": float(
            recall_score(y, pred, zero_division=0)
        ),
        "f1_at_0_50": float(
            f1_score(y, pred, zero_division=0)
        ),
        "dice_at_0_50": (
            2 * tp / (2 * tp + fp + fn)
            if 2 * tp + fp + fn else 0.0
        ),
        "iou_at_0_50": (
            tp / (tp + fp + fn)
            if tp + fp + fn else 0.0
        ),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }

    return result


def topk_metrics(cases):
    rows = []

    for case in cases:
        if case["label"] != 1:
            continue

        y = case["y"]
        scores = case["scores"]

        for fraction in TOP_FRACTIONS:
            k = max(1, int(np.ceil(fraction * len(scores))))
            selected = np.argpartition(scores, -k)[-k:]

            pred = np.zeros(len(scores), dtype=bool)
            pred[selected] = True

            tp = int(np.sum(pred & y))
            fp = int(np.sum(pred & ~y))
            fn = int(np.sum(~pred & y))

            rows.append({
                "image_id": case["image_id"],
                "top_fraction": fraction,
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
        }

    return rows, summary


def save_figure(gray, mask, probability, image_id, path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    axes[0].imshow(gray, cmap="gray")
    axes[0].set_title("Original X-ray")

    heat = axes[1].imshow(
        probability,
        cmap="magma",
        vmin=0,
        vmax=1,
    )
    axes[1].set_title("V3 RF probability")
    fig.colorbar(heat, ax=axes[1], fraction=0.046)

    axes[2].imshow(gray, cmap="gray")

    if mask.any():
        axes[2].contour(
            mask.astype(np.uint8),
            levels=[0.5],
            colors=["lime"],
            linewidths=0.9,
        )

    axes[2].set_title("Ground truth (green)")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(f"V3 Hard-Negative RF: {image_id}")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main():
    started = perf_counter()

    for path in [
        V2_MODEL_PATH,
        V2_SMOKE_METRICS,
        TRAIN_MANIFEST,
        VALID_MANIFEST,
        MASK_MANIFEST,
    ]:
        if not path.is_file():
            raise FileNotFoundError(path)

    v2_hash_before = sha256_file(V2_MODEL_PATH)

    v2_bundle = joblib.load(V2_MODEL_PATH)
    v2_model = v2_bundle["model"]

    if v2_bundle["version"] != "v2_multiscale_hog_gradient":
        raise ValueError("Unexpected V2 model.")

    if v2_model.n_features_in_ != 293:
        raise ValueError("Unexpected V2 feature dimensions.")

    train_rows = read_csv(TRAIN_MANIFEST)
    valid_rows = read_csv(VALID_MANIFEST)
    mask_rows = read_csv(MASK_MANIFEST)

    train = {r["image_id"].lower(): r for r in train_rows}
    valid = {r["image_id"].lower(): r for r in valid_rows}
    masks = {r["image_id"].lower(): r for r in mask_rows}

    if len(train) != 2730 or len(valid) != 586:
        raise ValueError("Unexpected split sizes.")

    if set(train) & set(valid):
        raise ValueError("Training/validation leakage.")

    for key in train:
        if masks[key]["split"].lower() != "train":
            raise ValueError(f"Training mask split mismatch: {key}")

    for key in valid:
        if masks[key]["split"].lower() != "valid":
            raise ValueError(f"Validation mask split mismatch: {key}")

    by_label = {
        label: sorted(
            key for key, row in train.items()
            if int(row["label"]) == label
        )
        for label in [0, 1]
    }

    if len(by_label[1]) != 478 or len(by_label[0]) != 2252:
        raise ValueError("Unexpected training class counts.")

    smoke_rows = read_csv(V2_SMOKE_METRICS)

    if len(smoke_rows) != 16:
        raise ValueError("V2 smoke validation must contain 16 images.")

    smoke_ids = [r["image_id"].lower() for r in smoke_rows]

    if not set(smoke_ids).issubset(valid):
        raise ValueError("V2 smoke set is not from validation.")

    # Fixed subset of normal TRAINING images for hard-negative mining.
    mining_rng = np.random.default_rng(MINING_SEED)

    mining_pool = by_label[0]

    mining_ids = sorted(
        mining_rng.choice(
            mining_pool,
            size=MINING_IMAGE_COUNT,
            replace=False,
        ).tolist()
    )

    mining_set = set(mining_ids)

    output = ROOT / "results/experiments" / (
        "rf_patch_localizer_v3_hard_negative_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    output.mkdir(parents=True)
    figure_dir = output / "validation_heatmaps"
    figure_dir.mkdir()

    print("=" * 70)
    print("RANDOM FOREST V3: HARD-NEGATIVE MINING")
    print("=" * 70)
    print("Training images:", len(train))
    print("Normal images selected for mining:", len(mining_ids))
    print("Hard negative limit per mined image:", MAX_HARD_NEGATIVES_PER_IMAGE)
    print("Minimum V2 mining probability:", MIN_HARD_NEGATIVE_PROBABILITY)
    print("Validation comparison images:", len(smoke_rows))

    # Reproduce V2's original training patch sampling exactly.
    base_rng = np.random.default_rng(SEED)

    feature_batches = []
    label_batches = []

    positive_count = 0
    base_negative_count = 0
    hard_negative_count = 0

    sampling_rows = []
    hard_rows = []

    print("\nRebuilding original V2 training samples and mining hard negatives...")

    for index, image_id in enumerate(sorted(train), start=1):
        row = train[image_id]
        mask_row = masks[image_id]
        label = int(row["label"])

        gray, mask, content = v2.load_image_and_mask(mask_row)
        context = v2.prepare_context(gray)

        positive_coords = np.empty((0, 2), dtype=np.int64)
        negative_coords = np.empty((0, 2), dtype=np.int64)

        # Preserve the original V2 sampling sequence.
        if label == 1:
            positive_coords = v2.sample_coords(
                mask & content,
                v2.POS_PER_IMAGE,
                base_rng,
            )

            distance = ndimage.distance_transform_edt(~mask)

            negative_region = (
                content & ~mask & (distance >= 3)
            )

            negative_coords = v2.sample_coords(
                negative_region,
                v2.BG_PER_FRACTURE_IMAGE,
                base_rng,
            )
        else:
            negative_coords = v2.sample_coords(
                content,
                v2.BG_PER_NORMAL_IMAGE,
                base_rng,
            )

        if len(positive_coords):
            features = v2.extract_features(
                context,
                positive_coords[:, 0],
                positive_coords[:, 1],
            )

            feature_batches.append(features)
            label_batches.append(
                np.ones(len(features), dtype=np.uint8)
            )
            positive_count += len(features)

        if len(negative_coords):
            features = v2.extract_features(
                context,
                negative_coords[:, 0],
                negative_coords[:, 1],
            )

            feature_batches.append(features)
            label_batches.append(
                np.zeros(len(features), dtype=np.uint8)
            )
            base_negative_count += len(features)

        hard_coords = np.empty((0, 2), dtype=np.int64)
        hard_scores = np.empty(0, dtype=np.float32)

        if image_id in mining_set:
            hard_coords, hard_scores = mine_candidates(
                v2_model,
                context,
                content,
                negative_coords,
            )

            if len(hard_coords):
                hard_features = v2.extract_features(
                    context,
                    hard_coords[:, 0],
                    hard_coords[:, 1],
                )

                feature_batches.append(hard_features)
                label_batches.append(
                    np.zeros(len(hard_features), dtype=np.uint8)
                )

                hard_negative_count += len(hard_features)

                for (y, x), score in zip(hard_coords, hard_scores):
                    hard_rows.append({
                        "image_id": row["image_id"],
                        "y_192": int(y),
                        "x_192": int(x),
                        "v2_fracture_probability": float(score),
                        "new_training_label": 0,
                    })

        sampling_rows.append({
            "image_id": row["image_id"],
            "label": label,
            "original_positive_patches": len(positive_coords),
            "original_negative_patches": len(negative_coords),
            "new_hard_negative_patches": len(hard_coords),
        })

        if index % 250 == 0:
            print(
                f"{index}/2730 | "
                f"positive={positive_count:,} | "
                f"base_negative={base_negative_count:,} | "
                f"hard_negative={hard_negative_count:,}"
            )

    if positive_count != 55377:
        raise RuntimeError(
            f"V2 positive sampling reproduction mismatch: {positive_count}"
        )

    if base_negative_count != 96240:
        raise RuntimeError(
            f"V2 negative sampling reproduction mismatch: {base_negative_count}"
        )

    if hard_negative_count == 0:
        raise RuntimeError("No hard-negative candidates were selected.")

    X_train = np.concatenate(feature_batches, axis=0)
    y_train = np.concatenate(label_batches)

    del feature_batches, label_batches

    names = v2.feature_names()

    if X_train.shape != (len(y_train), 293):
        raise ValueError(f"Unexpected V3 training feature matrix: {X_train.shape}")

    if not np.isfinite(X_train).all():
        raise ValueError("Non-finite V3 training feature values.")

    print("\nV3 TRAINING DATA")
    print("Positive patches:", positive_count)
    print("Original negative patches:", base_negative_count)
    print("Added hard negatives:", hard_negative_count)
    print("Total negative patches:", base_negative_count + hard_negative_count)
    print("Total patches:", len(y_train))

    print("\nTraining V3 Random Forest...")

    model = RandomForestClassifier(
        n_estimators=N_TREES,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        max_features="sqrt",
        class_weight="balanced_subsample",
        bootstrap=True,
        max_samples=0.85,
        n_jobs=-1,
        random_state=SEED,
    )

    model.fit(X_train, y_train)

    bundle = {
        "model": model,
        "model_type": "RandomForestClassifier",
        "version": "v3_hard_negative_mining",
        "feature_names": names,
        "feature_count": len(names),
        "patch_size": v2.PATCH,
        "image_size": v2.SIZE,
        "threshold": 0.50,
        "seed": SEED,
        "v2_model_sha256": v2_hash_before,
        "mining_image_count": len(mining_ids),
        "hard_negative_probability_floor": MIN_HARD_NEGATIVE_PROBABILITY,
        "hard_negative_spacing": MIN_HARD_NEGATIVE_SPACING,
        "positive_training_patches": positive_count,
        "original_negative_training_patches": base_negative_count,
        "hard_negative_training_patches": hard_negative_count,
    }

    model_path = output / "rf_patch_localizer_v3.joblib"
    joblib.dump(bundle, model_path, compress=3)

    write_csv(output / "training_sampling.csv", sampling_rows)
    write_csv(output / "hard_negative_manifest.csv", hard_rows)

    importance_rows = [
        {"feature": name, "importance": float(importance)}
        for name, importance in sorted(
            zip(names, model.feature_importances_),
            key=lambda item: item[1],
            reverse=True,
        )
    ]

    write_csv(output / "feature_importance.csv", importance_rows)

    print("\nV3 MODEL TRAINED AND SAVED.")
    print("\nComparing V2 and V3 on the exact same 16 validation images...")

    pooled = {
        "V2": {"labels": [], "scores": []},
        "V3": {"labels": [], "scores": []},
    }

    cases_v2 = []
    cases_v3 = []
    per_image = []

    for index, smoke_row in enumerate(smoke_rows, start=1):
        image_id = smoke_row["image_id"]
        key = image_id.lower()

        if key not in valid:
            raise ValueError(f"Validation image missing: {image_id}")

        row = valid[key]
        mask_row = masks[key]

        gray, mask, content = v2.load_image_and_mask(mask_row)

        v2_map_path = V2_RUN / (
            f"{Path(image_id).stem}_probability_map.npy"
        )

        if not v2_map_path.is_file():
            raise FileNotFoundError(v2_map_path)

        old_probability = np.load(
            v2_map_path,
            allow_pickle=False,
        ).astype(np.float32)

        if old_probability.shape != mask.shape:
            raise ValueError(f"V2 map shape mismatch: {image_id}")

        context = v2.prepare_context(gray)
        new_probability = v2.predict_map(
            model,
            context,
            content,
        )

        y = mask[content].astype(bool)
        old_scores = old_probability[content].astype(np.float64)
        new_scores = new_probability[content].astype(np.float64)

        if not np.isfinite(new_scores).all():
            raise ValueError(f"Invalid V3 probabilities: {image_id}")

        pooled["V2"]["labels"].append(y)
        pooled["V2"]["scores"].append(old_scores)

        pooled["V3"]["labels"].append(y)
        pooled["V3"]["scores"].append(new_scores)

        old_metrics = score_metrics(y, old_scores)
        new_metrics = score_metrics(y, new_scores)

        cases_v2.append({
            "image_id": image_id,
            "label": int(row["label"]),
            "y": y,
            "scores": old_scores,
        })

        cases_v3.append({
            "image_id": image_id,
            "label": int(row["label"]),
            "y": y,
            "scores": new_scores,
        })

        per_image.append({
            "image_id": image_id,
            "label": int(row["label"]),
            "v2_dice_at_0_50": old_metrics["dice_at_0_50"],
            "v3_dice_at_0_50": new_metrics["dice_at_0_50"],
            "v2_pixel_auc": old_metrics["pixel_roc_auc"],
            "v3_pixel_auc": new_metrics["pixel_roc_auc"],
            "v2_pixel_ap": old_metrics["pixel_average_precision"],
            "v3_pixel_ap": new_metrics["pixel_average_precision"],
        })

        np.save(
            output / f"{Path(image_id).stem}_v3_probability_map.npy",
            new_probability,
            allow_pickle=False,
        )

        save_figure(
            gray,
            mask,
            new_probability,
            image_id,
            figure_dir / f"{Path(image_id).stem}_v3.png",
        )

        print(
            f"{index}/16 {image_id} | "
            f"V2 Dice={old_metrics['dice_at_0_50']:.4f} | "
            f"V3 Dice={new_metrics['dice_at_0_50']:.4f}"
        )

    comparisons = {}

    for model_name in ["V2", "V3"]:
        all_y = np.concatenate(pooled[model_name]["labels"])
        all_scores = np.concatenate(pooled[model_name]["scores"])

        metrics = score_metrics(all_y, all_scores)

        cases = cases_v2 if model_name == "V2" else cases_v3
        _, topk = topk_metrics(cases)

        comparisons[model_name] = {
            **metrics,
            "topk_positive_image_metrics": topk,
        }

    write_csv(output / "same_16_image_comparison.csv", per_image)

    _, v2_topk_rows = topk_metrics(cases_v2)
    _, v3_topk_rows = topk_metrics(cases_v3)

    topk_comparison = []

    for fraction in TOP_FRACTIONS:
        topk_comparison.append({
            "top_fraction": fraction,
            "v2_mean_precision": v2_topk_rows[str(fraction)]["mean_precision"],
            "v3_mean_precision": v3_topk_rows[str(fraction)]["mean_precision"],
            "v2_mean_recall": v2_topk_rows[str(fraction)]["mean_recall"],
            "v3_mean_recall": v3_topk_rows[str(fraction)]["mean_recall"],
            "v2_mean_dice": v2_topk_rows[str(fraction)]["mean_dice"],
            "v3_mean_dice": v3_topk_rows[str(fraction)]["mean_dice"],
        })

    write_csv(output / "topk_comparison.csv", topk_comparison)

    v2_hash_after = sha256_file(V2_MODEL_PATH)

    if v2_hash_after != v2_hash_before:
        raise RuntimeError("V2 model changed during V3 experiment.")

    summary = {
        "status": "COMPLETED",
        "experiment": "rf_patch_localizer_v3_hard_negative",
        "v2_model_sha256": v2_hash_before,
        "mining": {
            "training_normal_images_selected": len(mining_ids),
            "candidate_grid_step": CANDIDATE_GRID_STEP,
            "minimum_v2_probability": MIN_HARD_NEGATIVE_PROBABILITY,
            "maximum_hard_negatives_per_image": MAX_HARD_NEGATIVES_PER_IMAGE,
            "minimum_spacing": MIN_HARD_NEGATIVE_SPACING,
            "minimum_distance_from_original_negative_samples": MIN_DISTANCE_FROM_BASE_NEGATIVE,
            "hard_negative_patches_added": hard_negative_count,
        },
        "training": {
            "positive_patches": positive_count,
            "original_negative_patches": base_negative_count,
            "new_hard_negative_patches": hard_negative_count,
            "total_negative_patches": base_negative_count + hard_negative_count,
            "total_patches": len(y_train),
            "feature_count": len(names),
            "trees": N_TREES,
        },
        "same_16_validation_comparison": comparisons,
        "topk_comparison": topk_comparison,
        "validation_images": 16,
        "validation_used_for_training": False,
        "test_data_accessed": False,
        "v2_model_modified": False,
        "image_level_rf_modified": False,
        "limitations": [
            "Hard-negative mining uses V2 predictions on training images only.",
            "The mined patch candidates were not the original sampled patch centres.",
            "This is a first hard-negative iteration, not final model selection.",
            "Comparison uses the same 16-image validation smoke set.",
            "Full validation must be run before choosing between V2 and V3."
        ],
        "elapsed_seconds": perf_counter() - started,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("V3 HARD-NEGATIVE EXPERIMENT COMPLETE")
    print("=" * 70)

    for name in ["V2", "V3"]:
        metrics = comparisons[name]

        print(f"\n{name}")
        print("Pixel ROC-AUC:", metrics["pixel_roc_auc"])
        print("Pixel AP:", metrics["pixel_average_precision"])
        print("Dice@0.50:", metrics["dice_at_0_50"])
        print("IoU@0.50:", metrics["iou_at_0_50"])

        for fraction, values in metrics["topk_positive_image_metrics"].items():
            print(
                f"Top {float(fraction):.0%} mean Dice:",
                values["mean_dice"],
            )

    print("\nHard-negative patches added:", hard_negative_count)
    print("Test data accessed: NO")
    print("V2 model modified: NO")
    print("Image-level model modified: NO")
    print("Output:", output)
    print("Elapsed seconds:", round(perf_counter() - started, 2))
    print("=" * 70)


if __name__ == "__main__":
    main()
