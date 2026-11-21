from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter
import csv
import hashlib
import json
import sys

import joblib
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage
from numpy.lib.stride_tricks import sliding_window_view

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]

CODE_ROOT = ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from config.settings import resolve_dataset_path
sys.path.insert(0, str(ROOT / "code" / "scripts"))

import train_rf_feature_baseline as rf_code

SIZE = 192
PATCH = 15
RADIUS = 7
N_TREES = 120
SEED = 42

POS_PER_IMAGE = 200
BG_PER_FRACTURE_IMAGE = 60
BG_PER_NORMAL_IMAGE = 30

VALIDATION_PER_CLASS = 8
CHUNK = 4096

TRAIN_MANIFEST = ROOT / "data/portable/manifests/split_v1_train.csv"
VALID_MANIFEST = ROOT / "data/portable/manifests/split_v1_valid.csv"

MASK_ROOT = ROOT / "data/derived/localization_masks_v2"
MASK_MANIFEST = ROOT / "data/portable/derived/localization_masks_v2/mask_manifest.csv"


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_image_and_mask(mask_row):
    image_path = resolve_dataset_path(mask_row["source_image_path"])
    mask_path = (MASK_ROOT / mask_row["combined_mask_path"]).resolve()

    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    if not mask_path.is_relative_to(MASK_ROOT.resolve()):
        raise ValueError("Mask path escapes localization mask directory.")

    if not mask_path.is_file():
        raise FileNotFoundError(mask_path)

    if sha256(image_path).lower() != mask_row["source_sha256"].lower():
        raise ValueError(f"Image checksum mismatch: {image_path.name}")

    if sha256(mask_path).lower() != mask_row["combined_mask_sha256"].lower():
        raise ValueError(f"Mask checksum mismatch: {mask_path.name}")

    with Image.open(image_path) as source:
        original = ImageOps.exif_transpose(source).convert("L")
        original.load()

    square, (x0, y0, x1, y1) = rf_code.letterbox(original, SIZE)
    gray = np.asarray(square, dtype=np.uint8)

    with Image.open(mask_path) as mask_file:
        original_mask = np.asarray(mask_file.convert("L"))

    if original_mask.shape != (original.height, original.width):
        raise ValueError(f"Image/mask size mismatch: {image_path.name}")

    if not set(np.unique(original_mask).tolist()).issubset({0, 255}):
        raise ValueError(f"Non-binary mask: {mask_path.name}")

    resized = Image.fromarray(original_mask).resize(
        (x1 - x0, y1 - y0),
        Image.Resampling.NEAREST,
    )

    mask = np.zeros((SIZE, SIZE), dtype=bool)
    mask[y0:y1, x0:x1] = np.asarray(resized) > 0

    content = np.zeros((SIZE, SIZE), dtype=bool)
    content[y0:y1, x0:x1] = True

    return gray, mask, content


def prepare_context(gray):
    image = gray.astype(np.float32) / 255.0

    # Raw local 15x15 patch.
    padded15 = np.pad(
        image, ((RADIUS, RADIUS), (RADIUS, RADIUS)), mode="reflect"
    )
    windows15 = sliding_window_view(padded15, (PATCH, PATCH))

    # Larger 31x31 context, sampled on a centered 7x7 grid.
    padded31 = np.pad(image, ((15, 15), (15, 15)), mode="reflect")
    offsets = np.array([-12, -8, -4, 0, 4, 8, 12])

    # Local gradients and unsigned orientation histograms.
    gx = ndimage.sobel(image, axis=1, mode="reflect") / 8.0
    gy = ndimage.sobel(image, axis=0, mode="reflect") / 8.0

    magnitude = np.hypot(gx, gy)
    angle = np.mod(np.arctan2(gy, gx), np.pi)
    orientation = np.minimum(
        (angle * (9.0 / np.pi)).astype(np.int8), 8
    )

    hog_maps = np.stack([
        ndimage.uniform_filter(
            np.where(orientation == b, magnitude, 0.0),
            size=PATCH,
            mode="reflect",
        )
        for b in range(9)
    ], axis=-1)

    hog_total = hog_maps.sum(axis=-1, keepdims=True)
    hog_maps = hog_maps / np.maximum(hog_total, 1e-8)

    stats_maps = {}

    for size in [7, 15, 31]:
        mean = ndimage.uniform_filter(image, size=size, mode="reflect")
        second = ndimage.uniform_filter(
            image * image, size=size, mode="reflect"
        )
        std = np.sqrt(np.maximum(second - mean * mean, 0.0))
        stats_maps[size] = (mean, std)

    grad_mean = ndimage.uniform_filter(
        magnitude, size=PATCH, mode="reflect"
    )
    grad_second = ndimage.uniform_filter(
        magnitude * magnitude, size=PATCH, mode="reflect"
    )
    grad_std = np.sqrt(
        np.maximum(grad_second - grad_mean * grad_mean, 0.0)
    )

    return {
        "image": image,
        "windows15": windows15,
        "padded31": padded31,
        "offsets": offsets,
        "hog": hog_maps,
        "stats": stats_maps,
        "grad_mean": grad_mean,
        "grad_std": grad_std,
    }


def extract_features(context, ys, xs):
    if len(ys) == 0:
        return np.empty((0, 293), dtype=np.float32)

    windows = context["windows15"]
    patches = windows[ys, xs].astype(np.float32)

    mean15 = patches.mean(axis=(1, 2))
    std15 = patches.std(axis=(1, 2))

    raw_normalized = (
        patches - mean15[:, None, None]
    ) / np.maximum(std15[:, None, None], 0.05)

    raw_features = raw_normalized.reshape(len(ys), 225)

    offsets = context["offsets"]
    padded31 = context["padded31"]

    yi = ys[:, None, None] + 15 + offsets[None, :, None]
    xi = xs[:, None, None] + 15 + offsets[None, None, :]

    context_patch = padded31[yi, xi].astype(np.float32)

    mean31 = context["stats"][31][0][ys, xs]
    std31 = context["stats"][31][1][ys, xs]

    context_normalized = (
        context_patch - mean31[:, None, None]
    ) / np.maximum(std31[:, None, None], 0.05)

    context_features = context_normalized.reshape(len(ys), 49)

    hog_features = context["hog"][ys, xs]

    stats = context["stats"]

    summary_features = np.column_stack([
        stats[7][0][ys, xs],
        stats[7][1][ys, xs],
        stats[15][0][ys, xs],
        stats[15][1][ys, xs],
        mean31,
        std31,
        context["grad_mean"][ys, xs],
        context["grad_std"][ys, xs],
        context["image"][ys, xs],
        context["image"][ys, xs] - stats[15][0][ys, xs],
    ])

    return np.concatenate([
        raw_features,
        context_features,
        hog_features,
        summary_features,
    ], axis=1).astype(np.float32)


def feature_names():
    return (
        [f"patch15_z_{i:03d}" for i in range(225)]
        + [f"context31_z_{i:02d}" for i in range(49)]
        + [f"hog_orientation_{i:02d}" for i in range(9)]
        + [
            "mean_7", "std_7",
            "mean_15", "std_15",
            "mean_31", "std_31",
            "gradient_mean_15", "gradient_std_15",
            "center_intensity", "center_contrast_15",
        ]
    )


def sample_coords(region, limit, rng):
    coords = np.argwhere(region)

    if len(coords) > limit:
        coords = coords[rng.choice(len(coords), limit, replace=False)]

    return coords


def predict_map(model, context, content):
    ys, xs = np.where(content)
    probability = np.zeros((SIZE, SIZE), dtype=np.float32)

    for start in range(0, len(ys), CHUNK):
        end = min(start + CHUNK, len(ys))

        features = extract_features(
            context, ys[start:end], xs[start:end]
        )

        probability[ys[start:end], xs[start:end]] = (
            model.predict_proba(features)[:, 1]
        )

    return probability


def save_heatmap(gray, mask, probability, image_id, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(gray, cmap="gray")
    axes[0].set_title("Original X-ray")

    heat = axes[1].imshow(
        probability, cmap="magma", vmin=0, vmax=1
    )
    axes[1].set_title("V2 RF probability heatmap")
    fig.colorbar(heat, ax=axes[1], fraction=0.046)

    axes[2].imshow(gray, cmap="gray")

    if mask.any():
        axes[2].contour(
            mask.astype(np.uint8), levels=[0.5],
            colors=["lime"], linewidths=0.9
        )

    top_k = max(1, int(np.ceil(0.01 * np.count_nonzero(probability))))
    valid = np.flatnonzero(probability.ravel())
    selected = valid[
        np.argpartition(probability.ravel()[valid], -top_k)[-top_k:]
    ]

    top_map = np.zeros(probability.size, dtype=bool)
    top_map[selected] = True
    top_map = top_map.reshape(probability.shape)

    axes[2].contour(
        top_map.astype(np.uint8), levels=[0.5],
        colors=["red"], linewidths=0.8
    )
    axes[2].set_title("Top 1% RF regions (red) / mask (green)")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(f"Multi-scale RF localization V2: {image_id}")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main():
    started = perf_counter()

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

    if not set(train).issubset(masks) or not set(valid).issubset(masks):
        raise ValueError("Missing train or validation mask.")

    for key in train:
        if masks[key]["split"].lower() != "train":
            raise ValueError(f"Wrong mask split: {key}")

    for key in valid:
        if masks[key]["split"].lower() != "valid":
            raise ValueError(f"Wrong mask split: {key}")

    by_label = {
        label: sorted(k for k, r in train.items() if int(r["label"]) == label)
        for label in [0, 1]
    }
    valid_by_label = {
        label: sorted(k for k, r in valid.items() if int(r["label"]) == label)
        for label in [0, 1]
    }

    if len(by_label[1]) != 478 or len(by_label[0]) != 2252:
        raise ValueError("Unexpected training class balance.")

    if len(valid_by_label[1]) != 103 or len(valid_by_label[0]) != 483:
        raise ValueError("Unexpected validation class balance.")

    output = ROOT / "results/experiments" / (
        "rf_patch_localizer_v2_multiscale_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    output.mkdir(parents=True)

    figures = output / "validation_heatmaps"
    figures.mkdir()

    rng = np.random.default_rng(SEED)
    feature_batches = []
    label_batches = []
    sampling_rows = []

    positive_count = negative_count = 0

    print("=" * 68)
    print("RANDOM FOREST PATCH LOCALIZER V2")
    print("MULTI-SCALE + HOG + GRADIENT FEATURES")
    print("=" * 68)
    print("Training images:", len(train))
    print("Validation images:", len(valid))
    print("Feature dimensions:", len(feature_names()))

    print("\nBuilding multi-scale training features...")

    for index, image_id in enumerate(sorted(train), start=1):
        row = train[image_id]
        mask_row = masks[image_id]
        label = int(row["label"])

        gray, mask, content = load_image_and_mask(mask_row)
        context = prepare_context(gray)

        positive_coords = np.empty((0, 2), dtype=np.int64)
        negative_coords = np.empty((0, 2), dtype=np.int64)

        if label == 1:
            positive_coords = sample_coords(
                mask & content, POS_PER_IMAGE, rng
            )

            distance = ndimage.distance_transform_edt(~mask)
            negative_coords = sample_coords(
                content & ~mask & (distance >= 3),
                BG_PER_FRACTURE_IMAGE,
                rng,
            )
        else:
            negative_coords = sample_coords(
                content, BG_PER_NORMAL_IMAGE, rng
            )

        for coords, target in [
            (positive_coords, 1),
            (negative_coords, 0),
        ]:
            if len(coords) == 0:
                continue

            features = extract_features(
                context, coords[:, 0], coords[:, 1]
            )

            feature_batches.append(features)
            label_batches.append(
                np.full(len(features), target, dtype=np.uint8)
            )

            if target == 1:
                positive_count += len(features)
            else:
                negative_count += len(features)

        sampling_rows.append({
            "image_id": row["image_id"],
            "label": label,
            "positive_samples": len(positive_coords),
            "negative_samples": len(negative_coords),
        })

        if index % 500 == 0:
            print(
                f"{index}/{len(train)} | "
                f"positive={positive_count:,} | "
                f"negative={negative_count:,}"
            )

    X = np.concatenate(feature_batches, axis=0)
    y = np.concatenate(label_batches)

    del feature_batches, label_batches

    names = feature_names()

    if X.shape[1] != len(names) or X.shape[1] != 293:
        raise ValueError(f"Feature shape mismatch: {X.shape}")

    if not np.isfinite(X).all():
        raise ValueError("Non-finite training features.")

    print("\nTraining patch count:", len(y))
    print("Positive patches:", positive_count)
    print("Negative patches:", negative_count)

    model = RandomForestClassifier(
        n_estimators=N_TREES,
        max_depth=18,
        min_samples_leaf=3,
        max_features="sqrt",
        class_weight="balanced_subsample",
        bootstrap=True,
        max_samples=0.85,
        n_jobs=-1,
        random_state=SEED,
    )

    print("\nTraining V2 Random Forest...")
    model.fit(X, y)

    bundle = {
        "model": model,
        "model_type": "RandomForestClassifier",
        "version": "v2_multiscale_hog_gradient",
        "feature_names": names,
        "patch_size": PATCH,
        "feature_count": len(names),
        "image_size": SIZE,
        "threshold": 0.50,
        "seed": SEED,
        "training_images": len(train),
        "positive_training_patches": positive_count,
        "negative_training_patches": negative_count,
    }

    joblib.dump(bundle, output / "rf_patch_localizer_v2.joblib", compress=3)

    with (output / "training_sampling.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(sampling_rows[0]))
        writer.writeheader()
        writer.writerows(sampling_rows)

    with (output / "feature_importance.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["feature", "importance"])
        for name, importance in sorted(
            zip(names, model.feature_importances_),
            key=lambda item: item[1],
            reverse=True,
        ):
            writer.writerow([name, float(importance)])

    print("\nV2 MODEL SAVED.")

    eval_rng = np.random.default_rng(2026)
    selected = []

    for label in [1, 0]:
        chosen = eval_rng.choice(
            valid_by_label[label],
            size=VALIDATION_PER_CLASS,
            replace=False,
        )
        selected.extend(sorted(chosen.tolist()))

    pooled_y = []
    pooled_p = []
    image_results = []
    topk_rows = []

    print("\nEvaluating the same 16 validation images as V1...")

    for i, image_id in enumerate(selected, start=1):
        row = valid[image_id]
        mask_row = masks[image_id]

        gray, mask, content = load_image_and_mask(mask_row)
        context = prepare_context(gray)
        probability = predict_map(model, context, content)

        y_image = mask[content].astype(bool)
        p_image = probability[content].astype(np.float64)

        pooled_y.append(y_image)
        pooled_p.append(p_image)

        predicted = p_image >= 0.50

        tp = int(np.sum(predicted & y_image))
        fp = int(np.sum(predicted & ~y_image))
        fn = int(np.sum(~predicted & y_image))

        dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0

        image_results.append({
            "image_id": row["image_id"],
            "label": int(row["label"]),
            "probability_mean_inside_mask": (
                float(probability[mask].mean()) if mask.any() else None
            ),
            "probability_mean_outside_mask": float(
                probability[content & ~mask].mean()
            ),
            "dice_at_0_50": dice,
            "predicted_fraction_at_0_50": float(predicted.mean()),
        })

        # Top-K diagnostics on positive images.
        if int(row["label"]) == 1:
            content_indices = np.flatnonzero(content.ravel())
            scores = probability.ravel()[content_indices]
            truth = mask.ravel()[content_indices]

            for fraction in [0.01, 0.02, 0.05]:
                k = max(1, int(np.ceil(fraction * len(scores))))
                chosen = np.argpartition(scores, -k)[-k:]

                top = np.zeros(len(scores), dtype=bool)
                top[chosen] = True

                t = int(np.sum(top & truth))
                f = int(np.sum(top & ~truth))
                missed = int(np.sum(~top & truth))

                topk_rows.append({
                    "image_id": row["image_id"],
                    "top_fraction": fraction,
                    "precision": t / k,
                    "recall": t / int(truth.sum()),
                    "dice": (
                        2 * t / (2 * t + f + missed)
                        if 2 * t + f + missed else 0.0
                    ),
                })

        np.save(
            output / f"{Path(image_id).stem}_probability_map.npy",
            probability,
            allow_pickle=False,
        )

        save_heatmap(
            gray, mask, probability,
            image_id,
            figures / f"{Path(image_id).stem}_v2.png",
        )

        print(f"  {i}/16 {image_id} | Dice@0.50={dice:.4f}")

    y_all = np.concatenate(pooled_y)
    p_all = np.concatenate(pooled_p)
    pred_all = p_all >= 0.50

    tp = int(np.sum(pred_all & y_all))
    fp = int(np.sum(pred_all & ~y_all))
    fn = int(np.sum(~pred_all & y_all))

    pooled = {
        "validation_images": len(selected),
        "pixel_roc_auc": float(roc_auc_score(y_all, p_all)),
        "pixel_average_precision": float(average_precision_score(y_all, p_all)),
        "precision_at_0_50": float(
            precision_score(y_all, pred_all, zero_division=0)
        ),
        "recall_at_0_50": float(
            recall_score(y_all, pred_all, zero_division=0)
        ),
        "f1_at_0_50": float(
            f1_score(y_all, pred_all, zero_division=0)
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
    }

    topk_summary = {}

    for fraction in [0.01, 0.02, 0.05]:
        subset = [r for r in topk_rows if r["top_fraction"] == fraction]
        topk_summary[str(fraction)] = {
            "mean_precision": float(np.mean([r["precision"] for r in subset])),
            "mean_recall": float(np.mean([r["recall"] for r in subset])),
            "mean_dice": float(np.mean([r["dice"] for r in subset])),
        }

    with (output / "validation_image_metrics.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(image_results[0]))
        writer.writeheader()
        writer.writerows(image_results)

    with (output / "topk_validation_metrics.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(topk_rows[0]))
        writer.writeheader()
        writer.writerows(topk_rows)

    summary = {
        "status": "COMPLETED",
        "experiment": "rf_patch_localizer_v2_multiscale",
        "patch_size": PATCH,
        "feature_count": len(names),
        "feature_groups": {
            "normalized_15x15_pixels": 225,
            "normalized_31x31_context_samples": 49,
            "local_hog_orientation_histogram": 9,
            "multiscale_intensity_gradient_statistics": 10,
        },
        "training_images": len(train),
        "positive_training_patches": positive_count,
        "negative_training_patches": negative_count,
        "pooled_validation_metrics": pooled,
        "positive_image_topk_metrics": topk_summary,
        "image_metrics": image_results,
        "test_data_accessed": False,
        "existing_image_level_rf_modified": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": perf_counter() - started,
    }

    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 68)
    print("V2 TRAINING AND VALIDATION COMPLETE")
    print("=" * 68)
    print("Positive patches:", positive_count)
    print("Negative patches:", negative_count)
    print("Pixel ROC-AUC:", pooled["pixel_roc_auc"])
    print("Pixel AP:", pooled["pixel_average_precision"])
    print("Dice at 0.50:", pooled["dice_at_0_50"])
    print("IoU at 0.50:", pooled["iou_at_0_50"])

    for fraction, values in topk_summary.items():
        print(
            f"Top {float(fraction):.0%}: "
            f"mean precision={values['mean_precision']:.4f}, "
            f"mean recall={values['mean_recall']:.4f}, "
            f"mean Dice={values['mean_dice']:.4f}"
        )

    print("Test data accessed: NO")
    print("Existing image RF modified: NO")
    print("Output:", output)
    print("Elapsed seconds:", round(perf_counter() - started, 2))
    print("=" * 68)


if __name__ == "__main__":
    main()
