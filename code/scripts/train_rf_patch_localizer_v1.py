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

import train_rf_feature_baseline as rf_code

SIZE = 192
PATCH = 15
RADIUS = PATCH // 2

MAX_POSITIVE_PER_IMAGE = 200
MAX_BACKGROUND_PER_POSITIVE_IMAGE = 60
MAX_NEGATIVE_PER_NORMAL_IMAGE = 30

N_ESTIMATORS = 120
MAX_DEPTH = 18
MIN_SAMPLES_LEAF = 3
SEED = 42

VALIDATION_IMAGES_PER_CLASS = 8
PREDICTION_CHUNK = 4096

TRAIN_MANIFEST = ROOT / "data/manifests/split_v1_train.csv"
VALID_MANIFEST = ROOT / "data/manifests/split_v1_valid.csv"

MASK_ROOT = ROOT / "data/derived/localization_masks_v2"
MASK_MANIFEST = MASK_ROOT / "mask_manifest.csv"


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def check_path(path, root=None):
    path = path.resolve()

    if root is not None and not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes allowed directory: {path}")

    if not path.is_file():
        raise FileNotFoundError(path)

    return path


def load_image_and_mask(mask_row):
    image_path = Path(mask_row["source_image_path"])
    mask_path = MASK_ROOT / mask_row["combined_mask_path"]

    image_path = check_path(image_path)
    mask_path = check_path(mask_path, MASK_ROOT)

    source_hash = sha256_file(image_path)

    if source_hash.lower() != mask_row["source_sha256"].lower():
        raise ValueError(f"Source image checksum mismatch: {image_path.name}")

    mask_hash = sha256_file(mask_path)

    if mask_hash.lower() != mask_row["combined_mask_sha256"].lower():
        raise ValueError(f"Mask checksum mismatch: {mask_path.name}")

    with Image.open(image_path) as source:
        original = ImageOps.exif_transpose(source).convert("L")
        original.load()

    square, (x0, y0, x1, y1) = rf_code.letterbox(original, SIZE)

    gray = np.asarray(square, dtype=np.uint8)

    with Image.open(mask_path) as mask_file:
        original_mask = np.asarray(mask_file.convert("L"))

    if original_mask.shape != (original.height, original.width):
        raise ValueError(f"Image/mask dimension mismatch: {image_path.name}")

    if not set(np.unique(original_mask).tolist()).issubset({0, 255}):
        raise ValueError(f"Non-binary mask: {mask_path.name}")

    resized_mask = Image.fromarray(
        original_mask
    ).resize(
        (x1 - x0, y1 - y0),
        Image.Resampling.NEAREST,
    )

    mask = np.zeros((SIZE, SIZE), dtype=bool)
    mask[y0:y1, x0:x1] = np.asarray(resized_mask) > 0

    content = np.zeros((SIZE, SIZE), dtype=bool)
    content[y0:y1, x0:x1] = True

    return gray, mask, content


def make_windows(gray):
    padded = np.pad(
        gray,
        ((RADIUS, RADIUS), (RADIUS, RADIUS)),
        mode="reflect",
    )

    return sliding_window_view(padded, (PATCH, PATCH))


def extract_patch_features(windows, ys, xs):
    patches = windows[ys, xs].astype(np.float32) / 255.0

    means = patches.mean(axis=(1, 2))
    stds = patches.std(axis=(1, 2))
    centers = patches[:, RADIUS, RADIUS]

    normalized = (
        patches - means[:, None, None]
    ) / np.maximum(stds[:, None, None], 0.05)

    local_features = normalized.reshape(len(ys), PATCH * PATCH)

    additional = np.column_stack([
        means,
        stds,
        centers,
        centers - means,
    ]).astype(np.float32)

    return np.concatenate(
        [local_features, additional],
        axis=1,
    ).astype(np.float32)


def sample_coordinates(region, limit, rng):
    coordinates = np.argwhere(region)

    if len(coordinates) > limit:
        selected = rng.choice(len(coordinates), limit, replace=False)
        coordinates = coordinates[selected]

    if len(coordinates) == 0:
        return np.empty((0, 2), dtype=np.int64)

    return coordinates


def feature_names():
    return (
        [f"patch_z_{i:03d}" for i in range(PATCH * PATCH)]
        + [
            "patch_mean",
            "patch_std",
            "center_intensity",
            "center_local_contrast",
        ]
    )


def predict_dense(model, gray, content):
    windows = make_windows(gray)

    ys, xs = np.where(content)

    probability = np.zeros((SIZE, SIZE), dtype=np.float32)

    for start in range(0, len(ys), PREDICTION_CHUNK):
        end = min(start + PREDICTION_CHUNK, len(ys))

        features = extract_patch_features(
            windows,
            ys[start:end],
            xs[start:end],
        )

        probability[ys[start:end], xs[start:end]] = (
            model.predict_proba(features)[:, 1]
        )

    return probability


def make_figure(gray, mask, probability, image_id, output_path):
    masked_probability = probability.copy()
    masked_probability[~np.isfinite(masked_probability)] = 0

    masked_probability[np.sum(gray == 0, axis=0) < 0] = 0

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(gray, cmap="gray")
    axes[0].set_title("Original X-ray")

    heat = axes[1].imshow(
        masked_probability,
        cmap="magma",
        vmin=0,
        vmax=1,
    )

    axes[1].set_title("RF fracture probability")
    fig.colorbar(heat, ax=axes[1], fraction=0.046)

    axes[2].imshow(gray, cmap="gray")

    if mask.any():
        axes[2].contour(
            mask.astype(np.uint8),
            levels=[0.5],
            colors=["lime"],
            linewidths=0.9,
        )

    prediction_mask = probability >= 0.50

    if prediction_mask.any():
        axes[2].contour(
            prediction_mask.astype(np.uint8),
            levels=[0.5],
            colors=["red"],
            linewidths=0.8,
        )

    axes[2].set_title("Ground truth (green) / RF (red)")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(f"Patch Random Forest Localization: {image_id}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main():
    started = perf_counter()

    for path in [TRAIN_MANIFEST, VALID_MANIFEST, MASK_MANIFEST]:
        if not path.is_file():
            raise FileNotFoundError(path)

    train_rows = read_csv(TRAIN_MANIFEST)
    valid_rows = read_csv(VALID_MANIFEST)
    all_mask_rows = read_csv(MASK_MANIFEST)

    train_lookup = {
        row["image_id"].lower(): row
        for row in train_rows
    }

    valid_lookup = {
        row["image_id"].lower(): row
        for row in valid_rows
    }

    if set(train_lookup) & set(valid_lookup):
        raise ValueError("Training/validation image leakage detected.")

    masks = {
        row["image_id"].lower(): row
        for row in all_mask_rows
    }

    train_ids = set(train_lookup)
    valid_ids = set(valid_lookup)

    if len(train_rows) != 2730 or len(valid_rows) != 586:
        raise ValueError("Unexpected split sizes.")

    if not train_ids.issubset(masks) or not valid_ids.issubset(masks):
        raise ValueError("Missing masks for training or validation.")

    train_ids_by_label = {
        label: sorted(
            key for key, row in train_lookup.items()
            if int(row["label"]) == label
        )
        for label in [0, 1]
    }

    valid_ids_by_label = {
        label: sorted(
            key for key, row in valid_lookup.items()
            if int(row["label"]) == label
        )
        for label in [0, 1]
    }

    if len(train_ids_by_label[1]) != 478:
        raise ValueError("Unexpected training positive count.")

    if len(train_ids_by_label[0]) != 2252:
        raise ValueError("Unexpected training negative count.")

    if len(valid_ids_by_label[1]) != 103:
        raise ValueError("Unexpected validation positive count.")

    if len(valid_ids_by_label[0]) != 483:
        raise ValueError("Unexpected validation negative count.")

    output = ROOT / "results/experiments" / (
        "rf_patch_localizer_v1_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    output.mkdir(parents=True)
    figure_dir = output / "validation_heatmaps"
    figure_dir.mkdir()

    print("=" * 70)
    print("PATCH-LEVEL RANDOM FOREST LOCALIZATION")
    print("=" * 70)
    print("Training images:", len(train_rows))
    print("Validation images:", len(valid_rows))
    print("Patch size:", PATCH)
    print("Output:", output)

    rng = np.random.default_rng(SEED)

    feature_batches = []
    label_batches = []

    positive_samples = 0
    negative_samples = 0

    sampling_rows = []

    print("\nBuilding training patches...")

    for index, image_id in enumerate(sorted(train_ids), start=1):
        row = train_lookup[image_id]
        mask_row = masks[image_id]

        label = int(row["label"])

        if mask_row["split"].lower() != "train":
            raise ValueError(f"Wrong mask split: {image_id}")

        if int(mask_row["label"]) != label:
            raise ValueError(f"Label mismatch: {image_id}")

        gray, mask, content = load_image_and_mask(mask_row)

        if label == 0 and mask.any():
            raise ValueError(f"Negative image has mask foreground: {image_id}")

        if label == 1 and not mask.any():
            raise ValueError(f"Positive image has empty mask: {image_id}")

        windows = make_windows(gray)

        if label == 1:
            positive_region = mask & content

            # Exclude a 3-pixel band near the annotation boundary
            # when sampling negative background patches.
            distance = ndimage.distance_transform_edt(~mask)

            negative_region = (
                content & ~mask & (distance >= 3)
            )

            positive_coords = sample_coordinates(
                positive_region,
                MAX_POSITIVE_PER_IMAGE,
                rng,
            )

            negative_coords = sample_coordinates(
                negative_region,
                MAX_BACKGROUND_PER_POSITIVE_IMAGE,
                rng,
            )

            if len(positive_coords):
                features = extract_patch_features(
                    windows,
                    positive_coords[:, 0],
                    positive_coords[:, 1],
                )

                feature_batches.append(features)
                label_batches.append(
                    np.ones(len(features), dtype=np.uint8)
                )

                positive_samples += len(features)

            if len(negative_coords):
                features = extract_patch_features(
                    windows,
                    negative_coords[:, 0],
                    negative_coords[:, 1],
                )

                feature_batches.append(features)
                label_batches.append(
                    np.zeros(len(features), dtype=np.uint8)
                )

                negative_samples += len(features)

        else:
            negative_coords = sample_coordinates(
                content,
                MAX_NEGATIVE_PER_NORMAL_IMAGE,
                rng,
            )

            if len(negative_coords):
                features = extract_patch_features(
                    windows,
                    negative_coords[:, 0],
                    negative_coords[:, 1],
                )

                feature_batches.append(features)
                label_batches.append(
                    np.zeros(len(features), dtype=np.uint8)
                )

                negative_samples += len(features)

        sampling_rows.append({
            "image_id": row["image_id"],
            "label": label,
            "positive_samples": (
                len(positive_coords) if label == 1 else 0
            ),
            "negative_samples": len(negative_coords),
        })

        if index % 500 == 0:
            print(
                f"  {index}/{len(train_rows)} images | "
                f"positive patches={positive_samples:,} | "
                f"negative patches={negative_samples:,}"
            )

    if not positive_samples or not negative_samples:
        raise RuntimeError("Training set does not contain both classes.")

    X_train = np.concatenate(feature_batches, axis=0)
    y_train = np.concatenate(label_batches, axis=0)

    if X_train.shape[1] != 229:
        raise ValueError(f"Unexpected feature count: {X_train.shape}")

    if not np.isfinite(X_train).all():
        raise ValueError("Non-finite training features detected.")

    del feature_batches, label_batches

    print("\nTRAINING SAMPLE COUNTS")
    print("Positive patches:", positive_samples)
    print("Negative patches:", negative_samples)
    print("Total patches:", len(y_train))
    print("Feature dimensions:", X_train.shape[1])

    print("\nTraining Random Forest...")

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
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

    names = feature_names()

    if model.n_features_in_ != len(names):
        raise RuntimeError("Trained model feature mismatch.")

    bundle = {
        "model": model,
        "model_type": "RandomForestClassifier",
        "feature_names": names,
        "threshold": 0.50,
        "patch_size": PATCH,
        "image_size": SIZE,
        "feature_count": len(names),
        "training_images": len(train_rows),
        "positive_training_patches": positive_samples,
        "negative_training_patches": negative_samples,
        "seed": SEED,
    }

    joblib.dump(bundle, output / "rf_patch_localizer.joblib", compress=3)

    with (output / "training_sampling.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(sampling_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(sampling_rows)

    with (output / "feature_importance.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["feature", "importance"])

        for name, importance in sorted(
            zip(names, model.feature_importances_),
            key=lambda pair: pair[1],
            reverse=True,
        ):
            writer.writerow([name, float(importance)])

    print("\nMODEL TRAINED AND SAVED.")

    # Select validation images only. No validation patch enters training.
    eval_rng = np.random.default_rng(2026)

    selected_ids = []

    for label in [1, 0]:
        pool = valid_ids_by_label[label]

        chosen = eval_rng.choice(
            pool,
            size=VALIDATION_IMAGES_PER_CLASS,
            replace=False,
        )

        selected_ids.extend(sorted(chosen.tolist()))

    print("\nVALIDATION SMOKE TEST")
    print("Selected images:", len(selected_ids))

    pooled_labels = []
    pooled_probabilities = []
    image_metrics = []

    for number, image_id in enumerate(selected_ids, start=1):
        row = valid_lookup[image_id]
        mask_row = masks[image_id]

        if mask_row["split"].lower() != "valid":
            raise ValueError(f"Wrong validation mask split: {image_id}")

        if int(mask_row["label"]) != int(row["label"]):
            raise ValueError(f"Validation label mismatch: {image_id}")

        gray, mask, content = load_image_and_mask(mask_row)

        if int(row["label"]) == 1 and not mask.any():
            raise ValueError(f"Positive validation mask empty: {image_id}")

        if int(row["label"]) == 0 and mask.any():
            raise ValueError(f"Negative validation mask non-empty: {image_id}")

        probability = predict_dense(model, gray, content)

        labels = mask[content].astype(np.uint8)
        scores = probability[content]

        pooled_labels.append(labels)
        pooled_probabilities.append(scores)

        predicted = scores >= 0.50

        tp = int(np.sum(predicted & (labels == 1)))
        fp = int(np.sum(predicted & (labels == 0)))
        fn = int(np.sum((~predicted) & (labels == 1)))

        dice = (
            2 * tp / (2 * tp + fp + fn)
            if (2 * tp + fp + fn)
            else None
        )

        iou = (
            tp / (tp + fp + fn)
            if (tp + fp + fn)
            else None
        )

        if len(np.unique(labels)) == 2:
            image_auc = float(roc_auc_score(labels, scores))
            image_ap = float(average_precision_score(labels, scores))
        elif labels.sum() > 0:
            image_auc = None
            image_ap = float(average_precision_score(labels, scores))
        else:
            image_auc = None
            image_ap = None

        image_metrics.append({
            "image_id": row["image_id"],
            "label": int(row["label"]),
            "pixel_count": int(len(labels)),
            "ground_truth_positive_pixels": int(labels.sum()),
            "predicted_positive_pixels_at_0_50": int(predicted.sum()),
            "precision_at_0_50": float(
                precision_score(labels, predicted, zero_division=0)
            ),
            "recall_at_0_50": float(
                recall_score(labels, predicted, zero_division=0)
            ),
            "dice_at_0_50": dice,
            "iou_at_0_50": iou,
            "pixel_roc_auc": image_auc,
            "pixel_average_precision": image_ap,
            "mean_probability_inside_mask": (
                float(probability[mask].mean()) if mask.any() else None
            ),
            "mean_probability_outside_mask": float(
                probability[content & ~mask].mean()
            ),
        })

        np.save(
            output / f"{Path(image_id).stem}_probability_map.npy",
            probability,
            allow_pickle=False,
        )

        figure_path = figure_dir / f"{Path(image_id).stem}_heatmap.png"

        make_figure(
            gray,
            mask,
            probability,
            image_id,
            figure_path,
        )

        print(
            f"  {number}/{len(selected_ids)} {image_id} | "
            f"label={row['label']} | "
            f"mean ROI probability="
            f"{image_metrics[-1]['mean_probability_inside_mask']} | "
            f"Dice={dice}"
        )

    all_labels = np.concatenate(pooled_labels)
    all_scores = np.concatenate(pooled_probabilities)

    predicted = all_scores >= 0.50

    tp = int(np.sum(predicted & (all_labels == 1)))
    fp = int(np.sum(predicted & (all_labels == 0)))
    fn = int(np.sum((~predicted) & (all_labels == 1)))
    tn = int(np.sum((~predicted) & (all_labels == 0)))

    pooled_metrics = {
        "validation_images": len(selected_ids),
        "positive_images": VALIDATION_IMAGES_PER_CLASS,
        "negative_images": VALIDATION_IMAGES_PER_CLASS,
        "evaluated_pixels": int(len(all_labels)),
        "positive_pixels": int(all_labels.sum()),
        "negative_pixels": int((all_labels == 0).sum()),
        "pixel_roc_auc": float(roc_auc_score(all_labels, all_scores)),
        "pixel_average_precision": float(
            average_precision_score(all_labels, all_scores)
        ),
        "threshold": 0.50,
        "precision": float(precision_score(
            all_labels, predicted, zero_division=0
        )),
        "recall": float(recall_score(
            all_labels, predicted, zero_division=0
        )),
        "f1": float(f1_score(
            all_labels, predicted, zero_division=0
        )),
        "dice": float(
            2 * tp / (2 * tp + fp + fn)
            if (2 * tp + fp + fn) else 0
        ),
        "iou": float(
            tp / (tp + fp + fn)
            if (tp + fp + fn) else 0
        ),
        "confusion": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        },
    }

    with (output / "validation_image_metrics.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(image_metrics[0].keys()),
        )
        writer.writeheader()
        writer.writerows(image_metrics)

    summary = {
        "status": "COMPLETED",
        "experiment": "rf_patch_localizer_v1",
        "model": "RandomForestClassifier",
        "patch_size": PATCH,
        "feature_count": len(names),
        "n_estimators": N_ESTIMATORS,
        "max_depth": MAX_DEPTH,
        "min_samples_leaf": MIN_SAMPLES_LEAF,
        "training_images": len(train_rows),
        "positive_training_patches": positive_samples,
        "negative_training_patches": negative_samples,
        "validation_smoke_test": pooled_metrics,
        "image_metrics": image_metrics,
        "test_manifest_accessed": False,
        "test_images_accessed": False,
        "existing_image_classifier_modified": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": perf_counter() - started,
        "limitations": [
            "Initial validation smoke test uses 8 positive and 8 negative images.",
            "Pixel-level localization results are preliminary.",
            "The localization model is separate from the image-level classifier.",
            "No test data was used for fitting or evaluation."
        ],
    }

    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("PATCH RANDOM FOREST LOCALIZER COMPLETED")
    print("=" * 70)
    print("Training positive patches:", positive_samples)
    print("Training negative patches:", negative_samples)
    print("Validation images:", len(selected_ids))
    print("Pixel ROC-AUC:", pooled_metrics["pixel_roc_auc"])
    print("Pixel AP:", pooled_metrics["pixel_average_precision"])
    print("Dice at 0.50:", pooled_metrics["dice"])
    print("IoU at 0.50:", pooled_metrics["iou"])
    print("Test data accessed: NO")
    print("Existing image-level RF modified: NO")
    print("Output:", output)
    print("Elapsed seconds:", round(perf_counter() - started, 2))
    print("=" * 70)


if __name__ == "__main__":
    main()
