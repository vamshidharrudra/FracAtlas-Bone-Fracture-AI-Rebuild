from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json

import numpy as np
from PIL import Image
from scipy import ndimage


ROOT = Path(__file__).resolve().parents[2]

TRAIN_MANIFEST = ROOT / "data" / "manifests" / "split_v1_train.csv"

MASK_ROOT = ROOT / "data" / "derived" / "localization_masks_v2"
MASK_MANIFEST = MASK_ROOT / "mask_manifest.csv"

EXPECTED_IMAGES = 2730
EXPECTED_POSITIVES = 478
EXPECTED_NEGATIVES = 2252


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def describe(values):
    values = np.asarray(values, dtype=np.float64)

    if len(values) == 0:
        return {}

    return {
        "count": int(len(values)),
        "minimum": float(values.min()),
        "p25": float(np.percentile(values, 25)),
        "median": float(np.median(values)),
        "mean": float(values.mean()),
        "p75": float(np.percentile(values, 75)),
        "maximum": float(values.max()),
    }


def main():
    print("=" * 72)
    print("TRAINING ANNOTATION AUDIT")
    print("MASK-SUPERVISED RF LOCALIZATION: PREPARATION")
    print("=" * 72)

    for path in [TRAIN_MANIFEST, MASK_MANIFEST]:
        if not path.is_file():
            raise FileNotFoundError(path)

    train_rows = read_csv(TRAIN_MANIFEST)
    mask_rows = read_csv(MASK_MANIFEST)

    if not train_rows or not mask_rows:
        raise ValueError("A required manifest is empty.")

    for column in ["image_id", "label"]:
        if column not in train_rows[0]:
            raise ValueError(f"Training manifest missing: {column}")

    required_mask_columns = [
        "image_id",
        "split",
        "combined_mask_path",
        "combined_mask_sha256",
        "source_sha256",
    ]

    for column in required_mask_columns:
        if column not in mask_rows[0]:
            raise ValueError(f"Mask manifest missing: {column}")

    train_ids = [row["image_id"].lower() for row in train_rows]

    if len(train_ids) != len(set(train_ids)):
        raise ValueError("Duplicate image IDs in training manifest.")

    train_lookup = {
        row["image_id"].lower(): row
        for row in train_rows
    }

    if len(train_rows) != EXPECTED_IMAGES:
        raise ValueError(
            f"Expected {EXPECTED_IMAGES} training images, "
            f"found {len(train_rows)}"
        )

    labels = {}

    for row in train_rows:
        image_id = row["image_id"].lower()
        label = int(row["label"])

        if label not in (0, 1):
            raise ValueError(f"Unexpected label for {image_id}: {label}")

        labels[image_id] = label

    positive_count = sum(v == 1 for v in labels.values())
    negative_count = sum(v == 0 for v in labels.values())

    if positive_count != EXPECTED_POSITIVES:
        raise ValueError(f"Unexpected positive count: {positive_count}")

    if negative_count != EXPECTED_NEGATIVES:
        raise ValueError(f"Unexpected negative count: {negative_count}")

    train_mask_rows = [
        row for row in mask_rows
        if row["split"].lower() == "train"
    ]

    mask_lookup = {
        row["image_id"].lower(): row
        for row in train_mask_rows
    }

    if len(mask_lookup) != len(train_mask_rows):
        raise ValueError("Duplicate training IDs in mask manifest.")

    if set(mask_lookup) != set(train_lookup):
        missing = sorted(set(train_lookup) - set(mask_lookup))
        extra = sorted(set(mask_lookup) - set(train_lookup))

        raise ValueError(
            f"Training/mask manifest mismatch. "
            f"Missing masks: {len(missing)}, extra masks: {len(extra)}"
        )

    output_root = ROOT / "results" / "audits"

    output_dir = output_root / (
        "rf_patch_localization_train_mask_audit_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    if output_dir.exists():
        raise FileExistsError(output_dir)

    output_dir.mkdir(parents=True)

    image_results = []
    positive_areas = []
    positive_fractions = []
    component_counts = []
    component_areas = []

    print("\nTraining images:", len(train_rows))
    print("Positive images:", positive_count)
    print("Negative images:", negative_count)
    print("Training masks:", len(train_mask_rows))

    print("\nAuditing mask files...")

    for index, image_id in enumerate(sorted(train_lookup), start=1):
        train_row = train_lookup[image_id]
        mask_row = mask_lookup[image_id]

        label = int(train_row["label"])

        relative_path = Path(mask_row["combined_mask_path"])
        mask_path = (MASK_ROOT / relative_path).resolve()

        if not mask_path.is_relative_to(MASK_ROOT.resolve()):
            raise ValueError(f"Mask path escapes mask directory: {image_id}")

        if not mask_path.is_file():
            raise FileNotFoundError(mask_path)

        actual_hash = sha256_file(mask_path)

        if actual_hash.lower() != mask_row["combined_mask_sha256"].lower():
            raise ValueError(f"Mask checksum mismatch: {image_id}")

        with Image.open(mask_path) as img:
            mask = np.asarray(img.convert("L"))

        if mask.ndim != 2:
            raise ValueError(f"Mask is not 2D: {image_id}")

        unique_values = np.unique(mask)

        if not set(unique_values.tolist()).issubset({0, 255}):
            raise ValueError(
                f"Non-binary mask values for {image_id}: {unique_values}"
            )

        binary = mask > 0

        foreground_pixels = int(binary.sum())
        total_pixels = int(binary.size)
        foreground_fraction = foreground_pixels / total_pixels

        if label == 1 and foreground_pixels == 0:
            raise ValueError(f"Positive image has empty mask: {image_id}")

        if label == 0 and foreground_pixels != 0:
            raise ValueError(f"Negative image has foreground: {image_id}")

        component_labels, component_count = ndimage.label(binary)

        if component_count:
            areas = np.bincount(component_labels.ravel())[1:]
            largest_component = int(areas.max())
            smallest_component = int(areas.min())

            rows, cols = np.where(binary)

            x_min = int(cols.min())
            x_max = int(cols.max())
            y_min = int(rows.min())
            y_max = int(rows.max())

            bbox_width = x_max - x_min + 1
            bbox_height = y_max - y_min + 1
            bbox_fraction = (
                bbox_width * bbox_height / total_pixels
            )

            component_areas.extend(areas.astype(int).tolist())
        else:
            largest_component = 0
            smallest_component = 0
            x_min = x_max = y_min = y_max = -1
            bbox_width = bbox_height = 0
            bbox_fraction = 0.0

        if label == 1:
            positive_areas.append(foreground_pixels)
            positive_fractions.append(foreground_fraction)
            component_counts.append(component_count)

        image_results.append({
            "image_id": train_row["image_id"],
            "label": label,
            "mask_width": int(mask.shape[1]),
            "mask_height": int(mask.shape[0]),
            "total_pixels": total_pixels,
            "foreground_pixels": foreground_pixels,
            "foreground_fraction": foreground_fraction,
            "connected_components": int(component_count),
            "largest_component_pixels": largest_component,
            "smallest_component_pixels": smallest_component,
            "bbox_x_min": x_min,
            "bbox_x_max": x_max,
            "bbox_y_min": y_min,
            "bbox_y_max": y_max,
            "bbox_width": bbox_width,
            "bbox_height": bbox_height,
            "bbox_area_fraction": bbox_fraction,
            "mask_sha256": actual_hash,
        })

        if index % 500 == 0:
            print(f"  Audited {index}/{len(train_lookup)} masks")

    if len(image_results) != EXPECTED_IMAGES:
        raise RuntimeError("Unexpected audited image count.")

    positive_results = [
        r for r in image_results if r["label"] == 1
    ]

    negative_results = [
        r for r in image_results if r["label"] == 0
    ]

    if len(positive_results) != EXPECTED_POSITIVES:
        raise RuntimeError("Positive audit count mismatch.")

    if len(negative_results) != EXPECTED_NEGATIVES:
        raise RuntimeError("Negative audit count mismatch.")

    with (output_dir / "train_mask_image_audit.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(image_results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(image_results)

    summary = {
        "status": "COMPLETED",
        "audit": "rf_patch_localization_train_mask_audit_v1",
        "split_accessed": "train_only",
        "training_images": len(image_results),
        "positive_images": len(positive_results),
        "negative_images": len(negative_results),
        "training_masks_verified": len(image_results),
        "mask_checksums_verified": True,
        "binary_mask_values_verified": True,
        "label_mask_consistency_verified": True,
        "positive_foreground_pixel_area": describe(positive_areas),
        "positive_foreground_fraction": describe(positive_fractions),
        "positive_connected_components_per_image": describe(component_counts),
        "connected_component_area_pixels": describe(component_areas),
        "positive_images_with_multiple_components": sum(
            r["connected_components"] > 1
            for r in positive_results
        ),
        "positive_images_with_one_component": sum(
            r["connected_components"] == 1
            for r in positive_results
        ),
        "negative_images_with_foreground": sum(
            r["foreground_pixels"] > 0
            for r in negative_results
        ),
        "validation_images_loaded": False,
        "test_data_accessed": False,
        "model_retrained": False,
        "model_modified": False,
        "source_masks_modified": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("TRAINING MASK AUDIT COMPLETED")
    print("=" * 72)
    print("Images audited:", len(image_results))
    print("Positive:", len(positive_results))
    print("Negative:", len(negative_results))
    print("Verified mask checksums:", len(image_results))
    print(
        "Positive images with multiple components:",
        summary["positive_images_with_multiple_components"],
    )
    print(
        "Median positive foreground fraction:",
        summary["positive_foreground_fraction"].get("median"),
    )
    print("Test data accessed: NO")
    print("Existing RF model modified: NO")
    print("Output:", output_dir)
    print("=" * 72)


if __name__ == "__main__":
    main()
