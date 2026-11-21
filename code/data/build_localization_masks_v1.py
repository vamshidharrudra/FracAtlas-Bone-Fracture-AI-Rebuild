
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import sys

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from config.settings import DATASET_ROOT
from typing import Any

from PIL import Image, ImageDraw, ImageOps, ImageChops


# ============================================================
# PATHS AND FROZEN CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_DATASET_ROOT = DATASET_ROOT

COCO_JSON = (
    SOURCE_DATASET_ROOT
    / "Annotations"
    / "COCO JSON"
    / "COCO_fracture_masks.json"
)

TRAIN_CSV = PROJECT_ROOT / "data" / "manifests" / "split_v1_train.csv"
VALID_CSV = PROJECT_ROOT / "data" / "manifests" / "split_v1_valid.csv"

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "derived"
    / "localization_masks_v1"
)

EXPECTED_COUNTS = {
    "train": 2730,
    "valid": 586,
}

EXPECTED_LABEL_COUNTS = {
    "train": {0: 2252, 1: 478},
    "valid": {0: 483, 1: 103},
}

EXPECTED_TOTAL_ANNOTATIONS = 748
EXPECTED_TOTAL_POLYGON_COMPONENTS = 748

FRACTURE_CATEGORY_ID = 1


# ============================================================
# GENERAL HELPERS
# ============================================================

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def normalize_image_id(value: str) -> str:
    return Path(str(value).replace("\\", "/")).name.strip().lower()


def polygon_area(points: list[tuple[float, float]]) -> float:
    total = 0.0

    for index in range(len(points)):
        x1, y1 = points[index]
        x2, y2 = points[(index + 1) % len(points)]

        total += x1 * y2 - x2 * y1

    return abs(total) / 2.0


def read_split_csv(path: Path, expected_split: str) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Split CSV not found: {path}")

    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        required_columns = {
            "image_id",
            "label",
            "source_image_path",
            "source_path_validation",
            "sha256",
            "sha256_validation",
            "decode_status",
            "physical_matches",
            "integrity_exception_count",
            "split",
        }

        missing = required_columns - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"{expected_split}: missing columns: {sorted(missing)}"
            )

        rows = list(reader)

    if len(rows) != EXPECTED_COUNTS[expected_split]:
        raise ValueError(
            f"{expected_split}: expected {EXPECTED_COUNTS[expected_split]} "
            f"rows, found {len(rows)}"
        )

    ids = set()
    label_counts = {0: 0, 1: 0}

    for row in rows:
        image_id = normalize_image_id(row["image_id"])

        if not image_id or image_id in ids:
            raise ValueError(
                f"{expected_split}: blank or duplicate image ID: {image_id}"
            )

        ids.add(image_id)

        label = int(row["label"])

        if label not in (0, 1):
            raise ValueError(f"Invalid label for {image_id}: {label}")

        label_counts[label] += 1

        if row["split"].strip().lower() != expected_split:
            raise ValueError(f"Incorrect split field for {image_id}")

        if row["source_path_validation"] != "VERIFIED":
            raise ValueError(f"Source path not verified: {image_id}")

        if row["sha256_validation"] != "VERIFIED":
            raise ValueError(f"Source hash not verified: {image_id}")

        if row["decode_status"] != "PASS":
            raise ValueError(f"Decode status is not PASS: {image_id}")

        if int(row["physical_matches"]) != 1:
            raise ValueError(f"Physical match check failed: {image_id}")

        if int(row["integrity_exception_count"]) != 0:
            raise ValueError(f"Integrity exception found: {image_id}")

        if len(row["sha256"]) != 64:
            raise ValueError(f"Invalid expected SHA-256: {image_id}")

        row["_normalized_id"] = image_id
        row["_label"] = label

    if label_counts != EXPECTED_LABEL_COUNTS[expected_split]:
        raise ValueError(
            f"{expected_split}: unexpected label counts: {label_counts}"
        )

    return rows


def inspect_source_image(row: dict[str, Any]) -> dict[str, Any]:
    image_id = row["_normalized_id"]
    path = Path(row["source_image_path"])

    if not path.is_file():
        raise FileNotFoundError(f"Source image missing: {path}")

    actual_hash = sha256_file(path)
    expected_hash = row["sha256"].strip().lower()

    if actual_hash != expected_hash:
        raise ValueError(
            f"SOURCE HASH MISMATCH for {image_id}: "
            f"expected {expected_hash}, got {actual_hash}"
        )

    with Image.open(path) as original:
        oriented = ImageOps.exif_transpose(original)
        oriented.load()
        width, height = oriented.size

    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {image_id}")

    return {
        "image_id": image_id,
        "source_path": str(path),
        "source_sha256": actual_hash,
        "width": width,
        "height": height,
    }


def write_csv(path: Path, fieldnames: list[str], records: list[dict]):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


# ============================================================
# COCO DEVELOPMENT-ONLY ANNOTATION LOADING
# ============================================================

def load_development_annotations(
    coco_data: dict,
    development_ids: set[str],
    source_dimensions: dict[str, dict],
):
    coco_image_records = {}
    coco_id_to_image = {}

    for image_record in coco_data.get("images", []):
        image_name = normalize_image_id(image_record.get("file_name", ""))

        if image_name not in development_ids:
            continue

        if image_name in coco_image_records:
            raise ValueError(f"Duplicate COCO image record: {image_name}")

        coco_image_records[image_name] = image_record
        coco_id_to_image[image_record["id"]] = image_name

        expected = source_dimensions[image_name]

        coco_width = int(image_record["width"])
        coco_height = int(image_record["height"])

        if (coco_width, coco_height) != (
            expected["width"],
            expected["height"],
        ):
            raise ValueError(
                f"COCO dimension mismatch for {image_name}: "
                f"COCO={coco_width}x{coco_height}, "
                f"oriented image={expected['width']}x{expected['height']}"
            )

    grouped = defaultdict(list)

    # Only annotations associated with development COCO image IDs
    # are inspected. Test polygon geometry is not processed.
    for annotation in coco_data.get("annotations", []):
        coco_image_id = annotation.get("image_id")

        if coco_image_id not in coco_id_to_image:
            continue

        image_name = coco_id_to_image[coco_image_id]

        grouped[image_name].append(annotation)

    return coco_image_records, grouped


# ============================================================
# POLYGON VALIDATION AND RASTERIZATION
# ============================================================

def parse_polygon(
    raw_coordinates: Any,
    width: int,
    height: int,
    image_id: str,
    annotation_id: Any,
):
    if not isinstance(raw_coordinates, list):
        raise ValueError(
            f"Invalid polygon format: {image_id}, annotation {annotation_id}"
        )

    if len(raw_coordinates) < 6 or len(raw_coordinates) % 2 != 0:
        raise ValueError(
            f"Invalid polygon coordinate count: "
            f"{image_id}, annotation {annotation_id}"
        )

    points = []

    for index in range(0, len(raw_coordinates), 2):
        x = float(raw_coordinates[index])
        y = float(raw_coordinates[index + 1])

        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError(f"Non-finite coordinate: {image_id}")

        epsilon = 1e-5

        if x < -epsilon or x > width + epsilon:
            raise ValueError(
                f"Polygon X coordinate outside image: "
                f"{image_id}, annotation {annotation_id}, x={x}"
            )

        if y < -epsilon or y > height + epsilon:
            raise ValueError(
                f"Polygon Y coordinate outside image: "
                f"{image_id}, annotation {annotation_id}, y={y}"
            )

        # Clip only tiny floating-point boundary deviations.
        x = min(max(x, 0.0), float(width))
        y = min(max(y, 0.0), float(height))

        points.append((x, y))

    distinct_points = set(points)

    if len(distinct_points) < 3:
        raise ValueError(
            f"Polygon has fewer than 3 distinct vertices: {image_id}"
        )

    area = polygon_area(points)

    if area <= 0:
        raise ValueError(f"Zero-area polygon: {image_id}")

    return points, area


def rasterize_annotation(
    annotation: dict,
    width: int,
    height: int,
    image_id: str,
):
    annotation_id = annotation.get("id")

    if int(annotation.get("category_id", -1)) != FRACTURE_CATEGORY_ID:
        raise ValueError(
            f"Unexpected category for {image_id}, annotation {annotation_id}"
        )

    segmentation = annotation.get("segmentation")

    if not isinstance(segmentation, list) or not segmentation:
        raise ValueError(
            f"Missing polygon segmentation: {image_id}, {annotation_id}"
        )

    instance_mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(instance_mask)

    total_area = 0.0

    for component in segmentation:
        points, area = parse_polygon(
            component,
            width,
            height,
            image_id,
            annotation_id,
        )

        # Deterministic binary rasterization:
        # float coordinates are rounded to nearest pixel.
        raster_points = [
            (int(round(x)), int(round(y)))
            for x, y in points
        ]

        draw.polygon(raster_points, fill=255)

        total_area += area

    return instance_mask, len(segmentation), total_area


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 76)
    print("FRACATLAS LOCALIZATION MASK GENERATION V1")
    print("=" * 76)

    # Never overwrite an existing generation.
    if OUTPUT_ROOT.exists():
        raise FileExistsError(
            f"Output already exists. No files overwritten:\n{OUTPUT_ROOT}"
        )

    if not COCO_JSON.is_file():
        raise FileNotFoundError(f"COCO JSON not found: {COCO_JSON}")

    # --------------------------------------------------------
    # 1. Read frozen split manifests
    # --------------------------------------------------------

    train_rows = read_split_csv(TRAIN_CSV, "train")
    valid_rows = read_split_csv(VALID_CSV, "valid")

    all_rows = train_rows + valid_rows

    train_ids = {r["_normalized_id"] for r in train_rows}
    valid_ids = {r["_normalized_id"] for r in valid_rows}

    if train_ids & valid_ids:
        raise ValueError("Train/validation image overlap detected.")

    development_ids = train_ids | valid_ids

    if len(development_ids) != 3316:
        raise ValueError(
            f"Expected 3316 development images, found {len(development_ids)}"
        )

    positive_ids = {
        r["_normalized_id"] for r in all_rows if r["_label"] == 1
    }

    negative_ids = {
        r["_normalized_id"] for r in all_rows if r["_label"] == 0
    }

    print("\nFrozen development manifests:")
    print(f"Training images: {len(train_rows)}")
    print(f"Validation images: {len(valid_rows)}")
    print(f"Positive images: {len(positive_ids)}")
    print(f"Negative images: {len(negative_ids)}")

    # --------------------------------------------------------
    # 2. Verify original images and SHA-256
    # --------------------------------------------------------

    print("\nVerifying source image hashes and EXIF dimensions...")

    source_dimensions = {}

    for index, row in enumerate(all_rows, start=1):
        image_id = row["_normalized_id"]

        source_dimensions[image_id] = inspect_source_image(row)

        if index % 500 == 0:
            print(f"Verified {index}/{len(all_rows)} images.")

    print(f"Verified all {len(all_rows)} source images.")

    # --------------------------------------------------------
    # 3. Load COCO and isolate development annotations
    # --------------------------------------------------------

    print("\nLoading COCO annotation source...")

    with COCO_JSON.open("r", encoding="utf-8") as file:
        coco_data = json.load(file)

    coco_images, annotations_by_image = load_development_annotations(
        coco_data,
        development_ids,
        source_dimensions,
    )

    coco_development_ids = set(coco_images)

    if coco_development_ids != positive_ids:
        missing = sorted(positive_ids - coco_development_ids)
        unexpected = sorted(coco_development_ids - positive_ids)

        raise ValueError(
            "COCO/manifest image coverage mismatch.\n"
            f"Positive images missing COCO records: {missing[:10]}\n"
            f"Unexpected COCO records: {unexpected[:10]}"
        )

    if annotations_by_image.keys() != positive_ids:
        raise ValueError(
            "At least one positive image has no development annotation."
        )

    total_annotations = sum(
        len(records) for records in annotations_by_image.values()
    )

    if total_annotations != EXPECTED_TOTAL_ANNOTATIONS:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL_ANNOTATIONS} annotations, "
            f"found {total_annotations}"
        )

    total_components = 0
    annotation_ids = set()

    for image_id, records in annotations_by_image.items():
        for annotation in records:
            annotation_id = annotation.get("id")

            if annotation_id in annotation_ids:
                raise ValueError(f"Duplicate annotation ID: {annotation_id}")

            annotation_ids.add(annotation_id)

            segmentation = annotation.get("segmentation")

            if not isinstance(segmentation, list):
                raise ValueError(f"Invalid segmentation: {image_id}")

            total_components += len(segmentation)

    if total_components != EXPECTED_TOTAL_POLYGON_COMPONENTS:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL_POLYGON_COMPONENTS} polygon "
            f"components, found {total_components}"
        )

    print(f"Development COCO image records: {len(coco_images)}")
    print(f"Development annotations: {total_annotations}")
    print(f"Polygon components: {total_components}")

    # --------------------------------------------------------
    # 4. Create output only after all preflight checks pass
    # --------------------------------------------------------

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)

    mask_manifest = []
    instance_manifest = []

    generated_images = 0
    generated_instances = 0
    generated_components = 0

    foreground_pixel_total = 0

    # --------------------------------------------------------
    # 5. Generate masks for train and validation
    # --------------------------------------------------------

    for split_name, split_rows in (
        ("train", train_rows),
        ("valid", valid_rows),
    ):
        print(f"\nGenerating {split_name} masks...")

        for index, row in enumerate(split_rows, start=1):
            image_id = row["_normalized_id"]
            label = row["_label"]

            dimensions = source_dimensions[image_id]
            width = dimensions["width"]
            height = dimensions["height"]

            combined_mask = Image.new("L", (width, height), 0)

            image_annotations = annotations_by_image.get(image_id, [])

            instance_directory = (
                OUTPUT_ROOT
                / split_name
                / "instances"
                / row["image_id"]
            )

            if image_annotations:
                instance_directory.mkdir(
                    parents=True,
                    exist_ok=True,
                )

            for instance_index, annotation in enumerate(
                image_annotations,
                start=1,
            ):
                annotation_id = annotation["id"]

                instance_mask, component_count, polygon_area_sum = (
                    rasterize_annotation(
                        annotation,
                        width,
                        height,
                        image_id,
                    )
                )

                instance_filename = (
                    f"instance_{instance_index:04d}"
                    f"_ann_{annotation_id}.png"
                )

                instance_path = instance_directory / instance_filename

                instance_mask.save(
                    instance_path,
                    format="PNG",
                    optimize=False,
                )

                combined_mask = ImageChops.lighter(
                    combined_mask,
                    instance_mask,
                )

                foreground_pixels = instance_mask.histogram()[255]

                instance_manifest.append({
                    "image_id": row["image_id"],
                    "split": split_name,
                    "label": label,
                    "coco_image_id": coco_images[image_id]["id"],
                    "annotation_id": annotation_id,
                    "instance_index": instance_index,
                    "component_count": component_count,
                    "polygon_area_px2": round(polygon_area_sum, 6),
                    "foreground_pixels": foreground_pixels,
                    "mask_relative_path": str(
                        instance_path.relative_to(OUTPUT_ROOT)
                    ).replace("\\", "/"),
                    "mask_sha256": sha256_file(instance_path),
                })

                generated_instances += 1
                generated_components += component_count

            if label == 1 and not image_annotations:
                raise ValueError(
                    f"Positive image has no instance mask: {image_id}"
                )

            if label == 0 and image_annotations:
                raise ValueError(
                    f"Negative image unexpectedly has annotations: {image_id}"
                )

            combined_directory = OUTPUT_ROOT / split_name / "combined"
            combined_directory.mkdir(parents=True, exist_ok=True)

            combined_path = combined_directory / row["image_id"]

            combined_mask.save(
                combined_path,
                format="PNG",
                optimize=False,
            )

            foreground_pixels = combined_mask.histogram()[255]
            total_pixels = width * height

            if label == 0 and foreground_pixels != 0:
                raise ValueError(
                    f"Negative image has nonempty mask: {image_id}"
                )

            if label == 1 and foreground_pixels == 0:
                raise ValueError(
                    f"Positive image has empty mask: {image_id}"
                )

            mask_manifest.append({
                "image_id": row["image_id"],
                "split": split_name,
                "label": label,
                "source_image_path": dimensions["source_path"],
                "source_sha256": dimensions["source_sha256"],
                "oriented_width": width,
                "oriented_height": height,
                "has_coco_annotation": bool(image_annotations),
                "instance_count": len(image_annotations),
                "foreground_pixels": foreground_pixels,
                "foreground_fraction": round(
                    foreground_pixels / total_pixels,
                    10,
                ),
                "combined_mask_path": str(
                    combined_path.relative_to(OUTPUT_ROOT)
                ).replace("\\", "/"),
                "combined_mask_sha256": sha256_file(combined_path),
            })

            foreground_pixel_total += foreground_pixels
            generated_images += 1

            if index % 500 == 0:
                print(
                    f"{split_name}: generated {index}/{len(split_rows)} masks."
                )

        print(f"{split_name}: completed {len(split_rows)} images.")

    # --------------------------------------------------------
    # 6. Final generation checks
    # --------------------------------------------------------

    if generated_images != 3316:
        raise ValueError(f"Unexpected generated image count: {generated_images}")

    if generated_instances != EXPECTED_TOTAL_ANNOTATIONS:
        raise ValueError(
            f"Unexpected generated instance count: {generated_instances}"
        )

    if generated_components != EXPECTED_TOTAL_POLYGON_COMPONENTS:
        raise ValueError(
            f"Unexpected generated polygon component count: {generated_components}"
        )

    if len(mask_manifest) != 3316:
        raise ValueError("Mask manifest row count mismatch.")

    if len(instance_manifest) != 748:
        raise ValueError("Instance manifest row count mismatch.")

    # --------------------------------------------------------
    # 7. Save manifests
    # --------------------------------------------------------

    write_csv(
        OUTPUT_ROOT / "mask_manifest.csv",
        [
            "image_id",
            "split",
            "label",
            "source_image_path",
            "source_sha256",
            "oriented_width",
            "oriented_height",
            "has_coco_annotation",
            "instance_count",
            "foreground_pixels",
            "foreground_fraction",
            "combined_mask_path",
            "combined_mask_sha256",
        ],
        mask_manifest,
    )

    write_csv(
        OUTPUT_ROOT / "instance_manifest.csv",
        [
            "image_id",
            "split",
            "label",
            "coco_image_id",
            "annotation_id",
            "instance_index",
            "component_count",
            "polygon_area_px2",
            "foreground_pixels",
            "mask_relative_path",
            "mask_sha256",
        ],
        instance_manifest,
    )

    summary = {
        "stage": "31A",
        "status": "COMPLETED",
        "version": "localization_masks_v1",
        "development_images": generated_images,
        "training_images": len(train_rows),
        "validation_images": len(valid_rows),
        "positive_images": len(positive_ids),
        "negative_images": len(negative_ids),
        "combined_masks_generated": generated_images,
        "individual_instance_masks_generated": generated_instances,
        "polygon_components_processed": generated_components,
        "foreground_pixel_total_across_combined_masks": foreground_pixel_total,
        "coco_dimension_mismatches": 0,
        "source_hashes_verified": generated_images,
        "mask_encoding": "8-bit grayscale PNG; background=0; foreground=255",
        "rasterization": (
            "Pillow ImageDraw polygon rasterization; "
            "coordinates rounded to nearest integer pixel"
        ),
        "multiple_components_per_annotation": (
            "Unioned into one individual annotation mask"
        ),
        "combined_mask_policy": (
            "Pixel-wise union of all annotation instance masks"
        ),
        "test_annotation_geometry_processed": False,
        "test_images_used": False,
        "original_dataset_modified": False,
        "frozen_split_modified": False,
        "training_performed": False,
        "output_directory": str(OUTPUT_ROOT),
    }

    with (OUTPUT_ROOT / "generation_summary.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    # --------------------------------------------------------
    # 8. Final report
    # --------------------------------------------------------

    print("\n" + "=" * 76)
    print("LOCALIZATION MASK GENERATION COMPLETED")
    print("=" * 76)

    print(f"Combined masks: {generated_images}")
    print(f"Individual instance masks: {generated_instances}")
    print(f"Polygon components: {generated_components}")
    print(f"Train masks: {len(train_rows)}")
    print(f"Validation masks: {len(valid_rows)}")

    print("\nOutput directory:")
    print(OUTPUT_ROOT)

    print("\nFiles:")
    print("  mask_manifest.csv")
    print("  instance_manifest.csv")
    print("  generation_summary.json")

    print("\nTest annotation geometry processed: NO")
    print("Test images used: NO")
    print("Original dataset modified: NO")
    print("Frozen split modified: NO")
    print("Training performed: NO")


if __name__ == "__main__":
    main()
