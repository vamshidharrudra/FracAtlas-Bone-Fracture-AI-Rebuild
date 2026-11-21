
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]

MASK_ROOT = ROOT / "data" / "derived" / "localization_masks_v2"

PREVIOUS_AUDIT = (
    ROOT / "data" / "audit" / "mask_resolution_audit_v1"
    / "per_mask_resolution_audit.csv"
)

OUTPUT = (
    ROOT / "data" / "audit" / "mask_resolution_audit_v2"
)

INPUT_SIZES = [224, 288, 320, 384, 448, 512]
STRIDES = [4, 8, 16]

EXPECTED_MASKS = 4064
EXPECTED_COMBINED = 3316
EXPECTED_INSTANCES = 748


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def read_csv(path: Path):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def write_csv(path: Path, fields: list[str], rows: list[dict]):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def percentile(values, p):
    if not values:
        return 0.0

    return round(float(np.percentile(values, p)), 4)


def resize_and_pad(mask: Image.Image, target_size: int):
    width, height = mask.size

    scale = min(
        target_size / width,
        target_size / height,
    )

    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    resized = mask.resize(
        (new_width, new_height),
        Image.Resampling.NEAREST,
    )

    canvas = Image.new(
        "L",
        (target_size, target_size),
        0,
    )

    left = (target_size - new_width) // 2
    top = (target_size - new_height) // 2

    canvas.paste(resized, (left, top))

    return canvas


def mask_stats(mask: Image.Image):
    array = np.asarray(mask, dtype=np.uint8)

    foreground = int(np.count_nonzero(array))

    if foreground == 0:
        return 0, 0, 0

    ys, xs = np.where(array > 0)

    bbox_width = int(xs.max() - xs.min() + 1)
    bbox_height = int(ys.max() - ys.min() + 1)

    return foreground, bbox_width, bbox_height


def build_manifest_hashes():
    hashes = {}

    _, combined_rows = read_csv(MASK_ROOT / "mask_manifest.csv")
    _, instance_rows = read_csv(MASK_ROOT / "instance_manifest.csv")

    for row in combined_rows:
        key = (
            "combined",
            Path(row["image_id"]).name.lower(),
            "",
        )

        if key in hashes:
            raise ValueError(f"Duplicate combined manifest key: {key}")

        hashes[key] = row["combined_mask_sha256"]

    for row in instance_rows:
        key = (
            "instance",
            Path(row["image_id"]).name.lower(),
            str(row["annotation_id"]),
        )

        if key in hashes:
            raise ValueError(f"Duplicate instance manifest key: {key}")

        hashes[key] = row["mask_sha256"]

    if len(hashes) != EXPECTED_MASKS:
        raise ValueError(
            f"Expected {EXPECTED_MASKS} unique hashes, found {len(hashes)}"
        )

    return hashes


def main():
    print("=" * 76)
    print("FRACATLAS MASK RESOLUTION ANALYSIS V2")
    print("=" * 76)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists; refusing to overwrite:\n{OUTPUT}"
        )

    if not PREVIOUS_AUDIT.is_file():
        raise FileNotFoundError(PREVIOUS_AUDIT)

    _, previous_rows = read_csv(PREVIOUS_AUDIT)

    if len(previous_rows) != EXPECTED_MASKS:
        raise ValueError(
            f"Expected {EXPECTED_MASKS} previous audit records, "
            f"found {len(previous_rows)}"
        )

    expected_hashes = build_manifest_hashes()

    OUTPUT.mkdir(parents=True, exist_ok=False)

    detail_rows = []
    positive_records = {
        "combined": [],
        "instance": [],
    }

    verified_hashes = 0
    negative_combined_empty = 0

    print(f"\nMasks to process: {len(previous_rows)}")

    for index, previous in enumerate(previous_rows, start=1):
        mask_type = previous["mask_type"]
        image_id = Path(previous["image_id"]).name
        annotation_id = str(previous["annotation_id"])

        key = (
            mask_type,
            image_id.lower(),
            annotation_id,
        )

        if key not in expected_hashes:
            raise ValueError(f"Missing manifest hash: {key}")

        relative_path = previous["mask_relative_path"]
        path = MASK_ROOT / relative_path

        if not path.is_file():
            raise FileNotFoundError(path)

        actual_hash = sha256_file(path)

        if actual_hash != expected_hashes[key].strip().lower():
            raise ValueError(f"Mask hash mismatch: {path}")

        verified_hashes += 1

        with Image.open(path) as image:
            if image.format != "PNG" or image.mode != "L":
                raise ValueError(f"Invalid mask format or mode: {path}")

            original = image.copy()

        original_array = np.asarray(original, dtype=np.uint8)

        if not set(np.unique(original_array)).issubset({0, 255}):
            raise ValueError(f"Nonbinary mask: {path}")

        label = int(previous["label"])

        native_pixels = int(np.count_nonzero(original_array))

        if label == 1 and native_pixels == 0:
            raise ValueError(f"Empty positive mask: {path}")

        if label == 0 and native_pixels != 0:
            raise ValueError(f"Nonempty negative mask: {path}")

        if mask_type == "combined" and label == 0:
            negative_combined_empty += 1

        for target_size in INPUT_SIZES:
            resized = resize_and_pad(original, target_size)

            input_pixels, input_bbox_w, input_bbox_h = mask_stats(
                resized
            )

            detail = {
                "mask_type": mask_type,
                "image_id": image_id,
                "annotation_id": annotation_id,
                "label": label,
                "input_size": target_size,
                "native_foreground_pixels": native_pixels,
                "input_foreground_pixels": input_pixels,
                "input_bbox_width": input_bbox_w,
                "input_bbox_height": input_bbox_h,
                "mask_sha256_verified": True,
            }

            if label == 1:
                positive_records[mask_type].append({
                    "input_size": target_size,
                    "input_pixels": input_pixels,
                })

            resized_array = np.asarray(
                resized,
                dtype=np.uint8,
            )

            for stride in STRIDES:
                grid_size = target_size // stride

                if target_size % stride != 0:
                    raise ValueError(
                        f"Input size {target_size} not divisible by "
                        f"stride {stride}"
                    )

                # Nearest-neighbour feature-grid sampling.
                nearest = resized.resize(
                    (grid_size, grid_size),
                    Image.Resampling.NEAREST,
                )

                nearest_pixels, nearest_w, nearest_h = mask_stats(
                    nearest
                )

                # Max-pooling occupancy:
                # a cell is occupied if any input mask pixel is foreground.
                blocks = resized_array.reshape(
                    grid_size,
                    stride,
                    grid_size,
                    stride,
                )

                occupied_cells = (
                    blocks.max(axis=(1, 3)) > 0
                )

                occupied_cell_count = int(
                    np.count_nonzero(occupied_cells)
                )

                detail.update({
                    f"stride{stride}_nearest_pixels": nearest_pixels,
                    f"stride{stride}_nearest_nonempty": (
                        nearest_pixels > 0
                    ),
                    f"stride{stride}_nearest_bbox_width": nearest_w,
                    f"stride{stride}_nearest_bbox_height": nearest_h,
                    f"stride{stride}_maxpool_occupied_cells": (
                        occupied_cell_count
                    ),
                    f"stride{stride}_maxpool_nonempty": (
                        occupied_cell_count > 0
                    ),
                })

            detail_rows.append(detail)

        if index % 500 == 0:
            print(f"Processed {index}/{len(previous_rows)} masks.")

    # --------------------------------------------------------
    # Detailed per-mask output
    # --------------------------------------------------------

    detail_fields = list(detail_rows[0].keys())

    write_csv(
        OUTPUT / "per_mask_resolution_detail.csv",
        detail_fields,
        detail_rows,
    )

    # --------------------------------------------------------
    # Summary statistics
    # --------------------------------------------------------

    summary_rows = []

    for mask_type in ("combined", "instance"):
        type_records = [
            row for row in detail_rows
            if row["mask_type"] == mask_type
            and int(row["label"]) == 1
        ]

        for size in INPUT_SIZES:
            selected = [
                row for row in type_records
                if int(row["input_size"]) == size
            ]

            input_areas = [
                int(row["input_foreground_pixels"])
                for row in selected
            ]

            input_count = len(selected)

            input_summary = {
                "mask_type": mask_type,
                "input_size": size,
                "stride": "input",
                "positive_records": input_count,
                "nonempty_nearest": sum(
                    v > 0 for v in input_areas
                ),
                "empty_nearest": sum(
                    v == 0 for v in input_areas
                ),
                "tiny_1_to_4_pixels": sum(
                    1 <= v <= 4 for v in input_areas
                ),
                "tiny_1_to_9_pixels": sum(
                    1 <= v <= 9 for v in input_areas
                ),
                "area_min": min(input_areas) if input_areas else 0,
                "area_p5": percentile(input_areas, 5),
                "area_p10": percentile(input_areas, 10),
                "area_median": percentile(input_areas, 50),
                "area_p95": percentile(input_areas, 95),
                "area_max": max(input_areas) if input_areas else 0,
                "maxpool_nonempty": "",
                "maxpool_occupied_cells_median": "",
            }

            summary_rows.append(input_summary)

            for stride in STRIDES:
                nearest_values = [
                    int(row[f"stride{stride}_nearest_pixels"])
                    for row in selected
                ]

                occupied_values = [
                    int(row[f"stride{stride}_maxpool_occupied_cells"])
                    for row in selected
                ]

                nonempty_nearest = sum(
                    value > 0 for value in nearest_values
                )

                summary_rows.append({
                    "mask_type": mask_type,
                    "input_size": size,
                    "stride": stride,
                    "positive_records": input_count,
                    "nonempty_nearest": nonempty_nearest,
                    "empty_nearest": input_count - nonempty_nearest,
                    "tiny_1_to_4_pixels": sum(
                        1 <= v <= 4 for v in nearest_values
                    ),
                    "tiny_1_to_9_pixels": sum(
                        1 <= v <= 9 for v in nearest_values
                    ),
                    "area_min": min(nearest_values) if nearest_values else 0,
                    "area_p5": percentile(nearest_values, 5),
                    "area_p10": percentile(nearest_values, 10),
                    "area_median": percentile(nearest_values, 50),
                    "area_p95": percentile(nearest_values, 95),
                    "area_max": max(nearest_values) if nearest_values else 0,
                    "maxpool_nonempty": sum(
                        value > 0 for value in occupied_values
                    ),
                    "maxpool_occupied_cells_median": percentile(
                        occupied_values,
                        50,
                    ),
                })

    summary_fields = list(summary_rows[0].keys())

    write_csv(
        OUTPUT / "resolution_detail_summary.csv",
        summary_fields,
        summary_rows,
    )

    summary = {
        "stage": "32B",
        "status": "COMPLETED",
        "mask_records": len(previous_rows),
        "hashes_verified": verified_hashes,
        "combined_negative_masks_empty": negative_combined_empty,
        "input_sizes": INPUT_SIZES,
        "strides_tested": STRIDES,
        "downsampling_methods": [
            "nearest-neighbour",
            "max-pooling occupancy",
        ],
        "positive_combined_records": 581,
        "individual_instances": 748,
        "feature_map_results_are_approximations": True,
        "test_data_used": False,
        "original_dataset_modified": False,
        "training_performed": False,
        "output_directory": str(OUTPUT),
    }

    with (OUTPUT / "resolution_analysis_summary.json").open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, indent=4)

    # --------------------------------------------------------
    # Console summary
    # --------------------------------------------------------

    print("\n" + "=" * 76)
    print("RESOLUTION ANALYSIS V2 COMPLETED")
    print("=" * 76)

    print("Masks processed:", len(previous_rows))
    print("Hashes verified:", verified_hashes)
    print("Empty negative combined masks:", negative_combined_empty)

    for mask_type in ("combined", "instance"):
        print(f"\n{mask_type.upper()} POSITIVE MASKS")

        for size in INPUT_SIZES:
            selected = [
                row for row in summary_rows
                if row["mask_type"] == mask_type
                and int(row["input_size"]) == size
                and row["stride"] != "input"
            ]

            input_row = next(
                row for row in summary_rows
                if row["mask_type"] == mask_type
                and int(row["input_size"]) == size
                and row["stride"] == "input"
            )

            print(
                f"\nInput {size}px | "
                f"input area median={input_row['area_median']} | "
                f"p10={input_row['area_p10']} | "
                f"<=4px={input_row['tiny_1_to_4_pixels']} | "
                f"<=9px={input_row['tiny_1_to_9_pixels']}"
            )

            for row in selected:
                print(
                    f"  stride {row['stride']}: "
                    f"nearest={row['nonempty_nearest']}/"
                    f"{row['positive_records']}, "
                    f"empty={row['empty_nearest']}, "
                    f"tiny<=4={row['tiny_1_to_4_pixels']}, "
                    f"maxpool cells median="
                    f"{row['maxpool_occupied_cells_median']}"
                )

    print("\nOutput directory:")
    print(OUTPUT)

    print("\nTest data used: NO")
    print("Original dataset modified: NO")
    print("Training performed: NO")


if __name__ == "__main__":
    main()
