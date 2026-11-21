
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MASK_ROOT = ROOT / "data" / "derived" / "localization_masks_v2"

OUTPUT = ROOT / "data" / "audit" / "mask_resolution_audit_v1"

INPUT_SIZES = [224, 288, 320, 384, 448, 512]

EXPECTED_COMBINED = 3316
EXPECTED_POSITIVE_IMAGES = 581
EXPECTED_NEGATIVE_IMAGES = 2735
EXPECTED_INSTANCES = 748


# ============================================================
# HELPERS
# ============================================================

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def read_csv(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        return reader.fieldnames, list(reader)


def write_csv(path: Path, fields: list[str], rows: list[dict]):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def binary_mask_valid(mask: Image.Image) -> bool:
    if mask.mode != "L":
        return False

    colors = mask.getcolors(maxcolors=3)

    if colors is None:
        return False

    return {value for _, value in colors}.issubset({0, 255})


def foreground_stats(mask: Image.Image):
    foreground = mask.histogram()[255]
    bbox = mask.getbbox()

    if bbox is None:
        return foreground, 0, 0

    left, top, right, bottom = bbox

    return foreground, right - left, bottom - top


def resize_and_pad(mask: Image.Image, target_size: int):
    """
    Preserve aspect ratio, resize using nearest-neighbor
    interpolation, then center-pad on a black square canvas.
    """
    width, height = mask.size

    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid mask dimensions: {mask.size}")

    scale = min(
        target_size / width,
        target_size / height,
    )

    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    resized = mask.resize(
        (new_width, new_height),
        resample=Image.Resampling.NEAREST,
    )

    canvas = Image.new(
        "L",
        (target_size, target_size),
        0,
    )

    left = (target_size - new_width) // 2
    top = (target_size - new_height) // 2

    canvas.paste(resized, (left, top))

    return canvas, new_width, new_height


def summarize_records(records, mask_type):
    selected = [
        row for row in records
        if row["mask_type"] == mask_type
        and int(row["label"]) == 1
    ]

    summary = []

    for size in INPUT_SIZES:
        input_pixels = [
            int(row[f"input_{size}_foreground_pixels"])
            for row in selected
        ]

        stride4_pixels = [
            int(row[f"stride4_{size}_foreground_pixels"])
            for row in selected
        ]

        stride8_pixels = [
            int(row[f"stride8_{size}_foreground_pixels"])
            for row in selected
        ]

        count = len(selected)

        def count_nonempty(values):
            return sum(value > 0 for value in values)

        summary.append({
            "mask_type": mask_type,
            "input_size": size,
            "positive_records": count,
            "input_nonempty": count_nonempty(input_pixels),
            "input_empty": count - count_nonempty(input_pixels),
            "input_le_4_pixels": sum(
                0 < value <= 4 for value in input_pixels
            ),
            "input_le_9_pixels": sum(
                0 < value <= 9 for value in input_pixels
            ),
            "stride4_resolution": size // 4,
            "stride4_nonempty": count_nonempty(stride4_pixels),
            "stride4_empty": count - count_nonempty(stride4_pixels),
            "stride4_le_4_pixels": sum(
                0 < value <= 4 for value in stride4_pixels
            ),
            "stride4_le_9_pixels": sum(
                0 < value <= 9 for value in stride4_pixels
            ),
            "stride8_resolution": size // 8,
            "stride8_nonempty": count_nonempty(stride8_pixels),
            "stride8_empty": count - count_nonempty(stride8_pixels),
            "stride8_le_4_pixels": sum(
                0 < value <= 4 for value in stride8_pixels
            ),
            "stride8_le_9_pixels": sum(
                0 < value <= 9 for value in stride8_pixels
            ),
        })

    return summary


# ============================================================
# AUDIT
# ============================================================

def main():
    print("=" * 76)
    print("FRACATLAS FRACTURE MASK RESOLUTION SURVIVABILITY AUDIT V1")
    print("=" * 76)

    if not MASK_ROOT.is_dir():
        raise FileNotFoundError(MASK_ROOT)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists; refusing to overwrite:\n{OUTPUT}"
        )

    _, combined_rows = read_csv(
        MASK_ROOT / "mask_manifest.csv"
    )

    _, instance_rows = read_csv(
        MASK_ROOT / "instance_manifest.csv"
    )

    if len(combined_rows) != EXPECTED_COMBINED:
        raise ValueError(
            f"Expected {EXPECTED_COMBINED} combined masks, "
            f"found {len(combined_rows)}"
        )

    if len(instance_rows) != EXPECTED_INSTANCES:
        raise ValueError(
            f"Expected {EXPECTED_INSTANCES} instance masks, "
            f"found {len(instance_rows)}"
        )

    positive_images = sum(
        int(row["label"]) == 1 for row in combined_rows
    )

    negative_images = sum(
        int(row["label"]) == 0 for row in combined_rows
    )

    if positive_images != EXPECTED_POSITIVE_IMAGES:
        raise ValueError("Positive image count mismatch.")

    if negative_images != EXPECTED_NEGATIVE_IMAGES:
        raise ValueError("Negative image count mismatch.")

    OUTPUT.mkdir(parents=True, exist_ok=False)

    records = []

    combined_empty_count = 0

    mask_sources = [
        (
            "combined",
            row["image_id"],
            "",
            int(row["label"]),
            row["combined_mask_path"],
            row["combined_mask_sha256"],
        )
        for row in combined_rows
    ]

    mask_sources.extend([
        (
            "instance",
            row["image_id"],
            row["annotation_id"],
            int(row["label"]),
            row["mask_relative_path"],
            row["mask_sha256"],
        )
        for row in instance_rows
    ])

    print("\nMask records:")
    print("Combined:", len(combined_rows))
    print("Individual instances:", len(instance_rows))
    print("Total:", len(mask_sources))

    print("\nAuditing native-resolution masks and resizing...")

    for index, item in enumerate(mask_sources, start=1):
        (
            mask_type,
            image_id,
            annotation_id,
            label,
            relative_path,
            expected_hash,
        ) = item

        path = MASK_ROOT / relative_path

        if not path.is_file():
            raise FileNotFoundError(path)

        actual_hash = sha256_file(path)

        if actual_hash != expected_hash.strip().lower():
            raise ValueError(
                f"Mask SHA-256 mismatch: {image_id}, {annotation_id}"
            )

        with Image.open(path) as image:
            if image.format != "PNG":
                raise ValueError(f"Non-PNG mask: {path}")

            mask = image.copy()

        if not binary_mask_valid(mask):
            raise ValueError(f"Mask is not binary: {path}")

        original_width, original_height = mask.size

        original_pixels, original_box_w, original_box_h = (
            foreground_stats(mask)
        )

        if label == 1 and original_pixels == 0:
            raise ValueError(
                f"Positive mask is empty: {image_id}/{annotation_id}"
            )

        if label == 0 and original_pixels != 0:
            raise ValueError(
                f"Negative mask is nonempty: {image_id}"
            )

        if mask_type == "combined" and label == 0:
            combined_empty_count += 1

        record = {
            "mask_type": mask_type,
            "image_id": image_id,
            "annotation_id": annotation_id,
            "label": label,
            "original_width": original_width,
            "original_height": original_height,
            "original_foreground_pixels": original_pixels,
            "original_foreground_fraction": round(
                original_pixels / (original_width * original_height),
                10,
            ),
            "original_bbox_width": original_box_w,
            "original_bbox_height": original_box_h,
            "mask_relative_path": relative_path,
            "sha256_verified": True,
        }

        for size in INPUT_SIZES:
            resized, new_width, new_height = resize_and_pad(
                mask,
                size,
            )

            pixels, bbox_w, bbox_h = foreground_stats(resized)

            # Approximate effective feature-map supervision.
            stride4_size = size // 4
            stride8_size = size // 8

            stride4 = resized.resize(
                (stride4_size, stride4_size),
                resample=Image.Resampling.NEAREST,
            )

            stride8 = resized.resize(
                (stride8_size, stride8_size),
                resample=Image.Resampling.NEAREST,
            )

            stride4_pixels, stride4_w, stride4_h = (
                foreground_stats(stride4)
            )

            stride8_pixels, stride8_w, stride8_h = (
                foreground_stats(stride8)
            )

            record.update({
                f"resized_width_{size}": new_width,
                f"resized_height_{size}": new_height,
                f"input_{size}_foreground_pixels": pixels,
                f"input_{size}_nonempty": pixels > 0,
                f"input_{size}_bbox_width": bbox_w,
                f"input_{size}_bbox_height": bbox_h,
                f"stride4_{size}_foreground_pixels": stride4_pixels,
                f"stride4_{size}_nonempty": stride4_pixels > 0,
                f"stride4_{size}_bbox_width": stride4_w,
                f"stride4_{size}_bbox_height": stride4_h,
                f"stride8_{size}_foreground_pixels": stride8_pixels,
                f"stride8_{size}_nonempty": stride8_pixels > 0,
                f"stride8_{size}_bbox_width": stride8_w,
                f"stride8_{size}_bbox_height": stride8_h,
            })

        records.append(record)

        if index % 500 == 0:
            print(f"Processed {index}/{len(mask_sources)} masks.")

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary_rows = (
        summarize_records(records, "combined")
        + summarize_records(records, "instance")
    )

    fields = list(records[0].keys())

    write_csv(
        OUTPUT / "per_mask_resolution_audit.csv",
        fields,
        records,
    )

    write_csv(
        OUTPUT / "resolution_survival_summary.csv",
        list(summary_rows[0].keys()),
        summary_rows,
    )

    # Calculate descriptive lesion dimensions.
    positive_combined = [
        row for row in records
        if row["mask_type"] == "combined"
        and int(row["label"]) == 1
    ]

    positive_instances = [
        row for row in records
        if row["mask_type"] == "instance"
    ]

    summary_json = {
        "stage": "32A",
        "status": "COMPLETED",
        "combined_masks_audited": len(combined_rows),
        "positive_images": positive_images,
        "negative_images": negative_images,
        "individual_instances_audited": len(instance_rows),
        "combined_negative_empty_masks": combined_empty_count,
        "all_mask_sha256_verified": True,
        "all_masks_binary": True,
        "input_sizes": INPUT_SIZES,
        "mask_records_processed": len(records),
        "positive_combined_mask_bbox_width_median": sorted(
            row["original_bbox_width"]
            for row in positive_combined
        )[len(positive_combined) // 2],
        "positive_combined_mask_bbox_height_median": sorted(
            row["original_bbox_height"]
            for row in positive_combined
        )[len(positive_combined) // 2],
        "instance_bbox_width_median": sorted(
            row["original_bbox_width"]
            for row in positive_instances
        )[len(positive_instances) // 2],
        "instance_bbox_height_median": sorted(
            row["original_bbox_height"]
            for row in positive_instances
        )[len(positive_instances) // 2],
        "resampling": "Nearest-neighbor",
        "aspect_ratio": "Preserved",
        "padding": "Centered black padding",
        "test_data_used": False,
        "original_dataset_modified": False,
        "training_performed": False,
        "output_directory": str(OUTPUT),
    }

    with (OUTPUT / "resolution_audit_summary.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary_json, file, indent=4)

    # --------------------------------------------------------
    # Console report
    # --------------------------------------------------------

    print("\n" + "=" * 76)
    print("MASK RESOLUTION AUDIT COMPLETED")
    print("=" * 76)

    print("Combined masks:", len(combined_rows))
    print("Positive fracture images:", positive_images)
    print("Negative images:", negative_images)
    print("Individual fracture instances:", len(instance_rows))
    print("Mask records processed:", len(records))
    print("All hashes verified: YES")
    print("All masks binary: YES")
    print("Negative combined masks empty:", combined_empty_count)

    print("\nRESOLUTION SURVIVAL: COMBINED POSITIVE MASKS")

    for row in summary_rows:
        if row["mask_type"] != "combined":
            continue

        print(
            f"{row['input_size']}px | "
            f"input nonempty={row['input_nonempty']}/"
            f"{row['positive_records']} | "
            f"stride4={row['stride4_nonempty']}/"
            f"{row['positive_records']} | "
            f"stride8={row['stride8_nonempty']}/"
            f"{row['positive_records']}"
        )

    print("\nRESOLUTION SURVIVAL: INDIVIDUAL INSTANCES")

    for row in summary_rows:
        if row["mask_type"] != "instance":
            continue

        print(
            f"{row['input_size']}px | "
            f"input nonempty={row['input_nonempty']}/"
            f"{row['positive_records']} | "
            f"stride4={row['stride4_nonempty']}/"
            f"{row['positive_records']} | "
            f"stride8={row['stride8_nonempty']}/"
            f"{row['positive_records']}"
        )

    print("\nOutput directory:")
    print(OUTPUT)

    print("\nTest data used: NO")
    print("Original dataset modified: NO")
    print("Training performed: NO")


if __name__ == "__main__":
    main()
