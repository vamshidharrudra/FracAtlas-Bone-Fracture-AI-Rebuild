
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict, Counter
from pathlib import Path

import sys

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from config.settings import DATASET_ROOT

from PIL import Image, ImageOps, ImageChops


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]



MASK_ROOT = ROOT / "data" / "derived" / "localization_masks_v2"

OUTPUT = ROOT / "data" / "audit" / "localization_mask_integrity_v1"

EXPECTED_SPLITS = {
    "train": {
        "images": 2730,
        "positive": 478,
        "negative": 2252,
    },
    "valid": {
        "images": 586,
        "positive": 103,
        "negative": 483,
    },
}

EXPECTED_IMAGES = 3316
EXPECTED_POSITIVES = 581
EXPECTED_NEGATIVES = 2735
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


def image_key(value: str) -> str:
    return Path(str(value).replace("\\", "/")).name.lower()


def is_binary_mask(mask: Image.Image) -> bool:
    if mask.mode != "L":
        return False

    colors = mask.getcolors(maxcolors=3)

    if colors is None:
        return False

    values = {value for _, value in colors}

    return values.issubset({0, 255})


def foreground_pixels(mask: Image.Image) -> int:
    return mask.histogram()[255]


def add_issue(issues, issue_type, image_id, details):
    issues.append({
        "issue_type": issue_type,
        "image_id": image_id,
        "details": str(details),
    })


# ============================================================
# MAIN AUDIT
# ============================================================

def main():
    print("=" * 76)
    print("FRACATLAS LOCALIZATION MASK INTEGRITY AUDIT V1")
    print("=" * 76)

    if not MASK_ROOT.is_dir():
        raise FileNotFoundError(MASK_ROOT)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Audit output already exists; refusing to overwrite:\n{OUTPUT}"
        )

    mask_fields, mask_rows = read_csv(
        MASK_ROOT / "mask_manifest.csv"
    )

    instance_fields, instance_rows = read_csv(
        MASK_ROOT / "instance_manifest.csv"
    )

    required_mask_fields = {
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
        "combined_mask_path",
        "combined_mask_sha256",
    }

    required_instance_fields = {
        "image_id",
        "split",
        "label",
        "annotation_id",
        "instance_index",
        "component_count",
        "foreground_pixels",
        "mask_relative_path",
        "mask_sha256",
    }

    if not required_mask_fields.issubset(set(mask_fields or [])):
        raise ValueError("Combined mask manifest schema is incomplete.")

    if not required_instance_fields.issubset(
        set(instance_fields or [])
    ):
        raise ValueError("Instance manifest schema is incomplete.")

    if len(mask_rows) != EXPECTED_IMAGES:
        raise ValueError(
            f"Expected {EXPECTED_IMAGES} combined masks, "
            f"found {len(mask_rows)}"
        )

    if len(instance_rows) != EXPECTED_INSTANCES:
        raise ValueError(
            f"Expected {EXPECTED_INSTANCES} instances, "
            f"found {len(instance_rows)}"
        )

    OUTPUT.mkdir(parents=True, exist_ok=False)

    issues = []
    image_audits = []
    instance_audits = []

    # --------------------------------------------------------
    # 1. Validate split and manifest counts
    # --------------------------------------------------------

    print("\n1. Checking frozen manifest counts...")

    split_image_counts = Counter()
    split_label_counts = defaultdict(Counter)

    image_rows = {}
    instances_by_image = defaultdict(list)

    for row in mask_rows:
        key = image_key(row["image_id"])

        if key in image_rows:
            add_issue(
                issues,
                "DUPLICATE_IMAGE_MANIFEST",
                row["image_id"],
                "Duplicate image ID in combined mask manifest",
            )
            continue

        image_rows[key] = row

        split = row["split"].strip().lower()
        label = int(row["label"])

        split_image_counts[split] += 1
        split_label_counts[split][label] += 1

    for row in instance_rows:
        key = image_key(row["image_id"])
        instances_by_image[key].append(row)

        if key not in image_rows:
            add_issue(
                issues,
                "ORPHAN_INSTANCE_RECORD",
                row["image_id"],
                "Instance record has no combined mask manifest entry",
            )
            continue

        parent = image_rows[key]

        if row["split"] != parent["split"]:
            add_issue(
                issues,
                "INSTANCE_SPLIT_MISMATCH",
                row["image_id"],
                "Instance and combined mask split differ",
            )

        if int(row["label"]) != int(parent["label"]):
            add_issue(
                issues,
                "INSTANCE_LABEL_MISMATCH",
                row["image_id"],
                "Instance and combined mask labels differ",
            )

    for split, expected in EXPECTED_SPLITS.items():
        actual_images = split_image_counts[split]
        positives = split_label_counts[split][1]
        negatives = split_label_counts[split][0]

        print(
            f"{split}: images={actual_images}, "
            f"positive={positives}, negative={negatives}"
        )

        if actual_images != expected["images"]:
            add_issue(
                issues,
                "SPLIT_IMAGE_COUNT_MISMATCH",
                split,
                f"Expected {expected['images']}, got {actual_images}",
            )

        if positives != expected["positive"]:
            add_issue(
                issues,
                "SPLIT_POSITIVE_COUNT_MISMATCH",
                split,
                f"Expected {expected['positive']}, got {positives}",
            )

        if negatives != expected["negative"]:
            add_issue(
                issues,
                "SPLIT_NEGATIVE_COUNT_MISMATCH",
                split,
                f"Expected {expected['negative']}, got {negatives}",
            )

    if set(split_image_counts.keys()) != {"train", "valid"}:
        add_issue(
            issues,
            "UNEXPECTED_SPLIT",
            "",
            f"Observed splits: {sorted(split_image_counts.keys())}",
        )

    # --------------------------------------------------------
    # 2. Check expected file inventory
    # --------------------------------------------------------

    print("\n2. Checking mask file inventory...")

    expected_combined_paths = {
        str(row["combined_mask_path"]).replace("\\", "/")
        for row in mask_rows
    }

    expected_instance_paths = {
        str(row["mask_relative_path"]).replace("\\", "/")
        for row in instance_rows
    }

    actual_combined_paths = set()
    actual_instance_paths = set()

    for split in ("train", "valid"):
        combined_dir = MASK_ROOT / split / "combined"
        instance_dir = MASK_ROOT / split / "instances"

        if combined_dir.exists():
            for path in combined_dir.rglob("*"):
                if path.is_file():
                    actual_combined_paths.add(
                        path.relative_to(MASK_ROOT).as_posix()
                    )

        if instance_dir.exists():
            for path in instance_dir.rglob("*"):
                if path.is_file():
                    actual_instance_paths.add(
                        path.relative_to(MASK_ROOT).as_posix()
                    )

    for path in sorted(expected_combined_paths - actual_combined_paths):
        add_issue(
            issues,
            "MISSING_COMBINED_MASK",
            path,
            "Manifest refers to missing combined mask",
        )

    for path in sorted(actual_combined_paths - expected_combined_paths):
        add_issue(
            issues,
            "UNEXPECTED_COMBINED_MASK",
            path,
            "File exists but is not listed in manifest",
        )

    for path in sorted(expected_instance_paths - actual_instance_paths):
        add_issue(
            issues,
            "MISSING_INSTANCE_MASK",
            path,
            "Manifest refers to missing instance mask",
        )

    for path in sorted(actual_instance_paths - expected_instance_paths):
        add_issue(
            issues,
            "UNEXPECTED_INSTANCE_MASK",
            path,
            "File exists but is not listed in manifest",
        )

    print(f"Combined files found: {len(actual_combined_paths)}")
    print(f"Instance files found: {len(actual_instance_paths)}")

    # --------------------------------------------------------
    # 3. Check annotation IDs and instance indices
    # --------------------------------------------------------

    print("\n3. Checking annotation record uniqueness...")

    annotation_ids = [
        str(row["annotation_id"])
        for row in instance_rows
    ]

    duplicate_annotation_ids = [
        key for key, count in Counter(annotation_ids).items()
        if count > 1
    ]

    for annotation_id in duplicate_annotation_ids:
        add_issue(
            issues,
            "DUPLICATE_ANNOTATION_ID",
            "",
            f"Annotation ID repeated: {annotation_id}",
        )

    instance_paths = [
        str(row["mask_relative_path"]).replace("\\", "/")
        for row in instance_rows
    ]

    for path, count in Counter(instance_paths).items():
        if count > 1:
            add_issue(
                issues,
                "DUPLICATE_INSTANCE_PATH",
                path,
                f"Path appears {count} times",
            )

    # --------------------------------------------------------
    # 4. Verify each combined mask and its source image
    # --------------------------------------------------------

    print("\n4. Auditing every combined mask and source image...")

    verified_images = 0
    verified_source_hashes = 0
    verified_combined_hashes = 0
    valid_binary_combined = 0
    exact_union_matches = 0

    for index, (key, row) in enumerate(
        sorted(image_rows.items()),
        start=1,
    ):
        image_id = row["image_id"]
        split = row["split"].strip().lower()
        label = int(row["label"])

        local_issues_before = len(issues)

        width = int(row["oriented_width"])
        height = int(row["oriented_height"])

        grouped_instances = instances_by_image.get(key, [])

        combined_relative = str(
            row["combined_mask_path"]
        ).replace("\\", "/")

        combined_path = MASK_ROOT / combined_relative

        source_path = Path(row["source_image_path"])

        record = {
            "image_id": image_id,
            "split": split,
            "label": label,
            "instance_count_manifest": int(row["instance_count"]),
            "instance_count_records": len(grouped_instances),
            "source_exists": False,
            "source_sha256_match": False,
            "source_oriented_dimensions_match": False,
            "combined_mask_exists": combined_path.is_file(),
            "combined_mask_sha256_match": False,
            "combined_mask_binary": False,
            "combined_mask_dimensions_match": False,
            "combined_mask_pixels_match_manifest": False,
            "mask_nonempty": False,
            "instance_union_exact_match": False,
            "status": "FAILED",
        }

        # Source image existence.
        try:
            if not source_path.is_file():
                raise FileNotFoundError(source_path)

            record["source_exists"] = True

            actual_source_hash = sha256_file(source_path)

            expected_source_hash = row[
                "source_sha256"
            ].strip().lower()

            record["source_sha256_match"] = (
                actual_source_hash == expected_source_hash
            )

            if record["source_sha256_match"]:
                verified_source_hashes += 1
            else:
                add_issue(
                    issues,
                    "SOURCE_SHA256_MISMATCH",
                    image_id,
                    "Original image hash differs from manifest",
                )

            with Image.open(source_path) as original:
                oriented = ImageOps.exif_transpose(original)
                oriented.load()

                record["source_oriented_dimensions_match"] = (
                    oriented.size == (width, height)
                )

            if not record["source_oriented_dimensions_match"]:
                add_issue(
                    issues,
                    "SOURCE_DIMENSION_MISMATCH",
                    image_id,
                    "EXIF-oriented source dimensions differ from manifest",
                )

        except Exception as exc:
            add_issue(
                issues,
                "SOURCE_IMAGE_AUDIT_ERROR",
                image_id,
                exc,
            )

        combined_mask = None

        # Combined mask checks.
        try:
            if not combined_path.is_file():
                raise FileNotFoundError(combined_path)

            actual_hash = sha256_file(combined_path)

            record["combined_mask_sha256_match"] = (
                actual_hash == row["combined_mask_sha256"].strip().lower()
            )

            if record["combined_mask_sha256_match"]:
                verified_combined_hashes += 1
            else:
                add_issue(
                    issues,
                    "COMBINED_MASK_SHA256_MISMATCH",
                    image_id,
                    "Combined mask hash differs from manifest",
                )

            with Image.open(combined_path) as image:
                if image.format != "PNG":
                    add_issue(
                        issues,
                        "COMBINED_FORMAT_INVALID",
                        image_id,
                        f"Expected PNG, found {image.format}",
                    )

                combined_mask = image.copy()

            record["combined_mask_binary"] = is_binary_mask(
                combined_mask
            )

            if record["combined_mask_binary"]:
                valid_binary_combined += 1
            else:
                add_issue(
                    issues,
                    "COMBINED_MASK_NOT_BINARY",
                    image_id,
                    "Mask must contain only pixel values 0 and 255",
                )

            record["combined_mask_dimensions_match"] = (
                combined_mask.size == (width, height)
                and combined_mask.mode == "L"
            )

            if not record["combined_mask_dimensions_match"]:
                add_issue(
                    issues,
                    "COMBINED_MASK_DIMENSION_OR_MODE_ERROR",
                    image_id,
                    (
                        f"Actual mode/size={combined_mask.mode}/"
                        f"{combined_mask.size}; expected L/{(width, height)}"
                    ),
                )

            actual_foreground = foreground_pixels(combined_mask)

            record["combined_mask_pixels_match_manifest"] = (
                actual_foreground == int(row["foreground_pixels"])
            )

            if not record["combined_mask_pixels_match_manifest"]:
                add_issue(
                    issues,
                    "COMBINED_FOREGROUND_COUNT_MISMATCH",
                    image_id,
                    (
                        f"Actual {actual_foreground}, "
                        f"manifest {row['foreground_pixels']}"
                    ),
                )

            record["mask_nonempty"] = actual_foreground > 0

            if label == 1 and not record["mask_nonempty"]:
                add_issue(
                    issues,
                    "POSITIVE_EMPTY_MASK",
                    image_id,
                    "Positive image has an empty combined mask",
                )

            if label == 0 and record["mask_nonempty"]:
                add_issue(
                    issues,
                    "NEGATIVE_NONEMPTY_MASK",
                    image_id,
                    "Negative image has foreground mask pixels",
                )

        except Exception as exc:
            add_issue(
                issues,
                "COMBINED_MASK_AUDIT_ERROR",
                image_id,
                exc,
            )

        # Annotation-presence consistency.
        expected_has_annotation = label == 1

        manifest_has_annotation = (
            str(row["has_coco_annotation"]).strip().lower()
            == "true"
        )

        if manifest_has_annotation != expected_has_annotation:
            add_issue(
                issues,
                "ANNOTATION_PRESENCE_LABEL_MISMATCH",
                image_id,
                (
                    f"Label={label}, "
                    f"has_coco_annotation={row['has_coco_annotation']}"
                ),
            )

        if len(grouped_instances) != int(row["instance_count"]):
            add_issue(
                issues,
                "INSTANCE_COUNT_MISMATCH",
                image_id,
                (
                    f"Manifest={row['instance_count']}, "
                    f"records={len(grouped_instances)}"
                ),
            )

        if label == 1 and len(grouped_instances) == 0:
            add_issue(
                issues,
                "POSITIVE_WITHOUT_INSTANCES",
                image_id,
                "Positive image has no individual instance records",
            )

        if label == 0 and len(grouped_instances) != 0:
            add_issue(
                issues,
                "NEGATIVE_HAS_INSTANCES",
                image_id,
                "Negative image unexpectedly has instance records",
            )

        # ----------------------------------------------------
        # 5. Verify every instance and reconstruct exact union
        # ----------------------------------------------------

        union_mask = Image.new("L", (width, height), 0)
        instance_index_values = []

        instance_files_valid = True

        for instance in grouped_instances:
            annotation_id = instance["annotation_id"]

            instance_relative = str(
                instance["mask_relative_path"]
            ).replace("\\", "/")

            instance_path = MASK_ROOT / instance_relative

            instance_record = {
                "image_id": image_id,
                "annotation_id": annotation_id,
                "instance_index": instance["instance_index"],
                "file_exists": instance_path.is_file(),
                "sha256_match": False,
                "format_valid": False,
                "binary": False,
                "dimensions_match": False,
                "foreground_count_match": False,
                "nonempty": False,
                "status": "FAILED",
            }

            try:
                if not instance_path.is_file():
                    raise FileNotFoundError(instance_path)

                actual_instance_hash = sha256_file(instance_path)

                instance_record["sha256_match"] = (
                    actual_instance_hash
                    == instance["mask_sha256"].strip().lower()
                )

                if not instance_record["sha256_match"]:
                    add_issue(
                        issues,
                        "INSTANCE_SHA256_MISMATCH",
                        image_id,
                        f"Annotation {annotation_id}",
                    )

                with Image.open(instance_path) as image:
                    instance_mask = image.copy()
                    instance_record["format_valid"] = (
                        image.format == "PNG"
                    )

                if not instance_record["format_valid"]:
                    add_issue(
                        issues,
                        "INSTANCE_FORMAT_INVALID",
                        image_id,
                        f"Annotation {annotation_id}",
                    )

                instance_record["binary"] = is_binary_mask(
                    instance_mask
                )

                if not instance_record["binary"]:
                    add_issue(
                        issues,
                        "INSTANCE_MASK_NOT_BINARY",
                        image_id,
                        f"Annotation {annotation_id}",
                    )

                instance_record["dimensions_match"] = (
                    instance_mask.mode == "L"
                    and instance_mask.size == (width, height)
                )

                if not instance_record["dimensions_match"]:
                    add_issue(
                        issues,
                        "INSTANCE_DIMENSION_ERROR",
                        image_id,
                        f"Annotation {annotation_id}",
                    )

                actual_instance_foreground = foreground_pixels(
                    instance_mask
                )

                instance_record["foreground_count_match"] = (
                    actual_instance_foreground
                    == int(instance["foreground_pixels"])
                )

                if not instance_record["foreground_count_match"]:
                    add_issue(
                        issues,
                        "INSTANCE_FOREGROUND_COUNT_MISMATCH",
                        image_id,
                        f"Annotation {annotation_id}",
                    )

                instance_record["nonempty"] = (
                    actual_instance_foreground > 0
                )

                if not instance_record["nonempty"]:
                    add_issue(
                        issues,
                        "EMPTY_INSTANCE_MASK",
                        image_id,
                        f"Annotation {annotation_id}",
                    )

                if int(instance["component_count"]) < 1:
                    add_issue(
                        issues,
                        "INVALID_COMPONENT_COUNT",
                        image_id,
                        f"Annotation {annotation_id}",
                    )

                if instance_mask.size == (width, height):
                    union_mask = ImageChops.lighter(
                        union_mask,
                        instance_mask,
                    )
                else:
                    instance_files_valid = False

                instance_index_values.append(
                    int(instance["instance_index"])
                )

                checks = [
                    instance_record["file_exists"],
                    instance_record["sha256_match"],
                    instance_record["format_valid"],
                    instance_record["binary"],
                    instance_record["dimensions_match"],
                    instance_record["foreground_count_match"],
                    instance_record["nonempty"],
                ]

                instance_record["status"] = (
                    "PASS" if all(checks) else "FAILED"
                )

            except Exception as exc:
                instance_files_valid = False

                add_issue(
                    issues,
                    "INSTANCE_MASK_AUDIT_ERROR",
                    image_id,
                    f"Annotation {annotation_id}: {exc}",
                )

            instance_audits.append(instance_record)

        # Validate contiguous instance indices.
        expected_indices = list(
            range(1, len(grouped_instances) + 1)
        )

        if sorted(instance_index_values) != expected_indices:
            add_issue(
                issues,
                "INSTANCE_INDEX_SEQUENCE_ERROR",
                image_id,
                (
                    f"Expected {expected_indices}, "
                    f"found {sorted(instance_index_values)}"
                ),
            )

        # Exact pixel union check.
        if combined_mask is not None and instance_files_valid:
            if union_mask.size == combined_mask.size:
                difference = ImageChops.difference(
                    union_mask,
                    combined_mask,
                )

                record["instance_union_exact_match"] = (
                    difference.getbbox() is None
                )

                if record["instance_union_exact_match"]:
                    exact_union_matches += 1
                else:
                    add_issue(
                        issues,
                        "INSTANCE_UNION_MISMATCH",
                        image_id,
                        (
                            "Pixel-wise union of individual instance masks "
                            "does not equal combined mask"
                        ),
                    )

        checks = [
            record["source_exists"],
            record["source_sha256_match"],
            record["source_oriented_dimensions_match"],
            record["combined_mask_exists"],
            record["combined_mask_sha256_match"],
            record["combined_mask_binary"],
            record["combined_mask_dimensions_match"],
            record["combined_mask_pixels_match_manifest"],
            record["instance_union_exact_match"],
        ]

        if len(issues) == local_issues_before and all(checks):
            record["status"] = "PASS"
            verified_images += 1

        image_audits.append(record)

        if index % 500 == 0:
            print(
                f"Audited {index}/{len(image_rows)} development images."
            )

    # --------------------------------------------------------
    # 6. Write reports
    # --------------------------------------------------------

    write_csv(
        OUTPUT / "per_image_integrity_audit.csv",
        [
            "image_id",
            "split",
            "label",
            "instance_count_manifest",
            "instance_count_records",
            "source_exists",
            "source_sha256_match",
            "source_oriented_dimensions_match",
            "combined_mask_exists",
            "combined_mask_sha256_match",
            "combined_mask_binary",
            "combined_mask_dimensions_match",
            "combined_mask_pixels_match_manifest",
            "mask_nonempty",
            "instance_union_exact_match",
            "status",
        ],
        image_audits,
    )

    write_csv(
        OUTPUT / "per_instance_integrity_audit.csv",
        [
            "image_id",
            "annotation_id",
            "instance_index",
            "file_exists",
            "sha256_match",
            "format_valid",
            "binary",
            "dimensions_match",
            "foreground_count_match",
            "nonempty",
            "status",
        ],
        instance_audits,
    )

    write_csv(
        OUTPUT / "integrity_issues.csv",
        ["issue_type", "image_id", "details"],
        issues,
    )

    issue_distribution = Counter(
        issue["issue_type"] for issue in issues
    )

    summary = {
        "stage": "31D",
        "version": "localization_mask_integrity_v1",
        "status": "PASS" if not issues else "FAIL",
        "combined_mask_records": len(mask_rows),
        "instance_mask_records": len(instance_rows),
        "expected_development_images": EXPECTED_IMAGES,
        "verified_images": verified_images,
        "verified_source_sha256": verified_source_hashes,
        "verified_combined_mask_sha256": verified_combined_hashes,
        "binary_combined_masks": valid_binary_combined,
        "exact_instance_union_matches": exact_union_matches,
        "expected_exact_union_matches": EXPECTED_IMAGES,
        "issues_total": len(issues),
        "issue_distribution": dict(issue_distribution),
        "test_data_used": False,
        "test_annotations_processed": False,
        "original_dataset_modified": False,
        "frozen_splits_modified": False,
        "training_performed": False,
        "output_directory": str(OUTPUT),
    }

    with (OUTPUT / "integrity_summary.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    # --------------------------------------------------------
    # 7. Final report
    # --------------------------------------------------------

    print("\n" + "=" * 76)
    print("LOCALIZATION MASK INTEGRITY AUDIT COMPLETED")
    print("=" * 76)

    print("Combined masks:", len(mask_rows))
    print("Individual instance masks:", len(instance_rows))
    print("Verified source hashes:", verified_source_hashes)
    print("Verified combined mask hashes:", verified_combined_hashes)
    print("Binary combined masks:", valid_binary_combined)
    print("Exact instance unions:", exact_union_matches)
    print("Fully verified images:", verified_images)
    print("Issues:", len(issues))

    print("\nIssue distribution:")
    print(json.dumps(dict(issue_distribution), indent=2))

    print("\nAudit status:", summary["status"])
    print("\nOutput:")
    print(OUTPUT)

    print("\nTest data used: NO")
    print("Original dataset modified: NO")
    print("Frozen splits modified: NO")
    print("Training performed: NO")


if __name__ == "__main__":
    main()
