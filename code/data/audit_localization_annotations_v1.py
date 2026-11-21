
from __future__ import annotations

import csv
import json
import math
import sys
import numpy as np
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image


# ============================================================
# PROJECT PATHS
# ============================================================

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_ROOT.parent

sys.path.insert(0, str(CODE_ROOT))

from config.settings import DATASET_ROOT


ANNOTATION_ROOT = DATASET_ROOT / "Annotations"

VOC_DIR = ANNOTATION_ROOT / "PASCAL VOC"
YOLO_DIR = ANNOTATION_ROOT / "YOLO"

MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"
AUDIT_ROOT = PROJECT_ROOT / "data" / "audit"

TRAIN_CSV = MANIFEST_DIR / "split_v1_train.csv"
VALID_CSV = MANIFEST_DIR / "split_v1_valid.csv"

OUTPUT_DIR = AUDIT_ROOT / "annotation_localization_v1"

EXPECTED_TRAIN_COUNT = 2730
EXPECTED_VALID_COUNT = 586
EXPECTED_DEV_COUNT = 3316


# ============================================================
# GENERAL UTILITIES
# ============================================================

def normalize_id(value: str) -> str:
    return Path(str(value).strip()).stem.casefold()


def write_json(
    path: Path,
    data: dict[str, Any],
) -> None:

    with path.open(
        "x",
        encoding="utf-8",
    ) as handle:

        json.dump(
            data,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:

    if not rows:
        raise ValueError(
            f"Refusing to write an empty CSV: {path}"
        )

    columns = list(rows[0].keys())

    with path.open(
        "x",
        encoding="utf-8-sig",
        newline="",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=columns,
            extrasaction="raise",
        )

        writer.writeheader()
        writer.writerows(rows)


def load_split(
    path: Path,
    expected_split: str,
) -> list[dict[str, Any]]:

    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:

        reader = csv.DictReader(handle)

        required = {
            "image_id_normalized",
            "label",
            "source_image_path",
            "split",
        }

        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"{path.name} missing columns: {sorted(missing)}"
            )

        rows = list(reader)

    if not rows:
        raise ValueError(
            f"Empty split file: {path}"
        )

    seen = set()

    for row in rows:

        image_id = normalize_id(
            row["image_id_normalized"]
        )

        if not image_id:
            raise ValueError("Blank image ID in split.")

        if image_id in seen:
            raise ValueError(
                f"Duplicate ID in {path.name}: {image_id}"
            )

        seen.add(image_id)

        if row["split"].strip() != expected_split:
            raise ValueError(
                f"Split mismatch for {image_id}: "
                f"{row['split']}"
            )

        label = int(row["label"])

        if label not in (0, 1):
            raise ValueError(
                f"Invalid label for {image_id}: {label}"
            )

        image_path = Path(row["source_image_path"])

        if not image_path.is_absolute():
            raise ValueError(
                f"Non-absolute image path: {image_path}"
            )

    return rows


# ============================================================
# PASCAL VOC PARSING
# ============================================================

def parse_voc(
    xml_path: Path,
) -> dict[str, Any]:

    result = {
        "parse_status": "PASS",
        "image_width": None,
        "image_height": None,
        "segmented": None,
        "object_count": 0,
        "boxes": [],
        "object_names": [],
        "errors": [],
    }

    if not xml_path.is_file():

        result["parse_status"] = "MISSING"
        result["errors"].append("VOC_FILE_MISSING")

        return result

    try:

        tree = ET.parse(xml_path)
        root = tree.getroot()

        width_text = root.findtext("size/width")
        height_text = root.findtext("size/height")

        if width_text is None or height_text is None:
            raise ValueError(
                "Missing XML image dimensions."
            )

        width = int(width_text)
        height = int(height_text)

        if width <= 0 or height <= 0:
            raise ValueError(
                "Invalid XML image dimensions."
            )

        result["image_width"] = width
        result["image_height"] = height
        result["segmented"] = root.findtext("segmented")

        objects = root.findall("object")

        for object_index, obj in enumerate(
            objects,
            start=1,
        ):

            object_name = (
                obj.findtext("name") or ""
            ).strip().casefold()

            result["object_names"].append(object_name)

            bbox = obj.find("bndbox")

            if bbox is None:
                result["errors"].append(
                    f"OBJECT_{object_index}_BBOX_MISSING"
                )
                continue

            coordinate_names = [
                "xmin",
                "ymin",
                "xmax",
                "ymax",
            ]

            values = {}

            for name in coordinate_names:

                text_value = bbox.findtext(name)

                if text_value is None:
                    raise ValueError(
                        f"Missing {name} in object {object_index}."
                    )

                value = float(text_value)

                if not math.isfinite(value):
                    raise ValueError(
                        f"Non-finite {name} in object {object_index}."
                    )

                values[name] = value

            box = (
                values["xmin"],
                values["ymin"],
                values["xmax"],
                values["ymax"],
            )

            result["boxes"].append(box)

        result["object_count"] = len(objects)

    except Exception as exc:

        result["parse_status"] = "FAIL"
        result["errors"].append(
            f"XML_PARSE_ERROR: {exc}"
        )

    return result


# ============================================================
# YOLO PARSING
# ============================================================

def parse_yolo(
    txt_path: Path,
) -> dict[str, Any]:

    result = {
        "parse_status": "PASS",
        "object_count": 0,
        "boxes": [],
        "class_ids": [],
        "errors": [],
        "empty_file": False,
    }

    if not txt_path.is_file():

        result["parse_status"] = "MISSING"
        result["errors"].append("YOLO_FILE_MISSING")

        return result

    try:

        content = txt_path.read_text(
            encoding="utf-8-sig"
        )

        lines = [
            (line_number, line.strip())
            for line_number, line in enumerate(
                content.splitlines(),
                start=1,
            )
            if line.strip()
        ]

        if not lines:
            result["empty_file"] = True
            return result

        for line_number, line in lines:

            parts = line.split()

            if len(parts) != 5:
                raise ValueError(
                    f"Line {line_number}: expected 5 values, "
                    f"found {len(parts)}."
                )

            class_value = float(parts[0])

            if (
                not math.isfinite(class_value)
                or not class_value.is_integer()
            ):
                raise ValueError(
                    f"Line {line_number}: invalid class ID."
                )

            class_id = int(class_value)

            center_x = float(parts[1])
            center_y = float(parts[2])
            box_width = float(parts[3])
            box_height = float(parts[4])

            values = [
                center_x,
                center_y,
                box_width,
                box_height,
            ]

            if not all(
                math.isfinite(value)
                for value in values
            ):
                raise ValueError(
                    f"Line {line_number}: non-finite coordinates."
                )

            result["class_ids"].append(class_id)

            result["boxes"].append(
                (
                    center_x,
                    center_y,
                    box_width,
                    box_height,
                )
            )

        result["object_count"] = len(result["boxes"])

    except Exception as exc:

        result["parse_status"] = "FAIL"
        result["errors"].append(
            f"YOLO_PARSE_ERROR: {exc}"
        )

    return result


# ============================================================
# BOUNDING BOX CONVERSION
# ============================================================

def yolo_to_xyxy(
    box: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float]:

    center_x, center_y, width, height = box

    center_x *= image_width
    center_y *= image_height

    width *= image_width
    height *= image_height

    return (
        center_x - width / 2.0,
        center_y - height / 2.0,
        center_x + width / 2.0,
        center_y + height / 2.0,
    )


def voc_to_xyxy(
    box: tuple[float, float, float, float],
    convention: str,
) -> tuple[float, float, float, float]:

    xmin, ymin, xmax, ymax = box

    if convention == "pascal_1_based_inclusive":
        return (
            xmin - 1.0,
            ymin - 1.0,
            xmax,
            ymax,
        )

    if convention == "zero_based":
        return (
            xmin,
            ymin,
            xmax,
            ymax,
        )

    raise ValueError(
        f"Unknown VOC convention: {convention}"
    )


# ============================================================
# BOX VALIDATION
# ============================================================

def validate_voc_box(
    box: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
) -> tuple[bool, list[str]]:

    xmin, ymin, xmax, ymax = box

    errors = []

    if xmax <= xmin:
        errors.append("VOC_NON_POSITIVE_WIDTH")

    if ymax <= ymin:
        errors.append("VOC_NON_POSITIVE_HEIGHT")

    if xmin < 0 or ymin < 0:
        errors.append("VOC_NEGATIVE_COORDINATE")

    if xmax > image_width or ymax > image_height:
        errors.append("VOC_COORDINATE_EXCEEDS_IMAGE")

    return len(errors) == 0, errors


def validate_yolo_box(
    box: tuple[float, float, float, float],
) -> tuple[bool, list[str]]:

    center_x, center_y, width, height = box

    errors = []

    if width <= 0:
        errors.append("YOLO_NON_POSITIVE_WIDTH")

    if height <= 0:
        errors.append("YOLO_NON_POSITIVE_HEIGHT")

    if width > 1 or height > 1:
        errors.append("YOLO_SIZE_EXCEEDS_ONE")

    x1 = center_x - width / 2
    y1 = center_y - height / 2
    x2 = center_x + width / 2
    y2 = center_y + height / 2

    tolerance = 1e-6

    if (
        x1 < -tolerance
        or y1 < -tolerance
        or x2 > 1 + tolerance
        or y2 > 1 + tolerance
    ):
        errors.append("YOLO_BOX_OUTSIDE_IMAGE")

    return len(errors) == 0, errors


# ============================================================
# INTERSECTION OVER UNION
# ============================================================

def calculate_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    intersection_x1 = max(ax1, bx1)
    intersection_y1 = max(ay1, by1)

    intersection_x2 = min(ax2, bx2)
    intersection_y2 = min(ay2, by2)

    intersection_width = max(
        0.0,
        intersection_x2 - intersection_x1,
    )

    intersection_height = max(
        0.0,
        intersection_y2 - intersection_y1,
    )

    intersection_area = (
        intersection_width * intersection_height
    )

    area_a = max(
        0.0,
        ax2 - ax1,
    ) * max(
        0.0,
        ay2 - ay1,
    )

    area_b = max(
        0.0,
        bx2 - bx1,
    ) * max(
        0.0,
        by2 - by1,
    )

    union_area = (
        area_a + area_b - intersection_area
    )

    if union_area <= 0:
        return 0.0

    return float(
        intersection_area / union_area
    )


# ============================================================
# MAIN AUDIT
# ============================================================

def main() -> None:

    print("=" * 76)
    print("FRACATLAS LOCALIZATION ANNOTATION GEOMETRY AUDIT V1")
    print("=" * 76)

    # --------------------------------------------------------
    # OUTPUT SAFETY
    # --------------------------------------------------------

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            "Audit output already exists. Nothing will be "
            f"overwritten:\n{OUTPUT_DIR}"
        )

    if not VOC_DIR.is_dir():
        raise FileNotFoundError(VOC_DIR)

    if not YOLO_DIR.is_dir():
        raise FileNotFoundError(YOLO_DIR)

    # --------------------------------------------------------
    # LOAD TRAINING AND VALIDATION ONLY
    # --------------------------------------------------------

    train_rows = load_split(
        TRAIN_CSV,
        "train",
    )

    valid_rows = load_split(
        VALID_CSV,
        "valid",
    )

    if len(train_rows) != EXPECTED_TRAIN_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_TRAIN_COUNT} training rows, "
            f"found {len(train_rows)}."
        )

    if len(valid_rows) != EXPECTED_VALID_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_VALID_COUNT} validation rows, "
            f"found {len(valid_rows)}."
        )

    train_ids = {
        normalize_id(row["image_id_normalized"])
        for row in train_rows
    }

    valid_ids = {
        normalize_id(row["image_id_normalized"])
        for row in valid_rows
    }

    if train_ids.intersection(valid_ids):
        raise ValueError(
            "Training and validation IDs overlap."
        )

    records = train_rows + valid_rows

    if len(records) != EXPECTED_DEV_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_DEV_COUNT} development images, "
            f"found {len(records)}."
        )

    print("\nDevelopment cohort:")
    print("Training:", len(train_rows))
    print("Validation:", len(valid_rows))
    print("Combined:", len(records))

    label_counts = Counter(
        int(row["label"])
        for row in records
    )

    print("Label counts:", dict(label_counts))

    # --------------------------------------------------------
    # PROCESS EACH DEVELOPMENT IMAGE
    # --------------------------------------------------------

    image_rows = []
    box_rows = []
    issue_rows = []

    coordinate_ious_1based = []
    coordinate_ious_zero_based = []

    total_voc_objects = 0
    total_yolo_objects = 0

    voc_parse_failures = 0
    yolo_parse_failures = 0

    missing_voc = 0
    missing_yolo = 0

    image_dimension_mismatches = 0
    label_presence_mismatches = 0
    box_count_mismatches = 0

    invalid_voc_boxes = 0
    invalid_yolo_boxes = 0

    wrong_voc_names = 0
    wrong_yolo_classes = 0

    for record_index, row in enumerate(
        records,
        start=1,
    ):

        image_id = normalize_id(
            row["image_id_normalized"]
        )

        label = int(row["label"])

        image_path = Path(
            row["source_image_path"]
        )

        voc_path = VOC_DIR / f"{image_id.upper()}.xml"
        yolo_path = YOLO_DIR / f"{image_id.upper()}.txt"

        errors = []

        if not image_path.is_file():

            errors.append("SOURCE_IMAGE_MISSING")

            issue_rows.append(
                {
                    "image_id": image_id,
                    "issue": "SOURCE_IMAGE_MISSING",
                    "details": str(image_path),
                }
            )

            continue

        # Read dimensions of approved development images only.
        try:

            with Image.open(image_path) as source_image:
                original_width, original_height = source_image.size
                source_image.verify()

        except Exception as exc:

            errors.append("SOURCE_IMAGE_DECODE_ERROR")

            issue_rows.append(
                {
                    "image_id": image_id,
                    "issue": "SOURCE_IMAGE_DECODE_ERROR",
                    "details": str(exc),
                }
            )

            continue

        voc = parse_voc(voc_path)
        yolo = parse_yolo(yolo_path)

        if voc["parse_status"] == "MISSING":
            missing_voc += 1

        elif voc["parse_status"] == "FAIL":
            voc_parse_failures += 1

        if yolo["parse_status"] == "MISSING":
            missing_yolo += 1

        elif yolo["parse_status"] == "FAIL":
            yolo_parse_failures += 1

        if voc["parse_status"] != "PASS":
            errors.extend(voc["errors"])

        if yolo["parse_status"] not in {"PASS"}:
            errors.extend(yolo["errors"])

        voc_count = len(voc["boxes"])
        yolo_count = len(yolo["boxes"])

        total_voc_objects += voc_count
        total_yolo_objects += yolo_count

        # ----------------------------------------------------
        # IMAGE DIMENSION CONSISTENCY
        # ----------------------------------------------------

        xml_width = voc["image_width"]
        xml_height = voc["image_height"]

        dimensions_match = (
            xml_width == original_width
            and xml_height == original_height
        ) if (
            xml_width is not None
            and xml_height is not None
        ) else False

        if (
            voc["parse_status"] == "PASS"
            and not dimensions_match
        ):

            image_dimension_mismatches += 1

            errors.append(
                "XML_SOURCE_IMAGE_DIMENSION_MISMATCH"
            )

        # ----------------------------------------------------
        # LABEL VS ANNOTATION PRESENCE
        # ----------------------------------------------------

        voc_has_box = voc_count > 0
        yolo_has_box = yolo_count > 0

        label_presence_ok = (
            (label == 1 and voc_has_box and yolo_has_box)
            or (
                label == 0
                and not voc_has_box
                and not yolo_has_box
            )
        )

        if (
            voc["parse_status"] == "PASS"
            and yolo["parse_status"] == "PASS"
            and not label_presence_ok
        ):

            label_presence_mismatches += 1

            errors.append(
                "IMAGE_LABEL_ANNOTATION_PRESENCE_MISMATCH"
            )

        # ----------------------------------------------------
        # BOX COUNTS
        # ----------------------------------------------------

        if (
            voc["parse_status"] == "PASS"
            and yolo["parse_status"] == "PASS"
            and voc_count != yolo_count
        ):

            box_count_mismatches += 1

            errors.append(
                "VOC_YOLO_OBJECT_COUNT_MISMATCH"
            )

        # ----------------------------------------------------
        # VOC CLASS NAMES
        # ----------------------------------------------------

        image_voc_names_valid = True

        for name in voc["object_names"]:

            if name != "fractured":

                image_voc_names_valid = False
                wrong_voc_names += 1

                errors.append(
                    f"UNEXPECTED_VOC_OBJECT_NAME:{name}"
                )

        # ----------------------------------------------------
        # YOLO CLASS IDS
        # ----------------------------------------------------

        image_yolo_classes_valid = True

        for class_id in yolo["class_ids"]:

            if class_id != 0:

                image_yolo_classes_valid = False
                wrong_yolo_classes += 1

                errors.append(
                    f"UNEXPECTED_YOLO_CLASS_ID:{class_id}"
                )

        # ----------------------------------------------------
        # VOC COORDINATE VALIDATION
        # ----------------------------------------------------

        image_voc_valid = True

        if voc["parse_status"] == "PASS":

            for box_index, box in enumerate(
                voc["boxes"],
                start=1,
            ):

                valid, box_errors = validate_voc_box(
                    box,
                    original_width,
                    original_height,
                )

                if not valid:

                    invalid_voc_boxes += 1
                    image_voc_valid = False

                    for error in box_errors:
                        errors.append(error)

        # ----------------------------------------------------
        # YOLO COORDINATE VALIDATION
        # ----------------------------------------------------

        image_yolo_valid = True

        if yolo["parse_status"] == "PASS":

            for box_index, box in enumerate(
                yolo["boxes"],
                start=1,
            ):

                valid, box_errors = validate_yolo_box(
                    box
                )

                if not valid:

                    invalid_yolo_boxes += 1
                    image_yolo_valid = False

                    for error in box_errors:
                        errors.append(error)

        # ----------------------------------------------------
        # VOC VS YOLO GEOMETRY
        # ----------------------------------------------------

        matched_pairs = min(
            voc_count,
            yolo_count,
        )

        if (
            voc["parse_status"] == "PASS"
            and yolo["parse_status"] == "PASS"
            and voc_count == yolo_count
            and dimensions_match
        ):

            for box_index in range(matched_pairs):

                voc_box = voc["boxes"][box_index]
                yolo_box = yolo["boxes"][box_index]

                yolo_xyxy = yolo_to_xyxy(
                    yolo_box,
                    original_width,
                    original_height,
                )

                voc_1based = voc_to_xyxy(
                    voc_box,
                    "pascal_1_based_inclusive",
                )

                voc_zero = voc_to_xyxy(
                    voc_box,
                    "zero_based",
                )

                iou_1based = calculate_iou(
                    voc_1based,
                    yolo_xyxy,
                )

                iou_zero = calculate_iou(
                    voc_zero,
                    yolo_xyxy,
                )

                coordinate_ious_1based.append(
                    iou_1based
                )

                coordinate_ious_zero_based.append(
                    iou_zero
                )

                box_rows.append(
                    {
                        "image_id": image_id,
                        "split": row["split"],
                        "label": label,
                        "box_index": box_index + 1,
                        "image_width": original_width,
                        "image_height": original_height,

                        "voc_xmin": voc_box[0],
                        "voc_ymin": voc_box[1],
                        "voc_xmax": voc_box[2],
                        "voc_ymax": voc_box[3],

                        "yolo_center_x": yolo_box[0],
                        "yolo_center_y": yolo_box[1],
                        "yolo_width": yolo_box[2],
                        "yolo_height": yolo_box[3],

                        "iou_voc_1based_inclusive": iou_1based,
                        "iou_voc_zero_based": iou_zero,
                    }
                )

        # ----------------------------------------------------
        # RECORD ISSUES
        # ----------------------------------------------------

        for error in sorted(set(errors)):

            issue_rows.append(
                {
                    "image_id": image_id,
                    "issue": error,
                    "details": "",
                }
            )

        # ----------------------------------------------------
        # PER-IMAGE RESULT
        # ----------------------------------------------------

        image_rows.append(
            {
                "image_id": image_id,
                "split": row["split"],
                "label": label,

                "original_width": original_width,
                "original_height": original_height,

                "voc_file_found": voc["parse_status"] != "MISSING",
                "voc_parse_status": voc["parse_status"],
                "voc_xml_width": xml_width,
                "voc_xml_height": xml_height,
                "voc_dimensions_match": dimensions_match,
                "voc_object_count": voc_count,
                "voc_object_names": ";".join(
                    voc["object_names"]
                ),
                "voc_segmented": voc["segmented"],
                "voc_valid_coordinates": image_voc_valid,
                "voc_valid_names": image_voc_names_valid,

                "yolo_file_found": yolo["parse_status"] != "MISSING",
                "yolo_parse_status": yolo["parse_status"],
                "yolo_empty_file": yolo["empty_file"],
                "yolo_object_count": yolo_count,
                "yolo_class_ids": ";".join(
                    str(value)
                    for value in yolo["class_ids"]
                ),
                "yolo_valid_coordinates": image_yolo_valid,
                "yolo_valid_classes": image_yolo_classes_valid,

                "box_counts_match": voc_count == yolo_count,
                "label_annotation_presence_match": label_presence_ok,
                "box_pairs_compared": matched_pairs
                if voc_count == yolo_count
                else 0,

                "issue_count": len(set(errors)),
                "issues": ";".join(sorted(set(errors))),
            }
        )

        if record_index % 500 == 0:
            print(
                f"Processed {record_index}/{len(records)} "
                "development images."
            )

    # ========================================================
    # AGGREGATE RESULTS
    # ========================================================

    ious_1based = np.asarray(
        coordinate_ious_1based,
        dtype=np.float64,
    )

    ious_zero = np.asarray(
        coordinate_ious_zero_based,
        dtype=np.float64,
    )

    def iou_statistics(
        values: np.ndarray,
    ) -> dict[str, Any]:

        if len(values) == 0:
            return {
                "box_pairs": 0,
                "mean": None,
                "median": None,
                "minimum": None,
                "maximum": None,
                "at_least_0_95": 0,
                "fraction_at_least_0_95": None,
            }

        return {
            "box_pairs": int(len(values)),
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "minimum": float(np.min(values)),
            "maximum": float(np.max(values)),
            "at_least_0_95": int(
                np.sum(values >= 0.95)
            ),
            "fraction_at_least_0_95": float(
                np.mean(values >= 0.95)
            ),
        }

    voc_object_images = sum(
        row["voc_object_count"] > 0
        for row in image_rows
    )

    yolo_nonempty_images = sum(
        row["yolo_object_count"] > 0
        for row in image_rows
    )

    summary = {
        "status": "COMPLETED",
        "audit_name": "annotation_localization_v1",
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "scope": {
            "training_images": len(train_rows),
            "validation_images": len(valid_rows),
            "development_images": len(records),
            "test_annotation_contents_accessed": False,
            "original_dataset_modified": False,
        },

        "image_level_labels": {
            "negative": int(label_counts.get(0, 0)),
            "positive": int(label_counts.get(1, 0)),
        },

        "voc": {
            "files_expected": len(records),
            "files_missing": missing_voc,
            "parse_failures": voc_parse_failures,
            "images_with_objects": int(voc_object_images),
            "total_objects": int(total_voc_objects),
            "wrong_object_names": wrong_voc_names,
            "dimension_mismatches": image_dimension_mismatches,
            "invalid_boxes": invalid_voc_boxes,
        },

        "yolo": {
            "files_expected": len(records),
            "files_missing": missing_yolo,
            "parse_failures": yolo_parse_failures,
            "empty_files": int(
                sum(row["yolo_empty_file"] for row in image_rows)
            ),
            "nonempty_images": int(yolo_nonempty_images),
            "total_objects": int(total_yolo_objects),
            "wrong_class_ids": wrong_yolo_classes,
            "invalid_boxes": invalid_yolo_boxes,
        },

        "cross_format_checks": {
            "label_annotation_presence_mismatches": (
                label_presence_mismatches
            ),
            "voc_yolo_box_count_mismatch_images": (
                box_count_mismatches
            ),
            "voc_yolo_box_pairs_compared": int(
                len(box_rows)
            ),
            "box_order_assumption": (
                "Boxes are compared by annotation order. "
                "This is appropriate for checking conversion order, "
                "but is not an independent annotation validation."
            ),
            "iou_using_pascal_1based_inclusive": (
                iou_statistics(ious_1based)
            ),
            "iou_using_zero_based": (
                iou_statistics(ious_zero)
            ),
        },

        "interpretation_limits": [
            "VOC and YOLO annotations are converted representations "
            "of the same primary annotation source.",
            "High agreement indicates conversion consistency, not "
            "independent radiologist agreement.",
            "IoU comparisons are based on corresponding box order.",
            "The coordinate convention must be interpreted using "
            "the observed IoU distributions.",
            "This audit does not inspect or use test annotation geometry.",
        ],
    }

    # ========================================================
    # WRITE AUDIT OUTPUTS
    # ========================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    write_csv(
        OUTPUT_DIR / "per_image_localization_audit.csv",
        image_rows,
    )

    if box_rows:
        write_csv(
            OUTPUT_DIR / "per_box_geometry_comparison.csv",
            box_rows,
        )

    if issue_rows:
        write_csv(
            OUTPUT_DIR / "annotation_issues.csv",
            issue_rows,
        )

    write_json(
        OUTPUT_DIR / "annotation_localization_summary.json",
        summary,
    )

    # ========================================================
    # CONSOLE REPORT
    # ========================================================

    print("\n" + "=" * 76)
    print("ANNOTATION LOCALIZATION AUDIT COMPLETED")
    print("=" * 76)

    print("\nDevelopment images:", len(records))
    print("Positive labels:", label_counts.get(1, 0))
    print("Negative labels:", label_counts.get(0, 0))

    print("\nPASCAL VOC:")
    print("Missing:", missing_voc)
    print("Parse failures:", voc_parse_failures)
    print("Images with objects:", voc_object_images)
    print("Total boxes:", total_voc_objects)
    print("Dimension mismatches:", image_dimension_mismatches)
    print("Invalid boxes:", invalid_voc_boxes)
    print("Unexpected object names:", wrong_voc_names)

    print("\nYOLO:")
    print("Missing:", missing_yolo)
    print("Parse failures:", yolo_parse_failures)
    print("Images with objects:", yolo_nonempty_images)
    print("Total boxes:", total_yolo_objects)
    print("Invalid boxes:", invalid_yolo_boxes)
    print("Unexpected class IDs:", wrong_yolo_classes)

    print("\nCross-format checks:")
    print(
        "Label/presence mismatches:",
        label_presence_mismatches,
    )
    print(
        "VOC/YOLO box-count mismatch images:",
        box_count_mismatches,
    )
    print(
        "Box pairs compared:",
        len(box_rows),
    )

    print("\nIoU — Pascal VOC 1-based inclusive:")
    print(
        json.dumps(
            iou_statistics(ious_1based),
            indent=2,
        )
    )

    print("\nIoU — zero-based:")
    print(
        json.dumps(
            iou_statistics(ious_zero),
            indent=2,
        )
    )

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nTest annotations inspected: NO")
    print("Original dataset modified: NO")
    print("Training performed: NO")


if __name__ == "__main__":
    main()
