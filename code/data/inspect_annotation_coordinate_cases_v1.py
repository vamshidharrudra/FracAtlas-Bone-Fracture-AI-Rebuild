
from __future__ import annotations

import csv
import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageOps


# ============================================================
# PATHS
# ============================================================

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_ROOT.parent

sys.path.insert(0, str(CODE_ROOT))

from config.settings import DATASET_ROOT


AUDIT_DIR = (
    PROJECT_ROOT
    / "data"
    / "audit"
    / "annotation_localization_v1"
)

IMAGE_AUDIT = AUDIT_DIR / "per_image_localization_audit.csv"
BOX_AUDIT = AUDIT_DIR / "per_box_geometry_comparison.csv"

TRAIN_CSV = (
    PROJECT_ROOT
    / "data"
    / "manifests"
    / "split_v1_train.csv"
)

VALID_CSV = (
    PROJECT_ROOT
    / "data"
    / "manifests"
    / "split_v1_valid.csv"
)

VOC_DIR = DATASET_ROOT / "Annotations" / "PASCAL VOC"
YOLO_DIR = DATASET_ROOT / "Annotations" / "YOLO"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "audit"
    / "annotation_localization_followup_v1"
)

LOW_IOU_LIMIT = 0.90


# ============================================================
# UTILITIES
# ============================================================

def normalize_id(value: str) -> str:
    return Path(str(value).strip()).stem.casefold()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError(f"Empty CSV: {path}")

    return rows


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")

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


def write_json(
    path: Path,
    data: dict[str, Any],
) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(
            data,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )


# ============================================================
# LOAD DEVELOPMENT IMAGE PATHS
# ============================================================

def load_development_records() -> dict[str, dict[str, Any]]:

    records = {}

    for path, expected_split in [
        (TRAIN_CSV, "train"),
        (VALID_CSV, "valid"),
    ]:

        rows = read_csv(path)

        for row in rows:

            image_id = normalize_id(
                row["image_id_normalized"]
            )

            if image_id in records:
                raise ValueError(
                    f"Duplicate development ID: {image_id}"
                )

            if row["split"].strip() != expected_split:
                raise ValueError(
                    f"Split mismatch for {image_id}"
                )

            records[image_id] = row

    return records


# ============================================================
# READ IMAGE ORIENTATION
# ============================================================

def inspect_image(
    image_path: Path,
) -> dict[str, Any]:

    with Image.open(image_path) as image:

        raw_width, raw_height = image.size

        exif = image.getexif()

        # EXIF tag 274 = Orientation.
        orientation = exif.get(274)

        oriented_image = ImageOps.exif_transpose(image)

        oriented_width, oriented_height = (
            oriented_image.size
        )

        return {
            "raw_width": raw_width,
            "raw_height": raw_height,
            "exif_orientation": (
                int(orientation)
                if orientation is not None
                else None
            ),
            "exif_oriented_width": oriented_width,
            "exif_oriented_height": oriented_height,
        }


# ============================================================
# READ VOC AND YOLO ANNOTATIONS
# ============================================================

def read_voc_boxes(
    image_id: str,
) -> dict[str, Any]:

    xml_path = VOC_DIR / f"{image_id.upper()}.xml"

    if not xml_path.is_file():
        raise FileNotFoundError(xml_path)

    root = ET.parse(xml_path).getroot()

    width = int(root.findtext("size/width"))
    height = int(root.findtext("size/height"))

    boxes = []

    for obj in root.findall("object"):

        bbox = obj.find("bndbox")

        if bbox is None:
            raise ValueError(
                f"Missing bounding box in {image_id}"
            )

        boxes.append(
            (
                float(bbox.findtext("xmin")),
                float(bbox.findtext("ymin")),
                float(bbox.findtext("xmax")),
                float(bbox.findtext("ymax")),
            )
        )

    return {
        "width": width,
        "height": height,
        "boxes": boxes,
    }


def read_yolo_boxes(
    image_id: str,
) -> list[tuple[int, float, float, float, float]]:

    txt_path = YOLO_DIR / f"{image_id.upper()}.txt"

    if not txt_path.is_file():
        raise FileNotFoundError(txt_path)

    content = txt_path.read_text(
        encoding="utf-8-sig"
    )

    boxes = []

    for line_number, line in enumerate(
        content.splitlines(),
        start=1,
    ):

        line = line.strip()

        if not line:
            continue

        parts = line.split()

        if len(parts) != 5:
            raise ValueError(
                f"Invalid YOLO line in {image_id}, "
                f"line {line_number}"
            )

        class_id = int(float(parts[0]))

        values = [
            float(value)
            for value in parts[1:]
        ]

        if not np.isfinite(values).all():
            raise ValueError(
                f"Invalid YOLO coordinates in {image_id}"
            )

        boxes.append(
            (
                class_id,
                values[0],
                values[1],
                values[2],
                values[3],
            )
        )

    return boxes


# ============================================================
# GEOMETRY
# ============================================================

def yolo_to_xyxy(
    box: tuple[int, float, float, float, float],
    width: int,
    height: int,
) -> tuple[float, float, float, float]:

    _, center_x, center_y, box_width, box_height = box

    center_x *= width
    center_y *= height

    box_width *= width
    box_height *= height

    return (
        center_x - box_width / 2,
        center_y - box_height / 2,
        center_x + box_width / 2,
        center_y + box_height / 2,
    )


def iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = (
        max(0.0, ix2 - ix1)
        * max(0.0, iy2 - iy1)
    )

    area_a = (
        max(0.0, ax2 - ax1)
        * max(0.0, ay2 - ay1)
    )

    area_b = (
        max(0.0, bx2 - bx1)
        * max(0.0, by2 - by1)
    )

    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return float(intersection / union)


def voc_zero_based(
    box: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    # Same zero-based interpretation used by the preceding audit.
    return box


# ============================================================
# BEST ONE-TO-ONE BOX MATCHING
# ============================================================

def best_assignment(
    matrix: np.ndarray,
) -> tuple[tuple[int, ...], float]:

    rows, columns = matrix.shape

    if rows != columns:
        raise ValueError(
            "VOC and YOLO box counts differ."
        )

    best_permutation = None
    best_total = -1.0

    for permutation in itertools.permutations(
        range(columns)
    ):

        total = sum(
            float(matrix[index, permutation[index]])
            for index in range(rows)
        )

        if total > best_total:
            best_total = total
            best_permutation = permutation

    return best_permutation, best_total / rows


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print("=" * 76)
    print("ANNOTATION ORIENTATION AND LOW-IOU INVESTIGATION")
    print("=" * 76)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            "Investigation output already exists. "
            f"Nothing will be overwritten: {OUTPUT_DIR}"
        )

    image_audit = read_csv(IMAGE_AUDIT)
    box_audit = read_csv(BOX_AUDIT)

    dev_records = load_development_records()

    # --------------------------------------------------------
    # 19 IMAGE-DIMENSION MISMATCHES
    # --------------------------------------------------------

    mismatch_rows = [
        row
        for row in image_audit
        if row["voc_dimensions_match"].casefold() == "false"
    ]

    print("\nDimension mismatches:", len(mismatch_rows))

    dimension_rows = []

    for row in mismatch_rows:

        image_id = normalize_id(row["image_id"])

        source_row = dev_records.get(image_id)

        if source_row is None:
            raise ValueError(
                f"Image not in development split: {image_id}"
            )

        image_path = Path(
            source_row["source_image_path"]
        )

        image_info = inspect_image(image_path)

        voc = read_voc_boxes(image_id)
        yolo = read_yolo_boxes(image_id)

        xml_matches_raw = (
            voc["width"] == image_info["raw_width"]
            and voc["height"] == image_info["raw_height"]
        )

        xml_matches_exif = (
            voc["width"] == image_info["exif_oriented_width"]
            and voc["height"] == image_info["exif_oriented_height"]
        )

        dimension_rows.append(
            {
                "image_id": image_id,
                "split": row["split"],
                "label": int(row["label"]),

                "raw_width": image_info["raw_width"],
                "raw_height": image_info["raw_height"],

                "exif_orientation": image_info["exif_orientation"],

                "exif_oriented_width": (
                    image_info["exif_oriented_width"]
                ),

                "exif_oriented_height": (
                    image_info["exif_oriented_height"]
                ),

                "voc_xml_width": voc["width"],
                "voc_xml_height": voc["height"],

                "xml_matches_raw_dimensions": xml_matches_raw,
                "xml_matches_exif_oriented_dimensions": (
                    xml_matches_exif
                ),

                "voc_box_count": len(voc["boxes"]),
                "yolo_box_count": len(yolo),

                "voc_boxes": json.dumps(voc["boxes"]),
                "yolo_boxes": json.dumps(yolo),

                "image_path": str(image_path),
            }
        )

        print(
            f"{image_id} | label={row['label']} "
            f"| raw={image_info['raw_width']}x"
            f"{image_info['raw_height']} "
            f"| EXIF={image_info['exif_orientation']} "
            f"| oriented={image_info['exif_oriented_width']}x"
            f"{image_info['exif_oriented_height']} "
            f"| XML={voc['width']}x{voc['height']} "
            f"| VOC boxes={len(voc['boxes'])} "
            f"| YOLO boxes={len(yolo)}"
        )

    # --------------------------------------------------------
    # SPECIAL CASE: img0002628
    # --------------------------------------------------------

    special_id = "img0002628"

    if special_id not in dev_records:
        raise ValueError(
            "Expected special image is not in development cohort."
        )

    special_record = dev_records[special_id]

    special_image_info = inspect_image(
        Path(special_record["source_image_path"])
    )

    special_voc = read_voc_boxes(special_id)
    special_yolo = read_yolo_boxes(special_id)

    special_voc_box = special_voc["boxes"][0]

    # Compare against YOLO coordinates scaled using the raw dimensions.
    yolo_raw = yolo_to_xyxy(
        special_yolo[0],
        special_image_info["raw_width"],
        special_image_info["raw_height"],
    )

    # Compare against YOLO coordinates scaled using XML dimensions.
    yolo_xml = yolo_to_xyxy(
        special_yolo[0],
        special_voc["width"],
        special_voc["height"],
    )

    # VOC coordinate rectangle under zero-based interpretation.
    special_voc_zero = voc_zero_based(
        special_voc_box
    )

    special_iou_raw = iou(
        special_voc_zero,
        yolo_raw,
    )

    special_iou_xml = iou(
        special_voc_zero,
        yolo_xml,
    )

    special_case = {
        "image_id": special_id,
        "raw_dimensions": [
            special_image_info["raw_width"],
            special_image_info["raw_height"],
        ],
        "exif_orientation": special_image_info["exif_orientation"],
        "exif_oriented_dimensions": [
            special_image_info["exif_oriented_width"],
            special_image_info["exif_oriented_height"],
        ],
        "voc_xml_dimensions": [
            special_voc["width"],
            special_voc["height"],
        ],
        "voc_box": list(special_voc_box),
        "yolo_box": list(special_yolo[0]),
        "yolo_scaled_to_raw_dimensions": list(yolo_raw),
        "yolo_scaled_to_xml_dimensions": list(yolo_xml),
        "iou_using_raw_dimensions": special_iou_raw,
        "iou_using_xml_dimensions": special_iou_xml,
    }

    print("\n========== SPECIAL CASE: IMG0002628 ==========")

    print(json.dumps(
        special_case,
        indent=2,
    ))

    # --------------------------------------------------------
    # EIGHT LOWEST ZERO-BASED IOU BOX ROWS
    # --------------------------------------------------------

    low_rows = sorted(
        [
            row
            for row in box_audit
            if float(row["iou_voc_zero_based"]) < LOW_IOU_LIMIT
        ],
        key=lambda row: float(
            row["iou_voc_zero_based"]
        ),
    )

    print("\n========== LOW-IOU BOXES ==========")
    print("Rows below threshold:", len(low_rows))

    low_ids = sorted(
        {
            normalize_id(row["image_id"])
            for row in low_rows
        }
    )

    low_detail_rows = []

    assignment_rows = []

    for image_id in low_ids:

        source_row = dev_records.get(image_id)

        if source_row is None:
            raise ValueError(
                f"Low-IoU image not in development split: {image_id}"
            )

        image_info = inspect_image(
            Path(source_row["source_image_path"])
        )

        voc = read_voc_boxes(image_id)
        yolo = read_yolo_boxes(image_id)

        if len(voc["boxes"]) != len(yolo):
            raise ValueError(
                f"Box count mismatch during follow-up: {image_id}"
            )

        width = image_info["raw_width"]
        height = image_info["raw_height"]

        voc_boxes = [
            voc_zero_based(box)
            for box in voc["boxes"]
        ]

        yolo_boxes = [
            yolo_to_xyxy(box, width, height)
            for box in yolo
        ]

        matrix = np.zeros(
            (len(voc_boxes), len(yolo_boxes)),
            dtype=np.float64,
        )

        for i, voc_box in enumerate(voc_boxes):
            for j, yolo_box in enumerate(yolo_boxes):
                matrix[i, j] = iou(
                    voc_box,
                    yolo_box,
                )

        permutation, best_mean = best_assignment(
            matrix
        )

        ordered_mean = float(
            np.mean(np.diag(matrix))
        )

        assignment_rows.append(
            {
                "image_id": image_id,
                "voc_box_count": len(voc_boxes),
                "yolo_box_count": len(yolo_boxes),
                "ordered_mean_iou": ordered_mean,
                "best_assignment_mean_iou": best_mean,
                "best_assignment_yolo_indices": ";".join(
                    str(index + 1)
                    for index in permutation
                ),
                "box_order_changes_improve_mean_iou": (
                    best_mean > ordered_mean + 1e-9
                ),
            }
        )

        for box_index, voc_box in enumerate(voc_boxes):

            best_yolo_index = permutation[box_index]

            low_detail_rows.append(
                {
                    "image_id": image_id,
                    "split": source_row["split"],
                    "label": int(source_row["label"]),
                    "image_width": width,
                    "image_height": height,

                    "voc_box_index": box_index + 1,

                    "voc_xmin": voc_box[0],
                    "voc_ymin": voc_box[1],
                    "voc_xmax": voc_box[2],
                    "voc_ymax": voc_box[3],

                    "ordered_yolo_box_index": box_index + 1,
                    "ordered_iou": float(
                        matrix[box_index, box_index]
                    ),

                    "best_yolo_box_index": best_yolo_index + 1,
                    "best_match_iou": float(
                        matrix[box_index, best_yolo_index]
                    ),

                    "best_assignment_mean_iou": best_mean,
                    "ordered_mean_iou": ordered_mean,
                }
            )

        print(
            f"{image_id}: ordered mean IoU={ordered_mean:.6f}, "
            f"best assignment mean IoU={best_mean:.6f}, "
            f"permutation={tuple(i + 1 for i in permutation)}"
        )

    # --------------------------------------------------------
    # OUTPUT
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    write_csv(
        OUTPUT_DIR / "dimension_orientation_investigation.csv",
        dimension_rows,
    )

    if low_detail_rows:
        write_csv(
            OUTPUT_DIR / "low_iou_box_details.csv",
            low_detail_rows,
        )

    if assignment_rows:
        write_csv(
            OUTPUT_DIR / "low_iou_assignment_analysis.csv",
            assignment_rows,
        )

    summary = {
        "status": "COMPLETED",
        "audit_name": "annotation_localization_followup_v1",
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "scope": {
            "training_and_validation_only": True,
            "test_annotation_contents_accessed": False,
            "original_dataset_modified": False,
        },

        "dimension_mismatch_count": len(dimension_rows),

        "exif_orientation_distribution": dict(
            __import__("collections").Counter(
                str(row["exif_orientation"])
                for row in dimension_rows
            )
        ),

        "xml_dimension_matches_exif_oriented_count": sum(
            row["xml_matches_exif_oriented_dimensions"]
            for row in dimension_rows
        ),

        "xml_dimension_matches_raw_count": sum(
            row["xml_matches_raw_dimensions"]
            for row in dimension_rows
        ),

        "img0002628": special_case,

        "low_iou": {
            "cutoff": LOW_IOU_LIMIT,
            "low_iou_row_count": len(low_rows),
            "unique_image_count": len(low_ids),
            "box_order_assignment_results": assignment_rows,
        },

        "interpretation_limit": (
            "EXIF orientation and coordinate experiments are "
            "observational checks. They do not authorize changing "
            "the source annotations or training preprocessing."
        ),
    }

    write_json(
        OUTPUT_DIR / "coordinate_followup_summary.json",
        summary,
    )

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 76)
    print("COORDINATE FOLLOW-UP INVESTIGATION COMPLETED")
    print("=" * 76)

    print("Dimension mismatch cases:", len(dimension_rows))

    print(
        "XML matches EXIF-oriented dimensions:",
        summary["xml_dimension_matches_exif_oriented_count"],
    )

    print(
        "XML matches raw dimensions:",
        summary["xml_dimension_matches_raw_count"],
    )

    print("Low-IoU rows:", len(low_rows))
    print("Unique low-IoU images:", len(low_ids))

    print("\nSpecial image IoU:")
    print(
        "Using raw image dimensions:",
        f"{special_iou_raw:.6f}",
    )
    print(
        "Using XML dimensions:",
        f"{special_iou_xml:.6f}",
    )

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nTest annotation contents accessed: NO")
    print("Original dataset modified: NO")


if __name__ == "__main__":
    main()
