
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_ROOT.parent

sys.path.insert(0, str(CODE_ROOT))

from config.settings import DATASET_ROOT


ANNOTATION_ROOT = DATASET_ROOT / "Annotations"

COCO_FILE = (
    ANNOTATION_ROOT
    / "COCO JSON"
    / "COCO_fracture_masks.json"
)

VGG_FILE = (
    ANNOTATION_ROOT
    / "VGG JSON"
    / "VGG_fracture_masks.json"
)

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

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "audit"
    / "coco_vgg_geometry_v1"
)

EXPECTED_TRAIN = 2730
EXPECTED_VALID = 586
EXPECTED_DEVELOPMENT = 3316
EXPECTED_POSITIVE_IMAGES = 581
EXPECTED_POLYGONS = 748

COORDINATE_TOLERANCE = 1e-5
BOUNDARY_TOLERANCE = 1e-4


# ============================================================
# FILE UTILITIES
# ============================================================

def normalize_id(value: str) -> str:
    return Path(str(value).strip()).stem.casefold()


def load_json(path: Path) -> Any:

    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as handle:
        return json.load(handle)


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
            raise ValueError("Blank image ID.")

        if image_id in seen:
            raise ValueError(
                f"Duplicate image ID: {image_id}"
            )

        seen.add(image_id)

        if row["split"].strip() != expected_split:
            raise ValueError(
                f"Split mismatch for {image_id}."
            )

        label = int(row["label"])

        if label not in (0, 1):
            raise ValueError(
                f"Invalid label for {image_id}."
            )

        image_path = Path(
            row["source_image_path"]
        )

        if not image_path.is_absolute():
            raise ValueError(
                f"Expected absolute source path: {image_path}"
            )

    return rows


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:

    if not rows:
        raise ValueError(
            f"Refusing to create empty report: {path}"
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


# ============================================================
# DEVELOPMENT COHORT
# ============================================================

def load_development_records() -> dict[str, dict[str, Any]]:

    train_rows = load_split(
        TRAIN_CSV,
        "train",
    )

    valid_rows = load_split(
        VALID_CSV,
        "valid",
    )

    if len(train_rows) != EXPECTED_TRAIN:
        raise ValueError(
            f"Expected {EXPECTED_TRAIN} train records, "
            f"found {len(train_rows)}."
        )

    if len(valid_rows) != EXPECTED_VALID:
        raise ValueError(
            f"Expected {EXPECTED_VALID} validation records, "
            f"found {len(valid_rows)}."
        )

    records = {}

    for row in train_rows + valid_rows:

        image_id = normalize_id(
            row["image_id_normalized"]
        )

        if image_id in records:
            raise ValueError(
                f"Duplicate development ID: {image_id}"
            )

        records[image_id] = row

    if len(records) != EXPECTED_DEVELOPMENT:
        raise ValueError(
            f"Expected {EXPECTED_DEVELOPMENT} development IDs, "
            f"found {len(records)}."
        )

    return records


# ============================================================
# POLYGON VALIDATION
# ============================================================

def clean_polygon(
    polygon: Any,
) -> tuple[np.ndarray | None, list[str]]:

    errors = []

    if not isinstance(polygon, list):
        return None, ["POLYGON_NOT_A_LIST"]

    if len(polygon) < 6:
        return None, ["POLYGON_TOO_FEW_COORDINATES"]

    if len(polygon) % 2 != 0:
        return None, ["ODD_POLYGON_COORDINATE_COUNT"]

    try:
        coordinates = np.asarray(
            polygon,
            dtype=np.float64,
        )
    except (TypeError, ValueError):
        return None, ["POLYGON_COORDINATE_CONVERSION_FAILED"]

    if not np.isfinite(coordinates).all():
        return None, ["POLYGON_NONFINITE_COORDINATES"]

    points = coordinates.reshape(-1, 2)

    # Remove a duplicated closing vertex if present.
    if (
        len(points) >= 2
        and np.allclose(
            points[0],
            points[-1],
            rtol=0,
            atol=COORDINATE_TOLERANCE,
        )
    ):
        points = points[:-1]

    if len(points) < 3:
        return None, ["POLYGON_TOO_FEW_UNIQUE_VERTICES"]

    unique_points = np.unique(
        np.round(points, decimals=8),
        axis=0,
    )

    if len(unique_points) < 3:
        return None, ["POLYGON_HAS_FEWER_THAN_THREE_UNIQUE_POINTS"]

    return points, errors


def polygon_area(
    points: np.ndarray,
) -> float:

    x = points[:, 0]
    y = points[:, 1]

    return float(
        0.5
        * abs(
            np.dot(x, np.roll(y, -1))
            - np.dot(y, np.roll(x, -1))
        )
    )


def polygon_bounds(
    points: np.ndarray,
) -> tuple[float, float, float, float]:

    return (
        float(np.min(points[:, 0])),
        float(np.min(points[:, 1])),
        float(np.max(points[:, 0])),
        float(np.max(points[:, 1])),
    )


def validate_polygon_bounds(
    points: np.ndarray,
    width: int,
    height: int,
) -> list[str]:

    errors = []

    tolerance = BOUNDARY_TOLERANCE

    if np.any(points[:, 0] < -tolerance):
        errors.append("POLYGON_X_BELOW_ZERO")

    if np.any(points[:, 1] < -tolerance):
        errors.append("POLYGON_Y_BELOW_ZERO")

    if np.any(points[:, 0] > width + tolerance):
        errors.append("POLYGON_X_EXCEEDS_IMAGE_WIDTH")

    if np.any(points[:, 1] > height + tolerance):
        errors.append("POLYGON_Y_EXCEEDS_IMAGE_HEIGHT")

    if polygon_area(points) <= 0:
        errors.append("POLYGON_ZERO_AREA")

    return errors


# ============================================================
# POLYGON VERTEX CORRESPONDENCE
# ============================================================

def compare_polygons(
    coco_points: np.ndarray,
    vgg_points: np.ndarray,
) -> dict[str, Any]:

    if len(coco_points) != len(vgg_points):
        return {
            "vertex_count_match": False,
            "ordered_match": False,
            "cyclic_or_reversed_match": False,
            "minimum_max_coordinate_error": None,
            "minimum_mean_coordinate_error": None,
            "status": "VERTEX_COUNT_MISMATCH",
        }

    count = len(coco_points)

    best_max_error = float("inf")
    best_mean_error = float("inf")

    best_orientation = None
    best_shift = None

    candidates = [
        ("same_direction", vgg_points),
        ("reversed", vgg_points[::-1]),
    ]

    for orientation_name, candidate in candidates:

        for shift in range(count):

            shifted = np.roll(
                candidate,
                shift=shift,
                axis=0,
            )

            difference = np.abs(
                coco_points - shifted
            )

            max_error = float(
                np.max(difference)
            )

            mean_error = float(
                np.mean(difference)
            )

            if max_error < best_max_error:

                best_max_error = max_error
                best_mean_error = mean_error

                best_orientation = orientation_name
                best_shift = shift

    ordered_error = float(
        np.max(
            np.abs(
                coco_points - vgg_points
            )
        )
    )

    return {
        "vertex_count_match": True,
        "ordered_match": (
            ordered_error <= COORDINATE_TOLERANCE
        ),
        "cyclic_or_reversed_match": (
            best_max_error <= COORDINATE_TOLERANCE
        ),
        "ordered_max_coordinate_error": ordered_error,
        "minimum_max_coordinate_error": best_max_error,
        "minimum_mean_coordinate_error": best_mean_error,
        "best_orientation": best_orientation,
        "best_cyclic_shift": best_shift,
        "status": (
            "MATCH"
            if best_max_error <= COORDINATE_TOLERANCE
            else "COORDINATES_DIFFER"
        ),
    }


# ============================================================
# COCO AND VGG INDEXING
# ============================================================

def index_coco(
    coco_data: dict[str, Any],
    development_ids: set[str],
) -> tuple[dict[str, dict[str, Any]], dict[Any, list[dict[str, Any]]]]:

    if not isinstance(coco_data, dict):
        raise ValueError("COCO root must be a dictionary.")

    required = {
        "images",
        "annotations",
        "categories",
    }

    missing = required - set(coco_data.keys())

    if missing:
        raise ValueError(
            f"COCO root missing keys: {sorted(missing)}"
        )

    categories = {
        category["id"]: category["name"]
        for category in coco_data["categories"]
    }

    if len(categories) != len(coco_data["categories"]):
        raise ValueError("Duplicate COCO category IDs.")

    development_images = {}

    for image in coco_data["images"]:

        filename = image.get("file_name")

        if not filename:
            continue

        image_id = normalize_id(filename)

        if image_id not in development_ids:
            continue

        coco_image_id = image.get("id")

        if coco_image_id in development_images:
            raise ValueError(
                f"Duplicate COCO image record: {image_id}"
            )

        development_images[coco_image_id] = {
            **image,
            "_normalized_id": image_id,
        }

    annotations_by_image = {}

    for annotation in coco_data["annotations"]:

        coco_image_id = annotation.get("image_id")

        # Only retain annotations linked to approved development IDs.
        if coco_image_id not in development_images:
            continue

        annotations_by_image.setdefault(
            coco_image_id,
            [],
        ).append(annotation)

    return development_images, annotations_by_image


def index_vgg(
    vgg_data: Any,
    development_ids: set[str],
) -> dict[str, dict[str, Any]]:

    if not isinstance(vgg_data, dict):
        raise ValueError("VGG JSON root must be a dictionary.")

    development_records = {}

    for _, record in vgg_data.items():

        if not isinstance(record, dict):
            continue

        filename = record.get("filename")

        if not filename:
            continue

        image_id = normalize_id(filename)

        if image_id not in development_ids:
            continue

        if image_id in development_records:
            raise ValueError(
                f"Duplicate VGG record for {image_id}"
            )

        development_records[image_id] = record

    return development_records


# ============================================================
# IMAGE AND POLYGON DIMENSIONS
# ============================================================

def get_image_dimensions(
    image_path: Path,
) -> dict[str, Any]:

    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    with Image.open(image_path) as image:

        raw_width, raw_height = image.size
        exif_orientation = image.getexif().get(274)

        oriented = ImageOps.exif_transpose(image)

        width, height = oriented.size

    return {
        "raw_width": int(raw_width),
        "raw_height": int(raw_height),
        "exif_orientation": (
            int(exif_orientation)
            if exif_orientation is not None
            else None
        ),
        "oriented_width": int(width),
        "oriented_height": int(height),
    }


def compare_bbox(
    coco_bbox: Any,
    points: np.ndarray,
) -> dict[str, Any]:

    if (
        not isinstance(coco_bbox, list)
        or len(coco_bbox) != 4
    ):
        return {
            "bbox_valid": False,
            "bbox_max_error": None,
            "status": "INVALID_COCO_BBOX",
        }

    values = np.asarray(
        coco_bbox,
        dtype=np.float64,
    )

    if not np.isfinite(values).all():
        return {
            "bbox_valid": False,
            "bbox_max_error": None,
            "status": "NONFINITE_COCO_BBOX",
        }

    x, y, width, height = values

    calculated = polygon_bounds(points)

    calculated_xywh = np.asarray(
        [
            calculated[0],
            calculated[1],
            calculated[2] - calculated[0],
            calculated[3] - calculated[1],
        ],
        dtype=np.float64,
    )

    error = np.abs(
        values - calculated_xywh
    )

    maximum_error = float(np.max(error))

    return {
        "bbox_valid": bool(
            width > 0 and height > 0
        ),
        "bbox_max_error": maximum_error,
        "status": (
            "MATCH"
            if maximum_error <= 1e-3
            else "BBOX_POLYGON_MISMATCH"
        ),
    }


# ============================================================
# MAIN AUDIT
# ============================================================

def main() -> None:

    print("=" * 76)
    print("FRACATLAS COCO/VGG POLYGON GEOMETRY AUDIT V1")
    print("=" * 76)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            "Output directory already exists. "
            f"Nothing will be overwritten:\n{OUTPUT_DIR}"
        )

    # --------------------------------------------------------
    # LOAD APPROVED DEVELOPMENT COHORT
    # --------------------------------------------------------

    development_records = load_development_records()

    development_ids = set(
        development_records.keys()
    )

    label_counts = Counter(
        int(row["label"])
        for row in development_records.values()
    )

    if len(development_ids) != EXPECTED_DEVELOPMENT:
        raise ValueError(
            "Unexpected development cohort size."
        )

    if label_counts[1] != EXPECTED_POSITIVE_IMAGES:
        raise ValueError(
            "Development positive-image count mismatch."
        )

    print("\nDevelopment cohort:")
    print("Images:", len(development_ids))
    print("Training:", EXPECTED_TRAIN)
    print("Validation:", EXPECTED_VALID)
    print("Fractured:", label_counts[1])
    print("Non-fractured:", label_counts[0])

    # --------------------------------------------------------
    # LOAD COCO AND VGG CONTAINERS
    # --------------------------------------------------------

    coco_data = load_json(COCO_FILE)
    vgg_data = load_json(VGG_FILE)

    coco_images, coco_annotations = index_coco(
        coco_data,
        development_ids,
    )

    vgg_records = index_vgg(
        vgg_data,
        development_ids,
    )

    image_lookup = {
        image["_normalized_id"]: image
        for image in coco_images.values()
    }

    if len(image_lookup) != len(coco_images):
        raise ValueError("Duplicate development COCO image IDs.")

    print("\nDevelopment COCO image matches:", len(image_lookup))
    print("Development VGG image matches:", len(vgg_records))

    # --------------------------------------------------------
    # AUDIT STATE
    # --------------------------------------------------------

    image_rows = []
    polygon_rows = []
    issue_rows = []

    total_coco_annotations = 0
    total_coco_polygons = 0
    total_vgg_regions = 0

    polygon_exact_matches = 0
    polygon_geometry_mismatches = 0
    polygon_vertex_count_mismatches = 0
    invalid_coco_polygons = 0
    invalid_vgg_polygons = 0
    category_mismatches = 0
    dimension_mismatches = 0
    area_mismatches = 0
    bbox_mismatches = 0

    vertex_differences = []
    area_relative_errors = []
    bbox_errors = []

    annotation_count_distribution = Counter()
    polygon_vertex_distribution = Counter()

    # --------------------------------------------------------
    # PROCESS DEVELOPMENT IMAGES ONLY
    # --------------------------------------------------------

    for record_index, (image_id, split_row) in enumerate(
        development_records.items(),
        start=1,
    ):

        label = int(split_row["label"])
        split_name = split_row["split"]

        image_path = Path(
            split_row["source_image_path"]
        )

        errors = []

        image_dimensions = get_image_dimensions(
            image_path
        )

        width = image_dimensions["oriented_width"]
        height = image_dimensions["oriented_height"]

        # COCO image matching.
        coco_image = image_lookup.get(image_id)

        if coco_image is None:

            errors.append("COCO_IMAGE_RECORD_MISSING")
            coco_image_annotations = []

        else:

            coco_image_annotations = coco_annotations.get(
                coco_image["id"],
                [],
            )

        # VGG image matching.
        vgg_record = vgg_records.get(image_id)

        if vgg_record is None:

            errors.append("VGG_IMAGE_RECORD_MISSING")
            vgg_regions = []

        else:

            raw_regions = vgg_record.get(
                "regions",
                [],
            )

            if isinstance(raw_regions, dict):
                vgg_regions = list(raw_regions.values())

            elif isinstance(raw_regions, list):
                vgg_regions = raw_regions

            else:
                vgg_regions = []
                errors.append("INVALID_VGG_REGIONS_CONTAINER")

        coco_count = len(coco_image_annotations)
        vgg_count = len(vgg_regions)

        total_coco_annotations += coco_count
        total_vgg_regions += vgg_count

        annotation_count_distribution[coco_count] += 1

        if label == 0 and (coco_count > 0 or vgg_count > 0):
            errors.append("NEGATIVE_IMAGE_HAS_ANNOTATIONS")

        if label == 1 and (coco_count == 0 or vgg_count == 0):
            errors.append("POSITIVE_IMAGE_MISSING_ANNOTATIONS")

        # ----------------------------------------------------
        # IMAGE DIMENSION CONSISTENCY
        # ----------------------------------------------------

        coco_dimensions_match = False

        if coco_image is not None:

            coco_width = int(coco_image.get("width", 0))
            coco_height = int(coco_image.get("height", 0))

            coco_dimensions_match = (
                coco_width == width
                and coco_height == height
            )

            if not coco_dimensions_match:

                dimension_mismatches += 1
                errors.append(
                    "COCO_IMAGE_DIMENSION_MISMATCH"
                )

        else:

            coco_width = None
            coco_height = None

        # ----------------------------------------------------
        # IMAGE-LEVEL REGION COUNT
        # ----------------------------------------------------

        image_polygon_match_count = 0
        image_polygon_mismatch_count = 0
        image_bbox_mismatch_count = 0
        image_area_mismatch_count = 0

        compare_count = min(
            coco_count,
            vgg_count,
        )

        # ----------------------------------------------------
        # PAIR COCO POLYGONS WITH VGG REGIONS
        # ----------------------------------------------------

        for annotation_index in range(compare_count):

            annotation = coco_image_annotations[
                annotation_index
            ]

            vgg_region = vgg_regions[
                annotation_index
            ]

            annotation_id = annotation.get("id")
            category_id = annotation.get("category_id")

            category_name = (
                coco_data_category_name(
                    coco_data,
                    category_id,
                )
            )

            if category_name != "fractured":

                category_mismatches += 1

                errors.append(
                    "UNEXPECTED_COCO_CATEGORY"
                )

            if int(annotation.get("iscrowd", 0)) != 0:

                errors.append(
                    "COCO_CROWD_ANNOTATION"
                )

            # COCO segmentation.
            segmentation = annotation.get(
                "segmentation"
            )

            if not isinstance(segmentation, list):

                errors.append(
                    "COCO_SEGMENTATION_NOT_POLYGON_LIST"
                )

                invalid_coco_polygons += 1

                continue

            # VGG region data.
            shape = vgg_region.get(
                "shape_attributes",
                {},
            )

            attributes = vgg_region.get(
                "region_attributes",
                {},
            )

            if not isinstance(shape, dict):

                errors.append(
                    "VGG_SHAPE_ATTRIBUTES_INVALID"
                )

                invalid_vgg_polygons += 1

                continue

            if shape.get("name") != "polygon":

                errors.append(
                    "VGG_SHAPE_NOT_POLYGON"
                )

            if attributes.get("label") != "fractured":

                errors.append(
                    "VGG_REGION_LABEL_MISMATCH"
                )

            x_points = shape.get("all_points_x")
            y_points = shape.get("all_points_y")

            if (
                not isinstance(x_points, list)
                or not isinstance(y_points, list)
                or len(x_points) != len(y_points)
            ):

                errors.append(
                    "VGG_POLYGON_COORDINATE_LENGTH_MISMATCH"
                )

                invalid_vgg_polygons += 1

                continue

            try:
                vgg_flat = []

                for x, y in zip(x_points, y_points):
                    vgg_flat.extend([x, y])

                vgg_points, vgg_errors = clean_polygon(
                    vgg_flat
                )

            except Exception:
                vgg_points = None
                vgg_errors = [
                    "VGG_POLYGON_CONVERSION_FAILED"
                ]

            if vgg_points is None:

                invalid_vgg_polygons += 1

                for error in vgg_errors:
                    errors.append(error)

                continue

            vgg_bounds_errors = validate_polygon_bounds(
                vgg_points,
                width,
                height,
            )

            for error in vgg_bounds_errors:
                errors.append(f"VGG_{error}")

            # COCO can contain multiple components for one annotation.
            coco_components = []

            for component in segmentation:

                points, polygon_errors = clean_polygon(
                    component
                )

                if points is None:

                    invalid_coco_polygons += 1

                    for error in polygon_errors:
                        errors.append(error)

                    continue

                total_coco_polygons += 1

                coco_bounds_errors = validate_polygon_bounds(
                    points,
                    width,
                    height,
                )

                for error in coco_bounds_errors:
                    errors.append(f"COCO_{error}")

                polygon_vertex_distribution[len(points)] += 1

                coco_components.append(points)

            # Expected standard FracAtlas representation:
            # one COCO component corresponding to one VGG region.
            if len(coco_components) != 1:

                errors.append(
                    "COCO_COMPONENT_COUNT_NOT_ONE"
                )

                polygon_geometry_mismatches += 1

                continue

            coco_points = coco_components[0]

            geometry = compare_polygons(
                coco_points,
                vgg_points,
            )

            if not geometry["vertex_count_match"]:
                polygon_vertex_count_mismatches += 1

            elif geometry["cyclic_or_reversed_match"]:
                polygon_exact_matches += 1

            else:
                polygon_geometry_mismatches += 1

            image_polygon_match_count += int(
                geometry["cyclic_or_reversed_match"]
            )

            image_polygon_mismatch_count += int(
                not geometry["cyclic_or_reversed_match"]
            )

            if geometry.get(
                "minimum_max_coordinate_error"
            ) is not None:

                vertex_differences.append(
                    geometry["minimum_max_coordinate_error"]
                )

            # ------------------------------------------------
            # BBOX CONSISTENCY
            # ------------------------------------------------

            bbox_result = compare_bbox(
                annotation.get("bbox"),
                coco_points,
            )

            if bbox_result["bbox_max_error"] is not None:

                bbox_errors.append(
                    bbox_result["bbox_max_error"]
                )

            if bbox_result["status"] != "MATCH":

                bbox_mismatches += 1
                image_bbox_mismatch_count += 1

                errors.append(
                    "COCO_BBOX_POLYGON_MISMATCH"
                )

            # ------------------------------------------------
            # POLYGON AREA VS COCO AREA
            # ------------------------------------------------

            calculated_area = polygon_area(
                coco_points
            )

            recorded_area = annotation.get("area")

            area_relative_error = None

            try:

                recorded_area = float(recorded_area)

                if not math.isfinite(recorded_area):
                    raise ValueError("Non-finite area.")

                if recorded_area <= 0:
                    raise ValueError("Non-positive area.")

                area_relative_error = (
                    abs(calculated_area - recorded_area)
                    / recorded_area
                )

                area_relative_errors.append(
                    area_relative_error
                )

                if area_relative_error > 0.01:

                    area_mismatches += 1
                    image_area_mismatch_count += 1

                    errors.append(
                        "COCO_AREA_POLYGON_MISMATCH"
                    )

            except Exception:

                area_mismatches += 1
                image_area_mismatch_count += 1

                errors.append(
                    "INVALID_COCO_AREA"
                )

            polygon_bounds_value = polygon_bounds(
                coco_points
            )

            polygon_rows.append(
                {
                    "image_id": image_id,
                    "split": split_name,
                    "true_label": label,
                    "annotation_index": annotation_index + 1,
                    "coco_annotation_id": annotation_id,
                    "category_id": category_id,
                    "category_name": category_name,

                    "coco_component_count": len(
                        segmentation
                    ),

                    "coco_vertex_count": len(coco_points),
                    "vgg_vertex_count": len(vgg_points),

                    "coco_polygon_area": calculated_area,
                    "coco_recorded_area": recorded_area,
                    "area_relative_error": area_relative_error,

                    "coco_bbox_x": (
                        annotation.get("bbox", [None] * 4)[0]
                        if isinstance(annotation.get("bbox"), list)
                        else None
                    ),

                    "coco_bbox_y": (
                        annotation.get("bbox", [None] * 4)[1]
                        if isinstance(annotation.get("bbox"), list)
                        else None
                    ),

                    "coco_bbox_width": (
                        annotation.get("bbox", [None] * 4)[2]
                        if isinstance(annotation.get("bbox"), list)
                        else None
                    ),

                    "coco_bbox_height": (
                        annotation.get("bbox", [None] * 4)[3]
                        if isinstance(annotation.get("bbox"), list)
                        else None
                    ),

                    "polygon_xmin": polygon_bounds_value[0],
                    "polygon_ymin": polygon_bounds_value[1],
                    "polygon_xmax": polygon_bounds_value[2],
                    "polygon_ymax": polygon_bounds_value[3],

                    "bbox_max_error": bbox_result[
                        "bbox_max_error"
                    ],

                    "bbox_status": bbox_result["status"],

                    "vertex_count_match": geometry[
                        "vertex_count_match"
                    ],

                    "ordered_vertex_match": geometry[
                        "ordered_match"
                    ],

                    "cyclic_or_reversed_vertex_match": geometry[
                        "cyclic_or_reversed_match"
                    ],

                    "ordered_vertex_max_error": geometry.get(
                        "ordered_max_coordinate_error"
                    ),

                    "best_vertex_max_error": geometry.get(
                        "minimum_max_coordinate_error"
                    ),

                    "best_vertex_mean_error": geometry.get(
                        "minimum_mean_coordinate_error"
                    ),

                    "best_vertex_orientation": geometry.get(
                        "best_orientation"
                    ),

                    "best_vertex_shift": geometry.get(
                        "best_cyclic_shift"
                    ),

                    "vertex_match_status": geometry["status"],

                    "coco_bounds_valid": (
                        len(
                            validate_polygon_bounds(
                                coco_points,
                                width,
                                height,
                            )
                        ) == 0
                    ),

                    "vgg_bounds_valid": (
                        len(vgg_bounds_errors) == 0
                    ),
                }
            )

        # ----------------------------------------------------
        # IMAGE-LEVEL RESULT
        # ----------------------------------------------------

        if coco_count != vgg_count:

            errors.append(
                "COCO_VGG_REGION_COUNT_MISMATCH"
            )

        if label == 1:

            if coco_count == 0 or vgg_count == 0:
                errors.append(
                    "POSITIVE_IMAGE_WITHOUT_POLYGON"
                )

        elif label == 0:

            if coco_count != 0 or vgg_count != 0:
                errors.append(
                    "NEGATIVE_IMAGE_WITH_POLYGON"
                )

        unique_errors = sorted(set(errors))

        for error in unique_errors:

            issue_rows.append(
                {
                    "image_id": image_id,
                    "split": split_name,
                    "label": label,
                    "issue": error,
                }
            )

        image_rows.append(
            {
                "image_id": image_id,
                "split": split_name,
                "label": label,

                "raw_width": image_dimensions["raw_width"],
                "raw_height": image_dimensions["raw_height"],

                "exif_orientation": (
                    image_dimensions["exif_orientation"]
                ),

                "oriented_width": width,
                "oriented_height": height,

                "coco_image_record_found": (
                    coco_image is not None
                ),

                "coco_width": coco_width,
                "coco_height": coco_height,
                "coco_dimensions_match_oriented": (
                    coco_dimensions_match
                ),

                "coco_annotation_count": coco_count,
                "coco_polygon_count": sum(
                    len(annotation.get("segmentation", []))
                    if isinstance(
                        annotation.get("segmentation"),
                        list,
                    )
                    else 0
                    for annotation in coco_image_annotations
                ),

                "vgg_image_record_found": (
                    vgg_record is not None
                ),

                "vgg_region_count": vgg_count,

                "region_counts_match": (
                    coco_count == vgg_count
                ),

                "polygon_pairs_compared": compare_count,

                "polygon_pairs_matching": (
                    image_polygon_match_count
                ),

                "polygon_pairs_mismatching": (
                    image_polygon_mismatch_count
                ),

                "bbox_mismatch_count": (
                    image_bbox_mismatch_count
                ),

                "area_mismatch_count": (
                    image_area_mismatch_count
                ),

                "issue_count": len(unique_errors),
                "issues": ";".join(unique_errors),
            }
        )

        if record_index % 500 == 0:

            print(
                f"Processed {record_index}/"
                f"{len(development_records)} development images."
            )

    # ========================================================
    # AGGREGATE SUMMARY
    # ========================================================

    def value_statistics(
        values: list[float],
    ) -> dict[str, Any]:

        array = np.asarray(
            values,
            dtype=np.float64,
        )

        if len(array) == 0:
            return {
                "count": 0,
                "mean": None,
                "median": None,
                "maximum": None,
            }

        return {
            "count": int(len(array)),
            "mean": float(np.mean(array)),
            "median": float(np.median(array)),
            "maximum": float(np.max(array)),
        }

    category_counts = {
        str(key): int(value)
        for key, value in Counter(
            category["name"]
            for category in coco_data["categories"]
        ).items()
    }

    issue_distribution = dict(
        Counter(
            row["issue"]
            for row in issue_rows
        )
    )

    image_annotation_counts = Counter(
        row["coco_annotation_count"]
        for row in image_rows
    )

    summary = {
        "status": "COMPLETED",
        "audit_name": "coco_vgg_geometry_v1",
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "scope": {
            "training_images": EXPECTED_TRAIN,
            "validation_images": EXPECTED_VALID,
            "development_images": len(development_records),
            "positive_images": EXPECTED_POSITIVE_IMAGES,
            "negative_images": (
                EXPECTED_DEVELOPMENT
                - EXPECTED_POSITIVE_IMAGES
            ),
            "test_annotation_geometry_processed": False,
            "original_dataset_modified": False,
        },

        "categories": category_counts,

        "coco": {
            "development_image_records": len(coco_images),
            "development_annotated_images": sum(
                len(items) > 0
                for items in coco_annotations.values()
            ),
            "development_annotation_records": (
                total_coco_annotations
            ),
            "development_polygon_components": (
                total_coco_polygons
            ),
            "annotation_count_distribution": {
                str(key): int(value)
                for key, value in image_annotation_counts.items()
            },
        },

        "vgg": {
            "development_image_records": len(vgg_records),
            "development_polygon_regions": total_vgg_regions,
        },

        "dimension_validation": {
            "image_dimension_mismatches": dimension_mismatches,
            "comparison_frame": (
                "EXIF-transposed display dimensions."
            ),
        },

        "polygon_validation": {
            "exact_vertex_geometry_matches": (
                polygon_exact_matches
            ),
            "polygon_geometry_mismatches": (
                polygon_geometry_mismatches
            ),
            "vertex_count_mismatches": (
                polygon_vertex_count_mismatches
            ),
            "invalid_coco_polygons": (
                invalid_coco_polygons
            ),
            "invalid_vgg_polygons": (
                invalid_vgg_polygons
            ),
            "coordinate_tolerance": COORDINATE_TOLERANCE,
            "vertex_coordinate_error": value_statistics(
                vertex_differences
            ),
        },

        "bbox_validation": {
            "bbox_polygon_mismatches": bbox_mismatches,
            "bbox_max_coordinate_error": value_statistics(
                bbox_errors
            ),
        },

        "area_validation": {
            "area_polygon_mismatches": area_mismatches,
            "relative_area_error": value_statistics(
                area_relative_errors
            ),
            "mismatch_relative_error_cutoff": 0.01,
        },

        "semantic_validation": {
            "unexpected_category_count": category_mismatches,
        },

        "issue_distribution": issue_distribution,

        "provenance_note": (
            "COCO and VGG are two representations of the "
            "FracAtlas polygon annotations. Matching geometries "
            "demonstrate conversion consistency, not independent "
            "annotation agreement."
        ),

        "interpretation_limits": [
            "Only the approved training and validation IDs were analyzed.",
            "Test annotation geometry was not processed.",
            "Polygon matching compares corresponding COCO/VGG region "
            "order and also permits cyclic vertex rotation or reversal.",
            "COCO area is compared with polygon shoelace area; differences "
            "may reflect annotation rasterization conventions.",
            "A geometric match between formats is not clinical validation.",
        ],
    }

    # ========================================================
    # WRITE OUTPUTS
    # ========================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    write_csv(
        OUTPUT_DIR / "coco_vgg_per_image_audit.csv",
        image_rows,
    )

    if polygon_rows:

        write_csv(
            OUTPUT_DIR / "coco_vgg_per_polygon_audit.csv",
            polygon_rows,
        )

    if issue_rows:

        write_csv(
            OUTPUT_DIR / "coco_vgg_issues.csv",
            issue_rows,
        )

    write_json(
        OUTPUT_DIR / "coco_vgg_geometry_summary.json",
        summary,
    )

    # ========================================================
    # CONSOLE SUMMARY
    # ========================================================

    print("\n" + "=" * 76)
    print("COCO/VGG POLYGON AUDIT COMPLETED")
    print("=" * 76)

    print("\nCOCO:")
    print("Development annotations:", total_coco_annotations)
    print("Polygon components:", total_coco_polygons)

    print("\nVGG:")
    print("Development polygon regions:", total_vgg_regions)

    print("\nImage dimensions:")
    print("Mismatches:", dimension_mismatches)

    print("\nPolygon geometry:")
    print("Pairs compared:", len(polygon_rows))
    print("Exact vertex matches:", polygon_exact_matches)
    print("Geometry mismatches:", polygon_geometry_mismatches)
    print("Vertex-count mismatches:", polygon_vertex_count_mismatches)
    print("Invalid COCO polygons:", invalid_coco_polygons)
    print("Invalid VGG polygons:", invalid_vgg_polygons)

    print("\nVertex coordinate error:")
    print(
        json.dumps(
            value_statistics(vertex_differences),
            indent=2,
        )
    )

    print("\nCOCO bbox vs polygon:")
    print("Mismatches:", bbox_mismatches)

    print("\nCOCO area vs polygon:")
    print("Mismatches:", area_mismatches)

    print("\nSemantic category mismatches:", category_mismatches)

    print("\nIssue distribution:")
    print(
        json.dumps(
            issue_distribution,
            indent=2,
        )
    )

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nTest annotation geometry processed: NO")
    print("Original dataset modified: NO")
    print("Training performed: NO")


# ============================================================
# COCO CATEGORY LOOKUP
# ============================================================

def coco_data_category_name(
    coco_data: dict[str, Any],
    category_id: Any,
) -> str | None:

    for category in coco_data.get("categories", []):

        if category.get("id") == category_id:
            return category.get("name")

    return None


if __name__ == "__main__":
    main()
