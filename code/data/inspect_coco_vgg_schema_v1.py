
from __future__ import annotations

import json
from pathlib import Path

import sys

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from config.settings import DATASET_ROOT
from typing import Any


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_ROOT = DATASET_ROOT

COCO_FILE = (
    SOURCE_ROOT
    / "Annotations"
    / "COCO JSON"
    / "COCO_fracture_masks.json"
)

VGG_FILE = (
    SOURCE_ROOT
    / "Annotations"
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

MAX_EXAMPLES = 3


# ============================================================
# ID AND CSV UTILITIES
# ============================================================

def normalize_id(value: str) -> str:
    return Path(str(value).strip()).stem.casefold()


def load_development_ids() -> set[str]:

    ids = set()

    for path in [TRAIN_CSV, VALID_CSV]:

        if not path.is_file():
            raise FileNotFoundError(path)

        with path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as handle:

            import csv

            reader = csv.DictReader(handle)

            if "image_id_normalized" not in (
                reader.fieldnames or []
            ):
                raise ValueError(
                    f"Missing image_id_normalized in {path}"
                )

            for row in reader:
                image_id = normalize_id(
                    row["image_id_normalized"]
                )

                if image_id in ids:
                    raise ValueError(
                        f"Duplicate development image ID: {image_id}"
                    )

                ids.add(image_id)

    return ids


def load_json(path: Path) -> Any:

    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as handle:

        return json.load(handle)


# ============================================================
# COCO HELPERS
# ============================================================

def get_coco_records(
    data: Any,
    key: str,
) -> list[dict[str, Any]]:

    if not isinstance(data, dict):
        raise ValueError(
            f"COCO root must be a dictionary, found {type(data).__name__}"
        )

    records = data.get(key, [])

    if not isinstance(records, list):
        raise ValueError(
            f"COCO '{key}' field must be a list."
        )

    return records


def summarize_segmentation(
    segmentation: Any,
) -> dict[str, Any]:

    result = {
        "type": type(segmentation).__name__,
        "polygon_count": 0,
        "polygon_point_counts": [],
        "rle_keys": [],
        "sample_coordinates": [],
    }

    if isinstance(segmentation, list):

        for polygon in segmentation:

            if isinstance(polygon, list):

                result["polygon_count"] += 1

                coordinate_count = len(polygon)

                result["polygon_point_counts"].append(
                    coordinate_count // 2
                )

                if not result["sample_coordinates"]:
                    result["sample_coordinates"] = (
                        polygon[:12]
                    )

    elif isinstance(segmentation, dict):

        result["rle_keys"] = list(
            segmentation.keys()
        )

        counts = segmentation.get("counts")

        if isinstance(counts, (str, list)):
            result["rle_counts_type"] = type(counts).__name__
            result["rle_counts_length"] = len(counts)

    return result


def inspect_coco(
    development_ids: set[str],
) -> None:

    print("\n" + "=" * 76)
    print("COCO ANNOTATION JSON")
    print("=" * 76)

    data = load_json(COCO_FILE)

    print("Root type:", type(data).__name__)

    if not isinstance(data, dict):
        raise ValueError("Unexpected COCO JSON root.")

    print("Top-level keys:", list(data.keys()))

    images = get_coco_records(data, "images")
    annotations = get_coco_records(data, "annotations")
    categories = get_coco_records(data, "categories")

    print("Total COCO image records:", len(images))
    print("Total COCO annotation records:", len(annotations))
    print("Total COCO categories:", len(categories))

    print("\nCOCO categories:")

    for category in categories:
        print(json.dumps(category, indent=2))

    # Only map development image records.
    development_images = {}

    for image in images:

        filename = image.get("file_name")

        if not filename:
            continue

        image_id = normalize_id(filename)

        if image_id in development_ids:

            coco_id = image.get("id")

            if coco_id in development_images:
                raise ValueError(
                    f"Duplicate COCO image ID: {coco_id}"
                )

            development_images[coco_id] = image

    development_coco_ids = set(
        development_images.keys()
    )

    print("\nDevelopment image matches:", len(development_images))
    print(
        "Development images without COCO image records:",
        len(development_ids) - len({
            normalize_id(item.get("file_name", ""))
            for item in development_images.values()
        }),
    )

    annotations_by_image = {}

    for annotation in annotations:

        coco_image_id = annotation.get("image_id")

        if coco_image_id not in development_coco_ids:
            continue

        annotations_by_image.setdefault(
            coco_image_id,
            [],
        ).append(annotation)

    total_annotations = sum(
        len(items)
        for items in annotations_by_image.values()
    )

    annotated_images = len(annotations_by_image)

    print("\nDevelopment annotation records:", total_annotations)
    print("Development images with annotations:", annotated_images)

    segmentation_types = {}
    polygon_count = 0
    rle_count = 0

    for image_annotations in annotations_by_image.values():

        for annotation in image_annotations:

            segmentation = annotation.get(
                "segmentation"
            )

            segmentation_type = type(segmentation).__name__

            segmentation_types[segmentation_type] = (
                segmentation_types.get(
                    segmentation_type,
                    0,
                ) + 1
            )

            if isinstance(segmentation, list):
                polygon_count += len(segmentation)

            elif isinstance(segmentation, dict):
                rle_count += 1

    print("\nSegmentation representation counts:")
    print("Representation types:", segmentation_types)
    print("Polygon components:", polygon_count)
    print("RLE annotations:", rle_count)

    print("\nCOCO image record example:")

    if development_images:
        first_image = next(
            iter(development_images.values())
        )

        print(
            json.dumps(
                first_image,
                indent=2,
            )
        )

    print("\nCOCO annotation examples from development images:")

    printed = 0

    for coco_image_id, image_annotations in (
        annotations_by_image.items()
    ):

        for annotation in image_annotations:

            print("\nAnnotation keys:")
            print(list(annotation.keys()))

            print(
                "Annotation metadata:",
                json.dumps(
                    {
                        key: value
                        for key, value in annotation.items()
                        if key != "segmentation"
                    },
                    indent=2,
                ),
            )

            segmentation_info = summarize_segmentation(
                annotation.get("segmentation")
            )

            print("Segmentation summary:")
            print(
                json.dumps(
                    segmentation_info,
                    indent=2,
                )
            )

            printed += 1

            if printed >= MAX_EXAMPLES:
                return


# ============================================================
# VGG HELPERS
# ============================================================

def get_vgg_records(
    data: Any,
) -> list[tuple[str, dict[str, Any]]]:

    records = []

    if isinstance(data, dict):

        # Standard VGG Image Annotator JSON is a dictionary
        # whose entries contain filename and regions.
        for key, value in data.items():

            if (
                isinstance(value, dict)
                and "filename" in value
                and "regions" in value
            ):

                records.append(
                    (str(key), value)
                )

    elif isinstance(data, list):

        for index, value in enumerate(data):

            if (
                isinstance(value, dict)
                and "filename" in value
                and "regions" in value
            ):

                records.append(
                    (str(index), value)
                )

    else:
        raise ValueError(
            f"Unexpected VGG root type: {type(data).__name__}"
        )

    return records


def normalize_regions(
    regions: Any,
) -> list[dict[str, Any]]:

    if isinstance(regions, list):

        return [
            region
            for region in regions
            if isinstance(region, dict)
        ]

    if isinstance(regions, dict):

        return [
            region
            for region in regions.values()
            if isinstance(region, dict)
        ]

    return []


def inspect_vgg(
    development_ids: set[str],
) -> None:

    print("\n" + "=" * 76)
    print("VGG ANNOTATION JSON")
    print("=" * 76)

    data = load_json(VGG_FILE)

    print("Root type:", type(data).__name__)

    if isinstance(data, dict):
        print(
            "Top-level keys:",
            list(data.keys())[:20],
        )

    records = get_vgg_records(data)

    print("Total recognized VGG image records:", len(records))

    development_records = []

    for key, record in records:

        filename = record.get("filename", "")

        image_id = normalize_id(filename)

        if image_id in development_ids:

            development_records.append(
                (image_id, key, record)
            )

    print(
        "Development VGG image records:",
        len(development_records),
    )

    matched_ids = {
        item[0]
        for item in development_records
    }

    print(
        "Development images without VGG records:",
        len(development_ids - matched_ids),
    )

    total_regions = 0
    shape_type_counts = {}
    attribute_key_counts = {}

    for image_id, key, record in development_records:

        regions = normalize_regions(
            record.get("regions")
        )

        total_regions += len(regions)

        for region in regions:

            shape = region.get(
                "shape_attributes",
                {},
            )

            attributes = region.get(
                "region_attributes",
                {},
            )

            shape_type = shape.get(
                "name",
                "UNKNOWN",
            )

            shape_type_counts[shape_type] = (
                shape_type_counts.get(
                    shape_type,
                    0,
                ) + 1
            )

            for attribute_key in attributes:
                attribute_key_counts[attribute_key] = (
                    attribute_key_counts.get(
                        attribute_key,
                        0,
                    ) + 1
                )

    print("\nDevelopment VGG regions:", total_regions)
    print("VGG shape types:", shape_type_counts)
    print("VGG region attribute keys:", attribute_key_counts)

    print("\nVGG image examples:")

    printed_images = 0

    for image_id, key, record in development_records:

        print("\nImage ID:", image_id)
        print("Record key:", key)
        print(
            "Image metadata:",
            json.dumps(
                {
                    name: value
                    for name, value in record.items()
                    if name != "regions"
                },
                indent=2,
            ),
        )

        regions = normalize_regions(
            record.get("regions")
        )

        print("Region count:", len(regions))

        for index, region in enumerate(
            regions[:2],
            start=1,
        ):

            print(f"Region {index}:")

            print(
                json.dumps(
                    region,
                    indent=2,
                )
            )

        printed_images += 1

        if printed_images >= MAX_EXAMPLES:
            break


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print("=" * 76)
    print("FRACATLAS COCO AND VGG SCHEMA INSPECTION")
    print("=" * 76)

    if not COCO_FILE.is_file():
        raise FileNotFoundError(COCO_FILE)

    if not VGG_FILE.is_file():
        raise FileNotFoundError(VGG_FILE)

    development_ids = load_development_ids()

    if len(development_ids) != 3316:
        raise ValueError(
            f"Expected 3316 development IDs, "
            f"found {len(development_ids)}"
        )

    print("\nApproved development image IDs:", len(development_ids))
    print("Training and validation only.")

    inspect_coco(development_ids)
    inspect_vgg(development_ids)

    print("\n" + "=" * 76)
    print("SCHEMA INSPECTION COMPLETED")
    print("=" * 76)

    print("Test annotation geometry analyzed: NO")
    print("Original annotation files modified: NO")
    print("Training performed: NO")
    print("Audit reports modified: NO")


if __name__ == "__main__":
    main()
