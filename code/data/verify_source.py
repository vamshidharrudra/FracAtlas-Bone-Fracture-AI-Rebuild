
"""
FracAtlas source dataset inventory.

This is an inspection-only stage.
It does NOT approve any record for training or evaluation.
It does NOT modify source images, CSV files or annotations.
"""

import csv
import json
import sys

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "code"))

from config.settings import (
    DATASET_ROOT,
    DATASET_CSV,
    FRACTURED_DIR,
    NON_FRACTURED_DIR,
    MANIFEST_DIR,
    validate_dataset_paths,
)


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}


def get_image_files(folder: Path):
    """Return image files directly inside a class folder."""

    return sorted(
        file for file in folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    )


def load_dataset():
    """Read original CSV records."""

    with DATASET_CSV.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:

        reader = csv.DictReader(file)

        required = {"image_id", "fractured"}

        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                f"Required CSV columns missing. Found: "
                f"{reader.fieldnames}"
            )

        return list(reader)


def inspect_dataset():

    print("\n========== FRACATLAS SOURCE AUDIT ==========")

    validate_dataset_paths()

    print(f"\nDataset root: {DATASET_ROOT}")
    print(f"Dataset CSV:  {DATASET_CSV}")

    # Read source CSV
    rows = load_dataset()

    print(f"\nCSV records: {len(rows)}")

    fractured_files = get_image_files(FRACTURED_DIR)
    nonfractured_files = get_image_files(NON_FRACTURED_DIR)

    fractured_names = {f.name for f in fractured_files}
    nonfractured_names = {f.name for f in nonfractured_files}

    print("\nPhysical image counts:")
    print(f"Fractured:     {len(fractured_files)}")
    print(f"Non-fractured: {len(nonfractured_files)}")
    print(f"Total:         {len(fractured_files) + len(nonfractured_files)}")

    # CSV record statistics
    labels = Counter(
        str(row.get("fractured", "")).strip()
        for row in rows
    )

    image_ids = [
        str(row.get("image_id", "")).strip()
        for row in rows
    ]

    id_counts = Counter(image_ids)

    duplicate_csv_ids = {
        image_id
        for image_id, count in id_counts.items()
        if count > 1
    }

    print("\nCSV label distribution:")
    for label, count in sorted(labels.items()):
        print(f"Label {label}: {count}")

    print(f"\nDuplicate CSV IDs: {len(duplicate_csv_ids)}")

    # Build preliminary record-level manifest
    manifest_rows = []
    status_counts = Counter()

    for row in rows:

        image_id = str(row.get("image_id", "")).strip()
        label = str(row.get("fractured", "")).strip()

        safe_name = (
            bool(image_id)
            and Path(image_id).name == image_id
            and "/" not in image_id
            and "\\" not in image_id
        )

        in_fractured = image_id in fractured_names
        in_nonfractured = image_id in nonfractured_names

        if not safe_name:
            location = "INVALID_IMAGE_ID"
        elif in_fractured and in_nonfractured:
            location = "BOTH_FOLDERS"
        elif in_fractured:
            location = "FRACTURED_FOLDER"
        elif in_nonfractured:
            location = "NON_FRACTURED_FOLDER"
        else:
            location = "MISSING"

        if image_id in duplicate_csv_ids:
            status = "DUPLICATE_CSV_ID"
        elif label not in {"0", "1"}:
            status = "INVALID_LABEL"
        elif not safe_name:
            status = "INVALID_IMAGE_ID"
        elif location == "BOTH_FOLDERS":
            status = "PRESENT_IN_BOTH_FOLDERS"
        elif location == "MISSING":
            status = "MISSING_IMAGE"
        elif label == "1" and location != "FRACTURED_FOLDER":
            status = "CLASS_FOLDER_LABEL_CONFLICT"
        elif label == "0" and location != "NON_FRACTURED_FOLDER":
            status = "CLASS_FOLDER_LABEL_CONFLICT"
        else:
            status = "SOURCE_CONSISTENT"

        status_counts[status] += 1

        manifest_rows.append({
            "image_id": image_id,
            "fractured": label,
            "physical_location": location,
            "status": status,
        })

    # Find physical files absent from the CSV
    csv_id_set = set(image_ids)

    unlisted_fractured = fractured_names - csv_id_set
    unlisted_nonfractured = nonfractured_names - csv_id_set

    # Create output directories
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    # Export preliminary manifest
    manifest_path = MANIFEST_DIR / "source_inventory.csv"

    with manifest_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image_id",
                "fractured",
                "physical_location",
                "status",
            ],
        )

        writer.writeheader()
        writer.writerows(manifest_rows)

    # Create JSON summary
    summary = {
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "dataset_root": str(DATASET_ROOT),

        "purpose": "Read-only source inventory",

        "training_approval": False,
        "evaluation_approval": False,

        "csv_records": len(rows),

        "csv_label_counts": dict(labels),

        "physical_image_counts": {
            "fractured": len(fractured_files),
            "non_fractured": len(nonfractured_files),
            "total": len(fractured_files) + len(nonfractured_files),
        },

        "duplicate_csv_ids": len(duplicate_csv_ids),

        "record_status_counts": dict(status_counts),

        "unlisted_physical_files": {
            "fractured": len(unlisted_fractured),
            "non_fractured": len(unlisted_nonfractured),
        },

        "manifest": str(manifest_path),

        "important_note": (
            "This inventory is not an approved training dataset. "
            "Previous audit exclusions, duplicate groups, "
            "label conflicts and split restrictions must be "
            "reconciled before training."
        ),
    }

    summary_path = MANIFEST_DIR / "source_inventory_summary.json"

    summary_path.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    print("\n========== RECORD STATUS ==========")

    for status, count in sorted(status_counts.items()):
        print(f"{status}: {count}")

    print("\nUnlisted physical files:")
    print(f"Fractured: {len(unlisted_fractured)}")
    print(f"Non-fractured: {len(unlisted_nonfractured)}")

    print("\n========== OUTPUT FILES ==========")
    print(manifest_path)
    print(summary_path)

    print("\nSOURCE INVENTORY COMPLETED.")


if __name__ == "__main__":
    try:
        inspect_dataset()
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
