
"""Recheck images appearing in both FracAtlas class folders.

Read-only inspection. No source files are modified.
"""

import csv
import hashlib
import json
import sys

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "code"))

from config.settings import (
    DATASET_CSV,
    FRACTURED_DIR,
    NON_FRACTURED_DIR,
    AUDIT_DIR,
    validate_dataset_paths,
)

EXPECTED_AMBIGUOUS_IDS = {
    "img0003375.jpg",
    "img0003376.jpg",
}


def build_image_map(folder):
    return {
        file.name.casefold(): file
        for file in folder.iterdir()
        if file.is_file()
    }


def calculate_sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def inspect_conflicts():

    validate_dataset_paths()

    fractured = build_image_map(FRACTURED_DIR)
    non_fractured = build_image_map(NON_FRACTURED_DIR)

    conflicts = sorted(
        set(fractured).intersection(non_fractured)
    )

    with DATASET_CSV.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    csv_lookup = {}

    for row in rows:
        key = row["image_id"].strip().casefold()
        csv_lookup.setdefault(key, []).append(row)

    findings = []

    for image_id in conflicts:

        fractured_file = fractured[image_id]
        nonfractured_file = non_fractured[image_id]

        fractured_hash = calculate_sha256(fractured_file)
        nonfractured_hash = calculate_sha256(nonfractured_file)

        matching_rows = csv_lookup.get(image_id, [])

        identical = fractured_hash == nonfractured_hash

        findings.append({
            "image_id": fractured_file.name,
            "csv_record_count": len(matching_rows),
            "csv_fractured_label": (
                matching_rows[0]["fractured"]
                if matching_rows else None
            ),
            "fractured_path": str(fractured_file),
            "non_fractured_path": str(nonfractured_file),
            "fractured_size_bytes": fractured_file.stat().st_size,
            "non_fractured_size_bytes": nonfractured_file.stat().st_size,
            "fractured_sha256": fractured_hash,
            "non_fractured_sha256": nonfractured_hash,
            "byte_identical": identical,
            "previously_documented_id": image_id in EXPECTED_AMBIGUOUS_IDS,
            "disposition": "HOLD_EXCLUDE_PENDING_ADJUDICATION",
        })

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = AUDIT_DIR / "folder_conflict_recheck.csv"
    json_path = AUDIT_DIR / "folder_conflict_recheck.json"

    fields = list(findings[0].keys()) if findings else [
        "image_id",
        "disposition",
    ]

    with csv_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:

        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(findings)

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "conflict_count": len(conflicts),
        "expected_documented_conflicts": sorted(
            EXPECTED_AMBIGUOUS_IDS
        ),
        "found_conflicts": [
            item["image_id"] for item in findings
        ],
        "all_expected_ids_found": (
            EXPECTED_AMBIGUOUS_IDS.issubset(set(conflicts))
        ),
        "all_copies_byte_identical": (
            all(item["byte_identical"] for item in findings)
            if findings else None
        ),
        "training_approved": False,
        "evaluation_approved": False,
        "findings": findings,
    }

    json_path.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    print("\n========== FOLDER CONFLICT RECHECK ==========")

    for item in findings:
        print(f"\nImage ID: {item['image_id']}")
        print(f"CSV label: {item['csv_fractured_label']}")
        print(f"CSV records: {item['csv_record_count']}")
        print(f"Byte-identical copies: {item['byte_identical']}")
        print(f"Expected audit ID: {item['previously_documented_id']}")
        print(f"Disposition: {item['disposition']}")

    print("\n========== SUMMARY ==========")
    print(f"Conflicts found: {len(findings)}")
    print(f"All expected IDs found: {summary['all_expected_ids_found']}")
    print(f"All copies byte-identical: {summary['all_copies_byte_identical']}")

    print("\nReports:")
    print(csv_path)
    print(json_path)


if __name__ == "__main__":
    try:
        inspect_conflicts()
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
