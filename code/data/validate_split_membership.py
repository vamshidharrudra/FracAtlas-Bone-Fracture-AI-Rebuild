
from __future__ import annotations

import csv
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any


CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))

from config.settings import DATASET_CSV, DATASET_ROOT, AUDIT_DIR


SPLIT_DIR = DATASET_ROOT / "Utilities" / "Fracture Split"

SPLIT_FILES = {
    "train": SPLIT_DIR / "train.csv",
    "valid": SPLIT_DIR / "valid.csv",
    "test": SPLIT_DIR / "test.csv",
}

OUTPUT_JSON = AUDIT_DIR / "split_membership_validation.json"
OUTPUT_TXT = AUDIT_DIR / "split_membership_validation.txt"

ID_HEADERS = {
    "id",
    "image",
    "imageid",
    "image_id",
    "filename",
    "file_name",
    "imagename",
    "image_name",
}

LABEL_HEADERS = {
    "label",
    "class",
    "fractured",
    "fracture",
    "is_fractured",
    "fracture_status",
    "fracture_label",
}


def normalize_header(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.strip().lower())


def normalize_id(value: Any) -> str:
    if value is None:
        return ""

    value = str(value).strip().replace("\\", "/").split("/")[-1]
    value = re.sub(r"\.[^.]+$", "", value)
    return value.casefold()


def read_csv_file(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV not found: {path}")

    raw = path.read_bytes()
    decoded = None

    for encoding in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            decoded = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded is None:
        raise UnicodeError(f"Could not decode: {path}")

    reader = csv.DictReader(io.StringIO(decoded, newline=""))
    if not reader.fieldnames:
        raise ValueError(f"CSV has no header: {path}")

    rows = list(reader)
    return list(reader.fieldnames), rows


def find_column(
    columns: list[str],
    accepted_names: set[str],
) -> str | None:
    normalized = {
        normalize_header(column): column
        for column in columns
    }

    for accepted in accepted_names:
        key = normalize_header(accepted)
        if key in normalized:
            return normalized[key]

    return None


def label_counts_for_ids(
    ids: set[str],
    source_map: dict[str, list[dict[str, str]]],
    label_column: str | None,
) -> dict[str, Any]:
    if label_column is None:
        return {
            "available": False,
            "reason": "No recognized source label column was found.",
        }

    counts: Counter[str] = Counter()
    ambiguous = []
    unmatched = []

    for image_id in sorted(ids):
        records = source_map.get(image_id, [])

        if not records:
            unmatched.append(image_id)
        elif len(records) > 1:
            ambiguous.append(image_id)
        else:
            label = str(records[0].get(label_column, "") or "").strip()
            counts[label if label else "[BLANK]"] += 1

    return {
        "available": True,
        "source_label_column": label_column,
        "counts": dict(sorted(counts.items())),
        "ambiguous_source_ids": ambiguous,
        "unmatched_ids": unmatched,
    }


def main() -> None:
    print("=" * 72)
    print("FRACATLAS SPLIT MEMBERSHIP VALIDATION")
    print("READ-ONLY COMPARISON — NO SOURCE FILES WILL BE MODIFIED")
    print("=" * 72)

    source_columns, source_rows = read_csv_file(DATASET_CSV)

    source_id_column = find_column(source_columns, ID_HEADERS)
    source_label_column = find_column(source_columns, LABEL_HEADERS)

    if source_id_column is None:
        raise ValueError(
            "Could not identify an image ID column in dataset.csv. "
            f"Columns found: {source_columns}"
        )

    source_map: dict[str, list[dict[str, str]]] = {}

    for row in source_rows:
        image_id = normalize_id(row.get(source_id_column))
        if image_id:
            source_map.setdefault(image_id, []).append(row)

    source_duplicate_ids = {
        image_id: len(records)
        for image_id, records in source_map.items()
        if len(records) > 1
    }

    source_label_counts = None
    if source_label_column:
        source_label_counts = dict(
            Counter(
                str(row.get(source_label_column, "") or "").strip()
                or "[BLANK]"
                for row in source_rows
            )
        )

    split_results: dict[str, Any] = {}
    split_id_sets: dict[str, set[str]] = {}

    for split_name, path in SPLIT_FILES.items():
        columns, rows = read_csv_file(path)
        split_id_column = find_column(columns, ID_HEADERS)

        if split_id_column is None:
            raise ValueError(
                f"Could not identify image ID column in {path}. "
                f"Columns found: {columns}"
            )

        normalized_ids = [
            normalize_id(row.get(split_id_column))
            for row in rows
        ]

        blank_count = sum(not image_id for image_id in normalized_ids)
        valid_ids = [image_id for image_id in normalized_ids if image_id]
        id_counts = Counter(valid_ids)
        unique_ids = set(valid_ids)

        duplicate_ids = {
            image_id: count
            for image_id, count in id_counts.items()
            if count > 1
        }

        unmatched = sorted(
            image_id for image_id in unique_ids
            if image_id not in source_map
        )

        ambiguous_source = sorted(
            image_id for image_id in unique_ids
            if len(source_map.get(image_id, [])) > 1
        )

        split_results[split_name] = {
            "source_path": str(path),
            "row_count": len(rows),
            "columns": columns,
            "image_id_column": split_id_column,
            "blank_image_id_rows": blank_count,
            "unique_image_ids": len(unique_ids),
            "duplicate_image_ids": duplicate_ids,
            "ids_not_found_in_source_csv": unmatched,
            "ids_with_duplicate_source_records": ambiguous_source,
            "source_label_distribution": label_counts_for_ids(
                unique_ids,
                source_map,
                source_label_column,
            ),
        }

        split_id_sets[split_name] = unique_ids

    overlap_results = {}
    split_names = list(split_id_sets)

    for index, first in enumerate(split_names):
        for second in split_names[index + 1:]:
            overlap = sorted(
                split_id_sets[first] & split_id_sets[second]
            )
            overlap_results[f"{first}_and_{second}"] = {
                "overlap_count": len(overlap),
                "overlap_image_ids": overlap,
            }

    split_union = set().union(*split_id_sets.values())

    source_ids = set(source_map)
    source_ids_not_in_splits = sorted(source_ids - split_union)
    split_union_not_in_source = sorted(split_union - source_ids)

    report = {
        "status": "COMPLETED",
        "source_modified": False,
        "dataset_csv": str(DATASET_CSV),
        "dataset_source_row_count": len(source_rows),
        "dataset_source_columns": source_columns,
        "source_image_id_column": source_id_column,
        "source_label_column": source_label_column,
        "source_unique_normalized_image_ids": len(source_ids),
        "source_duplicate_image_ids": source_duplicate_ids,
        "source_label_distribution": source_label_counts,
        "split_directory": str(SPLIT_DIR),
        "splits": split_results,
        "cross_split_overlaps": overlap_results,
        "combined_split_row_count": sum(
            result["row_count"] for result in split_results.values()
        ),
        "combined_split_unique_image_ids": len(split_union),
        "source_ids_not_in_these_splits_count": len(
            source_ids_not_in_splits
        ),
        "source_ids_not_in_these_splits_sample": (
            source_ids_not_in_splits[:30]
        ),
        "split_ids_not_found_in_source_count": len(
            split_union_not_in_source
        ),
        "split_ids_not_found_in_source_sample": (
            split_union_not_in_source[:30]
        ),
        "interpretation_note": (
            "This report validates membership only. It does not establish "
            "that these files are the same split family as historical audit "
            "evidence, and it does not authorize training or evaluation."
        ),
    }

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    OUTPUT_JSON.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = [
        "FRACATLAS SPLIT MEMBERSHIP VALIDATION",
        "=" * 65,
        "Status: COMPLETED",
        "Source files modified: NO",
        f"Dataset CSV: {DATASET_CSV}",
        f"Source rows: {len(source_rows)}",
        f"Source columns: {source_columns}",
        f"Source ID column: {source_id_column}",
        f"Source label column: {source_label_column}",
        f"Source unique normalized IDs: {len(source_ids)}",
        f"Source duplicate IDs: {source_duplicate_ids}",
        f"Source label distribution: {source_label_counts}",
        "",
    ]

    for split_name, result in split_results.items():
        lines.extend([
            f"[{split_name.upper()}]",
            f"Rows: {result['row_count']}",
            f"Columns: {result['columns']}",
            f"ID column: {result['image_id_column']}",
            f"Unique IDs: {result['unique_image_ids']}",
            f"Blank ID rows: {result['blank_image_id_rows']}",
            f"Duplicate IDs: {result['duplicate_image_ids']}",
            f"Not found in source: "
            f"{result['ids_not_found_in_source_csv']}",
            f"Duplicate source records: "
            f"{result['ids_with_duplicate_source_records']}",
            "Source label distribution:",
            json.dumps(
                result["source_label_distribution"],
                indent=2,
                ensure_ascii=False,
            ),
            "",
        ])

    lines.extend([
        "[CROSS-SPLIT OVERLAPS]",
        json.dumps(overlap_results, indent=2, ensure_ascii=False),
        "",
        f"Combined split rows: {report['combined_split_row_count']}",
        f"Combined unique split IDs: "
        f"{report['combined_split_unique_image_ids']}",
        f"Source IDs not in these splits: "
        f"{report['source_ids_not_in_these_splits_count']}",
        f"Split IDs not found in source: "
        f"{report['split_ids_not_found_in_source_count']}",
        "",
        report["interpretation_note"],
    ])

    OUTPUT_TXT.write_text("\n".join(lines), encoding="utf-8")

    print(f"\nSource CSV rows: {len(source_rows)}")
    print(f"Source unique IDs: {len(source_ids)}")
    print(f"Source label column: {source_label_column}")
    print(f"Source label distribution: {source_label_counts}")

    for split_name, result in split_results.items():
        print(
            f"{split_name}: rows={result['row_count']}, "
            f"unique={result['unique_image_ids']}, "
            f"duplicates={len(result['duplicate_image_ids'])}, "
            f"unmatched={len(result['ids_not_found_in_source_csv'])}"
        )
        print(
            f"  Source labels: "
            f"{result['source_label_distribution']}"
        )

    print("\nCross-split overlaps:")
    for pair, result in overlap_results.items():
        print(f"{pair}: {result['overlap_count']}")

    print(f"\nCombined split rows: {report['combined_split_row_count']}")
    print(
        "Combined unique split IDs: "
        f"{report['combined_split_unique_image_ids']}"
    )
    print(
        "Source IDs not in these splits: "
        f"{report['source_ids_not_in_these_splits_count']}"
    )
    print(
        "Split IDs not found in source: "
        f"{report['split_ids_not_found_in_source_count']}"
    )

    print("\nReports saved:")
    print(OUTPUT_JSON)
    print(OUTPUT_TXT)
    print("Source files modified: NO")


if __name__ == "__main__":
    main()
