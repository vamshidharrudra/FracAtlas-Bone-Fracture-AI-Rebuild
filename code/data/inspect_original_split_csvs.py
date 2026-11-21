
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sys
from pathlib import Path
from typing import Any


# Make the project's code directory importable.
CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_ROOT.parent
sys.path.insert(0, str(CODE_ROOT))

from config.settings import DATASET_ROOT, AUDIT_DIR


SPLIT_DIR = DATASET_ROOT / "Utilities" / "Fracture Split"
SPLIT_FILES = {
    "train": SPLIT_DIR / "train.csv",
    "valid": SPLIT_DIR / "valid.csv",
    "test": SPLIT_DIR / "test.csv",
}

OUTPUT_JSON = AUDIT_DIR / "original_split_schema.json"
OUTPUT_TXT = AUDIT_DIR / "original_split_schema.txt"

POSSIBLE_ID_HEADERS = {
    "id",
    "image",
    "imageid",
    "image_id",
    "imagename",
    "image_name",
    "filename",
    "file_name",
    "imagefilename",
    "image_filename",
}


def normalize_header(value: str) -> str:
    """Normalize a column name for cautious header matching."""
    return re.sub(r"[^a-z0-9]+", "", value.strip().lower())


def normalize_identifier(value: Any) -> str:
    """Normalize an identifier for duplicate inspection only."""
    if value is None:
        return ""

    text = str(value).strip().replace("\\", "/").split("/")[-1]
    text = re.sub(r"\.[^.]+$", "", text)
    return text.casefold()


def inspect_csv(split_name: str, path: Path) -> dict[str, Any]:
    """Inspect one split CSV without changing the source file."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing original split file: {path}")

    raw_bytes = path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    decoded_text = None
    used_encoding = None

    for encoding in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            decoded_text = raw_bytes.decode(encoding)
            used_encoding = encoding
            break
        except UnicodeDecodeError:
            continue

    if decoded_text is None:
        raise UnicodeError(f"Could not decode split CSV: {path}")

    # Detect the delimiter without altering the contents.
    try:
        dialect = csv.Sniffer().sniff(
            decoded_text[:8192],
            delimiters=",;\t|",
        )
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = ","

    reader = csv.DictReader(
        io.StringIO(decoded_text, newline=""),
        delimiter=delimiter,
    )

    columns = reader.fieldnames or []
    if not columns:
        raise ValueError(f"No header row found in: {path}")

    row_count = 0
    blank_cells = {column: 0 for column in columns}
    first_rows = []
    candidate_id_values = {column: [] for column in columns
                           if normalize_header(column) in POSSIBLE_ID_HEADERS}
    extra_value_rows = 0
    missing_value_rows = 0

    for row in reader:
        if row is None:
            continue

        row_count += 1

        if None in row:
            extra_value_rows += 1

        row_values = {}
        for column in columns:
            value = row.get(column)
            if value is None:
                missing_value_rows += 1
                blank_cells[column] += 1
                row_values[column] = ""
            else:
                clean_value = str(value).strip()
                row_values[column] = clean_value
                if not clean_value:
                    blank_cells[column] += 1

            if column in candidate_id_values and value is not None:
                candidate_id_values[column].append(
                    normalize_identifier(value)
                )

        if len(first_rows) < 5:
            first_rows.append(row_values)

    candidate_id_summary = {}
    for column, values in candidate_id_values.items():
        nonblank = [value for value in values if value]
        candidate_id_summary[column] = {
            "nonblank_values": len(nonblank),
            "unique_normalized_values": len(set(nonblank)),
            "duplicate_normalized_values": (
                len(nonblank) - len(set(nonblank))
            ),
            "sample_values": nonblank[:10],
        }

    return {
        "split": split_name,
        "source_path": str(path),
        "file_size_bytes": len(raw_bytes),
        "sha256": sha256,
        "encoding": used_encoding,
        "delimiter": delimiter,
        "row_count": row_count,
        "columns": columns,
        "blank_cells_by_column": blank_cells,
        "candidate_id_columns": candidate_id_summary,
        "rows_with_extra_values": extra_value_rows,
        "missing_column_value_count": missing_value_rows,
        "first_5_rows": first_rows,
    }


def main() -> None:
    print("=" * 72)
    print("FRACATLAS ORIGINAL SPLIT CSV SCHEMA INSPECTION")
    print("READ-ONLY SOURCE INSPECTION — NO SOURCE FILES WILL BE MODIFIED")
    print("=" * 72)

    print(f"Dataset root: {DATASET_ROOT}")
    print(f"Split folder: {SPLIT_DIR}")

    results = {}

    for split_name, path in SPLIT_FILES.items():
        print(f"\nInspecting {split_name}: {path}")
        results[split_name] = inspect_csv(split_name, path)

        result = results[split_name]
        print(f"Rows: {result['row_count']}")
        print(f"Columns: {result['columns']}")
        print(f"Encoding: {result['encoding']}")
        print(f"Delimiter: {repr(result['delimiter'])}")
        print(f"SHA-256: {result['sha256']}")

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    report = {
        "inspection_status": "COMPLETED",
        "source_modified": False,
        "dataset_root": str(DATASET_ROOT),
        "split_directory": str(SPLIT_DIR),
        "splits": results,
    }

    OUTPUT_JSON.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = [
        "FRACATLAS ORIGINAL SPLIT CSV SCHEMA INSPECTION",
        "=" * 60,
        "Status: COMPLETED",
        "Source files modified: NO",
        f"Dataset root: {DATASET_ROOT}",
        f"Split directory: {SPLIT_DIR}",
        "",
    ]

    for split_name, result in results.items():
        lines.extend([
            f"[{split_name.upper()}]",
            f"Source: {result['source_path']}",
            f"Rows: {result['row_count']}",
            f"Columns: {result['columns']}",
            f"Encoding: {result['encoding']}",
            f"Delimiter: {repr(result['delimiter'])}",
            f"SHA-256: {result['sha256']}",
            f"Blank cells: {result['blank_cells_by_column']}",
            f"Candidate ID columns: "
            f"{json.dumps(result['candidate_id_columns'], ensure_ascii=False)}",
            f"Rows with extra values: {result['rows_with_extra_values']}",
            f"Missing column value count: "
            f"{result['missing_column_value_count']}",
            "First five rows:",
            json.dumps(
                result["first_5_rows"],
                indent=2,
                ensure_ascii=False,
            ),
            "",
        ])

    OUTPUT_TXT.write_text("\n".join(lines), encoding="utf-8")

    print("\n" + "=" * 72)
    print("INSPECTION COMPLETED")
    print(f"JSON report: {OUTPUT_JSON}")
    print(f"Text report: {OUTPUT_TXT}")
    print("Original split CSVs were not modified.")
    print("=" * 72)


if __name__ == "__main__":
    main()
