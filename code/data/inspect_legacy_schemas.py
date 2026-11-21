
"""
Stage 8: Inspect imported legacy audit schemas.

- Reads imported CSV and JSON files.
- Reports CSV column names, row counts and small samples.
- Reports JSON top-level keys.
- Does not modify legacy evidence or the original dataset.
"""

import csv
import io
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

LEGACY_ROOT = (
    PROJECT_ROOT / "data" / "audit" / "legacy_reference"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "audit"

REPORT_TXT = OUTPUT_DIR / "legacy_schema_inventory.txt"
REPORT_JSON = OUTPUT_DIR / "legacy_schema_inventory.json"


def open_text(path):
    """Open text with common Windows CSV encodings."""

    for encoding in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue

    raise ValueError(f"Unsupported text encoding: {path}")


def inspect_csv(path):
    content = open_text(path)

    reader = csv.DictReader(io.StringIO(content, newline=""))

    columns = reader.fieldnames or []
    samples = []
    row_count = 0

    for row in reader:
        row_count += 1

        if len(samples) < 2:
            samples.append({
                key: str(value)[:120]
                for key, value in row.items()
                if key is not None
            })

    return {
        "file": str(path.relative_to(LEGACY_ROOT)),
        "size_bytes": path.stat().st_size,
        "row_count": row_count,
        "columns": columns,
        "sample_rows": samples,
    }


def inspect_json(path):
    content = open_text(path)
    data = json.loads(content)

    if isinstance(data, dict):
        keys = list(data.keys())

        preview = {}

        for key, value in data.items():
            if isinstance(value, (str, int, float, bool)) or value is None:
                preview[key] = str(value)[:150]
            elif isinstance(value, list):
                preview[key] = f"LIST ({len(value)} items)"
            elif isinstance(value, dict):
                preview[key] = f"OBJECT ({len(value)} keys)"

    elif isinstance(data, list):
        keys = []
        preview = {"root": f"LIST ({len(data)} items)"}

    else:
        keys = []
        preview = {"root": str(data)[:150]}

    return {
        "file": str(path.relative_to(LEGACY_ROOT)),
        "size_bytes": path.stat().st_size,
        "top_level_keys": keys,
        "value_preview": preview,
    }


def main():

    if not LEGACY_ROOT.is_dir():
        raise FileNotFoundError(
            f"Legacy evidence folder not found: {LEGACY_ROOT}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_results = []
    json_results = []
    errors = []

    print("\n========== LEGACY EVIDENCE SCHEMA INSPECTION ==========")

    for path in sorted(LEGACY_ROOT.rglob("*")):

        if not path.is_file():
            continue

        try:
            if path.suffix.lower() == ".csv":
                result = inspect_csv(path)
                csv_results.append(result)

            elif path.suffix.lower() == ".json":
                result = inspect_json(path)
                json_results.append(result)

            else:
                continue

        except Exception as exc:
            errors.append({
                "file": str(path.relative_to(LEGACY_ROOT)),
                "error": str(exc),
            })

    report = {
        "legacy_root": str(LEGACY_ROOT),
        "csv_file_count": len(csv_results),
        "json_file_count": len(json_results),
        "inspection_errors": errors,
        "csv_files": csv_results,
        "json_files": json_results,
    }

    REPORT_JSON.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    lines = [
        "FRACATLAS LEGACY AUDIT SCHEMA INVENTORY",
        f"CSV files inspected: {len(csv_results)}",
        f"JSON files inspected: {len(json_results)}",
        f"Inspection errors: {len(errors)}",
        "",
        "================ CSV SCHEMAS ================",
    ]

    for result in csv_results:

        lines.extend([
            "",
            f"FILE: {result['file']}",
            f"ROWS: {result['row_count']}",
            f"SIZE: {result['size_bytes']} bytes",
            f"COLUMNS: {', '.join(result['columns'])}",
            "SAMPLE:",
            json.dumps(result["sample_rows"], indent=2),
        ])

    lines.extend([
        "",
        "================ JSON SCHEMAS ================",
    ])

    for result in json_results:

        lines.extend([
            "",
            f"FILE: {result['file']}",
            f"TOP-LEVEL KEYS: {', '.join(result['top_level_keys'])}",
            "VALUE PREVIEW:",
            json.dumps(result["value_preview"], indent=2),
        ])

    if errors:
        lines.extend([
            "",
            "================ INSPECTION ERRORS ================",
            json.dumps(errors, indent=2),
        ])

    REPORT_TXT.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print(f"\nCSV files inspected: {len(csv_results)}")
    print(f"JSON files inspected: {len(json_results)}")
    print(f"Inspection errors: {len(errors)}")

    print("\nReports generated:")
    print(REPORT_TXT)
    print(REPORT_JSON)

    # Display the most important CSV schemas
    print("\n========== IMPORTANT CSV SCHEMAS ==========")

    important_terms = (
        "integrated_image_membership",
        "integrated_component_register",
        "master_integrated_risk_register",
        "image_integrity_inventory",
        "integrity_exceptions",
        "split_integrity_register",
        "final_findings_register",
        "duplicate_group_split_membership",
        "58_clean_excluded_record_details",
        "15_unassigned_source_metadata",
    )

    for result in csv_results:
        if any(term in result["file"] for term in important_terms):
            print(f"\n{result['file']}")
            print(f"Rows: {result['row_count']}")
            print("Columns:", result["columns"])

    print("\nSTAGE 8 COMPLETE.")


if __name__ == "__main__":
    main()
