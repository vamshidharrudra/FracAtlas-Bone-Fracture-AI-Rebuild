
"""
Stage 9: Profile the actual contents of critical legacy registers.

Purpose:
- Inspect join keys and field values.
- Summarize status distributions.
- Display representative records.
- Identify missing values and unexpected categories.

This script is read-only with respect to all legacy evidence
and the original FracAtlas dataset.
"""

import csv
import io
import json
import sys

from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

LEGACY_ROOT = PROJECT_ROOT / "data" / "audit" / "legacy_reference"

OUTPUT_DIR = PROJECT_ROOT / "data" / "audit"

OUTPUT_JSON = OUTPUT_DIR / "governance_register_profile.json"
OUTPUT_TXT = OUTPUT_DIR / "governance_register_profile.txt"


REGISTERS = {
    "integrated_membership": {
        "path": "stage_6_196_integrated_group_register/integrated_image_membership.csv",
        "fields": [
            "integrated_component",
            "image_id",
            "candidate_group_membership",
            "exact_group_membership",
            "fractured",
            "original_split",
            "clean_split",
            "current_exact_hash_result",
        ],
    },

    "integrated_components": {
        "path": "stage_6_196_integrated_group_register/integrated_component_register.csv",
        "fields": [
            "integrated_component",
            "candidate_group_count",
            "exact_hash_group_count",
            "image_count",
            "image_ids",
            "fractured_values",
            "label_consistency",
            "count_consistency",
            "metadata_conflict_columns",
            "review_status",
            "visual_matches_remain_preliminary",
            "split_assignment_made",
        ],
    },

    "risk_register": {
        "path": "stage_6_202_integrated_risk_reconciliation/master_integrated_risk_register.csv",
        "fields": [
            "integrated_component",
            "fracture_label_conflict",
            "fracture_count_conflict",
            "metadata_conflict",
            "test_split_involved",
            "visual_review_present",
            "identity_confirmation_pending",
            "risk_categories",
            "reconciled_priority",
            "existing_disposition",
            "existing_future_action",
            "dataset_action_authorized",
        ],
    },

    "image_integrity": {
        "path": "stage_6_204_final_integrity_verification/image_integrity_inventory.csv",
        "fields": [
            "image_id",
            "physical_matches",
            "decode_status",
            "decode_error",
            "sha256",
        ],
    },

    "integrity_exceptions": {
        "path": "stage_6_205_final_evaluator_audit_report/integrity_exceptions.csv",
        "fields": [
            "exception_type",
            "stage",
            "image_id",
            "physical_matches",
            "decode_status",
            "fractured",
            "disposition",
        ],
    },

    "clean_exclusions": {
        "path": "stage_6_183_exclusion_provenance/58_clean_excluded_record_details.csv",
        "fields": [
            "image_id",
            "exclusion_type",
            "original_split",
            "clean_split",
            "source_fractured",
            "physical_image_file_count",
            "physical_image_found",
        ],
    },

    "unassigned_records": {
        "path": "stage_6_186_unassigned_split_provenance/15_unassigned_source_metadata_and_current_status.csv",
        "fields": [
            "image_id",
            "fractured",
            "fracture_count",
            "pillow_status",
            "opencv_status",
            "file_sha256",
            "coco_present",
            "coco_annotation_count",
        ],
    },

    "duplicate_groups": {
        "path": "stage_6_188_duplicate_group_split_closure/duplicate_group_split_membership.csv",
        "fields": [
            "duplicate_group",
            "group_size",
            "selected_representative",
            "source_label",
            "group_members",
            "original_split_members",
            "clean_split_members",
            "all_members_same_original_split",
            "all_members_same_clean_split",
        ],
    },

    "final_findings": {
        "path": "stage_6_205_final_evaluator_audit_report/final_findings_register.csv",
        "fields": [
            "finding_id",
            "topic",
            "severity",
            "evidence",
            "interpretation_or_limit",
        ],
    },
}


def load_csv(path):

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


def compact(value, limit=250):

    if value is None:
        return ""

    value = str(value).replace("\n", " ").replace("\r", " ")

    if len(value) > limit:
        return value[:limit] + " ...[truncated]"

    return value


def profile_register(name, definition):

    path = LEGACY_ROOT / definition["path"]

    if not path.is_file():
        raise FileNotFoundError(
            f"Required register missing: {path}"
        )

    rows = load_csv(path)

    if not rows:
        raise ValueError(f"Register is empty: {path}")

    available_fields = list(rows[0].keys())

    expected_fields = definition["fields"]

    missing_fields = [
        field for field in expected_fields
        if field not in available_fields
    ]

    if missing_fields:
        raise ValueError(
            f"{name}: missing expected columns: {missing_fields}"
        )

    field_profiles = {}

    for field in expected_fields:

        values = [
            str(row.get(field, "")).strip()
            for row in rows
        ]

        frequencies = Counter(values)

        field_profiles[field] = {
            "blank_count": sum(not value for value in values),
            "unique_value_count": len(frequencies),
            "value_counts": [
                {
                    "value": compact(value, 120),
                    "count": count,
                }
                for value, count in frequencies.most_common(15)
            ],
        }

    samples = []

    for row in rows[:3]:

        samples.append({
            field: compact(row.get(field, ""))
            for field in expected_fields
        })

    return {
        "file": definition["path"],
        "row_count": len(rows),
        "columns": available_fields,
        "expected_fields_verified": True,
        "field_profiles": field_profiles,
        "sample_records": samples,
    }


def main():

    if not LEGACY_ROOT.is_dir():
        raise FileNotFoundError(
            f"Legacy evidence directory missing: {LEGACY_ROOT}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    profiles = {}

    print("\n========== GOVERNANCE REGISTER PROFILING ==========")

    for name, definition in REGISTERS.items():

        print(f"\nInspecting: {name}")

        profiles[name] = profile_register(name, definition)

        print(
            f"Rows: {profiles[name]['row_count']} | "
            f"Columns: {len(profiles[name]['columns'])}"
        )

    report = {
        "purpose": "Read-only legacy governance register profiling",
        "register_count": len(profiles),
        "registers": profiles,
        "training_approved": False,
        "evaluation_approved": False,
    }

    OUTPUT_JSON.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    lines = [
        "FRACATLAS GOVERNANCE REGISTER PROFILE",
        f"Registers inspected: {len(profiles)}",
        "",
    ]

    for name, profile in profiles.items():

        lines.extend([
            "=" * 65,
            f"REGISTER: {name}",
            f"FILE: {profile['file']}",
            f"ROWS: {profile['row_count']}",
            "",
        ])

        for field, details in profile["field_profiles"].items():

            lines.append(
                f"\nFIELD: {field} "
                f"(blank={details['blank_count']})"
            )

            for item in details["value_counts"]:
                lines.append(
                    f"  {item['value']!r}: {item['count']}"
                )

        lines.append("\nSAMPLE RECORDS:")

        for sample in profile["sample_records"]:
            lines.append(json.dumps(sample, indent=2))

        lines.append("")

    OUTPUT_TXT.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\n========== PROFILING COMPLETE ==========")

    print(f"Registers inspected: {len(profiles)}")

    for name, profile in profiles.items():
        print(
            f"{name}: {profile['row_count']} rows"
        )

    print("\nOutput files:")
    print(OUTPUT_JSON)
    print(OUTPUT_TXT)

    print("\nSTAGE 9 COMPLETE.")


if __name__ == "__main__":

    try:
        main()

    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
