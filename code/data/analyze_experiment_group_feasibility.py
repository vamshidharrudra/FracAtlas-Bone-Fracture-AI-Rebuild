
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "manifests" / "governance_manifest.csv"
)

OUTPUT_GROUPS = (
    PROJECT_ROOT / "data" / "manifests" /
    "experiment_group_feasibility.csv"
)

OUTPUT_JSON = (
    PROJECT_ROOT / "data" / "audit" /
    "experiment_group_feasibility_summary.json"
)

OUTPUT_TXT = (
    PROJECT_ROOT / "data" / "audit" /
    "experiment_group_feasibility_summary.txt"
)


def is_true(value: Any) -> bool:
    return str(value or "").strip().lower() in {
        "true", "1", "yes", "y"
    }


def split_values(value: Any) -> set[str]:
    if not value:
        return set()

    return {
        item.strip()
        for item in str(value).split("|")
        if item.strip()
        and item.strip().upper() not in {
            "NONE",
            "NOT_AVAILABLE_IN_IMAGE_LEVEL_REGISTERS",
            "UNASSIGNED",
            "CONFLICTING_REGISTER_VALUES",
        }
    }


def unique_values(rows: list[dict[str, str]], field: str) -> set[str]:
    return {
        str(row.get(field, "")).strip()
        for row in rows
        if str(row.get(field, "")).strip()
    }


def build_group_record(
    group_id: str,
    rows: list[dict[str, str]],
) -> dict[str, Any]:

    image_ids = sorted({
        row["image_id_normalized"]
        for row in rows
    })

    labels = unique_values(rows, "source_label_value")

    decode_statuses = {
        str(row.get("decode_status", "")).strip().upper()
        for row in rows
    }

    physical_match_values = {
        str(row.get("physical_matches", "")).strip()
        for row in rows
    }

    original_splits = set()
    clean_splits = set()

    for row in rows:
        original_splits.update(
            split_values(row.get("historical_original_split"))
        )
        clean_splits.update(
            split_values(row.get("historical_clean_split"))
        )

    component_ids = unique_values(rows, "integrated_component")
    candidate_group_ids = set()
    exact_group_ids = set()

    for row in rows:
        candidate_group_ids.update(
            split_values(row.get("candidate_group_membership"))
        )
        exact_group_ids.update(
            split_values(row.get("exact_group_membership"))
        )

    label_consistency_values = {
        str(row.get("component_label_consistency", "")).strip().lower()
        for row in rows
        if str(row.get("component_label_consistency", "")).strip()
    }

    count_consistency_values = {
        str(row.get("component_count_consistency", "")).strip().lower()
        for row in rows
        if str(row.get("component_count_consistency", "")).strip()
    }

    label_conflict = (
        len(labels) > 1
        or "false" in label_consistency_values
        or any(is_true(row.get("risk_test_split_involved"))
               and "FRACTURE_LABEL_CONFLICT"
               in str(row.get("risk_categories", ""))
               for row in rows)
        or any(
            "FRACTURE_LABEL_CONFLICT"
            in str(row.get("governance_hold_reasons", ""))
            for row in rows
        )
    )

    fracture_count_conflict = (
        "false" in count_consistency_values
        or any(
            "FRACTURE_COUNT_CONFLICT"
            in str(row.get("governance_hold_reasons", ""))
            for row in rows
        )
    )

    metadata_conflict = any(
        str(row.get("component_metadata_conflict_columns", "")).strip()
        not in {"", "NONE"}
        for row in rows
    ) or any(
        "METADATA_CONFLICT"
        in str(row.get("governance_hold_reasons", ""))
        for row in rows
    )

    test_boundary_review = any(
        is_true(row.get("risk_test_split_involved"))
        for row in rows
    )

    identity_confirmation_pending = any(
        is_true(row.get("risk_identity_confirmation_pending"))
        for row in rows
    )

    visual_match_preliminary = any(
        is_true(row.get("component__visual_matches_remain_preliminary"))
        for row in rows
    )

    technical_image_pass = (
        decode_statuses == {"PASS"}
        and physical_match_values == {"1"}
    )

    historical_split_crossing = len(original_splits) > 1
    clean_split_crossing = len(clean_splits) > 1

    review_reasons = []

    if not technical_image_pass:
        review_reasons.append("TECHNICAL_IMAGE_INTEGRITY_REVIEW")

    if label_conflict:
        review_reasons.append("SOURCE_LABEL_CONFLICT_REVIEW")

    if fracture_count_conflict:
        review_reasons.append("FRACTURE_COUNT_CONFLICT_REVIEW")

    if metadata_conflict:
        review_reasons.append("METADATA_CONFLICT_REVIEW")

    if historical_split_crossing:
        review_reasons.append("CROSSES_HISTORICAL_ORIGINAL_SPLITS")

    if clean_split_crossing:
        review_reasons.append("CROSSES_HISTORICAL_CLEAN_SPLITS")

    if test_boundary_review:
        review_reasons.append("HISTORICAL_TEST_BOUNDARY_REVIEW")

    if identity_confirmation_pending:
        review_reasons.append("IDENTITY_CONFIRMATION_PENDING")

    if visual_match_preliminary:
        review_reasons.append("VISUAL_MATCH_REMAINS_PRELIMINARY")

    if not review_reasons:
        review_reasons.append("NO_FLAGGED_GROUP_RISK_RECORDED_NOT_CLEARANCE")

    # This is an analysis classification, not training authorization.
    if label_conflict:
        group_status = "HOLD_LABEL_CONFLICT_REVIEW"
    elif not technical_image_pass:
        group_status = "HOLD_TECHNICAL_INTEGRITY_REVIEW"
    elif (
        fracture_count_conflict
        or metadata_conflict
        or identity_confirmation_pending
    ):
        group_status = "HOLD_OR_REVIEW_METADATA_AND_IDENTITY"
    elif historical_split_crossing or test_boundary_review:
        group_status = "GROUP_LOCK_REQUIRED_FOR_NEW_SPLIT"
    else:
        group_status = "POTENTIAL_GROUP_PENDING_SPLIT_DESIGN"

    return {
        "experiment_group_id": group_id,
        "group_basis": (
            "INTEGRATED_IMAGE_SIMILARITY_COMPONENT"
            if component_ids
            else "SINGLE_IMAGE_NO_INTEGRATED_COMPONENT"
        ),
        "image_count": len(image_ids),
        "image_ids": "|".join(image_ids),
        "source_labels": "|".join(sorted(labels)),
        "source_label_count": len(labels),
        "decode_statuses": "|".join(sorted(decode_statuses)),
        "physical_match_counts": "|".join(
            sorted(physical_match_values)
        ),
        "all_images_technical_pass": technical_image_pass,
        "integrated_component_ids": "|".join(sorted(component_ids)),
        "candidate_group_ids": "|".join(sorted(candidate_group_ids)),
        "exact_group_ids": "|".join(sorted(exact_group_ids)),
        "historical_original_splits": "|".join(sorted(original_splits)),
        "historical_clean_splits": "|".join(sorted(clean_splits)),
        "crosses_historical_original_splits": historical_split_crossing,
        "crosses_historical_clean_splits": clean_split_crossing,
        "source_label_conflict": label_conflict,
        "fracture_count_conflict": fracture_count_conflict,
        "metadata_conflict": metadata_conflict,
        "historical_test_boundary_review": test_boundary_review,
        "identity_confirmation_pending": identity_confirmation_pending,
        "visual_match_preliminary": visual_match_preliminary,
        "group_review_reasons": "|".join(review_reasons),
        "group_feasibility_status": group_status,
        "new_split_assignment": "NOT_ASSIGNED",
        "patient_or_exam_identity_established": False,
        "training_authorized": False,
    }


def main() -> None:
    print("=" * 72)
    print("EXPERIMENT GROUP FEASIBILITY ANALYSIS")
    print("NO NEW SPLITS — NO TRAINING — READ-ONLY INPUT")
    print("=" * 72)

    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(
            f"Governance manifest not found: {MANIFEST_PATH}"
        )

    for output in (OUTPUT_GROUPS, OUTPUT_JSON, OUTPUT_TXT):
        if output.exists():
            raise FileExistsError(
                "Refusing to overwrite existing output: "
                f"{output}"
            )

    with MANIFEST_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        reader = csv.DictReader(handle)
        manifest_columns = reader.fieldnames or []
        manifest_rows = list(reader)

    required_columns = {
        "image_id_normalized",
        "source_label_value",
        "decode_status",
        "physical_matches",
        "integrated_component",
        "historical_original_split",
        "historical_clean_split",
        "risk_test_split_involved",
        "risk_identity_confirmation_pending",
        "governance_hold_reasons",
    }

    missing_columns = required_columns - set(manifest_columns)

    if missing_columns:
        raise ValueError(
            f"Manifest is missing required fields: {sorted(missing_columns)}"
        )

    if not manifest_rows:
        raise ValueError("Manifest contains no records.")

    # Each image is assigned to exactly one analysis group:
    # its integrated component, or an image-level singleton.
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    seen_image_ids = set()

    for row in manifest_rows:
        image_id = str(
            row.get("image_id_normalized", "")
        ).strip()

        if not image_id:
            raise ValueError("Blank normalized image ID in manifest.")

        if image_id in seen_image_ids:
            raise ValueError(
                f"Duplicate image ID in manifest: {image_id}"
            )

        seen_image_ids.add(image_id)

        component = str(
            row.get("integrated_component", "")
        ).strip()

        group_id = (
            component
            if component
            else f"SINGLE_IMAGE::{image_id}"
        )

        grouped[group_id].append(row)

    group_rows = []

    for group_id, rows in sorted(grouped.items()):
        group_rows.append(
            build_group_record(group_id, rows)
        )

    total_grouped_images = sum(
        int(row["image_count"])
        for row in group_rows
    )

    if total_grouped_images != len(manifest_rows):
        raise RuntimeError(
            "Group membership count does not match manifest row count."
        )

    if len(seen_image_ids) != len(manifest_rows):
        raise RuntimeError(
            "Manifest image-ID uniqueness validation failed."
        )

    # Summary statistics.
    group_status_counts = Counter(
        row["group_feasibility_status"]
        for row in group_rows
    )

    source_label_counts = Counter(
        row["source_label_value"]
        for row in manifest_rows
    )

    decode_counts = Counter(
        row["decode_status"]
        for row in manifest_rows
    )

    group_basis_counts = Counter(
        row["group_basis"]
        for row in group_rows
    )

    component_group_rows = [
        row for row in group_rows
        if row["group_basis"] == "INTEGRATED_IMAGE_SIMILARITY_COMPONENT"
    ]

    summary = {
        "status": "COMPLETED",
        "source_manifest": str(MANIFEST_PATH),
        "source_manifest_rows": len(manifest_rows),
        "unique_source_image_ids": len(seen_image_ids),
        "experiment_group_count": len(group_rows),
        "grouped_image_count": total_grouped_images,
        "group_basis_counts": dict(group_basis_counts),
        "source_label_distribution": dict(source_label_counts),
        "image_decode_status_distribution": dict(decode_counts),
        "group_feasibility_status_counts": dict(group_status_counts),
        "integrated_component_group_count": len(component_group_rows),
        "integrated_component_image_count": sum(
            int(row["image_count"])
            for row in component_group_rows
        ),
        "groups_with_multiple_images": sum(
            int(row["image_count"]) > 1
            for row in group_rows
        ),
        "groups_crossing_historical_original_splits": sum(
            row["crosses_historical_original_splits"]
            for row in group_rows
        ),
        "groups_crossing_historical_clean_splits": sum(
            row["crosses_historical_clean_splits"]
            for row in group_rows
        ),
        "groups_with_source_label_conflict": sum(
            row["source_label_conflict"]
            for row in group_rows
        ),
        "groups_with_fracture_count_conflict": sum(
            row["fracture_count_conflict"]
            for row in group_rows
        ),
        "groups_with_metadata_conflict": sum(
            row["metadata_conflict"]
            for row in group_rows
        ),
        "groups_with_historical_test_boundary_review": sum(
            row["historical_test_boundary_review"]
            for row in group_rows
        ),
        "groups_with_identity_confirmation_pending": sum(
            row["identity_confirmation_pending"]
            for row in group_rows
        ),
        "new_split_assignment_performed": False,
        "training_performed": False,
        "training_authorized": False,
        "patient_or_exam_independence_established": False,
        "interpretation": [
            "Integrated components are used as conservative image-similarity "
            "groups, not confirmed patient or examination groups.",
            "Images without an integrated component are represented as "
            "single-image groups; this does not establish patient independence.",
            "Historical split membership is evidence for review only and "
            "is not reused as a new experiment split.",
            "The 719-row fractured-only subset is not treated as a complete "
            "binary-classification split.",
            "No group has been assigned to a new train, validation or test "
            "partition.",
            "A group with no flagged risk is not thereby cleared for training.",
        ],
        "outputs": {
            "group_feasibility_csv": str(OUTPUT_GROUPS),
            "summary_json": str(OUTPUT_JSON),
            "summary_text": str(OUTPUT_TXT),
        },
    }

    OUTPUT_GROUPS.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    # Write group-level CSV.
    group_columns = list(group_rows[0].keys())

    with OUTPUT_GROUPS.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=group_columns,
        )
        writer.writeheader()
        writer.writerows(group_rows)

    OUTPUT_JSON.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = [
        "EXPERIMENT GROUP FEASIBILITY ANALYSIS",
        "=" * 68,
        "Status: COMPLETED",
        "New splits assigned: NO",
        "Training performed: NO",
        "Training authorized: NO",
        "Patient/exam independence established: NO",
        "",
        f"Manifest images: {len(manifest_rows)}",
        f"Unique image IDs: {len(seen_image_ids)}",
        f"Analysis groups: {len(group_rows)}",
        f"Grouped images: {total_grouped_images}",
        f"Group basis counts: {dict(group_basis_counts)}",
        f"Source label distribution: {dict(source_label_counts)}",
        f"Image decode distribution: {dict(decode_counts)}",
        "",
        "Group feasibility statuses:",
        json.dumps(dict(group_status_counts), indent=2),
        "",
        f"Groups crossing original historical splits: "
        f"{summary['groups_crossing_historical_original_splits']}",
        f"Groups crossing clean historical splits: "
        f"{summary['groups_crossing_historical_clean_splits']}",
        f"Groups with label conflict: "
        f"{summary['groups_with_source_label_conflict']}",
        f"Groups with fracture-count conflict: "
        f"{summary['groups_with_fracture_count_conflict']}",
        f"Groups with metadata conflict: "
        f"{summary['groups_with_metadata_conflict']}",
        f"Groups with test-boundary review: "
        f"{summary['groups_with_historical_test_boundary_review']}",
        f"Groups with identity confirmation pending: "
        f"{summary['groups_with_identity_confirmation_pending']}",
        "",
        "Interpretation:",
        *[f"- {item}" for item in summary["interpretation"]],
        "",
        "Outputs:",
        str(OUTPUT_GROUPS),
        str(OUTPUT_JSON),
        str(OUTPUT_TXT),
    ]

    OUTPUT_TXT.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("GROUP FEASIBILITY ANALYSIS COMPLETED")
    print("=" * 72)
    print(f"Manifest images: {len(manifest_rows)}")
    print(f"Unique image IDs: {len(seen_image_ids)}")
    print(f"Analysis groups: {len(group_rows)}")
    print(f"Group basis: {dict(group_basis_counts)}")
    print(f"Group feasibility: {dict(group_status_counts)}")
    print(
        "Groups crossing original historical splits: "
        f"{summary['groups_crossing_historical_original_splits']}"
    )
    print(
        "Groups with label conflicts: "
        f"{summary['groups_with_source_label_conflict']}"
    )
    print("New splits assigned: NO")
    print("Training performed: NO")
    print("\nCreated:")
    print(OUTPUT_GROUPS)
    print(OUTPUT_JSON)
    print(OUTPUT_TXT)


if __name__ == "__main__":
    main()
