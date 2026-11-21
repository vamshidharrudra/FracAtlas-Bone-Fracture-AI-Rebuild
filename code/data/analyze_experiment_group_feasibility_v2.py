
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
    "experiment_group_feasibility_v2.csv"
)

OUTPUT_BALANCE = (
    PROJECT_ROOT / "data" / "manifests" /
    "experiment_group_class_balance_v2.csv"
)

OUTPUT_JSON = (
    PROJECT_ROOT / "data" / "audit" /
    "experiment_group_feasibility_v2_summary.json"
)

OUTPUT_TXT = (
    PROJECT_ROOT / "data" / "audit" /
    "experiment_group_feasibility_v2_summary.txt"
)


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []

        if not columns:
            raise ValueError(f"No header row found: {path}")

        return columns, list(reader)


def truthy(value: Any) -> bool:
    return str(value or "").strip().lower() in {
        "true", "1", "yes", "y"
    }


def split_values(value: Any) -> set[str]:
    ignored = {
        "",
        "NONE",
        "UNASSIGNED",
        "NOT_AVAILABLE_IN_IMAGE_LEVEL_REGISTERS",
        "CONFLICTING_REGISTER_VALUES",
    }

    return {
        item.strip()
        for item in str(value or "").split("|")
        if item.strip().upper() not in ignored
    }


def group_class_category(labels: set[str]) -> str:
    if not labels:
        return "NO_SOURCE_LABEL"

    unexpected = labels - {"0", "1"}

    if unexpected:
        return "UNKNOWN_OR_UNEXPECTED_LABEL"

    if labels == {"0"}:
        return "NON_FRACTURED_ONLY_GROUP"

    if labels == {"1"}:
        return "FRACTURED_ONLY_GROUP"

    if labels == {"0", "1"}:
        return "MIXED_LABEL_GROUP_REQUIRES_REVIEW"

    return "NO_SOURCE_LABEL"


def main() -> None:
    print("=" * 76)
    print("CORRECTED EXPERIMENT GROUP FEASIBILITY ANALYSIS — V2")
    print("ALL IMAGE-LEVEL GOVERNANCE HOLDS INCLUDED")
    print("NO NEW SPLITS — NO TRAINING — READ-ONLY INPUT")
    print("=" * 76)

    for output in (
        OUTPUT_GROUPS,
        OUTPUT_BALANCE,
        OUTPUT_JSON,
        OUTPUT_TXT,
    ):
        if output.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing output: {output}"
            )

    manifest_columns, manifest_rows = read_csv(MANIFEST_PATH)

    required = {
        "image_id_normalized",
        "source_label_value",
        "integrated_component",
        "decode_status",
        "physical_matches",
        "integrity_exception_count",
        "historical_clean_exclusion",
        "historical_original_split_unassigned",
        "historical_original_split",
        "historical_clean_split",
        "governance_review_status",
        "governance_hold_reasons",
        "component_label_consistency",
        "component_count_consistency",
        "component_metadata_conflict_columns",
        "risk_test_split_involved",
        "risk_identity_confirmation_pending",
    }

    missing = required - set(manifest_columns)

    if missing:
        raise ValueError(
            f"Manifest is missing required columns: {sorted(missing)}"
        )

    if not manifest_rows:
        raise ValueError("Manifest contains no rows.")

    # Group every source image exactly once.
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    seen_ids = set()

    for row in manifest_rows:
        image_id = str(
            row.get("image_id_normalized", "")
        ).strip().casefold()

        if not image_id:
            raise ValueError("Blank normalized image ID.")

        if image_id in seen_ids:
            raise ValueError(
                f"Duplicate image ID in manifest: {image_id}"
            )

        seen_ids.add(image_id)

        component = str(
            row.get("integrated_component", "")
        ).strip()

        group_id = (
            component
            if component
            else f"SINGLE_IMAGE::{image_id}"
        )

        groups[group_id].append(row)

    group_results = []
    balance_results = []

    status_counts = Counter()
    class_group_counts = Counter()
    class_image_counts = Counter()
    original_crossing_counts = Counter()
    clean_crossing_counts = Counter()
    test_boundary_counts = Counter()
    hold_reason_group_counts = Counter()
    group_size_counts = Counter()
    governance_review_group_counts = Counter()

    # Raw manifest-level review statuses are retained and checked.
    for group_id, rows in sorted(groups.items()):
        image_ids = sorted({
            str(row["image_id_normalized"]).strip().casefold()
            for row in rows
        })

        labels = {
            str(row.get("source_label_value", "")).strip()
            for row in rows
        }

        class_category = group_class_category(labels)

        decode_statuses = {
            str(row.get("decode_status", "")).strip().upper()
            for row in rows
        }

        physical_match_values = {
            str(row.get("physical_matches", "")).strip()
            for row in rows
        }

        exception_count = sum(
            int(row.get("integrity_exception_count") or 0)
            for row in rows
        )

        technical_pass = (
            decode_statuses == {"PASS"}
            and physical_match_values == {"1"}
            and exception_count == 0
        )

        original_splits = set()
        clean_splits = set()

        for row in rows:
            original_splits.update(
                split_values(row.get("historical_original_split"))
            )
            clean_splits.update(
                split_values(row.get("historical_clean_split"))
            )

        crosses_original = len(original_splits) > 1
        crosses_clean = len(clean_splits) > 1

        test_boundary = any(
            truthy(row.get("risk_test_split_involved"))
            for row in rows
        )

        label_conflict = (
            len(labels) > 1
            or any(
                str(row.get("component_label_consistency", "")).lower()
                == "false"
                for row in rows
            )
            or any(
                "FRACTURE_LABEL_CONFLICT"
                in str(row.get("governance_hold_reasons", ""))
                for row in rows
            )
        )

        count_conflict = (
            any(
                str(row.get("component_count_consistency", "")).lower()
                == "false"
                for row in rows
            )
            or any(
                "FRACTURE_COUNT_CONFLICT"
                in str(row.get("governance_hold_reasons", ""))
                for row in rows
            )
        )

        metadata_conflict = (
            any(
                str(
                    row.get("component_metadata_conflict_columns", "")
                ).strip() not in {"", "NONE"}
                for row in rows
            )
            or any(
                "METADATA_CONFLICT"
                in str(row.get("governance_hold_reasons", ""))
                for row in rows
            )
        )

        identity_pending = any(
            truthy(row.get("risk_identity_confirmation_pending"))
            for row in rows
        )

        clean_excluded = any(
            str(row.get("historical_clean_exclusion", "")).upper()
            == "YES"
            for row in rows
        )

        original_unassigned = any(
            str(
                row.get("historical_original_split_unassigned", "")
            ).upper() == "YES"
            for row in rows
        )

        # Aggregate every image-level hold reason.
        all_hold_reasons = set()

        for row in rows:
            for reason in str(
                row.get("governance_hold_reasons", "")
            ).split("|"):
                reason = reason.strip()

                if reason and not reason.startswith(
                    "NO_FLAGGED_RISK_RECORDED"
                ):
                    all_hold_reasons.add(reason)

        has_manifest_review = any(
            str(row.get("governance_review_status", "")).strip()
            == "REVIEW_OR_HOLD_REQUIRED"
            for row in rows
        )

        # Detect governance review signals not otherwise classified.
        classified_prefixes = (
            "FRACTURE_LABEL_CONFLICT",
            "COMPONENT_LABEL_CONSISTENCY_CONFLICT",
            "STRICT_DECODE_FAILURE",
            "PHYSICAL_MATCH_COUNT_NOT_EQUAL_TO_ONE",
            "INTEGRITY_EXCEPTION:",
            "FRACTURE_COUNT_CONFLICT",
            "COMPONENT_FRACTURE_COUNT_CONFLICT",
            "METADATA_CONFLICT",
            "COMPONENT_METADATA_CONFLICT",
            "IDENTITY_CONFIRMATION_PENDING",
            "TEST_SPLIT_BOUNDARY_REVIEW",
            "CROSS_SPLIT_REVIEW_REQUIRED",
            "HISTORICAL_CLEAN_SPLIT_EXCLUSION",
            "UNASSIGNED_FROM_HISTORICAL_ORIGINAL_SPLIT",
            "VISUAL_MATCHES_REMAIN_PRELIMINARY",
            "VISUAL_REVIEW_PRESENT",
        )

        other_hold_reasons = sorted(
            reason
            for reason in all_hold_reasons
            if not reason.startswith(classified_prefixes)
        )

        if label_conflict:
            status = "HOLD_SOURCE_LABEL_CONFLICT"

        elif not technical_pass:
            status = "HOLD_TECHNICAL_INTEGRITY"

        elif count_conflict:
            status = "HOLD_FRACTURE_COUNT_CONFLICT"

        elif metadata_conflict or identity_pending:
            status = "HOLD_METADATA_OR_IDENTITY_REVIEW"

        elif clean_excluded:
            status = "HOLD_HISTORICAL_CLEAN_EXCLUSION"

        elif original_unassigned:
            status = "HOLD_ORIGINAL_SPLIT_UNASSIGNED"

        elif other_hold_reasons or has_manifest_review:
            status = "HOLD_OTHER_GOVERNANCE_REVIEW"

        elif crosses_original or crosses_clean or test_boundary:
            status = "GROUP_LOCK_REQUIRED_FOR_NEW_SPLIT"

        else:
            status = (
                "POTENTIAL_GROUP_PENDING_SPLIT_DESIGN_NOT_CLEARANCE"
            )

        reasons = []

        if label_conflict:
            reasons.append("SOURCE_LABEL_CONFLICT")

        if not technical_pass:
            reasons.append("TECHNICAL_INTEGRITY_NOT_PASS")

        if count_conflict:
            reasons.append("FRACTURE_COUNT_CONFLICT")

        if metadata_conflict:
            reasons.append("METADATA_CONFLICT")

        if identity_pending:
            reasons.append("IDENTITY_CONFIRMATION_PENDING")

        if clean_excluded:
            reasons.append("HISTORICAL_CLEAN_SPLIT_EXCLUSION")

        if original_unassigned:
            reasons.append("ORIGINAL_SPLIT_UNASSIGNED")

        if crosses_original:
            reasons.append("CROSSES_HISTORICAL_ORIGINAL_SPLITS")

        if crosses_clean:
            reasons.append("CROSSES_HISTORICAL_CLEAN_SPLITS")

        if test_boundary:
            reasons.append("HISTORICAL_TEST_BOUNDARY_REVIEW")

        if other_hold_reasons:
            reasons.append("OTHER_MANIFEST_HOLD_REASON")

        if has_manifest_review:
            reasons.append("IMAGE_LEVEL_GOVERNANCE_REVIEW_REQUIRED")

        if not reasons:
            reasons.append("NO_FLAGGED_HOLD_FOUND_NOT_CLEARANCE")

        reasons = sorted(set(reasons))

        candidate_ids = set()
        exact_ids = set()

        for row in rows:
            candidate_ids.update(
                split_values(row.get("candidate_group_membership"))
            )
            exact_ids.update(
                split_values(row.get("exact_group_membership"))
            )

        feasibility_row = {
            "experiment_group_id": group_id,
            "group_basis": (
                "INTEGRATED_IMAGE_SIMILARITY_COMPONENT"
                if not group_id.startswith("SINGLE_IMAGE::")
                else "SINGLE_IMAGE_NO_INTEGRATED_COMPONENT"
            ),
            "image_count": len(image_ids),
            "image_ids": "|".join(image_ids),
            "source_labels": "|".join(sorted(labels)),
            "group_class_category": class_category,
            "decode_statuses": "|".join(sorted(decode_statuses)),
            "physical_match_counts": "|".join(
                sorted(physical_match_values)
            ),
            "image_integrity_exception_rows": exception_count,
            "all_images_technical_pass": technical_pass,
            "candidate_group_ids": "|".join(sorted(candidate_ids)),
            "exact_group_ids": "|".join(sorted(exact_ids)),
            "historical_original_splits": "|".join(
                sorted(original_splits)
            ),
            "historical_clean_splits": "|".join(
                sorted(clean_splits)
            ),
            "crosses_historical_original_splits": crosses_original,
            "crosses_historical_clean_splits": crosses_clean,
            "historical_test_boundary_review": test_boundary,
            "source_label_conflict": label_conflict,
            "fracture_count_conflict": count_conflict,
            "metadata_conflict": metadata_conflict,
            "identity_confirmation_pending": identity_pending,
            "historical_clean_exclusion_present": clean_excluded,
            "original_split_unassigned_present": original_unassigned,
            "image_level_governance_review_present": has_manifest_review,
            "other_unclassified_hold_reasons": "|".join(
                other_hold_reasons
            ),
            "group_review_reasons": "|".join(reasons),
            "group_feasibility_status": status,
            "new_split_assignment": "NOT_ASSIGNED",
            "training_authorized": "False",
            "patient_or_exam_identity_established": "False",
        }

        feasibility_row["non_fractured_image_count"] = sum(
            str(row.get("source_label_value", "")).strip() == "0"
            for row in rows
        )
        feasibility_row["fractured_image_count"] = sum(
            str(row.get("source_label_value", "")).strip() == "1"
            for row in rows
        )

        group_results.append(feasibility_row)

        # Dedicated class-balance row.
        balance_results.append({
            "experiment_group_id": group_id,
            "image_count": len(image_ids),
            "image_ids": "|".join(image_ids),
            "non_fractured_image_count": (
                feasibility_row["non_fractured_image_count"]
            ),
            "fractured_image_count": (
                feasibility_row["fractured_image_count"]
            ),
            "group_class_category": class_category,
            "group_feasibility_status": status,
            "all_images_technical_pass": technical_pass,
            "crosses_historical_original_splits": crosses_original,
            "crosses_historical_clean_splits": crosses_clean,
            "historical_test_boundary_review": test_boundary,
            "historical_clean_exclusion_present": clean_excluded,
            "original_split_unassigned_present": original_unassigned,
            "image_level_governance_review_present": has_manifest_review,
            "group_review_reasons": "|".join(reasons),
            "new_split_assignment": "NOT_ASSIGNED",
            "training_authorized": "False",
        })

        status_counts[status] += 1
        class_group_counts[class_category] += 1
        group_size_counts[str(len(image_ids))] += 1

        class_image_counts.update(
            row.get("source_label_value", "").strip()
            for row in rows
        )

        if crosses_original:
            original_crossing_counts["crosses"] += 1

        if crosses_clean:
            clean_crossing_counts["crosses"] += 1

        if test_boundary:
            test_boundary_counts["involved"] += 1

        if has_manifest_review:
            governance_review_group_counts["review_required"] += 1

        for reason in reasons:
            hold_reason_group_counts[reason] += 1

    grouped_images = sum(
        int(row["image_count"])
        for row in group_results
    )

    if grouped_images != len(manifest_rows):
        raise RuntimeError(
            f"Grouped image count {grouped_images} "
            f"does not match manifest rows {len(manifest_rows)}."
        )

    potential_groups = [
        row for row in group_results
        if row["group_feasibility_status"]
        == "POTENTIAL_GROUP_PENDING_SPLIT_DESIGN_NOT_CLEARANCE"
    ]

    group_lock_groups = [
        row for row in group_results
        if row["group_feasibility_status"]
        == "GROUP_LOCK_REQUIRED_FOR_NEW_SPLIT"
    ]

    summary = {
        "status": "COMPLETED",
        "analysis_version": "V2_ALL_MANIFEST_HOLDS",
        "previous_report_superseded_for_feasibility_interpretation": (
            "experiment_group_feasibility.csv"
        ),
        "manifest_rows": len(manifest_rows),
        "unique_manifest_image_ids": len(seen_ids),
        "analysis_groups": len(group_results),
        "grouped_image_count": grouped_images,
        "group_feasibility_status_counts": dict(status_counts),
        "group_class_category_counts": dict(class_group_counts),
        "image_class_counts": dict(class_image_counts),
        "group_size_distribution": dict(group_size_counts),
        "groups_crossing_original_splits": (
            original_crossing_counts["crosses"]
        ),
        "groups_crossing_clean_splits": clean_crossing_counts["crosses"],
        "groups_with_test_boundary_review": test_boundary_counts["involved"],
        "groups_with_image_level_governance_review": (
            governance_review_group_counts["review_required"]
        ),
        "groups_with_historical_clean_exclusion": sum(
            row["historical_clean_exclusion_present"]
            for row in group_results
        ),
        "groups_with_original_split_unassigned_records": sum(
            row["original_split_unassigned_present"]
            for row in group_results
        ),
        "groups_requiring_group_lock_for_new_split": len(
            group_lock_groups
        ),
        "potential_groups_pending_split_design_not_clearance": len(
            potential_groups
        ),
        "potential_group_class_counts": dict(Counter(
            row["group_class_category"]
            for row in potential_groups
        )),
        "potential_group_image_class_counts": {
            "0": sum(
                int(row["non_fractured_image_count"])
                for row in potential_groups
            ),
            "1": sum(
                int(row["fractured_image_count"])
                for row in potential_groups
            ),
        },
        "hold_reason_group_counts": dict(hold_reason_group_counts),
        "new_split_assignment_performed": False,
        "training_performed": False,
        "training_authorized": False,
        "patient_or_exam_independence_established": False,
        "interpretation": [
            "V2 incorporates image-level governance review states, "
            "historical clean exclusions, original-split unassigned "
            "records, integrity exceptions and group-level risk flags.",
            "The previous feasibility report did not explicitly include "
            "all member-level holds and must not be used to estimate "
            "eligible group counts.",
            "GROUP_LOCK_REQUIRED_FOR_NEW_SPLIT means all members must "
            "remain together if a new split is later approved; it is "
            "not itself a clearance.",
            "POTENTIAL_GROUP_PENDING_SPLIT_DESIGN_NOT_CLEARANCE is "
            "not training authorization.",
            "Singleton groups do not establish patient or examination "
            "independence.",
            "No source labels, files, annotations or historical splits "
            "were changed.",
        ],
        "outputs": {
            "group_feasibility_csv": str(OUTPUT_GROUPS),
            "group_class_balance_csv": str(OUTPUT_BALANCE),
            "summary_json": str(OUTPUT_JSON),
            "summary_text": str(OUTPUT_TXT),
        },
    }

    OUTPUT_GROUPS.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            raise ValueError(f"Refusing to write empty result: {path}")

        with path.open(
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=list(rows[0].keys()),
            )
            writer.writeheader()
            writer.writerows(rows)

    write_csv(OUTPUT_GROUPS, group_results)
    write_csv(OUTPUT_BALANCE, balance_results)

    OUTPUT_JSON.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = [
        "CORRECTED EXPERIMENT GROUP FEASIBILITY ANALYSIS — V2",
        "=" * 72,
        "Status: COMPLETED",
        "All manifest-level holds included: YES",
        "New splits assigned: NO",
        "Training performed: NO",
        "Training authorized: NO",
        "",
        f"Manifest images: {len(manifest_rows)}",
        f"Analysis groups: {len(group_results)}",
        f"Grouped images: {grouped_images}",
        "",
        "Group feasibility status counts:",
        json.dumps(dict(status_counts), indent=2),
        "",
        "Group class categories:",
        json.dumps(dict(class_group_counts), indent=2),
        "",
        f"Groups crossing historical original splits: "
        f"{original_crossing_counts['crosses']}",
        f"Groups crossing historical clean splits: "
        f"{clean_crossing_counts['crosses']}",
        f"Groups with test-boundary review: "
        f"{test_boundary_counts['involved']}",
        f"Groups with member-level governance review: "
        f"{governance_review_group_counts['review_required']}",
        f"Groups with historical clean exclusions: "
        f"{summary['groups_with_historical_clean_exclusion']}",
        f"Groups with unassigned records: "
        f"{summary['groups_with_original_split_unassigned_records']}",
        "",
        "Potential groups pending split design (not clearance):",
        f"{len(potential_groups)}",
        json.dumps(
            summary["potential_group_class_counts"],
            indent=2,
        ),
        "",
        "Potential group image class counts:",
        json.dumps(
            summary["potential_group_image_class_counts"],
            indent=2,
        ),
        "",
        "Hold reasons across groups:",
        json.dumps(dict(hold_reason_group_counts), indent=2),
        "",
        "Interpretation:",
        *[f"- {item}" for item in summary["interpretation"]],
        "",
        "Outputs:",
        str(OUTPUT_GROUPS),
        str(OUTPUT_BALANCE),
        str(OUTPUT_JSON),
        str(OUTPUT_TXT),
    ]

    OUTPUT_TXT.write_text("\n".join(lines), encoding="utf-8")

    print("\n" + "=" * 76)
    print("CORRECTED GROUP FEASIBILITY ANALYSIS V2 COMPLETED")
    print("=" * 76)
    print(f"Manifest images: {len(manifest_rows)}")
    print(f"Analysis groups: {len(group_results)}")
    print(f"Grouped images: {grouped_images}")
    print(f"Group statuses: {dict(status_counts)}")
    print(f"Group classes: {dict(class_group_counts)}")
    print(
        "Groups crossing original splits: "
        f"{original_crossing_counts['crosses']}"
    )
    print(
        "Groups with member-level governance review: "
        f"{governance_review_group_counts['review_required']}"
    )
    print(
        "Groups with clean exclusions: "
        f"{summary['groups_with_historical_clean_exclusion']}"
    )
    print(
        "Groups with unassigned records: "
        f"{summary['groups_with_original_split_unassigned_records']}"
    )
    print(
        "Potential groups (not clearance): "
        f"{len(potential_groups)}"
    )
    print("New splits assigned: NO")
    print("Training performed: NO")

    print("\nCreated:")
    print(OUTPUT_GROUPS)
    print(OUTPUT_BALANCE)
    print(OUTPUT_JSON)
    print(OUTPUT_TXT)


if __name__ == "__main__":
    main()
