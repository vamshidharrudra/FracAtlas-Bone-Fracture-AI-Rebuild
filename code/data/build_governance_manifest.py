
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


# ------------------------------------------------------------
# PROJECT CONFIGURATION
# ------------------------------------------------------------

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))

from config.settings import DATASET_CSV, DATASET_ROOT, AUDIT_DIR, MANIFEST_DIR


LEGACY_ROOT = AUDIT_DIR / "legacy_reference"

REGISTER_FILES = {
    "membership": (
        "stage_6_196_integrated_group_register/"
        "integrated_image_membership.csv"
    ),
    "components": (
        "stage_6_196_integrated_group_register/"
        "integrated_component_register.csv"
    ),
    "risk": (
        "stage_6_202_integrated_risk_reconciliation/"
        "master_integrated_risk_register.csv"
    ),
    "integrity": (
        "stage_6_204_final_integrity_verification/"
        "image_integrity_inventory.csv"
    ),
    "exceptions": (
        "stage_6_205_final_evaluator_audit_report/"
        "integrity_exceptions.csv"
    ),
    "clean_exclusions": (
        "stage_6_183_exclusion_provenance/"
        "58_clean_excluded_record_details.csv"
    ),
    "unassigned": (
        "stage_6_186_unassigned_split_provenance/"
        "15_unassigned_source_metadata_and_current_status.csv"
    ),
    "duplicate_groups": (
        "stage_6_188_duplicate_group_split_closure/"
        "duplicate_group_split_membership.csv"
    ),
    "final_findings": (
        "stage_6_205_final_evaluator_audit_report/"
        "final_findings_register.csv"
    ),
}

FRACTURED_SUBSET_FILES = {
    "train": DATASET_ROOT / "Utilities" / "Fracture Split" / "train.csv",
    "valid": DATASET_ROOT / "Utilities" / "Fracture Split" / "valid.csv",
    "test": DATASET_ROOT / "Utilities" / "Fracture Split" / "test.csv",
}

OUTPUT_MANIFEST = MANIFEST_DIR / "governance_manifest.csv"
OUTPUT_SUMMARY_JSON = AUDIT_DIR / "governance_manifest_summary.json"
OUTPUT_SUMMARY_TXT = AUDIT_DIR / "governance_manifest_summary.txt"
OUTPUT_NON_IMAGE_EXCEPTIONS = (
    AUDIT_DIR / "non_image_integrity_exceptions.csv"
)


# ------------------------------------------------------------
# GENERAL HELPERS
# ------------------------------------------------------------

ID_HEADERS = {
    "id",
    "image",
    "imageid",
    "filename",
    "imagename",
}

LABEL_HEADERS = {
    "fractured",
    "label",
    "class",
    "fracture",
    "isfractured",
}


def normalize_header(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.strip().lower())


def normalize_image_id(value: Any) -> str:
    """Normalize an image identifier for joins without changing source data."""
    if value is None:
        return ""

    text = str(value).strip().replace("\\", "/")
    text = text.split("/")[-1]
    text = re.sub(r"\.[^.]+$", "", text)

    return text.casefold()


def truthy(value: Any) -> bool:
    return str(value or "").strip().lower() in {
        "true", "1", "yes", "y"
    }


def json_compact(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a CSV without changing it."""
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV is missing: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)

        if not reader.fieldnames:
            raise ValueError(f"CSV has no header row: {path}")

        columns = list(reader.fieldnames)
        rows = list(reader)

    return columns, rows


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


def require_column(
    columns: list[str],
    accepted_names: set[str],
    description: str,
    source_name: str,
) -> str:
    column = find_column(columns, accepted_names)

    if column is None:
        raise ValueError(
            f"Could not identify {description} in {source_name}. "
            f"Available columns: {columns}"
        )

    return column


def unique_image_index(
    rows: list[dict[str, str]],
    id_column: str,
    source_name: str,
) -> dict[str, dict[str, str]]:
    """Create an image-ID index and reject ambiguous duplicate keys."""
    result: dict[str, dict[str, str]] = {}
    duplicates = Counter()

    for row in rows:
        image_id = normalize_image_id(row.get(id_column))

        if not image_id:
            continue

        duplicates[image_id] += 1

        if image_id not in result:
            result[image_id] = row

    repeated = {
        image_id: count
        for image_id, count in duplicates.items()
        if count > 1
    }

    if repeated:
        sample = dict(list(repeated.items())[:20])
        raise ValueError(
            f"Duplicate normalized image IDs in {source_name}: {sample}"
        )

    return result


def unique_component_index(
    rows: list[dict[str, str]],
    source_name: str,
) -> dict[str, dict[str, str]]:
    result = {}

    for row in rows:
        component = str(row.get("integrated_component", "")).strip()

        if not component:
            raise ValueError(
                f"Blank integrated_component in {source_name}"
            )

        if component in result:
            raise ValueError(
                f"Duplicate component {component} in {source_name}"
            )

        result[component] = row

    return result


def prefixed_record(
    prefix: str,
    columns: list[str],
    record: dict[str, str] | None,
) -> dict[str, Any]:
    """Preserve a source record's original fields with a clear prefix."""
    record = record or {}

    return {
        f"{prefix}{column}": record.get(column, "")
        for column in columns
    }


# ------------------------------------------------------------
# LOAD SOURCE DATA AND AUDIT REGISTERS
# ------------------------------------------------------------

def load_inputs() -> dict[str, Any]:
    print("\nLoading original source CSV...")
    source_columns, source_rows = read_csv(DATASET_CSV)

    source_id_column = require_column(
        source_columns,
        ID_HEADERS,
        "source image ID column",
        str(DATASET_CSV),
    )

    source_label_column = require_column(
        source_columns,
        LABEL_HEADERS,
        "source fracture-label column",
        str(DATASET_CSV),
    )

    source_by_id = unique_image_index(
        source_rows,
        source_id_column,
        "original dataset.csv",
    )

    if len(source_by_id) != len(source_rows):
        raise ValueError(
            "Some source rows have blank image IDs. "
            "Manifest construction stopped."
        )

    print(f"Source records: {len(source_rows)}")
    print(f"Unique normalized source IDs: {len(source_by_id)}")
    print(f"Source ID column: {source_id_column}")
    print(f"Source label column: {source_label_column}")

    registers = {}
    register_columns = {}
    register_paths = {}

    for name, relative_path in REGISTER_FILES.items():
        path = LEGACY_ROOT / relative_path
        columns, rows = read_csv(path)

        registers[name] = rows
        register_columns[name] = columns
        register_paths[name] = path

        print(f"Loaded {name}: {len(rows)} rows")

    return {
        "source_columns": source_columns,
        "source_rows": source_rows,
        "source_id_column": source_id_column,
        "source_label_column": source_label_column,
        "source_by_id": source_by_id,
        "registers": registers,
        "register_columns": register_columns,
        "register_paths": register_paths,
    }


# ------------------------------------------------------------
# VALIDATE REGISTER JOINS
# ------------------------------------------------------------

def build_indexes(inputs: dict[str, Any]) -> dict[str, Any]:
    source_by_id = inputs["source_by_id"]
    registers = inputs["registers"]

    # Image-level registers.
    membership = unique_image_index(
        registers["membership"],
        "image_id",
        "integrated membership",
    )

    integrity = unique_image_index(
        registers["integrity"],
        "image_id",
        "image integrity inventory",
    )

    clean_exclusions = unique_image_index(
        registers["clean_exclusions"],
        "image_id",
        "clean exclusions",
    )

    unassigned = unique_image_index(
        registers["unassigned"],
        "image_id",
        "unassigned records",
    )

    # Integrity inventory must cover the same source image universe.
    missing_integrity = sorted(set(source_by_id) - set(integrity))
    extra_integrity = sorted(set(integrity) - set(source_by_id))

    if missing_integrity or extra_integrity:
        raise ValueError(
            "Image integrity inventory does not match source IDs. "
            f"Missing sample: {missing_integrity[:10]}; "
            f"extra sample: {extra_integrity[:10]}"
        )

    # These registers should all refer to source image IDs.
    for name, index in (
        ("integrated membership", membership),
        ("clean exclusions", clean_exclusions),
        ("unassigned records", unassigned),
    ):
        unknown = sorted(set(index) - set(source_by_id))

        if unknown:
            raise ValueError(
                f"{name} contains IDs not found in the source CSV: "
                f"{unknown[:20]}"
            )

    # Component-level registers.
    components = unique_component_index(
        registers["components"],
        "integrated component register",
    )

    risks = unique_component_index(
        registers["risk"],
        "integrated risk register",
    )

    membership_components = {
        str(row.get("integrated_component", "")).strip()
        for row in registers["membership"]
    }

    membership_components.discard("")

    if membership_components != set(components):
        raise ValueError(
            "Integrated component IDs do not match membership register. "
            f"Membership-only: "
            f"{sorted(membership_components - set(components))[:20]}; "
            f"component-only: "
            f"{sorted(set(components) - membership_components)[:20]}"
        )

    if set(components) != set(risks):
        raise ValueError(
            "Component register IDs do not match risk register IDs. "
            f"Component-only: "
            f"{sorted(set(components) - set(risks))[:20]}; "
            f"risk-only: "
            f"{sorted(set(risks) - set(components))[:20]}"
        )

    # Map duplicate-group records to each member image.
    duplicate_groups_by_image: dict[str, list[dict[str, str]]] = defaultdict(list)

    for group_row in registers["duplicate_groups"]:
        member_text = group_row.get("group_members", "") or ""

        for raw_id in member_text.split("|"):
            image_id = normalize_image_id(raw_id)

            if not image_id:
                continue

            if image_id not in source_by_id:
                raise ValueError(
                    "Duplicate-group register contains an ID not found "
                    f"in the source CSV: {raw_id}"
                )

            duplicate_groups_by_image[image_id].append(group_row)

    # Exceptions may contain multiple rows for an image.
    # The checkpoint-hash exception has no image_id and stays separate.
    exceptions_by_image: dict[str, list[dict[str, str]]] = defaultdict(list)
    non_image_exceptions = []

    for exception in registers["exceptions"]:
        image_id = normalize_image_id(exception.get("image_id"))

        if not image_id:
            non_image_exceptions.append(exception)
            continue

        if image_id not in source_by_id:
            raise ValueError(
                "Image integrity exception references an unknown "
                f"source image ID: {image_id}"
            )

        exceptions_by_image[image_id].append(exception)

    # The 719-row files are a distinct fractured-only partition.
    # They are retained as a separate historical subset field.
    subset_partition_by_image = {}

    for split_name, path in FRACTURED_SUBSET_FILES.items():
        _, rows = read_csv(path)
        id_column = require_column(
            list(rows[0].keys()) if rows else ["image_id"],
            ID_HEADERS,
            "image ID column",
            str(path),
        )

        for row in rows:
            image_id = normalize_image_id(row.get(id_column))

            if not image_id:
                raise ValueError(
                    f"Blank image ID in fractured-only split: {path}"
                )

            if image_id not in source_by_id:
                raise ValueError(
                    f"Fractured-only split ID not found in source: "
                    f"{image_id}"
                )

            if image_id in subset_partition_by_image:
                raise ValueError(
                    f"Image appears in multiple fractured-only splits: "
                    f"{image_id}"
                )

            source_label = str(
                source_by_id[image_id].get(
                    inputs["source_label_column"], ""
                )
            ).strip()

            if source_label != "1":
                raise ValueError(
                    "The fractured-only split contains a source record "
                    f"whose label is not 1: {image_id}={source_label!r}"
                )

            subset_partition_by_image[image_id] = split_name

    return {
        "membership": membership,
        "integrity": integrity,
        "clean_exclusions": clean_exclusions,
        "unassigned": unassigned,
        "components": components,
        "risks": risks,
        "duplicate_groups_by_image": duplicate_groups_by_image,
        "exceptions_by_image": exceptions_by_image,
        "non_image_exceptions": non_image_exceptions,
        "fractured_subset_partition": subset_partition_by_image,
    }


# ------------------------------------------------------------
# HISTORICAL SPLIT EVIDENCE
# ------------------------------------------------------------

def resolve_historical_split(
    membership_value: str,
    exclusion_value: str,
    is_unassigned: bool = False,
) -> tuple[str, str]:
    values = []

    for value in (membership_value, exclusion_value):
        clean = str(value or "").strip()

        if clean:
            values.append(clean)

    normalized = {value.casefold() for value in values}

    if len(normalized) > 1:
        return (
            "CONFLICTING_REGISTER_VALUES",
            "integrated_membership_and_clean_exclusions",
        )

    if values:
        value = values[0]

        if value.casefold() == "none" and is_unassigned:
            return (
                "UNASSIGNED",
                "integrated_membership_and_unassigned_records",
            )

        evidence = (
            "integrated_membership"
            if membership_value
            else "clean_exclusions"
        )

        return value, evidence

    if is_unassigned:
        return "UNASSIGNED", "unassigned_records"

    return (
        "NOT_AVAILABLE_IN_IMAGE_LEVEL_REGISTERS",
        "NO_IMAGE_LEVEL_SPLIT_RECORD",
    )


# ------------------------------------------------------------
# BUILD ONE ROW PER SOURCE IMAGE
# ------------------------------------------------------------

def make_manifest_rows(
    inputs: dict[str, Any],
    indexes: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source_rows = inputs["source_rows"]
    source_id_column = inputs["source_id_column"]
    source_label_column = inputs["source_label_column"]
    source_columns = inputs["source_columns"]
    registers = inputs["registers"]
    register_columns = inputs["register_columns"]

    output_rows = []
    review_status_counts = Counter()
    training_status_counts = Counter()
    hold_reason_counts = Counter()
    historical_original_split_counts = Counter()
    historical_clean_split_counts = Counter()

    for source_row_number, source_record in enumerate(source_rows, start=2):
        image_id = normalize_image_id(
            source_record.get(source_id_column)
        )

        integrity = indexes["integrity"][image_id]
        member = indexes["membership"].get(image_id)
        clean_exclusion = indexes["clean_exclusions"].get(image_id)
        unassigned_record = indexes["unassigned"].get(image_id)

        component_id = str(
            (member or {}).get("integrated_component", "")
        ).strip()

        component = indexes["components"].get(component_id)
        risk = indexes["risks"].get(component_id)

        exceptions = indexes["exceptions_by_image"].get(image_id, [])
        duplicate_groups = indexes[
            "duplicate_groups_by_image"
        ].get(image_id, [])

        fractured_subset_partition = indexes[
            "fractured_subset_partition"
        ].get(image_id, "")

        # Keep membership and exclusion source values visible.
        historical_original_split, original_split_evidence = (
            resolve_historical_split(
                (member or {}).get("original_split", ""),
                (clean_exclusion or {}).get("original_split", ""),
                is_unassigned=unassigned_record is not None,
            )
        )

        historical_clean_split, clean_split_evidence = (
            resolve_historical_split(
                (member or {}).get("clean_split", ""),
                (clean_exclusion or {}).get("clean_split", ""),
                is_unassigned=False,
            )
        )

        historical_original_split_counts[
            historical_original_split
        ] += 1

        historical_clean_split_counts[
            historical_clean_split
        ] += 1

        # Construct explicit review reasons. These are flags, not
        # automatic label corrections or dataset eligibility decisions.
        hold_reasons = []

        decode_status = str(
            integrity.get("decode_status", "")
        ).strip().upper()

        physical_matches = str(
            integrity.get("physical_matches", "")
        ).strip()

        if decode_status == "FAIL":
            hold_reasons.append("STRICT_DECODE_FAILURE")

        if physical_matches != "1":
            hold_reasons.append("PHYSICAL_MATCH_COUNT_NOT_EQUAL_TO_ONE")

        if clean_exclusion is not None:
            hold_reasons.append("HISTORICAL_CLEAN_SPLIT_EXCLUSION")

        if unassigned_record is not None:
            hold_reasons.append("UNASSIGNED_FROM_HISTORICAL_ORIGINAL_SPLIT")

        if component is not None:
            if str(component.get("label_consistency", "")).lower() == "false":
                hold_reasons.append("COMPONENT_LABEL_CONSISTENCY_CONFLICT")

            if str(component.get("count_consistency", "")).lower() == "false":
                hold_reasons.append("COMPONENT_FRACTURE_COUNT_CONFLICT")

            if (
                str(component.get("metadata_conflict_columns", "")).strip()
                not in {"", "NONE"}
            ):
                hold_reasons.append("COMPONENT_METADATA_CONFLICT")

            if truthy(component.get("visual_matches_remain_preliminary")):
                hold_reasons.append("VISUAL_MATCHES_REMAIN_PRELIMINARY")

            if (
                str(component.get("review_status", "")).strip()
                == "CROSS_SPLIT_REVIEW_REQUIRED"
            ):
                hold_reasons.append("CROSS_SPLIT_REVIEW_REQUIRED")

        if risk is not None:
            if truthy(risk.get("fracture_label_conflict")):
                hold_reasons.append("FRACTURE_LABEL_CONFLICT")

            if truthy(risk.get("fracture_count_conflict")):
                hold_reasons.append("FRACTURE_COUNT_CONFLICT")

            if truthy(risk.get("metadata_conflict")):
                hold_reasons.append("METADATA_CONFLICT")

            if truthy(risk.get("test_split_involved")):
                hold_reasons.append("TEST_SPLIT_BOUNDARY_REVIEW")

            if truthy(risk.get("identity_confirmation_pending")):
                hold_reasons.append("IDENTITY_CONFIRMATION_PENDING")

            if truthy(risk.get("visual_review_present")):
                hold_reasons.append("VISUAL_REVIEW_PRESENT")

        exception_types = sorted({
            str(exception.get("exception_type", "")).strip()
            for exception in exceptions
            if str(exception.get("exception_type", "")).strip()
        })

        for exception_type in exception_types:
            hold_reasons.append(
                f"INTEGRITY_EXCEPTION:{exception_type}"
            )

        if not hold_reasons:
            hold_reasons.append(
                "NO_FLAGGED_RISK_RECORDED_NOT_CLEARANCE"
            )

        hold_reasons = list(dict.fromkeys(hold_reasons))

        if hold_reasons == [
            "NO_FLAGGED_RISK_RECORDED_NOT_CLEARANCE"
        ]:
            governance_review_status = (
                "NO_FLAGGED_RISK_RECORDED_NOT_CLEARED"
            )
        else:
            governance_review_status = "REVIEW_OR_HOLD_REQUIRED"

        # Crucial: no row is authorized for training by this audit manifest.
        training_eligibility_status = (
            "NOT_AUTHORIZED_PENDING_REVIEW_AND_APPROVED_SPLIT_PROTOCOL"
        )

        review_status_counts[governance_review_status] += 1
        training_status_counts[training_eligibility_status] += 1

        for reason in hold_reasons:
            hold_reason_counts[reason] += 1

        row = {
            "image_id_normalized": image_id,
            "source_csv_record_number": source_row_number,
            "source_image_id_value": source_record.get(
                source_id_column, ""
            ),
            "source_label_column": source_label_column,
            "source_label_value": source_record.get(
                source_label_column, ""
            ),

            "physical_matches": integrity.get("physical_matches", ""),
            "physical_file_path_from_integrity_register": integrity.get(
                "file", ""
            ),
            "decode_status": integrity.get("decode_status", ""),
            "decode_error": integrity.get("decode_error", ""),
            "sha256": integrity.get("sha256", ""),

            "integrated_component": component_id,
            "candidate_group_membership": (
                (member or {}).get("candidate_group_membership", "")
            ),
            "exact_group_membership": (
                (member or {}).get("exact_group_membership", "")
            ),

            "historical_original_split": historical_original_split,
            "historical_original_split_evidence": original_split_evidence,
            "historical_clean_split": historical_clean_split,
            "historical_clean_split_evidence": clean_split_evidence,

            "fractured_subset_partition": fractured_subset_partition,
            "fractured_subset_partition_type": (
                "FRACTURED_ONLY_PARTITION_NOT_BINARY_SPLIT"
                if fractured_subset_partition else ""
            ),

            "historical_clean_exclusion": (
                "YES" if clean_exclusion is not None else "NO"
            ),
            "historical_original_split_unassigned": (
                "YES" if unassigned_record is not None else "NO"
            ),

            "component_review_status": (
                (component or {}).get("review_status", "")
            ),
            "component_label_consistency": (
                (component or {}).get("label_consistency", "")
            ),
            "component_count_consistency": (
                (component or {}).get("count_consistency", "")
            ),
            "component_metadata_conflict_columns": (
                (component or {}).get("metadata_conflict_columns", "")
            ),
            "component_split_assignment_made": (
                (component or {}).get("split_assignment_made", "")
            ),

            "risk_priority": (
                (risk or {}).get("reconciled_priority", "")
            ),
            "risk_categories": (
                (risk or {}).get("risk_categories", "")
            ),
            "risk_count": (risk or {}).get("risk_count", ""),
            "risk_test_split_involved": (
                (risk or {}).get("test_split_involved", "")
            ),
            "risk_identity_confirmation_pending": (
                (risk or {}).get("identity_confirmation_pending", "")
            ),
            "risk_existing_disposition": (
                (risk or {}).get("existing_disposition", "")
            ),
            "risk_existing_future_action": (
                (risk or {}).get("existing_future_action", "")
            ),
            "risk_dataset_action_authorized": (
                (risk or {}).get("dataset_action_authorized", "")
            ),

            "integrity_exception_count": len(exceptions),
            "integrity_exception_types": "|".join(exception_types),
            "integrity_exception_details_json": json_compact(exceptions),

            "duplicate_group_count": len(duplicate_groups),
            "duplicate_group_ids": "|".join(
                str(group.get("duplicate_group", ""))
                for group in duplicate_groups
            ),
            "duplicate_group_details_json": json_compact(
                duplicate_groups
            ),

            "governance_review_status": governance_review_status,
            "governance_hold_reasons": "|".join(hold_reasons),
            "training_eligibility_status": training_eligibility_status,
            "dataset_action_authorized": "False",
        }

        # Preserve the complete original source CSV row.
        row.update(
            prefixed_record(
                "source__",
                source_columns,
                source_record,
            )
        )

        # Preserve each joined audit record with its original field names.
        row.update(
            prefixed_record(
                "integrity__",
                register_columns["integrity"],
                integrity,
            )
        )

        row.update(
            prefixed_record(
                "membership__",
                register_columns["membership"],
                member,
            )
        )

        row.update(
            prefixed_record(
                "component__",
                register_columns["components"],
                component,
            )
        )

        row.update(
            prefixed_record(
                "risk__",
                register_columns["risk"],
                risk,
            )
        )

        row.update(
            prefixed_record(
                "clean_exclusion__",
                register_columns["clean_exclusions"],
                clean_exclusion,
            )
        )

        row.update(
            prefixed_record(
                "unassigned_review__",
                register_columns["unassigned"],
                unassigned_record,
            )
        )

        output_rows.append(row)

    summary_counts = {
        "governance_review_status_counts": dict(review_status_counts),
        "training_eligibility_status_counts": dict(training_status_counts),
        "hold_reason_counts": dict(hold_reason_counts),
        "historical_original_split_counts": dict(
            historical_original_split_counts
        ),
        "historical_clean_split_counts": dict(
            historical_clean_split_counts
        ),
    }

    return output_rows, summary_counts


# ------------------------------------------------------------
# WRITE OUTPUTS WITHOUT OVERWRITING EXISTING FILES
# ------------------------------------------------------------

def write_csv_new(
    path: Path,
    columns: list[str],
    rows: list[dict[str, Any]],
) -> None:
    if path.exists():
        raise FileExistsError(
            f"Output already exists; refusing to overwrite: {path}"
        )

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open(
        "w",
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


def write_json_new(path: Path, data: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(
            f"Output already exists; refusing to overwrite: {path}"
        )

    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def write_text_new(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(
            f"Output already exists; refusing to overwrite: {path}"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

def main() -> None:
    print("=" * 76)
    print("FRACATLAS CONSOLIDATED GOVERNANCE MANIFEST")
    print("READ-ONLY SOURCE AND AUDIT INPUTS")
    print("NO LABEL CORRECTIONS / NO SPLIT CHANGES / NO TRAINING")
    print("=" * 76)

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    # Refuse to overwrite any previous output.
    for output in (
        OUTPUT_MANIFEST,
        OUTPUT_SUMMARY_JSON,
        OUTPUT_SUMMARY_TXT,
        OUTPUT_NON_IMAGE_EXCEPTIONS,
    ):
        if output.exists():
            raise FileExistsError(
                "An output from a previous run already exists. "
                "Nothing was overwritten. Review or rename the existing "
                f"output before running again: {output}"
            )

    inputs = load_inputs()
    indexes = build_indexes(inputs)

    print("\nValidating joins...")
    print(
        "Image integrity rows match source IDs: "
        f"{len(indexes['integrity']) == len(inputs['source_by_id'])}"
    )
    print(f"Integrated membership image IDs: {len(indexes['membership'])}")
    print(f"Integrated components: {len(indexes['components'])}")
    print(f"Risk components: {len(indexes['risks'])}")
    print(f"Clean exclusions: {len(indexes['clean_exclusions'])}")
    print(f"Unassigned source records: {len(indexes['unassigned'])}")
    print(
        "Fractured-only subset entries: "
        f"{len(indexes['fractured_subset_partition'])}"
    )
    print(
        "Image-linked integrity exception rows: "
        f"{sum(len(v) for v in indexes['exceptions_by_image'].values())}"
    )
    print(
        "Non-image integrity exception rows: "
        f"{len(indexes['non_image_exceptions'])}"
    )

    print("\nBuilding one-row-per-source-image manifest...")
    manifest_rows, row_summary = make_manifest_rows(inputs, indexes)

    if len(manifest_rows) != len(inputs["source_rows"]):
        raise RuntimeError(
            "Manifest row count does not match source record count."
        )

    # Capture hashes for the source and every imported register.
    evidence_inventory = {}

    evidence_paths = {
        "source_dataset_csv": DATASET_CSV,
        **inputs["register_paths"],
    }

    for name, path in evidence_paths.items():
        evidence_inventory[name] = {
            "path": str(path),
            "sha256": sha256_file(path),
        }

    evidence_inventory["fractured_subset_splits"] = {}

    for split_name, path in FRACTURED_SUBSET_FILES.items():
        evidence_inventory["fractured_subset_splits"][split_name] = {
            "path": str(path),
            "sha256": sha256_file(path),
        }

    # The project-level findings register is intentionally not joined
    # to images; it remains a component/project-level evidence source.
    findings_rows = inputs["registers"]["final_findings"]

    source_label_counts = Counter(
        str(row.get(inputs["source_label_column"], "")).strip()
        for row in inputs["source_rows"]
    )

    decode_counts = Counter(
        str(row.get("decode_status", "")).strip().upper()
        for row in indexes["integrity"].values()
    )

    risk_priority_counts = Counter(
        str(row.get("reconciled_priority", "")).strip()
        for row in inputs["registers"]["risk"]
    )

    fractured_subset_counts = Counter(
        indexes["fractured_subset_partition"].values()
    )

    summary = {
        "status": "COMPLETED",
        "manifest_rows": len(manifest_rows),
        "source_record_count": len(inputs["source_rows"]),
        "source_unique_image_ids": len(inputs["source_by_id"]),
        "source_id_column": inputs["source_id_column"],
        "source_label_column": inputs["source_label_column"],
        "source_label_distribution": dict(source_label_counts),
        "image_integrity_decode_status_counts": dict(decode_counts),
        "integrated_membership_rows": len(indexes["membership"]),
        "integrated_component_count": len(indexes["components"]),
        "risk_component_count": len(indexes["risks"]),
        "risk_priority_counts": dict(risk_priority_counts),
        "clean_exclusion_count": len(indexes["clean_exclusions"]),
        "unassigned_original_split_record_count": len(
            indexes["unassigned"]
        ),
        "fractured_only_subset_partition": {
            "row_count": len(indexes["fractured_subset_partition"]),
            "split_counts": dict(fractured_subset_counts),
            "interpretation": (
                "This is a fractured-only partition. It is not a complete "
                "binary-classification train/validation/test split."
            ),
        },
        "image_linked_integrity_exception_count": sum(
            len(value)
            for value in indexes["exceptions_by_image"].values()
        ),
        "non_image_integrity_exceptions": (
            indexes["non_image_exceptions"]
        ),
        "project_level_final_findings_count": len(findings_rows),
        "project_level_final_findings_source": str(
            inputs["register_paths"]["final_findings"]
        ),
        "row_summary": row_summary,
        "dataset_action_authorized": False,
        "training_authorized_by_this_manifest": False,
        "corrected_split_assignment_performed": False,
        "labels_modified": False,
        "source_images_modified": False,
        "source_annotations_modified": False,
        "source_split_files_modified": False,
        "legacy_audit_evidence_modified": False,
        "limitations": [
            "Historical split membership is only populated where "
            "image-level membership evidence is present in the imported "
            "registers.",
            "Unavailable historical split membership is not inferred.",
            "The 719-row fractured-only partition is not treated as a "
            "complete binary-classification split.",
            "No patient-level independence is established by this manifest.",
            "Absence of a recorded risk is not evidence of training "
            "eligibility or dataset clearance.",
            "Candidate V2 is not used by this manifest.",
            "Project-level findings are retained separately and are not "
            "misrepresented as image-level attributes.",
        ],
        "input_evidence_sha256": evidence_inventory,
        "outputs": {
            "manifest": str(OUTPUT_MANIFEST),
            "summary_json": str(OUTPUT_SUMMARY_JSON),
            "summary_text": str(OUTPUT_SUMMARY_TXT),
            "non_image_integrity_exceptions": str(
                OUTPUT_NON_IMAGE_EXCEPTIONS
            ),
        },
    }

    manifest_columns = list(manifest_rows[0].keys())

    # All outputs are written only after joins and validation have passed.
    write_csv_new(
        OUTPUT_MANIFEST,
        manifest_columns,
        manifest_rows,
    )

    write_json_new(OUTPUT_SUMMARY_JSON, summary)

    non_image_columns = inputs["register_columns"]["exceptions"]
    write_csv_new(
        OUTPUT_NON_IMAGE_EXCEPTIONS,
        non_image_columns,
        indexes["non_image_exceptions"],
    )

    text_lines = [
        "FRACATLAS CONSOLIDATED GOVERNANCE MANIFEST",
        "=" * 72,
        "Status: COMPLETED",
        "Source files modified: NO",
        "Legacy audit evidence modified: NO",
        "Training performed: NO",
        "Corrected splits assigned: NO",
        "",
        f"Source records: {len(inputs['source_rows'])}",
        f"Manifest records: {len(manifest_rows)}",
        f"Manifest columns: {len(manifest_columns)}",
        f"Source label distribution: {dict(source_label_counts)}",
        f"Image decode status: {dict(decode_counts)}",
        f"Integrated membership records: {len(indexes['membership'])}",
        f"Integrated components: {len(indexes['components'])}",
        f"Risk components: {len(indexes['risks'])}",
        f"Risk priorities: {dict(risk_priority_counts)}",
        f"Historical clean exclusions: {len(indexes['clean_exclusions'])}",
        f"Original-split unassigned records: {len(indexes['unassigned'])}",
        "",
        "Fractured-only subset partition:",
        f"  Rows: {len(indexes['fractured_subset_partition'])}",
        f"  Counts: {dict(fractured_subset_counts)}",
        "  Type: NOT a complete binary-classification split",
        "",
        "Training eligibility:",
        "  All manifest rows: NOT AUTHORIZED",
        "  Reason: no approved corrected group-aware split and review "
        "protocol is established by this manifest.",
        "",
        "Important limitations:",
        *[f"  - {item}" for item in summary["limitations"]],
        "",
        "Output files:",
        f"  Manifest: {OUTPUT_MANIFEST}",
        f"  Summary JSON: {OUTPUT_SUMMARY_JSON}",
        f"  Summary text: {OUTPUT_SUMMARY_TXT}",
        f"  Non-image exceptions: {OUTPUT_NON_IMAGE_EXCEPTIONS}",
        "",
    ]

    write_text_new(
        OUTPUT_SUMMARY_TXT,
        "\n".join(text_lines),
    )

    print("\n" + "=" * 76)
    print("GOVERNANCE MANIFEST COMPLETED")
    print("=" * 76)
    print(f"Manifest rows: {len(manifest_rows)}")
    print(f"Manifest columns: {len(manifest_columns)}")
    print(f"Source labels: {dict(source_label_counts)}")
    print(f"Decode status: {dict(decode_counts)}")
    print(f"Risk priorities: {dict(risk_priority_counts)}")
    print(
        "Fractured-only partition: "
        f"{dict(fractured_subset_counts)}"
    )
    print("Training authorized: NO")
    print("Source data modified: NO")
    print("Existing outputs overwritten: NO")
    print("\nCreated:")
    print(OUTPUT_MANIFEST)
    print(OUTPUT_SUMMARY_JSON)
    print(OUTPUT_SUMMARY_TXT)
    print(OUTPUT_NON_IMAGE_EXCEPTIONS)


if __name__ == "__main__":
    main()
