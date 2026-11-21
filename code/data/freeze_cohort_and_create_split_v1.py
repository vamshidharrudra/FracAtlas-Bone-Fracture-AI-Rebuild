
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_ROOT.parent

sys.path.insert(0, str(CODE_ROOT))

from config.settings import DATASET_ROOT, MANIFEST_DIR, AUDIT_DIR


GOVERNANCE_MANIFEST = (
    MANIFEST_DIR / "governance_manifest.csv"
)

GROUP_FEASIBILITY_V2 = (
    MANIFEST_DIR / "experiment_group_feasibility_v2.csv"
)


# ============================================================
# 2. OUTPUT PATHS
# ============================================================

POLICY_OUTPUT = MANIFEST_DIR / "cohort_policy_v1.json"

COHORT_MEMBERSHIP_OUTPUT = (
    MANIFEST_DIR / "cohort_v1_membership.csv"
)

CANDIDATE_OUTPUT = (
    MANIFEST_DIR / "cohort_v1_candidate.csv"
)

HOLD_OUTPUT = (
    MANIFEST_DIR / "cohort_v1_hold.csv"
)

SPLIT_MASTER_OUTPUT = (
    MANIFEST_DIR / "experiment_split_v1.csv"
)

TRAIN_OUTPUT = MANIFEST_DIR / "split_v1_train.csv"
VALID_OUTPUT = MANIFEST_DIR / "split_v1_valid.csv"
TEST_OUTPUT = MANIFEST_DIR / "split_v1_test.csv"

SUMMARY_JSON_OUTPUT = (
    AUDIT_DIR / "cohort_split_v1_summary.json"
)

SUMMARY_TEXT_OUTPUT = (
    AUDIT_DIR / "cohort_split_v1_summary.txt"
)


ALL_OUTPUTS = [
    POLICY_OUTPUT,
    COHORT_MEMBERSHIP_OUTPUT,
    CANDIDATE_OUTPUT,
    HOLD_OUTPUT,
    SPLIT_MASTER_OUTPUT,
    TRAIN_OUTPUT,
    VALID_OUTPUT,
    TEST_OUTPUT,
    SUMMARY_JSON_OUTPUT,
    SUMMARY_TEXT_OUTPUT,
]


# ============================================================
# 3. APPROVED COHORT POLICY
# ============================================================

APPROVED_GROUP_STATUS = (
    "POTENTIAL_GROUP_PENDING_SPLIT_DESIGN_NOT_CLEARANCE"
)

EXPECTED_SOURCE_IMAGES = 4083
EXPECTED_ANALYSIS_GROUPS = 4017

EXPECTED_CANDIDATE_GROUPS = 3900
EXPECTED_CANDIDATE_IMAGES = 3900

EXPECTED_HOLD_GROUPS = 117
EXPECTED_HOLD_IMAGES = 183

EXPECTED_CANDIDATE_LABEL_COUNTS = {
    "0": 3217,
    "1": 683,
}

EXPECTED_HOLD_LABEL_COUNTS = {
    "0": 147,
    "1": 36,
}


# ============================================================
# 4. SPLIT CONFIGURATION
# ============================================================

SPLIT_SEED = 42

SPLIT_RATIOS = {
    "train": 0.70,
    "valid": 0.15,
    "test": 0.15,
}

ROUNDING_PRIORITY = [
    "train",
    "valid",
    "test",
]


# ============================================================
# 5. GENERAL HELPERS
# ============================================================

def normalize_id(value: Any) -> str:
    """Normalize an image ID for reliable joins."""

    if value is None:
        return ""

    text = str(value).strip().replace("\\", "/")
    text = text.split("/")[-1]
    text = re.sub(r"\.[^.]+$", "", text)

    return text.casefold()


def read_csv(
    path: Path,
) -> tuple[list[str], list[dict[str, str]]]:
    """Read a CSV without modifying it."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Required input file is missing: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:

        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []

        if not columns:
            raise ValueError(
                f"No CSV header found: {path}"
            )

        rows = list(reader)

    return columns, rows


def require_columns(
    available: list[str],
    required: set[str],
    source_name: str,
) -> None:

    missing = required - set(available)

    if missing:
        raise ValueError(
            f"{source_name} is missing required columns: "
            f"{sorted(missing)}"
        )


def write_csv_new(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    """Write a new CSV. Never overwrite an existing file."""

    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing file: {path}"
        )

    if not rows:
        raise ValueError(
            f"Refusing to create an empty output: {path}"
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
            extrasaction="raise",
        )

        writer.writeheader()
        writer.writerows(rows)


def write_json_new(
    path: Path,
    data: dict[str, Any],
) -> None:

    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing file: {path}"
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def write_text_new(
    path: Path,
    content: str,
) -> None:

    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing file: {path}"
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        content,
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    """Calculate SHA-256 without loading the entire image into memory."""

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def valid_sha256(value: str) -> bool:

    return bool(
        re.fullmatch(
            r"[0-9a-f]{64}",
            str(value or "").strip().lower(),
        )
    )


def parse_group_ids(value: Any) -> list[str]:

    return [
        normalize_id(item)
        for item in str(value or "").split("|")
        if normalize_id(item)
    ]


def allocate_class_counts(
    total: int,
) -> dict[str, int]:
    """
    Allocate a class between train, validation and test.

    Uses the largest-remainder method.
    """

    exact = {
        split: total * ratio
        for split, ratio in SPLIT_RATIOS.items()
    }

    counts = {
        split: math.floor(value)
        for split, value in exact.items()
    }

    remaining = total - sum(counts.values())

    ranking = sorted(
        SPLIT_RATIOS.keys(),
        key=lambda split: (
            -(exact[split] - counts[split]),
            ROUNDING_PRIORITY.index(split),
        ),
    )

    for split in ranking[:remaining]:
        counts[split] += 1

    if sum(counts.values()) != total:
        raise RuntimeError(
            "Class allocation did not preserve the original count."
        )

    return counts


def stable_hash_rank(image_id: str) -> str:
    """
    Deterministic ordering independent of Python random state.
    """

    token = (
        f"FRACATLAS_SPLIT_V1|"
        f"SEED={SPLIT_SEED}|"
        f"{image_id}"
    )

    return hashlib.sha256(
        token.encode("utf-8")
    ).hexdigest()


# ============================================================
# 6. LOAD AND VALIDATE INPUT FILES
# ============================================================

def load_inputs() -> dict[str, Any]:

    manifest_columns, manifest_rows = read_csv(
        GOVERNANCE_MANIFEST
    )

    group_columns, group_rows = read_csv(
        GROUP_FEASIBILITY_V2
    )

    require_columns(
        manifest_columns,
        {
            "image_id_normalized",
            "source_image_id_value",
            "source_label_value",
            "physical_matches",
            "physical_file_path_from_integrity_register",
            "decode_status",
            "sha256",
            "integrity_exception_count",
            "historical_clean_exclusion",
            "historical_original_split_unassigned",
            "governance_review_status",
        },
        "Governance manifest",
    )

    require_columns(
        group_columns,
        {
            "experiment_group_id",
            "group_basis",
            "image_count",
            "image_ids",
            "group_feasibility_status",
            "all_images_technical_pass",
            "source_label_conflict",
            "fracture_count_conflict",
            "metadata_conflict",
            "identity_confirmation_pending",
            "historical_clean_exclusion_present",
            "original_split_unassigned_present",
            "historical_test_boundary_review",
            "crosses_historical_original_splits",
            "crosses_historical_clean_splits",
            "image_level_governance_review_present",
            "new_split_assignment",
        },
        "Group feasibility V2",
    )

    return {
        "manifest_columns": manifest_columns,
        "manifest_rows": manifest_rows,
        "group_columns": group_columns,
        "group_rows": group_rows,
    }


# ============================================================
# 7. BUILD SOURCE IMAGE LOOKUP
# ============================================================

def build_manifest_lookup(
    manifest_rows: list[dict[str, str]],
) -> dict[str, dict[str, str]]:

    lookup = {}

    for row in manifest_rows:

        image_id = normalize_id(
            row.get("image_id_normalized")
        )

        if not image_id:
            raise ValueError(
                "Blank normalized image ID in governance manifest."
            )

        if image_id in lookup:
            raise ValueError(
                f"Duplicate image ID in governance manifest: "
                f"{image_id}"
            )

        lookup[image_id] = row

    return lookup


# ============================================================
# 8. VALIDATE GROUP MEMBERSHIP AND CLASSIFY COHORT
# ============================================================

def classify_groups(
    group_rows: list[dict[str, str]],
    manifest_lookup: dict[str, dict[str, str]],
) -> tuple[list, list, set[str], set[str]]:

    candidate_groups = []
    hold_groups = []

    seen_group_ids = set()
    seen_image_ids = set()

    for group in group_rows:

        group_id = str(
            group.get("experiment_group_id", "")
        ).strip()

        if not group_id:
            raise ValueError(
                "Blank experiment_group_id in group feasibility file."
            )

        if group_id in seen_group_ids:
            raise ValueError(
                f"Duplicate experiment group: {group_id}"
            )

        seen_group_ids.add(group_id)

        image_ids = parse_group_ids(
            group.get("image_ids")
        )

        if not image_ids:
            raise ValueError(
                f"Group contains no images: {group_id}"
            )

        if len(image_ids) != len(set(image_ids)):
            raise ValueError(
                f"Repeated image inside group: {group_id}"
            )

        declared_count = int(
            group.get("image_count", "0")
        )

        if declared_count != len(image_ids):
            raise ValueError(
                f"Image-count mismatch for {group_id}: "
                f"declared={declared_count}, "
                f"actual={len(image_ids)}"
            )

        overlap = seen_image_ids.intersection(image_ids)

        if overlap:
            raise ValueError(
                f"Images appear in multiple groups: "
                f"{sorted(overlap)}"
            )

        seen_image_ids.update(image_ids)

        for image_id in image_ids:

            if image_id not in manifest_lookup:
                raise ValueError(
                    f"Group image is missing from manifest: "
                    f"{image_id}"
                )

        group_status = str(
            group.get("group_feasibility_status", "")
        ).strip()

        if group_status == APPROVED_GROUP_STATUS:
            candidate_groups.append((group, image_ids))
        else:
            hold_groups.append((group, image_ids))

    return (
        candidate_groups,
        hold_groups,
        seen_group_ids,
        seen_image_ids,
    )


# ============================================================
# 9. VERIFY COHORT COUNTS AND CANDIDATE GROUP RULES
# ============================================================

def validate_cohort(
    candidate_groups: list,
    hold_groups: list,
    manifest_lookup: dict[str, dict[str, str]],
    seen_image_ids: set[str],
) -> tuple[set[str], set[str]]:

    candidate_ids = set()
    hold_ids = set()

    # Every candidate group must be a singleton and technically clean.
    candidate_forbidden_flags = [
        "source_label_conflict",
        "fracture_count_conflict",
        "metadata_conflict",
        "identity_confirmation_pending",
        "historical_clean_exclusion_present",
        "original_split_unassigned_present",
        "historical_test_boundary_review",
        "crosses_historical_original_splits",
        "crosses_historical_clean_splits",
        "image_level_governance_review_present",
    ]

    for group, image_ids in candidate_groups:

        group_id = group["experiment_group_id"]

        if len(image_ids) != 1:
            raise ValueError(
                "Candidate group is not a singleton: "
                f"{group_id}"
            )

        if group.get("group_basis") != (
            "SINGLE_IMAGE_NO_INTEGRATED_COMPONENT"
        ):
            raise ValueError(
                "Candidate group is not marked as a singleton: "
                f"{group_id}"
            )

        if group.get("all_images_technical_pass") != "True":
            raise ValueError(
                f"Candidate group failed technical integrity: {group_id}"
            )

        if group.get("new_split_assignment") != "NOT_ASSIGNED":
            raise ValueError(
                f"Group already has a split assignment: {group_id}"
            )

        for flag in candidate_forbidden_flags:

            if str(group.get(flag, "")).strip().lower() == "true":
                raise ValueError(
                    f"Candidate group has forbidden hold flag "
                    f"{flag}: {group_id}"
                )

        image_id = next(iter(image_ids))

        if image_id in candidate_ids:
            raise ValueError(
                f"Duplicate candidate image: {image_id}"
            )

        candidate_ids.add(image_id)

        source = manifest_lookup[image_id]

        if str(source.get("source_label_value", "")).strip() not in {
            "0",
            "1",
        }:
            raise ValueError(
                f"Invalid binary source label: {image_id}"
            )

        if source.get("decode_status") != "PASS":
            raise ValueError(
                f"Candidate decode status is not PASS: {image_id}"
            )

        if str(source.get("physical_matches", "")).strip() != "1":
            raise ValueError(
                f"Candidate does not have exactly one physical match: "
                f"{image_id}"
            )

        if int(source.get("integrity_exception_count") or 0) != 0:
            raise ValueError(
                f"Candidate has an integrity exception: {image_id}"
            )

    # Held groups are retained as a complete set.
    for group, image_ids in hold_groups:

        for image_id in image_ids:

            if image_id in hold_ids:
                raise ValueError(
                    f"Duplicate held image: {image_id}"
                )

            hold_ids.add(image_id)

    if candidate_ids.intersection(hold_ids):
        raise ValueError(
            "Candidate and held image sets overlap."
        )

    if candidate_ids | hold_ids != set(manifest_lookup):
        raise ValueError(
            "Candidate and hold image sets do not equal "
            "the source manifest image set."
        )

    if seen_image_ids != set(manifest_lookup):
        raise ValueError(
            "Group memberships do not cover every source image."
        )

    # Fixed user-approved cohort counts.
    if len(candidate_groups) != EXPECTED_CANDIDATE_GROUPS:
        raise ValueError(
            f"Expected {EXPECTED_CANDIDATE_GROUPS} candidate groups, "
            f"found {len(candidate_groups)}."
        )

    if len(candidate_ids) != EXPECTED_CANDIDATE_IMAGES:
        raise ValueError(
            f"Expected {EXPECTED_CANDIDATE_IMAGES} candidate images, "
            f"found {len(candidate_ids)}."
        )

    if len(hold_groups) != EXPECTED_HOLD_GROUPS:
        raise ValueError(
            f"Expected {EXPECTED_HOLD_GROUPS} hold groups, "
            f"found {len(hold_groups)}."
        )

    if len(hold_ids) != EXPECTED_HOLD_IMAGES:
        raise ValueError(
            f"Expected {EXPECTED_HOLD_IMAGES} held images, "
            f"found {len(hold_ids)}."
        )

    candidate_labels = Counter(
        str(manifest_lookup[image_id]["source_label_value"]).strip()
        for image_id in candidate_ids
    )

    hold_labels = Counter(
        str(manifest_lookup[image_id]["source_label_value"]).strip()
        for image_id in hold_ids
    )

    if dict(candidate_labels) != EXPECTED_CANDIDATE_LABEL_COUNTS:
        raise ValueError(
            "Candidate label count mismatch. "
            f"Expected={EXPECTED_CANDIDATE_LABEL_COUNTS}; "
            f"actual={dict(candidate_labels)}"
        )

    if dict(hold_labels) != EXPECTED_HOLD_LABEL_COUNTS:
        raise ValueError(
            "Held label count mismatch. "
            f"Expected={EXPECTED_HOLD_LABEL_COUNTS}; "
            f"actual={dict(hold_labels)}"
        )

    return candidate_ids, hold_ids


# ============================================================
# 10. BUILD IMAGE RECORDS
# ============================================================

def make_image_row(
    group: dict[str, str],
    image_id: str,
    decision: str,
    manifest_lookup: dict[str, dict[str, str]],
) -> dict[str, Any]:

    source = manifest_lookup[image_id]

    label = str(
        source.get("source_label_value", "")
    ).strip()

    if label not in {"0", "1"}:
        raise ValueError(
            f"Invalid binary label for {image_id}: {label!r}"
        )

    original_filename = str(
        source.get("source_image_id_value", "")
    ).strip()

    if not original_filename:
        raise ValueError(
            f"Missing original source filename: {image_id}"
        )

    digest = str(
        source.get("sha256", "")
    ).strip().lower()

    image_path = ""
    path_validation = "NOT_ATTEMPTED_HELD_RECORD"
    hash_validation = "NOT_ATTEMPTED_HELD_RECORD"

    # --------------------------------------------------------
    # CANDIDATE IMAGE VALIDATION
    # --------------------------------------------------------

    if decision == "CANDIDATE_FOR_EXPERIMENTAL_SPLIT":

        # A candidate must have passed the previous strict audit.
        if source.get("decode_status") != "PASS":
            raise ValueError(
                f"Candidate image does not have decode PASS: "
                f"{image_id}"
            )

        if str(source.get("physical_matches", "")).strip() != "1":
            raise ValueError(
                f"Candidate image does not have exactly one "
                f"physical match: {image_id}"
            )

        if int(source.get("integrity_exception_count") or 0) != 0:
            raise ValueError(
                f"Candidate image has an integrity exception: "
                f"{image_id}"
            )

        if not valid_sha256(digest):
            raise ValueError(
                f"Candidate SHA-256 is invalid: {image_id}"
            )

        # Resolve the expected original source class folder.
        folder = (
            "Fractured"
            if label == "1"
            else "Non_fractured"
        )

        resolved_path = (
            DATASET_ROOT
            / "images"
            / folder
            / original_filename
        )

        if not resolved_path.is_file():
            raise FileNotFoundError(
                "Candidate image missing from expected source folder: "
                f"{resolved_path}"
            )

        # Independently verify the physical source image hash.
        actual_digest = sha256_file(resolved_path)

        if actual_digest.lower() != digest:
            raise ValueError(
                f"Candidate SHA-256 mismatch for {image_id}. "
                f"Manifest={digest}; "
                f"Physical={actual_digest}"
            )

        image_path = str(resolved_path)
        path_validation = "VERIFIED"
        hash_validation = "VERIFIED"

    # --------------------------------------------------------
    # HELD IMAGE HANDLING
    # --------------------------------------------------------

    elif decision == "HOLD_PENDING_GOVERNANCE_REVIEW":

        # Important:
        # Held images are preserved without requiring:
        # - decode PASS
        # - exactly one physical match
        # - a valid SHA-256
        # - a resolvable physical image path
        #
        # Existing source and audit metadata remain recorded.
        # No repair, movement, deletion, or relabeling occurs.

        image_path = ""
        path_validation = "NOT_ATTEMPTED_HELD_RECORD"
        hash_validation = "NOT_ATTEMPTED_HELD_RECORD"

    else:
        raise ValueError(
            f"Unknown cohort decision: {decision}"
        )

    return {
        "image_id": original_filename,
        "image_id_normalized": image_id,
        "label": label,
        "label_name": (
            "fractured"
            if label == "1"
            else "non_fractured"
        ),

        "experiment_group_id": group["experiment_group_id"],
        "group_basis": group.get("group_basis", ""),

        "cohort_decision": decision,
        "group_feasibility_status": group.get(
            "group_feasibility_status", ""
        ),

        "hold_reasons": (
            group.get("group_review_reasons", "")
            if decision == "HOLD_PENDING_GOVERNANCE_REVIEW"
            else ""
        ),

        "source_image_path": image_path,
        "source_path_validation": path_validation,

        "sha256": digest,
        "sha256_validation": hash_validation,

        "integrity_recorded_file_path": source.get(
            "physical_file_path_from_integrity_register", ""
        ),

        "decode_status": source.get("decode_status", ""),
        "physical_matches": source.get("physical_matches", ""),
        "integrity_exception_count": source.get(
            "integrity_exception_count", ""
        ),

        "split": "",
        "split_seed": SPLIT_SEED,
        "split_method": "STRATIFIED_SHA256_RANK",
        "split_ratio_policy": "70:15:15",
    }


# ============================================================
# 11. CREATE DETERMINISTIC STRATIFIED GROUP SPLIT
# ============================================================

def assign_splits(
    candidate_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:

    by_label: dict[
        str,
        list[dict[str, Any]]
    ] = defaultdict(list)

    for row in candidate_rows:

        label = str(row["label"]).strip()

        if label not in {"0", "1"}:
            raise ValueError(
                f"Unexpected class label: {label}"
            )

        by_label[label].append(row)

    assigned_rows = []
    class_allocations = {}

    for label in sorted(by_label):

        label_rows = sorted(
            by_label[label],
            key=lambda row: (
                stable_hash_rank(row["image_id_normalized"]),
                row["image_id_normalized"],
            ),
        )

        allocation = allocate_class_counts(
            len(label_rows)
        )

        train_end = allocation["train"]

        valid_end = (
            allocation["train"]
            + allocation["valid"]
        )

        partitions = {
            "train": label_rows[:train_end],
            "valid": label_rows[train_end:valid_end],
            "test": label_rows[valid_end:],
        }

        class_allocations[label] = {
            "total": len(label_rows),
            "train": len(partitions["train"]),
            "valid": len(partitions["valid"]),
            "test": len(partitions["test"]),
        }

        for split_name, rows in partitions.items():

            for row in rows:

                assigned_rows.append({
                    **row,
                    "split": split_name,
                })

    assigned_rows.sort(
        key=lambda row: row["image_id_normalized"]
    )

    return assigned_rows, class_allocations


# ============================================================
# 12. VERIFY SPLIT INTEGRITY
# ============================================================

def verify_splits(
    assigned_rows: list[dict[str, Any]],
    candidate_ids: set[str],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:

    split_rows = {
        "train": [],
        "valid": [],
        "test": [],
    }

    for row in assigned_rows:

        split_name = str(
            row.get("split", "")
        ).strip()

        if split_name not in split_rows:
            raise ValueError(
                f"Unknown split name: {split_name}"
            )

        split_rows[split_name].append(row)

    split_ids = {
        split_name: {
            row["image_id_normalized"]
            for row in rows
        }
        for split_name, rows in split_rows.items()
    }

    overlaps = {
        "train_valid": split_ids["train"] & split_ids["valid"],
        "train_test": split_ids["train"] & split_ids["test"],
        "valid_test": split_ids["valid"] & split_ids["test"],
    }

    if any(overlaps.values()):
        raise RuntimeError(
            "Image overlap detected between new splits."
        )

    split_union = set().union(*split_ids.values())

    if split_union != candidate_ids:
        raise RuntimeError(
            "New split union does not equal candidate cohort."
        )

    # Candidate groups must all remain singleton groups.
    for row in assigned_rows:

        if not row["experiment_group_id"].startswith(
            "SINGLE_IMAGE::"
        ):
            raise RuntimeError(
                "A multi-image integrated component entered "
                "the candidate split."
            )

    label_counts = {}

    for split_name, rows in split_rows.items():

        label_counts[split_name] = dict(
            Counter(
                str(row["label"])
                for row in rows
            )
        )

    verification = {
        "train_valid_overlap": len(overlaps["train_valid"]),
        "train_test_overlap": len(overlaps["train_test"]),
        "valid_test_overlap": len(overlaps["valid_test"]),
        "candidate_union_equals_split_union": True,
        "candidate_groups_are_all_singletons": True,
        "split_label_counts": label_counts,
        "split_image_counts": {
            split_name: len(rows)
            for split_name, rows in split_rows.items()
        },
    }

    return split_rows, verification


# ============================================================
# 13. MAIN EXECUTION
# ============================================================

def main() -> None:

    print("=" * 76)
    print("FRACATLAS COHORT POLICY V1 + EXPERIMENT SPLIT V1")
    print("CORRECTED COMPLETE VERSION")
    print("ORIGINAL DATASET AND HISTORICAL SPLITS ARE READ-ONLY")
    print("=" * 76)

    # --------------------------------------------------------
    # PREVENT OVERWRITING ANY PREVIOUS OUTPUT
    # --------------------------------------------------------

    existing = [
        str(path)
        for path in ALL_OUTPUTS
        if path.exists()
    ]

    if existing:
        raise FileExistsError(
            "Existing output files detected. "
            "Nothing was overwritten:\n"
            + "\n".join(existing)
        )

    # --------------------------------------------------------
    # LOAD INPUTS
    # --------------------------------------------------------

    print("\nLoading governance manifest and feasibility report...")

    inputs = load_inputs()

    manifest_rows = inputs["manifest_rows"]
    group_rows = inputs["group_rows"]

    print(f"Manifest rows: {len(manifest_rows)}")
    print(f"Group rows: {len(group_rows)}")

    if len(manifest_rows) != EXPECTED_SOURCE_IMAGES:
        raise ValueError(
            f"Expected {EXPECTED_SOURCE_IMAGES} manifest rows, "
            f"found {len(manifest_rows)}."
        )

    if len(group_rows) != EXPECTED_ANALYSIS_GROUPS:
        raise ValueError(
            f"Expected {EXPECTED_ANALYSIS_GROUPS} groups, "
            f"found {len(group_rows)}."
        )

    # --------------------------------------------------------
    # BUILD LOOKUP
    # --------------------------------------------------------

    manifest_lookup = build_manifest_lookup(
        manifest_rows
    )

    # --------------------------------------------------------
    # CLASSIFY GROUPS
    # --------------------------------------------------------

    (
        candidate_groups,
        hold_groups,
        seen_group_ids,
        seen_image_ids,
    ) = classify_groups(
        group_rows,
        manifest_lookup,
    )

    # --------------------------------------------------------
    # VALIDATE COHORT
    # --------------------------------------------------------

    print("\nValidating candidate and held groups...")

    candidate_ids, hold_ids = validate_cohort(
        candidate_groups,
        hold_groups,
        manifest_lookup,
        seen_image_ids,
    )

    print(f"Candidate groups: {len(candidate_groups)}")
    print(f"Candidate images: {len(candidate_ids)}")

    print(f"Hold groups: {len(hold_groups)}")
    print(f"Hold images: {len(hold_ids)}")

    candidate_label_counts = Counter(
        manifest_lookup[image_id]["source_label_value"].strip()
        for image_id in candidate_ids
    )

    hold_label_counts = Counter(
        manifest_lookup[image_id]["source_label_value"].strip()
        for image_id in hold_ids
    )

    print(f"Candidate label counts: {dict(candidate_label_counts)}")
    print(f"Hold label counts: {dict(hold_label_counts)}")

    # --------------------------------------------------------
    # BUILD CANDIDATE IMAGE ROWS
    # --------------------------------------------------------

    print("\nVerifying candidate source images and SHA-256 hashes...")

    candidate_rows = []

    for group, image_ids in candidate_groups:

        image_id = next(iter(image_ids))

        row = make_image_row(
            group=group,
            image_id=image_id,
            decision="CANDIDATE_FOR_EXPERIMENTAL_SPLIT",
            manifest_lookup=manifest_lookup,
        )

        candidate_rows.append(row)

    print(
        f"Candidate source images independently hash-verified: "
        f"{len(candidate_rows)}"
    )

    # --------------------------------------------------------
    # BUILD HELD IMAGE ROWS
    # --------------------------------------------------------

    print(
        "\nPreserving held images without imposing candidate "
        "technical checks..."
    )

    hold_rows = []

    for group, image_ids in hold_groups:

        for image_id in image_ids:

            row = make_image_row(
                group=group,
                image_id=image_id,
                decision="HOLD_PENDING_GOVERNANCE_REVIEW",
                manifest_lookup=manifest_lookup,
            )

            hold_rows.append(row)

    print(f"Held image records preserved: {len(hold_rows)}")

    # --------------------------------------------------------
    # GENERATE SPLITS
    # --------------------------------------------------------

    print("\nGenerating deterministic stratified splits...")

    assigned_rows, class_allocations = assign_splits(
        candidate_rows
    )

    split_rows, split_verification = verify_splits(
        assigned_rows,
        candidate_ids,
    )

    print("\nClass allocation:")
    print(json.dumps(class_allocations, indent=2))

    print("\nSplit allocation:")

    for split_name in ("train", "valid", "test"):

        print(
            f"{split_name.upper()}: "
            f"{len(split_rows[split_name])} images; "
            f"labels={split_verification['split_label_counts'][split_name]}"
        )

    # --------------------------------------------------------
    # BUILD SPLIT LOOKUP
    # --------------------------------------------------------

    split_lookup = {
        row["image_id_normalized"]: row["split"]
        for row in assigned_rows
    }

    candidate_lookup = {
        row["image_id_normalized"]: row
        for row in assigned_rows
    }

    hold_lookup = {
        row["image_id_normalized"]: row
        for row in hold_rows
    }

    # Add split names to the cohort membership register.
    membership_rows = []

    for image_id in sorted(manifest_lookup):

        if image_id in candidate_lookup:

            membership_rows.append(
                candidate_lookup[image_id]
            )

        elif image_id in hold_lookup:

            membership_rows.append(
                hold_lookup[image_id]
            )

        else:
            raise RuntimeError(
                f"Image missing from final membership register: "
                f"{image_id}"
            )

    if len(membership_rows) != EXPECTED_SOURCE_IMAGES:
        raise RuntimeError(
            "Final cohort membership count is incorrect."
        )

    # --------------------------------------------------------
    # CREATE POLICY RECORD
    # --------------------------------------------------------

    candidate_label_counts = dict(
        sorted(candidate_label_counts.items())
    )

    hold_label_counts = dict(
        sorted(hold_label_counts.items())
    )

    input_hashes = {
        "governance_manifest": {
            "path": str(GOVERNANCE_MANIFEST),
            "sha256": sha256_file(GOVERNANCE_MANIFEST),
        },
        "group_feasibility_v2": {
            "path": str(GROUP_FEASIBILITY_V2),
            "sha256": sha256_file(GROUP_FEASIBILITY_V2),
        },
    }

    policy = {
        "policy_id": "FRACATLAS_COHORT_V1",

        "policy_status": (
            "FROZEN_FOR_EXPERIMENTAL_SPLIT"
        ),

        "approval_record": {
            "approved_in_conversation": True,
            "approval_date": "2026-11-09",
            "approved_candidate_images": EXPECTED_CANDIDATE_IMAGES,
            "held_images": EXPECTED_HOLD_IMAGES,
        },

        "source_dataset": str(DATASET_ROOT),

        "source_dataset_modified": False,
        "historical_split_files_modified": False,
        "legacy_audit_evidence_modified": False,

        "candidate_inclusion_rules": [
            "Group status must be "
            "POTENTIAL_GROUP_PENDING_SPLIT_DESIGN_NOT_CLEARANCE.",
            "Candidate group must contain exactly one image.",
            "Candidate group must be a singleton group.",
            "All candidate images must have strict decode PASS.",
            "All candidate images must have exactly one physical match.",
            "All candidate images must have zero integrity exceptions.",
            "Source label must be binary 0 or 1.",
            "No label conflict flag.",
            "No fracture-count conflict flag.",
            "No metadata conflict flag.",
            "No identity confirmation pending flag.",
            "No historical clean exclusion.",
            "No original-split unassigned flag.",
            "No historical test-boundary hold.",
            "Actual source SHA-256 must match the integrity register.",
        ],

        "hold_policy": (
            "All images in groups that do not satisfy candidate "
            "inclusion rules remain on hold. Held image metadata and "
            "audit evidence are retained without repair or modification."
        ),

        "candidate_group_count": len(candidate_groups),
        "candidate_image_count": len(candidate_rows),
        "candidate_label_counts": candidate_label_counts,

        "hold_group_count": len(hold_groups),
        "hold_image_count": len(hold_rows),
        "hold_label_counts": hold_label_counts,

        "split_protocol": {
            "name": "STRATIFIED_GROUP_AWARE_70_15_15",
            "seed": SPLIT_SEED,
            "ratios": SPLIT_RATIOS,

            "stratification_variable": (
                "Original source binary fracture label"
            ),

            "grouping_unit": (
                "Integrated image-similarity component. "
                "Singleton images remain individual groups."
            ),

            "candidate_groups_are_all_singletons": True,

            "assignment_method": "SHA256_RANK",

            "rank_expression": (
                "SHA256('FRACATLAS_SPLIT_V1|SEED=42|' "
                "+ normalized_image_id)"
            ),

            "allocation_method": "LARGEST_REMAINDER",

            "rounding_tie_priority": ROUNDING_PRIORITY,

            "class_allocations": class_allocations,
        },

        "split_verification": split_verification,

        "patient_or_exam_independence_established": False,
        "clinical_clearance_established": False,

        "training_performed": False,
        "training_authorized": False,

        "split_outputs_are_proposed_experimental_partitions": True,

        "limitations": [
            "Image-similarity separation does not establish patient-level "
            "or examination-level independence.",
            "Patient or examination identifiers are not available in "
            "the audited source metadata.",
            "The 183 held images are retained and not relabeled.",
            "The 719-row fractured-only historical partition is not reused.",
            "Historical original and clean split assignments are not "
            "reused for this experimental split.",
            "Candidate cohort approval is for experimental split "
            "construction, not clinical deployment or training clearance.",
        ],

        "input_provenance": input_hashes,
    }

    # --------------------------------------------------------
    # CREATE SUMMARY
    # --------------------------------------------------------

    summary = {
        "status": "COMPLETED",

        "cohort_policy_id": "FRACATLAS_COHORT_V1",

        "policy_status": (
            "FROZEN_FOR_EXPERIMENTAL_SPLIT"
        ),

        "source_records": EXPECTED_SOURCE_IMAGES,
        "analysis_groups": EXPECTED_ANALYSIS_GROUPS,

        "candidate_groups": len(candidate_groups),
        "candidate_images": len(candidate_rows),
        "candidate_label_counts": candidate_label_counts,

        "held_groups": len(hold_groups),
        "held_images": len(hold_rows),
        "held_label_counts": hold_label_counts,

        "candidate_and_hold_union_validated": True,
        "candidate_and_hold_overlap": False,
        "all_candidate_groups_singletons": True,

        "split_protocol": policy["split_protocol"],

        "split_counts": (
            split_verification["split_image_counts"]
        ),

        "split_label_counts": (
            split_verification["split_label_counts"]
        ),

        "split_overlap": {
            "train_valid": 0,
            "train_test": 0,
            "valid_test": 0,
        },

        "new_split_union_equals_candidate": True,

        "source_dataset_modified": False,
        "historical_split_files_modified": False,
        "legacy_audit_evidence_modified": False,

        "training_performed": False,
        "training_authorized": False,

        "patient_or_exam_independence_established": False,

        "outputs": {
            "policy": str(POLICY_OUTPUT),
            "cohort_membership": str(COHORT_MEMBERSHIP_OUTPUT),
            "candidate": str(CANDIDATE_OUTPUT),
            "hold": str(HOLD_OUTPUT),
            "split_master": str(SPLIT_MASTER_OUTPUT),
            "train": str(TRAIN_OUTPUT),
            "valid": str(VALID_OUTPUT),
            "test": str(TEST_OUTPUT),
            "summary_json": str(SUMMARY_JSON_OUTPUT),
            "summary_text": str(SUMMARY_TEXT_OUTPUT),
        },
    }

    # --------------------------------------------------------
    # FINAL PRE-WRITE CHECK
    # --------------------------------------------------------

    for path in ALL_OUTPUTS:

        if path.exists():
            raise FileExistsError(
                "An output file appeared before writing. "
                f"Refusing to overwrite: {path}"
            )

    # --------------------------------------------------------
    # WRITE ALL OUTPUTS
    # --------------------------------------------------------

    print("\nWriting new cohort and split files...")

    write_json_new(
        POLICY_OUTPUT,
        policy,
    )

    write_csv_new(
        COHORT_MEMBERSHIP_OUTPUT,
        membership_rows,
    )

    write_csv_new(
        CANDIDATE_OUTPUT,
        assigned_rows,
    )

    write_csv_new(
        HOLD_OUTPUT,
        hold_rows,
    )

    write_csv_new(
        SPLIT_MASTER_OUTPUT,
        assigned_rows,
    )

    write_csv_new(
        TRAIN_OUTPUT,
        split_rows["train"],
    )

    write_csv_new(
        VALID_OUTPUT,
        split_rows["valid"],
    )

    write_csv_new(
        TEST_OUTPUT,
        split_rows["test"],
    )

    write_json_new(
        SUMMARY_JSON_OUTPUT,
        summary,
    )

    # --------------------------------------------------------
    # TEXT REPORT
    # --------------------------------------------------------

    report_lines = [
        "FRACATLAS COHORT POLICY V1 + EXPERIMENT SPLIT V1",
        "=" * 76,

        "Status: COMPLETED",

        "Cohort policy: FROZEN_FOR_EXPERIMENTAL_SPLIT",

        "Source dataset modified: NO",
        "Historical split files modified: NO",
        "Legacy audit evidence modified: NO",

        "Training performed: NO",
        "Training authorized: NO",

        "Patient/exam independence established: NO",

        "",

        "SOURCE DATASET:",
        f"  Images: {EXPECTED_SOURCE_IMAGES}",
        f"  Analysis groups: {EXPECTED_ANALYSIS_GROUPS}",

        "",

        "CANDIDATE COHORT:",
        f"  Groups: {len(candidate_groups)}",
        f"  Images: {len(candidate_rows)}",
        f"  Labels: {candidate_label_counts}",

        "",

        "HELD COHORT:",
        f"  Groups: {len(hold_groups)}",
        f"  Images: {len(hold_rows)}",
        f"  Labels: {hold_label_counts}",

        "",

        "SPLIT PROTOCOL:",
        f"  Ratios: {SPLIT_RATIOS}",
        f"  Seed: {SPLIT_SEED}",
        "  Method: stratified SHA-256 ranking",
        "  Allocation: largest remainder",

        "",

        "SPLIT COUNTS:",

        *[
            (
                f"  {split_name}: "
                f"{len(split_rows[split_name])} "
                f"{split_verification['split_label_counts'][split_name]}"
            )
            for split_name in ("train", "valid", "test")
        ],

        "",

        "VALIDATION:",
        "  Candidate/hold union equals source: PASS",
        "  Candidate/hold overlap: NONE",
        "  Candidate groups all singleton: PASS",
        "  Candidate source SHA-256 verification: PASS",
        "  Train/validation overlap: ZERO",
        "  Train/test overlap: ZERO",
        "  Validation/test overlap: ZERO",
        "  Split union equals candidate cohort: PASS",

        "",

        "LIMITATIONS:",
        *[
            f"  - {item}"
            for item in policy["limitations"]
        ],

        "",

        "OUTPUT FILES:",

        *[
            f"  {path}"
            for path in ALL_OUTPUTS
        ],
    ]

    write_text_new(
        SUMMARY_TEXT_OUTPUT,
        "\n".join(report_lines),
    )

    # --------------------------------------------------------
    # COMPLETION REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 76)
    print("COHORT POLICY V1 FROZEN")
    print("EXPERIMENT SPLIT V1 GENERATED")
    print("=" * 76)

    print(
        f"\nCandidate cohort: "
        f"{len(candidate_rows)} images "
        f"{candidate_label_counts}"
    )

    print(
        f"Held cohort: "
        f"{len(hold_rows)} images "
        f"{hold_label_counts}"
    )

    print("\nFinal split allocation:")

    for split_name in ("train", "valid", "test"):

        print(
            f"{split_name.upper()}: "
            f"{len(split_rows[split_name])} images "
            f"{split_verification['split_label_counts'][split_name]}"
        )

    print("\nVerification:")
    print("Candidate and hold union: PASS")
    print("Candidate and hold overlap: NONE")
    print("Candidate groups all singleton: PASS")
    print("Candidate image SHA-256 checks: PASS")
    print("Train/validation overlap: ZERO")
    print("Train/test overlap: ZERO")
    print("Validation/test overlap: ZERO")
    print("Split union equals candidate: PASS")

    print("\nProtection checks:")
    print("Original source data modified: NO")
    print("Historical splits modified: NO")
    print("Legacy audit evidence modified: NO")
    print("Training performed: NO")
    print("Training authorized: NO")

    print("\nCreated files:")

    for path in ALL_OUTPUTS:
        print(path)


if __name__ == "__main__":
    main()
