
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(CODE_ROOT))

from config.settings import DATASET_ROOT


# ============================================================
# 2. INPUT FILES
# ============================================================

MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"
AUDIT_DIR = PROJECT_ROOT / "data" / "audit"

POLICY_FILE = MANIFEST_DIR / "cohort_policy_v1.json"

COHORT_MEMBERSHIP = (
    MANIFEST_DIR / "cohort_v1_membership.csv"
)

CANDIDATE_FILE = (
    MANIFEST_DIR / "cohort_v1_candidate.csv"
)

HOLD_FILE = (
    MANIFEST_DIR / "cohort_v1_hold.csv"
)

SPLIT_MASTER = (
    MANIFEST_DIR / "experiment_split_v1.csv"
)

SPLIT_FILES = {
    "train": MANIFEST_DIR / "split_v1_train.csv",
    "valid": MANIFEST_DIR / "split_v1_valid.csv",
    "test": MANIFEST_DIR / "split_v1_test.csv",
}


# ============================================================
# 3. VERIFICATION OUTPUTS
# ============================================================

SUMMARY_JSON = (
    AUDIT_DIR / "experiment_split_v1_verification.json"
)

SUMMARY_TXT = (
    AUDIT_DIR / "experiment_split_v1_verification.txt"
)


# ============================================================
# 4. EXPECTED COHORT AND SPLIT COUNTS
# ============================================================

EXPECTED_SOURCE_IMAGES = 4083

EXPECTED_CANDIDATE_IMAGES = 3900

EXPECTED_HOLD_IMAGES = 183

EXPECTED_CANDIDATE_LABELS = {
    "0": 3217,
    "1": 683,
}

EXPECTED_HOLD_LABELS = {
    "0": 147,
    "1": 36,
}

EXPECTED_SPLITS = {
    "train": {
        "0": 2252,
        "1": 478,
    },
    "valid": {
        "0": 483,
        "1": 103,
    },
    "test": {
        "0": 482,
        "1": 102,
    },
}

SEED = 42

RATIOS = {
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
    """Normalize image IDs consistently across all CSV files."""

    if value is None:
        return ""

    return str(value).strip().casefold()


def read_csv(
    path: Path,
) -> tuple[list[str], list[dict[str, str]]]:
    """Read a CSV without changing the source."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Required verification file not found: {path}"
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


def unique_index(
    rows: list[dict[str, str]],
    field: str,
    source_name: str,
) -> dict[str, dict[str, str]]:
    """Create a unique index and reject duplicate identifiers."""

    result = {}

    for row in rows:

        key = normalize_id(row.get(field))

        if not key:
            raise ValueError(
                f"Blank {field} in {source_name}"
            )

        if key in result:
            raise ValueError(
                f"Duplicate {field} in {source_name}: {key}"
            )

        result[key] = row

    return result


def sha256_file(path: Path) -> str:
    """Calculate the SHA-256 hash of a file."""

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def write_json_new(
    path: Path,
    data: dict[str, Any],
) -> None:
    """Create a new JSON file without overwriting."""

    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing report: {path}"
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
    """Create a new text report without overwriting."""

    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing report: {path}"
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        content,
        encoding="utf-8",
    )


# ============================================================
# 6. REPRODUCE THE ORIGINAL SPLIT ALGORITHM
# ============================================================

def stable_hash_rank(image_id: str) -> str:
    """
    Reproduce the exact SHA-256 ranking used in Split V1.
    """

    token = (
        f"FRACATLAS_SPLIT_V1|"
        f"SEED={SEED}|"
        f"{image_id}"
    )

    return hashlib.sha256(
        token.encode("utf-8")
    ).hexdigest()


def allocate_class_counts(
    total: int,
) -> dict[str, int]:
    """
    Reproduce largest-remainder allocation.
    """

    exact = {
        split: total * ratio
        for split, ratio in RATIOS.items()
    }

    counts = {
        split: math.floor(value)
        for split, value in exact.items()
    }

    remaining = total - sum(counts.values())

    ranking = sorted(
        RATIOS.keys(),
        key=lambda split: (
            -(exact[split] - counts[split]),
            ROUNDING_PRIORITY.index(split),
        ),
    )

    for split in ranking[:remaining]:
        counts[split] += 1

    if sum(counts.values()) != total:
        raise RuntimeError(
            "Largest-remainder allocation failed."
        )

    return counts


def reproduce_assignments(
    candidate_rows: list[dict[str, str]],
) -> tuple[dict[str, str], dict[str, Any]]:
    """
    Independently reproduce the exact image-to-split assignment
    from the candidate images, labels, seed and hash-ranking rule.
    """

    by_label = defaultdict(list)

    for row in candidate_rows:

        image_id = normalize_id(
            row.get("image_id_normalized")
        )

        label = str(
            row.get("label", "")
        ).strip()

        if label not in {"0", "1"}:
            raise ValueError(
                f"Unexpected candidate label: {label}"
            )

        by_label[label].append(
            {
                "image_id_normalized": image_id,
                "label": label,
            }
        )

    expected_assignments = {}
    class_allocations = {}

    for label, rows in sorted(by_label.items()):

        ranked_rows = sorted(
            rows,
            key=lambda row: (
                stable_hash_rank(
                    row["image_id_normalized"]
                ),
                row["image_id_normalized"],
            ),
        )

        allocation = allocate_class_counts(
            len(ranked_rows)
        )

        train_end = allocation["train"]

        valid_end = (
            allocation["train"]
            + allocation["valid"]
        )

        partitions = {
            "train": ranked_rows[:train_end],
            "valid": ranked_rows[train_end:valid_end],
            "test": ranked_rows[valid_end:],
        }

        class_allocations[label] = {
            "total": len(ranked_rows),
            "train": len(partitions["train"]),
            "valid": len(partitions["valid"]),
            "test": len(partitions["test"]),
        }

        for split_name, section in partitions.items():

            for row in section:

                image_id = row["image_id_normalized"]

                if image_id in expected_assignments:
                    raise ValueError(
                        f"Duplicate image in reproduced allocation: "
                        f"{image_id}"
                    )

                expected_assignments[image_id] = split_name

    return expected_assignments, class_allocations


# ============================================================
# 7. VERIFY INPUT PROVENANCE
# ============================================================

def verify_input_provenance(
    policy: dict[str, Any],
) -> dict[str, Any]:

    evidence = policy.get(
        "input_provenance",
        {},
    )

    if not evidence:
        raise ValueError(
            "Frozen policy does not contain input provenance hashes."
        )

    results = {}

    for name, details in evidence.items():

        path = Path(details["path"])

        expected_hash = str(
            details["sha256"]
        ).strip().lower()

        if not path.is_file():
            raise FileNotFoundError(
                f"Policy input is missing: {path}"
            )

        actual_hash = sha256_file(path)

        matches = actual_hash == expected_hash

        results[name] = {
            "path": str(path),
            "expected_sha256": expected_hash,
            "actual_sha256": actual_hash,
            "matches": matches,
        }

        if not matches:
            raise ValueError(
                f"Policy input hash mismatch: {name}"
            )

    return results


# ============================================================
# 8. VERIFY POLICY CONFIGURATION
# ============================================================

def verify_policy(
    policy: dict[str, Any],
) -> None:

    if policy.get("policy_id") != "FRACATLAS_COHORT_V1":
        raise ValueError(
            "Unexpected cohort policy ID."
        )

    if policy.get("policy_status") != (
        "FROZEN_FOR_EXPERIMENTAL_SPLIT"
    ):
        raise ValueError(
            "Cohort policy is not frozen."
        )

    if int(policy.get("candidate_image_count", -1)) != (
        EXPECTED_CANDIDATE_IMAGES
    ):
        raise ValueError(
            "Candidate count in frozen policy is incorrect."
        )

    if int(policy.get("hold_image_count", -1)) != (
        EXPECTED_HOLD_IMAGES
    ):
        raise ValueError(
            "Hold count in frozen policy is incorrect."
        )

    protocol = policy.get("split_protocol", {})

    if int(protocol.get("seed", -1)) != SEED:
        raise ValueError(
            "Split seed in policy does not match."
        )

    if protocol.get("ratios") != RATIOS:
        raise ValueError(
            "Split ratios in policy do not match."
        )

    if protocol.get("assignment_method") != "SHA256_RANK":
        raise ValueError(
            "Unexpected split assignment method."
        )

    if protocol.get("allocation_method") != "LARGEST_REMAINDER":
        raise ValueError(
            "Unexpected class allocation method."
        )


# ============================================================
# 9. VERIFY COHORT ACCOUNTING
# ============================================================

def verify_cohort_accounting(
    membership_rows: list[dict[str, str]],
    candidate_rows: list[dict[str, str]],
    hold_rows: list[dict[str, str]],
) -> dict[str, Any]:

    membership = unique_index(
        membership_rows,
        "image_id_normalized",
        "cohort membership",
    )

    candidates = unique_index(
        candidate_rows,
        "image_id_normalized",
        "candidate cohort",
    )

    held = unique_index(
        hold_rows,
        "image_id_normalized",
        "hold cohort",
    )

    if len(membership) != EXPECTED_SOURCE_IMAGES:
        raise ValueError(
            f"Expected {EXPECTED_SOURCE_IMAGES} membership rows, "
            f"found {len(membership)}."
        )

    if len(candidates) != EXPECTED_CANDIDATE_IMAGES:
        raise ValueError(
            f"Expected {EXPECTED_CANDIDATE_IMAGES} candidate rows, "
            f"found {len(candidates)}."
        )

    if len(held) != EXPECTED_HOLD_IMAGES:
        raise ValueError(
            f"Expected {EXPECTED_HOLD_IMAGES} held rows, "
            f"found {len(held)}."
        )

    if set(candidates) & set(held):
        raise ValueError(
            "Candidate and held image IDs overlap."
        )

    if set(candidates) | set(held) != set(membership):
        raise ValueError(
            "Candidate and held IDs do not equal membership IDs."
        )

    # Every membership row must have the correct decision.
    for image_id, row in membership.items():

        decision = str(
            row.get("cohort_decision", "")
        ).strip()

        split = str(
            row.get("split", "")
        ).strip()

        if image_id in candidates:

            if decision != "CANDIDATE_FOR_EXPERIMENTAL_SPLIT":
                raise ValueError(
                    f"Incorrect candidate decision: {image_id}"
                )

            if candidates[image_id].get("split") != split:
                raise ValueError(
                    f"Candidate split differs from membership: "
                    f"{image_id}"
                )

        elif image_id in held:

            if decision != "HOLD_PENDING_GOVERNANCE_REVIEW":
                raise ValueError(
                    f"Incorrect held decision: {image_id}"
                )

            if held[image_id].get("cohort_decision") != (
                "HOLD_PENDING_GOVERNANCE_REVIEW"
            ):
                raise ValueError(
                    f"Incorrect hold-register decision: {image_id}"
                )

            # IMPORTANT CORRECTION:
            # The cohort creation script leaves the held split field
            # blank. A blank split is the correct expected value.
            # It must not be mistaken for a train/valid/test assignment.
            if split != "":
                raise ValueError(
                    f"Held image has an unexpected split assignment: "
                    f"{image_id} -> {split}"
                )

    candidate_labels = Counter(
        str(row.get("label", "")).strip()
        for row in candidate_rows
    )

    hold_labels = Counter(
        str(row.get("label", "")).strip()
        for row in hold_rows
    )

    if dict(candidate_labels) != EXPECTED_CANDIDATE_LABELS:
        raise ValueError(
            "Candidate label distribution mismatch: "
            f"{dict(candidate_labels)}"
        )

    if dict(hold_labels) != EXPECTED_HOLD_LABELS:
        raise ValueError(
            "Hold label distribution mismatch: "
            f"{dict(hold_labels)}"
        )

    return {
        "membership": membership,
        "candidates": candidates,
        "held": held,
        "candidate_label_counts": dict(candidate_labels),
        "hold_label_counts": dict(hold_labels),
    }


# ============================================================
# 10. VERIFY SAVED SPLIT FILES
# ============================================================

def verify_split_files(
    master_rows: list[dict[str, str]],
    split_rows: dict[str, list[dict[str, str]]],
    candidate_ids: set[str],
    held_ids: set[str],
) -> dict[str, Any]:

    master = unique_index(
        master_rows,
        "image_id_normalized",
        "split master",
    )

    train = unique_index(
        split_rows["train"],
        "image_id_normalized",
        "train split",
    )

    valid = unique_index(
        split_rows["valid"],
        "image_id_normalized",
        "validation split",
    )

    test = unique_index(
        split_rows["test"],
        "image_id_normalized",
        "test split",
    )

    splits = {
        "train": train,
        "valid": valid,
        "test": test,
    }

    if set(master) != candidate_ids:
        raise ValueError(
            "Split master IDs do not equal candidate IDs."
        )

    # Check individual split files against the master register.
    for split_name, index in splits.items():

        expected_ids = {
            image_id
            for image_id, row in master.items()
            if str(row.get("split", "")).strip() == split_name
        }

        if set(index) != expected_ids:
            raise ValueError(
                f"{split_name} CSV does not match the split master."
            )

        for image_id, row in index.items():

            if str(row.get("split", "")).strip() != split_name:
                raise ValueError(
                    f"Incorrect split column for image: {image_id}"
                )

            master_row = master[image_id]

            if row.get("label") != master_row.get("label"):
                raise ValueError(
                    f"Label mismatch between split and master: "
                    f"{image_id}"
                )

            if row.get("sha256") != master_row.get("sha256"):
                raise ValueError(
                    f"SHA-256 field mismatch between split and master: "
                    f"{image_id}"
                )

    # Validate zero intersections.
    overlaps = {
        "train_valid": set(train) & set(valid),
        "train_test": set(train) & set(test),
        "valid_test": set(valid) & set(test),
    }

    for name, overlap in overlaps.items():

        if overlap:
            raise ValueError(
                f"Split overlap detected in {name}: "
                f"{sorted(overlap)[:20]}"
            )

    split_union = (
        set(train)
        | set(valid)
        | set(test)
    )

    if split_union != candidate_ids:
        raise ValueError(
            "The union of train, validation and test "
            "does not equal the candidate cohort."
        )

    if split_union & held_ids:
        raise ValueError(
            "At least one held image entered a model split."
        )

    label_counts = {}

    for split_name, index in splits.items():

        labels = Counter(
            str(row.get("label", "")).strip()
            for row in index.values()
        )

        label_counts[split_name] = dict(
            sorted(labels.items())
        )

        if dict(labels) != EXPECTED_SPLITS[split_name]:
            raise ValueError(
                f"{split_name} label distribution mismatch. "
                f"Expected={EXPECTED_SPLITS[split_name]}, "
                f"actual={dict(labels)}"
            )

    return {
        "master": master,
        "splits": splits,
        "split_image_counts": {
            name: len(index)
            for name, index in splits.items()
        },
        "split_label_counts": label_counts,
        "split_overlap": {
            name: len(overlap)
            for name, overlap in overlaps.items()
        },
    }


# ============================================================
# 11. VERIFY DETERMINISTIC REPRODUCIBILITY
# ============================================================

def verify_reproducibility(
    candidate_rows: list[dict[str, str]],
    master_rows: list[dict[str, str]],
) -> dict[str, Any]:

    reproduced, class_allocations = reproduce_assignments(
        candidate_rows
    )

    actual = {
        normalize_id(row.get("image_id_normalized")):
        str(row.get("split", "")).strip()
        for row in master_rows
    }

    if reproduced != actual:

        differences = [
            image_id
            for image_id in (
                set(reproduced) | set(actual)
            )
            if reproduced.get(image_id) != actual.get(image_id)
        ]

        raise ValueError(
            "Saved split assignments cannot be reproduced from "
            "the documented hash and allocation method. "
            f"Mismatch sample: {differences[:20]}"
        )

    return {
        "reproducible": True,
        "seed": SEED,
        "ratios": RATIOS,
        "assignment_method": "SHA256_RANK",
        "allocation_method": "LARGEST_REMAINDER",
        "class_allocations": class_allocations,
    }


# ============================================================
# 12. VERIFY EVERY PHYSICAL CANDIDATE IMAGE
# ============================================================

def verify_physical_candidate_hashes(
    candidate_rows: list[dict[str, str]],
) -> dict[str, Any]:

    dataset_root = DATASET_ROOT.resolve()

    verified = 0
    class_hash_counts = Counter()

    print("\nRechecking physical candidate image hashes...")

    for index, row in enumerate(candidate_rows, start=1):

        image_id = normalize_id(
            row.get("image_id_normalized")
        )

        label = str(
            row.get("label", "")
        ).strip()

        if label not in {"0", "1"}:
            raise ValueError(
                f"Invalid label for candidate {image_id}"
            )

        if row.get("decode_status") != "PASS":
            raise ValueError(
                f"Candidate decode status is not PASS: {image_id}"
            )

        if str(row.get("physical_matches", "")).strip() != "1":
            raise ValueError(
                f"Candidate physical match count is not one: {image_id}"
            )

        if int(row.get("integrity_exception_count") or 0) != 0:
            raise ValueError(
                f"Candidate has an integrity exception: {image_id}"
            )

        source_path_value = str(
            row.get("source_image_path", "")
        ).strip()

        if not source_path_value:
            raise ValueError(
                f"Candidate source path is blank: {image_id}"
            )

        source_path = Path(source_path_value).resolve()

        # Prevent a source path from pointing outside the dataset.
        try:
            source_path.relative_to(dataset_root)
        except ValueError:
            raise ValueError(
                f"Candidate path is outside the dataset root: "
                f"{source_path}"
            )

        if not source_path.is_file():
            raise FileNotFoundError(
                f"Candidate physical image is missing: {source_path}"
            )

        expected_folder = (
            "Fractured"
            if label == "1"
            else "Non_fractured"
        )

        expected_parent = (
            dataset_root
            / "images"
            / expected_folder
        ).resolve()

        if source_path.parent != expected_parent:
            raise ValueError(
                f"Candidate is not in its expected source class folder: "
                f"{image_id}"
            )

        original_name = str(
            row.get("image_id", "")
        ).strip()

        if source_path.name.casefold() != original_name.casefold():
            raise ValueError(
                f"Candidate filename/path mismatch: {image_id}"
            )

        expected_hash = str(
            row.get("sha256", "")
        ).strip().lower()

        if len(expected_hash) != 64:
            raise ValueError(
                f"Invalid expected SHA-256: {image_id}"
            )

        actual_hash = sha256_file(source_path)

        if actual_hash != expected_hash:
            raise ValueError(
                f"Physical SHA-256 mismatch for {image_id}. "
                f"Expected={expected_hash}; Actual={actual_hash}"
            )

        verified += 1

        class_hash_counts[label] += 1

        if index % 500 == 0:
            print(
                f"Verified {index}/{len(candidate_rows)} "
                f"candidate images"
            )

    if verified != EXPECTED_CANDIDATE_IMAGES:
        raise RuntimeError(
            f"Expected {EXPECTED_CANDIDATE_IMAGES} hash checks, "
            f"performed {verified}."
        )

    return {
        "verified_count": verified,
        "class_hash_counts": dict(class_hash_counts),
        "all_candidate_hashes_match": True,
    }


# ============================================================
# 13. VERIFY HELD IMAGES ARE NOT ASSIGNED
# ============================================================

def verify_held_images(
    membership: dict[str, dict[str, str]],
    candidates: dict[str, dict[str, str]],
    held: dict[str, dict[str, str]],
    split_indexes: dict[str, dict[str, dict[str, str]]],
) -> dict[str, Any]:

    split_union = set().union(
        *[
            set(index)
            for index in split_indexes.values()
        ]
    )

    overlap = split_union & set(held)

    if overlap:
        raise ValueError(
            "Held image found inside a model split: "
            f"{sorted(overlap)[:20]}"
        )

    # Candidate membership rows must carry exactly one valid split.
    for image_id, row in candidates.items():

        assigned_split = str(
            membership[image_id].get("split", "")
        ).strip()

        if assigned_split not in {
            "train",
            "valid",
            "test",
        }:
            raise ValueError(
                f"Candidate has invalid membership split: "
                f"{image_id} -> {assigned_split!r}"
            )

        if row.get("split") != assigned_split:
            raise ValueError(
                f"Candidate and membership split mismatch: {image_id}"
            )

    # HELD-IMAGE CORRECTION:
    # The cohort generation script leaves the split field BLANK
    # for held rows. This blank value means not assigned.
    # It is not an error.
    for image_id, row in held.items():

        membership_row = membership[image_id]

        membership_split = str(
            membership_row.get("split", "")
        ).strip()

        hold_split = str(
            row.get("split", "")
        ).strip()

        if membership_split != "":
            raise ValueError(
                f"Held image has unexpected membership split: "
                f"{image_id} -> {membership_split!r}"
            )

        if hold_split != "":
            raise ValueError(
                f"Held image has unexpected hold-register split: "
                f"{image_id} -> {hold_split!r}"
            )

        if membership_row.get("cohort_decision") != (
            "HOLD_PENDING_GOVERNANCE_REVIEW"
        ):
            raise ValueError(
                f"Held membership decision is incorrect: {image_id}"
            )

        if row.get("cohort_decision") != (
            "HOLD_PENDING_GOVERNANCE_REVIEW"
        ):
            raise ValueError(
                f"Held register decision is incorrect: {image_id}"
            )

    return {
        "held_image_count": len(held),
        "held_images_in_model_splits": 0,
        "all_held_split_fields_are_blank": True,
        "candidate_membership_assignments_valid": True,
    }


# ============================================================
# 14. MAIN VERIFICATION
# ============================================================

def main() -> None:

    print("=" * 76)
    print("EXPERIMENT SPLIT V1 — INDEPENDENT VERIFICATION")
    print("CORRECTED COMPLETE VERSION")
    print("READ-ONLY VERIFICATION — NO TRAINING")
    print("=" * 76)

    # Verification reports are new files.
    if SUMMARY_JSON.exists() or SUMMARY_TXT.exists():
        raise FileExistsError(
            "A verification report already exists. "
            "Refusing to overwrite."
        )

    # --------------------------------------------------------
    # LOAD POLICY
    # --------------------------------------------------------

    if not POLICY_FILE.is_file():
        raise FileNotFoundError(
            f"Cohort policy not found: {POLICY_FILE}"
        )

    policy = json.loads(
        POLICY_FILE.read_text(encoding="utf-8")
    )

    verify_policy(policy)

    print("\nPolicy configuration: PASS")

    # --------------------------------------------------------
    # LOAD CSV FILES
    # --------------------------------------------------------

    _, membership_rows = read_csv(
        COHORT_MEMBERSHIP
    )

    _, candidate_rows = read_csv(
        CANDIDATE_FILE
    )

    _, hold_rows = read_csv(
        HOLD_FILE
    )

    _, master_rows = read_csv(
        SPLIT_MASTER
    )

    split_rows = {
        name: read_csv(path)[1]
        for name, path in SPLIT_FILES.items()
    }

    print("All cohort and split CSV files loaded: PASS")

    # --------------------------------------------------------
    # COHORT ACCOUNTING
    # --------------------------------------------------------

    print("\nValidating candidate and held cohorts...")

    cohort_results = verify_cohort_accounting(
        membership_rows,
        candidate_rows,
        hold_rows,
    )

    membership = cohort_results["membership"]
    candidates = cohort_results["candidates"]
    held = cohort_results["held"]

    candidate_ids = set(candidates)
    held_ids = set(held)

    print(f"Membership images: {len(membership)}")
    print(f"Candidate images: {len(candidates)}")
    print(f"Held images: {len(held)}")

    print(
        "Candidate labels: "
        f"{cohort_results['candidate_label_counts']}"
    )

    print(
        "Held labels: "
        f"{cohort_results['hold_label_counts']}"
    )

    # --------------------------------------------------------
    # SPLIT FILE VALIDATION
    # --------------------------------------------------------

    print("\nValidating split files and overlaps...")

    split_results = verify_split_files(
        master_rows,
        split_rows,
        candidate_ids,
        held_ids,
    )

    master = split_results["master"]
    split_indexes = split_results["splits"]

    print(
        "Split counts: "
        f"{split_results['split_image_counts']}"
    )

    print(
        "Split label counts: "
        f"{split_results['split_label_counts']}"
    )

    print(
        "Split overlaps: "
        f"{split_results['split_overlap']}"
    )

    # --------------------------------------------------------
    # REPRODUCIBILITY TEST
    # --------------------------------------------------------

    print("\nReproducing deterministic split assignments...")

    reproducibility = verify_reproducibility(
        candidate_rows,
        master_rows,
    )

    print("Deterministic allocation reproduction: PASS")

    # --------------------------------------------------------
    # INPUT PROVENANCE
    # --------------------------------------------------------

    print("\nChecking source audit input hashes...")

    provenance_results = verify_input_provenance(
        policy
    )

    for name, result in provenance_results.items():

        print(
            f"{name}: "
            f"{'PASS' if result['matches'] else 'FAIL'}"
        )

    # --------------------------------------------------------
    # PHYSICAL IMAGE HASHES
    # --------------------------------------------------------

    physical_hash_results = verify_physical_candidate_hashes(
        candidate_rows
    )

    print(
        "\nPhysical candidate hashes verified: "
        f"{physical_hash_results['verified_count']}"
    )

    # --------------------------------------------------------
    # HELD IMAGE VERIFICATION
    # --------------------------------------------------------

    print("\nChecking held-image exclusion...")

    held_results = verify_held_images(
        membership,
        candidates,
        held,
        split_indexes,
    )

    print("Held images excluded from splits: PASS")
    print("All held split fields blank: PASS")

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    summary = {
        "status": "VERIFIED",

        "policy_id": "FRACATLAS_COHORT_V1",

        "source_images": len(membership),

        "candidate_images": len(candidates),

        "candidate_labels": (
            cohort_results["candidate_label_counts"]
        ),

        "held_images": len(held),

        "held_labels": (
            cohort_results["hold_label_counts"]
        ),

        "split_counts": (
            split_results["split_image_counts"]
        ),

        "split_label_counts": (
            split_results["split_label_counts"]
        ),

        "split_overlap": (
            split_results["split_overlap"]
        ),

        "deterministic_reproduction": reproducibility,

        "physical_candidate_hash_verification": (
            physical_hash_results
        ),

        "source_input_provenance": provenance_results,

        "held_image_verification": held_results,

        "candidate_and_hold_union_validated": True,

        "candidate_and_hold_overlap": False,

        "split_union_equals_candidate": True,

        "training_performed": False,

        "training_authorized": False,

        "source_images_modified": False,

        "historical_splits_modified": False,

        "legacy_audit_evidence_modified": False,

        "patient_or_exam_independence_established": False,

        "limitations": [
            "Image-similarity group separation does not establish "
            "patient-level or examination-level independence.",
            "No patient or examination identifiers have been "
            "established in the audited source metadata.",
            "The 183 held images remain outside all experiment splits.",
            "This verification does not establish clinical clearance "
            "or authorize model training.",
        ],
    }

    # --------------------------------------------------------
    # TEXT REPORT
    # --------------------------------------------------------

    lines = [
        "EXPERIMENT SPLIT V1 — INDEPENDENT VERIFICATION",
        "=" * 76,

        "Status: VERIFIED",

        "",

        f"Source images: {len(membership)}",

        f"Candidate images: {len(candidates)}",

        f"Held images: {len(held)}",

        "",

        "Candidate labels:",
        json.dumps(
            cohort_results["candidate_label_counts"],
            indent=2,
        ),

        "",

        "Held labels:",
        json.dumps(
            cohort_results["hold_label_counts"],
            indent=2,
        ),

        "",

        "Split image counts:",
        json.dumps(
            split_results["split_image_counts"],
            indent=2,
        ),

        "",

        "Split label counts:",
        json.dumps(
            split_results["split_label_counts"],
            indent=2,
        ),

        "",

        "Split overlap:",
        json.dumps(
            split_results["split_overlap"],
            indent=2,
        ),

        "",

        (
            "Candidate physical SHA-256 checks: "
            f"{physical_hash_results['verified_count']}/3900 PASS"
        ),

        "Deterministic allocation reproduction: PASS",

        "Source input provenance hashes: PASS",

        "Candidate and hold union: PASS",

        "Candidate and hold overlap: ZERO",

        "Held images inside model splits: ZERO",

        "Held membership split fields blank: PASS",

        "Train/validation overlap: ZERO",

        "Train/test overlap: ZERO",

        "Validation/test overlap: ZERO",

        "Split union equals candidate cohort: PASS",

        "",

        "Protection checks:",

        "Source dataset modified: NO",

        "Historical splits modified: NO",

        "Legacy audit evidence modified: NO",

        "Training performed: NO",

        "Training authorized: NO",

        "Patient/exam independence established: NO",

        "",

        "Limitations:",

        *[
            f"- {item}"
            for item in summary["limitations"]
        ],
    ]

    # --------------------------------------------------------
    # WRITE REPORTS
    # --------------------------------------------------------

    write_json_new(
        SUMMARY_JSON,
        summary,
    )

    write_text_new(
        SUMMARY_TXT,
        "\n".join(lines),
    )

    # --------------------------------------------------------
    # FINAL CONSOLE REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 76)
    print("EXPERIMENT SPLIT V1 VERIFICATION PASSED")
    print("=" * 76)

    print(f"Source images: {len(membership)}")
    print(f"Candidate images: {len(candidates)}")
    print(f"Held images: {len(held)}")

    print("\nFinal split counts:")

    for split_name in ("train", "valid", "test"):

        print(
            f"{split_name.upper()}: "
            f"{split_results['split_image_counts'][split_name]} "
            f"{split_results['split_label_counts'][split_name]}"
        )

    print("\nVerification results:")

    print("Cohort accounting: PASS")

    print("Candidate and hold union: PASS")

    print("Candidate and hold overlap: ZERO")

    print("Split overlap: ZERO")

    print("Split union: PASS")

    print("Deterministic allocation reproduction: PASS")

    print(
        "Physical SHA-256 checks: "
        f"{physical_hash_results['verified_count']}/3900 PASS"
    )

    print("Source input provenance: PASS")

    print("Held images excluded: PASS")

    print("Held split fields blank: PASS")

    print("\nProtection:")

    print("Original source data modified: NO")

    print("Historical splits modified: NO")

    print("Legacy audit evidence modified: NO")

    print("Training performed: NO")

    print("Training authorized: NO")

    print("\nReports created:")

    print(SUMMARY_JSON)

    print(SUMMARY_TXT)


if __name__ == "__main__":
    main()
