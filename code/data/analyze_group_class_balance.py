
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

GROUP_PATH = (
    PROJECT_ROOT / "data" / "manifests" /
    "experiment_group_feasibility.csv"
)

OUTPUT_CSV = (
    PROJECT_ROOT / "data" / "manifests" /
    "experiment_group_class_balance.csv"
)

OUTPUT_JSON = (
    PROJECT_ROOT / "data" / "audit" /
    "experiment_group_class_balance_summary.json"
)

OUTPUT_TXT = (
    PROJECT_ROOT / "data" / "audit" /
    "experiment_group_class_balance_summary.txt"
)


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []

        if not columns:
            raise ValueError(f"No columns found in: {path}")

        return columns, list(reader)


def parse_bool(value: Any) -> bool:
    return str(value or "").strip().lower() in {
        "true", "1", "yes", "y"
    }


def parse_image_ids(value: Any) -> set[str]:
    return {
        item.strip().casefold()
        for item in str(value or "").split("|")
        if item.strip()
    }


def count_group_class(labels: Counter[str]) -> str:
    observed = {
        label for label, count in labels.items()
        if count > 0 and label in {"0", "1"}
    }

    unknown_count = sum(
        count for label, count in labels.items()
        if label not in {"0", "1"}
    )

    if unknown_count:
        return "UNKNOWN_OR_UNEXPECTED_LABEL"

    if observed == {"0"}:
        return "NON_FRACTURED_ONLY_GROUP"

    if observed == {"1"}:
        return "FRACTURED_ONLY_GROUP"

    if observed == {"0", "1"}:
        return "MIXED_LABEL_GROUP_REQUIRES_REVIEW"

    return "NO_SOURCE_LABEL"


def main() -> None:
    print("=" * 76)
    print("GROUP-LEVEL CLASS BALANCE ANALYSIS")
    print("NO NEW SPLITS — NO TRAINING — READ-ONLY INPUTS")
    print("=" * 76)

    for output in (OUTPUT_CSV, OUTPUT_JSON, OUTPUT_TXT):
        if output.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing output: {output}"
            )

    manifest_columns, manifest_rows = read_csv(MANIFEST_PATH)
    group_columns, group_rows = read_csv(GROUP_PATH)

    required_manifest = {
        "image_id_normalized",
        "source_label_value",
        "integrated_component",
    }

    required_group = {
        "experiment_group_id",
        "image_ids",
        "image_count",
        "group_feasibility_status",
        "crosses_historical_original_splits",
        "crosses_historical_clean_splits",
        "historical_test_boundary_review",
    }

    missing_manifest = required_manifest - set(manifest_columns)
    missing_group = required_group - set(group_columns)

    if missing_manifest:
        raise ValueError(
            f"Manifest is missing columns: {sorted(missing_manifest)}"
        )

    if missing_group:
        raise ValueError(
            f"Group feasibility file is missing columns: "
            f"{sorted(missing_group)}"
        )

    # Build manifest lookup by image ID and its expected group.
    manifest_by_id = {}
    expected_members_by_group: dict[str, set[str]] = defaultdict(set)

    for row in manifest_rows:
        image_id = str(
            row.get("image_id_normalized", "")
        ).strip().casefold()

        if not image_id:
            raise ValueError("Blank image ID in governance manifest.")

        if image_id in manifest_by_id:
            raise ValueError(
                f"Duplicate manifest image ID: {image_id}"
            )

        manifest_by_id[image_id] = row

        component = str(
            row.get("integrated_component", "")
        ).strip()

        expected_group = (
            component
            if component
            else f"SINGLE_IMAGE::{image_id}"
        )

        expected_members_by_group[expected_group].add(image_id)

    # Validate each group row against manifest membership.
    observed_group_ids = set()
    assigned_image_ids = set()
    output_rows = []

    group_class_counts = Counter()
    group_status_counts = Counter()
    group_size_counts = Counter()
    image_class_counts = Counter()
    status_class_counts = Counter()
    status_cross_split_counts = Counter()
    cross_split_group_counts = Counter()

    for group in group_rows:
        group_id = str(
            group.get("experiment_group_id", "")
        ).strip()

        if not group_id:
            raise ValueError("Blank experiment_group_id.")

        if group_id in observed_group_ids:
            raise ValueError(
                f"Duplicate group ID in feasibility file: {group_id}"
            )

        observed_group_ids.add(group_id)

        group_image_ids = parse_image_ids(group.get("image_ids"))

        if not group_image_ids:
            raise ValueError(
                f"Group has no image IDs: {group_id}"
            )

        expected_ids = expected_members_by_group.get(group_id, set())

        if group_image_ids != expected_ids:
            raise ValueError(
                f"Group membership mismatch for {group_id}. "
                f"Feasibility-only: "
                f"{sorted(group_image_ids - expected_ids)[:10]}; "
                f"manifest-only: "
                f"{sorted(expected_ids - group_image_ids)[:10]}"
            )

        if assigned_image_ids.intersection(group_image_ids):
            raise ValueError(
                f"An image appears in multiple groups: {group_id}"
            )

        assigned_image_ids.update(group_image_ids)

        declared_count = int(group.get("image_count", "0"))

        if declared_count != len(group_image_ids):
            raise ValueError(
                f"Image count mismatch for group {group_id}: "
                f"declared={declared_count}, "
                f"actual={len(group_image_ids)}"
            )

        labels = Counter(
            str(manifest_by_id[image_id].get(
                "source_label_value", ""
            )).strip()
            for image_id in group_image_ids
        )

        class_category = count_group_class(labels)

        status = str(
            group.get("group_feasibility_status", "")
        ).strip()

        crosses_original = parse_bool(
            group.get("crosses_historical_original_splits")
        )

        crosses_clean = parse_bool(
            group.get("crosses_historical_clean_splits")
        )

        test_boundary = parse_bool(
            group.get("historical_test_boundary_review")
        )

        group_class_counts[class_category] += 1
        group_status_counts[status] += 1
        group_size_counts[str(len(group_image_ids))] += 1

        image_class_counts.update(labels)

        status_class_counts[(status, class_category)] += 1

        status_cross_split_counts[
            (status, crosses_original)
        ] += 1

        if crosses_original:
            cross_split_group_counts["original"] += 1

        if crosses_clean:
            cross_split_group_counts["clean"] += 1

        if test_boundary:
            cross_split_group_counts["test_boundary"] += 1

        output_rows.append({
            "experiment_group_id": group_id,
            "group_basis": group.get("group_basis", ""),
            "image_count": len(group_image_ids),
            "image_ids": "|".join(sorted(group_image_ids)),
            "non_fractured_image_count": labels.get("0", 0),
            "fractured_image_count": labels.get("1", 0),
            "unexpected_or_blank_label_count": sum(
                count for label, count in labels.items()
                if label not in {"0", "1"}
            ),
            "group_class_category": class_category,
            "group_feasibility_status": status,
            "crosses_historical_original_splits": crosses_original,
            "crosses_historical_clean_splits": crosses_clean,
            "historical_test_boundary_review": test_boundary,
            "all_images_technical_pass": group.get(
                "all_images_technical_pass", ""
            ),
            "source_label_conflict": group.get(
                "source_label_conflict", ""
            ),
            "fracture_count_conflict": group.get(
                "fracture_count_conflict", ""
            ),
            "metadata_conflict": group.get(
                "metadata_conflict", ""
            ),
            "identity_confirmation_pending": group.get(
                "identity_confirmation_pending", ""
            ),
            "group_review_reasons": group.get(
                "group_review_reasons", ""
            ),
            "new_split_assignment": "NOT_ASSIGNED",
            "training_authorized": "False",
        })

    if assigned_image_ids != set(manifest_by_id):
        raise ValueError(
            "The group report does not account for every manifest image. "
            f"Unassigned: "
            f"{sorted(set(manifest_by_id) - assigned_image_ids)[:20]}"
        )

    if len(output_rows) != len(group_rows):
        raise RuntimeError("Group output count mismatch.")

    # Calculate class counts specifically in potential groups.
    potential_status = "POTENTIAL_GROUP_PENDING_SPLIT_DESIGN"

    potential_class_groups = Counter()
    potential_class_images = Counter()

    for row in output_rows:
        if row["group_feasibility_status"] == potential_status:
            potential_class_groups[row["group_class_category"]] += 1
            potential_class_images["0"] += int(
                row["non_fractured_image_count"]
            )
            potential_class_images["1"] += int(
                row["fractured_image_count"]
            )

    summary = {
        "status": "COMPLETED",
        "manifest_image_count": len(manifest_rows),
        "group_count": len(output_rows),
        "unique_grouped_image_count": len(assigned_image_ids),
        "group_class_category_counts": dict(group_class_counts),
        "group_feasibility_status_counts": dict(group_status_counts),
        "image_class_counts": dict(image_class_counts),
        "group_size_distribution": dict(group_size_counts),
        "cross_split_group_counts": dict(cross_split_group_counts),
        "status_by_class_category": {
            f"{status}||{category}": count
            for (status, category), count in status_class_counts.items()
        },
        "status_by_original_split_crossing": {
            f"{status}||crosses_original={crosses}": count
            for (status, crosses), count in status_cross_split_counts.items()
        },
        "potential_groups_class_category_counts": dict(
            potential_class_groups
        ),
        "potential_groups_image_class_counts": dict(
            potential_class_images
        ),
        "new_split_assignment_performed": False,
        "training_performed": False,
        "training_authorized": False,
        "interpretation": [
            "This is a group-level class-balance and membership analysis.",
            "A mixed-label group requires review; no source label is changed.",
            "The potential-group category is not training clearance.",
            "Historical split crossing is counted independently of the "
            "exclusive group feasibility status.",
            "No new train, validation or test split is assigned.",
        ],
        "outputs": {
            "group_class_balance_csv": str(OUTPUT_CSV),
            "summary_json": str(OUTPUT_JSON),
            "summary_text": str(OUTPUT_TXT),
        },
    }

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_CSV.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(output_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(output_rows)

    OUTPUT_JSON.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = [
        "EXPERIMENT GROUP CLASS BALANCE ANALYSIS",
        "=" * 72,
        "Status: COMPLETED",
        "New splits assigned: NO",
        "Training performed: NO",
        "Training authorized: NO",
        "",
        f"Manifest images: {len(manifest_rows)}",
        f"Experiment groups: {len(output_rows)}",
        f"Unique grouped images: {len(assigned_image_ids)}",
        "",
        f"Image class counts: {dict(image_class_counts)}",
        f"Group class categories: {dict(group_class_counts)}",
        f"Group feasibility statuses: {dict(group_status_counts)}",
        f"Group size distribution: {dict(group_size_counts)}",
        "",
        "Historical split crossings:",
        json.dumps(dict(cross_split_group_counts), indent=2),
        "",
        "Potential groups by class category:",
        json.dumps(dict(potential_class_groups), indent=2),
        "",
        "Potential groups: source image class counts:",
        json.dumps(dict(potential_class_images), indent=2),
        "",
        "Feasibility status by group class category:",
        json.dumps(summary["status_by_class_category"], indent=2),
        "",
        "Feasibility status by original split crossing:",
        json.dumps(
            summary["status_by_original_split_crossing"],
            indent=2,
        ),
        "",
        "Interpretation:",
        *[f"- {item}" for item in summary["interpretation"]],
        "",
        "Outputs:",
        str(OUTPUT_CSV),
        str(OUTPUT_JSON),
        str(OUTPUT_TXT),
    ]

    OUTPUT_TXT.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\n" + "=" * 76)
    print("GROUP CLASS BALANCE ANALYSIS COMPLETED")
    print("=" * 76)
    print(f"Manifest images: {len(manifest_rows)}")
    print(f"Experiment groups: {len(output_rows)}")
    print(f"Grouped images: {len(assigned_image_ids)}")
    print(f"Image class counts: {dict(image_class_counts)}")
    print(f"Group class categories: {dict(group_class_counts)}")
    print(f"Group size distribution: {dict(group_size_counts)}")
    print(f"Cross-split groups: {dict(cross_split_group_counts)}")
    print(
        "Potential groups by class: "
        f"{dict(potential_class_groups)}"
    )
    print("New splits assigned: NO")
    print("Training performed: NO")

    print("\nCreated:")
    print(OUTPUT_CSV)
    print(OUTPUT_JSON)
    print(OUTPUT_TXT)


if __name__ == "__main__":
    main()
