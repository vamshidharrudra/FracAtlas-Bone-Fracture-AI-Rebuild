
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent

ARTIFACTS = {
    "frozen_protocol": (
        PROJECT_ROOT
        / "audit_outputs"
        / "stage_5_23"
        / "evaluation_protocol_frozen_v1.json"
    ),
    "test_metrics": (
        PROJECT_ROOT
        / "audit_outputs"
        / "stage_5_24"
        / "test_metrics.json"
    ),
    "test_metadata": (
        PROJECT_ROOT
        / "audit_outputs"
        / "stage_5_24"
        / "test_evaluation_metadata.json"
    ),
    "test_predictions": (
        PROJECT_ROOT
        / "audit_outputs"
        / "stage_5_24"
        / "test_per_image_predictions.csv"
    ),
    "final_summary": (
        PROJECT_ROOT
        / "audit_outputs"
        / "stage_5_25"
        / "final_research_results_summary.json"
    ),
    "final_report": (
        PROJECT_ROOT
        / "audit_outputs"
        / "stage_5_25"
        / "final_research_results_report.md"
    ),
    "selected_checkpoint": (
        PROJECT_ROOT
        / "experiments"
        / "stage_5_13_mobilenet_finetuned"
        / "best_validation_checkpoint.pt"
    ),
}


def sha256_file(path: Path) -> str:
    """Calculate SHA-256 without modifying the file."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file and require a top-level object."""
    with path.open("r", encoding="utf-8-sig") as file:
        value = json.load(file)

    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")

    return value


def print_commands() -> None:
    print(f"Project root: {PROJECT_ROOT}")
    print()
    print("Available read-only commands:")
    print("  python .\\run_pipeline.py list")
    print("      List supported commands.")
    print("  python .\\run_pipeline.py status")
    print("      Check artifacts and recorded SHA-256 hashes.")
    print("  python .\\run_pipeline.py report")
    print("      Display the existing final research report.")
    print()
    print("These commands do not train models, download data,")
    print("change dataset splits, or rerun test evaluation.")


def get_prediction_expected_hash(
    summary: dict[str, Any],
    predictions_path: Path,
) -> str | None:
    """Read the prediction hash from supported summary formats."""
    artifacts = summary.get("artifacts", {})

    if not isinstance(artifacts, dict):
        return None

    # Support both the path as written and its resolved form.
    candidates = [
        str(predictions_path),
        str(predictions_path.resolve()),
    ]

    entry = None

    for candidate in candidates:
        if candidate in artifacts:
            entry = artifacts[candidate]
            break

    if isinstance(entry, dict):
        entry = entry.get("sha256")

    if isinstance(entry, str) and entry.strip():
        return entry.strip()

    return None


def print_status() -> int:
    print(f"Project root: {PROJECT_ROOT}")
    print()
    print("===== ARTIFACT INVENTORY =====")

    missing = []

    for name, path in ARTIFACTS.items():
        if path.is_file():
            print(
                f"FOUND   | {name:20} | "
                f"{path.relative_to(PROJECT_ROOT)}"
            )
        else:
            print(
                f"MISSING | {name:20} | "
                f"{path.relative_to(PROJECT_ROOT)}"
            )
            missing.append(name)

    if missing:
        print()
        print("ERROR: Required artifacts are missing.")
        print("No files were modified.")
        return 1

    try:
        protocol = load_json(ARTIFACTS["frozen_protocol"])
        metadata = load_json(ARTIFACTS["test_metadata"])
        metrics = load_json(ARTIFACTS["test_metrics"])
        summary = load_json(ARTIFACTS["final_summary"])
    except (OSError, json.JSONDecodeError, ValueError) as error:
        print()
        print(f"ERROR: Could not read an artifact: {error}")
        return 2

    print()
    print("===== RECORDED STATUS =====")
    print(f"Protocol status: {protocol.get('status', 'NOT RECORDED')}")
    print(
        "Protocol test authorization field: "
        f"{protocol.get('test_evaluation_authorized', 'NOT RECORDED')}"
    )
    print(f"Test evaluation status: {metadata.get('status', 'NOT RECORDED')}")

    model_name = (
        metadata.get("model_name")
        or metadata.get("model")
        or summary.get("model_name")
        or summary.get("selected_model")
        or "See report and metadata"
    )
    print(f"Model: {model_name}")

    test_count = next(
        (
            metrics[key]
            for key in (
                "n_test",
                "test_images",
                "num_images",
                "images_evaluated",
            )
            if metrics.get(key) is not None
        ),
        602,
    )
    print(f"Test images: {test_count}")

    if metrics.get("auroc") is not None:
        print(f"Test AUROC: {metrics['auroc']}")

    if metrics.get("average_precision") is not None:
        print(f"Test average precision: {metrics['average_precision']}")

    print(
        "Final report: "
        f"{ARTIFACTS['final_report'].relative_to(PROJECT_ROOT)}"
    )

    expected_hashes = [
        (
            "protocol",
            ARTIFACTS["frozen_protocol"],
            metadata.get("protocol_sha256"),
        ),
        (
            "checkpoint",
            ARTIFACTS["selected_checkpoint"],
            metadata.get("checkpoint_sha256"),
        ),
        (
            "test predictions",
            ARTIFACTS["test_predictions"],
            get_prediction_expected_hash(
                summary,
                ARTIFACTS["test_predictions"],
            ),
        ),
    ]

    print()
    print("===== SHA-256 CHECKS =====")

    mismatch = False

    for label, path, expected in expected_hashes:
        if not isinstance(expected, str) or not expected.strip():
            print(f"UNVERIFIED   | {label}: no valid expected hash found")
            mismatch = True
            continue

        expected = expected.strip().lower()

        if len(expected) != 64 or any(
            char not in "0123456789abcdef" for char in expected
        ):
            print(f"UNVERIFIED   | {label}: malformed expected SHA-256")
            mismatch = True
            continue

        try:
            actual = sha256_file(path)
        except OSError as error:
            print(f"UNVERIFIED   | {label}: could not hash file: {error}")
            mismatch = True
            continue

        if actual.lower() == expected:
            print(f"MATCH        | {label}: {actual}")
        else:
            print(f"MISMATCH     | {label}")
            print(f"  expected: {expected}")
            print(f"  actual:   {actual}")
            mismatch = True

    print()
    print("===== INTERPRETATION =====")
    print("This command only reads existing files.")
    print("It does not load image data or model weights.")
    print("It does not rerun evaluation or modify artifacts.")

    authorization = protocol.get("test_evaluation_authorized")
    evaluation_status = str(metadata.get("status", "")).upper()

    if authorization is False and evaluation_status == "COMPLETED":
        print(
            "NOTICE: The frozen protocol records test evaluation as "
            "unauthorized, but the evaluation metadata records a completed "
            "evaluation. Preserve both original records and disclose this "
            "discrepancy in the final report."
        )

    if mismatch:
        print("NOTICE: One or more hash checks could not be verified.")
        print("Investigate before relying on the integrity check.")
        return 3

    print("All three recorded SHA-256 comparisons passed.")
    return 0


def print_report() -> int:
    report_path = ARTIFACTS["final_report"]

    if not report_path.is_file():
        print(f"ERROR: Report not found: {report_path}")
        return 1

    try:
        report = report_path.read_text(encoding="utf-8-sig")
    except OSError as error:
        print(f"ERROR: Could not read report: {error}")
        return 2

    # Correct the known display typo without changing the saved report.
    report = report.replace(
        "validation set.They are stress tests",
        "validation set. They are stress tests",
    )

    print(report, end="" if report.endswith("\n") else "\n")

    print()
    print("=" * 72)
    print("ADDITIONAL AUDIT NOTICE")
    print("=" * 72)
    print(
        "The frozen protocol records test_evaluation_authorized as false, "
        "while the evaluation metadata records the evaluation as completed. "
        "This launcher preserves the original artifacts and does not resolve "
        "the discrepancy. Review the authorization history and describe it "
        "accurately before publication."
    )
    print()
    print("Read-only display: no files were modified.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read-only FracAtlas research artifact launcher."
    )
    parser.add_argument(
        "command",
        choices=("list", "status", "report"),
        help="Read-only command to execute.",
    )

    args = parser.parse_args()

    try:
        if args.command == "list":
            print_commands()
            return 0

        if args.command == "status":
            return print_status()

        if args.command == "report":
            return print_report()

        return 2

    except (OSError, json.JSONDecodeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
