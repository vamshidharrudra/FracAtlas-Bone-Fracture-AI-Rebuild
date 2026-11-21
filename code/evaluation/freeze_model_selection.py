
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_ROOT.parent

RESULTS_DIR = PROJECT_ROOT / "results"
ANALYSIS_DIR = RESULTS_DIR / "validation_analysis"

CALIBRATION_DIR = (
    ANALYSIS_DIR / "validation_calibration_v1"
)

CALIBRATION_SUMMARY = (
    CALIBRATION_DIR / "validation_calibration_summary.json"
)

VALIDATION_CSV = (
    PROJECT_ROOT
    / "data"
    / "manifests"
    / "split_v1_valid.csv"
)

SELECTED_RUN_NAME = "mobilenet_frozen_full_v1"

SELECTION_RECORD = (
    ANALYSIS_DIR / "final_model_selection_v1.json"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)

    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")

    return value


def main() -> None:

    print("=" * 72)
    print("FRACATLAS FINAL MODEL SELECTION FREEZE")
    print("=" * 72)

    # Never overwrite an existing selection record.
    if SELECTION_RECORD.exists():
        raise FileExistsError(
            "A model-selection record already exists. "
            "Nothing will be overwritten:\n"
            f"{SELECTION_RECORD}"
        )

    calibration = read_json(CALIBRATION_SUMMARY)

    if calibration.get("status") != "COMPLETED":
        raise ValueError(
            "Validation calibration is not marked COMPLETED."
        )

    if calibration.get("test_data_loaded") is not False:
        raise ValueError(
            "Calibration record does not confirm test data was untouched."
        )

    if calibration.get("test_evaluation_performed") is not False:
        raise ValueError(
            "Calibration record reports test evaluation."
        )

    if not VALIDATION_CSV.is_file():
        raise FileNotFoundError(VALIDATION_CSV)

    validation_hash = sha256_file(VALIDATION_CSV)

    if calibration.get("validation_csv_sha256") != validation_hash:
        raise ValueError(
            "Validation CSV hash does not match the calibration record."
        )

    ranking = calibration.get(
        "ranking_by_validation_roc_auc_then_ap"
    )

    if not isinstance(ranking, list) or len(ranking) != 3:
        raise ValueError(
            "Expected three ranked full experiments."
        )

    if ranking[0].get("run_name") != SELECTED_RUN_NAME:
        raise ValueError(
            "The selected model is not ranked first under "
            "the recorded validation AUROC/AP policy."
        )

    models = calibration.get("models")

    if not isinstance(models, list):
        raise ValueError("Calibration model records are missing.")

    matches = [
        item
        for item in models
        if item.get("run_name") == SELECTED_RUN_NAME
    ]

    if len(matches) != 1:
        raise ValueError(
            "Could not identify exactly one selected model record."
        )

    selected = matches[0]

    if selected.get("model_name") != "mobilenet_v3_small":
        raise ValueError("Selected architecture mismatch.")

    threshold_data = selected.get("threshold_calibration")

    if not isinstance(threshold_data, dict):
        raise ValueError("Threshold calibration record is missing.")

    threshold = threshold_data.get("selected_threshold")

    if (
        not isinstance(threshold, (int, float))
        or not math.isfinite(float(threshold))
        or not 0.0 <= float(threshold) <= 1.0
    ):
        raise ValueError("Invalid calibrated threshold.")

    # Verify the selected run and checkpoint against its saved files.
    run_dir = RESULTS_DIR / "experiments" / SELECTED_RUN_NAME

    config = read_json(run_dir / "run_config.json")
    run_summary = read_json(run_dir / "run_summary.json")

    checkpoint_path = run_dir / "best_checkpoint.pt"

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    checkpoint_hash = sha256_file(checkpoint_path)

    if config.get("run_name") != SELECTED_RUN_NAME:
        raise ValueError("Run configuration name mismatch.")

    if config.get("model") != "mobilenet_v3_small":
        raise ValueError("Run configuration architecture mismatch.")

    if config.get("freeze_backbone") is not True:
        raise ValueError("Selected run is not a frozen-backbone run.")

    if config.get("validation_data_sha256") != validation_hash:
        raise ValueError(
            "Selected checkpoint configuration has a different "
            "validation split hash."
        )

    if config.get("test_data_loaded") is not False:
        raise ValueError(
            "Selected training run does not confirm test data untouched."
        )

    if config.get("test_evaluation_performed") is not False:
        raise ValueError(
            "Selected training run reports test evaluation."
        )

    if run_summary.get("status") != "COMPLETED":
        raise ValueError("Selected training run is not completed.")

    if run_summary.get("best_epoch") != selected.get("best_epoch"):
        raise ValueError("Best-epoch record mismatch.")

    if selected.get("checkpoint_sha256") != checkpoint_hash:
        raise ValueError(
            "Checkpoint SHA-256 differs from the calibration record."
        )

    record = {
        "status": "FROZEN_BEFORE_TEST_ACCESS",
        "selection_id": "fracatlas_final_model_selection_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),

        "selected_model": {
            "run_name": SELECTED_RUN_NAME,
            "model_name": "mobilenet_v3_small",
            "freeze_backbone": True,
            "best_epoch": selected.get("best_epoch"),
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha256": checkpoint_hash,
        },

        "classification_threshold": float(threshold),

        "model_selection_policy": {
            "primary_metric": "Validation ROC-AUC",
            "secondary_metric": "Validation Average Precision",
            "ranking": (
                "Highest validation ROC-AUC, followed by "
                "highest validation Average Precision."
            ),
            "selected_rank": 1,
            "reason": (
                "Frozen MobileNetV3-Small ranked first under the "
                "predeclared validation AUROC/AP selection policy."
            ),
        },

        "threshold_selection_policy": {
            "criterion": (
                "Maximum validation balanced accuracy "
                "(equivalent to maximum Youden's J)."
            ),
            "tie_breaking": (
                "Closest threshold to 0.5; if still tied, "
                "choose the higher threshold."
            ),
            "selected_validation_metrics": (
                threshold_data.get(
                    "metrics_at_selected_threshold"
                )
            ),
        },

        "validation_provenance": {
            "csv_path": str(VALIDATION_CSV),
            "csv_sha256": validation_hash,
            "calibration_summary_path": str(CALIBRATION_SUMMARY),
            "calibration_summary_sha256": sha256_file(
                CALIBRATION_SUMMARY
            ),
        },

        "test_data_loaded": False,
        "test_evaluation_performed": False,
        "model_or_threshold_changes_after_test": "PROHIBITED",
    }

    SELECTION_RECORD.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Exclusive creation prevents accidental overwriting.
    with SELECTION_RECORD.open(
        "x",
        encoding="utf-8",
    ) as handle:
        json.dump(
            record,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    print("\nModel selection successfully frozen.")
    print("Selected model:", SELECTED_RUN_NAME)
    print("Best epoch:", selected.get("best_epoch"))
    print("Threshold:", f"{float(threshold):.8f}")
    print("Checkpoint SHA-256:", checkpoint_hash)
    print("\nSelection record:")
    print(SELECTION_RECORD)
    print("\nTest data accessed: NO")
    print("Test evaluation performed: NO")
    print("Existing experiment files modified: NO")


if __name__ == "__main__":
    main()
