
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


# ============================================================
# PROJECT PATHS
# ============================================================

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_ROOT.parent

sys.path.insert(0, str(CODE_ROOT))

from config.settings import resolve_dataset_path
from data.fracatlas_dataset import FracAtlasDataset
from models.model_factory import create_model


RESULTS_DIR = PROJECT_ROOT / "results"
PORTABLE_DATA_DIR = PROJECT_ROOT / "data" / "portable"
MANIFEST_DIR = PORTABLE_DATA_DIR / "manifests"
PORTABLE_MANIFEST_PROVENANCE = (
    PORTABLE_DATA_DIR / "portable_manifest_provenance.json"
)

RUN_NAME = "mobilenet_frozen_full_v1"
MODEL_NAME = "mobilenet_v3_small"
CHECKPOINT_PATH = (
    RESULTS_DIR / "experiments" / RUN_NAME / "best_checkpoint.pt"
)

SELECTION_RECORD = (
    RESULTS_DIR
    / "validation_analysis"
    / "final_model_selection_v1.json"
)

TEST_CSV = MANIFEST_DIR / "split_v1_test.csv"

TEST_OUTPUT_DIR = (
    RESULTS_DIR
    / "test_evaluation"
    / "final_test_v1"
)

TEST_SUMMARY = (
    TEST_OUTPUT_DIR
    / "test_evaluation_summary.json"
)

TEST_PREDICTIONS = (
    TEST_OUTPUT_DIR
    / "test_predictions.csv"
)

OUTPUT_DIR = (
    RESULTS_DIR
    / "explainability"
    / "gradcam_test_v1"
)

IMAGE_SIZE = 224
CPU_THREADS = 8

EXPECTED_TEST_COUNT = 584
EXPECTED_POSITIVE_COUNT = 102
EXPECTED_NEGATIVE_COUNT = 482

EXAMPLES_PER_CATEGORY = 2

CATEGORY_ORDER = ["TN", "FP", "FN", "TP"]

CATEGORY_DESCRIPTIONS = {
    "TN": "True Negative",
    "FP": "False Positive",
    "FN": "False Negative",
    "TP": "True Positive",
}


# ============================================================
# FILE UTILITIES
# ============================================================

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
        data = json.load(handle)

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected a JSON object: {path}"
        )

    return data


def read_csv(path: Path) -> list[dict[str, str]]:

    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:

        rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError(
            f"CSV contains no records: {path}"
        )

    return rows


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:

    if not rows:
        raise ValueError(
            f"Refusing to write an empty CSV: {path}"
        )

    columns = list(rows[0].keys())

    with path.open(
        "x",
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


def write_json(
    path: Path,
    data: dict[str, Any],
) -> None:

    with path.open(
        "x",
        encoding="utf-8",
    ) as handle:

        json.dump(
            data,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )


def safe_filename(value: str) -> str:

    return re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        value,
    ).strip("_")


# ============================================================
# CPU CONFIGURATION
# ============================================================

def configure_cpu() -> None:

    available = os.cpu_count() or 1
    selected = min(CPU_THREADS, available)

    torch.set_num_threads(selected)

    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    print("Available CPU threads:", available)
    print("PyTorch CPU threads:", torch.get_num_threads())
    print("Device: CPU")


def verify_portable_manifest(
    provenance: dict[str, Any],
    original_file: str,
    portable_path: Path,
    recorded_original_sha256: str,
) -> dict[str, str]:
    """Verify a portable CSV and link it to its original recorded hash."""

    records = provenance.get("records")
    if not isinstance(records, list):
        raise ValueError("Portable manifest records are missing.")

    matches = [
        item for item in records
        if isinstance(item, dict)
        and item.get("original_file") == original_file
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Expected one provenance entry for {original_file}; "
            f"found {len(matches)}."
        )

    record = matches[0]

    if record.get("verified") is not True:
        raise ValueError(
            f"Portable conversion was not verified: {original_file}"
        )

    actual_relative_path = (
        portable_path.resolve()
        .relative_to(PROJECT_ROOT.resolve())
        .as_posix()
    )
    expected_relative_path = record.get("portable_file")

    if actual_relative_path != expected_relative_path:
        raise ValueError(
            f"Portable manifest path mismatch for {original_file}: "
            f"{actual_relative_path}"
        )

    if not portable_path.is_file():
        raise FileNotFoundError(portable_path)

    actual_portable_sha256 = sha256_file(portable_path)
    recorded_portable_sha256 = record.get("portable_sha256")

    if actual_portable_sha256 != recorded_portable_sha256:
        raise ValueError(
            f"Portable CSV SHA-256 mismatch: {portable_path}"
        )

    recorded_original = record.get("original_sha256")

    if recorded_original != recorded_original_sha256:
        raise ValueError(
            f"Original CSV provenance mismatch: {original_file}"
        )

    return {
        "original_sha256": recorded_original,
        "portable_sha256": actual_portable_sha256,
    }


# ============================================================
# VERIFY FROZEN MODEL AND TEST OUTPUTS
# ============================================================

def verify_provenance() -> dict[str, Any]:

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            "Grad-CAM output directory already exists. "
            "Nothing will be overwritten:\n"
            f"{OUTPUT_DIR}"
        )

    selection = read_json(SELECTION_RECORD)
    test_summary = read_json(TEST_SUMMARY)
    portable_provenance = read_json(PORTABLE_MANIFEST_PROVENANCE)

    if portable_provenance.get("schema_version") != 1:
        raise ValueError("Unexpected portable manifest provenance schema.")

    if portable_provenance.get("original_csv_files_modified") is not False:
        raise ValueError("Original CSV preservation check failed.")

    if portable_provenance.get("reserved_test_images_loaded") is not False:
        raise ValueError("Portable conversion record reports test image access.")

    if portable_provenance.get("test_evaluation_performed") is not False:
        raise ValueError("Portable conversion record reports test evaluation.")

    if selection.get("status") != "FROZEN_BEFORE_TEST_ACCESS":
        raise ValueError(
            "Model selection is not frozen."
        )

    if test_summary.get("status") != "COMPLETED":
        raise ValueError(
            "Final test evaluation is not completed."
        )

    if test_summary.get("evaluation_name") != "final_test_v1":
        raise ValueError(
            "Unexpected test evaluation record."
        )

    selected_model = selection.get("selected_model")

    if not isinstance(selected_model, dict):
        raise ValueError(
            "Selected model information is missing."
        )

    if selected_model.get("run_name") != RUN_NAME:
        raise ValueError(
            "Selected run-name mismatch."
        )

    if selected_model.get("model_name") != MODEL_NAME:
        raise ValueError(
            "Selected architecture mismatch."
        )

    if selected_model.get("freeze_backbone") is not True:
        raise ValueError(
            "Selected backbone is not frozen."
        )

    # --------------------------------------------------------
    # THRESHOLD VERIFICATION
    # --------------------------------------------------------
    # The frozen selection record is the source of truth.
    # Do not compare against a rounded hardcoded constant.

    threshold = float(
        selection.get("classification_threshold")
    )

    if not np.isfinite(threshold):
        raise ValueError(
            "Frozen threshold is not finite."
        )

    if not 0.0 <= threshold <= 1.0:
        raise ValueError(
            "Frozen threshold is outside [0, 1]."
        )

    test_threshold = float(
        test_summary["threshold"]["value"]
    )

    # Both values originate from the same frozen selection.
    if not np.isclose(
        threshold,
        test_threshold,
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError(
            "Frozen selection threshold and test threshold differ: "
            f"selection={threshold:.12f}, "
            f"test={test_threshold:.12f}"
        )

    print("\nThreshold verification passed.")
    print("Frozen threshold:", f"{threshold:.12f}")
    print("Test threshold:", f"{test_threshold:.12f}")

    # --------------------------------------------------------
    # CHECKPOINT VERIFICATION
    # --------------------------------------------------------

    checkpoint_path = CHECKPOINT_PATH

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            checkpoint_path
        )

    checkpoint_hash = sha256_file(
        checkpoint_path
    )

    if checkpoint_hash != selected_model.get(
        "checkpoint_sha256"
    ):
        raise ValueError(
            "Selected checkpoint SHA-256 mismatch."
        )

    # --------------------------------------------------------
    # VALIDATION PROVENANCE
    # --------------------------------------------------------

    validation_csv = (
        MANIFEST_DIR / "split_v1_valid.csv"
    )

    if not validation_csv.is_file():
        raise FileNotFoundError(validation_csv)

    recorded_validation_hash = (
        selection.get("validation_provenance", {})
        .get("csv_sha256")
    )

    validation_provenance = verify_portable_manifest(
        provenance=portable_provenance,
        original_file="data/manifests/split_v1_valid.csv",
        portable_path=validation_csv,
        recorded_original_sha256=recorded_validation_hash,
    )

    # Keep the original hash for the frozen training/checkpoint chain.
    validation_hash = validation_provenance["original_sha256"]
    portable_validation_hash = validation_provenance["portable_sha256"]

    # --------------------------------------------------------
    # TEST DATA PROVENANCE
    # --------------------------------------------------------

    if not TEST_CSV.is_file():
        raise FileNotFoundError(TEST_CSV)

    recorded_test_hash = (
        test_summary.get("test_data", {})
        .get("csv_sha256")
    )

    test_provenance = verify_portable_manifest(
        provenance=portable_provenance,
        original_file="data/manifests/split_v1_test.csv",
        portable_path=TEST_CSV,
        recorded_original_sha256=recorded_test_hash,
    )

    # Keep the original evaluation hash as the test provenance value.
    test_csv_hash = test_provenance["original_sha256"]
    portable_test_csv_hash = test_provenance["portable_sha256"]

    if not TEST_PREDICTIONS.is_file():
        raise FileNotFoundError(TEST_PREDICTIONS)

    # --------------------------------------------------------
    # TRAINING RUN VERIFICATION
    # --------------------------------------------------------

    run_dir = (
        RESULTS_DIR
        / "experiments"
        / RUN_NAME
    )

    config = read_json(
        run_dir / "run_config.json"
    )

    run_summary = read_json(
        run_dir / "run_summary.json"
    )

    if config.get("run_name") != RUN_NAME:
        raise ValueError(
            "Training run-name mismatch."
        )

    if config.get("model") != MODEL_NAME:
        raise ValueError(
            "Training model mismatch."
        )

    if config.get("freeze_backbone") is not True:
        raise ValueError(
            "Training configuration does not confirm frozen backbone."
        )

    if config.get("image_size") != IMAGE_SIZE:
        raise ValueError(
            "Unexpected training image size."
        )

    if config.get("validation_data_sha256") != validation_hash:
        raise ValueError(
            "Training run validation provenance mismatch."
        )

    if config.get("test_data_loaded") is not False:
        raise ValueError(
            "Training configuration reports test data loaded."
        )

    if config.get("test_evaluation_performed") is not False:
        raise ValueError(
            "Training configuration reports test evaluation."
        )

    if run_summary.get("status") != "COMPLETED":
        raise ValueError(
            "Selected training run is not completed."
        )

    if (
        run_summary.get("best_epoch")
        != selected_model.get("best_epoch")
    ):
        raise ValueError(
            "Selected best-epoch record mismatch."
        )

    if (
        test_summary.get("selected_model", {}).get("run_name")
        != RUN_NAME
    ):
        raise ValueError(
            "Final test summary model mismatch."
        )

    if (
        test_summary.get("selected_model", {}).get(
            "checkpoint_sha256"
        )
        != checkpoint_hash
    ):
        raise ValueError(
            "Final test summary checkpoint hash mismatch."
        )

    print("\nFrozen model selection verified.")
    print("Selected run:", RUN_NAME)
    print("Best epoch:", selected_model.get("best_epoch"))
    print("Threshold:", f"{threshold:.12f}")
    print("Checkpoint SHA-256:", checkpoint_hash)
    print("Original validation CSV SHA-256:", validation_hash)
    print("Portable validation CSV SHA-256:", portable_validation_hash)
    print("Original test CSV SHA-256:", test_csv_hash)
    print("Portable test CSV SHA-256:", portable_test_csv_hash)

    return {
        "selection": selection,
        "test_summary": test_summary,
        "threshold": threshold,
        "checkpoint_path": checkpoint_path,
        "checkpoint_sha256": checkpoint_hash,
        "validation_sha256": validation_hash,
        "portable_validation_sha256": portable_validation_hash,
        "test_csv_sha256": test_csv_hash,
        "portable_test_csv_sha256": portable_test_csv_hash,
    }


# ============================================================
# LOAD SELECTED MODEL
# ============================================================

def load_model(
    verified: dict[str, Any],
) -> torch.nn.Module:

    checkpoint_path = verified["checkpoint_path"]

    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
        )

    if not isinstance(checkpoint, dict):
        raise ValueError(
            "Invalid checkpoint structure."
        )

    if checkpoint.get("model_name") != MODEL_NAME:
        raise ValueError(
            "Checkpoint architecture mismatch."
        )

    checkpoint_config = checkpoint.get("run_config")

    if not isinstance(checkpoint_config, dict):
        raise ValueError(
            "Checkpoint run configuration is missing."
        )

    if checkpoint_config.get("run_name") != RUN_NAME:
        raise ValueError(
            "Checkpoint run-name mismatch."
        )

    if (
        checkpoint_config.get("validation_data_sha256")
        != verified["validation_sha256"]
    ):
        raise ValueError(
            "Checkpoint validation provenance mismatch."
        )

    state_dict = checkpoint.get("model_state_dict")

    if not isinstance(state_dict, dict):
        raise ValueError(
            "Checkpoint model state dictionary is missing."
        )

    # pretrained=False because the complete trained model
    # state is loaded from our saved checkpoint.
    model = create_model(
        model_name=MODEL_NAME,
        pretrained=False,
        freeze_backbone=True,
    )

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model.eval()

    return model


# ============================================================
# VERIFY TEST PREDICTIONS AGAINST THE TEST MANIFEST
# ============================================================

def load_and_validate_examples(
    dataset: FracAtlasDataset,
    threshold: float,
) -> tuple[list[dict[str, Any]], dict[str, int]]:

    prediction_rows = read_csv(
        TEST_PREDICTIONS
    )

    if len(prediction_rows) != len(dataset):
        raise ValueError(
            "Prediction count differs from test dataset count."
        )

    records_by_id = {
        str(row["image_id_normalized"]).strip().casefold(): (
            index,
            row,
        )
        for index, row in enumerate(dataset.records)
    }

    if len(records_by_id) != len(dataset):
        raise ValueError(
            "Duplicate test IDs in dataset manifest."
        )

    examples = []

    category_counts = {
        category: 0
        for category in CATEGORY_ORDER
    }

    seen_ids = set()

    for prediction in prediction_rows:

        image_id = (
            str(prediction["image_id"])
            .strip()
            .casefold()
        )

        if image_id in seen_ids:
            raise ValueError(
                f"Duplicate prediction ID: {image_id}"
            )

        seen_ids.add(image_id)

        if image_id not in records_by_id:
            raise ValueError(
                f"Prediction image is absent from test CSV: {image_id}"
            )

        dataset_index, dataset_row = records_by_id[
            image_id
        ]

        actual = int(
            prediction["true_label"]
        )

        predicted = int(
            prediction["predicted_label"]
        )

        probability = float(
            prediction["fracture_probability"]
        )

        manifest_label = int(
            dataset_row["label"]
        )

        if actual != manifest_label:
            raise ValueError(
                f"Label mismatch for {image_id}"
            )

        if not np.isclose(
            float(prediction["threshold"]),
            threshold,
            rtol=0,
            atol=1e-12,
        ):
            raise ValueError(
                f"Threshold mismatch for {image_id}"
            )

        if not np.isfinite(probability):
            raise ValueError(
                f"Non-finite probability for {image_id}"
            )

        if not 0.0 <= probability <= 1.0:
            raise ValueError(
                f"Probability outside [0,1] for {image_id}"
            )

        expected_prediction = int(
            probability >= threshold
        )

        if predicted != expected_prediction:
            raise ValueError(
                f"Prediction does not match frozen threshold: {image_id}"
            )

        if actual == 0 and predicted == 0:
            category = "TN"

        elif actual == 0 and predicted == 1:
            category = "FP"

        elif actual == 1 and predicted == 0:
            category = "FN"

        else:
            category = "TP"

        category_counts[category] += 1

        examples.append(
            {
                "image_id": image_id,
                "dataset_index": dataset_index,
                "true_label": actual,
                "predicted_label": predicted,
                "probability": probability,
                "threshold": threshold,
                "category": category,
                "distance_from_threshold": abs(
                    probability - threshold
                ),
                "image_path": str(
                    dataset_row["source_image_path"]
                ),
            }
        )

    if len(seen_ids) != len(dataset):
        raise ValueError(
            "Not every test image has a saved prediction."
        )

    # Verify category counts against final test metrics.
    metrics = read_json(TEST_SUMMARY)["metrics"]

    expected_counts = {
        "TN": int(metrics["true_negative"]),
        "FP": int(metrics["false_positive"]),
        "FN": int(metrics["false_negative"]),
        "TP": int(metrics["true_positive"]),
    }

    if category_counts != expected_counts:
        raise ValueError(
            "Prediction categories do not match the final "
            f"test confusion matrix. Actual={category_counts}, "
            f"expected={expected_counts}"
        )

    return examples, category_counts


# ============================================================
# SELECT REPRESENTATIVE EXAMPLES
# ============================================================

def select_representative_cases(
    examples: list[dict[str, Any]],
) -> list[dict[str, Any]]:

    selected = []

    for category in CATEGORY_ORDER:

        category_examples = [
            item
            for item in examples
            if item["category"] == category
        ]

        if not category_examples:
            raise ValueError(
                f"No examples available for category {category}."
            )

        # Example closest to the frozen threshold.
        nearest = min(
            category_examples,
            key=lambda item: (
                item["distance_from_threshold"],
                item["image_id"],
            ),
        )

        selected.append(
            {
                **nearest,
                "selection_reason": "NEAREST_TO_THRESHOLD",
            }
        )

        if (
            EXAMPLES_PER_CATEGORY >= 2
            and len(category_examples) > 1
        ):

            # Example farthest from the frozen threshold.
            farthest = max(
                category_examples,
                key=lambda item: (
                    item["distance_from_threshold"],
                    item["image_id"],
                ),
            )

            if (
                farthest["image_id"]
                != nearest["image_id"]
            ):
                selected.append(
                    {
                        **farthest,
                        "selection_reason": "FARTHEST_FROM_THRESHOLD",
                    }
                )

    return selected


# ============================================================
# GRAD-CAM GENERATION
# ============================================================

def generate_gradcam(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    target_layer: torch.nn.Module,
) -> np.ndarray:

    activation_store: dict[str, torch.Tensor] = {}
    gradient_store: dict[str, torch.Tensor] = {}

    def forward_hook(
        module: torch.nn.Module,
        module_input: tuple[torch.Tensor, ...],
        module_output: torch.Tensor,
    ) -> None:

        if not isinstance(module_output, torch.Tensor):
            raise TypeError(
                "Grad-CAM target layer did not return a tensor."
            )

        activation_store["activation"] = module_output

        if not module_output.requires_grad:
            raise RuntimeError(
                "Target activation does not require gradients."
            )

        module_output.register_hook(
            lambda gradient: gradient_store.__setitem__(
                "gradient",
                gradient,
            )
        )

    handle = target_layer.register_forward_hook(
        forward_hook
    )

    try:

        model.zero_grad(set_to_none=True)

        input_tensor = (
            input_tensor.detach()
            .clone()
            .requires_grad_(True)
        )

        # Forward pass with autograd enabled.
        logits = model(input_tensor)

        if logits.shape != (1, 1):
            raise ValueError(
                f"Unexpected output shape: {logits.shape}"
            )

        # Target the positive fracture-class logit.
        positive_logit = logits[0, 0]

        positive_logit.backward()

        if (
            "activation" not in activation_store
            or "gradient" not in gradient_store
        ):
            raise RuntimeError(
                "Grad-CAM activations or gradients were not captured."
            )

        activations = activation_store["activation"].detach()
        gradients = gradient_store["gradient"].detach()

        if activations.ndim != 4:
            raise ValueError(
                f"Expected 4D feature maps, received {activations.shape}"
            )

        # Average gradients over spatial dimensions.
        weights = gradients.mean(
            dim=(2, 3),
            keepdim=True,
        )

        cam = torch.sum(
            weights * activations,
            dim=1,
            keepdim=True,
        )

        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )

        cam = cam[0, 0]

        cam_min = cam.min()
        cam_max = cam.max()

        cam = (
            (cam - cam_min)
            / (cam_max - cam_min + 1e-8)
        )

        result = cam.detach().cpu().numpy()

        if not np.isfinite(result).all():
            raise RuntimeError(
                "Grad-CAM map contains non-finite values."
            )

        return result

    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)


# ============================================================
# LOAD DISPLAY IMAGE
# ============================================================

def load_display_image(
    dataset: FracAtlasDataset,
    dataset_index: int,
) -> Image.Image:

    row = dataset.records[dataset_index]

    image_path = resolve_dataset_path(row["source_image_path"])

    with Image.open(image_path) as source:

        image = source.convert("RGB")
        image.load()

    # This reuses the same aspect-ratio-preserving resize
    # and black-padding preprocessing from the dataset.
    image = dataset._resize_and_pad(image)

    return image


# ============================================================
# SAVE INDIVIDUAL GRAD-CAM FIGURES
# ============================================================

def save_gradcam_figure(
    image: Image.Image,
    cam: np.ndarray,
    case: dict[str, Any],
    output_path: Path,
) -> None:

    figure, axes = plt.subplots(
        1,
        3,
        figsize=(13, 4.6),
    )

    axes[0].imshow(image)
    axes[0].set_title("Preprocessed X-ray")

    axes[1].imshow(
        cam,
        cmap="jet",
        vmin=0,
        vmax=1,
    )

    axes[1].set_title("Grad-CAM heatmap")

    axes[2].imshow(image)

    axes[2].imshow(
        cam,
        cmap="jet",
        alpha=0.42,
        vmin=0,
        vmax=1,
    )

    axes[2].set_title("Grad-CAM overlay")

    for axis in axes:
        axis.axis("off")

    actual_label = (
        "Fractured"
        if case["true_label"] == 1
        else "Non-fractured"
    )

    predicted_label = (
        "Fractured"
        if case["predicted_label"] == 1
        else "Non-fractured"
    )

    figure.suptitle(
        f"{case['category']} — "
        f"{CATEGORY_DESCRIPTIONS[case['category']]}\n"
        f"ID: {case['image_id']} | "
        f"True: {actual_label} | "
        f"Predicted: {predicted_label} | "
        f"Probability: {case['probability']:.4f} | "
        f"Threshold: {case['threshold']:.8f}",
        fontsize=10,
    )

    figure.tight_layout(
        rect=(0, 0, 1, 0.86)
    )

    figure.savefig(
        output_path,
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(figure)


# ============================================================
# SAVE INDIVIDUAL OVERLAY
# ============================================================

def save_overlay(
    image: Image.Image,
    cam: np.ndarray,
    output_path: Path,
) -> None:

    figure, axis = plt.subplots(
        figsize=(4.5, 4.5)
    )

    axis.imshow(image)

    axis.imshow(
        cam,
        cmap="jet",
        alpha=0.42,
        vmin=0,
        vmax=1,
    )

    axis.axis("off")

    figure.tight_layout(pad=0)

    figure.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
        pad_inches=0,
    )

    plt.close(figure)


# ============================================================
# CONTACT SHEET
# ============================================================

def save_contact_sheet(
    generated_items: list[dict[str, Any]],
    output_path: Path,
) -> None:

    if not generated_items:
        raise ValueError(
            "No Grad-CAM images were generated."
        )

    columns = 4

    rows = int(
        np.ceil(len(generated_items) / columns)
    )

    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(16, 4.5 * rows),
        squeeze=False,
    )

    for axis in axes.flat:
        axis.axis("off")

    for index, item in enumerate(generated_items):

        row_index = index // columns
        column_index = index % columns

        with Image.open(
            item["overlay_path"]
        ) as source:

            image = source.convert("RGB")

        axis = axes[row_index, column_index]

        axis.imshow(image)

        axis.set_title(
            f"{item['category']} | {item['image_id']}",
            fontsize=8,
        )

        axis.axis("off")

    figure.suptitle(
        "Grad-CAM Representative Test Cases",
        fontsize=15,
    )

    figure.tight_layout(
        rect=(0, 0, 1, 0.96)
    )

    figure.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(figure)


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print("=" * 76)
    print("FRACATLAS GRAD-CAM EXPLAINABILITY")
    print("=" * 76)

    # Verify selection record, threshold, checkpoint and test
    # prediction provenance before loading any test images.
    verified = verify_provenance()

    print("\nLoading test dataset manifest...")

    dataset = FracAtlasDataset(
        csv_path=TEST_CSV,
        image_size=IMAGE_SIZE,
        augment=False,
        expected_split="test",
    )

    if len(dataset) != EXPECTED_TEST_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_TEST_COUNT} test images, "
            f"found {len(dataset)}."
        )

    labels = [
        int(row["label"])
        for row in dataset.records
    ]

    positive_count = sum(labels)
    negative_count = len(labels) - positive_count

    if positive_count != EXPECTED_POSITIVE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_POSITIVE_COUNT} fractured images, "
            f"found {positive_count}."
        )

    if negative_count != EXPECTED_NEGATIVE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_NEGATIVE_COUNT} non-fractured images, "
            f"found {negative_count}."
        )

    examples, category_counts = load_and_validate_examples(
        dataset,
        verified["threshold"],
    )

    print("\nVerified prediction categories:")

    for category in CATEGORY_ORDER:
        print(
            f"{category} — "
            f"{CATEGORY_DESCRIPTIONS[category]}: "
            f"{category_counts[category]}"
        )

    # --------------------------------------------------------
    # SELECT REPRESENTATIVE CASES
    # --------------------------------------------------------

    selected_cases = select_representative_cases(
        examples
    )

    print("\nSelected representative cases:")

    for case in selected_cases:
        print(
            case["category"],
            "|",
            case["image_id"],
            "|",
            case["selection_reason"],
            "| probability=",
            f"{case['probability']:.6f}",
        )

    # --------------------------------------------------------
    # LOAD SELECTED MODEL
    # --------------------------------------------------------

    model = load_model(verified)

    # Final spatial feature block of MobileNetV3-Small.
    target_layer = model.features[-1]

    print("\nGrad-CAM target layer:")
    print(target_layer)

    # --------------------------------------------------------
    # CREATE OUTPUT DIRECTORY
    # --------------------------------------------------------

    # The script has not created or changed anything until now.
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    generated_items = []
    manifest_rows = []

    # --------------------------------------------------------
    # GENERATE GRAD-CAM
    # --------------------------------------------------------

    for index, case in enumerate(
        selected_cases,
        start=1,
    ):

        image_id = case["image_id"]

        print(
            f"\nGenerating Grad-CAM {index}/"
            f"{len(selected_cases)}: "
            f"{image_id} ({case['category']})"
        )

        sample = dataset[
            case["dataset_index"]
        ]

        if sample["image_id"] != image_id:
            raise RuntimeError(
                f"Dataset image ID mismatch: {image_id}"
            )

        input_tensor = sample["image"].unsqueeze(0)

        cam = generate_gradcam(
            model=model,
            input_tensor=input_tensor,
            target_layer=target_layer,
        )

        display_image = load_display_image(
            dataset,
            case["dataset_index"],
        )

        filename_stem = (
            f"{index:02d}_"
            f"{case['category']}_"
            f"{safe_filename(image_id)}"
        )

        figure_path = (
            OUTPUT_DIR
            / f"{filename_stem}_gradcam.png"
        )

        overlay_path = (
            OUTPUT_DIR
            / f"{filename_stem}_overlay.png"
        )

        save_gradcam_figure(
            display_image,
            cam,
            case,
            figure_path,
        )

        save_overlay(
            display_image,
            cam,
            overlay_path,
        )

        generated_items.append(
            {
                **case,
                "gradcam_file": figure_path.name,
                "overlay_file": overlay_path.name,
                "overlay_path": overlay_path,
            }
        )

        manifest_rows.append(
            {
                "image_id": image_id,
                "category": case["category"],
                "selection_reason": case["selection_reason"],
                "true_label": case["true_label"],
                "predicted_label": case["predicted_label"],
                "fracture_probability": case["probability"],
                "fixed_threshold": verified["threshold"],
                "distance_from_threshold": (
                    case["distance_from_threshold"]
                ),
                "gradcam_file": figure_path.name,
                "overlay_file": overlay_path.name,
            }
        )

    # --------------------------------------------------------
    # CONTACT SHEET
    # --------------------------------------------------------

    save_contact_sheet(
        generated_items,
        OUTPUT_DIR / "gradcam_contact_sheet.png",
    )

    # --------------------------------------------------------
    # MANIFEST
    # --------------------------------------------------------

    write_csv(
        OUTPUT_DIR / "gradcam_case_manifest.csv",
        manifest_rows,
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    summary = {
        "status": "COMPLETED",
        "analysis_name": "gradcam_test_v1",

        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "model": {
            "run_name": RUN_NAME,
            "model_name": MODEL_NAME,
            "best_epoch": 10,
            "target_layer": "model.features[-1]",
            "checkpoint_sha256": verified[
                "checkpoint_sha256"
            ],
        },

        "threshold": verified["threshold"],

        "source": {
            "test_prediction_file": (
                TEST_PREDICTIONS.relative_to(PROJECT_ROOT).as_posix()
            ),
            "test_csv": TEST_CSV.relative_to(PROJECT_ROOT).as_posix(),
            "test_csv_sha256": verified["test_csv_sha256"],
            "portable_test_csv_sha256": verified[
                "portable_test_csv_sha256"
            ],
            "portable_manifest_provenance": (
                PORTABLE_MANIFEST_PROVENANCE
                .relative_to(PROJECT_ROOT)
                .as_posix()
            ),
        },

        "method": {
            "name": "Grad-CAM",
            "target_score": (
                "Positive-class raw logit for the fracture class."
            ),
            "feature_layer": (
                "Final spatial feature block: model.features[-1]."
            ),
            "preprocessing": (
                "Existing FracAtlasDataset preprocessing: "
                "RGB conversion, aspect-ratio-preserving resize, "
                "square padding to 224x224, ImageNet normalization."
            ),
            "augmentation": "None",
            "heatmap_normalization": (
                "Each heatmap independently normalized to [0, 1]."
            ),
        },

        "case_selection": {
            "categories": CATEGORY_ORDER,
            "examples_per_category": EXAMPLES_PER_CATEGORY,
            "selection_method": (
                "One case nearest to the fixed threshold and one "
                "case farthest from the fixed threshold per category."
            ),
            "full_test_category_counts": category_counts,
            "selected_case_count": len(selected_cases),
        },

        "limitations": [
            "Grad-CAM highlights spatial features associated with "
            "the model output; it does not establish clinical causation.",
            "Heatmap intensity is not a probability or calibrated "
            "confidence score.",
            "Visual explanations do not replace radiologist review.",
            "Representative examples are not a statistical evaluation.",
        ],

        "classification_metrics_recomputed": False,
        "classification_threshold_changed": False,
        "model_selection_changed": False,
        "model_training_performed": False,

        "outputs": [
            "gradcam_contact_sheet.png",
            "gradcam_case_manifest.csv",
            "gradcam_summary.json",
        ] + [
            item["gradcam_file"]
            for item in generated_items
        ] + [
            item["overlay_file"]
            for item in generated_items
        ],
    }

    write_json(
        OUTPUT_DIR / "gradcam_summary.json",
        summary,
    )

    # --------------------------------------------------------
    # COMPLETION
    # --------------------------------------------------------

    print("\n" + "=" * 76)
    print("GRAD-CAM COMPLETED")
    print("=" * 76)

    print("Selected representative cases:", len(selected_cases))

    print("\nFull test prediction categories:")
    for category in CATEGORY_ORDER:
        print(
            category,
            ":",
            category_counts[category],
        )

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nClassification metrics recalculated: NO")
    print("Threshold changed: NO")
    print("Model selection changed: NO")
    print("Model training performed: NO")


if __name__ == "__main__":
    configure_cpu()
    main()
