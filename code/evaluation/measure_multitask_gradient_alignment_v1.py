
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from data.fracatlas_multitask_dataset_v2 import (
    FracAtlasMultiTaskDataset,
)

from models.multitask_architecture_v1 import (
    MobileNetV3SmallMultiTask384,
)


# ============================================================
# CONFIGURATION
# ============================================================

RUN_ROOT = (
    ROOT / "results" / "experiments"
    / "fracture_evidence_study_v2"
)

OUTPUT = (
    ROOT / "results" / "development_analysis"
    / "multitask_gradient_alignment_v1"
)

SEEDS = [42, 123, 2026]

CPU_THREADS = 8
BATCH_SIZE = 4
BATCHES = 4

CLASSIFICATION_POS_WEIGHT = 2252.0 / 478.0

SEGMENTATION_POSITIVE_WEIGHT = (
    0.5 / (478.0 / 2730.0)
)

SEGMENTATION_NEGATIVE_WEIGHT = (
    0.5 / (2252.0 / 2730.0)
)

SEGMENTATION_BCE_WEIGHT = 0.5
SEGMENTATION_DICE_WEIGHT = 0.5
SEGMENTATION_TASK_WEIGHT = 0.5

EXPECTED_CHECKPOINT_SHA256 = (
    "ecb711054d471b27c31bf0119c0cdecd6324f48280c007"
    "f8e3140906839f86c5"
)

EPSILON = 1e-12


# ============================================================
# HELPERS
# ============================================================

def write_csv(path: Path, rows: list[dict]):
    if not rows:
        raise ValueError("No diagnostic records to write.")

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def load_saved_model(seed: int):
    run_dir = RUN_ROOT / f"multitask_seed_{seed}"

    summary_path = run_dir / "run_summary.json"
    checkpoint_path = run_dir / "best_checkpoint.pt"

    if not summary_path.is_file():
        raise FileNotFoundError(summary_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    with summary_path.open("r", encoding="utf-8") as file:
        run_summary = json.load(file)

    if run_summary.get("status") != "COMPLETED":
        raise ValueError(f"Incomplete experiment: seed {seed}")

    if run_summary.get("model_type") != "multitask":
        raise ValueError(f"Unexpected model type: seed {seed}")

    if (
        run_summary.get("checkpoint_source_sha256")
        != EXPECTED_CHECKPOINT_SHA256
    ):
        raise ValueError(
            f"Baseline initialization provenance mismatch: {seed}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if (
        checkpoint.get("checkpoint_source_sha256")
        != EXPECTED_CHECKPOINT_SHA256
    ):
        raise ValueError(
            f"Checkpoint source mismatch: seed {seed}"
        )

    model = MobileNetV3SmallMultiTask384()

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    return model, run_summary


def select_fixed_balanced_batches(dataset):
    negative_indices = [
        i for i, row in enumerate(dataset.records)
        if row["label"] == 0
    ]

    positive_indices = [
        i for i, row in enumerate(dataset.records)
        if row["label"] == 1
    ]

    required = BATCHES * (BATCH_SIZE // 2)

    if len(negative_indices) < required:
        raise ValueError("Not enough negative training images.")

    if len(positive_indices) < required:
        raise ValueError("Not enough positive training images.")

    batches = []

    for batch_index in range(BATCHES):
        start = batch_index * (BATCH_SIZE // 2)
        end = start + (BATCH_SIZE // 2)

        indices = (
            negative_indices[start:end]
            + positive_indices[start:end]
        )

        if len(indices) != BATCH_SIZE:
            raise ValueError("Unexpected diagnostic batch size.")

        batches.append(indices)

    return batches


def make_batch(dataset, indices):
    samples = [dataset[index] for index in indices]

    return {
        "image": torch.stack(
            [sample["image"] for sample in samples]
        ),
        "label": torch.stack(
            [sample["label"] for sample in samples]
        ),
        "mask": torch.stack(
            [sample["mask"] for sample in samples]
        ),
        "image_ids": [
            sample["image_id"] for sample in samples
        ],
    }


# ============================================================
# MATCHED LOSS FUNCTIONS
# ============================================================

def classification_loss(logits, labels):
    return F.binary_cross_entropy_with_logits(
        logits,
        labels,
        pos_weight=torch.tensor(
            CLASSIFICATION_POS_WEIGHT,
            dtype=torch.float32,
        ),
    )


def segmentation_loss(logits, masks, labels):
    bce_map = F.binary_cross_entropy_with_logits(
        logits,
        masks,
        reduction="none",
    )

    bce_per_image = (
        bce_map.flatten(start_dim=1).mean(dim=1)
    )

    probabilities = torch.sigmoid(logits).flatten(start_dim=1)
    targets = masks.flatten(start_dim=1)

    intersection = (
        probabilities * targets
    ).sum(dim=1)

    denominator = (
        probabilities.sum(dim=1)
        + targets.sum(dim=1)
    )

    dice_score = (
        2.0 * intersection + 1.0
    ) / (
        denominator + 1.0
    )

    dice_per_image = 1.0 - dice_score

    per_image_loss = (
        SEGMENTATION_BCE_WEIGHT * bce_per_image
        + SEGMENTATION_DICE_WEIGHT * dice_per_image
    )

    weights = torch.where(
        labels >= 0.5,
        torch.full_like(labels, SEGMENTATION_POSITIVE_WEIGHT),
        torch.full_like(labels, SEGMENTATION_NEGATIVE_WEIGHT),
    )

    return (per_image_loss * weights).mean()


# ============================================================
# GRADIENT UTILITIES
# ============================================================

def flatten_gradients(parameters, gradients, selected_ids=None):
    values = []

    for parameter, gradient in zip(parameters, gradients):
        if selected_ids is not None:
            if id(parameter) not in selected_ids:
                continue

        if gradient is None:
            values.append(
                torch.zeros_like(parameter).reshape(-1)
            )
        else:
            values.append(
                gradient.detach().reshape(-1)
            )

    if not values:
        return torch.empty(0, dtype=torch.float32)

    return torch.cat(values).float()


def vector_metrics(classification_vector, segmentation_vector):
    cls_norm = float(
        torch.linalg.vector_norm(classification_vector)
    )

    seg_norm = float(
        torch.linalg.vector_norm(segmentation_vector)
    )

    if cls_norm <= EPSILON or seg_norm <= EPSILON:
        cosine = None
    else:
        cosine = float(
            torch.dot(
                classification_vector,
                segmentation_vector,
            ) / (cls_norm * seg_norm)
        )

    weighted_segmentation = (
        SEGMENTATION_TASK_WEIGHT * segmentation_vector
    )

    combined = (
        classification_vector + weighted_segmentation
    )

    combined_norm = float(
        torch.linalg.vector_norm(combined)
    )

    weighted_gradient_ratio = (
        SEGMENTATION_TASK_WEIGHT * seg_norm
    ) / (cls_norm + EPSILON)

    combined_to_classification_ratio = (
        combined_norm / (cls_norm + EPSILON)
    )

    return {
        "classification_gradient_norm": cls_norm,
        "segmentation_gradient_norm": seg_norm,
        "gradient_cosine_similarity": cosine,
        "weighted_segmentation_to_classification_norm_ratio": (
            weighted_gradient_ratio
        ),
        "combined_to_classification_gradient_ratio": (
            combined_to_classification_ratio
        ),
    }


def calculate_group_gradients(model, batch, seed, batch_index):
    model.eval()

    images = batch["image"]
    labels = batch["label"]
    masks = batch["mask"]

    output = model(images)

    cls_loss = classification_loss(
        output["classification_logits"],
        labels,
    )

    seg_loss = segmentation_loss(
        output["localization_logits"],
        masks,
        labels,
    )

    if not torch.isfinite(cls_loss) or not torch.isfinite(seg_loss):
        raise RuntimeError("Non-finite diagnostic loss.")

    shared_parameters = list(
        model.encoder.features.parameters()
    )

    # Classification-only gradient with respect to the shared encoder.
    cls_gradients = torch.autograd.grad(
        cls_loss,
        shared_parameters,
        retain_graph=True,
        allow_unused=True,
    )

    # Segmentation-only gradient with respect to the shared encoder.
    seg_gradients = torch.autograd.grad(
        seg_loss,
        shared_parameters,
        retain_graph=False,
        allow_unused=True,
    )

    full_cls_vector = flatten_gradients(
        shared_parameters,
        cls_gradients,
    )

    full_seg_vector = flatten_gradients(
        shared_parameters,
        seg_gradients,
    )

    groups = {
        "early_stride2_4": model.encoder.features[0:2],
        "stride8": model.encoder.features[2:4],
        "stride16": model.encoder.features[4:9],
        "stride32": model.encoder.features[9:13],
    }

    results = []

    for group_name, module in groups.items():
        group_parameter_ids = {
            id(parameter)
            for parameter in module.parameters()
        }

        cls_vector = flatten_gradients(
            shared_parameters,
            cls_gradients,
            group_parameter_ids,
        )

        seg_vector = flatten_gradients(
            shared_parameters,
            seg_gradients,
            group_parameter_ids,
        )

        metrics = vector_metrics(
            cls_vector,
            seg_vector,
        )

        results.append({
            "seed": seed,
            "batch_index": batch_index,
            "parameter_group": group_name,
            "classification_loss": float(cls_loss.detach()),
            "segmentation_loss": float(seg_loss.detach()),
            "classification_gradient_parameters": (
                int(cls_vector.numel())
            ),
            "segmentation_gradient_parameters": (
                int(seg_vector.numel())
            ),
            **metrics,
        })

    overall = vector_metrics(
        full_cls_vector,
        full_seg_vector,
    )

    results.append({
        "seed": seed,
        "batch_index": batch_index,
        "parameter_group": "all_shared_encoder_features",
        "classification_loss": float(cls_loss.detach()),
        "segmentation_loss": float(seg_loss.detach()),
        "classification_gradient_parameters": (
            int(full_cls_vector.numel())
        ),
        "segmentation_gradient_parameters": (
            int(full_seg_vector.numel())
        ),
        **overall,
    })

    return results


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 76)
    print("FRACATLAS MULTI-TASK GRADIENT ALIGNMENT DIAGNOSTIC V1")
    print("=" * 76)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists; refusing to overwrite:\n{OUTPUT}"
        )

    torch.set_num_threads(CPU_THREADS)
    torch.manual_seed(42)

    print("\nLoading unaugmented training data...")

    dataset = FracAtlasMultiTaskDataset(
        split="train",
        augment=False,
    )

    fixed_batches = select_fixed_balanced_batches(dataset)

    print("Fixed batches:", len(fixed_batches))
    print("Images per batch:", BATCH_SIZE)
    print("Images used:", BATCHES * BATCH_SIZE)

    rows = []

    OUTPUT.mkdir(parents=True, exist_ok=False)

    for seed in SEEDS:
        print(f"\nAnalyzing saved multi-task seed {seed}...")

        model, run_summary = load_saved_model(seed)

        print(
            "Classification-selected epoch:",
            run_summary["best_epoch"],
        )

        for batch_index, indices in enumerate(
            fixed_batches,
            start=1,
        ):
            batch = make_batch(dataset, indices)

            negative_count = int(
                (batch["label"] == 0).sum().item()
            )

            positive_count = int(
                (batch["label"] == 1).sum().item()
            )

            if negative_count != 2 or positive_count != 2:
                raise RuntimeError(
                    "Diagnostic batch is not class-balanced."
                )

            results = calculate_group_gradients(
                model,
                batch,
                seed,
                batch_index,
            )

            rows.extend(results)

            overall = next(
                row for row in results
                if row["parameter_group"]
                == "all_shared_encoder_features"
            )

            print(
                f"  Batch {batch_index}: "
                f"cosine={overall['gradient_cosine_similarity']:.4f} | "
                f"weighted ratio="
                f"{overall['weighted_segmentation_to_classification_norm_ratio']:.4f}"
            )

        del model

    # --------------------------------------------------------
    # Save detailed results
    # --------------------------------------------------------

    write_csv(
        OUTPUT / "gradient_alignment_details.csv",
        rows,
    )

    # --------------------------------------------------------
    # Aggregate by seed and parameter group
    # --------------------------------------------------------

    aggregate_rows = []

    group_names = [
        "early_stride2_4",
        "stride8",
        "stride16",
        "stride32",
        "all_shared_encoder_features",
    ]

    for seed in SEEDS:
        for group in group_names:
            selected = [
                row for row in rows
                if row["seed"] == seed
                and row["parameter_group"] == group
            ]

            cosines = [
                row["gradient_cosine_similarity"]
                for row in selected
                if row["gradient_cosine_similarity"] is not None
            ]

            ratios = [
                row[
                    "weighted_segmentation_to_classification_norm_ratio"
                ]
                for row in selected
            ]

            combined_ratios = [
                row[
                    "combined_to_classification_gradient_ratio"
                ]
                for row in selected
            ]

            aggregate_rows.append({
                "seed": seed,
                "parameter_group": group,
                "batches": len(selected),
                "mean_gradient_cosine": (
                    float(np.mean(cosines)) if cosines else None
                ),
                "std_gradient_cosine": (
                    float(np.std(cosines, ddof=1))
                    if len(cosines) > 1 else None
                ),
                "negative_cosine_batch_count": sum(
                    value < 0 for value in cosines
                ),
                "mean_weighted_segmentation_to_classification_ratio": (
                    float(np.mean(ratios))
                ),
                "mean_combined_to_classification_gradient_ratio": (
                    float(np.mean(combined_ratios))
                ),
            })

    write_csv(
        OUTPUT / "gradient_alignment_summary.csv",
        aggregate_rows,
    )

    summary = {
        "stage": "34C",
        "status": "COMPLETED",
        "seeds": SEEDS,
        "batches_per_seed": BATCHES,
        "images_per_batch": BATCH_SIZE,
        "total_distinct_training_images": (
            BATCHES * BATCH_SIZE
        ),
        "batch_composition": "2 negative + 2 positive",
        "training_augmentation": False,
        "model_state": (
            "Saved classification-AUROC-selected multi-task checkpoints"
        ),
        "gradient_scope": "Shared MobileNet encoder features only",
        "segmentation_task_weight": SEGMENTATION_TASK_WEIGHT,
        "gradient_cosine_interpretation": {
            "positive": "Locally aligned task gradients",
            "near_zero": "Approximately orthogonal task gradients",
            "negative": "Locally opposing task gradients",
        },
        "gradient_measurement_mode": (
            "Evaluation mode with gradients enabled; "
            "no BatchNorm updates or optimizer steps"
        ),
        "optimizer_updates": 0,
        "checkpoints_modified": False,
        "test_data_used": False,
        "training_performed": False,
        "output_directory": str(OUTPUT),
    }

    with (OUTPUT / "gradient_alignment_summary.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 76)
    print("GRADIENT ALIGNMENT DIAGNOSTIC COMPLETED")
    print("=" * 76)

    print("\nOverall shared-encoder results:")

    for row in aggregate_rows:
        if row["parameter_group"] != "all_shared_encoder_features":
            continue

        print(
            f"Seed {row['seed']} | "
            f"mean cosine={row['mean_gradient_cosine']:.4f} | "
            f"negative batches={row['negative_cosine_batch_count']}/"
            f"{row['batches']} | "
            f"weighted gradient ratio="
            f"{row['mean_weighted_segmentation_to_classification_ratio']:.4f}"
        )

    print("\nDetailed report:")
    print(OUTPUT / "gradient_alignment_details.csv")

    print("\nSummary report:")
    print(OUTPUT / "gradient_alignment_summary.csv")

    print("\nOptimizer updates: 0")
    print("Checkpoints modified: NO")
    print("Test data used: NO")
    print("Training performed: NO")


if __name__ == "__main__":
    main()
