
from __future__ import annotations

import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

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
    / "multitask_gradient_alignment_v2"
)

SEEDS = [42, 123, 2026]

CPU_THREADS = 8

BATCH_SIZE = 4
BATCHES = 32
SAMPLES_PER_CLASS_PER_BATCH = 2

SAMPLING_SEED = 314159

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
# FILE HELPERS
# ============================================================

def write_csv(path: Path, rows: list[dict]):
    if not rows:
        raise ValueError("No rows to write.")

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


def save_json(path: Path, content: dict):
    with path.open("w", encoding="utf-8") as file:
        json.dump(content, file, indent=4)


# ============================================================
# CHECKPOINT LOADING
# ============================================================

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
        raise ValueError(f"Experiment incomplete: seed {seed}")

    if run_summary.get("model_type") != "multitask":
        raise ValueError(f"Unexpected model type: seed {seed}")

    if (
        run_summary.get("checkpoint_source_sha256")
        != EXPECTED_CHECKPOINT_SHA256
    ):
        raise ValueError(
            f"Baseline provenance mismatch: seed {seed}"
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
            f"Checkpoint provenance mismatch: seed {seed}"
        )

    model = MobileNetV3SmallMultiTask384()

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    return model, run_summary


# ============================================================
# FIXED STRATIFIED BATCH SELECTION
# ============================================================

def select_fixed_batches(dataset):
    negatives = [
        index
        for index, record in enumerate(dataset.records)
        if record["label"] == 0
    ]

    positives = [
        index
        for index, record in enumerate(dataset.records)
        if record["label"] == 1
    ]

    required_per_class = (
        BATCHES * SAMPLES_PER_CLASS_PER_BATCH
    )

    if len(negatives) < required_per_class:
        raise ValueError("Insufficient negative images.")

    if len(positives) < required_per_class:
        raise ValueError("Insufficient positive images.")

    rng = random.Random(SAMPLING_SEED)

    selected_negative = rng.sample(
        negatives,
        required_per_class,
    )

    selected_positive = rng.sample(
        positives,
        required_per_class,
    )

    batches = []

    for batch_index in range(BATCHES):
        start = (
            batch_index * SAMPLES_PER_CLASS_PER_BATCH
        )

        end = start + SAMPLES_PER_CLASS_PER_BATCH

        indices = (
            selected_negative[start:end]
            + selected_positive[start:end]
        )

        rng.shuffle(indices)

        batches.append(indices)

    return batches


def make_batch(dataset, indices):
    samples = [
        dataset[index]
        for index in indices
    ]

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
            sample["image_id"]
            for sample in samples
        ],
    }


# ============================================================
# MATCHED TASK LOSSES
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

    probabilities = torch.sigmoid(
        logits
    ).flatten(start_dim=1)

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

    sample_weights = torch.where(
        labels >= 0.5,
        torch.full_like(
            labels,
            SEGMENTATION_POSITIVE_WEIGHT,
        ),
        torch.full_like(
            labels,
            SEGMENTATION_NEGATIVE_WEIGHT,
        ),
    )

    return (
        per_image_loss * sample_weights
    ).mean()


# ============================================================
# GRADIENT UTILITIES
# ============================================================

def flatten_gradients(
    parameters,
    gradients,
    selected_ids=None,
):
    flattened = []

    for parameter, gradient in zip(
        parameters,
        gradients,
    ):
        if (
            selected_ids is not None
            and id(parameter) not in selected_ids
        ):
            continue

        if gradient is None:
            flattened.append(
                torch.zeros_like(parameter).reshape(-1)
            )
        else:
            flattened.append(
                gradient.detach().reshape(-1)
            )

    if not flattened:
        return torch.empty(0, dtype=torch.float32)

    return torch.cat(flattened).float()


def gradient_metrics(
    classification_vector,
    segmentation_vector,
):
    cls_norm = float(
        torch.linalg.vector_norm(
            classification_vector
        )
    )

    seg_norm = float(
        torch.linalg.vector_norm(
            segmentation_vector
        )
    )

    weighted_seg_norm = (
        SEGMENTATION_TASK_WEIGHT * seg_norm
    )

    if (
        cls_norm <= EPSILON
        or seg_norm <= EPSILON
    ):
        cosine = None
    else:
        cosine = float(
            torch.dot(
                classification_vector,
                segmentation_vector,
            ) / (cls_norm * seg_norm)
        )

    combined = (
        classification_vector
        + SEGMENTATION_TASK_WEIGHT * segmentation_vector
    )

    combined_norm = float(
        torch.linalg.vector_norm(combined)
    )

    ratio = (
        weighted_seg_norm / (cls_norm + EPSILON)
    )

    if cosine is None:
        conflict = None
        projected_fraction = None
    else:
        conflict = cosine < 0.0
        projected_fraction = max(0.0, -cosine)

    return {
        "classification_gradient_norm": cls_norm,
        "segmentation_gradient_norm": seg_norm,
        "weighted_segmentation_gradient_norm": (
            weighted_seg_norm
        ),
        "gradient_cosine_similarity": cosine,
        "gradient_conflict": conflict,
        "projection_fraction_if_pcgrad": projected_fraction,
        "weighted_segmentation_to_classification_ratio": ratio,
        "combined_to_classification_gradient_ratio": (
            combined_norm / (cls_norm + EPSILON)
        ),
    }


# ============================================================
# PER-BATCH DIAGNOSTIC
# ============================================================

def calculate_batch_gradients(
    model,
    batch,
    seed,
    batch_index,
):
    images = batch["image"]
    labels = batch["label"]
    masks = batch["mask"]

    model.eval()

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

    if (
        not torch.isfinite(cls_loss)
        or not torch.isfinite(seg_loss)
    ):
        raise RuntimeError("Non-finite task loss.")

    parameters = list(
        model.encoder.features.parameters()
    )

    # Classification gradient.
    cls_gradients = torch.autograd.grad(
        cls_loss,
        parameters,
        retain_graph=True,
        allow_unused=True,
    )

    # Localization gradient.
    seg_gradients = torch.autograd.grad(
        seg_loss,
        parameters,
        retain_graph=False,
        allow_unused=True,
    )

    groups = {
        "early_stride2_4": model.encoder.features[0:2],
        "stride8": model.encoder.features[2:4],
        "stride16": model.encoder.features[4:9],
        "stride32": model.encoder.features[9:13],
        "all_shared_encoder_features": model.encoder.features,
    }

    rows = []

    for group_name, module in groups.items():
        group_ids = {
            id(parameter)
            for parameter in module.parameters()
        }

        cls_vector = flatten_gradients(
            parameters,
            cls_gradients,
            group_ids,
        )

        seg_vector = flatten_gradients(
            parameters,
            seg_gradients,
            group_ids,
        )

        rows.append({
            "seed": seed,
            "batch_index": batch_index,
            "parameter_group": group_name,
            "negative_images": int(
                (labels == 0).sum()
            ),
            "positive_images": int(
                (labels == 1).sum()
            ),
            "classification_loss": float(cls_loss.detach()),
            "segmentation_loss": float(seg_loss.detach()),
            "parameter_count": int(cls_vector.numel()),
            **gradient_metrics(
                cls_vector,
                seg_vector,
            ),
        })

    return rows


# ============================================================
# AGGREGATION
# ============================================================

def aggregate_results(rows):
    groups = [
        "early_stride2_4",
        "stride8",
        "stride16",
        "stride32",
        "all_shared_encoder_features",
    ]

    summaries = []

    for seed in SEEDS:
        for group in groups:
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
                row["weighted_segmentation_to_classification_ratio"]
                for row in selected
            ]

            conflict_rows = [
                row for row in selected
                if row["gradient_conflict"] is not None
            ]

            conflicts = sum(
                bool(row["gradient_conflict"])
                for row in conflict_rows
            )

            norms_cls = [
                row["classification_gradient_norm"]
                for row in selected
            ]

            norms_seg = [
                row["weighted_segmentation_gradient_norm"]
                for row in selected
            ]

            projections = [
                row["projection_fraction_if_pcgrad"]
                for row in selected
                if row["projection_fraction_if_pcgrad"] is not None
            ]

            summaries.append({
                "seed": seed,
                "parameter_group": group,
                "batch_count": len(selected),
                "valid_cosine_count": len(cosines),
                "mean_gradient_cosine": (
                    float(np.mean(cosines)) if cosines else None
                ),
                "median_gradient_cosine": (
                    float(np.median(cosines)) if cosines else None
                ),
                "std_gradient_cosine": (
                    float(np.std(cosines, ddof=1))
                    if len(cosines) > 1 else None
                ),
                "negative_cosine_batches": conflicts,
                "negative_cosine_fraction": (
                    conflicts / len(conflict_rows)
                    if conflict_rows else None
                ),
                "mean_classification_gradient_norm": (
                    float(np.mean(norms_cls))
                ),
                "mean_weighted_segmentation_gradient_norm": (
                    float(np.mean(norms_seg))
                ),
                "mean_weighted_gradient_ratio": (
                    float(np.mean(ratios))
                ),
                "median_weighted_gradient_ratio": (
                    float(np.median(ratios))
                ),
                "mean_pcgrad_projection_fraction": (
                    float(np.mean(projections))
                    if projections else None
                ),
            })

    return summaries


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 76)
    print("FRACATLAS EXPANDED GRADIENT ALIGNMENT DIAGNOSTIC V2")
    print("=" * 76)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output exists; refusing to overwrite:\n{OUTPUT}"
        )

    torch.set_num_threads(CPU_THREADS)
    torch.manual_seed(SAMPLING_SEED)

    print("\nLoading training data without augmentation...")

    dataset = FracAtlasMultiTaskDataset(
        split="train",
        augment=False,
    )

    fixed_batches = select_fixed_batches(dataset)

    print("Batches:", len(fixed_batches))
    print("Images per batch:", BATCH_SIZE)
    print("Total distinct sampled images:", BATCHES * BATCH_SIZE)
    print("Composition per batch: 2 negative + 2 positive")

    print("\nBatch selection: deterministic stratified random sample")

    OUTPUT.mkdir(parents=True, exist_ok=False)

    detailed_rows = []

    start_all = time.perf_counter()

    for seed in SEEDS:
        print(f"\nAnalyzing saved multi-task seed {seed}...")

        model, run_summary = load_saved_model(seed)

        print(
            "Classification-selected epoch:",
            run_summary["best_epoch"],
        )

        for batch_number, indices in enumerate(
            fixed_batches,
            start=1,
        ):
            batch = make_batch(
                dataset,
                indices,
            )

            batch_rows = calculate_batch_gradients(
                model,
                batch,
                seed,
                batch_number,
            )

            detailed_rows.extend(batch_rows)

            overall = next(
                row for row in batch_rows
                if row["parameter_group"]
                == "all_shared_encoder_features"
            )

            if batch_number % 8 == 0:
                print(
                    f"  Batch {batch_number}/{BATCHES} | "
                    f"cosine={overall['gradient_cosine_similarity']:.4f} | "
                    f"weighted ratio="
                    f"{overall['weighted_segmentation_to_classification_ratio']:.4f}"
                )

        del model

    # --------------------------------------------------------
    # Save full batch-level evidence
    # --------------------------------------------------------

    write_csv(
        OUTPUT / "gradient_alignment_details.csv",
        detailed_rows,
    )

    aggregate_rows = aggregate_results(
        detailed_rows
    )

    write_csv(
        OUTPUT / "gradient_alignment_summary.csv",
        aggregate_rows,
    )

    summary = {
        "stage": "34D",
        "status": "COMPLETED",
        "seeds": SEEDS,
        "batches_per_seed": BATCHES,
        "batch_size": BATCH_SIZE,
        "samples_per_seed": BATCHES * BATCH_SIZE,
        "distinct_training_images_per_seed": (
            BATCHES * BATCH_SIZE
        ),
        "sampling_method": (
            "Deterministic stratified random sampling "
            "without replacement"
        ),
        "sampling_seed": SAMPLING_SEED,
        "identical_batches_across_checkpoints": True,
        "batch_composition": "2 negative + 2 positive",
        "augmentation": False,
        "gradient_scope": "Shared MobileNet encoder only",
        "segmentation_task_weight": SEGMENTATION_TASK_WEIGHT,
        "gradient_interpretation": {
            "positive_cosine": "Aligned gradient directions",
            "near_zero_cosine": "Approximately orthogonal",
            "negative_cosine": "Locally opposing gradient directions",
            "projection_fraction": (
                "Magnitude fraction of segmentation gradient "
                "component opposing classification gradient"
            ),
        },
        "optimizer_updates": 0,
        "checkpoint_modified": False,
        "training_performed": False,
        "test_data_used": False,
        "elapsed_seconds": round(
            time.perf_counter() - start_all,
            3,
        ),
        "output_directory": str(OUTPUT),
    }

    save_json(
        OUTPUT / "gradient_alignment_summary.json",
        summary,
    )

    # --------------------------------------------------------
    # Console report
    # --------------------------------------------------------

    print("\n" + "=" * 76)
    print("EXPANDED GRADIENT ALIGNMENT DIAGNOSTIC COMPLETED")
    print("=" * 76)

    for row in aggregate_rows:
        if row["parameter_group"] != "all_shared_encoder_features":
            continue

        print(
            f"Seed {row['seed']} | "
            f"mean cosine={row['mean_gradient_cosine']:.4f} | "
            f"negative batches="
            f"{row['negative_cosine_batches']}/"
            f"{row['batch_count']} | "
            f"mean weighted ratio="
            f"{row['mean_weighted_gradient_ratio']:.4f}"
        )

    print("\nOutput:")
    print(OUTPUT)

    print("\nOptimizer updates: 0")
    print("Checkpoint modified: NO")
    print("Training performed: NO")
    print("Test data used: NO")


if __name__ == "__main__":
    main()
