
from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from data.fracatlas_multitask_dataset import (
    FracAtlasMultiTaskDataset,
)

from models.multitask_architecture_v1 import (
    MobileNetV3SmallClassifier384,
    MobileNetV3SmallMultiTask384,
)


OUTPUT = (
    ROOT / "results" / "architecture_probe"
    / "training_budget_v1"
)

BATCH_SIZES = [2, 4, 8]
CPU_THREADS = 8
REPEATS = 2
MAX_EPOCHS_FOR_ESTIMATE = 12

POS_WEIGHT = 2252.0 / 478.0


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def choose_balanced_indices(dataset, batch_size):
    positive = [
        i for i, record in enumerate(dataset.records)
        if record["label"] == 1
    ]

    negative = [
        i for i, record in enumerate(dataset.records)
        if record["label"] == 0
    ]

    per_class = batch_size // 2

    if len(positive) < per_class or len(negative) < per_class:
        raise ValueError("Insufficient class samples.")

    return negative[:per_class] + positive[:per_class]


def make_batch(dataset, indices):
    samples = [dataset[index] for index in indices]

    return {
        "image": torch.stack([s["image"] for s in samples]),
        "label": torch.stack([s["label"] for s in samples]),
        "mask": torch.stack([s["mask"] for s in samples]),
    }


def calculate_classification_loss(logits, labels):
    positive_weight = torch.tensor(
        POS_WEIGHT,
        dtype=torch.float32,
    )

    return F.binary_cross_entropy_with_logits(
        logits,
        labels,
        pos_weight=positive_weight,
    )


def calculate_segmentation_loss(logits, targets):
    bce = F.binary_cross_entropy_with_logits(
        logits,
        targets,
    )

    probabilities = torch.sigmoid(logits)

    probabilities = probabilities.flatten(start_dim=1)
    targets = targets.flatten(start_dim=1)

    intersection = (probabilities * targets).sum(dim=1)

    denominator = (
        probabilities.sum(dim=1)
        + targets.sum(dim=1)
    )

    dice_score = (
        2.0 * intersection + 1.0
    ) / (
        denominator + 1.0
    )

    dice_loss = 1.0 - dice_score.mean()

    return 0.5 * bce + 0.5 * dice_loss, bce, dice_loss


def gradient_norm(model):
    total = 0.0

    for parameter in model.parameters():
        if parameter.grad is not None:
            total += float(
                parameter.grad.detach().float().pow(2).sum()
            )

    return total ** 0.5


def training_step(model, batch, multitask):
    model.zero_grad(set_to_none=True)

    output = model(batch["image"])

    classification_loss = calculate_classification_loss(
        output["classification_logits"],
        batch["label"],
    )

    segmentation_loss_value = None
    segmentation_bce = None
    segmentation_dice = None

    if multitask:
        (
            segmentation_loss_value,
            segmentation_bce,
            segmentation_dice,
        ) = calculate_segmentation_loss(
            output["localization_logits"],
            batch["mask"],
        )

        total_loss = (
            classification_loss
            + 0.5 * segmentation_loss_value
        )

    else:
        total_loss = classification_loss

    total_loss.backward()

    return {
        "total_loss": float(total_loss.detach()),
        "classification_loss": float(classification_loss.detach()),
        "segmentation_loss": (
            float(segmentation_loss_value.detach())
            if multitask else None
        ),
        "segmentation_bce": (
            float(segmentation_bce.detach())
            if multitask else None
        ),
        "segmentation_dice_loss": (
            float(segmentation_dice.detach())
            if multitask else None
        ),
        "gradient_norm": gradient_norm(model),
    }


def benchmark_model(model, dataset, batch_sizes, multitask):
    model.train()

    parameter_count = count_parameters(model)
    results = []

    for batch_size in batch_sizes:
        print(f"\nBatch size: {batch_size}")

        indices = choose_balanced_indices(
            dataset,
            batch_size,
        )

        batch = make_batch(dataset, indices)

        print(
            "Sample composition:",
            f"negative={int((batch['label'] == 0).sum())},",
            f"positive={int((batch['label'] == 1).sum())}",
        )

        try:
            # Warm-up forward/backward; no optimizer step.
            warmup_loss = training_step(
                model,
                batch,
                multitask,
            )

            del warmup_loss
            model.zero_grad(set_to_none=True)

            timings = []
            loss_result = None

            for repeat in range(REPEATS):
                start = time.perf_counter()

                loss_result = training_step(
                    model,
                    batch,
                    multitask,
                )

                elapsed = time.perf_counter() - start
                timings.append(elapsed)

                print(
                    f"  Repeat {repeat + 1}: "
                    f"{elapsed:.3f} seconds"
                )

                model.zero_grad(set_to_none=True)

            median_seconds = statistics.median(timings)

            steps_per_epoch = math.ceil(2730 / batch_size)

            epoch_minutes = (
                median_seconds * steps_per_epoch / 60.0
            )

            estimated_total_minutes = (
                epoch_minutes * MAX_EPOCHS_FOR_ESTIMATE
            )

            result = {
                "batch_size": batch_size,
                "status": "PASS",
                "median_step_seconds": round(median_seconds, 4),
                "steps_per_epoch": steps_per_epoch,
                "estimated_epoch_minutes": round(epoch_minutes, 2),
                "estimated_12_epoch_minutes": round(
                    estimated_total_minutes,
                    2,
                ),
                "parameter_count": parameter_count,
                "classification_loss": loss_result[
                    "classification_loss"
                ],
                "segmentation_loss": loss_result[
                    "segmentation_loss"
                ],
                "segmentation_bce": loss_result[
                    "segmentation_bce"
                ],
                "segmentation_dice_loss": loss_result[
                    "segmentation_dice_loss"
                ],
                "gradient_norm": loss_result["gradient_norm"],
            }

            print(
                f"  Estimated epoch: "
                f"{epoch_minutes:.2f} minutes"
            )

            print(
                f"  Estimated 12 epochs: "
                f"{estimated_total_minutes:.2f} minutes"
            )

        except RuntimeError as exc:
            model.zero_grad(set_to_none=True)

            result = {
                "batch_size": batch_size,
                "status": "FAILED",
                "error": str(exc),
            }

            print("  Benchmark failed:", exc)

        results.append(result)

        del batch

    return results


def main():
    print("=" * 76)
    print("FRACATLAS MATCHED TRAINING-BUDGET PROBE")
    print("=" * 76)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists; refusing to overwrite:\n{OUTPUT}"
        )

    torch.set_num_threads(CPU_THREADS)
    torch.manual_seed(42)

    print("\nLoading training dataset...")

    dataset = FracAtlasMultiTaskDataset(
        split="train",
        augment=False,
    )

    print("\nInitializing classification control...")

    control = MobileNetV3SmallClassifier384()

    print("\nBenchmarking classification control...")

    control_results = benchmark_model(
        control,
        dataset,
        BATCH_SIZES,
        multitask=False,
    )

    del control

    print("\nInitializing multi-task model...")

    multitask_model = MobileNetV3SmallMultiTask384()

    print("\nBenchmarking multi-task model...")

    multitask_results = benchmark_model(
        multitask_model,
        dataset,
        BATCH_SIZES,
        multitask=True,
    )

    del multitask_model

    summary = {
        "stage": "33D",
        "status": "COMPLETED",
        "device": "CPU",
        "cpu_threads": CPU_THREADS,
        "batch_sizes": BATCH_SIZES,
        "repeats_per_batch": REPEATS,
        "epochs_used_for_projection": MAX_EPOCHS_FOR_ESTIMATE,
        "training_optimizer_updates": 0,
        "dataset": "FracAtlas frozen training split",
        "balanced_probe_batches": True,
        "positive_class_weight": POS_WEIGHT,
        "segmentation_loss_policy": (
            "0.5 * BCE + 0.5 * soft Dice"
        ),
        "total_multitask_loss_policy": (
            "classification loss + 0.5 * segmentation loss"
        ),
        "classification_control": control_results,
        "multitask_model": multitask_results,
        "checkpoint_modified": False,
        "training_performed": False,
        "validation_data_used": False,
        "test_data_used": False,
    }

    OUTPUT.mkdir(parents=True, exist_ok=False)

    with (OUTPUT / "training_budget_summary.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 76)
    print("TRAINING-BUDGET PROBE COMPLETED")
    print("=" * 76)

    for name, results in (
        ("CONTROL", control_results),
        ("MULTI-TASK", multitask_results),
    ):
        print(f"\n{name}")

        for result in results:
            if result["status"] == "PASS":
                print(
                    f"Batch {result['batch_size']}: "
                    f"{result['estimated_epoch_minutes']} min/epoch, "
                    f"{result['estimated_12_epoch_minutes']} min/12 epochs"
                )
            else:
                print(
                    f"Batch {result['batch_size']}: FAILED"
                )

    print("\nReport:")
    print(OUTPUT / "training_budget_summary.json")

    print("\nOptimizer updates: 0")
    print("Checkpoint modified: NO")
    print("Training performed: NO")
    print("Test data used: NO")


if __name__ == "__main__":
    main()
