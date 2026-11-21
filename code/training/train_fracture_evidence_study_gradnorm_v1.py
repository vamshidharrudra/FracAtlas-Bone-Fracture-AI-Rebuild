from __future__ import annotations

import argparse
import time
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from data.fracatlas_multitask_dataset_v2 import FracAtlasMultiTaskDataset
from models.multitask_architecture_v1 import MobileNetV3SmallMultiTask384
from training import train_fracture_evidence_study_v2 as v2


# Stage 35: GradNorm V1. All paths are versioned; existing outputs are preserved.
RUN_ROOT = ROOT / "results" / "experiments" / "fracture_evidence_study_gradnorm_v1"
SEEDS = [42, 123, 2026]

BATCH_SIZE = 8
VALIDATION_BATCH_SIZE = 16
MAX_EPOCHS = 12
PATIENCE = 4

MODEL_LR = 1e-4
MODEL_WEIGHT_DECAY = 1e-4
MODEL_GRAD_CLIP = 1.0

GRADNORM_LR = 0.025
GRADNORM_ALPHA = 1.5
TASK_COUNT = 2
EPSILON = 1e-12

CPU_THREADS = 8
INPUT_SIZE = 384
MASK_SIZE = 96
CLASSIFICATION_THRESHOLD = 0.5
SEGMENTATION_THRESHOLD = 0.5
SHARED_LAYER_INDEX = 12

EXPECTED_BASELINE_SHA256 = (
    "ecb711054d471b27c31bf0119c0cdecd6324f48280c007"
    "f8e3140906839f86c5"
)


def weights_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Strictly positive GradNorm weights constrained to sum to 2."""
    return TASK_COUNT * torch.softmax(logits, dim=0)


def shared_parameters(model: nn.Module) -> list[nn.Parameter]:
    params = [
        p for p in model.encoder.features[SHARED_LAYER_INDEX].parameters()
        if p.requires_grad
    ]
    if not params:
        raise RuntimeError("No trainable parameters in the selected shared layer.")
    return params


def gradnorm_step(
    model: nn.Module,
    batch: dict,
    model_optimizer: torch.optim.Optimizer,
    log_weights: nn.Parameter,
    weight_optimizer: torch.optim.Optimizer,
    initial_losses: torch.Tensor | None,
) -> tuple[dict, torch.Tensor]:
    """Perform one exact GradNorm weight update followed by one model update."""
    model.train()
    images, labels, masks = batch["image"], batch["label"], batch["mask"]
    model_optimizer.zero_grad(set_to_none=True)

    output = model(images)
    cls_loss = v2.classification_loss(output["classification_logits"], labels)
    seg_loss = v2.segmentation_loss(output["localization_logits"], masks, labels)
    losses = torch.stack((cls_loss, seg_loss))

    if not torch.isfinite(losses).all():
        raise RuntimeError("Non-finite task loss.")

    if initial_losses is None:
        initial_losses = losses.detach().clamp_min(EPSILON)

    # GradNorm measures G_i = ||grad_W(w_i * L_i)||.
    # Since w_i is a positive scalar independent of W:
    # ||grad_W(w_i * L_i)|| = w_i * ||grad_W(L_i)|| exactly.
    # Therefore, the unweighted norms can be detached; this avoids
    # unnecessary second-order differentiation through the CNN on CPU.
    params = shared_parameters(model)
    base_norms = []
    for loss in (cls_loss, seg_loss):
        grads = torch.autograd.grad(
            loss, params, retain_graph=True, create_graph=False
        )
        squared = torch.zeros((), device=images.device, dtype=torch.float32)
        for grad in grads:
            squared = squared + grad.detach().float().pow(2).sum()
        base_norms.append(torch.sqrt(squared + EPSILON).detach())

    base_norms = torch.stack(base_norms)
    current_weights = weights_from_logits(log_weights)
    gradient_norms = current_weights * base_norms

    # Relative inverse training rates r_i(t).
    relative_losses = (
        losses.detach()
        / initial_losses.to(losses.device).clamp_min(EPSILON)
    )
    rates = relative_losses / relative_losses.mean().clamp_min(EPSILON)

    # Standard GradNorm target: mean(G) * r_i^alpha.
    target_norms = gradient_norms.mean().detach() * rates.pow(GRADNORM_ALPHA)
    gradnorm_loss = torch.abs(gradient_norms - target_norms).sum()

    if not torch.isfinite(gradnorm_loss):
        raise RuntimeError("Non-finite GradNorm objective.")

    weight_optimizer.zero_grad(set_to_none=True)
    weight_grad = torch.autograd.grad(gradnorm_loss, log_weights)[0]
    if not torch.isfinite(weight_grad).all():
        raise RuntimeError("Non-finite task-weight gradient.")
    log_weights.grad = weight_grad
    weight_optimizer.step()

    # Update model with the newly adapted weights, detached from model loss.
    adapted_weights = weights_from_logits(log_weights).detach()
    total_loss = torch.sum(adapted_weights * losses)
    if not torch.isfinite(total_loss):
        raise RuntimeError("Non-finite weighted model loss.")

    total_loss.backward()
    model_grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), MODEL_GRAD_CLIP
    )
    if not torch.isfinite(model_grad_norm):
        raise RuntimeError("Non-finite model gradient norm.")
    model_optimizer.step()

    def val(x: torch.Tensor) -> float:
        return float(x.detach().cpu().item())

    metrics = {
        "train_total_loss": val(total_loss),
        "train_classification_loss": val(cls_loss),
        "train_segmentation_loss": val(seg_loss),
        "gradnorm_objective": val(gradnorm_loss),
        "classification_gradient_norm": val(gradient_norms[0]),
        "segmentation_gradient_norm": val(gradient_norms[1]),
        "classification_target_gradient_norm": val(target_norms[0]),
        "segmentation_target_gradient_norm": val(target_norms[1]),
        "classification_task_weight": val(adapted_weights[0]),
        "segmentation_task_weight": val(adapted_weights[1]),
        "model_gradient_norm_before_clip": val(model_grad_norm),
    }
    if not np.isfinite(list(metrics.values())).all():
        raise RuntimeError("Non-finite GradNorm training metric.")
    return metrics, initial_losses


def train_epoch(
    model, loader, model_optimizer, log_weights, weight_optimizer, initial_losses
):
    sums = {}
    n = 0
    last = None
    for batch_no, batch in enumerate(loader, start=1):
        metrics, initial_losses = gradnorm_step(
            model, batch, model_optimizer, log_weights,
            weight_optimizer, initial_losses
        )
        count = len(batch["label"])
        n += count
        for key, value in metrics.items():
            sums[key] = sums.get(key, 0.0) + value * count
        last = metrics
        if batch_no % 50 == 0:
            print(
                f"  Batch {batch_no:03d}/{len(loader):03d} | "
                f"w_cls={metrics['classification_task_weight']:.4f} | "
                f"w_seg={metrics['segmentation_task_weight']:.4f} | "
                f"L_grad={metrics['gradnorm_objective']:.5f}",
                flush=True,
            )
    if n == 0 or last is None:
        raise RuntimeError("Empty training loader.")
    result = {key: value / n for key, value in sums.items()}
    final_w = weights_from_logits(log_weights.detach())
    result.update({
        "mean_classification_task_weight": result["classification_task_weight"],
        "mean_segmentation_task_weight": result["segmentation_task_weight"],
        "final_classification_task_weight": float(final_w[0]),
        "final_segmentation_task_weight": float(final_w[1]),
        "initial_classification_loss": float(initial_losses[0]),
        "initial_segmentation_loss": float(initial_losses[1]),
    })
    return result, initial_losses


def smoke_test() -> None:
    print("=" * 72)
    print("FRACATLAS GRADNORM SMOKE TEST")
    print("=" * 72)
    torch.set_num_threads(CPU_THREADS)
    v2.set_seed(42)

    dataset = FracAtlasMultiTaskDataset(split="train", augment=True)
    positives = [i for i, r in enumerate(dataset.records) if int(r["label"]) == 1][:4]
    negatives = [i for i, r in enumerate(dataset.records) if int(r["label"]) == 0][:4]
    if len(positives) != 4 or len(negatives) != 4:
        raise RuntimeError("Could not select four positive and four negative training images.")

    loader = DataLoader(
        Subset(dataset, negatives + positives),
        batch_size=8, shuffle=False, num_workers=0, pin_memory=False
    )
    batch = next(iter(loader))
    if batch["image"].shape != (8, 3, INPUT_SIZE, INPUT_SIZE):
        raise RuntimeError("Unexpected image batch shape.")
    if batch["mask"].shape != (8, 1, MASK_SIZE, MASK_SIZE):
        raise RuntimeError("Unexpected mask batch shape.")
    if int(batch["label"].sum()) != 4:
        raise RuntimeError("Smoke batch is not balanced 4:4.")

    model = MobileNetV3SmallMultiTask384()
    if model.checkpoint_sha256 != EXPECTED_BASELINE_SHA256:
        raise RuntimeError("Frozen baseline SHA-256 mismatch.")

    model_opt = torch.optim.AdamW(
        model.parameters(), lr=MODEL_LR, weight_decay=MODEL_WEIGHT_DECAY
    )
    log_weights = nn.Parameter(torch.zeros(2))
    weight_opt = torch.optim.Adam([log_weights], lr=GRADNORM_LR)
    initial = None

    for step in range(1, 3):
        metrics, initial = gradnorm_step(
            model, batch, model_opt, log_weights, weight_opt, initial
        )
        print(
            f"Step {step} | cls={metrics['train_classification_loss']:.5f} "
            f"| seg={metrics['train_segmentation_loss']:.5f} "
            f"| G_cls={metrics['classification_gradient_norm']:.5f} "
            f"| G_seg={metrics['segmentation_gradient_norm']:.5f} "
            f"| w_cls={metrics['classification_task_weight']:.5f} "
            f"| w_seg={metrics['segmentation_task_weight']:.5f}"
        )

    final_weights = weights_from_logits(log_weights.detach())
    if (
        not torch.isfinite(final_weights).all()
        or torch.any(final_weights <= 0)
        or not torch.isclose(final_weights.sum(), torch.tensor(2.0), atol=1e-6)
    ):
        raise RuntimeError("GradNorm task-weight constraints failed.")

    print("\nSMOKE TEST PASSED")
    print("Real train images: 4 negative + 4 positive")
    print("Shared-layer gradients for both tasks: PASS")
    print("GradNorm task-weight optimization: PASS")
    print("Positive weights summing to 2: PASS")
    print("Baseline, split, and source data modified: NO")
    print("Training artifacts saved: NO")
    print("Validation/test data accessed: NO")


def save_checkpoint(path, model, epoch, seed, validation, task_weights):
    torch.save({
        "model_state_dict": {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        },
        "epoch": int(epoch),
        "seed": int(seed),
        "model_type": "multitask_gradnorm",
        "best_validation_metrics": validation["classification"],
        "best_validation_segmentation": validation["segmentation"],
        "gradnorm_task_weights": [float(task_weights[0]), float(task_weights[1])],
        "gradnorm_alpha": float(GRADNORM_ALPHA),
        "gradnorm_learning_rate": float(GRADNORM_LR),
        "gradnorm_shared_layer": f"encoder.features[{SHARED_LAYER_INDEX}]",
        "input_resolution": INPUT_SIZE,
        "mask_resolution": MASK_SIZE,
        "checkpoint_source_sha256": EXPECTED_BASELINE_SHA256,
        "test_data_used": False,
    }, path)


def run_experiment(seed, train_dataset, valid_dataset):
    name = f"gradnorm_seed_{seed}"
    run_dir = RUN_ROOT / name
    if run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)

    print("\n" + "=" * 72)
    print("STARTING", name)
    print("=" * 72)
    v2.set_seed(seed)

    train_dataset.augmentation_attempts = 0
    train_dataset.augmentation_rejections = 0
    train_dataset.augmentation_fallbacks = 0

    model = MobileNetV3SmallMultiTask384()
    if model.checkpoint_sha256 != EXPECTED_BASELINE_SHA256:
        raise RuntimeError("Frozen baseline provenance mismatch.")

    train_loader = v2.make_loader(
        train_dataset, BATCH_SIZE, shuffle=True, seed=seed + 1000
    )
    valid_loader = v2.make_loader(
        valid_dataset, VALIDATION_BATCH_SIZE, shuffle=False
    )

    model_opt = torch.optim.AdamW(
        model.parameters(), lr=MODEL_LR, weight_decay=MODEL_WEIGHT_DECAY
    )
    log_weights = nn.Parameter(torch.zeros(2))
    weight_opt = torch.optim.Adam([log_weights], lr=GRADNORM_LR)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    config = {
        "run_name": name,
        "model_type": "multitask_gradnorm",
        "seed": seed,
        "input_resolution": INPUT_SIZE,
        "localization_resolution": MASK_SIZE,
        "batch_size": BATCH_SIZE,
        "validation_batch_size": VALIDATION_BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": PATIENCE,
        "model_optimizer": "AdamW",
        "model_learning_rate": MODEL_LR,
        "model_weight_decay": MODEL_WEIGHT_DECAY,
        "model_gradient_clip": MODEL_GRAD_CLIP,
        "task_weight_optimizer": "Adam",
        "gradnorm_learning_rate": GRADNORM_LR,
        "gradnorm_alpha": GRADNORM_ALPHA,
        "task_weight_rule": "2 * softmax(log_task_weights)",
        "gradnorm_formula": (
            "G_i=||grad_W(w_i*L_i)||; target_i=stopgrad(mean(G))*r_i^alpha; "
            "r_i=(L_i/L_i(0))/mean_j(L_j/L_j(0))"
        ),
        "gradnorm_shared_layer": f"encoder.features[{SHARED_LAYER_INDEX}]",
        "classification_loss": "Exact V2 class-weighted BCE",
        "segmentation_loss": "Exact V2 class-balanced 0.5 BCE + 0.5 soft Dice",
        "classification_positive_weight": v2.CLASSIFICATION_POS_WEIGHT,
        "segmentation_positive_sample_weight": v2.SEGMENTATION_POSITIVE_WEIGHT,
        "segmentation_negative_sample_weight": v2.SEGMENTATION_NEGATIVE_WEIGHT,
        "classification_threshold": CLASSIFICATION_THRESHOLD,
        "segmentation_threshold": SEGMENTATION_THRESHOLD,
        "train_samples": len(train_dataset),
        "validation_samples": len(valid_dataset),
        "encoder_initialization": "Exact frozen baseline checkpoint",
        "encoder_checkpoint_sha256": EXPECTED_BASELINE_SHA256,
        "trainable_parameters": trainable,
        "model_selection": "Validation AUROC, then AP, then lowest classification loss",
        "matched_reference": f"fracture_evidence_study_v2/multitask_seed_{seed}",
        "test_data_used": False,
    }
    v2.save_json(run_dir / "run_config.json", config)

    initial_losses = None
    history = []
    best_auc, best_ap, best_loss = -float("inf"), -float("inf"), float("inf")
    best_epoch = 0
    best_state = best_validation = best_weights = None
    no_improvement = 0
    start = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.perf_counter()
        aug_before = (
            train_dataset.augmentation_attempts,
            train_dataset.augmentation_rejections,
            train_dataset.augmentation_fallbacks,
        )

        train_metrics, initial_losses = train_epoch(
            model, train_loader, model_opt, log_weights, weight_opt, initial_losses
        )

        aug_after = (
            train_dataset.augmentation_attempts,
            train_dataset.augmentation_rejections,
            train_dataset.augmentation_fallbacks,
        )
        aug = {
            "augmentation_attempts": aug_after[0] - aug_before[0],
            "augmentation_rejections": aug_after[1] - aug_before[1],
            "augmentation_fallbacks": aug_after[2] - aug_before[2],
        }

        validation = v2.validate(model, valid_loader, "multitask")
        cls, seg = validation["classification"], validation["segmentation"]
        auc, ap, val_loss = cls["auroc"], cls["average_precision"], cls["classification_loss"]

        improved = (
            auc > best_auc + 1e-7
            or (abs(auc - best_auc) <= 1e-7 and ap > best_ap + 1e-7)
            or (
                abs(auc - best_auc) <= 1e-7
                and abs(ap - best_ap) <= 1e-7
                and val_loss < best_loss - 1e-7
            )
        )

        current_weights = weights_from_logits(log_weights.detach())
        epoch_weights = [float(current_weights[0]), float(current_weights[1])]

        if improved:
            best_auc, best_ap, best_loss = auc, ap, val_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            best_validation = validation
            best_weights = epoch_weights
            no_improvement = 0
        else:
            no_improvement += 1

        row = {
            "epoch": epoch,
            **train_metrics,
            "validation_classification_loss": val_loss,
            "validation_auroc": auc,
            "validation_average_precision": ap,
            "validation_accuracy_at_0_5": cls["accuracy_at_0_5"],
            "validation_balanced_accuracy_at_0_5": cls["balanced_accuracy_at_0_5"],
            "validation_sensitivity_at_0_5": cls["sensitivity_at_0_5"],
            "validation_specificity_at_0_5": cls["specificity_at_0_5"],
            "validation_f1_at_0_5": cls["f1_at_0_5"],
            "validation_segmentation_loss": seg["segmentation_loss"],
            "validation_positive_mean_dice": seg["mean_dice_positive_images"],
            "validation_positive_mean_iou": seg["mean_iou_positive_images"],
            "validation_negative_foreground_fraction": (
                seg["mean_negative_predicted_foreground_fraction"]
            ),
            "epoch_end_classification_task_weight": epoch_weights[0],
            "epoch_end_segmentation_task_weight": epoch_weights[1],
            **aug,
            "is_best_checkpoint": improved,
            "epoch_seconds": round(time.perf_counter() - epoch_start, 3),
        }
        history.append(row)

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"loss={train_metrics['train_total_loss']:.4f} | "
            f"AUROC={auc:.4f} | AP={ap:.4f} | "
            f"Dice={seg['mean_dice_positive_images']:.4f} | "
            f"w_cls={epoch_weights[0]:.4f} | w_seg={epoch_weights[1]:.4f} | "
            f"aug_rejected={aug['augmentation_rejections']} | "
            f"fallbacks={aug['augmentation_fallbacks']} | "
            f"{'BEST' if improved else 'no improvement'}",
            flush=True,
        )

        if no_improvement >= PATIENCE:
            print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}.")
            break

    if best_state is None or best_validation is None or best_weights is None:
        raise RuntimeError(f"No validation-selected checkpoint for {name}.")

    model.load_state_dict(best_state, strict=True)
    checkpoint_path = run_dir / "best_validation_checkpoint.pt"
    save_checkpoint(
        checkpoint_path, model, best_epoch, seed, best_validation, best_weights
    )

    v2.save_csv(run_dir / "training_history.csv", list(history[0]), history)
    v2.save_csv(
        run_dir / "validation_predictions.csv",
        ["image_id", "label", "probability", "predicted_at_0_5"],
        best_validation["prediction_rows"],
    )

    final_weights = weights_from_logits(log_weights.detach())
    summary = {
        "run_name": name,
        "model_type": "multitask_gradnorm",
        "seed": seed,
        "status": "COMPLETED",
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "early_stopping_used": len(history) < MAX_EPOCHS,
        "training_seconds": round(time.perf_counter() - start, 3),
        "trainable_parameters": trainable,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_source_sha256": EXPECTED_BASELINE_SHA256,
        "best_validation_classification": best_validation["classification"],
        "best_validation_segmentation": best_validation["segmentation"],
        "best_epoch_task_weights": {
            "classification": best_weights[0],
            "segmentation": best_weights[1],
            "sum": sum(best_weights),
        },
        "final_task_weights": {
            "classification": float(final_weights[0]),
            "segmentation": float(final_weights[1]),
        },
        "initial_task_losses": {
            "classification": float(initial_losses[0]),
            "segmentation": float(initial_losses[1]),
        },
        "augmentation_totals": {
            "attempts": train_dataset.augmentation_attempts,
            "rejections": train_dataset.augmentation_rejections,
            "fallbacks": train_dataset.augmentation_fallbacks,
        },
        "test_data_used": False,
        "test_evaluation_performed": False,
    }
    v2.save_json(run_dir / "run_summary.json", summary)

    print(
        f"\nCompleted {name} | best epoch={best_epoch} | "
        f"AUROC={best_auc:.6f} | AP={best_ap:.6f} | "
        f"weights={best_weights}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run two real-data GradNorm updates without saving training outputs.",
    )
    args = parser.parse_args()

    if args.smoke_test:
        smoke_test()
        return

    print("=" * 72)
    print("FRACATLAS FRACTURE-EVIDENCE STUDY — GRADNORM V1")
    print("=" * 72)

    if RUN_ROOT.exists():
        raise FileExistsError(
            f"Output exists; refusing to overwrite any files:\n{RUN_ROOT}"
        )

    torch.set_num_threads(CPU_THREADS)
    if torch.cuda.is_available():
        raise RuntimeError("This experiment is configured for CPU only.")

    print("Device: CPU | Threads:", torch.get_num_threads())
    print("Seeds:", SEEDS)
    print("Batch sizes:", BATCH_SIZE, "/", VALIDATION_BATCH_SIZE)
    print("Epochs:", MAX_EPOCHS, "| Patience:", PATIENCE)
    print("GradNorm alpha:", GRADNORM_ALPHA, "| weight LR:", GRADNORM_LR)
    print("Shared layer:", f"encoder.features[{SHARED_LAYER_INDEX}]")
    print("Task weights: positive and constrained to sum to 2")

    train_dataset = FracAtlasMultiTaskDataset(split="train", augment=True)
    valid_dataset = FracAtlasMultiTaskDataset(split="valid", augment=False)

    RUN_ROOT.mkdir(parents=True, exist_ok=False)
    completed = [
        run_experiment(seed, train_dataset, valid_dataset)
        for seed in SEEDS
    ]

    rows = []
    for item in completed:
        cls, seg = item["best_validation_classification"], item["best_validation_segmentation"]
        weights = item["best_epoch_task_weights"]
        rows.append({
            "run_name": item["run_name"],
            "seed": item["seed"],
            "best_epoch": item["best_epoch"],
            "epochs_completed": item["epochs_completed"],
            "training_seconds": item["training_seconds"],
            "validation_auroc": cls["auroc"],
            "validation_average_precision": cls["average_precision"],
            "validation_accuracy": cls["accuracy_at_0_5"],
            "validation_balanced_accuracy": cls["balanced_accuracy_at_0_5"],
            "validation_sensitivity": cls["sensitivity_at_0_5"],
            "validation_specificity": cls["specificity_at_0_5"],
            "validation_f1": cls["f1_at_0_5"],
            "validation_dice": seg["mean_dice_positive_images"],
            "validation_iou": seg["mean_iou_positive_images"],
            "negative_foreground_fraction": (
                seg["mean_negative_predicted_foreground_fraction"]
            ),
            "classification_task_weight": weights["classification"],
            "segmentation_task_weight": weights["segmentation"],
            "augmentation_rejections": item["augmentation_totals"]["rejections"],
            "augmentation_fallbacks": item["augmentation_totals"]["fallbacks"],
        })

    v2.save_csv(RUN_ROOT / "study_results_index.csv", list(rows[0]), rows)
    v2.save_json(RUN_ROOT / "study_summary.json", {
        "study": "FracAtlas Fracture-Evidence Study — GradNorm V1",
        "status": "COMPLETED",
        "seeds": SEEDS,
        "total_runs": len(completed),
        "input_resolution": INPUT_SIZE,
        "localization_resolution": MASK_SIZE,
        "batch_size": BATCH_SIZE,
        "maximum_epochs": MAX_EPOCHS,
        "early_stopping_patience": PATIENCE,
        "model_optimizer": "AdamW",
        "model_learning_rate": MODEL_LR,
        "task_weight_optimizer": "Adam",
        "gradnorm_learning_rate": GRADNORM_LR,
        "gradnorm_alpha": GRADNORM_ALPHA,
        "gradnorm_shared_layer": f"encoder.features[{SHARED_LAYER_INDEX}]",
        "task_weight_constraint": "Positive weights summing to 2",
        "model_selection": "Validation AUROC, then AP, then lowest classification loss",
        "matched_reference": "fracture_evidence_study_v2/multitask_seed_<seed>",
        "test_data_used": False,
        "test_evaluation_performed": False,
        "frozen_baseline_modified": False,
        "frozen_split_modified": False,
        "original_dataset_modified": False,
        "results_index": str(RUN_ROOT / "study_results_index.csv"),
    })

    print("\nGRADNORM STUDY V1 COMPLETED")
    print("Results:", RUN_ROOT / "study_results_index.csv")
    print("Test data used: NO | Frozen baseline modified: NO | Source modified: NO")


if __name__ == "__main__":
    main()