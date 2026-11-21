from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from data.fracatlas_multitask_dataset_v2 import FracAtlasMultiTaskDataset
from models.multitask_architecture_v1 import MobileNetV3SmallMultiTask384
from training import train_fracture_evidence_study_v2 as v2


# ============================================================
# STAGE 35C: BOUNDED EMA-GRADNORM V2
# ============================================================

RUN_ROOT = ROOT / "results" / "experiments" / "fracture_evidence_study_gradnorm_v2"

SEEDS = [42, 123, 2026]

BATCH_SIZE = 8
VALIDATION_BATCH_SIZE = 16
MAX_EPOCHS = 12
PATIENCE = 4

MODEL_LR = 1e-4
MODEL_WEIGHT_DECAY = 1e-4
MODEL_GRADIENT_CLIP = 1.0

TASK_WEIGHT_LR = 0.005
GRADNORM_ALPHA = 1.5
EMA_BETA = 0.90

MIN_TASK_WEIGHT = 0.20
MAX_TASK_WEIGHT = 1.80
TASK_WEIGHT_SUM = 2.0

EPSILON = 1e-12
CPU_THREADS = 8

INPUT_SIZE = 384
MASK_SIZE = 96
SHARED_LAYER_INDEX = 12

EXPECTED_BASELINE_SHA256 = (
    "ecb711054d471b27c31bf0119c0cdecd6324f48280c007"
    "f8e3140906839f86c5"
)

PROTOCOL_ID = "bounded_epochwise_ema_gradnorm_v2_stage35c"


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_all_seeds(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        raise RuntimeError("CPU-only experiment expected.")


def make_model():

    model = MobileNetV3SmallMultiTask384()

    if model.checkpoint_sha256 != EXPECTED_BASELINE_SHA256:
        raise RuntimeError("Frozen baseline checkpoint SHA-256 mismatch.")

    return model


# ============================================================
# BOUNDED TASK WEIGHTS
# ============================================================

def weights_from_logit(logit):

    classification = (
        MIN_TASK_WEIGHT
        + (MAX_TASK_WEIGHT - MIN_TASK_WEIGHT)
        * torch.sigmoid(logit)
    )

    segmentation = TASK_WEIGHT_SUM - classification

    return torch.stack((classification, segmentation))


def shared_parameters(model):

    params = [
        p
        for p in model.encoder.features[SHARED_LAYER_INDEX].parameters()
        if p.requires_grad
    ]

    if not params:
        raise RuntimeError("Shared encoder layer has no trainable parameters.")

    return params


# ============================================================
# TASK GRADIENT NORMS
# ============================================================

def task_gradient_norm(loss, parameters):

    gradients = torch.autograd.grad(
        loss,
        parameters,
        retain_graph=True,
        create_graph=False,
        allow_unused=False,
    )

    squared_norm = torch.zeros(
        (),
        dtype=torch.float32,
        device=loss.device,
    )

    for gradient in gradients:
        squared_norm += gradient.detach().float().pow(2).sum()

    return torch.sqrt(squared_norm + EPSILON).detach()


# ============================================================
# TRAIN ONE COMPLETE EPOCH
# ============================================================

def run_training_epoch(
    model,
    loader,
    model_optimizer,
    task_weights_used,
):

    model.train()

    parameters = shared_parameters(model)

    sums = {
        "total_loss": 0.0,
        "classification_loss": 0.0,
        "segmentation_loss": 0.0,
        "base_classification_gradient_norm": 0.0,
        "base_segmentation_gradient_norm": 0.0,
    }

    sample_count = 0

    for batch_number, batch in enumerate(loader, start=1):

        images = batch["image"]
        labels = batch["label"]
        masks = batch["mask"]

        batch_count = len(labels)

        model_optimizer.zero_grad(set_to_none=True)

        output = model(images)

        cls_loss = v2.classification_loss(
            output["classification_logits"],
            labels,
        )

        seg_loss = v2.segmentation_loss(
            output["localization_logits"],
            masks,
            labels,
        )

        losses = torch.stack((cls_loss, seg_loss))

        if not torch.isfinite(losses).all():
            raise RuntimeError("Non-finite task loss.")

        # Exact scalar-weight identity:
        # ||grad_W(w_i * L_i)|| = w_i * ||grad_W(L_i)||
        #
        # Since the weights are independent of model parameters,
        # the unweighted norms can be detached. This avoids
        # second-order differentiation through the CNN.

        base_cls_norm = task_gradient_norm(
            cls_loss,
            parameters,
        )

        base_seg_norm = task_gradient_norm(
            seg_loss,
            parameters,
        )

        base_norms = torch.stack(
            (base_cls_norm, base_seg_norm)
        )

        weights = task_weights_used.detach().to(images.device)

        total_loss = torch.sum(weights * losses)

        if not torch.isfinite(total_loss):
            raise RuntimeError("Non-finite weighted loss.")

        total_loss.backward()

        model_grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            MODEL_GRADIENT_CLIP,
        )

        if not torch.isfinite(model_grad_norm):
            raise RuntimeError("Non-finite model gradient.")

        model_optimizer.step()

        values = (
            float(total_loss.detach()),
            float(cls_loss.detach()),
            float(seg_loss.detach()),
            float(base_cls_norm),
            float(base_seg_norm),
        )

        if not np.isfinite(values).all():
            raise RuntimeError("Non-finite training metric.")

        for key, value in zip(sums, values):
            sums[key] += value * batch_count

        sample_count += batch_count

        if batch_number % 50 == 0:
            print(
                f"  Batch {batch_number:03d}/{len(loader):03d} | "
                f"loss={values[0]:.4f} | "
                f"base_G_cls={values[3]:.5f} | "
                f"base_G_seg={values[4]:.5f}",
                flush=True,
            )

    if sample_count == 0:
        raise RuntimeError("Empty training loader.")

    means = {
        key: value / sample_count
        for key, value in sums.items()
    }

    mean_losses = torch.tensor(
        [
            means["classification_loss"],
            means["segmentation_loss"],
        ],
        dtype=torch.float32,
    )

    mean_base_norms = torch.tensor(
        [
            means["base_classification_gradient_norm"],
            means["base_segmentation_gradient_norm"],
        ],
        dtype=torch.float32,
    )

    return means, mean_losses, mean_base_norms


# ============================================================
# EMA TASK LOSS TRACKING
# ============================================================

def update_ema_losses(
    epoch_losses,
    initial_losses,
    ema_losses,
):

    current = (
        epoch_losses.detach()
        .cpu()
        .float()
        .clamp_min(EPSILON)
    )

    # The first complete training epoch defines L_i(0).
    if initial_losses is None or ema_losses is None:

        return current.clone(), current.clone()

    updated_ema = (
        EMA_BETA * ema_losses
        + (1.0 - EMA_BETA) * current
    )

    return initial_losses, updated_ema.clamp_min(EPSILON)


# ============================================================
# ONE GRADNORM UPDATE PER EPOCH
# ============================================================

def update_task_weights(
    task_weight_logit,
    task_weight_optimizer,
    mean_base_gradient_norms,
    initial_losses,
    ema_losses,
):

    device = task_weight_logit.device

    base_norms = (
        mean_base_gradient_norms
        .to(device)
        .detach()
        .clamp_min(EPSILON)
    )

    initial = (
        initial_losses
        .to(device)
        .detach()
        .clamp_min(EPSILON)
    )

    ema = (
        ema_losses
        .to(device)
        .detach()
        .clamp_min(EPSILON)
    )

    weights_before = weights_from_logit(task_weight_logit)

    weighted_norms = weights_before * base_norms

    # Relative inverse training rates.
    relative_losses = ema / initial

    inverse_rates = (
        relative_losses
        / relative_losses.mean().clamp_min(EPSILON)
    )

    target_norms = (
        weighted_norms.mean().detach()
        * inverse_rates.pow(GRADNORM_ALPHA)
    )

    gradnorm_objective = torch.abs(
        weighted_norms - target_norms
    ).sum()

    if not torch.isfinite(gradnorm_objective):
        raise RuntimeError("Non-finite GradNorm objective.")

    task_weight_optimizer.zero_grad(set_to_none=True)

    weight_gradient = torch.autograd.grad(
        gradnorm_objective,
        task_weight_logit,
    )[0]

    if not torch.isfinite(weight_gradient).all():
        raise RuntimeError("Non-finite weight gradient.")

    task_weight_logit.grad = weight_gradient

    task_weight_optimizer.step()

    weights_after = weights_from_logit(
        task_weight_logit.detach()
    )

    # Enforce the configured weight limits.
    if (
        not torch.isfinite(weights_after).all()
        or torch.any(weights_after < MIN_TASK_WEIGHT - 1e-6)
        or torch.any(weights_after > MAX_TASK_WEIGHT + 1e-6)
    ):
        raise RuntimeError("Task-weight bounds violated.")

    if not torch.isclose(
        weights_after.sum(),
        torch.tensor(TASK_WEIGHT_SUM, device=device),
        atol=1e-6,
    ):
        raise RuntimeError("Task weights do not sum to 2.")

    return {
        "gradnorm_objective": float(gradnorm_objective.detach()),
        "relative_loss_classification": float(relative_losses[0]),
        "relative_loss_segmentation": float(relative_losses[1]),
        "inverse_rate_classification": float(inverse_rates[0]),
        "inverse_rate_segmentation": float(inverse_rates[1]),
        "weighted_classification_gradient_norm": float(weighted_norms[0].detach()),
        "weighted_segmentation_gradient_norm": float(weighted_norms[1].detach()),
        "target_classification_gradient_norm": float(target_norms[0].detach()),
        "target_segmentation_gradient_norm": float(target_norms[1].detach()),
        "classification_task_weight_before_update": float(weights_before[0].detach()),
        "segmentation_task_weight_before_update": float(weights_before[1].detach()),
        "classification_task_weight_after_update": float(weights_after[0]),
        "segmentation_task_weight_after_update": float(weights_after[1]),
        "task_weight_logit_gradient": float(weight_gradient.detach()),
    }


# ============================================================
# DATA LOADERS
# ============================================================

def make_train_loader(dataset, seed):

    generator = torch.Generator()
    generator.manual_seed(seed + 1000)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
        generator=generator,
    )


def make_valid_loader(dataset):

    return DataLoader(
        dataset,
        batch_size=VALIDATION_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )


# ============================================================
# SAFE OUTPUT HELPERS
# ============================================================

def save_json(path, content):

    if path.exists():
        raise FileExistsError(f"Refusing to overwrite: {path}")

    with path.open("w", encoding="utf-8") as file:
        json.dump(content, file, indent=4)


def save_csv(path, rows):

    if path.exists():
        raise FileExistsError(f"Refusing to overwrite: {path}")

    if not rows:
        raise ValueError("No rows supplied for CSV.")

    with path.open("w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


def save_checkpoint(
    path,
    model,
    seed,
    best_epoch,
    best_validation,
    best_weights_used,
    best_weights_after_update,
):

    if path.exists():
        raise FileExistsError(f"Refusing to overwrite: {path}")

    checkpoint = {
        "model_state_dict": {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        },
        "seed": int(seed),
        "epoch": int(best_epoch),
        "model_type": "multitask_bounded_ema_gradnorm_v2",
        "best_validation_classification": best_validation["classification"],
        "best_validation_segmentation": best_validation["segmentation"],
        "task_weights_used_during_selected_epoch": best_weights_used,
        "task_weights_after_selected_epoch_update": best_weights_after_update,
        "task_weight_bounds": [
            MIN_TASK_WEIGHT,
            MAX_TASK_WEIGHT,
        ],
        "task_weight_sum": TASK_WEIGHT_SUM,
        "gradnorm_alpha": GRADNORM_ALPHA,
        "ema_beta": EMA_BETA,
        "task_weight_learning_rate": TASK_WEIGHT_LR,
        "shared_layer": f"encoder.features[{SHARED_LAYER_INDEX}]",
        "checkpoint_source_sha256": EXPECTED_BASELINE_SHA256,
        "input_resolution": INPUT_SIZE,
        "mask_resolution": MASK_SIZE,
        "test_data_used": False,
    }

    torch.save(checkpoint, path)


# ============================================================
# REAL-DATA SMOKE TEST
# ============================================================

def run_smoke_test():

    print("=" * 76)
    print("BOUNDED EMA-GRADNORM V2 SMOKE TEST")
    print("=" * 76)

    torch.set_num_threads(CPU_THREADS)
    set_all_seeds(42)

    dataset = FracAtlasMultiTaskDataset(
        split="train",
        augment=True,
    )

    negative_indices = [
        i for i, row in enumerate(dataset.records)
        if row["label"] == 0
    ][:4]

    positive_indices = [
        i for i, row in enumerate(dataset.records)
        if row["label"] == 1
    ][:4]

    if len(negative_indices) != 4 or len(positive_indices) != 4:
        raise RuntimeError("Could not construct balanced smoke-test batch.")

    loader = DataLoader(
        Subset(dataset, negative_indices + positive_indices),
        batch_size=8,
        shuffle=False,
        num_workers=0,
    )

    batch = next(iter(loader))

    if tuple(batch["image"].shape) != (8, 3, INPUT_SIZE, INPUT_SIZE):
        raise RuntimeError("Unexpected image shape.")

    if tuple(batch["mask"].shape) != (8, 1, MASK_SIZE, MASK_SIZE):
        raise RuntimeError("Unexpected mask shape.")

    if int(batch["label"].sum()) != 4:
        raise RuntimeError("Smoke-test batch is not balanced.")

    model = make_model()

    model_optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=MODEL_LR,
        weight_decay=MODEL_WEIGHT_DECAY,
    )

    task_weight_logit = nn.Parameter(torch.tensor(0.0))

    task_weight_optimizer = torch.optim.Adam(
        [task_weight_logit],
        lr=TASK_WEIGHT_LR,
    )

    initial_weights = weights_from_logit(
        task_weight_logit.detach()
    )

    epoch_metrics, epoch_losses, epoch_norms = run_training_epoch(
        model,
        [batch],
        model_optimizer,
        initial_weights,
    )

    initial_losses, ema_losses = update_ema_losses(
        epoch_losses,
        None,
        None,
    )

    gradnorm_metrics = update_task_weights(
        task_weight_logit,
        task_weight_optimizer,
        epoch_norms,
        initial_losses,
        ema_losses,
    )

    final_weights = weights_from_logit(
        task_weight_logit.detach()
    )

    print("Training batch: 4 negative + 4 positive")
    print("Classification loss:", epoch_metrics["classification_loss"])
    print("Segmentation loss:", epoch_metrics["segmentation_loss"])
    print("Base gradient norms:", epoch_norms.tolist())
    print("GradNorm objective:", gradnorm_metrics["gradnorm_objective"])
    print("Initial weights:", initial_weights.tolist())
    print("Updated weights:", final_weights.tolist())

    if not torch.isfinite(final_weights).all():
        raise RuntimeError("Non-finite task weights.")

    if (
        torch.any(final_weights < MIN_TASK_WEIGHT)
        or torch.any(final_weights > MAX_TASK_WEIGHT)
    ):
        raise RuntimeError("Task weights outside configured bounds.")

    if not torch.isclose(
        final_weights.sum(),
        torch.tensor(2.0),
        atol=1e-6,
    ):
        raise RuntimeError("Task weights do not sum to 2.")

    if min(epoch_norms.tolist()) <= 0:
        raise RuntimeError("A task has zero shared-layer gradient.")

    print("\nSMOKE TEST PASSED")
    print("Both tasks propagated gradients: PASS")
    print("Bounded task weights: PASS")
    print("Task weights sum to 2: PASS")
    print("Original dataset / split / baseline modified: NO")
    print("Validation or test data accessed: NO")
    print("Training artifacts saved: NO")


# ============================================================
# TRAIN ONE SEED
# ============================================================

def run_seed(seed, train_dataset, valid_dataset):

    run_name = f"gradnorm_seed_{seed}"
    run_dir = RUN_ROOT / run_name

    if run_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing seed directory: {run_dir}"
        )

    run_dir.mkdir(parents=True, exist_ok=False)

    print("\n" + "=" * 76)
    print(f"STARTING BOUNDED EMA-GRADNORM V2 — SEED {seed}")
    print("=" * 76)

    set_all_seeds(seed)

    train_dataset.augmentation_attempts = 0
    train_dataset.augmentation_rejections = 0
    train_dataset.augmentation_fallbacks = 0

    model = make_model()

    train_loader = make_train_loader(train_dataset, seed)
    valid_loader = make_valid_loader(valid_dataset)

    model_optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=MODEL_LR,
        weight_decay=MODEL_WEIGHT_DECAY,
    )

    task_weight_logit = nn.Parameter(torch.tensor(0.0))

    task_weight_optimizer = torch.optim.Adam(
        [task_weight_logit],
        lr=TASK_WEIGHT_LR,
    )

    config = {
        "protocol_id": PROTOCOL_ID,
        "run_name": run_name,
        "seed": seed,
        "input_resolution": INPUT_SIZE,
        "mask_resolution": MASK_SIZE,
        "batch_size": BATCH_SIZE,
        "validation_batch_size": VALIDATION_BATCH_SIZE,
        "maximum_epochs": MAX_EPOCHS,
        "early_stopping_patience": PATIENCE,
        "model_optimizer": "AdamW",
        "model_learning_rate": MODEL_LR,
        "model_weight_decay": MODEL_WEIGHT_DECAY,
        "model_gradient_clip": MODEL_GRADIENT_CLIP,
        "task_weight_optimizer": "Adam",
        "task_weight_learning_rate": TASK_WEIGHT_LR,
        "gradnorm_alpha": GRADNORM_ALPHA,
        "ema_beta": EMA_BETA,
        "task_weight_bounds": [
            MIN_TASK_WEIGHT,
            MAX_TASK_WEIGHT,
        ],
        "task_weight_sum": TASK_WEIGHT_SUM,
        "task_weight_update_frequency": "Once per complete epoch",
        "initial_loss_reference": "Complete epoch 1 mean task losses",
        "shared_layer": f"encoder.features[{SHARED_LAYER_INDEX}]",
        "matched_reference": f"fracture_evidence_study_v2/multitask_seed_{seed}",
        "baseline_checkpoint_sha256": EXPECTED_BASELINE_SHA256,
        "test_data_used": False,
    }

    save_json(run_dir / "run_config.json", config)

    best_auc = -float("inf")
    best_ap = -float("inf")
    best_loss = float("inf")

    best_epoch = 0
    best_state = None
    best_validation = None

    best_weights_used = None
    best_weights_after_update = None

    no_improvement = 0

    history = []

    initial_losses = None
    ema_losses = None

    run_start = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):

        epoch_start = time.perf_counter()

        aug_before = (
            train_dataset.augmentation_attempts,
            train_dataset.augmentation_rejections,
            train_dataset.augmentation_fallbacks,
        )

        weights_used_tensor = weights_from_logit(
            task_weight_logit.detach()
        )

        weights_used = [
            float(weights_used_tensor[0]),
            float(weights_used_tensor[1]),
        ]

        train_metrics, epoch_losses, epoch_norms = run_training_epoch(
            model,
            train_loader,
            model_optimizer,
            weights_used_tensor,
        )

        initial_losses, ema_losses = update_ema_losses(
            epoch_losses,
            initial_losses,
            ema_losses,
        )

        gradnorm_metrics = update_task_weights(
            task_weight_logit,
            task_weight_optimizer,
            epoch_norms,
            initial_losses,
            ema_losses,
        )

        weights_after_tensor = weights_from_logit(
            task_weight_logit.detach()
        )

        weights_after = [
            float(weights_after_tensor[0]),
            float(weights_after_tensor[1]),
        ]

        aug_after = (
            train_dataset.augmentation_attempts,
            train_dataset.augmentation_rejections,
            train_dataset.augmentation_fallbacks,
        )

        augmentation = {
            "augmentation_attempts": aug_after[0] - aug_before[0],
            "augmentation_rejections": aug_after[1] - aug_before[1],
            "augmentation_fallbacks": aug_after[2] - aug_before[2],
        }

        validation = v2.validate(
            model,
            valid_loader,
            "multitask",
        )

        cls = validation["classification"]
        seg = validation["segmentation"]

        auc = cls["auroc"]
        ap = cls["average_precision"]
        val_loss = cls["classification_loss"]

        # Same lexicographic checkpoint-selection policy as V2.
        improved = (
            auc > best_auc + 1e-7
            or (
                abs(auc - best_auc) <= 1e-7
                and ap > best_ap + 1e-7
            )
            or (
                abs(auc - best_auc) <= 1e-7
                and abs(ap - best_ap) <= 1e-7
                and val_loss < best_loss - 1e-7
            )
        )

        if improved:

            best_auc = auc
            best_ap = ap
            best_loss = val_loss
            best_epoch = epoch

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            best_validation = validation

            # Store the weights actually used to train this epoch.
            best_weights_used = weights_used
            best_weights_after_update = weights_after

            no_improvement = 0

        else:
            no_improvement += 1

        row = {
            "epoch": epoch,

            "train_total_loss": train_metrics["total_loss"],
            "train_classification_loss": train_metrics["classification_loss"],
            "train_segmentation_loss": train_metrics["segmentation_loss"],

            "base_classification_gradient_norm": (
                train_metrics["base_classification_gradient_norm"]
            ),
            "base_segmentation_gradient_norm": (
                train_metrics["base_segmentation_gradient_norm"]
            ),

            "weighted_classification_gradient_norm": (
                weights_used[0]
                * train_metrics["base_classification_gradient_norm"]
            ),
            "weighted_segmentation_gradient_norm": (
                weights_used[1]
                * train_metrics["base_segmentation_gradient_norm"]
            ),

            "ema_classification_loss": float(ema_losses[0]),
            "ema_segmentation_loss": float(ema_losses[1]),

            "initial_classification_loss": float(initial_losses[0]),
            "initial_segmentation_loss": float(initial_losses[1]),

            "relative_loss_classification": (
                gradnorm_metrics["relative_loss_classification"]
            ),
            "relative_loss_segmentation": (
                gradnorm_metrics["relative_loss_segmentation"]
            ),

            "inverse_rate_classification": (
                gradnorm_metrics["inverse_rate_classification"]
            ),
            "inverse_rate_segmentation": (
                gradnorm_metrics["inverse_rate_segmentation"]
            ),

            "gradnorm_objective_before_weight_update": (
                gradnorm_metrics["gradnorm_objective"]
            ),

            "task_weight_logit_gradient": (
                gradnorm_metrics["task_weight_logit_gradient"]
            ),

            "classification_task_weight_used": weights_used[0],
            "segmentation_task_weight_used": weights_used[1],

            "classification_task_weight_after_update": weights_after[0],
            "segmentation_task_weight_after_update": weights_after[1],

            "validation_classification_loss": val_loss,
            "validation_auroc": auc,
            "validation_average_precision": ap,

            "validation_accuracy_at_0_5": cls["accuracy_at_0_5"],
            "validation_balanced_accuracy_at_0_5": (
                cls["balanced_accuracy_at_0_5"]
            ),
            "validation_sensitivity_at_0_5": cls["sensitivity_at_0_5"],
            "validation_specificity_at_0_5": cls["specificity_at_0_5"],
            "validation_f1_at_0_5": cls["f1_at_0_5"],

            "validation_segmentation_loss": seg["segmentation_loss"],
            "validation_positive_mean_dice": (
                seg["mean_dice_positive_images"]
            ),
            "validation_positive_mean_iou": (
                seg["mean_iou_positive_images"]
            ),
            "validation_negative_foreground_fraction": (
                seg["mean_negative_predicted_foreground_fraction"]
            ),

            **augmentation,

            "is_best_checkpoint": improved,
            "epoch_seconds": round(
                time.perf_counter() - epoch_start,
                3,
            ),
        }

        history.append(row)

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"loss={train_metrics['total_loss']:.4f} | "
            f"AUROC={auc:.4f} | AP={ap:.4f} | "
            f"Dice={seg['mean_dice_positive_images']:.4f} | "
            f"w_used=({weights_used[0]:.3f},{weights_used[1]:.3f}) | "
            f"w_next=({weights_after[0]:.3f},{weights_after[1]:.3f}) | "
            f"L_grad={gradnorm_metrics['gradnorm_objective']:.5f} | "
            f"aug_rejected={augmentation['augmentation_rejections']} | "
            f"fallbacks={augmentation['augmentation_fallbacks']} | "
            f"{'BEST' if improved else 'no improvement'}",
            flush=True,
        )

        if no_improvement >= PATIENCE:
            print(
                f"Early stopping at epoch {epoch}; "
                f"best epoch={best_epoch}."
            )
            break

    if best_state is None or best_validation is None:
        raise RuntimeError("No validation-selected checkpoint.")

    model.load_state_dict(best_state, strict=True)

    checkpoint_path = run_dir / "best_validation_checkpoint.pt"

    save_checkpoint(
        checkpoint_path,
        model,
        seed,
        best_epoch,
        best_validation,
        best_weights_used,
        best_weights_after_update,
    )

    save_csv(
        run_dir / "training_history.csv",
        history,
    )

    save_csv(
        run_dir / "validation_predictions.csv",
        best_validation["prediction_rows"],
    )

    final_weights = weights_from_logit(
        task_weight_logit.detach()
    )

    summary = {
        "protocol_id": PROTOCOL_ID,
        "run_name": run_name,
        "seed": seed,
        "status": "COMPLETED",
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "training_seconds": round(
            time.perf_counter() - run_start,
            3,
        ),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_source_sha256": EXPECTED_BASELINE_SHA256,

        "best_validation_classification": (
            best_validation["classification"]
        ),
        "best_validation_segmentation": (
            best_validation["segmentation"]
        ),

        "task_weights_used_during_selected_epoch": {
            "classification": best_weights_used[0],
            "segmentation": best_weights_used[1],
        },

        "task_weights_after_selected_epoch_update": {
            "classification": best_weights_after_update[0],
            "segmentation": best_weights_after_update[1],
        },

        "final_task_weights": {
            "classification": float(final_weights[0]),
            "segmentation": float(final_weights[1]),
        },

        "task_weight_bounds": [
            MIN_TASK_WEIGHT,
            MAX_TASK_WEIGHT,
        ],

        "augmentation_totals": {
            "attempts": train_dataset.augmentation_attempts,
            "rejections": train_dataset.augmentation_rejections,
            "fallbacks": train_dataset.augmentation_fallbacks,
        },

        "test_data_used": False,
        "test_evaluation_performed": False,
    }

    save_json(
        run_dir / "run_summary.json",
        summary,
    )

    print(
        f"\nCompleted {run_name} | "
        f"best epoch={best_epoch} | "
        f"AUROC={best_auc:.6f} | "
        f"AP={best_ap:.6f}"
    )

    print("Selected checkpoint weights:", best_weights_used)

    return summary


# ============================================================
# INDEX ALL COMPLETED SEEDS
# ============================================================

def write_completed_index():

    completed = []

    for seed in SEEDS:

        path = (
            RUN_ROOT
            / f"gradnorm_seed_{seed}"
            / "run_summary.json"
        )

        if path.is_file():

            with path.open("r", encoding="utf-8") as file:
                completed.append(json.load(file))

    if not completed:
        return

    completed_seeds = [
        item["seed"]
        for item in completed
    ]

    suffix = "_".join(str(seed) for seed in completed_seeds)

    index_path = RUN_ROOT / f"study_results_index_completed_{suffix}.csv"
    summary_path = RUN_ROOT / f"study_summary_completed_{suffix}.json"

    index_rows = []

    for item in completed:

        cls = item["best_validation_classification"]
        seg = item["best_validation_segmentation"]

        index_rows.append({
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

            "validation_positive_mean_dice": (
                seg["mean_dice_positive_images"]
            ),
            "validation_positive_mean_iou": (
                seg["mean_iou_positive_images"]
            ),
            "validation_negative_foreground_fraction": (
                seg["mean_negative_predicted_foreground_fraction"]
            ),

            "selected_epoch_classification_weight": (
                item["task_weights_used_during_selected_epoch"]["classification"]
            ),
            "selected_epoch_segmentation_weight": (
                item["task_weights_used_during_selected_epoch"]["segmentation"]
            ),

            "final_classification_weight": (
                item["final_task_weights"]["classification"]
            ),
            "final_segmentation_weight": (
                item["final_task_weights"]["segmentation"]
            ),

            "augmentation_rejections": item["augmentation_totals"]["rejections"],
            "augmentation_fallbacks": item["augmentation_totals"]["fallbacks"],
        })

    save_csv(index_path, index_rows)

    save_json(summary_path, {
        "protocol_id": PROTOCOL_ID,
        "study": "Bounded epoch-wise EMA-smoothed GradNorm V2",
        "status": (
            "COMPLETED"
            if len(completed) == len(SEEDS)
            else "PARTIAL"
        ),
        "completed_seeds": completed_seeds,
        "planned_seeds": SEEDS,
        "task_weight_bounds": [
            MIN_TASK_WEIGHT,
            MAX_TASK_WEIGHT,
        ],
        "task_weight_sum": TASK_WEIGHT_SUM,
        "task_weight_learning_rate": TASK_WEIGHT_LR,
        "gradnorm_alpha": GRADNORM_ALPHA,
        "ema_beta": EMA_BETA,
        "task_weight_update_frequency": "Once per complete training epoch",
        "initial_loss_reference": "Complete epoch 1 training averages",
        "shared_layer": f"encoder.features[{SHARED_LAYER_INDEX}]",
        "matched_reference": "fracture_evidence_study_v2/multitask_seed_<seed>",
        "test_data_used": False,
        "test_evaluation_performed": False,
        "frozen_split_modified": False,
        "original_dataset_modified": False,
        "frozen_baseline_modified": False,
        "results_index": str(index_path),
    })

    print("\nCompleted-seed index:", index_path)
    print(
        "Study status:",
        "COMPLETED" if len(completed) == len(SEEDS) else "PARTIAL",
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run one real training batch without saving artifacts.",
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        choices=SEEDS,
        default=[42],
        help="Pilot defaults to seed 42. Later use --seeds 123 2026.",
    )

    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Duplicate seeds supplied.")

    torch.set_num_threads(CPU_THREADS)

    if torch.cuda.is_available():
        raise RuntimeError("CPU-only experiment expected.")

    study_config = {
        "protocol_id": PROTOCOL_ID,
        "task_weight_bounds": [MIN_TASK_WEIGHT, MAX_TASK_WEIGHT],
        "task_weight_sum": TASK_WEIGHT_SUM,
        "task_weight_learning_rate": TASK_WEIGHT_LR,
        "gradnorm_alpha": GRADNORM_ALPHA,
        "ema_beta": EMA_BETA,
        "task_weight_update_frequency": "once_per_epoch",
        "initial_loss_reference": "complete_epoch_1_mean",
        "shared_layer": f"encoder.features[{SHARED_LAYER_INDEX}]",
        "model_learning_rate": MODEL_LR,
        "model_weight_decay": MODEL_WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
        "validation_batch_size": VALIDATION_BATCH_SIZE,
        "maximum_epochs": MAX_EPOCHS,
        "early_stopping_patience": PATIENCE,
        "seeds": SEEDS,
        "baseline_checkpoint_sha256": EXPECTED_BASELINE_SHA256,
    }

    # Permit adding new seed runs only to this exact protocol.
    if RUN_ROOT.exists():

        config_path = RUN_ROOT / "study_config.json"

        if not config_path.is_file():
            raise FileExistsError(
                "Output root exists without this protocol configuration. "
                "Refusing to reuse it."
            )

        with config_path.open("r", encoding="utf-8") as file:
            existing_config = json.load(file)

        if existing_config != study_config:
            raise RuntimeError(
                "Existing study configuration differs. Refusing to append."
            )

    else:

        RUN_ROOT.mkdir(parents=True, exist_ok=False)

        save_json(
            RUN_ROOT / "study_config.json",
            study_config,
        )

    print("=" * 76)
    print("FRACATLAS BOUNDED EMA-SMOOTHED GRADNORM V2")
    print("=" * 76)

    print("Device: CPU")
    print("Threads:", torch.get_num_threads())
    print("Requested seeds:", args.seeds)
    print("Task weight bounds:", MIN_TASK_WEIGHT, MAX_TASK_WEIGHT)
    print("Task weight sum:", TASK_WEIGHT_SUM)
    print("Task-weight learning rate:", TASK_WEIGHT_LR)
    print("EMA beta:", EMA_BETA)
    print("GradNorm alpha:", GRADNORM_ALPHA)
    print("Update frequency: once per epoch")
    print("Initial reference: complete epoch 1 mean losses")
    print("Shared layer:", f"encoder.features[{SHARED_LAYER_INDEX}]")

    train_dataset = FracAtlasMultiTaskDataset(
        split="train",
        augment=True,
    )

    valid_dataset = FracAtlasMultiTaskDataset(
        split="valid",
        augment=False,
    )

    for seed in args.seeds:
        run_seed(seed, train_dataset, valid_dataset)

    write_completed_index()

    print("\nSTAGE 35C REQUESTED RUNS FINISHED")
    print("Output root:", RUN_ROOT)
    print("Test data used: NO")
    print("Original dataset modified: NO")
    print("Frozen split modified: NO")
    print("Frozen baseline modified: NO")


if __name__ == "__main__":
    main()