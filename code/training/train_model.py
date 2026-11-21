
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
import torch
import torchvision
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader


# ============================================================
# PROJECT PATHS AND IMPORTS
# ============================================================

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_ROOT.parent

sys.path.insert(0, str(CODE_ROOT))

from data.fracatlas_dataset import FracAtlasDataset
from models.model_factory import (
    create_model,
    set_training_mode,
    count_parameters,
)


MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"

TRAIN_CSV = MANIFEST_DIR / "split_v1_train.csv"
VALID_CSV = MANIFEST_DIR / "split_v1_valid.csv"

EXPERIMENT_ROOT = (
    PROJECT_ROOT / "results" / "experiments"
)


# ============================================================
# CSV AND HASH UTILITIES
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


def write_json(
    path: Path,
    data: dict[str, Any],
) -> None:

    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def write_history_csv(
    path: Path,
    history: list[dict[str, Any]],
) -> None:

    if not history:
        raise ValueError("Training history is empty.")

    columns = list(history[0].keys())

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=columns,
        )

        writer.writeheader()
        writer.writerows(history)


# ============================================================
# ARGUMENTS
# ============================================================

def parse_arguments() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=(
            "Train a FracAtlas binary fracture classifier "
            "using the verified Experiment Split V1."
        )
    )

    parser.add_argument(
        "--model",
        required=True,
        choices=[
            "mobilenet_v3_small",
            "resnet18",
        ],
    )

    parser.add_argument(
        "--run-name",
        required=True,
        help="Unique experiment directory name.",
    )

    parser.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=12,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--min-delta",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
    )

    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
        help="Optional partial-epoch benchmark limit.",
    )

    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=None,
        help="Optional partial-validation benchmark limit.",
    )

    return parser.parse_args()


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_random_seeds(seed: int) -> None:

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_cpu(threads: int) -> None:

    available = os.cpu_count() or 1
    selected = min(threads, available)

    torch.set_num_threads(selected)

    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # Inter-op threads may already have been initialized.
        pass

    print("Available CPU threads:", available)
    print("PyTorch CPU threads:", torch.get_num_threads())


# ============================================================
# DATA LOADERS
# ============================================================

def create_dataloaders(
    args: argparse.Namespace,
    generator: torch.Generator,
) -> tuple[DataLoader, DataLoader, int, int]:

    train_dataset = FracAtlasDataset(
        csv_path=TRAIN_CSV,
        image_size=args.image_size,
        augment=True,
        expected_split="train",
    )

    valid_dataset = FracAtlasDataset(
        csv_path=VALID_CSV,
        image_size=args.image_size,
        augment=False,
        expected_split="valid",
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
        generator=generator,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )

    train_labels = Counter(
        str(row["label"]).strip()
        for row in train_dataset.records
    )

    negatives = train_labels.get("0", 0)
    positives = train_labels.get("1", 0)

    if negatives == 0 or positives == 0:
        raise ValueError(
            f"Training data must contain both classes: {train_labels}"
        )

    print("\nDataset sizes:")
    print("Train:", len(train_dataset))
    print("Validation:", len(valid_dataset))

    print("Training class counts:", dict(train_labels))

    return (
        train_loader,
        valid_loader,
        negatives,
        positives,
    )


# ============================================================
# CLASSIFICATION METRICS
# ============================================================

def calculate_metrics(
    labels: list[int],
    probabilities: list[float],
) -> dict[str, Any]:

    if not labels:
        raise ValueError("No predictions were collected.")

    y_true = np.asarray(labels, dtype=np.int64)
    y_prob = np.asarray(probabilities, dtype=np.float64)

    if not np.isfinite(y_prob).all():
        raise ValueError(
            "Model generated non-finite prediction probabilities."
        )

    y_pred = (y_prob >= 0.5).astype(np.int64)

    unique_classes = np.unique(y_true)

    auc = None
    average_precision = None

    if len(unique_classes) == 2:
        auc = float(
            roc_auc_score(y_true, y_prob)
        )

        average_precision = float(
            average_precision_score(y_true, y_prob)
        )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    sensitivity = (
        float(tp / (tp + fn))
        if (tp + fn) else None
    )

    specificity = (
        float(tn / (tn + fp))
        if (tn + fp) else None
    )

    return {
        "sample_count": int(len(y_true)),
        "positive_count": int((y_true == 1).sum()),
        "negative_count": int((y_true == 0).sum()),
        "roc_auc": auc,
        "average_precision": average_precision,
        "accuracy": float((y_pred == y_true).mean()),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "precision_at_0_5": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "sensitivity_at_0_5": sensitivity,
        "specificity_at_0_5": specificity,
        "f1_at_0_5": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: AdamW,
    criterion: nn.Module,
    device: torch.device,
    args: argparse.Namespace,
    epoch: int,
) -> dict[str, Any]:

    set_training_mode(
        model,
        args.model,
        args.freeze_backbone,
    )

    total_loss = 0.0
    total_samples = 0

    all_labels = []
    all_probabilities = []

    start_time = time.perf_counter()

    limit = args.max_train_batches

    for batch_index, batch in enumerate(loader, start=1):

        if limit is not None and batch_index > limit:
            break

        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images).squeeze(1)

        loss = criterion(
            logits,
            labels,
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite training loss in epoch {epoch}, "
                f"batch {batch_index}"
            )

        loss.backward()

        optimizer.step()

        batch_size = labels.size(0)

        total_loss += (
            float(loss.detach()) * batch_size
        )

        total_samples += batch_size

        probabilities = torch.sigmoid(
            logits.detach()
        )

        all_labels.extend(
            labels.detach().cpu().numpy().astype(int).tolist()
        )

        all_probabilities.extend(
            probabilities.cpu().numpy().astype(float).tolist()
        )

        if (
            batch_index == 1
            or batch_index % 50 == 0
            or (
                limit is not None
                and batch_index == limit
            )
        ):

            elapsed = time.perf_counter() - start_time

            print(
                f"Epoch {epoch} | "
                f"Train batch {batch_index} | "
                f"Loss {float(loss.detach()):.4f} | "
                f"Elapsed {elapsed:.1f}s"
            )

    if total_samples == 0:
        raise RuntimeError("No training samples processed.")

    metrics = calculate_metrics(
        all_labels,
        all_probabilities,
    )

    metrics["loss"] = total_loss / total_samples

    metrics["elapsed_seconds"] = (
        time.perf_counter() - start_time
    )

    return metrics


# ============================================================
# VALIDATION
# ============================================================

@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    max_batches: int | None = None,
) -> dict[str, Any]:

    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_labels = []
    all_probabilities = []

    start_time = time.perf_counter()

    for batch_index, batch in enumerate(loader, start=1):

        if max_batches is not None and batch_index > max_batches:
            break

        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        logits = model(images).squeeze(1)

        loss = criterion(
            logits,
            labels,
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite validation loss in batch {batch_index}"
            )

        batch_size = labels.size(0)

        total_loss += (
            float(loss) * batch_size
        )

        total_samples += batch_size

        probabilities = torch.sigmoid(logits)

        all_labels.extend(
            labels.cpu().numpy().astype(int).tolist()
        )

        all_probabilities.extend(
            probabilities.cpu().numpy().astype(float).tolist()
        )

    if total_samples == 0:
        raise RuntimeError("No validation samples processed.")

    metrics = calculate_metrics(
        all_labels,
        all_probabilities,
    )

    metrics["loss"] = total_loss / total_samples

    metrics["elapsed_seconds"] = (
        time.perf_counter() - start_time
    )

    return metrics


# ============================================================
# CHECKPOINT SELECTION
# ============================================================

def is_better_checkpoint(
    current: dict[str, Any],
    best: dict[str, Any] | None,
    min_delta: float,
) -> bool:

    if best is None:
        return True

    current_auc = current["roc_auc"]
    best_auc = best["roc_auc"]

    # When full validation includes both classes,
    # prioritize ROC-AUC and use validation loss as a tie-breaker.
    if current_auc is not None and best_auc is not None:

        if current_auc > best_auc + min_delta:
            return True

        if (
            abs(current_auc - best_auc) <= min_delta
            and current["loss"] < best["loss"]
        ):
            return True

        return False

    # Fallback when a partial benchmark contains only one class.
    if current_auc is None and best_auc is None:
        return current["loss"] < best["loss"] - min_delta

    return False


# ============================================================
# MAIN TRAINING
# ============================================================

def main() -> None:

    args = parse_arguments()

    # --------------------------------------------------------
    # BASIC ARGUMENT VALIDATION
    # --------------------------------------------------------

    if args.epochs < 1:
        raise ValueError("Epoch count must be at least 1.")

    if args.batch_size < 1:
        raise ValueError("Batch size must be at least 1.")

    if args.patience < 1:
        raise ValueError("Patience must be at least 1.")

    if args.cpu_threads < 1:
        raise ValueError("CPU thread count must be at least 1.")

    if args.max_train_batches is not None:
        if args.max_train_batches < 1:
            raise ValueError("max-train-batches must be positive.")

    if args.max_val_batches is not None:
        if args.max_val_batches < 1:
            raise ValueError("max-val-batches must be positive.")

    if args.run_name != Path(args.run_name).name:
        raise ValueError("Invalid run name.")

    if not re.fullmatch(
        r"[A-Za-z0-9_-]+",
        args.run_name,
    ):
        raise ValueError(
            "Run name may contain only letters, digits, '_' and '-'."
        )

    benchmark_mode = (
        args.max_train_batches is not None
        or args.max_val_batches is not None
    )

    if benchmark_mode and args.epochs != 1:
        raise ValueError(
            "Partial benchmark mode must use --epochs 1."
        )

    # --------------------------------------------------------
    # OUTPUT DIRECTORY
    # --------------------------------------------------------

    run_dir = EXPERIMENT_ROOT / args.run_name

    if run_dir.exists():
        raise FileExistsError(
            f"Experiment directory already exists. "
            f"Nothing will be overwritten: {run_dir}"
        )

    if not TRAIN_CSV.is_file():
        raise FileNotFoundError(TRAIN_CSV)

    if not VALID_CSV.is_file():
        raise FileNotFoundError(VALID_CSV)

    EXPERIMENT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # ENVIRONMENT
    # --------------------------------------------------------

    set_random_seeds(args.seed)

    configure_cpu(args.cpu_threads)

    device = torch.device("cpu")

    print("\n" + "=" * 76)
    print("FRACATLAS TRAINING ENGINE")
    print("=" * 76)

    print("Run:", args.run_name)
    print("Model:", args.model)
    print("Pretrained:", args.pretrained)
    print("Freeze backbone:", args.freeze_backbone)
    print("Device:", device)
    print("Benchmark mode:", benchmark_mode)

    print("PyTorch:", torch.__version__)
    print("TorchVision:", torchvision.__version__)
    print("NumPy:", np.__version__)
    print("scikit-learn:", sklearn.__version__)
    print("Python:", platform.python_version())

    # --------------------------------------------------------
    # DATA LOADERS
    # --------------------------------------------------------

    generator = torch.Generator()
    generator.manual_seed(args.seed)

    (
        train_loader,
        valid_loader,
        negatives,
        positives,
    ) = create_dataloaders(
        args,
        generator,
    )

    # --------------------------------------------------------
    # MODEL INITIALIZATION
    # --------------------------------------------------------

    print("\nInitializing model...")

    print(
        "Pretrained initialization may download ImageNet weights "
        "if they are not already cached."
    )

    model = create_model(
        model_name=args.model,
        pretrained=args.pretrained,
        freeze_backbone=args.freeze_backbone,
    )

    model = model.to(device)

    parameter_stats = count_parameters(model)

    print("Parameter counts:", parameter_stats)

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    if not trainable_parameters:
        raise RuntimeError(
            "No trainable model parameters found."
        )

    # --------------------------------------------------------
    # LOSS AND OPTIMIZER
    # --------------------------------------------------------

    positive_weight = negatives / positives

    pos_weight_tensor = torch.tensor(
        [positive_weight],
        dtype=torch.float32,
        device=device,
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight_tensor
    )

    if args.learning_rate is not None:
        learning_rate = args.learning_rate

    elif args.freeze_backbone:
        learning_rate = 1e-3

    else:
        learning_rate = 1e-4

    optimizer = AdamW(
        trainable_parameters,
        lr=learning_rate,
        weight_decay=args.weight_decay,
    )

    print("\nTraining configuration:")
    print("Positive class weight:", round(positive_weight, 6))
    print("Learning rate:", learning_rate)
    print("Weight decay:", args.weight_decay)
    print("Optimizer: AdamW")
    print("Loss: BCEWithLogitsLoss")
    print("Batch size:", args.batch_size)
    print("Epochs:", args.epochs)
    print("Patience:", args.patience)

    # --------------------------------------------------------
    # RUN CONFIGURATION
    # --------------------------------------------------------

    weights_name = (
        "MobileNet_V3_Small_Weights.IMAGENET1K_V1"
        if args.model == "mobilenet_v3_small" and args.pretrained
        else (
            "ResNet18_Weights.IMAGENET1K_V1"
            if args.model == "resnet18" and args.pretrained
            else None
        )
    )

    run_config = {
        "run_name": args.run_name,
        "run_type": (
            "PARTIAL_CPU_BENCHMARK_NOT_FINAL_EXPERIMENT"
            if benchmark_mode
            else "FULL_TRAINING_EXPERIMENT"
        ),
        "model": args.model,
        "pretrained": args.pretrained,
        "pretrained_weights": weights_name,
        "freeze_backbone": args.freeze_backbone,
        "device": "cpu",
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "epochs_requested": args.epochs,
        "patience": args.patience,
        "seed": args.seed,
        "learning_rate": learning_rate,
        "weight_decay": args.weight_decay,
        "positive_class_weight": positive_weight,
        "loss": "BCEWithLogitsLoss",
        "optimizer": "AdamW",
        "threshold_for_logged_metrics": 0.5,
        "threshold_tuning_performed": False,
        "training_data_csv": str(TRAIN_CSV),
        "validation_data_csv": str(VALID_CSV),
        "test_data_loaded": False,
        "test_evaluation_performed": False,
        "training_data_sha256": sha256_file(TRAIN_CSV),
        "validation_data_sha256": sha256_file(VALID_CSV),
        "cpu_threads": torch.get_num_threads(),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "numpy_version": np.__version__,
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "training_augmentation": (
            "Mild affine rotation, translation and scale; "
            "no flips."
        ),
        "validation_augmentation": "None",
        "preprocessing": (
            "RGB conversion, aspect-ratio-preserving resize, "
            "square padding and ImageNet normalization."
        ),
        "max_train_batches": args.max_train_batches,
        "max_val_batches": args.max_val_batches,
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    # Create run directory only after all input validation
    # and model initialization have succeeded.
    run_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    write_json(
        run_dir / "run_config.json",
        run_config,
    )

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------

    history = []

    best_metrics = None
    best_epoch = None
    patience_counter = 0
    stopped_early = False

    training_start = time.perf_counter()

    print("\n" + "=" * 76)
    print("STARTING TRAINING")
    print("=" * 76)

    for epoch in range(1, args.epochs + 1):

        print(f"\n========== EPOCH {epoch}/{args.epochs} ==========")

        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            args=args,
            epoch=epoch,
        )

        valid_metrics = evaluate(
            model=model,
            loader=valid_loader,
            criterion=criterion,
            device=device,
            max_batches=args.max_val_batches,
        )

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_roc_auc": train_metrics["roc_auc"],
            "train_average_precision": (
                train_metrics["average_precision"]
            ),
            "train_accuracy": train_metrics["accuracy"],
            "train_f1_at_0_5": train_metrics["f1_at_0_5"],
            "train_samples": train_metrics["sample_count"],
            "train_seconds": train_metrics["elapsed_seconds"],
            "valid_loss": valid_metrics["loss"],
            "valid_roc_auc": valid_metrics["roc_auc"],
            "valid_average_precision": (
                valid_metrics["average_precision"]
            ),
            "valid_accuracy": valid_metrics["accuracy"],
            "valid_balanced_accuracy": (
                valid_metrics["balanced_accuracy"]
            ),
            "valid_precision_at_0_5": (
                valid_metrics["precision_at_0_5"]
            ),
            "valid_sensitivity_at_0_5": (
                valid_metrics["sensitivity_at_0_5"]
            ),
            "valid_specificity_at_0_5": (
                valid_metrics["specificity_at_0_5"]
            ),
            "valid_f1_at_0_5": (
                valid_metrics["f1_at_0_5"]
            ),
            "valid_samples": valid_metrics["sample_count"],
            "valid_seconds": valid_metrics["elapsed_seconds"],
        }

        history.append(epoch_record)

        print("\nEpoch results:")
        print(f"Train loss: {train_metrics['loss']:.5f}")
        print(f"Valid loss: {valid_metrics['loss']:.5f}")
        print(f"Train samples: {train_metrics['sample_count']}")
        print(f"Valid samples: {valid_metrics['sample_count']}")

        if valid_metrics["roc_auc"] is not None:
            print(
                "Validation AUROC: "
                f"{valid_metrics['roc_auc']:.5f}"
            )

            print(
                "Validation average precision: "
                f"{valid_metrics['average_precision']:.5f}"
            )

        else:
            print(
                "Validation AUROC: UNAVAILABLE "
                "(this evaluated subset contains one class)"
            )

        print(
            "Validation sensitivity @ 0.5: "
            f"{valid_metrics['sensitivity_at_0_5']}"
        )

        print(
            "Validation specificity @ 0.5: "
            f"{valid_metrics['specificity_at_0_5']}"
        )

        # ----------------------------------------------------
        # BENCHMARK MODE
        # ----------------------------------------------------

        if benchmark_mode:
            print(
                "\nBenchmark mode: no final model checkpoint "
                "will be selected."
            )

            continue

        # ----------------------------------------------------
        # BEST CHECKPOINT SELECTION
        # ----------------------------------------------------

        if is_better_checkpoint(
            valid_metrics,
            best_metrics,
            args.min_delta,
        ):

            best_metrics = valid_metrics.copy()
            best_epoch = epoch
            patience_counter = 0

            checkpoint = {
                "model_name": args.model,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_validation_metrics": best_metrics,
                "run_config": run_config,
            }

            torch.save(
                checkpoint,
                run_dir / "best_checkpoint.pt",
            )

            print(
                "\nBest checkpoint updated: "
                f"epoch {epoch}"
            )

        else:

            patience_counter += 1

            print(
                f"\nNo validation improvement. "
                f"Patience: {patience_counter}/{args.patience}"
            )

        if patience_counter >= args.patience:

            stopped_early = True

            print(
                "\nEarly stopping triggered. "
                "Validation performance did not improve."
            )

            break

    # --------------------------------------------------------
    # SAVE RUN RESULTS
    # --------------------------------------------------------

    elapsed_total = (
        time.perf_counter() - training_start
    )

    write_history_csv(
        run_dir / "training_history.csv",
        history,
    )

    final_summary = {
        "status": "COMPLETED",

        "run_name": args.run_name,

        "run_type": run_config["run_type"],

        "model": args.model,

        "best_epoch": (
            best_epoch if not benchmark_mode else None
        ),

        "best_validation_metrics": (
            best_metrics if not benchmark_mode else None
        ),

        "epochs_completed": len(history),

        "early_stopping_triggered": stopped_early,

        "total_elapsed_seconds": elapsed_total,

        "history_file": str(
            run_dir / "training_history.csv"
        ),

        "best_checkpoint_file": (
            str(run_dir / "best_checkpoint.pt")
            if not benchmark_mode and best_epoch is not None
            else None
        ),

        "test_data_loaded": False,

        "test_evaluation_performed": False,

        "threshold_tuning_performed": False,

        "training_performed": True,

        "training_performance_is_final_research_result": (
            not benchmark_mode
        ),

        "limitations": [
            "This run uses the approved Experiment Split V1.",
            "The test set was not loaded or evaluated.",
            "Threshold 0.5 is used only for diagnostic training logs.",
            "The final classification threshold must be selected "
            "using validation predictions only.",
            "A partial CPU benchmark must not be reported as a "
            "complete experiment.",
        ],
    }

    write_json(
        run_dir / "run_summary.json",
        final_summary,
    )

    # --------------------------------------------------------
    # FINAL CONSOLE OUTPUT
    # --------------------------------------------------------

    print("\n" + "=" * 76)
    print("TRAINING RUN COMPLETED")
    print("=" * 76)

    print("Run:", args.run_name)
    print("Model:", args.model)
    print("Epochs completed:", len(history))

    print(
        "Total elapsed minutes:",
        round(elapsed_total / 60, 2),
    )

    if benchmark_mode:
        print(
            "Run type: PARTIAL CPU BENCHMARK — "
            "NOT A FINAL EXPERIMENT"
        )

    else:
        print("Best epoch:", best_epoch)
        print("Best validation metrics:", best_metrics)

    print("\nTest data loaded: NO")
    print("Test evaluation performed: NO")

    print("\nOutput directory:")
    print(run_dir)

    print("\nCreated:")
    print(run_dir / "run_config.json")
    print(run_dir / "training_history.csv")
    print(run_dir / "run_summary.json")

    if not benchmark_mode and best_epoch is not None:
        print(run_dir / "best_checkpoint.pt")


if __name__ == "__main__":
    main()
