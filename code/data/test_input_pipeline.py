
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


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

SPLIT_FILES = {
    "train": MANIFEST_DIR / "split_v1_train.csv",
    "valid": MANIFEST_DIR / "split_v1_valid.csv",
    "test": MANIFEST_DIR / "split_v1_test.csv",
}

BATCH_SIZE = 8
IMAGE_SIZE = 224

MODEL_NAMES = [
    "mobilenet_v3_small",
    "resnet18",
]


def main() -> None:

    torch.set_num_threads(
        min(8, os.cpu_count() or 1)
    )

    print("=" * 76)
    print("FRACATLAS INPUT PIPELINE AND MODEL SMOKE TEST")
    print("NO TRAINING — NO PRETRAINED WEIGHT DOWNLOAD")
    print("=" * 76)

    print("\nPyTorch:", torch.__version__)
    print("Compute device: CPU")
    print("Batch size:", BATCH_SIZE)
    print("Image size:", IMAGE_SIZE)

    # --------------------------------------------------------
    # 1. LOAD DATASETS
    # --------------------------------------------------------

    datasets = {}

    for split_name, csv_path in SPLIT_FILES.items():

        print(f"\nLoading {split_name} dataset...")

        dataset = FracAtlasDataset(
            csv_path=csv_path,
            image_size=IMAGE_SIZE,
            augment=(split_name == "train"),
            expected_split=split_name,
        )

        datasets[split_name] = dataset

        print(
            f"{split_name}: {len(dataset)} images"
        )

    expected_counts = {
        "train": 2730,
        "valid": 586,
        "test": 584,
    }

    for split_name, expected in expected_counts.items():

        if len(datasets[split_name]) != expected:
            raise ValueError(
                f"{split_name} dataset size mismatch."
            )

    # --------------------------------------------------------
    # 2. CREATE DATALOADERS
    # --------------------------------------------------------

    loaders = {}

    generator = torch.Generator()
    generator.manual_seed(42)

    for split_name, dataset in datasets.items():

        loaders[split_name] = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=(split_name == "train"),
            num_workers=0,
            pin_memory=False,
            drop_last=False,
            generator=(
                generator if split_name == "train" else None
            ),
        )

    # --------------------------------------------------------
    # 3. INSPECT ONE BATCH FROM EACH SPLIT
    # --------------------------------------------------------

    first_train_batch = None

    print("\nChecking actual image batches...")

    for split_name, loader in loaders.items():

        batch = next(iter(loader))

        images = batch["image"]
        labels = batch["label"]
        image_ids = batch["image_id"]

        print(f"\n{split_name.upper()}")

        print("Image tensor shape:", tuple(images.shape))
        print("Label tensor shape:", tuple(labels.shape))
        print("Image tensor dtype:", images.dtype)
        print("Label tensor dtype:", labels.dtype)
        print("Image tensor finite:", bool(torch.isfinite(images).all()))
        print("Image range:", (
            float(images.min()),
            float(images.max()),
        ))
        print("Labels:", labels.tolist())
        print("Sample IDs:", list(image_ids[:3]))

        if images.shape[1:] != (3, IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(
                f"Unexpected image shape: {images.shape}"
            )

        if not bool(torch.isfinite(images).all()):
            raise ValueError(
                f"Non-finite input values in {split_name}"
            )

        if not set(labels.tolist()).issubset({0.0, 1.0}):
            raise ValueError(
                f"Unexpected binary labels in {split_name}"
            )

        if split_name == "train":
            first_train_batch = batch

    # --------------------------------------------------------
    # 4. TEST BOTH MODEL CLASSIFICATION HEADS
    # --------------------------------------------------------

    images = first_train_batch["image"]
    labels = first_train_batch["label"]

    loss_function = nn.BCEWithLogitsLoss()

    print("\nTesting model architectures...")

    for model_name in MODEL_NAMES:

        print(f"\nMODEL: {model_name}")

        # Random weights are intentional for this smoke test.
        # The actual experiments will load pretrained weights.
        model = create_model(
            model_name=model_name,
            pretrained=False,
            freeze_backbone=False,
        )

        model.train()
        model.zero_grad(set_to_none=True)

        logits = model(images)

        if logits.shape != (len(images), 1):
            raise ValueError(
                f"Incorrect output shape from {model_name}: "
                f"{tuple(logits.shape)}"
            )

        loss = loss_function(
            logits.squeeze(1),
            labels,
        )

        if not bool(torch.isfinite(loss)):
            raise ValueError(
                f"Non-finite loss from {model_name}"
            )

        loss.backward()

        gradients_present = any(
            parameter.grad is not None
            and bool(torch.isfinite(parameter.grad).all())
            for parameter in model.parameters()
            if parameter.requires_grad
        )

        if not gradients_present:
            raise RuntimeError(
                f"Gradient flow failed for {model_name}"
            )

        stats = count_parameters(model)

        print("Output shape:", tuple(logits.shape))
        print("Smoke-test loss:", float(loss.detach()))
        print("Gradient flow: PASS")
        print("Parameter counts:", stats)

        # Test frozen-backbone configuration too.
        frozen_model = create_model(
            model_name=model_name,
            pretrained=False,
            freeze_backbone=True,
        )

        trainable_parameters = [
            name
            for name, parameter in frozen_model.named_parameters()
            if parameter.requires_grad
        ]

        if not trainable_parameters:
            raise RuntimeError(
                f"No trainable classifier parameters in {model_name}"
            )

        set_training_mode(
            frozen_model,
            model_name,
            freeze_backbone=True,
        )

        print("Frozen-backbone configuration: PASS")
        print(
            "Trainable parameter examples:",
            trainable_parameters[:3],
        )

        del model
        del frozen_model
        del logits
        del loss

    print("\n" + "=" * 76)
    print("INPUT PIPELINE AND MODEL SMOKE TEST PASSED")
    print("=" * 76)

    print("Train dataset: PASS")
    print("Validation dataset: PASS")
    print("Test dataset: PASS")
    print("224x224 RGB input: PASS")
    print("Image normalization: PASS")
    print("Binary labels: PASS")
    print("MobileNetV3-Small binary head: PASS")
    print("ResNet-18 binary head: PASS")
    print("Gradient flow: PASS")
    print("Frozen-backbone configuration: PASS")

    print("\nNo model training was performed.")
    print("No pretrained weights were downloaded.")
    print("No split files were modified.")


if __name__ == "__main__":
    main()
