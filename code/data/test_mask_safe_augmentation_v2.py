
from __future__ import annotations

import random
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "code"))

from data.fracatlas_multitask_dataset_v2 import (
    FracAtlasMultiTaskDataset,
)


def main():
    print("=" * 72)
    print("MASK-SAFE AUGMENTATION REGRESSION TEST V2")
    print("=" * 72)

    torch.set_num_threads(8)

    target_id = "IMG0002386.jpg"

    dataset = FracAtlasMultiTaskDataset(
        split="train",
        augment=True,
    )

    matches = [
        index
        for index, record in enumerate(dataset.records)
        if record["image_id"].lower() == target_id.lower()
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one record for {target_id}; "
            f"found {len(matches)}"
        )

    target_index = matches[0]

    print("\nProblem image:", target_id)
    print("Repeated augmentation trials: 100")

    # Test the exact image that caused the V1 interruption.
    for trial in range(100):
        random.seed(10000 + trial)

        sample = dataset[target_index]

        foreground = int(
            sample["mask"].sum().item()
        )

        if foreground <= 0:
            raise RuntimeError(
                f"Mask vanished in trial {trial}"
            )

        if sample["image"].shape != (3, 384, 384):
            raise RuntimeError("Incorrect image shape.")

        if sample["mask"].shape != (1, 96, 96):
            raise RuntimeError("Incorrect mask shape.")

    print("Problem image: 100/100 passed")

    # Test 25 additional positive images.
    positive_indices = [
        index
        for index, record in enumerate(dataset.records)
        if record["label"] == 1
        and record["image_id"].lower() != target_id.lower()
    ][:25]

    if len(positive_indices) != 25:
        raise RuntimeError("Could not find 25 additional positives.")

    for index in positive_indices:
        sample = dataset[index]

        if int(sample["mask"].sum().item()) <= 0:
            raise RuntimeError(
                f"Positive mask vanished: {sample['image_id']}"
            )

    print("Additional positive images: 25/25 passed")

    # Test 25 negative images.
    negative_indices = [
        index
        for index, record in enumerate(dataset.records)
        if record["label"] == 0
    ][:25]

    for index in negative_indices:
        sample = dataset[index]

        if int(sample["mask"].sum().item()) != 0:
            raise RuntimeError(
                f"Negative mask became nonempty: {sample['image_id']}"
            )

    print("Negative images: 25/25 passed")

    print("\nAugmentation statistics:")
    print("Attempts:", dataset.augmentation_attempts)
    print("Rejected transformations:", dataset.augmentation_rejections)
    print("Fallbacks:", dataset.augmentation_fallbacks)

    print("\n" + "=" * 72)
    print("MASK-SAFE AUGMENTATION TEST PASSED")
    print("=" * 72)

    print("Problem image: PASS")
    print("Additional positive masks: PASS")
    print("Negative masks: PASS")
    print("Output dimensions: PASS")

    print("\nSource images modified: NO")
    print("Mask files modified: NO")
    print("Training performed: NO")


if __name__ == "__main__":
    main()
