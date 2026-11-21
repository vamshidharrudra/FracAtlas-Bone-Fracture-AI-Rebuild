
from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

CODE_ROOT = ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from config.settings import resolve_dataset_path

MASK_ROOT = ROOT / "data" / "derived" / "localization_masks_v2"
MASK_MANIFEST = ROOT / "data" / "portable" / "derived" / "localization_masks_v2" / "mask_manifest.csv"

TRAIN_CSV = ROOT / "data" / "portable" / "manifests" / "split_v1_train.csv"
VALID_CSV = ROOT / "data" / "portable" / "manifests" / "split_v1_valid.csv"

IMAGE_SIZE = 384
MASK_SIZE = 96

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

EXPECTED = {
    "train": {0: 2252, 1: 478},
    "valid": {0: 483, 1: 103},
}

CPU_THREADS = 8


# ============================================================
# HELPERS
# ============================================================

def image_key(value: str) -> str:
    return Path(str(value).replace("\\", "/")).name.lower()


def read_csv(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        return list(reader)


def letterbox_pair(
    image: Image.Image,
    mask: Image.Image,
    target_size: int,
):
    """
    Resize image and mask identically while preserving
    aspect ratio and adding centered black padding.
    """

    if image.size != mask.size:
        raise ValueError(
            f"Image/mask dimension mismatch: "
            f"{image.size} vs {mask.size}"
        )

    width, height = image.size

    if width <= 0 or height <= 0:
        raise ValueError("Invalid image dimensions.")

    scale = min(
        target_size / width,
        target_size / height,
    )

    new_width = max(
        1,
        min(target_size, int(round(width * scale))),
    )

    new_height = max(
        1,
        min(target_size, int(round(height * scale))),
    )

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.BILINEAR,
    )

    mask = mask.resize(
        (new_width, new_height),
        Image.Resampling.NEAREST,
    )

    image_canvas = Image.new(
        "RGB",
        (target_size, target_size),
        (0, 0, 0),
    )

    mask_canvas = Image.new(
        "L",
        (target_size, target_size),
        0,
    )

    left = (target_size - new_width) // 2
    top = (target_size - new_height) // 2

    image_canvas.paste(image, (left, top))
    mask_canvas.paste(mask, (left, top))

    return image_canvas, mask_canvas


def synchronized_affine(
    image: Image.Image,
    mask: Image.Image,
):
    """
    Apply exactly the same geometric transformation to
    image and mask, using appropriate interpolation.
    """

    angle = random.uniform(-5.0, 5.0)

    translate_x = int(
        round(random.uniform(-0.03, 0.03) * IMAGE_SIZE)
    )

    translate_y = int(
        round(random.uniform(-0.03, 0.03) * IMAGE_SIZE)
    )

    scale = random.uniform(0.95, 1.05)

    translate = [translate_x, translate_y]
    shear = [0.0, 0.0]

    image = TF.affine(
        image,
        angle=angle,
        translate=translate,
        scale=scale,
        shear=shear,
        interpolation=InterpolationMode.BILINEAR,
        fill=0,
    )

    mask = TF.affine(
        mask,
        angle=angle,
        translate=translate,
        scale=scale,
        shear=shear,
        interpolation=InterpolationMode.NEAREST,
        fill=0,
    )

    return image, mask


def mask_to_tensor(mask: Image.Image) -> torch.Tensor:
    mask = mask.resize(
        (MASK_SIZE, MASK_SIZE),
        Image.Resampling.NEAREST,
    )

    array = np.array(
        mask,
        dtype=np.uint8,
        copy=True,
    )

    tensor = torch.from_numpy(array)

    return (tensor > 0).float().unsqueeze(0)


def image_to_tensor(image: Image.Image) -> torch.Tensor:
    tensor = TF.to_tensor(image)

    tensor = TF.normalize(
        tensor,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
    )

    return tensor


# ============================================================
# DATASET
# ============================================================

class FracAtlasMultiTaskDataset(Dataset):
    """
    FracAtlas classification + localization dataset.

    Returns:
        image: [3, 384, 384]
        label: scalar float tensor
        mask:  [1, 96, 96]
        image_id: filename
    """

    def __init__(
        self,
        split: str,
        augment: bool = False,
    ):
        if split not in ("train", "valid"):
            raise ValueError(
                "Only train and valid are supported."
            )

        if augment and split != "train":
            raise ValueError(
                "Augmentation is allowed only for training."
            )

        self.split = split
        self.augment = augment

        split_csv = (
            TRAIN_CSV if split == "train" else VALID_CSV
        )

        split_rows = read_csv(split_csv)
        mask_rows = read_csv(MASK_MANIFEST)

        mask_lookup = {}

        for row in mask_rows:
            key = image_key(row["image_id"])

            if key in mask_lookup:
                raise ValueError(
                    f"Duplicate mask manifest image: {key}"
                )

            mask_lookup[key] = row

        self.records = []
        label_counts = {0: 0, 1: 0}

        seen_ids = set()

        for row in split_rows:
            key = image_key(row["image_id"])

            if key in seen_ids:
                raise ValueError(
                    f"Duplicate split image ID: {key}"
                )

            seen_ids.add(key)

            if key not in mask_lookup:
                raise ValueError(
                    f"Missing mask manifest entry: {key}"
                )

            mask_row = mask_lookup[key]

            label = int(row["label"])

            if int(mask_row["label"]) != label:
                raise ValueError(
                    f"Image/mask label mismatch: {key}"
                )

            if mask_row["split"] != split:
                raise ValueError(
                    f"Image/mask split mismatch: {key}"
                )

            if row["sha256"].lower() != (
                mask_row["source_sha256"].lower()
            ):
                raise ValueError(
                    f"Source hash provenance mismatch: {key}"
                )

            image_path = resolve_dataset_path(row["source_image_path"])

            mask_path = (
                MASK_ROOT / mask_row["combined_mask_path"]
            )

            if not image_path.is_file():
                raise FileNotFoundError(image_path)

            if not mask_path.is_file():
                raise FileNotFoundError(mask_path)

            if label == 1:
                if int(mask_row["foreground_pixels"]) <= 0:
                    raise ValueError(
                        f"Positive image has empty mask: {key}"
                    )

            else:
                if int(mask_row["foreground_pixels"]) != 0:
                    raise ValueError(
                        f"Negative image has nonempty mask: {key}"
                    )

            self.records.append({
                "image_id": row["image_id"],
                "image_path": image_path,
                "mask_path": mask_path,
                "label": label,
            })

            label_counts[label] += 1

        if label_counts != EXPECTED[split]:
            raise ValueError(
                f"{split}: expected {EXPECTED[split]}, "
                f"got {label_counts}"
            )

        print(
            f"{split}: {len(self.records)} images | "
            f"negative={label_counts[0]} | "
            f"positive={label_counts[1]} | "
            f"augmentation={augment}"
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]

        with Image.open(record["image_path"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.load()

        with Image.open(record["mask_path"]) as source:
            mask = source.convert("L")
            mask.load()

        image, mask = letterbox_pair(
            image,
            mask,
            IMAGE_SIZE,
        )

        if self.augment:
            image, mask = synchronized_affine(
                image,
                mask,
            )

        image_tensor = image_to_tensor(image)
        mask_tensor = mask_to_tensor(mask)

        label_tensor = torch.tensor(
            float(record["label"]),
            dtype=torch.float32,
        )

        foreground = int(mask_tensor.sum().item())

        if record["label"] == 1 and foreground == 0:
            raise RuntimeError(
                f"Positive mask vanished during preprocessing: "
                f"{record['image_id']}"
            )

        if record["label"] == 0 and foreground != 0:
            raise RuntimeError(
                f"Negative image acquired mask pixels: "
                f"{record['image_id']}"
            )

        return {
            "image": image_tensor,
            "label": label_tensor,
            "mask": mask_tensor,
            "image_id": record["image_id"],
        }


# ============================================================
# LOADER SMOKE TEST
# ============================================================

def main():
    print("=" * 76)
    print("FRACATLAS MULTI-TASK DATASET SMOKE TEST V1")
    print("=" * 76)

    torch.set_num_threads(CPU_THREADS)

    random.seed(42)
    torch.manual_seed(42)

    train_dataset = FracAtlasMultiTaskDataset(
        split="train",
        augment=False,
    )

    valid_dataset = FracAtlasMultiTaskDataset(
        split="valid",
        augment=False,
    )

    print("\nDataset sizes:")
    print("Train:", len(train_dataset))
    print("Validation:", len(valid_dataset))

    # Locate positive and negative examples.
    train_positive_index = next(
        index
        for index, record in enumerate(train_dataset.records)
        if record["label"] == 1
    )

    train_negative_index = next(
        index
        for index, record in enumerate(train_dataset.records)
        if record["label"] == 0
    )

    valid_positive_index = next(
        index
        for index, record in enumerate(valid_dataset.records)
        if record["label"] == 1
    )

    valid_negative_index = next(
        index
        for index, record in enumerate(valid_dataset.records)
        if record["label"] == 0
    )

    samples = [
        ("train_positive", train_dataset[train_positive_index]),
        ("train_negative", train_dataset[train_negative_index]),
        ("valid_positive", valid_dataset[valid_positive_index]),
        ("valid_negative", valid_dataset[valid_negative_index]),
    ]

    print("\nIndividual sample verification:")

    for name, sample in samples:
        print(f"\n{name}: {sample['image_id']}")
        print("Image:", tuple(sample["image"].shape))
        print("Label:", float(sample["label"]))
        print("Mask:", tuple(sample["mask"].shape))
        print("Mask foreground pixels:", int(sample["mask"].sum()))

        if sample["image"].shape != (3, 384, 384):
            raise RuntimeError("Incorrect image tensor shape.")

        if sample["mask"].shape != (1, 96, 96):
            raise RuntimeError("Incorrect mask tensor shape.")

    # Test synchronized training augmentation on positive images.
    print("\nTesting synchronized training augmentation...")

    augmented_dataset = FracAtlasMultiTaskDataset(
        split="train",
        augment=True,
    )

    positive_indices = [
        index
        for index, record in enumerate(augmented_dataset.records)
        if record["label"] == 1
    ][:8]

    for index in positive_indices:
        sample = augmented_dataset[index]

        if sample["mask"].sum().item() <= 0:
            raise RuntimeError(
                f"Augmentation erased fracture mask: "
                f"{sample['image_id']}"
            )

    print(
        "Augmented positive samples verified:",
        len(positive_indices),
    )

    # Test DataLoader batching.
    print("\nTesting DataLoader batching...")

    loader = DataLoader(
        train_dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )

    batch = next(iter(loader))

    print("Image batch:", tuple(batch["image"].shape))
    print("Label batch:", tuple(batch["label"].shape))
    print("Mask batch:", tuple(batch["mask"].shape))

    if batch["image"].shape != (2, 3, 384, 384):
        raise RuntimeError("Invalid image batch.")

    if batch["mask"].shape != (2, 1, 96, 96):
        raise RuntimeError("Invalid mask batch.")

    print("\n" + "=" * 76)
    print("DATASET SMOKE TEST COMPLETED")
    print("=" * 76)

    print("Train manifest alignment: PASS")
    print("Validation manifest alignment: PASS")
    print("Image preprocessing: PASS")
    print("Mask preprocessing: PASS")
    print("Positive/negative consistency: PASS")
    print("Synchronized augmentation: PASS")
    print("DataLoader batching: PASS")

    print("\nSource dataset modified: NO")
    print("Frozen splits modified: NO")
    print("Training performed: NO")
    print("Test data used: NO")


if __name__ == "__main__":
    main()
