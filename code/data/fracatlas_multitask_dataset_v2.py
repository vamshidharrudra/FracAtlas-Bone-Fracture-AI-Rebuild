
from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

import numpy as np
import torch

from PIL import Image, ImageOps

from torch.utils.data import Dataset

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

MASK_ROOT = (
    ROOT / "data" / "derived" / "localization_masks_v2"
)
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

MAX_AUGMENTATION_ATTEMPTS = 8


# ============================================================
# CSV AND PATH HELPERS
# ============================================================

def image_key(value: str) -> str:
    return Path(
        str(value).replace("\\", "/")
    ).name.lower()


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        reader = csv.DictReader(file)
        return list(reader)


# ============================================================
# IMAGE AND MASK PREPROCESSING
# ============================================================

def letterbox_pair(
    image: Image.Image,
    mask: Image.Image,
    target_size: int,
):
    """
    Apply identical aspect-preserving resize and centered padding.

    Image interpolation: bilinear.
    Mask interpolation: nearest-neighbor.
    Padding: black for both.
    """

    if image.size != mask.size:
        raise ValueError(
            f"Image/mask dimension mismatch: "
            f"{image.size} vs {mask.size}"
        )

    width, height = image.size

    if width <= 0 or height <= 0:
        raise ValueError("Invalid source image dimensions.")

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
    Apply the same random geometric transformation to
    the X-ray and its mask.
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
    """
    Convert a 384x384 binary mask to a 96x96 target.

    Nearest-neighbor interpolation preserves binary values.
    """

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

    return (
        (tensor > 0)
        .float()
        .unsqueeze(0)
    )


def image_to_tensor(image: Image.Image) -> torch.Tensor:
    tensor = TF.to_tensor(image)

    return TF.normalize(
        tensor,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
    )


# ============================================================
# DATASET
# ============================================================

class FracAtlasMultiTaskDataset(Dataset):
    """
    FracAtlas classification and localization dataset.

    Image:
        [3, 384, 384]

    Classification label:
        scalar float tensor

    Localization mask:
        [1, 96, 96]

    Augmentation:
        Training only.
        Synchronized image/mask geometry.
        Positive masks must remain nonempty after
        the actual 96x96 target conversion.
        Failed transformations are rejected.
        Original aligned pair is used as fallback.
    """

    def __init__(
        self,
        split: str,
        augment: bool = False,
    ):
        if split not in ("train", "valid"):
            raise ValueError(
                "Only train and valid splits are supported."
            )

        if augment and split != "train":
            raise ValueError(
                "Augmentation is allowed only for training."
            )

        self.split = split
        self.augment = augment

        # Counters are used to audit augmentation behavior.
        # DataLoader must use num_workers=0 for accurate counts.
        self.augmentation_attempts = 0
        self.augmentation_rejections = 0
        self.augmentation_fallbacks = 0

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
                    f"Duplicate image ID in {split}: {key}"
                )

            seen_ids.add(key)

            if key not in mask_lookup:
                raise ValueError(
                    f"Missing mask manifest entry: {key}"
                )

            mask_row = mask_lookup[key]

            label = int(row["label"])

            if label not in (0, 1):
                raise ValueError(
                    f"Invalid classification label: {key}"
                )

            if int(mask_row["label"]) != label:
                raise ValueError(
                    f"Image/mask label mismatch: {key}"
                )

            if mask_row["split"].strip().lower() != split:
                raise ValueError(
                    f"Image/mask split mismatch: {key}"
                )

            if row["sha256"].lower() != (
                mask_row["source_sha256"].lower()
            ):
                raise ValueError(
                    f"Source hash provenance mismatch: {key}"
                )

            if row["sha256_validation"] != "VERIFIED":
                raise ValueError(
                    f"Source hash not verified in split: {key}"
                )

            if row["source_path_validation"] != "VERIFIED":
                raise ValueError(
                    f"Source path not verified in split: {key}"
                )

            if row["decode_status"] != "PASS":
                raise ValueError(
                    f"Source image decode status failed: {key}"
                )

            if int(row["physical_matches"]) != 1:
                raise ValueError(
                    f"Physical image match failed: {key}"
                )

            if int(row["integrity_exception_count"]) != 0:
                raise ValueError(
                    f"Integrity exception found: {key}"
                )

            image_path = resolve_dataset_path(row["source_image_path"])

            mask_path = (
                MASK_ROOT / mask_row["combined_mask_path"]
            )

            if not image_path.is_file():
                raise FileNotFoundError(image_path)

            if not mask_path.is_file():
                raise FileNotFoundError(mask_path)

            foreground_pixels = int(
                mask_row["foreground_pixels"]
            )

            if label == 1 and foreground_pixels <= 0:
                raise ValueError(
                    f"Positive image has empty mask: {key}"
                )

            if label == 0 and foreground_pixels != 0:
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

    def _load_aligned_pair(self, record):
        with Image.open(record["image_path"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.load()

        with Image.open(record["mask_path"]) as source:
            mask = source.convert("L")
            mask.load()

        if image.size != mask.size:
            raise ValueError(
                f"Original image/mask dimensions differ for "
                f"{record['image_id']}: "
                f"{image.size} vs {mask.size}"
            )

        return image, mask

    def _augment_positive_pair(
        self,
        image: Image.Image,
        mask: Image.Image,
    ):
        """
        Retry a positive transformation until its target
        remains nonempty at 96x96.

        After eight rejected attempts, return the original
        aligned pair without augmentation.
        """

        original_image = image.copy()
        original_mask = mask.copy()

        original_target = mask_to_tensor(original_mask)

        if int(original_target.sum().item()) <= 0:
            raise RuntimeError(
                "Positive mask is empty before augmentation."
            )

        for _ in range(MAX_AUGMENTATION_ATTEMPTS):
            self.augmentation_attempts += 1

            candidate_image, candidate_mask = (
                synchronized_affine(
                    original_image.copy(),
                    original_mask.copy(),
                )
            )

            candidate_target = mask_to_tensor(
                candidate_mask
            )

            candidate_foreground = int(
                candidate_target.sum().item()
            )

            if candidate_foreground > 0:
                return candidate_image, candidate_mask

            self.augmentation_rejections += 1

        # Safe fallback: preserve the original aligned pair.
        self.augmentation_fallbacks += 1

        return original_image, original_mask

    def _augment_negative_pair(
        self,
        image: Image.Image,
        mask: Image.Image,
    ):
        self.augmentation_attempts += 1

        candidate_image, candidate_mask = synchronized_affine(
            image,
            mask,
        )

        candidate_target = mask_to_tensor(candidate_mask)

        if int(candidate_target.sum().item()) != 0:
            self.augmentation_rejections += 1

            # An empty mask should remain empty with fill=0.
            # Reject unexpected behavior and use original pair.
            self.augmentation_fallbacks += 1

            return image, mask

        return candidate_image, candidate_mask

    def __getitem__(self, index: int):
        record = self.records[index]

        image, mask = self._load_aligned_pair(record)

        image, mask = letterbox_pair(
            image,
            mask,
            IMAGE_SIZE,
        )

        label = record["label"]

        # Validate native aligned mask before augmentation.
        pre_augmented_target = mask_to_tensor(mask)

        pre_augmented_foreground = int(
            pre_augmented_target.sum().item()
        )

        if label == 1 and pre_augmented_foreground == 0:
            raise RuntimeError(
                f"Positive mask vanished before augmentation: "
                f"{record['image_id']}"
            )

        if label == 0 and pre_augmented_foreground != 0:
            raise RuntimeError(
                f"Negative image has nonempty mask before augmentation: "
                f"{record['image_id']}"
            )

        if self.augment:
            if label == 1:
                image, mask = self._augment_positive_pair(
                    image,
                    mask,
                )
            else:
                image, mask = self._augment_negative_pair(
                    image,
                    mask,
                )

        image_tensor = image_to_tensor(image)
        mask_tensor = mask_to_tensor(mask)

        label_tensor = torch.tensor(
            float(label),
            dtype=torch.float32,
        )

        foreground = int(mask_tensor.sum().item())

        if label == 1 and foreground == 0:
            raise RuntimeError(
                f"Positive mask vanished during preprocessing: "
                f"{record['image_id']}"
            )

        if label == 0 and foreground != 0:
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
# DATASET SMOKE TEST
# ============================================================

def main():
    print("=" * 76)
    print("FRACATLAS MULTI-TASK DATASET V2 SMOKE TEST")
    print("=" * 76)

    torch.set_num_threads(8)

    random.seed(42)
    np.random.seed(42)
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

    # Find representative records.
    indices = {}

    for index, record in enumerate(train_dataset.records):
        if record["label"] == 1 and "train_positive" not in indices:
            indices["train_positive"] = index

        if record["label"] == 0 and "train_negative" not in indices:
            indices["train_negative"] = index

    for index, record in enumerate(valid_dataset.records):
        if record["label"] == 1 and "valid_positive" not in indices:
            indices["valid_positive"] = index

        if record["label"] == 0 and "valid_negative" not in indices:
            indices["valid_negative"] = index

    samples = [
        (
            "train_positive",
            train_dataset[indices["train_positive"]],
        ),
        (
            "train_negative",
            train_dataset[indices["train_negative"]],
        ),
        (
            "valid_positive",
            valid_dataset[indices["valid_positive"]],
        ),
        (
            "valid_negative",
            valid_dataset[indices["valid_negative"]],
        ),
    ]

    print("\nSample verification:")

    for name, sample in samples:
        print(f"\n{name}: {sample['image_id']}")
        print("Image:", tuple(sample["image"].shape))
        print("Label:", float(sample["label"]))
        print("Mask:", tuple(sample["mask"].shape))
        print("Foreground:", int(sample["mask"].sum()))

        if sample["image"].shape != (3, 384, 384):
            raise RuntimeError("Incorrect image tensor shape.")

        if sample["mask"].shape != (1, 96, 96):
            raise RuntimeError("Incorrect mask tensor shape.")

    # Targeted reproduction of the earlier failure.
    print("\nTesting IMG0002386.jpg...")

    target_id = "IMG0002386.jpg"

    target_indices = [
        index
        for index, record in enumerate(train_dataset.records)
        if record["image_id"].lower() == target_id.lower()
    ]

    if len(target_indices) != 1:
        raise RuntimeError(
            f"Expected one {target_id} record; "
            f"found {len(target_indices)}"
        )

    target_sample = train_dataset[target_indices[0]]

    if int(target_sample["mask"].sum().item()) <= 0:
        raise RuntimeError("Original target mask is unexpectedly empty.")

    print(
        "Original target foreground pixels:",
        int(target_sample["mask"].sum()),
    )

    # Training augmentation dataset.
    print("\nTesting augmented training samples...")

    augmented_dataset = FracAtlasMultiTaskDataset(
        split="train",
        augment=True,
    )

    # Test the formerly failing image repeatedly.
    target_augmented_indices = [
        index
        for index, record in enumerate(augmented_dataset.records)
        if record["image_id"].lower() == target_id.lower()
    ]

    target_index = target_augmented_indices[0]

    for trial in range(100):
        random.seed(10000 + trial)

        sample = augmented_dataset[target_index]

        if int(sample["mask"].sum().item()) <= 0:
            raise RuntimeError(
                f"Target mask vanished in augmentation trial {trial}"
            )

    print("IMG0002386 repeated trials: 100/100 passed")

    # Test eight additional positive images.
    positive_indices = [
        index
        for index, record in enumerate(augmented_dataset.records)
        if record["label"] == 1
        and record["image_id"].lower() != target_id.lower()
    ][:8]

    for index in positive_indices:
        sample = augmented_dataset[index]

        if int(sample["mask"].sum().item()) <= 0:
            raise RuntimeError(
                f"Augmented positive mask vanished: {sample['image_id']}"
            )

    print("Additional augmented positive samples: 8/8 passed")

    print("\nAugmentation statistics:")
    print("Attempts:", augmented_dataset.augmentation_attempts)
    print("Rejected:", augmented_dataset.augmentation_rejections)
    print("Fallbacks:", augmented_dataset.augmentation_fallbacks)

    print("\n" + "=" * 76)
    print("DATASET V2 SMOKE TEST PASSED")
    print("=" * 76)

    print("Train manifest alignment: PASS")
    print("Validation manifest alignment: PASS")
    print("EXIF image preprocessing: PASS")
    print("Mask preprocessing: PASS")
    print("Positive/negative consistency: PASS")
    print("Mask-safe augmentation: PASS")
    print("Problem image test: PASS")

    print("\nOriginal dataset modified: NO")
    print("Frozen split modified: NO")
    print("Training performed: NO")
    print("Test data used: NO")


if __name__ == "__main__":
    main()
