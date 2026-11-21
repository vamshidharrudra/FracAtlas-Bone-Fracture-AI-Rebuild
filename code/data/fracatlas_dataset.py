
from __future__ import annotations

import csv
from pathlib import Path
import sys

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from config.settings import resolve_dataset_path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


IMAGE_SIZE = 224

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class FracAtlasDataset(Dataset):
    """
    FracAtlas binary fracture classification dataset.

    Expected CSV fields:
        image_id
        image_id_normalized
        label
        source_image_path
        sha256
        split

    Returns:
        image: float32 tensor [3, 224, 224]
        label: float32 scalar
        image_id: normalized image identifier
    """

    def __init__(
        self,
        csv_path: str | Path,
        image_size: int = IMAGE_SIZE,
        augment: bool = False,
        expected_split: str | None = None,
    ) -> None:

        self.csv_path = Path(csv_path)
        self.image_size = image_size
        self.augment = augment

        if not self.csv_path.is_file():
            raise FileNotFoundError(
                f"Dataset CSV not found: {self.csv_path}"
            )

        with self.csv_path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as handle:

            reader = csv.DictReader(handle)

            self.columns = reader.fieldnames or []

            required = {
                "image_id",
                "image_id_normalized",
                "label",
                "source_image_path",
                "sha256",
                "split",
            }

            missing = required - set(self.columns)

            if missing:
                raise ValueError(
                    f"Dataset CSV missing columns: {sorted(missing)}"
                )

            self.records = list(reader)

        if not self.records:
            raise ValueError(
                f"Dataset CSV contains no records: {self.csv_path}"
            )

        seen_ids = set()

        for index, row in enumerate(self.records):

            image_id = str(
                row["image_id_normalized"]
            ).strip().casefold()

            if not image_id:
                raise ValueError(
                    f"Blank image ID at CSV row {index + 2}"
                )

            if image_id in seen_ids:
                raise ValueError(
                    f"Duplicate image ID: {image_id}"
                )

            seen_ids.add(image_id)

            label = str(row["label"]).strip()

            if label not in {"0", "1"}:
                raise ValueError(
                    f"Invalid binary label for {image_id}: {label}"
                )

            if expected_split is not None:

                actual_split = str(
                    row["split"]
                ).strip()

                if actual_split != expected_split:
                    raise ValueError(
                        f"Split mismatch for {image_id}: "
                        f"expected={expected_split}, "
                        f"actual={actual_split}"
                    )

            image_path = resolve_dataset_path(row["source_image_path"])


            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Image is missing: {image_path}"
                )

            if row.get("decode_status") != "PASS":
                raise ValueError(
                    f"Image does not have strict decode PASS: {image_id}"
                )

            if str(row.get("physical_matches")) != "1":
                raise ValueError(
                    f"Image does not have exactly one physical match: "
                    f"{image_id}"
                )

            if int(row.get("integrity_exception_count") or 0) != 0:
                raise ValueError(
                    f"Image has an integrity exception: {image_id}"
                )

            if len(str(row.get("sha256", "")).strip()) != 64:
                raise ValueError(
                    f"Invalid SHA-256 field for {image_id}"
                )

    def __len__(self) -> int:
        return len(self.records)

    def _resize_and_pad(
        self,
        image: Image.Image,
    ) -> Image.Image:
        """
        Preserve the original aspect ratio.

        Resize the longest dimension to 224 and pad the shorter
        dimension to create a 224 x 224 RGB image.
        """

        width, height = image.size

        if width <= 0 or height <= 0:
            raise ValueError(
                f"Invalid image dimensions: {image.size}"
            )

        scale = self.image_size / max(width, height)

        new_width = max(
            1,
            round(width * scale),
        )

        new_height = max(
            1,
            round(height * scale),
        )

        image = image.resize(
            (new_width, new_height),
            Image.Resampling.LANCZOS,
        )

        canvas = Image.new(
            "RGB",
            (self.image_size, self.image_size),
            (0, 0, 0),
        )

        x_offset = (
            self.image_size - new_width
        ) // 2

        y_offset = (
            self.image_size - new_height
        ) // 2

        canvas.paste(
            image,
            (x_offset, y_offset),
        )

        return canvas

    def _augment_image(
        self,
        image: Image.Image,
    ) -> Image.Image:
        """
        Mild training-only augmentation.

        No horizontal or vertical flipping is used.
        """

        angle = float(
            torch.empty(1).uniform_(-5.0, 5.0).item()
        )

        scale = float(
            torch.empty(1).uniform_(0.95, 1.05).item()
        )

        max_translation = int(
            self.image_size * 0.03
        )

        translate_x = int(
            torch.randint(
                -max_translation,
                max_translation + 1,
                (1,),
            ).item()
        )

        translate_y = int(
            torch.randint(
                -max_translation,
                max_translation + 1,
                (1,),
            ).item()
        )

        image = TF.affine(
            image,
            angle=angle,
            translate=(translate_x, translate_y),
            scale=scale,
            shear=[0.0, 0.0],
            interpolation=InterpolationMode.BILINEAR,
            fill=0,
        )

        return image

    def __getitem__(
        self,
        index: int,
    ) -> dict[str, Any]:

        row = self.records[index]

        image_id = str(
            row["image_id_normalized"]
        ).strip().casefold()

        image_path = resolve_dataset_path(row["source_image_path"])

        label = float(row["label"])

        try:
            with Image.open(image_path) as source:

                image = source.convert("RGB")
                image.load()

        except Exception as exc:
            raise RuntimeError(
                f"Failed to load image {image_id}: {exc}"
            ) from exc

        image = self._resize_and_pad(image)

        if self.augment:
            image = self._augment_image(image)

        image_tensor = TF.to_tensor(image)

        image_tensor = TF.normalize(
            image_tensor,
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        )

        return {
            "image": image_tensor,
            "label": torch.tensor(
                label,
                dtype=torch.float32,
            ),
            "image_id": image_id,
        }
