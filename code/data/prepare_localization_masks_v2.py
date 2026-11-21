
from pathlib import Path

import sys

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from config.settings import DATASET_ROOT, resolve_dataset_path
import csv
import json
import hashlib
import shutil

from PIL import (
    Image,
    ImageOps,
    ImageDraw,
    ImageFont,
)

ROOT = Path(__file__).resolve().parents[2]

SOURCE = ROOT / "data" / "derived" / "localization_masks_v1"
OUTPUT = ROOT / "data" / "derived" / "localization_masks_v2"

IMAGE_ROOT = DATASET_ROOT

EXPECTED_IMAGES = 3316
EXPECTED_INSTANCES = 748


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def copy_verified_png(source, destination, expected_size=None):
    if not source.is_file():
        raise FileNotFoundError(source)

    with Image.open(source) as image:
        image.load()

        if image.format != "PNG":
            raise ValueError(
                f"Source mask is not PNG: {source}, format={image.format}"
            )

        if image.mode != "L":
            raise ValueError(
                f"Unexpected mask mode: {source}, mode={image.mode}"
            )

        if expected_size and image.size != expected_size:
            raise ValueError(
                f"Mask dimensions mismatch: {source}, "
                f"actual={image.size}, expected={expected_size}"
            )

    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)

    if sha256_file(source) != sha256_file(destination):
        raise ValueError(f"Copy hash mismatch: {destination}")

    return sha256_file(destination)


def select_examples(rows):
    ordered = sorted(
        rows,
        key=lambda r: (
            r["split"],
            r["image_id"].lower(),
        ),
    )

    selected = []
    used = set()

    def choose(name, predicate, preferred_split):
        candidates = [
            r for r in ordered
            if r["split"] == preferred_split
            and r["image_id"] not in used
            and predicate(r)
        ]

        if not candidates:
            candidates = [
                r for r in ordered
                if r["image_id"] not in used
                and predicate(r)
            ]

        if not candidates:
            raise ValueError(f"Could not select visual example: {name}")

        row = candidates[0]
        used.add(row["image_id"])

        selected.append((name, row))

    choose(
        "train_positive_single_instance",
        lambda r: int(r["label"]) == 1
        and int(r["instance_count"]) == 1,
        "train",
    )

    choose(
        "train_positive_multiple_instances",
        lambda r: int(r["label"]) == 1
        and int(r["instance_count"]) >= 2,
        "train",
    )

    choose(
        "train_positive_many_instances",
        lambda r: int(r["label"]) == 1
        and int(r["instance_count"]) >= 3,
        "train",
    )

    choose(
        "validation_positive",
        lambda r: int(r["label"]) == 1,
        "valid",
    )

    choose(
        "train_negative",
        lambda r: int(r["label"]) == 0,
        "train",
    )

    choose(
        "validation_negative",
        lambda r: int(r["label"]) == 0,
        "valid",
    )

    return selected


def make_overlay(original, mask):
    base = original.convert("RGBA")

    red = Image.new("RGBA", base.size, (255, 0, 0, 0))
    alpha = mask.point(lambda value: round(value * 0.38))
    red.putalpha(alpha)

    return Image.alpha_composite(base, red).convert("RGB")


def fit_image(image, size):
    return ImageOps.contain(
        image,
        size,
        method=Image.Resampling.LANCZOS,
    )


def create_visual_case(name, row, output_dir):
    source_path = resolve_dataset_path(row["source_image_path"])
    mask_path = OUTPUT / row["combined_mask_path"]

    with Image.open(source_path) as image:
        original = ImageOps.exif_transpose(image).convert("RGB")
        original.load()

    with Image.open(mask_path) as image:
        mask = image.convert("L")
        mask.load()

    if original.size != mask.size:
        raise ValueError(
            f"Overlay dimension mismatch: {row['image_id']}"
        )

    overlay = make_overlay(original, mask)

    # Save individual full-resolution overlay.
    overlay_path = output_dir / f"{name}.png"
    overlay.save(overlay_path, format="PNG")

    # Build a two-panel comparison.
    panel_width = 900
    panel_height = 620
    image_area_height = 570

    panel = Image.new(
        "RGB",
        (panel_width, panel_height),
        "black",
    )

    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default()

    draw.text(
        (20, 10),
        f"{name} | {row['image_id']} | "
        f"instances={row['instance_count']} | "
        f"split={row['split']}",
        fill="white",
        font=font,
    )

    left = fit_image(
        original,
        (440, image_area_height),
    )

    right = fit_image(
        overlay,
        (440, image_area_height),
    )

    left_x = (450 - left.width) // 2
    right_x = 450 + (450 - right.width) // 2

    panel.paste(left, (left_x, 45))
    panel.paste(right, (right_x, 45))

    draw.text((20, 30), "Original", fill="white", font=font)
    draw.text((470, 30), "Polygon overlay", fill="white", font=font)

    return panel


def main():
    print("=" * 72)
    print("LOCALIZATION MASK V2 NORMALIZATION AND VISUAL AUDIT")
    print("=" * 72)

    if not SOURCE.is_dir():
        raise FileNotFoundError(SOURCE)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists; refusing to overwrite:\n{OUTPUT}"
        )

    mask_fields, mask_rows = read_csv(
        SOURCE / "mask_manifest.csv"
    )

    instance_fields, instance_rows = read_csv(
        SOURCE / "instance_manifest.csv"
    )

    if len(mask_rows) != EXPECTED_IMAGES:
        raise ValueError("Unexpected mask manifest row count.")

    if len(instance_rows) != EXPECTED_INSTANCES:
        raise ValueError("Unexpected instance manifest row count.")

    print(f"Source combined masks: {len(mask_rows)}")
    print(f"Source instance masks: {len(instance_rows)}")

    # Prepare rows in memory before creating output.
    corrected_mask_rows = []

    OUTPUT.mkdir(parents=True, exist_ok=False)

    # --------------------------------------------------------
    # 1. Copy combined masks with proper PNG filenames
    # --------------------------------------------------------

    print("\nNormalizing combined mask filenames...")

    for index, row in enumerate(mask_rows, start=1):
        old_path = SOURCE / row["combined_mask_path"]

        width = int(row["oriented_width"])
        height = int(row["oriented_height"])

        new_filename = Path(row["image_id"]).stem + ".png"

        new_relative = (
            Path(row["split"])
            / "combined"
            / new_filename
        )

        new_path = OUTPUT / new_relative

        new_hash = copy_verified_png(
            old_path,
            new_path,
            expected_size=(width, height),
        )

        updated = dict(row)

        updated["combined_mask_path"] = (
            new_relative.as_posix()
        )

        updated["combined_mask_sha256"] = new_hash

        corrected_mask_rows.append(updated)

        if index % 500 == 0:
            print(f"Combined masks processed: {index}/3316")

    # --------------------------------------------------------
    # 2. Copy individual instance masks
    # --------------------------------------------------------

    print("\nCopying individual instance masks...")

    dimensions_by_id = {
        row["image_id"].lower(): (
            int(row["oriented_width"]),
            int(row["oriented_height"]),
        )
        for row in mask_rows
    }

    corrected_instance_rows = []

    for index, row in enumerate(instance_rows, start=1):
        old_path = SOURCE / row["mask_relative_path"]

        image_id = row["image_id"]
        expected_size = dimensions_by_id[image_id.lower()]

        relative = Path(row["mask_relative_path"])
        new_path = OUTPUT / relative

        new_hash = copy_verified_png(
            old_path,
            new_path,
            expected_size=expected_size,
        )

        updated = dict(row)
        updated["mask_relative_path"] = relative.as_posix()
        updated["mask_sha256"] = new_hash

        corrected_instance_rows.append(updated)

        if index % 100 == 0:
            print(f"Instance masks processed: {index}/748")

    # --------------------------------------------------------
    # 3. Save corrected manifests
    # --------------------------------------------------------

    write_csv(
        OUTPUT / "mask_manifest.csv",
        mask_fields,
        corrected_mask_rows,
    )

    write_csv(
        OUTPUT / "instance_manifest.csv",
        instance_fields,
        corrected_instance_rows,
    )

    # --------------------------------------------------------
    # 4. Generate visual review examples
    # --------------------------------------------------------

    print("\nSelecting deterministic visual examples...")

    review_dir = OUTPUT / "visual_review"
    review_dir.mkdir(parents=True, exist_ok=False)

    selected = select_examples(corrected_mask_rows)

    panels = []

    for name, row in selected:
        panel = create_visual_case(
            name,
            row,
            review_dir,
        )

        panels.append(panel)

        print(
            f"Prepared {name}: {row['image_id']} "
            f"({row['split']}, label={row['label']})"
        )

    # Two columns, three rows.
    columns = 2
    rows_count = (len(panels) + columns - 1) // columns

    tile_width, tile_height = panels[0].size

    sheet = Image.new(
        "RGB",
        (
            columns * tile_width,
            rows_count * tile_height,
        ),
        "black",
    )

    for index, panel in enumerate(panels):
        x = (index % columns) * tile_width
        y = (index // columns) * tile_height

        sheet.paste(panel, (x, y))

    contact_path = review_dir / "localization_overlay_contact_sheet.png"
    sheet.save(contact_path, format="PNG")

    # --------------------------------------------------------
    # 5. Verify output counts and formats
    # --------------------------------------------------------

    if len(corrected_mask_rows) != EXPECTED_IMAGES:
        raise ValueError("Final combined manifest count mismatch.")

    if len(corrected_instance_rows) != EXPECTED_INSTANCES:
        raise ValueError("Final instance manifest count mismatch.")

    for row in corrected_mask_rows:
        path = OUTPUT / row["combined_mask_path"]

        if path.suffix.lower() != ".png":
            raise ValueError(f"Combined mask extension error: {path}")

        with Image.open(path) as image:
            if image.format != "PNG" or image.mode != "L":
                raise ValueError(f"Invalid combined mask: {path}")

    for row in corrected_instance_rows:
        path = OUTPUT / row["mask_relative_path"]

        with Image.open(path) as image:
            if image.format != "PNG" or image.mode != "L":
                raise ValueError(f"Invalid instance mask: {path}")

    summary = {
        "stage": "31B",
        "status": "COMPLETED",
        "version": "localization_masks_v2",
        "combined_masks": len(corrected_mask_rows),
        "individual_instance_masks": len(corrected_instance_rows),
        "all_masks_png_format": True,
        "all_masks_grayscale": True,
        "combined_mask_dimensions_verified": True,
        "instance_mask_dimensions_verified": True,
        "copied_file_hashes_verified": True,
        "visual_review_examples": len(selected),
        "contact_sheet": str(
            contact_path.relative_to(OUTPUT)
        ).replace("\\", "/"),
        "source_v1_modified": False,
        "original_dataset_modified": False,
        "frozen_split_modified": False,
        "test_data_used": False,
        "training_performed": False,
    }

    with (OUTPUT / "normalization_summary.json").open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, indent=4)

    print("\n" + "=" * 72)
    print("LOCALIZATION MASK V2 PREPARATION COMPLETED")
    print("=" * 72)

    print("Combined masks:", len(corrected_mask_rows))
    print("Instance masks:", len(corrected_instance_rows))
    print("PNG format and grayscale verification: PASS")
    print("Mask dimensions verification: PASS")
    print("Copied-file hashes: PASS")
    print("Visual examples:", len(selected))

    print("\nContact sheet:")
    print(contact_path)

    print("\nOutput:")
    print(OUTPUT)

    print("\nSource V1 modified: NO")
    print("Original dataset modified: NO")
    print("Test data used: NO")
    print("Training performed: NO")


if __name__ == "__main__":
    main()
