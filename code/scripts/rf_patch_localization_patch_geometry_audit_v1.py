from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]

TRAIN = ROOT / "data/manifests/split_v1_train.csv"
MASK_ROOT = ROOT / "data/derived/localization_masks_v2"
MASK_MANIFEST = MASK_ROOT / "mask_manifest.csv"

EXPECTED_IMAGES = 2730
EXPECTED_POSITIVES = 478
SIZE = 192
PATCH_SIZES = [9, 15, 21, 31]


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def letterbox_mask(mask):
    h, w = mask.shape
    scale = min(SIZE / w, SIZE / h)

    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))

    resized = Image.fromarray(
        (mask > 0).astype(np.uint8) * 255
    ).resize(
        (nw, nh),
        Image.Resampling.NEAREST
    )

    canvas = np.zeros((SIZE, SIZE), dtype=np.uint8)

    x0 = (SIZE - nw) // 2
    y0 = (SIZE - nh) // 2

    canvas[y0:y0 + nh, x0:x0 + nw] = np.asarray(resized)

    return canvas > 0


def stats(values):
    values = np.asarray(values, dtype=np.float64)

    if not len(values):
        return {}

    return {
        "count": int(len(values)),
        "p10": float(np.percentile(values, 10)),
        "p25": float(np.percentile(values, 25)),
        "median": float(np.median(values)),
        "p75": float(np.percentile(values, 75)),
        "p90": float(np.percentile(values, 90)),
        "mean": float(values.mean()),
    }


def main():
    for path in [TRAIN, MASK_MANIFEST]:
        if not path.is_file():
            raise FileNotFoundError(path)

    train_rows = read_csv(TRAIN)
    mask_rows = read_csv(MASK_MANIFEST)

    if len(train_rows) != EXPECTED_IMAGES:
        raise ValueError("Unexpected training image count.")

    train = {r["image_id"].lower(): r for r in train_rows}

    masks = {
        r["image_id"].lower(): r
        for r in mask_rows
        if r["split"].lower() == "train"
    }

    if len(masks) != EXPECTED_IMAGES or set(train) != set(masks):
        raise ValueError("Training/mask ID mismatch.")

    provenance_columns = [
        c for c in mask_rows[0]
        if any(x in c.lower() for x in [
            "source", "annotation", "format", "coco", "vgg", "voc"
        ])
    ]

    print("Mask manifest provenance columns:", provenance_columns)

    if provenance_columns:
        for column in provenance_columns:
            examples = sorted({
                r.get(column, "")
                for r in mask_rows
                if r.get(column, "")
            })
            print(f"  {column}: {examples[:8]}")

    output = ROOT / "results/audits" / (
        "rf_patch_localization_patch_geometry_audit_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    if output.exists():
        raise FileExistsError(output)

    output.mkdir(parents=True)

    component_rows = []
    image_rows = []
    all_occupancies = {p: [] for p in PATCH_SIZES}
    component_areas = []
    component_widths = []
    component_heights = []

    print("\nAuditing training masks at 192x192...")

    positive_images = 0

    for number, image_id in enumerate(sorted(train), start=1):
        row = train[image_id]
        mask_row = masks[image_id]

        label = int(row["label"])
        path = (MASK_ROOT / mask_row["combined_mask_path"]).resolve()

        if not path.is_relative_to(MASK_ROOT.resolve()):
            raise ValueError(f"Mask path escape: {image_id}")

        if sha256(path).lower() != mask_row["combined_mask_sha256"].lower():
            raise ValueError(f"Mask checksum mismatch: {image_id}")

        with Image.open(path) as im:
            original_mask = np.asarray(im.convert("L"))

        binary = letterbox_mask(original_mask)

        if label == 0 and binary.any():
            raise ValueError(f"Negative mask has foreground: {image_id}")

        if label == 1 and not binary.any():
            raise ValueError(f"Positive mask is empty: {image_id}")

        if label == 1:
            positive_images += 1

        foreground = int(binary.sum())

        component_labels, count = ndimage.label(binary)

        image_component_areas = []

        for component_id in range(1, count + 1):
            component = component_labels == component_id
            ys, xs = np.where(component)

            area = int(component.sum())
            width = int(xs.max() - xs.min() + 1)
            height = int(ys.max() - ys.min() + 1)

            image_component_areas.append(area)
            component_areas.append(area)
            component_widths.append(width)
            component_heights.append(height)

            component_rows.append({
                "image_id": row["image_id"],
                "component_id": component_id,
                "area_pixels_192": area,
                "bbox_width_192": width,
                "bbox_height_192": height,
                "equivalent_diameter_192": float(
                    np.sqrt(4 * area / np.pi)
                ),
            })

        image_result = {
            "image_id": row["image_id"],
            "label": label,
            "foreground_pixels_192": foreground,
            "foreground_fraction_192": foreground / (SIZE * SIZE),
            "component_count": int(count),
            "largest_component_area_192": max(
                image_component_areas, default=0
            ),
        }

        if label == 1:
            for patch_size in PATCH_SIZES:
                local_fraction = ndimage.uniform_filter(
                    binary.astype(np.float32),
                    size=patch_size,
                    mode="constant",
                    cval=0.0,
                )

                values = local_fraction[binary]

                all_occupancies[patch_size].append(values)

                image_result[f"patch_{patch_size}_median_mask_fraction"] = (
                    float(np.median(values))
                )

                image_result[f"patch_{patch_size}_p25_mask_fraction"] = (
                    float(np.percentile(values, 25))
                )

        image_rows.append(image_result)

        if number % 500 == 0:
            print(f"  Processed {number}/{EXPECTED_IMAGES}")

    if positive_images != EXPECTED_POSITIVES:
        raise ValueError(
            f"Expected {EXPECTED_POSITIVES} positive images, "
            f"found {positive_images}"
        )

    patch_results = []

    for patch_size in PATCH_SIZES:
        values = np.concatenate(all_occupancies[patch_size])

        result = {
            "patch_size": patch_size,
            **stats(values),
        }

        for threshold in [0.01, 0.02, 0.05, 0.10]:
            result[f"positive_centers_with_mask_fraction_ge_{threshold}"] = (
                float(np.mean(values >= threshold))
            )

        patch_results.append(result)

    with (output / "component_geometry.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(component_rows[0].keys()))
        writer.writeheader()
        writer.writerows(component_rows)

    with (output / "image_patch_context.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        fieldnames = sorted({key for row in image_rows for key in row})
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(image_rows)

    with (output / "patch_size_comparison.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(patch_results[0].keys()))
        writer.writeheader()
        writer.writerows(patch_results)

    summary = {
        "status": "COMPLETED",
        "split": "train_only",
        "image_count": len(image_rows),
        "positive_image_count": positive_images,
        "negative_image_count": len(image_rows) - positive_images,
        "working_image_size": SIZE,
        "candidate_patch_sizes": PATCH_SIZES,
        "connected_components": len(component_rows),
        "component_area_pixels_192": stats(component_areas),
        "component_width_pixels_192": stats(component_widths),
        "component_height_pixels_192": stats(component_heights),
        "patch_context": patch_results,
        "validation_data_accessed": False,
        "test_data_accessed": False,
        "model_trained": False,
        "model_modified": False,
        "masks_modified": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\nPATCH SIZE COMPARISON")

    for result in patch_results:
        print(
            f'{result["patch_size"]:>2}x{result["patch_size"]}: '
            f'median occupancy={result["median"]:.4%}, '
            f'p25={result["p25"]:.4%}, '
            f'p75={result["p75"]:.4%}, '
            f'>=5%={result["positive_centers_with_mask_fraction_ge_0.05"]:.2%}'
        )

    print("\nCOMPONENT GEOMETRY")
    print("Components:", len(component_rows))
    print("Area:", summary["component_area_pixels_192"])
    print("Width:", summary["component_width_pixels_192"])
    print("Height:", summary["component_height_pixels_192"])

    print("\nPATCH GEOMETRY AUDIT: COMPLETED")
    print("Validation accessed: NO")
    print("Test accessed: NO")
    print("Existing model modified: NO")
    print("Output:", output)


if __name__ == "__main__":
    main()
