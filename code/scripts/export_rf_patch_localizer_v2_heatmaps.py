from pathlib import Path
from datetime import datetime
import csv
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "scripts"))

import train_rf_patch_localizer_v2_multiscale as v2

RUN = ROOT / "results/experiments/rf_patch_localizer_v2_multiscale_20261113_204506_421274"
MAPS = RUN / "full_validation_20261113_205125_999790" / "validation_probability_maps.npz"

VALID = ROOT / "data/manifests/split_v1_valid.csv"
MASK_ROOT = ROOT / "data/derived/localization_masks_v2"
MASK_MANIFEST = MASK_ROOT / "mask_manifest.csv"

def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    valid_rows = read_csv(VALID)
    mask_rows = read_csv(MASK_MANIFEST)

    valid = {r["image_id"].lower(): r for r in valid_rows}
    masks = {
        r["image_id"].lower(): r
        for r in mask_rows
        if r["split"].lower() == "valid"
    }

    with np.load(MAPS, allow_pickle=False) as archive:
        image_ids = archive["image_ids"].astype(str)
        probabilities = archive["probability_maps"]

    if probabilities.shape != (586, 192, 192):
        raise ValueError(f"Unexpected maps shape: {probabilities.shape}")

    if set(x.lower() for x in image_ids) != set(valid):
        raise ValueError("Probability maps do not match validation IDs.")

    if set(valid) != set(masks):
        raise ValueError("Validation image/mask mismatch.")

    output = RUN / (
        "visualizations_full_validation_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    output.mkdir(parents=True)

    positive_dir = output / "fracture_positive"
    negative_dir = output / "no_fracture"
    positive_dir.mkdir()
    negative_dir.mkdir()

    results = []

    print("=" * 65)
    print("EXPORTING V2 RANDOM FOREST HEATMAPS")
    print("586 VALIDATION IMAGES")
    print("=" * 65)

    lookup = {
        image_id.lower(): i
        for i, image_id in enumerate(image_ids)
    }

    for number, image_id in enumerate(sorted(valid), start=1):
        row = valid[image_id]
        mask_row = masks[image_id]
        label = int(row["label"])

        gray, mask, content = v2.load_image_and_mask(mask_row)

        probability = probabilities[lookup[image_id]].astype(np.float32)

        if not np.isfinite(probability).all():
            raise ValueError(f"Invalid heatmap: {image_id}")

        scores = probability[content]
        ys, xs = np.where(content)

        k = max(1, int(np.ceil(0.01 * len(scores))))
        chosen = np.argpartition(scores, -k)[-k:]

        top_map = np.zeros_like(content, dtype=bool)
        top_map[ys[chosen], xs[chosen]] = True

        tp = int(np.sum(top_map & mask))
        top_precision = tp / k
        top_recall = tp / int(mask.sum()) if mask.any() else None

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        axes[0, 0].imshow(gray, cmap="gray")
        axes[0, 0].set_title("Original X-ray")

        heat = axes[0, 1].imshow(
            np.ma.masked_where(~content, probability),
            cmap="magma",
            vmin=0,
            vmax=1,
        )
        axes[0, 1].set_title("RF patch probability")
        fig.colorbar(heat, ax=axes[0, 1], fraction=0.046)

        axes[1, 0].imshow(gray, cmap="gray")
        axes[1, 0].imshow(
            np.ma.masked_where(~content, probability),
            cmap="magma",
            vmin=0,
            vmax=1,
            alpha=0.48,
        )

        if mask.any():
            axes[1, 0].contour(
                mask.astype(np.uint8),
                levels=[0.5],
                colors=["lime"],
                linewidths=0.9,
            )

        axes[1, 0].set_title("Probability overlay + annotation")

        axes[1, 1].imshow(gray, cmap="gray")

        axes[1, 1].imshow(
            np.ma.masked_where(~top_map, top_map),
            cmap="autumn",
            alpha=0.75,
            vmin=0,
            vmax=1,
        )

        if mask.any():
            axes[1, 1].contour(
                mask.astype(np.uint8),
                levels=[0.5],
                colors=["lime"],
                linewidths=0.9,
            )

        axes[1, 1].set_title("Top 1% RF regions + annotation")

        for ax in axes.flat:
            ax.axis("off")

        fig.suptitle(
            f"Random Forest V2 | {row['image_id']} | "
            f"{'FRACTURE' if label else 'NO FRACTURE'}"
        )

        fig.tight_layout()

        folder = positive_dir if label == 1 else negative_dir
        figure_path = folder / f"{Path(image_id).stem}_RF_heatmap.png"

        fig.savefig(
            figure_path,
            dpi=130,
            bbox_inches="tight",
        )
        plt.close(fig)

        results.append({
            "image_id": row["image_id"],
            "label": label,
            "maximum_probability": float(scores.max()),
            "mean_probability": float(scores.mean()),
            "mean_probability_inside_mask": (
                float(probability[mask].mean()) if mask.any() else None
            ),
            "mean_probability_outside_mask": float(
                probability[content & ~mask].mean()
            ),
            "top_1_percent_precision": top_precision,
            "top_1_percent_recall": top_recall,
            "figure_path": str(figure_path),
        })

        if number % 50 == 0:
            print(f"Exported {number}/586 heatmaps")

    with (output / "heatmap_manifest.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    summary = {
        "status": "COMPLETED",
        "model": "rf_patch_localizer_v2_multiscale",
        "total_validation_images": len(results),
        "positive_heatmaps": sum(r["label"] == 1 for r in results),
        "negative_heatmaps": sum(r["label"] == 0 for r in results),
        "visualization_type": "Random Forest patch probability heatmap",
        "ground_truth_overlay": True,
        "top_1_percent_region_overlay": True,
        "model_retrained": False,
        "test_data_accessed": False,
        "created_utc": datetime.now().isoformat(),
        "output": str(output),
    }

    (output / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("ALL VALIDATION HEATMAPS EXPORTED")
    print("Positive images:", summary["positive_heatmaps"])
    print("Negative images:", summary["negative_heatmaps"])
    print("Total:", summary["total_validation_images"])
    print("Model retrained: NO")
    print("Test accessed: NO")
    print("Output:", output)
    print("=" * 65)


if __name__ == "__main__":
    main()
