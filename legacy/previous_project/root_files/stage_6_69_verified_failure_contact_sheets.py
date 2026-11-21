
from pathlib import Path
import json
import math

import pandas as pd
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent

METRICS_CSV = (
    ROOT / "audit_outputs" / "stage_6_66_failure_pattern_analysis"
    / "image_failure_metrics_by_threshold.csv"
)

ARTIFACT_DIR = (
    ROOT / "audit_outputs"
    / "stage_6_64_full_validation_prediction_geometry_audit"
)

OUTPUT_DIR = (
    ROOT / "audit_outputs"
    / "stage_6_69_verified_failure_contact_sheets"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLDS = {
    "0.01": "t001",
    "0.05": "t005",
    "0.50": "t050",
}

TILE_W = 420
TILE_H = 330
COLS = 3
MAX_CASES = 24


def normalize_threshold(value):
    return f"{float(value):.2f}"


def load_rgb(path):
    if not path.exists():
        return None

    with Image.open(path) as im:
        return im.convert("RGB")


def fit_image(image, max_width, max_height):
    image = image.copy()
    image.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (max_width, max_height), "white")
    x = (max_width - image.width) // 2
    y = (max_height - image.height) // 2
    canvas.paste(image, (x, y))
    return canvas


def create_tile(row, threshold):
    image_id = Path(str(row["filename"])).stem
    suffix = THRESHOLDS[threshold]

    overlay_path = ARTIFACT_DIR / f"{image_id}_overlay_{suffix}.png"
    prediction_path = ARTIFACT_DIR / f"{image_id}_prediction_{suffix}.png"
    panel_path = ARTIFACT_DIR / f"{image_id}_geometry_panel.png"

    visual = load_rgb(overlay_path)
    visual_type = "overlay"

    if visual is None:
        visual = load_rgb(panel_path)
        visual_type = "geometry panel"

    if visual is None:
        visual = load_rgb(prediction_path)
        visual_type = "prediction only"

    tile = Image.new("RGB", (TILE_W, TILE_H), "white")
    draw = ImageDraw.Draw(tile)

    dice = float(row["dice"])
    category = str(row["failure_type"])
    iou = float(row["iou"])
    gt_pixels = int(float(row["ground_truth_pixels"]))
    pred_pixels = int(float(row["predicted_pixels"]))

    draw.text((8, 5), f"{image_id} | threshold={threshold}", fill="black")
    draw.text((8, 23), f"Failure: {category}", fill="black")
    draw.text((8, 41), f"Dice={dice:.4f} | IoU={iou:.4f}", fill="black")
    draw.text(
        (8, 59),
        f"GT pixels={gt_pixels} | predicted pixels={pred_pixels}",
        fill="black",
    )

    if visual is None:
        draw.rectangle(
            (8, 85, TILE_W - 8, TILE_H - 8),
            outline="red",
            width=2,
        )
        draw.text((18, 100), "NO SAVED VISUAL ARTIFACT", fill="red")
        draw.text(
            (18, 125),
            f"Expected: {image_id}_overlay_{suffix}.png",
            fill="black",
        )
        visual_type = "missing"
    else:
        tile.paste(fit_image(visual, TILE_W - 16, 245), (8, 82))
        draw.text(
            (8, TILE_H - 18),
            f"Displayed: {visual_type}",
            fill="black",
        )

    audit_record = {
        "filename": str(row["filename"]),
        "image_id": image_id,
        "threshold": threshold,
        "failure_type": category,
        "dice": dice,
        "iou": iou,
        "ground_truth_pixels": gt_pixels,
        "predicted_pixels": pred_pixels,
        "overlay_exists": overlay_path.exists(),
        "prediction_exists": prediction_path.exists(),
        "geometry_panel_exists": panel_path.exists(),
        "visual_used": visual_type,
    }

    return tile, audit_record


def save_sheet(df, filename, threshold):
    if df.empty:
        print(f"Skipping empty group: {filename}")
        return {
            "file": filename,
            "cases": 0,
            "visuals_found": 0,
            "missing_visuals": 0,
        }

    df = df.head(MAX_CASES).copy()
    n_rows = math.ceil(len(df) / COLS)

    sheet = Image.new(
        "RGB",
        (COLS * TILE_W, n_rows * TILE_H),
        (225, 225, 225),
    )

    records = []

    for index, (_, row) in enumerate(df.iterrows()):
        tile, record = create_tile(row, threshold)
        x = (index % COLS) * TILE_W
        y = (index // COLS) * TILE_H
        sheet.paste(tile, (x, y))
        records.append(record)

    sheet.save(OUTPUT_DIR / filename)

    csv_name = Path(filename).stem + "_cases.csv"
    pd.DataFrame(records).to_csv(
        OUTPUT_DIR / csv_name,
        index=False,
    )

    visuals_found = sum(r["visual_used"] != "missing" for r in records)

    print(
        f"{filename}: cases={len(records)}, "
        f"visuals_found={visuals_found}, "
        f"missing_visuals={len(records) - visuals_found}"
    )

    return {
        "file": filename,
        "cases": len(records),
        "visuals_found": visuals_found,
        "missing_visuals": len(records) - visuals_found,
    }


def main():
    if not METRICS_CSV.exists():
        raise FileNotFoundError(METRICS_CSV)

    if not ARTIFACT_DIR.exists():
        raise FileNotFoundError(ARTIFACT_DIR)

    df = pd.read_csv(METRICS_CSV)

    required = [
        "filename",
        "threshold",
        "failure_type",
        "dice",
        "iou",
        "ground_truth_pixels",
        "predicted_pixels",
    ]

    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(
            f"Required columns missing: {missing}. "
            f"Found: {list(df.columns)}"
        )

    df["_threshold"] = df["threshold"].map(normalize_threshold)

    for col in [
        "dice",
        "iou",
        "ground_truth_pixels",
        "predicted_pixels",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    summary = {
        "source": str(METRICS_CSV),
        "artifact_directory": str(ARTIFACT_DIR),
        "input_rows": int(len(df)),
        "thresholds": {},
        "contact_sheets": [],
        "notes": [
            "This stage uses existing validation metrics and saved visuals.",
            "It does not train a model or access the test split.",
            "A missing visualization is not evidence that the source image is missing.",
        ],
    }

    for threshold, suffix in THRESHOLDS.items():
        group = df[df["_threshold"] == threshold].copy()

        print(f"\nThreshold {threshold}: {len(group)} metric rows")

        if group.empty:
            continue

        summary["thresholds"][threshold] = {
            "metric_rows": int(len(group)),
            "zero_dice_cases": int((group["dice"] <= 0).sum()),
            "empty_prediction_cases": int(
                (group["predicted_pixels"] == 0).sum()
            ),
            "nonempty_zero_overlap_cases": int(
                ((group["predicted_pixels"] > 0) & (group["dice"] <= 0)).sum()
            ),
            "failure_type_counts": {
                str(k): int(v)
                for k, v in group["failure_type"].value_counts().items()
            },
        }

        # First contact sheet: true zero-Dice cases only.
        zero_dice = group[group["dice"] <= 0].copy()
        zero_dice = zero_dice.sort_values(
            ["predicted_pixels", "ground_truth_pixels"],
            ascending=[True, False],
        )

        summary["contact_sheets"].append(
            save_sheet(
                zero_dice,
                f"zero_dice_{suffix}.png",
                threshold,
            )
        )

        # Second contact sheet: the lowest-Dice cases overall.
        worst = group.sort_values(
            ["dice", "iou"],
            ascending=[True, True],
        )

        summary["contact_sheets"].append(
            save_sheet(
                worst,
                f"worst_cases_{suffix}.png",
                threshold,
            )
        )

        # Third contact sheet: nonempty predictions with zero overlap.
        nonempty_zero = group[
            (group["predicted_pixels"] > 0) & (group["dice"] <= 0)
        ].copy()

        nonempty_zero = nonempty_zero.sort_values(
            "centroid_distance_pixels",
            ascending=False,
        ) if "centroid_distance_pixels" in nonempty_zero.columns else nonempty_zero

        summary["contact_sheets"].append(
            save_sheet(
                nonempty_zero,
                f"nonempty_zero_overlap_{suffix}.png",
                threshold,
            )
        )

        # Inventory every validation record, not just the displayed cases.
        inventory = []

        for _, row in group.iterrows():
            image_id = Path(str(row["filename"])).stem

            overlay = ARTIFACT_DIR / f"{image_id}_overlay_{suffix}.png"
            prediction = ARTIFACT_DIR / f"{image_id}_prediction_{suffix}.png"
            panel = ARTIFACT_DIR / f"{image_id}_geometry_panel.png"

            inventory.append({
                "filename": row["filename"],
                "threshold": threshold,
                "failure_type": row["failure_type"],
                "dice": row["dice"],
                "overlay_exists": overlay.exists(),
                "prediction_exists": prediction.exists(),
                "geometry_panel_exists": panel.exists(),
                "any_visual_exists": (
                    overlay.exists() or prediction.exists() or panel.exists()
                ),
            })

        pd.DataFrame(inventory).to_csv(
            OUTPUT_DIR / f"full_artifact_inventory_{suffix}.csv",
            index=False,
        )

        print(
            f"Zero Dice: {summary['thresholds'][threshold]['zero_dice_cases']}; "
            f"empty predictions: "
            f"{summary['thresholds'][threshold]['empty_prediction_cases']}; "
            f"nonempty zero overlap: "
            f"{summary['thresholds'][threshold]['nonempty_zero_overlap_cases']}"
        )

    summary_path = OUTPUT_DIR / "audit_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nStage 6.69 completed.")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
