
from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent

METRICS_CSV = (
    ROOT
    / "audit_outputs"
    / "stage_6_66_failure_pattern_analysis"
    / "image_failure_metrics_by_threshold.csv"
)

ARTIFACT_DIR = (
    ROOT
    / "audit_outputs"
    / "stage_6_64_full_validation_prediction_geometry_audit"
)

OUTPUT_DIR = (
    ROOT
    / "audit_outputs"
    / "stage_6_68_corrected_failure_contact_sheets"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLDS = {
    "0.01": "t001",
    "0.05": "t005",
    "0.50": "t050",
}

TILE_W = 420
TILE_H = 330
IMAGE_H = 265
COLS = 3
MAX_CASES = 24


def normalize_threshold(value):
    """Normalize numeric/string threshold representations."""
    try:
        number = float(str(value).strip())
        return f"{number:.2f}"
    except (TypeError, ValueError):
        return str(value).strip()


def find_column(df, candidates, required=True):
    """Find a CSV column without assuming capitalization."""
    lookup = {str(c).strip().lower(): c for c in df.columns}

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    if required:
        raise ValueError(
            f"Could not find any of these columns: {candidates}\n"
            f"Available columns: {list(df.columns)}"
        )

    return None


def find_image_id(row, image_col):
    value = str(row[image_col]).strip()
    return Path(value).stem


def load_rgb(path):
    if path.exists():
        with Image.open(path) as im:
            return im.convert("RGB")
    return None


def fit_image(image, max_w, max_h):
    image = image.copy()
    image.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (max_w, max_h), "white")
    x = (max_w - image.width) // 2
    y = (max_h - image.height) // 2
    canvas.paste(image, (x, y))
    return canvas


def make_tile(row, threshold, image_col, category_col, dice_col):
    image_id = find_image_id(row, image_col)
    suffix = THRESHOLDS[threshold]

    overlay_path = ARTIFACT_DIR / f"{image_id}_overlay_{suffix}.png"
    prediction_path = ARTIFACT_DIR / f"{image_id}_prediction_{suffix}.png"
    panel_path = ARTIFACT_DIR / f"{image_id}_geometry_panel.png"

    # Prefer the overlay because it may contain both the image and mask.
    visual = load_rgb(overlay_path)

    if visual is None:
        visual = load_rgb(panel_path)

    if visual is None:
        visual = load_rgb(prediction_path)

    tile = Image.new("RGB", (TILE_W, TILE_H), "white")
    draw = ImageDraw.Draw(tile)

    category = str(row[category_col]) if category_col else "selected case"
    dice_value = row[dice_col] if dice_col else "not available"

    try:
        dice_text = f"{float(dice_value):.4f}"
    except (TypeError, ValueError):
        dice_text = str(dice_value)

    title = f"{image_id} | threshold={threshold}"
    draw.text((8, 6), title, fill="black")
    draw.text((8, 25), f"Failure group: {category}", fill="black")
    draw.text((8, 44), f"Dice: {dice_text}", fill="black")

    if visual is None:
        draw.rectangle(
            (8, 68, TILE_W - 8, TILE_H - 8),
            outline="red",
            width=2,
        )
        draw.text(
            (18, 90),
            "NO MATCHING IMAGE ARTIFACT FOUND",
            fill="red",
        )
        draw.text(
            (18, 120),
            f"Expected: {overlay_path.name}",
            fill="black",
        )
    else:
        fitted = fit_image(visual, TILE_W - 16, IMAGE_H)
        tile.paste(fitted, (8, 68))

        if overlay_path.exists():
            artifact_status = f"Overlay: {overlay_path.name}"
        elif panel_path.exists():
            artifact_status = f"Panel: {panel_path.name}"
        else:
            artifact_status = f"Prediction: {prediction_path.name}"

        draw.text((8, TILE_H - 20), artifact_status[:65], fill="black")

    return tile, {
        "image_id": image_id,
        "threshold": threshold,
        "category": category,
        "dice": dice_text,
        "overlay_exists": overlay_path.exists(),
        "prediction_exists": prediction_path.exists(),
        "geometry_panel_exists": panel_path.exists(),
        "visual_found": visual is not None,
    }


def save_contact_sheet(df, filename, threshold, image_col, category_col, dice_col):
    selected = df.head(MAX_CASES).copy()

    if selected.empty:
        print(f"WARNING: no rows selected for {filename}")
        return {
            "file": filename,
            "selected_rows": 0,
            "tiles_with_visuals": 0,
            "missing_visuals": 0,
        }

    rows = math.ceil(len(selected) / COLS)
    sheet = Image.new(
        "RGB",
        (COLS * TILE_W, rows * TILE_H),
        (225, 225, 225),
    )

    records = []
    for index, (_, row) in enumerate(selected.iterrows()):
        tile, record = make_tile(
            row, threshold, image_col, category_col, dice_col
        )
        x = (index % COLS) * TILE_W
        y = (index // COLS) * TILE_H
        sheet.paste(tile, (x, y))
        records.append(record)

    output_path = OUTPUT_DIR / filename
    sheet.save(output_path)

    record_path = OUTPUT_DIR / f"{Path(filename).stem}_cases.csv"
    pd.DataFrame(records).to_csv(record_path, index=False)

    visuals_found = sum(item["visual_found"] for item in records)

    print(
        f"{filename}: selected={len(records)}, "
        f"visuals_found={visuals_found}, "
        f"missing_visuals={len(records) - visuals_found}"
    )

    return {
        "file": filename,
        "selected_rows": len(records),
        "tiles_with_visuals": visuals_found,
        "missing_visuals": len(records) - visuals_found,
    }


def main():
    if not METRICS_CSV.exists():
        raise FileNotFoundError(f"Metrics CSV not found: {METRICS_CSV}")

    if not ARTIFACT_DIR.exists():
        raise FileNotFoundError(f"Artifact directory not found: {ARTIFACT_DIR}")

    df = pd.read_csv(METRICS_CSV)

    if df.empty:
        raise ValueError(f"Metrics CSV is empty: {METRICS_CSV}")

    threshold_col = find_column(df, ["threshold"])
    image_col = find_column(
        df, ["image_id", "image", "filename", "file_name", "image_name"]
    )

    # Stage 6.66 may use different column names across case categories.
    category_col = find_column(
        df,
        ["failure_category", "failure_type", "failure_group", "category", "pattern"],
        required=False,
    )
    dice_col = find_column(
        df, ["dice", "dice_score", "mean_dice"], required=False
    )

    df["_threshold_normalized"] = df[threshold_col].map(normalize_threshold)

    summary = {
        "source_csv": str(METRICS_CSV),
        "artifact_directory": str(ARTIFACT_DIR),
        "rows_read": int(len(df)),
        "threshold_counts": {
            str(key): int(value)
            for key, value in df["_threshold_normalized"].value_counts().items()
        },
        "contact_sheets": [],
    }

    print("Normalized threshold counts:")
    print(df["_threshold_normalized"].value_counts().sort_index().to_string())
    print()

    for threshold in ["0.01", "0.05", "0.50"]:
        threshold_df = df[
            df["_threshold_normalized"] == threshold
        ].copy()

        print(f"\nProcessing threshold {threshold}: {len(threshold_df)} rows")

        if threshold_df.empty:
            print("ERROR: threshold has no rows after normalization.")
            continue

        # Recreate broad per-threshold views from available metrics.
        # Do not assume string formatting of thresholds or column names.
        threshold_df["_image_id"] = threshold_df[image_col].map(
            lambda value: Path(str(value).strip()).stem
        )

        suffix = THRESHOLDS[threshold]

        # Audit every row's matching artifacts, including t050.
        artifact_records = []
        for _, row in threshold_df.iterrows():
            image_id = row["_image_id"]
            artifact_records.append({
                "image_id": image_id,
                "threshold": threshold,
                "overlay_exists": (
                    ARTIFACT_DIR / f"{image_id}_overlay_{suffix}.png"
                ).exists(),
                "prediction_exists": (
                    ARTIFACT_DIR / f"{image_id}_prediction_{suffix}.png"
                ).exists(),
                "geometry_panel_exists": (
                    ARTIFACT_DIR / f"{image_id}_geometry_panel.png"
                ).exists(),
            })

        pd.DataFrame(artifact_records).to_csv(
            OUTPUT_DIR / f"artifact_inventory_t{suffix[1:]}.csv",
            index=False,
        )

        # Use an explicit Dice ranking if available; otherwise retain CSV order.
        if dice_col:
            threshold_df["_dice_numeric"] = pd.to_numeric(
                threshold_df[dice_col], errors="coerce"
            )
            threshold_df = threshold_df.sort_values(
                "_dice_numeric", ascending=True, na_position="last"
            )

        summary["contact_sheets"].append(
            save_contact_sheet(
                threshold_df,
                f"all_cases_{suffix}.png",
                threshold,
                image_col,
                category_col,
                dice_col,
            )
        )

        # Explicit zero-overlap group when Dice exists.
        if dice_col:
            dice_numeric = pd.to_numeric(threshold_df[dice_col], errors="coerce")
            zero_overlap = threshold_df[dice_numeric.fillna(-1) <= 0].copy()

            summary["contact_sheets"].append(
                save_contact_sheet(
                    zero_overlap,
                    f"zero_dice_{suffix}.png",
                    threshold,
                    image_col,
                    category_col,
                    dice_col,
                )
            )

    summary_path = OUTPUT_DIR / "audit_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nStage 6.68 completed.")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
