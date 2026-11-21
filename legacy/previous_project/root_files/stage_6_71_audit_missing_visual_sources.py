
from pathlib import Path
import json

import pandas as pd


ROOT = Path(__file__).resolve().parent

RECOVERY_DIR = (
    ROOT / "audit_outputs" / "stage_6_70_recovered_existing_visuals"
)

INVENTORY_CSV = (
    RECOVERY_DIR / "per_image_recovery_summary.csv"
)

OUTPUT_DIR = (
    ROOT / "audit_outputs" / "stage_6_71_missing_visual_source_audit"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def find_source_image(image_id):
    """
    Search the project data folders for an exact image basename.
    Exclude audit outputs to avoid confusing visualizations with inputs.
    """
    roots = [
        ROOT / "dataset",
        ROOT / "FracAtlas",
    ]

    matches = []

    for search_root in roots:
        if not search_root.exists():
            continue

        for path in search_root.rglob("*"):
            if not path.is_file():
                continue

            if path.suffix.lower() not in {
                ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
            }:
                continue

            if path.stem.lower() == image_id.lower():
                matches.append(path)

    return matches


def main():
    if not INVENTORY_CSV.exists():
        raise FileNotFoundError(INVENTORY_CSV)

    df = pd.read_csv(INVENTORY_CSV)

    required = {
        "filename",
        "image_id",
        "any_visual_found_anywhere",
    }

    missing_columns = required - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    missing_visuals = df[
        ~df["any_visual_found_anywhere"].astype(bool)
    ].copy()

    records = []

    for _, row in missing_visuals.iterrows():
        image_id = str(row["image_id"])
        source_matches = find_source_image(image_id)

        records.append({
            "image_id": image_id,
            "filename": row["filename"],
            "source_image_found": len(source_matches) > 0,
            "source_match_count": len(source_matches),
            "source_paths": " | ".join(
                str(path) for path in source_matches
            ),
            "status": (
                "source image found; visualization artifact missing"
                if source_matches
                else "source image not found in searched dataset folders"
            ),
        })

    result = pd.DataFrame(records)
    result.to_csv(
        OUTPUT_DIR / "missing_visual_source_audit.csv",
        index=False,
    )

    summary = {
        "stage": "6.71",
        "missing_visual_images_checked": len(records),
        "source_image_found": (
            int(result["source_image_found"].sum())
            if not result.empty else 0
        ),
        "source_image_not_found": (
            int((~result["source_image_found"]).sum())
            if not result.empty else 0
        ),
        "note": (
            "A missing source image means it was not found in the searched "
            "dataset folders. It does not prove that it is absent everywhere "
            "in the project."
        ),
        "output_csv": str(
            OUTPUT_DIR / "missing_visual_source_audit.csv"
        ),
    }

    (OUTPUT_DIR / "audit_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))
    print("\nMissing visual source audit:")
    if result.empty:
        print("No missing visual artifacts to inspect.")
    else:
        print(result.to_string(index=False))


if __name__ == "__main__":
    main()
