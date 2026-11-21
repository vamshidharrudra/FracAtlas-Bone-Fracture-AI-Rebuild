
from pathlib import Path
import json
import shutil

import pandas as pd


ROOT = Path(__file__).resolve().parent

INVENTORY_CSV = (
    ROOT
    / "audit_outputs"
    / "stage_6_69_verified_failure_contact_sheets"
    / "full_artifact_inventory_t050.csv"
)

AUDIT_ROOT = ROOT / "audit_outputs"

OUTPUT_DIR = (
    AUDIT_ROOT / "stage_6_70_recovered_existing_visuals"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RECOVERED_DIR = OUTPUT_DIR / "recovered"
RECOVERED_DIR.mkdir(parents=True, exist_ok=True)


def image_id_from_filename(filename):
    return Path(str(filename)).stem


def main():
    if not INVENTORY_CSV.exists():
        raise FileNotFoundError(INVENTORY_CSV)

    inventory = pd.read_csv(INVENTORY_CSV)

    required = {"filename", "failure_type", "dice"}
    missing = required - set(inventory.columns)
    if missing:
        raise ValueError(
            f"Missing inventory columns: {sorted(missing)}"
        )

    # Index existing files by their leading image ID.
    files_by_id = {}

    for path in AUDIT_ROOT.rglob("*"):
        if not path.is_file():
            continue

        # Don't re-index files created by this recovery run.
        if OUTPUT_DIR in path.parents:
            continue

        name = path.name

        if not name.startswith("IMG"):
            continue

        image_id = name.split("_")[0].split(".")[0]

        files_by_id.setdefault(image_id, []).append(path)

    records = []

    for _, row in inventory.iterrows():
        image_id = image_id_from_filename(row["filename"])
        candidates = files_by_id.get(image_id, [])

        # Keep all matching files in the manifest, but copy only
        # image-like artifacts useful for manual inspection.
        for source in sorted(candidates):
            suffix = source.suffix.lower()

            record = {
                "image_id": image_id,
                "filename": row["filename"],
                "threshold": "0.50",
                "failure_type": row["failure_type"],
                "dice": row["dice"],
                "source_path": str(source),
                "artifact_name": source.name,
                "extension": suffix,
                "is_visual_candidate": suffix in {
                    ".png", ".jpg", ".jpeg", ".webp"
                },
                "copied": False,
                "recovered_path": "",
            }

            if record["is_visual_candidate"]:
                destination_name = (
                    f"{image_id}__{source.parent.name}__{source.name}"
                )
                destination = RECOVERED_DIR / destination_name

                if not destination.exists():
                    shutil.copy2(source, destination)

                record["copied"] = True
                record["recovered_path"] = str(destination)

            records.append(record)

    manifest = pd.DataFrame(records)
    manifest_path = OUTPUT_DIR / "recovered_artifact_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    # Summarize which validation images have any existing visual
    # candidates and which have none.
    if not manifest.empty:
        visual_manifest = manifest[
            manifest["is_visual_candidate"]
        ]

        available_ids = set(visual_manifest["image_id"].astype(str))

        image_summary = inventory.copy()
        image_summary["image_id"] = image_summary["filename"].map(
            image_id_from_filename
        )
        image_summary["any_visual_found_anywhere"] = (
            image_summary["image_id"].isin(available_ids)
        )

        image_summary.to_csv(
            OUTPUT_DIR / "per_image_recovery_summary.csv",
            index=False,
        )

        no_visuals = image_summary[
            ~image_summary["any_visual_found_anywhere"]
        ]

        counts = {
            "inventory_rows": int(len(inventory)),
            "images_with_existing_visuals": int(
                image_summary["any_visual_found_anywhere"].sum()
            ),
            "images_without_any_found_visuals": int(len(no_visuals)),
            "matching_artifact_files": int(len(manifest)),
            "copied_visual_files": int(manifest["copied"].sum()),
        }
    else:
        counts = {
            "inventory_rows": int(len(inventory)),
            "images_with_existing_visuals": 0,
            "images_without_any_found_visuals": int(len(inventory)),
            "matching_artifact_files": 0,
            "copied_visual_files": 0,
        }

    summary = {
        "audit": "Stage 6.70 - recover existing visuals",
        "source_inventory": str(INVENTORY_CSV),
        "output_directory": str(OUTPUT_DIR),
        "counts": counts,
        "important_note": (
            "Recovered images are existing artifacts. They may have been "
            "generated at a different threshold or for a different audit. "
            "Do not treat generic overlays as threshold-0.50 predictions "
            "unless their provenance confirms that threshold."
        ),
    }

    (OUTPUT_DIR / "audit_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))
    print(f"\nManifest: {manifest_path}")
    print(f"Recovered visuals: {RECOVERED_DIR}")


if __name__ == "__main__":
    main()
