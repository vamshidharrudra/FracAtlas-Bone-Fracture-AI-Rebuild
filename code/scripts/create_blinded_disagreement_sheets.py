from pathlib import Path
from datetime import datetime
import csv
import hashlib
import json

from PIL import Image, ImageOps, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]

MANIFEST = ROOT / "data" / "manifests" / "split_v1_valid.csv"

AUDIT_DIR = (
    ROOT / "results" / "experiments"
    / "random_forest_hog_lbp_glcm_v1"
    / "head_to_head_validation_comparison_20261113_073916"
    / "disagreement_audit_20261113_074420"
)

AUDIT_CSV = AUDIT_DIR / "all_586_case_comparison.csv"

OUT_DIR = AUDIT_DIR / (
    "blinded_visual_review_" + datetime.now().strftime("%Y%m%d_%H%M%S")
)

SAMPLES_PER_GROUP = 8
EXPECTED_GROUP_COUNTS = {
    "A": 115,
    "B": 8,
    "C": 12,
    "D": 9,
}

GROUPS = [
    {
        "code": "A",
        "description": "Non-fractured: GradNorm negative, RF positive",
        "truth": 0,
        "gradnorm": 0,
        "rf": 1,
        "sort_field": "rf_probability",
    },
    {
        "code": "B",
        "description": "Non-fractured: GradNorm positive, RF negative",
        "truth": 0,
        "gradnorm": 1,
        "rf": 0,
        "sort_field": "gradnorm_probability",
    },
    {
        "code": "C",
        "description": "Fractured: GradNorm negative, RF positive",
        "truth": 1,
        "gradnorm": 0,
        "rf": 1,
        "sort_field": "gradnorm_probability",
    },
    {
        "code": "D",
        "description": "Fractured: GradNorm positive, RF negative",
        "truth": 1,
        "gradnorm": 1,
        "rf": 0,
        "sort_field": "rf_probability",
    },
]


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def normalized_id(value):
    return str(value).replace("\\", "/").strip().lower()


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def evenly_spaced_sample(rows, count, score_field):
    ordered = sorted(
        rows,
        key=lambda row: (
            float(row[score_field]),
            row["image_id"],
        ),
    )

    if len(ordered) <= count:
        return ordered

    indexes = [
        round(i * (len(ordered) - 1) / (count - 1))
        for i in range(count)
    ]

    return [ordered[index] for index in indexes]


def load_font(size):
    candidates = [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/calibri.ttf"),
    ]

    for font_path in candidates:
        if font_path.is_file():
            try:
                return ImageFont.truetype(str(font_path), size=size)
            except OSError:
                pass

    return ImageFont.load_default()


def create_contact_sheet(group_code, cases, manifest_by_id):
    columns = 2
    rows = 4

    tile_width = 560
    tile_height = 560

    sheet = Image.new(
        "RGB",
        (columns * tile_width, rows * tile_height),
        "white",
    )

    title_font = load_font(23)
    label_font = load_font(19)

    for position, case in enumerate(cases):
        image_id = case["image_id"]
        manifest_row = manifest_by_id[normalized_id(image_id)]
        source_path = Path(manifest_row["source_image_path"])

        with Image.open(source_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.load()

        # Preview only: preserve original intensity and aspect ratio.
        # The source file is never modified.
        preview = ImageOps.contain(
            image,
            (500, 430),
            method=Image.Resampling.LANCZOS,
        )

        tile = Image.new("RGB", (tile_width, tile_height), "white")
        draw = ImageDraw.Draw(tile)

        draw.text(
            (22, 14),
            f"Case {group_code}{position + 1:02d}",
            fill="black",
            font=title_font,
        )

        draw.text(
            (22, 54),
            image_id,
            fill="black",
            font=label_font,
        )

        x = (tile_width - preview.width) // 2
        y = 110 + (430 - preview.height) // 2

        tile.paste(preview, (x, y))

        draw.rectangle(
            (x, y, x + preview.width - 1, y + preview.height - 1),
            outline="gray",
            width=2,
        )

        column = position % columns
        row = position // columns

        sheet.paste(
            tile,
            (column * tile_width, row * tile_height),
        )

    output_path = OUT_DIR / f"review_sheet_{group_code}.png"

    sheet.save(
        output_path,
        format="PNG",
        optimize=True,
    )

    return output_path


def main():
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUT_DIR}")

    manifest_rows = read_csv(MANIFEST)
    audit_rows = read_csv(AUDIT_CSV)

    if len(manifest_rows) != 586:
        raise ValueError("Expected 586 validation manifest rows.")

    if len(audit_rows) != 586:
        raise ValueError("Expected 586 case-audit rows.")

    manifest_by_id = {}

    for row in manifest_rows:
        key = normalized_id(row["image_id"])

        if key in manifest_by_id:
            raise ValueError(f"Duplicate manifest ID: {key}")

        manifest_by_id[key] = row

    audit_by_id = {}

    for row in audit_rows:
        key = normalized_id(row["image_id"])

        if key in audit_by_id:
            raise ValueError(f"Duplicate audit ID: {key}")

        if key not in manifest_by_id:
            raise ValueError(f"Audit image missing from manifest: {key}")

        manifest_row = manifest_by_id[key]

        if int(row["true_label"]) != int(manifest_row["label"]):
            raise ValueError(f"Label mismatch for {key}")

        audit_by_id[key] = row

    if set(audit_by_id) != set(manifest_by_id):
        raise ValueError("Manifest and audit image sets differ.")

    # Verify the exact disagreement group sizes before sampling.
    grouped = {}

    for group in GROUPS:
        matching = [
            row for row in audit_rows
            if (
                int(row["true_label"]) == group["truth"]
                and int(row["gradnorm_prediction"]) == group["gradnorm"]
                and int(row["rf_prediction"]) == group["rf"]
            )
        ]

        expected = EXPECTED_GROUP_COUNTS[group["code"]]

        if len(matching) != expected:
            raise ValueError(
                f"Group {group['code']}: expected {expected}, "
                f"found {len(matching)}."
            )

        grouped[group["code"]] = matching

    if sum(len(values) for values in grouped.values()) != 144:
        raise ValueError("The four disagreement groups do not total 144.")

    OUT_DIR.mkdir(parents=True)

    selected_cases = []
    group_summary = []

    for group in GROUPS:
        code = group["code"]

        selected = evenly_spaced_sample(
            grouped[code],
            SAMPLES_PER_GROUP,
            group["sort_field"],
        )

        if len(selected) != SAMPLES_PER_GROUP:
            raise ValueError(
                f"Could not select {SAMPLES_PER_GROUP} cases in group {code}."
            )

        group_summary.append({
            "group_code": code,
            "description": group["description"],
            "available_cases": len(grouped[code]),
            "selected_cases": len(selected),
            "sampling": (
                "All cases" if len(grouped[code]) <= SAMPLES_PER_GROUP
                else f"Evenly spaced by {group['sort_field']}"
            ),
        })

        print(f"\nPreparing group {code}: {group['description']}")

        for index, case in enumerate(selected, start=1):
            image_id = case["image_id"]
            manifest_row = manifest_by_id[normalized_id(image_id)]

            # Enforce all manifest governance checks before reading image.
            if manifest_row["source_path_validation"] != "VERIFIED":
                raise ValueError(f"Source path not verified: {image_id}")

            if manifest_row["sha256_validation"] != "VERIFIED":
                raise ValueError(f"SHA-256 not verified: {image_id}")

            if manifest_row["decode_status"] != "PASS":
                raise ValueError(f"Image decode not PASS: {image_id}")

            if int(manifest_row["physical_matches"]) != 1:
                raise ValueError(f"Physical match count not one: {image_id}")

            if int(manifest_row["integrity_exception_count"]) != 0:
                raise ValueError(f"Integrity exception found: {image_id}")

            source_path = Path(manifest_row["source_image_path"])

            if not source_path.is_file():
                raise FileNotFoundError(source_path)

            actual_hash = sha256_file(source_path)
            expected_hash = manifest_row["sha256"].lower()

            if actual_hash.lower() != expected_hash:
                raise ValueError(
                    f"Source image hash mismatch: {image_id}"
                )

            # Decode now to catch corrupt or unsupported images.
            with Image.open(source_path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.load()

            case_key = f"{code}{index:02d}"

            selected_cases.append({
                "case_key": case_key,
                "group_code": code,
                "group_description": group["description"],
                "image_id": image_id,
                "true_label": int(case["true_label"]),
                "gradnorm_probability": float(
                    case["gradnorm_probability"]
                ),
                "gradnorm_prediction": int(
                    case["gradnorm_prediction"]
                ),
                "gradnorm_correct": str(
                    case["gradnorm_correct"]
                ),
                "rf_probability": float(case["rf_probability"]),
                "rf_prediction": int(
                    case["rf_prediction"]
                ),
                "rf_correct": str(case["rf_correct"]),
                "which_model_was_correct": case[
                    "which_model_was_correct"
                ],
                "source_image_path": str(source_path),
                "source_sha256_verified": actual_hash,
            })

        create_contact_sheet(code, selected, manifest_by_id)

    if len(selected_cases) != 32:
        raise ValueError(
            f"Expected 32 selected cases; found {len(selected_cases)}."
        )

    # Blinded index: does not expose true labels or model predictions.
    blinded_rows = [
        {
            "case_key": row["case_key"],
            "image_id": row["image_id"],
            "visual_review_notes": "",
            "image_quality_notes": "",
        }
        for row in selected_cases
    ]

    with (OUT_DIR / "blinded_review_index.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(blinded_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(blinded_rows)

    # Separate key: holds labels and predictions.
    key_fields = [
        "case_key",
        "group_code",
        "group_description",
        "image_id",
        "true_label",
        "gradnorm_probability",
        "gradnorm_prediction",
        "gradnorm_correct",
        "rf_probability",
        "rf_prediction",
        "rf_correct",
        "which_model_was_correct",
        "source_image_path",
        "source_sha256_verified",
    ]

    with (OUT_DIR / "review_key.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=key_fields)
        writer.writeheader()
        writer.writerows(selected_cases)

    (OUT_DIR / "review_group_key.json").write_text(
        json.dumps(group_summary, indent=2),
        encoding="utf-8",
    )

    instructions = """FRACATLAS BLINDED VISUAL REVIEW

This review contains 32 validation images, eight per disagreement group.

Open review_sheet_A.png through review_sheet_D.png.

The contact sheets show case IDs only. The blinded_review_index.csv
contains the case ID and blank note fields.

The separate review_key.csv contains ground-truth labels and predictions.
Keep that key separate during an independent visual review where practical.

Review only what is visibly supported by the radiograph:
- Is the radiograph interpretable?
- Is the relevant anatomy visible?
- Is there an apparent fracture or abnormality?
- Are there image-quality limitations?
- Does the image need expert adjudication?

Do not assume model predictions are clinical ground truth.
Do not change source images, dataset labels, manifests, or checkpoints.

All selected source image SHA-256 values were verified against the
validation manifest before preview generation.
The contact sheets are visual previews, not model input tensors.
"""

    (OUT_DIR / "README_visual_review.txt").write_text(
        instructions,
        encoding="utf-8",
    )

    summary = {
        "analysis": "blinded_gradnorm_rf_visual_review_sample",
        "scope": "validation_only",
        "selected_cases": len(selected_cases),
        "groups": group_summary,
        "sample_selection": (
            "Eight per disagreement group. All cases selected for groups "
            "with eight or fewer. Larger groups sampled evenly across "
            "the relevant model-probability range."
        ),
        "source_images_sha256_verified": True,
        "source_images_modified": False,
        "manifests_modified": False,
        "labels_modified": False,
        "models_modified": False,
        "test_manifest_opened": False,
        "test_images_loaded": False,
    }

    (OUT_DIR / "visual_review_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 68)
    print("BLINDED VISUAL REVIEW SAMPLE CREATED")
    print("=" * 68)

    for item in group_summary:
        print(
            f"Group {item['group_code']}: "
            f"{item['selected_cases']}/{item['available_cases']} selected"
        )

    print("\nTotal selected:", len(selected_cases))
    print("Source image hashes verified: YES")
    print("Original images modified: NO")
    print("Labels/manifests modified: NO")
    print("Models modified: NO")
    print("Test data used: NO")
    print("\nOutput directory:", OUT_DIR)
    print("\nContact sheets:")
    for code in ("A", "B", "C", "D"):
        print(OUT_DIR / f"review_sheet_{code}.png")

    print("=" * 68)


if __name__ == "__main__":
    main()
