
from pathlib import Path
import hashlib
import importlib.util
import json

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import torch
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large


ROOT = Path(__file__).resolve().parent

CHECKPOINT = (
    ROOT / "experiments" / "stage_6_33_controlled_segmentation_run2"
    / "best_validation_checkpoint.pt"
)
EXPECTED_CHECKPOINT_SHA256 = (
    "53b23495131e9945f9e6cefa1df47fdb105a9f16a8252d23c21ac6a614e6f3e2"
)

MANIFEST = (
    ROOT / "audit_outputs" / "stage_6_69_verified_failure_contact_sheets"
    / "full_artifact_inventory_t050.csv"
)
SOURCE_AUDIT = (
    ROOT / "audit_outputs" / "stage_6_71_missing_visual_source_audit"
    / "missing_visual_source_audit.csv"
)
HELPER_PATH = ROOT / "scripts" / "stage_6_10_train_negative_aware.py"

OUTPUT_DIR = (
    ROOT / "audit_outputs" / "stage_6_72_regenerated_missing_visuals"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SIZE = 256
THRESHOLD = 0.50
DEVICE = torch.device("cpu")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_helper():
    if not HELPER_PATH.is_file():
        raise FileNotFoundError(f"Dataset helper not found: {HELPER_PATH}")

    spec = importlib.util.spec_from_file_location(
        "stage610_helper_stage672", HELPER_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import helper: {HELPER_PATH}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def find_column(df, options):
    for col in df.columns:
        if str(col).strip().lower() in options:
            return col
    raise ValueError(
        f"Could not find any of {sorted(options)}. "
        f"Available columns: {list(df.columns)}"
    )


def make_model():
    checkpoint = torch.load(
        CHECKPOINT, map_location="cpu", weights_only=False
    )

    model = deeplabv3_mobilenet_v3_large(
        weights=None,
        weights_backbone=None,
        num_classes=21,
        aux_loss=True,
    )
    model.classifier[4] = torch.nn.Conv2d(
        model.classifier[4].in_channels, 1, kernel_size=1
    )
    model.aux_classifier[4] = torch.nn.Conv2d(
        model.aux_classifier[4].in_channels, 1, kernel_size=1
    )

    state = checkpoint.get(
        "model_state_dict", checkpoint.get("model", checkpoint)
    )
    if not isinstance(state, dict):
        raise TypeError("Checkpoint model weights are not a state dictionary.")

    # The audited checkpoint may omit auxiliary-head weights.
    state = {
        key: value
        for key, value in state.items()
        if not key.startswith("aux_classifier.")
    }
    missing, unexpected = model.load_state_dict(state, strict=False)

    unexpected_missing = [
        key for key in missing
        if not key.startswith("aux_classifier.")
    ]
    if unexpected_missing or unexpected:
        raise RuntimeError(
            "Checkpoint/model mismatch. "
            f"Missing={unexpected_missing[:10]}, "
            f"unexpected={unexpected[:10]}"
        )

    model.to(DEVICE)
    model.eval()
    return model, checkpoint


def load_image_tensor(image_path):
    """
    Use the established RGB resize and ImageNet normalization.
    Input is returned as a 1x3x256x256 tensor.
    """
    with Image.open(image_path) as im:
        rgb = im.convert("RGB").resize(
            (SIZE, SIZE), Image.Resampling.BILINEAR
        )
        array = np.asarray(rgb, dtype=np.float32) / 255.0

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    array = (array - mean) / std
    tensor = torch.from_numpy(array.transpose(2, 0, 1).copy()).unsqueeze(0)
    return tensor


def save_visuals(image_path, model, image_id):
    """
    Save the 256x256 binary prediction and an overlay on the original image.
    These are new Stage 6.72 artifacts; original Stage 6.64 files are untouched.
    """
    tensor = load_image_tensor(image_path)

    with torch.inference_mode():
        output = model(tensor)
        logits = output["out"]
        if logits.ndim != 4 or logits.shape[1] != 1:
            raise RuntimeError(
                f"Unexpected model output shape: {tuple(logits.shape)}"
            )
        probability = torch.sigmoid(logits[0, 0]).cpu().numpy()

    binary = probability >= THRESHOLD
    mask_pixels = int(binary.sum())

    pred_img = Image.fromarray(
        (binary.astype(np.uint8) * 255), mode="L"
    )
    pred_path = OUTPUT_DIR / f"{image_id}_prediction_t050.png"
    pred_img.save(pred_path)

    with Image.open(image_path) as im:
        original = im.convert("RGB")

    # Display prediction at original image dimensions for easy inspection.
    resized_mask = pred_img.resize(
        original.size, Image.Resampling.NEAREST
    )
    mask_array = np.asarray(resized_mask) > 0
    base = np.asarray(original).copy()

    # Red overlay, blended only where predicted mask is positive.
    overlay = base.copy()
    red = np.zeros_like(base)
    red[..., 0] = 255
    overlay[mask_array] = (
        0.55 * base[mask_array] + 0.45 * red[mask_array]
    ).astype(np.uint8)

    overlay_img = Image.fromarray(overlay, mode="RGB")
    draw = ImageDraw.Draw(overlay_img)
    draw.rectangle(
        (0, 0, min(original.width - 1, 310), 26),
        fill=(0, 0, 0),
    )
    draw.text(
        (6, 6),
        f"{image_id} | threshold={THRESHOLD:.2f} | "
        f"predicted pixels={mask_pixels}/65536",
        fill=(255, 255, 255),
    )

    overlay_path = OUTPUT_DIR / f"{image_id}_overlay_t050.png"
    overlay_img.save(overlay_path)

    return {
        "image_id": image_id,
        "filename": image_path.name,
        "source_path": str(image_path),
        "threshold": THRESHOLD,
        "input_size": SIZE,
        "predicted_pixels_256": mask_pixels,
        "maximum_probability": float(probability.max()),
        "mean_probability": float(probability.mean()),
        "prediction_path": str(pred_path),
        "overlay_path": str(overlay_path),
        "status": "success",
    }


def main():
    for path in (CHECKPOINT, MANIFEST, SOURCE_AUDIT, HELPER_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)

    actual_hash = sha256(CHECKPOINT)
    if actual_hash != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError(
            "Checkpoint hash does not match Stage 6.64. "
            f"Expected {EXPECTED_CHECKPOINT_SHA256}; got {actual_hash}. "
            "No inference performed."
        )

    inventory = pd.read_csv(MANIFEST)
    source_audit = pd.read_csv(SOURCE_AUDIT)

    id_col = find_column(
        source_audit, {"image_id", "imageid", "id"}
    )
    filename_col = find_column(
        source_audit, {"filename", "file_name", "image_name", "image"}
    )
    found_col = find_column(
        source_audit,
        {"source_image_found", "source_found", "image_found"},
    )
    path_col = find_column(
        source_audit, {"source_paths", "source_path", "path"}
    )

    missing = source_audit.copy()
    missing[found_col] = (
        missing[found_col].astype(str).str.strip().str.lower()
        .isin({"true", "1", "yes"})
    )
    missing = missing[missing[found_col]].copy()

    if len(missing) != 22:
        raise RuntimeError(
            f"Expected 22 source-confirmed missing visuals, got {len(missing)}. "
            "Review Stage 6.71 output before proceeding."
        )

    helper = load_helper()
    helper.ROOT = ROOT
    helper.SPLITS = ROOT / "data_splits_clean"
    helper.MANIFEST = (
        ROOT / "audit_outputs" / "stage_6_5_segmentation_manifest"
        / "segmentation_manifest.csv"
    )
    helper.COCO = (
        ROOT / "dataset" / "FracAtlas" / "Annotations" / "COCO JSON"
        / "COCO_fracture_masks.json"
    )
    helper.SIZE = SIZE

    polygons = helper.load_coco()
    valid_records, skipped = helper.read_split(
        ROOT / "data_splits_clean" / "valid.csv", polygons
    )
    if skipped:
        raise RuntimeError(
            f"Validation helper skipped {skipped} records; refusing to proceed."
        )

    # Use validation records and the original helper's path resolution.
    records_by_name = {}
    for record in valid_records:
        name = record["path"].name
        if name in records_by_name:
            raise RuntimeError(
                f"Duplicate validation record for {name}; refusing ambiguity."
            )
        records_by_name[name] = record

    model, checkpoint = make_model()
    checkpoint_epoch = checkpoint.get("epoch", 5)

    results = []
    errors = []

    print("Stage 6.72 — regenerate missing threshold-0.50 visuals")
    print(f"Checkpoint SHA256 verified: {actual_hash}")
    print(f"Images to regenerate: {len(missing)}")
    print(f"Output: {OUTPUT_DIR}")

    for index, row in enumerate(missing.to_dict("records"), start=1):
        image_id = str(row[id_col]).strip()
        filename = str(row[filename_col]).strip()

        try:
            if filename not in records_by_name:
                raise RuntimeError(
                    f"{filename} is not present in the validated validation split."
                )

            record = records_by_name[filename]
            source_path = Path(record["path"]).resolve()

            # Confirm the audit's source path agrees with the validation record.
            reported_paths = [
                Path(p.strip()).resolve()
                for p in str(row[path_col]).split("|")
                if p.strip()
            ]
            if reported_paths and source_path not in reported_paths:
                raise RuntimeError(
                    f"Source path disagreement for {filename}: "
                    f"validation={source_path}, audit={reported_paths}"
                )

            if source_path.stem != image_id:
                raise RuntimeError(
                    f"ID/filename mismatch: {image_id} vs {source_path.name}"
                )

            result = save_visuals(source_path, model, image_id)
            result["checkpoint_sha256"] = actual_hash
            result["checkpoint_epoch"] = checkpoint_epoch
            results.append(result)

            print(
                f"[{index:02d}/{len(missing)}] {filename}: "
                f"{result['predicted_pixels_256']} predicted pixels"
            )

        except Exception as exc:
            errors.append({
                "image_id": image_id,
                "filename": filename,
                "error": repr(exc),
            })
            print(f"[{index:02d}/{len(missing)}] ERROR {filename}: {exc}")

    results_df = pd.DataFrame(results)
    errors_df = pd.DataFrame(errors)

    results_df.to_csv(
        OUTPUT_DIR / "regenerated_visuals_manifest.csv", index=False
    )
    errors_df.to_csv(
        OUTPUT_DIR / "regeneration_errors.csv", index=False
    )

    summary = {
        "stage": "6.72",
        "purpose": "Regenerate missing validation prediction and overlay visuals",
        "checkpoint_path": str(CHECKPOINT),
        "checkpoint_sha256": actual_hash,
        "checkpoint_epoch": checkpoint_epoch,
        "input_size": SIZE,
        "threshold": THRESHOLD,
        "requested_images": int(len(missing)),
        "success_count": int(len(results)),
        "error_count": int(len(errors)),
        "training_performed": False,
        "checkpoint_modified": False,
        "test_split_accessed": False,
        "threshold_selection_performed": False,
        "prediction_translation_performed": False,
        "output_directory": str(OUTPUT_DIR),
        "note": (
            "Prediction and overlay images were regenerated at threshold 0.50. "
            "They are new Stage 6.72 artifacts, not replacements for the "
            "original Stage 6.64 audit outputs."
        ),
    }

    (OUTPUT_DIR / "audit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\nSTAGE 6.72 SUMMARY")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
