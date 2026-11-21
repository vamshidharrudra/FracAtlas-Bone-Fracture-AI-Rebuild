from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from PIL import Image, ImageOps, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from models.multitask_architecture_v1 import MobileNetV3SmallMultiTask384


GRAD_DIR = (
    ROOT / "results" / "experiments"
    / "fracture_evidence_study_gradnorm_windowed_v1_retry1"
    / "windowed_gradnorm_seed_42"
)

CHECKPOINT = GRAD_DIR / "best_checkpoint.pt"
GRAD_SUMMARY = GRAD_DIR / "run_summary.json"

MANIFEST = ROOT / "data" / "manifests" / "split_v1_valid.csv"

REVIEW_DIR = (
    ROOT / "results" / "experiments"
    / "random_forest_hog_lbp_glcm_v1"
    / "head_to_head_validation_comparison_20261113_073916"
    / "disagreement_audit_20261113_074420"
    / "blinded_visual_review_20261113_075052"
)

REVIEW_KEY = REVIEW_DIR / "review_key.csv"

INPUT_SIZE = 384
THRESHOLD = 0.50
PROBABILITY_TOLERANCE = 1e-4

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

BASELINE_SHA256 = (
    "ecb711054d471b27c31bf0119c0cdecd6324f48280c007"
    "f8e3140906839f86c5"
)

PROTOCOL_ID = "windowed_bounded_ema_gradnorm_v1_retry1"

EXPECTED_GROUPS = {
    "B": 8,
    "C": 8,
    "D": 8,
}


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def normalized_id(value):
    return str(value).replace("\\", "/").strip().lower()


def load_font(size):
    candidates = [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/calibri.ttf"),
    ]

    for candidate in candidates:
        if candidate.is_file():
            try:
                return ImageFont.truetype(str(candidate), size)
            except OSError:
                pass

    return ImageFont.load_default()


def preprocess_image(image):
    """
    Reproduce GradNorm classifier preprocessing:
    EXIF correction, RGB, aspect-preserving resize,
    centered black padding to 384x384, ImageNet normalization.
    """
    image = ImageOps.exif_transpose(image).convert("RGB")

    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError("Invalid image dimensions.")

    scale = min(INPUT_SIZE / width, INPUT_SIZE / height)

    new_width = max(
        1,
        min(INPUT_SIZE, int(round(width * scale))),
    )
    new_height = max(
        1,
        min(INPUT_SIZE, int(round(height * scale))),
    )

    resized = image.resize(
        (new_width, new_height),
        Image.Resampling.BILINEAR,
    )

    canvas = Image.new(
        "RGB",
        (INPUT_SIZE, INPUT_SIZE),
        (0, 0, 0),
    )

    left = (INPUT_SIZE - new_width) // 2
    top = (INPUT_SIZE - new_height) // 2
    canvas.paste(resized, (left, top))

    tensor = TF.to_tensor(canvas)
    tensor = TF.normalize(
        tensor,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
    )

    return canvas, tensor


def generate_positive_gradcam(model, image_tensor):
    """
    Grad-CAM with respect to the positive-class classification logit.
    Target layer matches the existing application implementation.
    """
    activations = {}
    gradients = {}

    target_layer = model.encoder.features[12]

    def forward_hook(module, inputs, output):
        activations["value"] = output

        output.register_hook(
            lambda grad: gradients.__setitem__("value", grad)
        )

    handle = target_layer.register_forward_hook(forward_hook)

    try:
        model.eval()
        model.zero_grad(set_to_none=True)

        input_tensor = (
            image_tensor.detach()
            .clone()
            .unsqueeze(0)
            .requires_grad_(True)
        )

        with torch.enable_grad():
            output = model(input_tensor)

            positive_logit = output["classification_logits"][0]
            positive_logit.backward()

        if "value" not in activations:
            raise RuntimeError("Grad-CAM activations were not captured.")

        if "value" not in gradients:
            raise RuntimeError("Grad-CAM gradients were not captured.")

        activation = activations["value"].detach()
        gradient = gradients["value"].detach()

        weights = gradient.mean(
            dim=(2, 3),
            keepdim=True,
        )

        cam = (weights * activation).sum(
            dim=1,
            keepdim=True,
        )

        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=(INPUT_SIZE, INPUT_SIZE),
            mode="bilinear",
            align_corners=False,
        )[0, 0]

        minimum = cam.min()
        maximum = cam.max()

        if float((maximum - minimum).detach()) <= 1e-8:
            return np.zeros(
                (INPUT_SIZE, INPUT_SIZE),
                dtype=np.float32,
            )

        cam = (cam - minimum) / (maximum - minimum + 1e-8)
        result = cam.detach().cpu().numpy().astype(np.float32)

        if not np.isfinite(result).all():
            raise RuntimeError("Grad-CAM contains non-finite values.")

        return np.clip(result, 0.0, 1.0)

    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)


def create_heatmap_and_overlay(processed_image, cam):
    import matplotlib

    cmap = matplotlib.colormaps["magma"]

    heat_array = (
        cmap(cam)[..., :3] * 255.0
    ).clip(0, 255).astype(np.uint8)

    heatmap = Image.fromarray(heat_array, mode="RGB")

    base = np.asarray(processed_image, dtype=np.float32) / 255.0
    heat = heat_array.astype(np.float32) / 255.0

    overlay_array = (
        0.58 * base + 0.42 * heat
    ).clip(0, 1)

    overlay = Image.fromarray(
        (overlay_array * 255).astype(np.uint8),
        mode="RGB",
    )

    return heatmap, overlay


def save_case_figure(
    case,
    processed_image,
    heatmap,
    overlay,
    recomputed_probability,
    cam,
    output_path,
):
    from PIL import Image as PILImage

    panel_width = 384
    panel_height = 384
    header_height = 110

    canvas = PILImage.new(
        "RGB",
        (panel_width * 3, panel_height + header_height),
        "white",
    )

    draw = ImageDraw.Draw(canvas)
    title_font = load_font(21)
    detail_font = load_font(16)

    title = (
        f"{case['case_key']} | {case['image_id']} | "
        f"Group {case['group_code']}"
    )

    draw.text(
        (12, 8),
        title,
        fill="black",
        font=title_font,
    )

    details = (
        f"Truth={case['true_label']} | "
        f"GradNorm prediction={case['gradnorm_prediction']} | "
        f"Saved score={case['gradnorm_probability']:.5f} | "
        f"Recomputed={recomputed_probability:.5f}"
    )

    draw.text(
        (12, 42),
        details,
        fill="black",
        font=detail_font,
    )

    draw.text(
        (12, 72),
        f"CAM range: [{cam.min():.3f}, {cam.max():.3f}]",
        fill="black",
        font=detail_font,
    )

    panels = [
        ("GradNorm input", processed_image),
        ("Positive-class Grad-CAM", heatmap),
        ("Overlay", overlay),
    ]

    for index, (label, image) in enumerate(panels):
        x = index * panel_width

        draw.text(
            (x + 10, header_height - 24),
            label,
            fill="black",
            font=detail_font,
        )

        canvas.paste(
            image.resize(
                (panel_width, panel_height),
                Image.Resampling.LANCZOS,
            ),
            (x, header_height),
        )

    canvas.save(output_path, format="PNG", optimize=True)


def create_group_sheet(group_code, cases, output_dir):
    tile_width = 800
    tile_height = 440

    sheet = Image.new(
        "RGB",
        (tile_width * 2, tile_height * 4),
        "white",
    )

    title_font = load_font(21)
    detail_font = load_font(16)

    for position, item in enumerate(cases):
        image = Image.open(item["figure_path"]).convert("RGB")

        original = image.crop((0, 110, 384, 494))
        overlay = image.crop((768, 110, 1152, 494))

        tile = Image.new(
            "RGB",
            (tile_width, tile_height),
            "white",
        )

        draw = ImageDraw.Draw(tile)

        draw.text(
            (12, 8),
            f"{item['case_key']} | {item['image_id']}",
            fill="black",
            font=title_font,
        )

        draw.text(
            (12, 40),
            (
                f"Probability={item['recomputed_probability']:.4f} | "
                f"True={item['true_label']} | "
                f"Prediction={item['gradnorm_prediction']}"
            ),
            fill="black",
            font=detail_font,
        )

        tile.paste(original, (8, 68))
        tile.paste(overlay, (400, 68))

        column = position % 2
        row = position // 2

        sheet.paste(
            tile,
            (column * tile_width, row * tile_height),
        )

    path = output_dir / f"gradcam_contact_sheet_{group_code}.png"
    sheet.save(path, format="PNG", optimize=True)
    return path


def main():
    required = [
        CHECKPOINT,
        GRAD_SUMMARY,
        MANIFEST,
        REVIEW_KEY,
    ]

    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    with GRAD_SUMMARY.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)

    with GRAD_SUMMARY.open("r", encoding="utf-8") as handle:
        checkpoint_summary = json.load(handle)

    if summary.get("status") != "COMPLETED":
        raise ValueError("GradNorm run is not completed.")

    if summary.get("run_name") != "windowed_gradnorm_seed_42":
        raise ValueError("Unexpected GradNorm run name.")

    if summary.get("protocol_id") != PROTOCOL_ID:
        raise ValueError("GradNorm protocol mismatch.")

    if int(summary.get("seed", -1)) != 42:
        raise ValueError("GradNorm seed mismatch.")

    if summary.get("test_data_used") is not False:
        raise ValueError("GradNorm run has unexpected test-data status.")

    expected_checkpoint_hash = str(
        summary.get("checkpoint_sha256", "")
    ).lower()

    actual_checkpoint_hash = sha256_file(CHECKPOINT)

    if actual_checkpoint_hash != expected_checkpoint_hash:
        raise ValueError("GradNorm checkpoint SHA-256 mismatch.")

    if summary.get("checkpoint_source_sha256") != BASELINE_SHA256:
        raise ValueError("GradNorm baseline initialization hash mismatch.")

    if int(summary.get("best_epoch", -1)) != 8:
        raise ValueError("Unexpected validation-selected checkpoint epoch.")

    manifest_rows = read_csv(MANIFEST)
    review_rows = read_csv(REVIEW_KEY)

    if len(manifest_rows) != 586:
        raise ValueError("Expected 586 validation manifest rows.")

    if len(review_rows) != 24:
        raise ValueError(f"Expected 24 B/C/D cases, got {len(review_rows)}.")

    manifest_by_id = {}

    for row in manifest_rows:
        key = normalized_id(row["image_id"])
        if key in manifest_by_id:
            raise ValueError(f"Duplicate validation image ID: {key}")
        manifest_by_id[key] = row

    grouped_cases = {key: [] for key in EXPECTED_GROUPS}
    tensors = {}
    processed_images = {}
    recomputed_probabilities = {}

    for case in review_rows:
        group = case["group_code"]

        if group not in EXPECTED_GROUPS:
            raise ValueError(f"Unexpected review group: {group}")

        image_id = case["image_id"]
        key = normalized_id(image_id)

        if key not in manifest_by_id:
            raise ValueError(f"Image missing from validation manifest: {image_id}")

        row = manifest_by_id[key]

        if int(case["true_label"]) != int(row["label"]):
            raise ValueError(f"Review-key label mismatch: {image_id}")

        if row["source_path_validation"] != "VERIFIED":
            raise ValueError(f"Source path not verified: {image_id}")

        if row["sha256_validation"] != "VERIFIED":
            raise ValueError(f"Image hash not verified: {image_id}")

        if row["decode_status"] != "PASS":
            raise ValueError(f"Image decode status failed: {image_id}")

        if int(row["physical_matches"]) != 1:
            raise ValueError(f"Physical match count invalid: {image_id}")

        if int(row["integrity_exception_count"]) != 0:
            raise ValueError(f"Integrity exception found: {image_id}")

        source_path = Path(row["source_image_path"])

        if not source_path.is_file():
            raise FileNotFoundError(source_path)

        actual_hash = sha256_file(source_path)

        if actual_hash.lower() != row["sha256"].lower():
            raise ValueError(f"Source image SHA-256 mismatch: {image_id}")

        with Image.open(source_path) as source:
            corrected = ImageOps.exif_transpose(source).convert("RGB")
            corrected.load()

        processed, tensor = preprocess_image(corrected)

        case_data = dict(case)
        case_data["source_image_path"] = str(source_path)
        case_data["source_sha256_verified"] = actual_hash

        grouped_cases[group].append(case_data)
        tensors[key] = tensor
        processed_images[key] = processed

    for group, expected_count in EXPECTED_GROUPS.items():
        if len(grouped_cases[group]) != expected_count:
            raise ValueError(
                f"Group {group}: expected {expected_count}, "
                f"got {len(grouped_cases[group])}"
            )

    print("=" * 68)
    print("GRADNORM VALIDATION-ONLY GRAD-CAM")
    print("=" * 68)
    print("Review cases:", len(review_rows))
    print("Groups:", {k: len(v) for k, v in grouped_cases.items()})
    print("Checkpoint SHA-256: VERIFIED")
    print("Source-image SHA-256 values: VERIFIED")
    print("Test manifest: NOT OPENED")

    torch.set_num_threads(8)
    device = torch.device("cpu")

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=True,
    )

    if not isinstance(checkpoint, dict):
        raise ValueError("Invalid GradNorm checkpoint format.")

    if checkpoint.get("model_type") != "windowed_gradnorm_multitask":
        raise ValueError("Unexpected checkpoint model type.")

    if checkpoint.get("protocol_id") != PROTOCOL_ID:
        raise ValueError("Checkpoint protocol ID mismatch.")

    if int(checkpoint.get("seed", -1)) != 42:
        raise ValueError("Checkpoint seed mismatch.")

    if checkpoint.get("checkpoint_source_sha256") != BASELINE_SHA256:
        raise ValueError("Checkpoint source hash mismatch.")

    if int(checkpoint.get("input_resolution", -1)) != INPUT_SIZE:
        raise ValueError("Checkpoint input resolution mismatch.")

    if int(checkpoint.get("mask_resolution", -1)) != 96:
        raise ValueError("Checkpoint mask resolution mismatch.")

    if int(checkpoint.get("epoch", -1)) != int(summary["best_epoch"]):
        raise ValueError("Checkpoint epoch mismatch.")

    model = MobileNetV3SmallMultiTask384()

    if model.checkpoint_sha256 != BASELINE_SHA256:
        raise ValueError("Model encoder initialization was not verified.")

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(device)
    model.eval()

    # First pass: confirm new probabilities reproduce saved validation
    # probabilities before generating any Grad-CAM explanations.
    print("\nChecking saved validation probabilities...")

    maximum_probability_delta = 0.0

    with torch.no_grad():
        for group in ("B", "C", "D"):
            for case in grouped_cases[group]:
                key = normalized_id(case["image_id"])
                tensor = tensors[key].unsqueeze(0).to(device)

                output = model(tensor)
                probability = float(
                    torch.sigmoid(
                        output["classification_logits"][0]
                    ).item()
                )

                saved_probability = float(
                    case["gradnorm_probability"]
                )

                delta = abs(probability - saved_probability)
                maximum_probability_delta = max(
                    maximum_probability_delta,
                    delta,
                )

                recomputed_probabilities[key] = probability

    print(
        "Maximum absolute probability difference:",
        f"{maximum_probability_delta:.10f}",
    )

    if maximum_probability_delta > PROBABILITY_TOLERANCE:
        raise RuntimeError(
            "Recomputed GradNorm probabilities do not reproduce saved "
            "validation scores within tolerance. No Grad-CAM files created."
        )

    print("Saved probability reproduction: PASS")

    output_dir = (
        REVIEW_DIR
        / (
            "gradcam_gradnorm_validation_only_"
            + datetime.now().strftime("%Y%m%d_%H%M%S")
        )
    )

    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite: {output_dir}")

    output_dir.mkdir(parents=True)

    figure_dir = output_dir / "individual_cases"
    figure_dir.mkdir()

    manifest_output = []
    sheet_items = {key: [] for key in EXPECTED_GROUPS}

    for group in ("B", "C", "D"):
        print(f"\nGenerating Grad-CAM for group {group}...")

        for case in grouped_cases[group]:
            image_id = case["image_id"]
            key = normalized_id(image_id)

            tensor = tensors[key]
            processed = processed_images[key]
            probability = recomputed_probabilities[key]

            cam = generate_positive_gradcam(model, tensor)

            heatmap, overlay = create_heatmap_and_overlay(
                processed,
                cam,
            )

            case_key = case["case_key"]
            figure_path = figure_dir / f"{case_key}_gradcam.png"

            save_case_figure(
                case=case,
                processed_image=processed,
                heatmap=heatmap,
                overlay=overlay,
                recomputed_probability=probability,
                cam=cam,
                output_path=figure_path,
            )

            item = {
                "case_key": case_key,
                "group_code": group,
                "image_id": image_id,
                "true_label": int(case["true_label"]),
                "gradnorm_probability_saved": float(
                    case["gradnorm_probability"]
                ),
                "gradnorm_probability_recomputed": probability,
                "gradnorm_prediction": int(
                    case["gradnorm_prediction"]
                ),
                "cam_min": float(cam.min()),
                "cam_max": float(cam.max()),
                "cam_mean": float(cam.mean()),
                "gradcam_file": str(figure_path),
                "source_sha256_verified": case[
                    "source_sha256_verified"
                ],
            }

            manifest_output.append(item)
            sheet_items[group].append({
                **item,
                "figure_path": figure_path,
            })

        sheet_path = create_group_sheet(
            group,
            sheet_items[group],
            output_dir,
        )

        print("Contact sheet:", sheet_path)

    with (output_dir / "gradcam_case_manifest.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(manifest_output[0].keys()),
        )
        writer.writeheader()
        writer.writerows(manifest_output)

    result_summary = {
        "status": "COMPLETED",
        "analysis": "gradnorm_positive_class_gradcam_disagreement_cases",
        "scope": "split_v1_validation_only",
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": actual_checkpoint_hash,
        "checkpoint_epoch": int(summary["best_epoch"]),
        "protocol_id": PROTOCOL_ID,
        "target_layer": "model.encoder.features[12]",
        "target_score": "positive-class classification logit",
        "preprocessing": (
            "EXIF correction, RGB conversion, aspect-preserving bilinear "
            "resize, centered black padding to 384x384, ImageNet normalization."
        ),
        "selected_groups": {
            key: len(value) for key, value in grouped_cases.items()
        },
        "generated_cases": len(manifest_output),
        "maximum_probability_difference_from_saved_validation": (
            maximum_probability_delta
        ),
        "probability_reproduction_tolerance": PROBABILITY_TOLERANCE,
        "probability_reproduction_passed": True,
        "test_manifest_opened": False,
        "test_images_loaded": False,
        "model_retrained": False,
        "checkpoint_modified": False,
        "source_images_modified": False,
        "manifests_modified": False,
        "interpretation_limits": [
            "Grad-CAM highlights model-associated spatial features; it does not "
            "establish a fracture or clinical causation.",
            "Heatmap intensity is not a probability or calibrated confidence.",
            "The overlays are exploratory visual explanations, not radiologist "
            "annotations or fracture boundaries.",
        ],
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    (output_dir / "gradcam_summary.json").write_text(
        json.dumps(result_summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 68)
    print("GRAD-CAM GENERATION COMPLETED")
    print("=" * 68)
    print("Cases processed:", len(manifest_output))
    print("Group B:", len(sheet_items["B"]))
    print("Group C:", len(sheet_items["C"]))
    print("Group D:", len(sheet_items["D"]))
    print("Probability reproduction: PASS")
    print("Checkpoint modified: NO")
    print("Test data used: NO")
    print("Source images modified: NO")
    print("\nOutput directory:", output_dir)
    print("=" * 68)


if __name__ == "__main__":
    main()
