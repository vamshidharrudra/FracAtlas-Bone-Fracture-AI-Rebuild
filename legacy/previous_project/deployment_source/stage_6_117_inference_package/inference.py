from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large


BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "model" / "best_validation_checkpoint.pt"
CONFIG_PATH = BASE / "model_config.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_state_dict(checkpoint):
    if not isinstance(checkpoint, dict):
        raise TypeError("Invalid checkpoint format.")

    state = None

    for key in (
        "model_state_dict", "state_dict", "model",
        "model_state", "net"
    ):
        value = checkpoint.get(key)
        if (
            isinstance(value, dict)
            and value
            and all(torch.is_tensor(v) for v in value.values())
        ):
            state = value
            break

    if state is None:
        if checkpoint and all(
            torch.is_tensor(v) for v in checkpoint.values()
        ):
            state = checkpoint
        else:
            raise KeyError("Cannot locate model weights in checkpoint.")

    cleaned = {}
    for key, value in state.items():
        while key.startswith("module."):
            key = key[len("module."):]
        cleaned[key] = value

    return cleaned


def load_model():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    expected = config["checkpoint_sha256"]
    actual = sha256_file(MODEL_PATH)

    if actual != expected:
        raise RuntimeError(
            "Checkpoint hash mismatch.\n"
            f"Expected: {expected}\nActual: {actual}"
        )

    try:
        checkpoint = torch.load(
            MODEL_PATH, map_location="cpu", weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(MODEL_PATH, map_location="cpu")

    state = get_state_dict(checkpoint)

    if "classifier.4.weight" not in state:
        raise KeyError("Expected classifier.4.weight is missing.")

    if state["classifier.4.weight"].shape[0] != 1:
        raise ValueError("Expected one segmentation output channel.")

    aux_loss = any(
        key.startswith("aux_classifier.") for key in state
    )

    model = deeplabv3_mobilenet_v3_large(
        weights=None,
        weights_backbone=None,
        num_classes=1,
        aux_loss=aux_loss,
    )

    model.load_state_dict(state, strict=True)
    model.to(DEVICE)
    model.eval()

    return model, config


def preprocess(image_path, size, mean, std):
    with Image.open(image_path) as source:
        original = source.convert("RGB")

    width, height = original.size

    resized = original.resize(
        (size, size),
        Image.Resampling.BILINEAR
    )

    array = np.asarray(resized).copy()

    tensor = (
        torch.from_numpy(array)
        .permute(2, 0, 1)
        .float()
        / 255.0
    )

    mean_tensor = torch.tensor(mean).view(3, 1, 1)
    std_tensor = torch.tensor(std).view(3, 1, 1)

    tensor = (tensor - mean_tensor) / std_tensor
    return tensor.unsqueeze(0), original, width, height


def predict(model, tensor, size, threshold):
    tensor = tensor.to(DEVICE)

    with torch.inference_mode():
        output = model(tensor)

        if not isinstance(output, dict) or "out" not in output:
            raise RuntimeError("Model did not return segmentation logits.")

        logits = output["out"]

        if logits.shape[-2:] != (size, size):
            logits = F.interpolate(
                logits,
                size=(size, size),
                mode="bilinear",
                align_corners=False
            )

        probabilities = torch.sigmoid(logits)
        binary = probabilities >= threshold

    return (
        probabilities[0, 0].cpu().numpy(),
        binary[0, 0].cpu().numpy().astype(np.uint8)
    )


def resize_mask(mask, width, height):
    image = Image.fromarray(mask * 255, mode="L")
    image = image.resize(
        (width, height),
        Image.Resampling.NEAREST
    )
    return (
        np.asarray(image, dtype=np.uint8) > 0
    ).astype(np.uint8)


def save_overlay(original, mask, destination):
    image = np.asarray(original).copy()
    overlay = image.copy()

    overlay[mask > 0] = [255, 0, 0]

    blended = (
        image.astype(np.float32) * 0.55
        + overlay.astype(np.float32) * 0.45
    ).clip(0, 255).astype(np.uint8)

    Image.fromarray(blended).save(destination)


def collect_images(input_path):
    if input_path.is_file():
        if input_path.suffix.lower() not in {
            ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
        }:
            raise ValueError("Unsupported input image format.")
        return [input_path]

    if input_path.is_dir():
        extensions = {
            ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
        }
        images = sorted(
            p for p in input_path.rglob("*")
            if p.is_file() and p.suffix.lower() in extensions
        )
        if not images:
            raise RuntimeError("No supported images found in input folder.")
        return images

    raise FileNotFoundError(f"Input does not exist: {input_path}")


def main():
    parser = argparse.ArgumentParser(
        description="FracAtlas Stage 6.109 fracture segmentation inference"
    )
    parser.add_argument(
        "--input", required=True,
        help="Path to one image or a folder of images."
    )
    parser.add_argument(
        "--output", default="inference_results",
        help="Output folder. Must not already exist."
    )
    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()

    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists: {output_dir}. "
            "Choose a new output path."
        )

    if not MODEL_PATH.is_file() or not CONFIG_PATH.is_file():
        raise FileNotFoundError(
            "Package files are missing. Keep model_config.json and "
            "the model folder alongside inference.py."
        )

    model, config = load_model()

    size = int(config["image_size"])
    threshold = float(config["threshold"])
    mean = config["mean"]
    std = config["std"]

    images = collect_images(input_path)

    output_dir.mkdir(parents=True)
    masks_dir = output_dir / "masks"
    overlays_dir = output_dir / "overlays"
    masks_dir.mkdir()
    overlays_dir.mkdir()

    results = []
    failures = []

    print("=" * 68)
    print("FRACATLAS FRACTURE SEGMENTATION INFERENCE")
    print("=" * 68)
    print(f"Images: {len(images)}")
    print(f"Device: {DEVICE}")
    print(f"Resolution: {size}")
    print(f"Threshold: {threshold}")
    print(f"Checkpoint SHA256: {config['checkpoint_sha256']}")

    for index, image_path in enumerate(images, start=1):
        try:
            tensor, original, width, height = preprocess(
                image_path, size, mean, std
            )

            probabilities, mask_384 = predict(
                model, tensor, size, threshold
            )

            mask = resize_mask(mask_384, width, height)

            stem = image_path.stem
            mask_path = masks_dir / f"{stem}_mask.png"
            overlay_path = overlays_dir / f"{stem}_overlay.png"

            Image.fromarray(mask * 255, mode="L").save(mask_path)
            save_overlay(original, mask, overlay_path)

            result = {
                "filename": image_path.name,
                "input_path": str(image_path),
                "width": width,
                "height": height,
                "threshold": threshold,
                "predicted_pixels": int(mask.sum()),
                "predicted_fraction": float(mask.mean()),
                "maximum_probability": float(probabilities.max()),
                "mean_probability": float(probabilities.mean()),
                "mask_path": str(mask_path),
                "overlay_path": str(overlay_path),
                "status": "SUCCESS",
            }

            results.append(result)

            print(
                f"[{index}/{len(images)}] {image_path.name}: "
                f"{result['predicted_pixels']} predicted pixels"
            )

        except Exception as exc:
            failures.append({
                "filename": image_path.name,
                "input_path": str(image_path),
                "error": f"{type(exc).__name__}: {exc}",
            })
            print(f"[{index}/{len(images)}] FAILED: {image_path.name}: {exc}")

    if results:
        with open(
            output_dir / "predictions.csv",
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames=list(results[0].keys())
            )
            writer.writeheader()
            writer.writerows(results)

    with open(
        output_dir / "failures.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:
        fields = ["filename", "input_path", "error"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(failures)

    manifest = {
        "created_at": __import__("datetime").datetime.now().isoformat(),
        "model": config["model"],
        "checkpoint_sha256": config["checkpoint_sha256"],
        "image_size": size,
        "threshold": threshold,
        "device": str(DEVICE),
        "input_images": len(images),
        "successful_images": len(results),
        "failed_images": len(failures),
        "clinical_use": False,
    }

    with open(
        output_dir / "run_manifest.json", "w", encoding="utf-8"
    ) as f:
        json.dump(manifest, f, indent=2)

    print("\nINFERENCE COMPLETE")
    print(f"Successful: {len(results)}")
    print(f"Failed: {len(failures)}")
    print(f"Results: {output_dir}")

    if failures:
        print("Inspect failures.csv for images that could not be processed.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nINFERENCE FAILED: {exc}")
        traceback.print_exc()
        sys.exit(1)
