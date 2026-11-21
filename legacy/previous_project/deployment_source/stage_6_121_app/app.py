
from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F

from PIL import Image
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large


# ============================================================
# FRACATLAS AI — STAGE 6.121
# LOCAL FRACTURE REGION SEGMENTATION APPLICATION
# ============================================================

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parents[1]

PACKAGE_DIR = (
    PROJECT_ROOT
    / "deployment"
    / "stage_6_117_inference_package"
)

MODEL_PATH = (
    PACKAGE_DIR
    / "model"
    / "best_validation_checkpoint.pt"
)

CONFIG_PATH = PACKAGE_DIR / "model_config.json"

EXPECTED_SHA256 = (
    "393e5852ea7f5e7a7c29b297cfd071deecbae8a9473b3830c282093756401756"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

st.set_page_config(
    page_title="FracAtlas AI",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# MODEL UTILITIES
# ============================================================

def sha256_file(path: Path) -> str:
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
        "model_state_dict",
        "state_dict",
        "model",
        "model_state",
        "net",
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
            raise KeyError("Model weights not found in checkpoint.")

    cleaned = {}

    for key, value in state.items():
        while key.startswith("module."):
            key = key[len("module."):]

        cleaned[key] = value

    return cleaned


@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model checkpoint missing: {MODEL_PATH}"
        )

    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(
            f"Model configuration missing: {CONFIG_PATH}"
        )

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    actual_hash = sha256_file(MODEL_PATH)

    if actual_hash != EXPECTED_SHA256:
        raise RuntimeError(
            "Checkpoint SHA256 mismatch. Model loading stopped."
        )

    if config.get("checkpoint_sha256") != EXPECTED_SHA256:
        raise RuntimeError("Model configuration hash mismatch.")

    if config.get("image_size") != 384:
        raise RuntimeError("Unexpected model input resolution.")

    if config.get("threshold") != 0.10:
        raise RuntimeError("Unexpected locked model threshold.")

    try:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location="cpu",
        )

    state = get_state_dict(checkpoint)

    if "classifier.4.weight" not in state:
        raise KeyError("Expected segmentation classifier is missing.")

    if state["classifier.4.weight"].shape[0] != 1:
        raise ValueError("Expected one segmentation output channel.")

    aux_loss = any(
        key.startswith("aux_classifier.")
        for key in state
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


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image: Image.Image, config):
    original = image.convert("RGB")

    width, height = original.size
    size = int(config["image_size"])

    resized = original.resize(
        (size, size),
        Image.Resampling.BILINEAR,
    )

    array = np.asarray(resized).copy()

    tensor = (
        torch.from_numpy(array)
        .permute(2, 0, 1)
        .float()
        / 255.0
    )

    mean = torch.tensor(
        config["mean"],
        dtype=torch.float32,
    ).view(3, 1, 1)

    std = torch.tensor(
        config["std"],
        dtype=torch.float32,
    ).view(3, 1, 1)

    tensor = (tensor - mean) / std

    return tensor.unsqueeze(0), original, width, height


# ============================================================
# MODEL INFERENCE
# ============================================================

def run_inference(model, tensor, original, config):
    size = int(config["image_size"])
    threshold = float(config["threshold"])

    tensor = tensor.to(DEVICE)

    with torch.inference_mode():
        output = model(tensor)

        if not isinstance(output, dict) or "out" not in output:
            raise RuntimeError("Invalid segmentation model output.")

        logits = output["out"]

        if logits.shape[-2:] != (size, size):
            logits = F.interpolate(
                logits,
                size=(size, size),
                mode="bilinear",
                align_corners=False,
            )

        probabilities = torch.sigmoid(logits)

        binary_mask = (
            probabilities >= threshold
        ).to(torch.uint8)

    probability_array = (
        probabilities[0, 0].cpu().numpy()
    )

    mask_array = (
        binary_mask[0, 0].cpu().numpy()
    )

    width, height = original.size

    mask_image = Image.fromarray(
        mask_array * 255,
        mode="L",
    )

    mask_image = mask_image.resize(
        (width, height),
        Image.Resampling.NEAREST,
    )

    mask = (
        np.asarray(mask_image) > 0
    ).astype(np.uint8)

    return mask, probability_array


# ============================================================
# VISUALIZATION
# ============================================================

def make_overlay(original: Image.Image, mask: np.ndarray):
    image = np.asarray(
        original.convert("RGB")
    ).copy()

    overlay = image.copy()

    overlay[mask > 0] = [255, 0, 0]

    blended = (
        image.astype(np.float32) * 0.55
        + overlay.astype(np.float32) * 0.45
    ).clip(0, 255).astype(np.uint8)

    return Image.fromarray(blended)


def create_mask_image(mask):
    return Image.fromarray(
        mask.astype(np.uint8) * 255,
        mode="L",
    )


# ============================================================
# BATCH PROCESSING
# ============================================================

def process_uploads(uploaded_files, model, config):
    results = []
    failed = []

    progress = st.progress(0)
    status = st.empty()

    for index, uploaded_file in enumerate(uploaded_files):
        filename = Path(uploaded_file.name).name

        status.write(
            f"Processing {index + 1}/{len(uploaded_files)}: "
            f"{filename}"
        )

        try:
            uploaded_file.seek(0)

            with Image.open(uploaded_file) as source:
                original = source.convert("RGB")

            tensor, original, width, height = preprocess_image(
                original,
                config,
            )

            mask, probabilities = run_inference(
                model,
                tensor,
                original,
                config,
            )

            overlay = make_overlay(original, mask)
            mask_image = create_mask_image(mask)

            predicted_pixels = int(mask.sum())
            predicted_fraction = float(mask.mean())

            result = {
                "filename": filename,
                "width": width,
                "height": height,
                "predicted_pixels": predicted_pixels,
                "predicted_fraction": predicted_fraction,
                "maximum_probability": float(probabilities.max()),
                "mean_probability": float(probabilities.mean()),
                "status": "SUCCESS",
                "original": original,
                "mask": mask_image,
                "overlay": overlay,
            }

            results.append(result)

        except Exception as exc:
            failed.append({
                "filename": filename,
                "error": str(exc),
            })

        progress.progress(
            (index + 1) / len(uploaded_files)
        )

    status.write("Processing finished.")

    return results, failed


# ============================================================
# EXPORT
# ============================================================

def create_csv(results):
    buffer = io.StringIO()

    fields = [
        "filename",
        "width",
        "height",
        "predicted_pixels",
        "predicted_fraction",
        "maximum_probability",
        "mean_probability",
        "status",
    ]

    writer = csv.DictWriter(
        buffer,
        fieldnames=fields,
    )

    writer.writeheader()

    for result in results:
        writer.writerow({
            key: result[key]
            for key in fields
        })

    return buffer.getvalue().encode("utf-8-sig")


def create_zip(results, failures):
    buffer = io.BytesIO()

    with zipfile.ZipFile(
        buffer,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:

        for index, result in enumerate(results, start=1):
            safe_stem = (
                f"{index:04d}_"
                + Path(result["filename"]).stem
            )

            for name, image in (
                ("mask", result["mask"]),
                ("overlay", result["overlay"]),
            ):
                image_buffer = io.BytesIO()
                image.save(image_buffer, format="PNG")

                archive.writestr(
                    f"{name}s/{safe_stem}_{name}.png",
                    image_buffer.getvalue(),
                )

        archive.writestr(
            "predictions.csv",
            create_csv(results),
        )

        archive.writestr(
            "failures.json",
            json.dumps(failures, indent=2),
        )

    buffer.seek(0)
    return buffer.getvalue()


# ============================================================
# USER INTERFACE
# ============================================================

st.title("🦴 FracAtlas AI")
st.subheader("Bone fracture-region segmentation")

st.write(
    "Upload X-ray images to generate model-predicted "
    "segmentation masks and visual overlays."
)

st.warning(
    "Research prototype only. This application is not a "
    "clinically validated diagnostic device. Predictions "
    "must not be used alone to diagnose or exclude fractures."
)

with st.sidebar:
    st.header("Model information")

    st.write("**Architecture:** DeepLabV3-MobileNetV3-Large")
    st.write("**Model stage:** 6.109")
    st.write("**Input resolution:** 384 × 384")
    st.write("**Locked threshold:** 0.10")
    st.write(f"**Device:** {DEVICE}")

    st.divider()

    st.caption(
        "The application verifies the model checkpoint "
        "SHA256 before loading."
    )

try:
    model, config = load_model()

    st.success("Model loaded and checkpoint hash verified.")

except Exception as exc:
    st.error(f"Could not load model: {exc}")
    st.stop()


uploaded_files = st.file_uploader(
    "Upload X-ray images",
    type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
    accept_multiple_files=True,
    help="You can upload one image or multiple images.",
)

if uploaded_files:
    st.info(
        f"{len(uploaded_files)} image(s) selected."
    )

    if st.button(
        "Run fracture segmentation",
        type="primary",
        use_container_width=True,
    ):
        results, failures = process_uploads(
            uploaded_files,
            model,
            config,
        )

        st.session_state["results"] = results
        st.session_state["failures"] = failures

        st.session_state["run_time"] = datetime.now().isoformat()

        st.rerun()


# ============================================================
# DISPLAY RESULTS
# ============================================================

if "results" in st.session_state:
    results = st.session_state["results"]
    failures = st.session_state["failures"]

    st.divider()
    st.header("Inference results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Successful images",
        len(results),
    )

    col2.metric(
        "Failed images",
        len(failures),
    )

    col3.metric(
        "Total selected",
        len(results) + len(failures),
    )

    if results:
        st.subheader("Image predictions")

        for index, result in enumerate(results, start=1):
            with st.expander(
                f"{index}. {result['filename']}",
                expanded=(index == 1),
            ):
                left, right = st.columns(2)

                with left:
                    st.markdown("**Original X-ray**")
                    st.image(
                        result["original"],
                        use_container_width=True,
                    )

                with right:
                    st.markdown("**Predicted segmentation overlay**")
                    st.image(
                        result["overlay"],
                        use_container_width=True,
                    )

                st.markdown("**Predicted binary mask**")

                st.image(
                    result["mask"],
                    use_container_width=True,
                )

                a, b, c = st.columns(3)

                a.metric(
                    "Predicted pixels",
                    f"{result['predicted_pixels']:,}",
                )

                b.metric(
                    "Predicted image fraction",
                    f"{result['predicted_fraction'] * 100:.3f}%",
                )

                c.metric(
                    "Maximum probability",
                    f"{result['maximum_probability']:.4f}",
                )

        st.divider()
        st.subheader("Download results")

        csv_data = create_csv(results)
        zip_data = create_zip(results, failures)

        left, right = st.columns(2)

        with left:
            st.download_button(
                "Download predictions CSV",
                data=csv_data,
                file_name="fracatlas_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )

        with right:
            st.download_button(
                "Download masks and overlays ZIP",
                data=zip_data,
                file_name="fracatlas_segmentation_results.zip",
                mime="application/zip",
                use_container_width=True,
            )

    if failures:
        st.error(
            f"{len(failures)} image(s) could not be processed."
        )

        st.dataframe(
            failures,
            use_container_width=True,
        )

st.divider()

st.caption(
    "FracAtlas AI — Research inference application. "
    "A highlighted region is a model prediction, not "
    "confirmation of a fracture."
)
