from __future__ import annotations

import base64
import hashlib
import io
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import streamlit as st

import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image, ImageDraw, ImageOps
from torchvision.transforms import functional as TF
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="FracAtlas | Bone Fracture AI",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
CODE_ROOT = ROOT / "code"

sys.path.insert(0, str(CODE_ROOT))

from models.multitask_architecture_v1 import MobileNetV3SmallMultiTask384


# ============================================================
# 2. SHARED CONFIGURATION
# ============================================================

DEVICE = torch.device("cpu")
CPU_THREADS = 8
MAX_UPLOAD_MB = 15

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ============================================================
# 3. GRADNORM CLASSIFICATION MODEL
# ============================================================

GRADNORM_RUN_NAME = "windowed_gradnorm_seed_42"
GRADNORM_PROTOCOL = "windowed_bounded_ema_gradnorm_v1_retry1"
GRADNORM_SEED = 42

GRADNORM_INPUT_SIZE = 384
GRADNORM_LOCALIZATION_SIZE = 96

CLASSIFICATION_THRESHOLD = 0.50

GRADNORM_BASELINE_SHA256 = (
    "ecb711054d471b27c31bf0119c0cdecd6324f48280c007"
    "f8e3140906839f86c5"
)

GRADNORM_RUN_DIR = (
    ROOT
    / "results"
    / "experiments"
    / "fracture_evidence_study_gradnorm_windowed_v1_retry1"
    / GRADNORM_RUN_NAME
)

GRADNORM_CHECKPOINT = GRADNORM_RUN_DIR / "best_checkpoint.pt"
GRADNORM_SUMMARY = GRADNORM_RUN_DIR / "run_summary.json"


# ============================================================
# 4. LEGACY PIXEL-LEVEL SEGMENTATION MODEL
# ============================================================

SEGMENTATION_STAGE = "6.109"
SEGMENTATION_SEED = 6109
SEGMENTATION_INPUT_SIZE = 384
SEGMENTATION_DEFAULT_THRESHOLD = 0.10

SEGMENTATION_SOURCE_CHECKPOINT_SHA256 = (
    "a4aae135e10c41d1f10b82333cca879eda0f487215c1c460ac1368ebca0ed790"
)

EXPECTED_SEGMENTATION_SHA256 = (
    "393e5852ea7f5e7a7c29b297cfd071deecbae8a9473b3830c282093756401756"
)

SEGMENTATION_DIR = (
    ROOT
    / "results"
    / "legacy_models"
    / "stage_6_109_deeplabv3_mobilenetv3_large"
)

SEGMENTATION_CHECKPOINT = SEGMENTATION_DIR / "best_validation_checkpoint.pt"
SEGMENTATION_SUMMARY = SEGMENTATION_DIR / "training_summary.json"

# Independent Random Forest models.
RF_SCRIPTS_DIR = CODE_ROOT / "scripts"
RF_CLASSIFIER_CHECKPOINT = ROOT / "results/experiments/random_forest_hog_lbp_glcm_v1/random_forest_model.joblib"
RF_LOCALIZER_CHECKPOINT = ROOT / "results/experiments/rf_patch_localizer_v3_hard_negative_20261113_211429_340453/rf_patch_localizer_v3.joblib"
RF_LOCALIZATION_THRESHOLD_SENSITIVE = 0.725
RF_LOCALIZATION_THRESHOLD_CONSERVATIVE = 0.825


# ============================================================
# 5. GENERAL UTILITIES
# ============================================================

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def image_to_png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def configure_cpu() -> None:
    if torch.cuda.is_available():
        raise RuntimeError(
            "This application is configured for CPU-only inference."
        )

    torch.set_num_threads(CPU_THREADS)


# ============================================================
# 6. LOAD GRADNORM CLASSIFICATION MODEL
# ============================================================

@st.cache_resource(show_spinner="Loading and verifying GradNorm classifier...")
def load_classification_model():

    configure_cpu()

    if not GRADNORM_CHECKPOINT.is_file():
        raise FileNotFoundError(GRADNORM_CHECKPOINT)

    if not GRADNORM_SUMMARY.is_file():
        raise FileNotFoundError(GRADNORM_SUMMARY)

    with GRADNORM_SUMMARY.open("r", encoding="utf-8") as file:
        summary = json.load(file)

    if summary.get("status") != "COMPLETED":
        raise RuntimeError("GradNorm run is not completed.")

    if int(summary.get("seed", -1)) != GRADNORM_SEED:
        raise RuntimeError("GradNorm seed mismatch.")

    if summary.get("run_name") != GRADNORM_RUN_NAME:
        raise RuntimeError("GradNorm run-name mismatch.")

    if summary.get("protocol_id") != GRADNORM_PROTOCOL:
        raise RuntimeError("GradNorm protocol mismatch.")

    if summary.get("checkpoint_source_sha256") != GRADNORM_BASELINE_SHA256:
        raise RuntimeError("GradNorm baseline provenance mismatch.")

    recorded_path = Path(summary["checkpoint_path"]).resolve()
    expected_path = GRADNORM_CHECKPOINT.resolve()

    if recorded_path != expected_path:
        raise RuntimeError("GradNorm checkpoint path mismatch.")

    if not recorded_path.is_relative_to(ROOT.resolve()):
        raise RuntimeError("GradNorm checkpoint is outside the project.")

    actual_hash = sha256_file(GRADNORM_CHECKPOINT)
    expected_hash = str(summary.get("checkpoint_sha256", "")).lower()

    if len(expected_hash) != 64 or actual_hash != expected_hash:
        raise RuntimeError(
            "GradNorm checkpoint SHA-256 verification failed."
        )

    checkpoint = torch.load(
        GRADNORM_CHECKPOINT,
        map_location=DEVICE,
        weights_only=True,
    )

    if not isinstance(checkpoint, dict):
        raise RuntimeError("Invalid GradNorm checkpoint.")

    if int(checkpoint.get("seed", -1)) != GRADNORM_SEED:
        raise RuntimeError("Checkpoint seed mismatch.")

    if checkpoint.get("protocol_id") != GRADNORM_PROTOCOL:
        raise RuntimeError("Checkpoint protocol mismatch.")

    if checkpoint.get("model_type") != "windowed_gradnorm_multitask":
        raise RuntimeError("Unexpected GradNorm model type.")

    if checkpoint.get("checkpoint_source_sha256") != GRADNORM_BASELINE_SHA256:
        raise RuntimeError("GradNorm baseline hash mismatch.")

    if int(checkpoint.get("input_resolution", -1)) != GRADNORM_INPUT_SIZE:
        raise RuntimeError("GradNorm input size mismatch.")

    if int(checkpoint.get("mask_resolution", -1)) != GRADNORM_LOCALIZATION_SIZE:
        raise RuntimeError("GradNorm localization size mismatch.")

    if int(checkpoint.get("epoch", -1)) != int(summary.get("best_epoch", -2)):
        raise RuntimeError("GradNorm epoch mismatch.")

    model = MobileNetV3SmallMultiTask384()

    if model.checkpoint_sha256 != GRADNORM_BASELINE_SHA256:
        raise RuntimeError(
            "GradNorm encoder initialization mismatch."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(DEVICE)
    model.eval()

    classification = summary["best_validation_classification"]
    localization = summary["best_validation_segmentation"]

    metadata = {
        "model": "MobileNetV3-Small Multi-Task",
        "protocol": GRADNORM_PROTOCOL,
        "seed": GRADNORM_SEED,
        "best_epoch": int(summary["best_epoch"]),
        "validation_auroc": float(classification["auroc"]),
        "validation_ap": float(classification["average_precision"]),
        "validation_dice": float(localization["mean_dice_positive_images"]),
        "checkpoint_sha256": actual_hash,
    }

    return model, metadata


# ============================================================
# 7. BUILD LEGACY DEEPLABV3 MODEL
# ============================================================

def build_legacy_segmentation_architecture() -> nn.Module:

    model = deeplabv3_mobilenet_v3_large(
        weights=None,
        weights_backbone=None,
        num_classes=21,
        aux_loss=True,
    )

    model.classifier[4] = nn.Conv2d(
        model.classifier[4].in_channels,
        1,
        kernel_size=1,
    )

    if model.aux_classifier is None:
        raise RuntimeError(
            "DeepLabV3 auxiliary classifier is missing."
        )

    model.aux_classifier[4] = nn.Conv2d(
        model.aux_classifier[4].in_channels,
        1,
        kernel_size=1,
    )

    return model


# ============================================================
# 8. LOAD LEGACY SEGMENTATION MODEL
# ============================================================

@st.cache_resource(show_spinner="Loading and verifying pixel-level segmenter...")
def load_segmentation_model():

    configure_cpu()

    if not SEGMENTATION_CHECKPOINT.is_file():
        raise FileNotFoundError(SEGMENTATION_CHECKPOINT)

    if not SEGMENTATION_SUMMARY.is_file():
        raise FileNotFoundError(SEGMENTATION_SUMMARY)

    actual_hash = sha256_file(SEGMENTATION_CHECKPOINT)

    if actual_hash != EXPECTED_SEGMENTATION_SHA256:
        raise RuntimeError(
            "Stage 6.109 checkpoint SHA-256 mismatch."
        )

    checkpoint = torch.load(
        SEGMENTATION_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False,
    )

    if not isinstance(checkpoint, dict):
        raise RuntimeError(
            "Invalid legacy segmentation checkpoint."
        )

    if abs(
        float(checkpoint.get("stage", -1))
        - float(SEGMENTATION_STAGE)
    ) > 1e-6:
        raise RuntimeError(
            "Legacy segmentation stage mismatch."
        )

    if int(checkpoint.get("epoch", -1)) != 3:
        raise RuntimeError(
            "Legacy segmentation epoch mismatch."
        )

    if int(checkpoint.get("seed", -1)) != SEGMENTATION_SEED:
        raise RuntimeError(
            "Legacy segmentation seed mismatch."
        )

    if checkpoint.get("source_checkpoint_sha256") != (
        SEGMENTATION_SOURCE_CHECKPOINT_SHA256
    ):
        raise RuntimeError(
            "Legacy source checkpoint provenance mismatch."
        )

    if checkpoint.get("test_evaluated") is not False:
        raise RuntimeError(
            "Unexpected legacy test-evaluation metadata."
        )

    if not isinstance(checkpoint.get("model_state_dict"), dict):
        raise RuntimeError(
            "Legacy model_state_dict is missing."
        )

    model = build_legacy_segmentation_architecture()

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(DEVICE)
    model.eval()

    metadata = {
        "model": "DeepLabV3-MobileNetV3-Large",
        "stage": SEGMENTATION_STAGE,
        "seed": SEGMENTATION_SEED,
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "input_resolution": SEGMENTATION_INPUT_SIZE,
        "checkpoint_sha256": actual_hash,
        "historical_validation": {
            "images": 598,
            "positive_images": 107,
            "negative_images": 491,
            "threshold": 0.10,
            "positive_mean_dice": 0.32834014127735794,
            "positive_median_dice": 0.3969671341187577,
            "positive_mean_iou": 0.23543323595305127,
            "negative_images_with_prediction": 55,
        },
    }

    return model, metadata


# ============================================================
# LOAD THE INDEPENDENT RANDOM FOREST MODELS
# ============================================================

@st.cache_resource(show_spinner="Loading and verifying Random Forest models...")
def load_random_forest_models():
    import joblib

    for path in (RF_CLASSIFIER_CHECKPOINT, RF_LOCALIZER_CHECKPOINT):
        if not path.is_file():
            raise FileNotFoundError(path)

    if not RF_SCRIPTS_DIR.is_dir():
        raise FileNotFoundError(RF_SCRIPTS_DIR)

    if str(RF_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(RF_SCRIPTS_DIR))

    feature_module = importlib.import_module(
        "train_rf_feature_baseline"
    )

    localizer_module = importlib.import_module(
        "train_rf_patch_localizer_v2_multiscale"
    )

    classifier_bundle = joblib.load(RF_CLASSIFIER_CHECKPOINT)
    localizer_bundle = joblib.load(RF_LOCALIZER_CHECKPOINT)

    classifier = classifier_bundle["model"]
    localizer = localizer_bundle["model"]

    if (
        int(classifier.n_features_in_) != 1900
        or list(classifier.classes_) != [0, 1]
    ):
        raise RuntimeError("RF image-classifier model schema mismatch.")

    if (
        int(localizer.n_features_in_) != 293
        or list(localizer.classes_) != [0, 1]
    ):
        raise RuntimeError("V3 localizer model schema mismatch.")

    if list(localizer_bundle["feature_names"]) != list(
        localizer_module.feature_names()
    ):
        raise RuntimeError("V3 localizer feature-name mismatch.")

    if (
        int(localizer_bundle["image_size"]) != 192
        or int(localizer_bundle["patch_size"]) != 15
    ):
        raise RuntimeError("V3 localizer geometry mismatch.")

    metadata = {
        "classifier_model": "Random Forest HOG + LBP + GLCM",
        "classifier_features": 1900,
        "classifier_threshold": float(
            classifier_bundle.get("threshold", 0.50)
        ),
        "classifier_hash": sha256_file(RF_CLASSIFIER_CHECKPOINT),
        "localizer_model": (
            "V3 Multi-scale Random Forest with hard-negative mining"
        ),
        "localizer_features": 293,
        "localizer_hash": sha256_file(RF_LOCALIZER_CHECKPOINT),
    }

    return {
        "classifier": classifier,
        "localizer": localizer,
        "classifier_bundle": classifier_bundle,
        "feature_module": feature_module,
        "localizer_module": localizer_module,
        "metadata": metadata,
    }


# ============================================================
# 9. GRADNORM CLASSIFICATION PREPROCESSING
# ============================================================

def letterbox_classifier_image(
    image: Image.Image,
    target_size: int = GRADNORM_INPUT_SIZE,
) -> Image.Image:

    image = image.convert("RGB")
    width, height = image.size

    if width <= 0 or height <= 0:
        raise ValueError("Invalid X-ray dimensions.")

    scale = min(
        target_size / width,
        target_size / height,
    )

    new_width = max(
        1,
        min(target_size, int(round(width * scale))),
    )

    new_height = max(
        1,
        min(target_size, int(round(height * scale))),
    )

    resized = image.resize(
        (new_width, new_height),
        Image.Resampling.BILINEAR,
    )

    canvas = Image.new(
        "RGB",
        (target_size, target_size),
        (0, 0, 0),
    )

    left = (target_size - new_width) // 2
    top = (target_size - new_height) // 2

    canvas.paste(resized, (left, top))

    return canvas


def preprocess_classifier(
    image: Image.Image,
) -> tuple[torch.Tensor, Image.Image]:

    processed = letterbox_classifier_image(
        image,
        GRADNORM_INPUT_SIZE,
    )

    tensor = TF.to_tensor(processed)

    tensor = TF.normalize(
        tensor,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
    )

    return tensor.unsqueeze(0).to(DEVICE), processed


# ============================================================
# 10. LEGACY SEGMENTATION PREPROCESSING
# ============================================================

def preprocess_segmentation(
    image: Image.Image,
) -> torch.Tensor:

    """
    Direct 384x384 bilinear resize.

    This is intentionally NOT letterboxed.
    """

    resized = image.convert("RGB").resize(
        (SEGMENTATION_INPUT_SIZE, SEGMENTATION_INPUT_SIZE),
        Image.Resampling.BILINEAR,
    )

    array = np.asarray(
        resized,
        dtype=np.float32,
    ) / 255.0

    mean = np.asarray(
        IMAGENET_MEAN,
        dtype=np.float32,
    ).reshape(1, 1, 3)

    std = np.asarray(
        IMAGENET_STD,
        dtype=np.float32,
    ).reshape(1, 1, 3)

    normalized = (array - mean) / std

    tensor = torch.from_numpy(
        normalized.transpose(2, 0, 1).copy()
    ).unsqueeze(0)

    return tensor.to(DEVICE)


# ============================================================
# 11. CLASSIFICATION PREDICTION
# ============================================================

@torch.inference_mode()
def predict_classification(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
) -> tuple[float, float]:

    model.eval()
    output = model(image_tensor)
    logits = output["classification_logits"]

    if logits.shape != (1,):
        raise RuntimeError(
            f"Invalid classification output shape: {logits.shape}"
        )

    score = torch.sigmoid(logits)

    probability = float(score.item())
    raw_logit = float(logits.item())

    if not np.isfinite([probability, raw_logit]).all():
        raise RuntimeError(
            "Non-finite classification output."
        )

    return probability, raw_logit


# ============================================================
# 12. FRACTURE-POSITIVE CLASSIFICATION GRAD-CAM
# ============================================================

def generate_positive_gradcam(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
) -> np.ndarray:

    """
    Generate Grad-CAM for the Fractured-class logit only.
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

        with torch.enable_grad():

            input_tensor = (
                image_tensor.detach()
                .clone()
                .requires_grad_(True)
            )

            output = model(input_tensor)

            positive_class_logit = (
                output["classification_logits"][0]
            )

            positive_class_logit.backward()

        if "value" not in activations:
            raise RuntimeError(
                "Grad-CAM activations were not captured."
            )

        if "value" not in gradients:
            raise RuntimeError(
                "Grad-CAM gradients were not captured."
            )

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
            size=(
                GRADNORM_INPUT_SIZE,
                GRADNORM_INPUT_SIZE,
            ),
            mode="bilinear",
            align_corners=False,
        )

        cam = cam[0, 0]

        minimum = cam.min()
        maximum = cam.max()

        cam = (
            cam - minimum
        ) / (
            maximum - minimum + 1e-8
        )

        result = cam.detach().cpu().numpy()

        if not np.isfinite(result).all():
            raise RuntimeError(
                "Grad-CAM contains non-finite values."
            )

        return result

    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)


# ============================================================
# 13. FULL-RESOLUTION SEGMENTATION INFERENCE
# ============================================================

@torch.inference_mode()
def predict_segmentation(
    model: torch.nn.Module,
    original_image: Image.Image,
) -> np.ndarray:

    """
    Predict the legacy Stage 6.109 segmentation map.

    The model input is 384x384. The logits are interpolated
    to the original EXIF-corrected image dimensions before
    sigmoid, matching Stage 6.130 validation inference.
    """

    model.eval()

    tensor = preprocess_segmentation(original_image)
    output = model(tensor)

    if not isinstance(output, dict) or "out" not in output:
        raise RuntimeError(
            "Unexpected DeepLabV3 model output."
        )

    logits = output["out"]

    if logits.ndim != 4 or logits.shape[1] != 1:
        raise RuntimeError(
            f"Unexpected segmentation shape: {logits.shape}"
        )

    logits = F.interpolate(
        logits,
        size=(
            original_image.height,
            original_image.width,
        ),
        mode="bilinear",
        align_corners=False,
    )

    probabilities = torch.sigmoid(logits)[0, 0]
    probability_map = probabilities.cpu().numpy()

    expected_shape = (
        original_image.height,
        original_image.width,
    )

    if probability_map.shape != expected_shape:
        raise RuntimeError(
            f"Segmentation map shape mismatch: "
            f"{probability_map.shape} != {expected_shape}"
        )

    if not np.isfinite(probability_map).all():
        raise RuntimeError(
            "Non-finite segmentation probabilities."
        )

    return np.clip(probability_map, 0.0, 1.0)


# ============================================================
# RANDOM FOREST INFERENCE HELPERS
# ============================================================

def predict_random_forest_classification(
    image_bytes,
    image_id,
    resources,
):
    module = resources["feature_module"]
    bundle = resources["classifier_bundle"]
    model = resources["classifier"]

    digest = sha256_bytes(image_bytes)

    features, names = module.extract_features(
        image_bytes,
        digest,
        image_id,
    )

    if list(names) != list(bundle["feature_names"]):
        raise RuntimeError(
            "RF image-classifier feature schema mismatch."
        )

    features = np.asarray(features, dtype=np.float32)

    if features.shape != (1900,) or not np.isfinite(features).all():
        raise RuntimeError(
            "Invalid RF image-classifier feature vector."
        )

    index = list(model.classes_).index(1)

    score = float(
        model.predict_proba(features.reshape(1, -1))[0, index]
    )

    threshold = float(bundle.get("threshold", 0.50))

    if not np.isfinite(score) or not 0 <= score <= 1:
        raise RuntimeError("Invalid RF classifier score.")

    return score, threshold, bool(score >= threshold)


def predict_random_forest_localization(
    original_image,
    resources,
):
    module = resources["localizer_module"]

    gray_image = ImageOps.exif_transpose(
        original_image
    ).convert("L")

    square, (x0, y0, x1, y1) = module.rf_code.letterbox(
        gray_image,
        int(module.SIZE),
    )

    gray = np.asarray(square, dtype=np.uint8)

    content = np.zeros(
        (module.SIZE, module.SIZE),
        dtype=bool,
    )

    content[y0:y1, x0:x1] = True

    context = module.prepare_context(gray)

    probability = module.predict_map(
        resources["localizer"],
        context,
        content,
    ).astype(np.float32, copy=False)

    if probability.shape != (192, 192) or not np.isfinite(probability).all():
        raise RuntimeError(
            "V3 probability-map shape or values are invalid."
        )

    probability[~content] = 0.0

    return gray, content, np.clip(probability, 0.0, 1.0)


# ============================================================
# 14. VISUALIZATION FUNCTIONS
# ============================================================

def create_raw_probability_heatmap(
    probability_map: np.ndarray,
) -> Image.Image:

    if probability_map.ndim != 2:
        raise ValueError(
            "Probability map must be two-dimensional."
        )

    figure, axis = plt.subplots(figsize=(6, 5))

    image = axis.imshow(
        probability_map,
        cmap="magma",
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )

    axis.set_title("Segmentation probability (0–1)")
    axis.axis("off")

    colorbar = figure.colorbar(
        image,
        ax=axis,
        fraction=0.046,
        pad=0.04,
    )

    colorbar.set_label("Predicted probability")
    figure.tight_layout()

    buffer = io.BytesIO()

    try:
        figure.savefig(
            buffer,
            format="png",
            dpi=140,
            bbox_inches="tight",
        )

        buffer.seek(0)

        with Image.open(buffer) as output:
            return output.convert("RGB")

    finally:
        plt.close(figure)
        buffer.close()


def create_heatmap_overlay(
    image: Image.Image,
    probability_map: np.ndarray,
    color_map: str = "magma",
    alpha: float = 0.42,
) -> Image.Image:

    image = image.convert("RGB")

    if probability_map.shape != (image.height, image.width):
        raise ValueError(
            "Probability map and image dimensions differ."
        )

    base = np.asarray(
        image,
        dtype=np.float32,
    ) / 255.0

    heatmap = np.clip(probability_map, 0.0, 1.0)
    colors = plt.get_cmap(color_map)(heatmap)[..., :3]

    overlay = (1.0 - alpha) * base + alpha * colors
    overlay = np.clip(overlay, 0.0, 1.0)

    return Image.fromarray(
        (overlay * 255).astype(np.uint8)
    )


def create_binary_mask(
    probability_map: np.ndarray,
    threshold: float,
) -> np.ndarray:

    return probability_map >= threshold


def create_mask_overlay(
    image: Image.Image,
    binary_mask: np.ndarray,
    alpha: float = 0.42,
) -> Image.Image:

    image = image.convert("RGB")

    if binary_mask.shape != (image.height, image.width):
        raise ValueError(
            "Binary mask and X-ray dimensions differ."
        )

    base = np.asarray(
        image,
        dtype=np.float32,
    ).copy()

    red = np.zeros_like(base)
    red[..., 0] = 255.0

    base[binary_mask] = (
        (1.0 - alpha) * base[binary_mask]
        + alpha * red[binary_mask]
    )

    return Image.fromarray(
        np.clip(base, 0, 255).astype(np.uint8)
    )


def create_binary_mask_image(
    binary_mask: np.ndarray,
) -> Image.Image:

    return Image.fromarray(
        binary_mask.astype(np.uint8) * 255
    )


# ============================================================
# 15. GROQ SETTINGS AND AUTOMATIC ANATOMY ESTIMATION
# ============================================================

GROQ_DEFAULT_MODEL = "qwen/qwen3.8-27b"
GROQ_MAX_HISTORY_MESSAGES = 6
GROQ_MAX_IMAGE_EDGE = 1280

def get_groq_setting(
    name: str,
    default: str = "",
) -> str:

    value = os.getenv(name, "").strip()

    if value:
        return value

    try:
        value = str(st.secrets.get(name, "")).strip()
    except Exception:
        value = ""

    return value or default


def get_groq_api_key() -> str:
    return get_groq_setting("GROQ_API_KEY", "")


def get_groq_model_name() -> str:
    return get_groq_setting(
        "GROQ_VISION_MODEL",
        GROQ_DEFAULT_MODEL,
    )


ANATOMICAL_REGION_CHOICES = [
    "Hand / fingers",
    "Wrist",
    "Forearm",
    "Elbow",
    "Upper arm / shoulder",
    "Clavicle / collarbone",
    "Ribs / chest",
    "Spine / back / neck",
    "Pelvis / hip",
    "Thigh / femur",
    "Knee",
    "Lower leg / tibia / fibula",
    "Ankle",
    "Foot / toes",
    "Multiple sites / other",
    "Unclear / cannot determine",
]


def estimate_anatomical_region_from_xray(
    original_image: Image.Image,
) -> dict[str, Any]:

    """
    Estimate the visible anatomical region using Groq Vision.

    This is an unverified visual estimate, not a radiology finding.
    """

    api_key = get_groq_api_key()

    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not configured. Add it to "
            ".streamlit/secrets.toml."
        )

    try:
        from groq import Groq
    except ImportError as error:
        raise RuntimeError(
            "Groq SDK is missing. Run: python -m pip install groq"
        ) from error

    image = ImageOps.exif_transpose(
        original_image
    ).convert("RGB")

    image.thumbnail(
        (1280, 1280),
        Image.Resampling.LANCZOS,
    )

    buffer = io.BytesIO()

    image.save(
        buffer,
        format="JPEG",
        quality=88,
        optimize=True,
    )

    image_data = base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")

    image_uri = f"data:image/jpeg;base64,{image_data}"

    system_prompt = (
        "You are an image-anatomy assistant for a research prototype. "
        "Your only task is to estimate which anatomical region is visible "
        "in the supplied radiograph. You are NOT a radiologist and must NOT "
        "diagnose a fracture, describe fracture presence/severity, infer "
        "treatment, or give medical advice. Use only one of the allowed "
        "anatomical_region values supplied in the user prompt. If the image "
        "is not clearly a radiograph, is cropped/obscured, contains several "
        "regions, or you are unsure, choose 'Unclear / cannot determine' "
        "or 'Multiple sites / other'. Confidence is a subjective visual "
        "estimate, not calibrated probability. Do not guess laterality. "
        "Return valid JSON only."
    )

    user_prompt = f"""Inspect the original X-ray image and estimate the dominant visible anatomical region, not whether a fracture exists.

Allowed anatomical_region values: {json.dumps(ANATOMICAL_REGION_CHOICES)}

Return exactly this JSON structure:
{{
  "is_recognizable_xray": true,
  "anatomical_region": "Wrist",
  "confidence_percent": 75,
  "view": "AP / PA / lateral / oblique / multiple / unknown",
  "laterality": "left / right / not clear / not applicable",
  "visual_basis": "Brief description of visible anatomy only",
  "alternatives": ["Forearm"],
  "needs_human_confirmation": true
}}

Do not claim that any fracture is present or absent. If the body area cannot be confidently identified, use 'Unclear / cannot determine'."""

    client = Groq(
        api_key=api_key,
        timeout=75.0,
        max_retries=1,
    )

    response = client.chat.completions.create(
        model=get_groq_model_name(),
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": user_prompt,
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_uri,
                        },
                    },
                ],
            },
        ],
        temperature=0.0,
        max_completion_tokens=350,
        response_format={"type": "json_object"},
        stream=False,
    )

    raw = response.choices[0].message.content

    if not raw or not str(raw).strip():
        raise RuntimeError(
            "Vision model returned an empty anatomical estimate."
        )

    try:
        data = json.loads(str(raw))
    except json.JSONDecodeError as error:
        raise RuntimeError(
            "Vision model did not return valid JSON. Please retry."
        ) from error

    region = str(
        data.get("anatomical_region", "")
    ).strip()

    if region not in ANATOMICAL_REGION_CHOICES:
        region = "Unclear / cannot determine"

    try:
        confidence = int(
            float(data.get("confidence_percent", 0))
        )
    except (TypeError, ValueError):
        confidence = 0

    confidence = max(0, min(100, confidence))

    alternatives = data.get("alternatives", [])

    if not isinstance(alternatives, list):
        alternatives = []

    alternatives = [
        str(item)
        for item in alternatives[:3]
        if str(item) in ANATOMICAL_REGION_CHOICES
    ]

    return {
        "is_recognizable_xray": bool(
            data.get("is_recognizable_xray", False)
        ),
        "anatomical_region": region,
        "confidence_percent": confidence,
        "view": str(data.get("view", "unknown"))[:80],
        "laterality": str(data.get("laterality", "not clear"))[:40],
        "visual_basis": str(data.get("visual_basis", ""))[:500],
        "alternatives": alternatives,
        "needs_human_confirmation": True,
        "model": get_groq_model_name(),
        "status": "UNVERIFIED_AI_ESTIMATE",
    }


# ============================================================
# 16. GROQ EVIDENCE BOARD AND COPILOT
# ============================================================

def create_copilot_evidence_board(
    original_image: Image.Image,
    gradcam_overlay: Image.Image | None,
    probability_overlay: Image.Image,
    mask_overlay: Image.Image,
    segmentation_threshold: float,
) -> Image.Image:

    canvas_width = 1280
    canvas_height = 960
    margin = 22
    gap = 18
    label_height = 42

    panel_width = (canvas_width - 2 * margin - gap) // 2
    panel_height = (canvas_height - 2 * margin - gap) // 2

    board = Image.new(
        "RGB",
        (canvas_width, canvas_height),
        (24, 27, 33),
    )

    draw = ImageDraw.Draw(board)

    panels = [
        ("1. Original X-ray", original_image),
        ("2. Classification Grad-CAM", gradcam_overlay),
        ("3. Segmentation probability overlay", probability_overlay),
        (
            f"4. Predicted mask overlay "
            f"(display cutoff {segmentation_threshold:.3f})",
            mask_overlay,
        ),
    ]

    positions = [
        (margin, margin),
        (margin + panel_width + gap, margin),
        (margin, margin + panel_height + gap),
        (
            margin + panel_width + gap,
            margin + panel_height + gap,
        ),
    ]

    for (label, image), (x, y) in zip(panels, positions):

        draw.rounded_rectangle(
            (
                x,
                y,
                x + panel_width,
                y + panel_height,
            ),
            radius=10,
            fill=(39, 43, 51),
            outline=(92, 99, 112),
            width=2,
        )

        draw.text(
            (x + 12, y + 12),
            label,
            fill=(245, 247, 250),
        )

        image_box = (
            x + 10,
            y + label_height,
            x + panel_width - 10,
            y + panel_height - 10,
        )

        if image is None:
            draw.text(
                (
                    image_box[0] + 18,
                    image_box[1] + 30,
                ),
                "Not generated for this case",
                fill=(230, 190, 120),
            )
            continue

        converted = image.convert("RGB")

        converted.thumbnail(
            (
                image_box[2] - image_box[0],
                image_box[3] - image_box[1],
            ),
            Image.Resampling.LANCZOS,
        )

        paste_x = image_box[0] + (
            image_box[2] - image_box[0] - converted.width
        ) // 2

        paste_y = image_box[1] + (
            image_box[3] - image_box[1] - converted.height
        ) // 2

        board.paste(converted, (paste_x, paste_y))

    return board


def image_to_groq_data_uri(image: Image.Image) -> str:

    converted = image.convert("RGB")

    converted.thumbnail(
        (GROQ_MAX_IMAGE_EDGE, GROQ_MAX_IMAGE_EDGE),
        Image.Resampling.LANCZOS,
    )

    buffer = io.BytesIO()

    converted.save(
        buffer,
        format="JPEG",
        quality=82,
        optimize=True,
    )

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")

    return f"data:image/jpeg;base64,{encoded}"


COPILOT_SYSTEM_PROMPT = """You are the FracAtlas Evidence Copilot, an educational assistant
inside an experimental bone-X-ray machine-learning research prototype.
You are not a radiologist, doctor, or diagnostic system.

STRICT RULES:
- Never confirm, diagnose, or rule out a fracture.
- Never invent a bone, body part, fracture type, displacement, or clinical finding.
- Treat all model scores, heatmaps, masks, and metrics as experimental model outputs,
  not clinical truth.
- The classifier is binary (fractured / non-fractured); it does not identify the
  anatomical bone or fracture type.
- Grad-CAM is a coarse explanation of areas influencing the classification score.
  It is not a fracture boundary and does not prove that an area is abnormal.
- The segmentation mask is a model-generated candidate region, not a verified
  fracture outline or radiologist annotation. The legacy segmenter's validation
  performance is modest; do not present it as precise clinical localization.
- A sigmoid score is not automatically a calibrated probability of disease.
- The independent Random Forest classifier and V3 patch localizer are experimental models, separate from GradNorm and DeepLabV3. V3 can highlight normal bone texture and miss lesions.
- Explain what the supplied outputs show, what they cannot establish, and why a
  qualified clinician/radiologist must interpret the original radiograph.
- Do not infer patient identity, age, sex, history, or personal details.
- Do not recommend treatment, medicine, dosage, exercises, or weight-bearing.
- If asked to identify the exact fracture site, explain that the current models do
  not provide reliable anatomical site classification.
Use plain language and concise headings. This is not a medical device."""


def call_groq_with_evidence(
    question: str,
    evidence: dict[str, Any],
    evidence_board: Image.Image,
    history: list[dict[str, str]] | None = None,
    max_completion_tokens: int = 550,
) -> str:

    api_key = get_groq_api_key()

    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not configured. Add it to "
            ".streamlit/secrets.toml and restart Streamlit."
        )

    try:
        from groq import Groq
    except ImportError as error:
        raise RuntimeError(
            "Groq SDK is missing. Run: python -m pip install groq"
        ) from error

    client = Groq(
        api_key=api_key,
        timeout=75.0,
        max_retries=1,
    )

    compact_evidence = json.dumps(
        evidence,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": COPILOT_SYSTEM_PROMPT,
        }
    ]

    if history:
        for item in history[-GROQ_MAX_HISTORY_MESSAGES:]:
            if item.get("role") in {"user", "assistant"}:
                text_content = str(item.get("content", ""))[:700]

                messages.append(
                    {
                        "role": item["role"],
                        "content": text_content,
                    }
                )

    user_content = [
        {
            "type": "text",
            "text": (
                "CASE MODEL OUTPUTS (research evidence only):\n"
                f"{compact_evidence}\n\n"
                "The attached image is a single 2x2 evidence board: original X-ray, "
                "classification Grad-CAM, segmentation probability overlay, and "
                "segmentation mask overlay. Some panels may be marked not generated. "
                "Do not infer the body part from this binary classifier.\n\n"
                f"USER QUESTION: {question[:1500]}"
            ),
        },
        {
            "type": "image_url",
            "image_url": {
                "url": image_to_groq_data_uri(evidence_board),
            },
        },
    ]

    messages.append(
        {
            "role": "user",
            "content": user_content,
        }
    )

    response = client.chat.completions.create(
        model=get_groq_model_name(),
        messages=messages,
        temperature=0.2,
        max_completion_tokens=max_completion_tokens,
        stream=False,
    )

    answer = response.choices[0].message.content

    if not answer or not str(answer).strip():
        raise RuntimeError("Groq returned an empty response.")

    return str(answer).strip()


def render_groq_copilot(
    *,
    case_id: str,
    evidence: dict[str, Any],
    evidence_board: Image.Image,
) -> None:

    st.divider()
    st.header("4. Fracture Evidence Copilot")

    st.caption(
        "Groq explains the supplied images and research-model outputs. "
        "It does not diagnose or identify the exact bone."
    )

    st.warning(
        "Privacy: after you give consent, the single merged evidence-board image "
        "and the compact model-output summary are sent to Groq. Use only "
        "de-identified images that you are authorized to share."
    )

    consent = st.checkbox(
        "I consent to sending this case's evidence-board image and model outputs to Groq.",
        key=f"fracatlas_groq_consent_{case_id}",
    )

    if not consent:
        st.caption("Enable consent to use the Evidence Copilot.")
        return

    if not get_groq_api_key():
        st.info(
            "Groq is not configured. Add GROQ_API_KEY to "
            ".streamlit/secrets.toml, then restart the app."
        )
        return

    with st.expander(
        "Preview the single image sent to Groq",
        expanded=False,
    ):
        st.image(
            evidence_board,
            caption="One 2x2 image containing the four evidence panels.",
            use_container_width=True,
        )

    history_key = f"fracatlas_groq_history_{case_id}"
    history = st.session_state.setdefault(history_key, [])

    generate = st.button(
        "Generate case explanation",
        type="primary",
        use_container_width=True,
        key=f"fracatlas_groq_generate_{case_id}",
    )

    if generate:

        initial_question = (
            "Explain this case in four short sections: (1) what is visibly shown, "
            "(2) what the classifier predicts, (3) what Grad-CAM and the "
            "segmentation outputs can and cannot tell us, and (4) key limitations. "
            "Do not diagnose or infer the anatomical site."
        )

        with st.spinner("Generating an evidence-grounded explanation..."):

            try:

                answer = call_groq_with_evidence(
                    initial_question,
                    evidence,
                    evidence_board,
                    history=[],
                    max_completion_tokens=550,
                )

                history[:] = [
                    {
                        "role": "user",
                        "content": "Generate the initial case explanation.",
                    },
                    {
                        "role": "assistant",
                        "content": answer,
                    },
                ]

            except Exception as error:

                error_text = str(error)

                if "413" in error_text or "tokens per minute" in error_text.lower():

                    st.error(
                        "Groq rejected this request because the current organization "
                        "token limit was reached. Wait for the limit window to reset "
                        "or retry later. The app sends one merged image per request."
                    )

                else:

                    st.error(
                        f"Could not generate the explanation: {error_text}"
                    )

    for message in history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input(
        "Ask about this case's score, Grad-CAM or mask...",
        key=f"fracatlas_groq_chat_{case_id}",
    )

    if prompt:

        prior_history = list(history)

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):

            with st.spinner("Reviewing the current case evidence..."):

                try:

                    answer = call_groq_with_evidence(
                        prompt,
                        evidence,
                        evidence_board,
                        history=prior_history,
                        max_completion_tokens=450,
                    )

                    st.markdown(answer)

                    history.append(
                        {
                            "role": "user",
                            "content": prompt[:700],
                        }
                    )

                    history.append(
                        {
                            "role": "assistant",
                            "content": answer[:4000],
                        }
                    )

                    del history[:-GROQ_MAX_HISTORY_MESSAGES]

                except Exception as error:

                    st.error(
                        f"Copilot request failed: {error}"
                    )

    if history and st.button(
        "Clear this case conversation",
        key=f"fracatlas_groq_clear_{case_id}",
    ):

        st.session_state[history_key] = []
        st.rerun()


# ============================================================
# 17. RECOVERY EDUCATION AND NUTRITION
# ============================================================

FRACTURE_SITE_OPTIONS = [
    "Not sure / not clinically confirmed",
    "Hand / fingers",
    "Wrist",
    "Forearm",
    "Elbow",
    "Upper arm / shoulder",
    "Clavicle / collarbone",
    "Ribs / chest",
    "Spine / back / neck",
    "Pelvis / hip",
    "Thigh / femur",
    "Knee",
    "Lower leg / tibia / fibula",
    "Ankle",
    "Foot / toes",
    "Multiple sites / other",
]

RECOVERY_SYSTEM_PROMPT = """You are a cautious fracture-recovery education assistant.
You are not a doctor and cannot diagnose, prescribe, or replace a treating clinician.
The body region provided may be an unverified estimate from a general-purpose vision
model. It is NOT a radiology finding and may be incorrect. Clearly call it an AI-estimated
region and advise verifying it against the radiology report or with a clinician.

Provide general educational information only. Explain what someone can ask their
orthopaedic clinician about for that body area. Do not give medication or supplement
doses, personalized exercises, rehabilitation protocols, weight-bearing instructions,
cast changes, surgery decisions, or exact healing timelines. These must come from the
treating clinician based on the actual fracture and treatment. Do not claim any food
cures a fracture. Give balanced nutrition examples adapted to diet preference, but
state that food supports general health and does not replace medical care. Include
warning signs that need urgent assessment. Be concise, plain, non-alarmist, and explicit
about uncertainty."""


def request_recovery_education(
    fracture_site: str,
    treatment_stage: str,
    diet_preference: str,
    region_source: str = "Unverified AI visual estimate",
) -> str:

    api_key = get_groq_api_key()

    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not configured in .streamlit/secrets.toml."
        )

    try:
        from groq import Groq
    except ImportError as error:
        raise RuntimeError(
            "Groq SDK is missing. Run: python -m pip install groq"
        ) from error

    client = Groq(
        api_key=api_key,
        timeout=60.0,
        max_retries=1,
    )

    user_text = f"""Generate a patient-friendly educational guide using these inputs:
Body region: {fracture_site}
Region source: {region_source}
Care stage selected by user: {treatment_stage}
Diet preference: {diet_preference}

The region is an AI visual estimate, not a confirmed finding. Start by stating that
the region must be checked against the official radiology report or confirmed by a
clinician. If it may be incorrect, advise the user not to rely on region-specific
content until it is confirmed.

Use these headings:
1. What this body area generally includes (briefly)
2. General protection and day-to-day safety points to discuss with the clinician
3. Questions to ask at the next appointment
4. Diet examples that fit the selected preference
5. Warning signs that should not be ignored
6. What this guide cannot determine

Do not assume the exact bone, fracture pattern, severity, surgery status, cast type,
or healing stage. Do not give patient-specific treatment, exercise, medication,
dosage, weight-bearing, or return-to-work/sport instructions."""

    response = client.chat.completions.create(
        model=get_groq_model_name(),
        messages=[
            {
                "role": "system",
                "content": RECOVERY_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": user_text,
            },
        ],
        temperature=0.2,
        max_completion_tokens=650,
        stream=False,
    )

    answer = response.choices[0].message.content

    if not answer or not str(answer).strip():
        raise RuntimeError("Groq returned an empty recovery guide.")

    return str(answer).strip()


def render_general_fracture_safety() -> None:

    st.subheader("Immediate safety and first aid")

    st.warning(
        "If a serious fracture is suspected, seek prompt medical assessment. "
        "Keep the injured area as still and supported as possible. Do not try to "
        "straighten a deformed limb or push exposed bone back into the wound. "
        "For an open injury, cover the wound with a clean dressing and get urgent "
        "medical help. Do not move someone with a possible spine, neck or pelvic "
        "injury unless there is immediate danger."
    )

    st.markdown(
        "**Get emergency help now** for severe bleeding, an open fracture, "
        "suspected spine/neck/pelvis injury, a cold/blue/pale or numb limb, "
        "rapidly worsening severe pain or swelling, new inability to move fingers "
        "or toes, or breathing difficulty/chest injury. Follow local emergency guidance."
    )

    with st.expander("If the clinician has applied a cast, splint or brace"):

        st.markdown(
            "- Keep a cast dry unless the treating team explicitly says otherwise.\n"
            "- Do not insert objects under a cast, scratch inside it, cut it, or alter it.\n"
            "- Do not put weight on the injured limb unless the clinician has clearly allowed it.\n"
            "- Follow the planned review appointments and the clinician's instructions.\n"
            "- Contact the treating service urgently for increasing pain, tightness, "
            "numbness, tingling, burning, marked swelling, colour change, or trouble "
            "moving the fingers/toes."
        )


def render_fracture_nutrition_guide(
    diet_preference: str,
) -> None:

    st.subheader("Food and nutrition during recovery")

    st.write(
        "No single food cures a fracture. A balanced diet with enough energy and "
        "protein, plus calcium, vitamin D and vitamin C sources, supports general "
        "health while the bone heals. Your clinician or dietitian can advise if "
        "your appetite, diet, kidney health, other conditions or medicines require "
        "individual adjustments."
    )

    if diet_preference == "Vegan":

        protein = (
            "Dal, beans, rajma, chickpeas, soy foods, tofu, nuts and seeds."
        )

        calcium = (
            "Calcium-fortified plant milk, calcium-set tofu, sesame and suitable leafy greens."
        )

    elif diet_preference == "Vegetarian":

        protein = (
            "Dal, beans, chickpeas, rajma, soy/tofu, paneer, milk, curd, nuts and seeds."
        )

        calcium = (
            "Milk, curd, paneer, calcium-set tofu, sesame and suitable leafy greens."
        )

    elif diet_preference == "Eggetarian":

        protein = (
            "Eggs, dal, beans, chickpeas, soy/tofu, milk, curd, nuts and seeds."
        )

        calcium = (
            "Milk, curd, paneer, calcium-set tofu and suitable leafy greens."
        )

    else:

        protein = (
            "Dal, beans, chickpeas, eggs, fish, chicken, dairy, soy/tofu, nuts and seeds."
        )

        calcium = (
            "Milk, curd, paneer, calcium-set tofu, suitable leafy greens and fish eaten with soft bones."
        )

    st.markdown(
        f"**Protein examples:** {protein}\n\n"
        f"**Calcium examples:** {calcium}\n\n"
        "**Vitamin C examples:** amla, guava, citrus fruits, tomatoes, bell peppers, "
        "broccoli and other fruits/vegetables.\n\n"
        "**Vitamin D examples:** oily fish, egg yolks, and foods fortified with "
        "vitamin D; check food labels. Safe sunlight exposure varies by person and "
        "location."
    )

    st.info(
        "Avoid smoking, vaping and other nicotine products because nicotine can "
        "interfere with bone healing. Avoid heavy alcohol use. Do not start high-dose "
        "calcium, vitamin D or other supplements unless your clinician recommends them."
    )


# ============================================================
# 18. FRACTURE RECOVERY GUIDE
# ============================================================

def render_fracture_recovery_guide(
    *,
    case_id: str,
    predicted_fracture: bool,
    classification_score: float,
    original_image: Image.Image,
    anatomy_estimate: dict[str, Any] | None,
    anatomy_error: str | None,
    anatomy_estimate_requested: bool,
) -> None:

    st.divider()
    st.header("5. Fracture Recovery & Safety Education")

    st.caption(
        "The anatomical region below is estimated from the X-ray by a general-purpose "
        "vision model. It is not a radiologist's finding and must be verified."
    )

    if predicted_fracture:
        st.warning(
            "The research classifier returned a fracture-positive output. This is "
            "not a confirmed fracture. A qualified clinician must assess the image."
        )
    else:
        st.info(
            "The research classifier returned a non-fracture output. This does not "
            "rule out a fracture when symptoms or clinical concern are present."
        )

    render_general_fracture_safety()

    st.subheader("Automatic anatomical-region estimate")

    st.write(
        "With your permission, the original X-ray is sent to the configured Groq "
        "vision model to estimate which body region is visible. This is separate "
        "from the binary fracture classifier. It does not detect or confirm a "
        "fracture and it is not a validated medical anatomical classifier."
    )

    st.warning(
        "Important: an AI model can confuse nearby anatomy, especially on cropped, "
        "rotated, low-quality or unusual views. Treat the result as a suggestion, "
        "not a diagnosis. Check it against the radiology report or ask a clinician."
    )

    estimate = anatomy_estimate
    estimate_error = anatomy_error

    if not anatomy_estimate_requested:
        st.info(
            "Automatic estimation was not requested. Enable the Groq Vision consent "
            "above the Analyze button and analyze the image to estimate its body region."
        )

    if estimate_error:
        st.error(
            f"Anatomical analysis failed: {estimate_error}"
        )

    elif estimate:

        region = estimate["anatomical_region"]
        confidence = estimate["confidence_percent"]

        if (
            estimate["is_recognizable_xray"]
            and region != "Unclear / cannot determine"
            and confidence >= 60
        ):
            st.success(
                f"AI-estimated body region: {region}"
            )
        else:
            st.warning(
                "The AI could not confidently identify one anatomical region. "
                f"Suggested result: {region}."
            )

        metric_col1, metric_col2, metric_col3 = st.columns(3)

        metric_col1.metric(
            "Model's subjective confidence",
            f"{confidence}%",
        )

        metric_col2.metric(
            "Estimated view",
            estimate["view"],
        )

        metric_col3.metric(
            "Laterality",
            estimate["laterality"],
        )

        st.caption(
            "Confidence is generated by the vision model and is not calibrated, "
            "clinically validated, or a probability that the identification is correct."
        )

        if estimate.get("visual_basis"):
            st.write(
                "**Visual basis reported by the model:** "
                + estimate["visual_basis"]
            )

        if estimate.get("alternatives"):
            st.write(
                "**Other possible regions:** "
                + ", ".join(estimate["alternatives"])
            )

        st.caption(
            "Status: UNVERIFIED AI ESTIMATE — verify with the official report."
        )

    st.subheader("Recovery education preferences")

    diet = st.selectbox(
        "Diet preference",
        [
            "No preference",
            "Vegetarian",
            "Vegan",
            "Eggetarian",
            "Non-vegetarian",
        ],
        key=f"fracatlas_recovery_diet_{case_id}",
    )

    stage = st.selectbox(
        "Current care stage",
        [
            "Not yet assessed / awaiting medical review",
            "Recently diagnosed / early care",
            "In a cast, splint or brace",
            "After surgery",
            "Follow-up / healing phase",
            "Returning to activity only after clinician clearance",
        ],
        key=f"fracatlas_recovery_stage_{case_id}",
    )

    render_fracture_nutrition_guide(diet)

    if estimate:
        default_region = estimate["anatomical_region"]
    else:
        default_region = "Unclear / cannot determine"

    override = st.checkbox(
        "The AI estimate does not match the radiology report; I want to choose the region manually.",
        key=f"fracatlas_recovery_override_{case_id}",
    )

    if override:

        selected_region = st.selectbox(
            "Choose the region written in the radiology report",
            ANATOMICAL_REGION_CHOICES,
            key=f"fracatlas_recovery_manual_region_{case_id}",
        )

        region_source = (
            "User-selected from radiology report "
            "(not independently verified by this app)"
        )

    else:

        selected_region = default_region

        region_source = (
            "Unverified AI visual estimate from the uploaded X-ray"
        )

    st.info(
        "The recovery guide sends only the selected region, care stage and diet "
        "preference as text to Groq. It does not send the X-ray a second time."
    )

    recovery_consent = st.checkbox(
        "I consent to sending these text selections to Groq to generate general educational information.",
        key=f"fracatlas_recovery_consent_{case_id}",
    )

    generate_guide = st.button(
        "Generate recovery education for this region",
        type="primary",
        use_container_width=True,
        key=f"fracatlas_recovery_generate_{case_id}",
    )

    if generate_guide:

        if not recovery_consent:

            st.warning(
                "Enable consent before sending the text selections to Groq."
            )

        elif selected_region == "Unclear / cannot determine":

            st.warning(
                "The body region is unclear. Use the manual override and select "
                "the region stated in the radiology report, or ask a clinician."
            )

        else:

            with st.spinner(
                "Preparing general, non-prescriptive education..."
            ):

                try:

                    guide = request_recovery_education(
                        fracture_site=selected_region,
                        treatment_stage=stage,
                        diet_preference=diet,
                        region_source=region_source,
                    )

                    st.session_state[
                        f"fracatlas_recovery_guide_{case_id}"
                    ] = guide

                except Exception as error:

                    st.error(
                        f"Could not generate the education guide: {error}"
                    )

    saved_guide = st.session_state.get(
        f"fracatlas_recovery_guide_{case_id}"
    )

    if saved_guide:

        st.markdown(
            "### Educational guide for the estimated region"
        )

        st.markdown(saved_guide)

        st.download_button(
            "Download recovery education guide",
            data=saved_guide.encode("utf-8"),
            file_name="fracture_recovery_education.txt",
            mime="text/plain",
            key=f"fracatlas_recovery_download_{case_id}",
            use_container_width=True,
        )

    st.markdown(
        "**Trusted reading:** "
        "[MedlinePlus — Fractures](https://medlineplus.gov/fractures.html) · "
        "[NHS — Broken arm or wrist](https://www.nhs.uk/conditions/broken-arm-or-wrist/) · "
        "[AAOS — Care of casts and splints](https://orthoinfo.aaos.org/en/recovery/care-of-casts-and-splints/) · "
        "[NIH — Calcium](https://ods.od.nih.gov/factsheets/Calcium-Consumer/) · "
        "[NIH — Vitamin D](https://ods.od.nih.gov/factsheets/VitaminD-Consumer/) · "
        "[NIH — Vitamin C](https://ods.od.nih.gov/factsheets/VitaminC-Consumer/)"
    )


# ============================================================
# 19. PAGE STYLING
# ============================================================

st.markdown(
    """
    <style>
    .main-title {
        text-align: center;
        padding-top: 12px;
        padding-bottom: 2px;
    }

    .subtitle {
        text-align: center;
        color: #9CA3AF;
        font-size: 16px;
        margin-bottom: 18px;
    }

    div[data-testid="stMetric"] {
        background: rgba(120, 120, 120, 0.07);
        border: 1px solid rgba(128, 128, 128, 0.18);
        padding: 12px;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="main-title">
        <h1>🦴 FracAtlas Bone Fracture AI</h1>
    </div>
    <div class="subtitle">
        Multi-model fracture research: classification, explainability and
        experimental candidate-region localization
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()


# ============================================================
# 20. SIDEBAR
# ============================================================

with st.sidebar:

    st.title("Model settings")

    st.markdown("**Classification model**")
    st.write("GradNorm MobileNetV3-Small — Seed 42")

    st.markdown("**Segmentation model**")
    st.write("DeepLabV3-MobileNetV3-Large — Stage 6.109")
    st.divider()
    st.markdown("**Independent Random Forest models**")
    st.write("Image classifier — 1,900 HOG/LBP/GLCM features")
    st.write("V3 localizer — 293 multi-scale features")

    st.divider()

    segmentation_threshold = st.slider(
        "Segmentation visualization cutoff",
        min_value=0.001,
        max_value=0.5,
        value=SEGMENTATION_DEFAULT_THRESHOLD,
        step=0.001,
        format="%.3f",
        help=(
            "The default 0.10 is a validation-derived candidate "
            "from the legacy Stage 6.124 analysis. It is adjustable "
            "for visualization and is not clinically validated."
        ),
    )

    st.caption(
        "Changing this cutoff changes only the displayed binary mask. "
        "It does not change the model or probability map."
    )

    st.divider()

    st.markdown("**Classification cutoff**")
    st.write("0.50 — default operating point")

    st.caption(
        "A new classifier threshold analysis has not yet been run."
    )

    st.divider()

    show_gradcam = st.checkbox(
        "Show fracture-positive Grad-CAM",
        value=True,
    )

    st.caption(
        "Grad-CAM is generated only when the classifier predicts "
        "Fractured. It is not a segmentation mask."
    )


# ============================================================
# 21. LOAD BOTH MODELS
# ============================================================

try:

    classification_model, classification_metadata = (
        load_classification_model()
    )

    segmentation_model, segmentation_metadata = (
        load_segmentation_model()
    )

    random_forest_resources = load_random_forest_models()
    random_forest_metadata = random_forest_resources["metadata"]

    st.success(
        "GradNorm, DeepLabV3 and both independent Random Forest models loaded."
    )

except Exception as error:

    st.error(
        f"Model loading failed: {error}"
    )

    st.exception(error)
    st.stop()


# ============================================================
# 22. VERIFIED MODEL INFORMATION
# ============================================================

with st.expander(
    "Verified model and experiment information",
    expanded=False,
):

    st.markdown("### GradNorm classification model")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Validation AUROC",
        f"{classification_metadata['validation_auroc']:.4f}",
    )

    col2.metric(
        "Validation AP",
        f"{classification_metadata['validation_ap']:.4f}",
    )

    col3.metric(
        "Best epoch",
        classification_metadata["best_epoch"],
    )

    st.code(
        classification_metadata["checkpoint_sha256"],
        language="text",
    )

    st.divider()

    st.markdown("### Legacy pixel-level segmentation model")

    legacy_metrics = segmentation_metadata["historical_validation"]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Historical validation Dice",
        f"{legacy_metrics['positive_mean_dice']:.4f}",
    )

    col2.metric(
        "Historical validation IoU",
        f"{legacy_metrics['positive_mean_iou']:.4f}",
    )

    col3.metric(
        "Candidate cutoff",
        f"{legacy_metrics['threshold']:.2f}",
    )

    st.code(
        segmentation_metadata["checkpoint_sha256"],
        language="text",
    )

    st.divider()
    st.markdown("### Independent Random Forest models")

    r1, r2, r3 = st.columns(3)
    r1.metric("RF classifier features", 1900)
    r2.metric("V3 localizer features", 293)
    r3.metric("V3 input resolution", "192 × 192")

    st.write(
        f"Classifier: {random_forest_metadata['classifier_model']} — "
        f"stored threshold {random_forest_metadata['classifier_threshold']:.2f}"
    )

    st.write(
        f"V3 localizer: {random_forest_metadata['localizer_model']} — "
        "display thresholds 0.725 and 0.825"
    )

    with st.expander("Random Forest checkpoint hashes"):
        st.code(random_forest_metadata["classifier_hash"])
        st.code(random_forest_metadata["localizer_hash"])

    st.warning(
        "The GradNorm, DeepLabV3 and Random Forest models were trained under separate experimental "
        "protocols and evaluated on different validation cohorts. "
        "Their outputs do not form a jointly trained or independently "
        "validated diagnostic system."
    )


# ============================================================
# 23. IMAGE UPLOAD AND ANATOMY CONSENT
# ============================================================

st.header("Upload an X-ray image")

st.write(
    "Upload a JPG, JPEG or PNG X-ray image for research-model analysis."
)

uploaded_file = st.file_uploader(
    "Choose X-ray image",
    type=["jpg", "jpeg", "png"],
    help=f"Maximum upload size: {MAX_UPLOAD_MB} MB.",
)

if uploaded_file is not None:

    anatomy_vision_consent = st.checkbox(
        "Allow Groq Vision to inspect this X-ray and estimate the visible body region.",
        value=False,
        key="fracatlas_anatomy_vision_consent",
        help=(
            "The original X-ray is sent to Groq only when you enable this option "
            "and press Analyze X-ray. The estimate is unverified and must be checked "
            "against the radiology report."
        ),
    )

else:

    anatomy_vision_consent = False


# ============================================================
# 24. PROCESS THE UPLOADED IMAGE
# ============================================================

if uploaded_file is not None:

    image_bytes = uploaded_file.getvalue()
    upload_hash = sha256_bytes(image_bytes)

    if len(image_bytes) > MAX_UPLOAD_MB * 1024 * 1024:

        st.error(
            f"Image exceeds the {MAX_UPLOAD_MB} MB upload limit."
        )

        st.stop()

    try:

        with Image.open(io.BytesIO(image_bytes)) as source:

            original_image = ImageOps.exif_transpose(
                source
            ).convert("RGB")

            original_image.load()

    except Exception as error:

        st.error(
            f"Could not decode the uploaded X-ray: {error}"
        )

        st.stop()

    st.subheader("Uploaded X-ray")

    image_col, details_col = st.columns([2, 1])

    with image_col:

        st.image(
            original_image,
            caption="Original EXIF-corrected X-ray",
            use_container_width=True,
        )

    with details_col:

        st.markdown("**Image details**")

        st.write(f"Width: {original_image.width} pixels")
        st.write(f"Height: {original_image.height} pixels")
        st.write(f"Format: {uploaded_file.type}")
        st.write(
            f"Size: {len(image_bytes) / (1024 * 1024):.2f} MB"
        )

    analyze_button = st.button(
        "Analyze X-ray",
        type="primary",
        use_container_width=True,
    )

    # ========================================================
    # 25. RUN CLASSIFICATION, SEGMENTATION AND ANATOMY ESTIMATION
    # ========================================================

    if analyze_button:

        try:

            with st.spinner(
                "Running classification and segmentation..."
            ):

                classifier_tensor, classifier_input = (
                    preprocess_classifier(original_image)
                )

                classification_score, classification_logit = (
                    predict_classification(
                        classification_model,
                        classifier_tensor,
                    )
                )

                predicted_fracture = (
                    classification_score >= CLASSIFICATION_THRESHOLD
                )

                gradcam = None
                gradcam_overlay = None
                gradcam_generated = False

                if show_gradcam and predicted_fracture:

                    gradcam = generate_positive_gradcam(
                        classification_model,
                        classifier_tensor,
                    )

                    gradcam_overlay = create_heatmap_overlay(
                        classifier_input,
                        gradcam,
                        color_map="jet",
                        alpha=0.42,
                    )

                    gradcam_generated = True

                segmentation_probability = predict_segmentation(
                    segmentation_model,
                    original_image,
                )

                rf_classifier_score, rf_classifier_threshold, rf_predicted_fracture = (
                    predict_random_forest_classification(
                        image_bytes,
                        uploaded_file.name,
                        random_forest_resources,
                    )
                )

                rf_localization_gray, rf_localization_content, rf_localization_probability = (
                    predict_random_forest_localization(
                        original_image,
                        random_forest_resources,
                    )
                )

                if segmentation_probability.shape != (
                    original_image.height,
                    original_image.width,
                ):
                    raise RuntimeError(
                        "Segmentation output coordinate mismatch."
                    )

                anatomy_estimate = None
                anatomy_error = None

                if anatomy_vision_consent:

                    with st.spinner(
                        "Groq Vision is estimating the visible anatomical region..."
                    ):

                        try:

                            anatomy_estimate = estimate_anatomical_region_from_xray(
                                original_image
                            )

                        except Exception as anatomy_exception:

                            anatomy_error = str(anatomy_exception)

                st.session_state["fracatlas_result"] = {
                    "upload_hash": upload_hash,
                    "original_image": original_image,
                    "classifier_input": classifier_input,
                    "classification_score": classification_score,
                    "classification_logit": classification_logit,
                    "predicted_fracture": predicted_fracture,
                    "gradcam": gradcam,
                    "gradcam_overlay": gradcam_overlay,
                    "gradcam_generated": gradcam_generated,
                    "segmentation_probability": segmentation_probability,
                    "rf_classifier_score": rf_classifier_score,
                    "rf_classifier_threshold": rf_classifier_threshold,
                    "rf_predicted_fracture": rf_predicted_fracture,
                    "rf_localization_gray": rf_localization_gray,
                    "rf_localization_content": rf_localization_content,
                    "rf_localization_probability": rf_localization_probability,
                    "anatomy_estimate": anatomy_estimate,
                    "anatomy_error": anatomy_error,
                    "anatomy_estimate_requested": anatomy_vision_consent,
                }

        except Exception as error:

            st.error(
                f"Analysis failed: {error}"
            )

            st.exception(error)
            st.stop()

    # ========================================================
    # 26. DISPLAY RESULTS
    # ========================================================

    result = st.session_state.get("fracatlas_result")

    if result is not None and result["upload_hash"] == upload_hash:

        st.divider()

        # ----------------------------------------------------
        # CLASSIFICATION
        # ----------------------------------------------------

        st.header("1. Fracture classification")

        score = float(result["classification_score"])
        predicted_fracture = bool(result["predicted_fracture"])

        score_col, threshold_col = st.columns(2)

        score_col.metric(
            "Fracture-class score",
            f"{score * 100:.2f}%",
        )

        threshold_col.metric(
            "Classification cutoff",
            f"{CLASSIFICATION_THRESHOLD * 100:.0f}%",
        )

        if predicted_fracture:
            st.error("MODEL PREDICTION: FRACTURED")
        else:
            st.success("MODEL PREDICTION: NON-FRACTURED")

        st.caption(
            "This is a sigmoid model score, not a clinically calibrated "
            "probability. The 0.50 cutoff is the default operating point."
        )

        # ----------------------------------------------------
        # GRAD-CAM
        # ----------------------------------------------------

        st.divider()
        st.header("Classification Grad-CAM")

        if predicted_fracture:

            if result["gradcam_overlay"] is not None:

                cam_col1, cam_col2 = st.columns(2)

                with cam_col1:
                    st.image(
                        result["classifier_input"],
                        caption="GradNorm model input",
                        use_container_width=True,
                    )

                with cam_col2:
                    st.image(
                        result["gradcam_overlay"],
                        caption="Grad-CAM for Fractured-class output",
                        use_container_width=True,
                    )

                st.caption(
                    "This heatmap explains regions influencing the "
                    "Fractured-class score. It is not a pixel-level "
                    "fracture mask."
                )

            else:

                st.info(
                    "Grad-CAM is disabled. Enable it in the sidebar "
                    "and click Analyze X-ray again."
                )

        else:

            st.info(
                "The classifier predicted Non-fractured. "
                "A fracture-positive Grad-CAM is not displayed."
            )

            st.caption(
                "This prevents a positive-class activation heatmap "
                "from being mistaken for a predicted fracture region."
            )

        # ----------------------------------------------------
        # SEGMENTATION
        # ----------------------------------------------------

        st.divider()

        st.header(
            "2. Pixel-level fracture-associated region segmentation"
        )

        st.write(
            "This independent prediction is generated by the "
            "legacy Stage 6.109 DeepLabV3-MobileNetV3-Large model."
        )

        probability_map = result["segmentation_probability"]

        binary_mask = create_binary_mask(
            probability_map,
            segmentation_threshold,
        )

        predicted_pixels = int(binary_mask.sum())
        total_pixels = int(binary_mask.size)

        predicted_area_percentage = (
            100.0 * predicted_pixels / total_pixels
            if total_pixels > 0
            else 0.0
        )

        maximum_probability = float(probability_map.max())
        mean_probability = float(probability_map.mean())

        percentile_99 = float(
            np.percentile(probability_map, 99)
        )

        stats1, stats2, stats3, stats4 = st.columns(4)

        stats1.metric(
            "Predicted mask pixels",
            f"{predicted_pixels:,}",
        )

        stats2.metric(
            "Highlighted image area",
            f"{predicted_area_percentage:.3f}%",
        )

        stats3.metric(
            "Maximum pixel probability",
            f"{maximum_probability:.4f}",
        )

        stats4.metric(
            "Mean pixel probability",
            f"{mean_probability:.4f}",
        )

        st.caption(
            f"Probability map dimensions: "
            f"{probability_map.shape[1]} × {probability_map.shape[0]} pixels. "
            f"Original image dimensions: "
            f"{original_image.width} × {original_image.height} pixels."
        )

        st.write(
            f"**99th-percentile pixel probability:** {percentile_99:.4f}"
        )

        st.write(
            f"**Current binary-mask cutoff:** {segmentation_threshold:.3f}"
        )

        if predicted_pixels == 0:

            st.warning(
                "No pixels crossed the current segmentation cutoff. "
                "The binary mask is empty. This may occur because the "
                "image is negative, because the segmentation model "
                "missed the region, or because its probabilities are "
                "below the selected cutoff."
            )

        # ----------------------------------------------------
        # SEGMENTATION DIAGNOSTICS
        # ----------------------------------------------------

        with st.expander(
            "Segmentation probability diagnostics",
            expanded=(predicted_pixels == 0),
        ):

            st.caption(
                "These tables inspect the existing probability map. They do not "
                "change the model, mask or threshold. A lower cutoff must not be "
                "selected without checking it against validation ground-truth masks."
            )

            percentile_levels = [
                0, 25, 50, 75, 90, 95, 99, 99.9, 100
            ]

            percentile_rows = [
                {
                    "Percentile": f"P{level:g}",
                    "Probability": float(
                        np.percentile(probability_map, level)
                    ),
                }
                for level in percentile_levels
            ]

            st.markdown("**Probability distribution**")
            st.table(percentile_rows)

            diagnostic_thresholds = sorted({
                0.001,
                0.005,
                0.010,
                0.020,
                0.050,
                0.075,
                0.100,
                0.150,
                0.200,
                0.300,
                float(segmentation_threshold),
            })

            threshold_rows = []

            for diagnostic_threshold in diagnostic_thresholds:

                diagnostic_pixels = int(
                    np.count_nonzero(
                        probability_map >= diagnostic_threshold
                    )
                )

                threshold_rows.append(
                    {
                        "Cutoff": diagnostic_threshold,
                        "Predicted pixels": diagnostic_pixels,
                        "Image area (%)": round(
                            100.0 * diagnostic_pixels / probability_map.size,
                            5,
                        ),
                        "Current cutoff": (
                            "Yes"
                            if abs(
                                diagnostic_threshold - segmentation_threshold
                            ) < 1e-9
                            else ""
                        ),
                    }
                )

            st.markdown(
                "**What-if cutoff comparison "
                "(diagnostic only; does not change the mask)**"
            )

            st.table(threshold_rows)

            if maximum_probability < 0.01:

                st.error(
                    "The maximum pixel score is below 0.01. The segmenter is "
                    "producing extremely weak scores for this image. Lowering the "
                    "display cutoff would be misleading; investigate preprocessing, "
                    "checkpoint provenance and segmentation-model quality."
                )

            elif np.percentile(probability_map, 99) < segmentation_threshold:

                st.warning(
                    "At least 99% of pixels are below the current cutoff. Review "
                    "the percentile and threshold tables. Do not lower the cutoff "
                    "for clinical-looking output without validation."
                )

        # ----------------------------------------------------
        # SEGMENTATION VISUALIZATION
        # ----------------------------------------------------

        probability_heatmap = create_raw_probability_heatmap(probability_map)

        probability_overlay = create_heatmap_overlay(
            original_image,
            probability_map,
            color_map="magma",
            alpha=0.42,
        )

        mask_overlay = create_mask_overlay(
            original_image,
            binary_mask,
            alpha=0.42,
        )

        binary_mask_image = create_binary_mask_image(binary_mask)

        st.subheader("Segmentation results")

        raw_col, overlay_col = st.columns(2)

        with raw_col:
            st.image(
                probability_heatmap,
                caption="Raw segmentation probability map (0–1)",
                use_container_width=True,
            )

        with overlay_col:
            st.image(
                probability_overlay,
                caption="Segmentation probabilities blended with X-ray",
                use_container_width=True,
            )

        mask_col1, mask_col2 = st.columns(2)

        with mask_col1:
            st.image(
                mask_overlay,
                caption="Predicted pixel-level mask overlay",
                use_container_width=True,
            )

        with mask_col2:
            st.image(
                binary_mask_image,
                caption="Binary predicted mask: white = predicted region",
                use_container_width=True,
            )

        # ----------------------------------------------------
        # MODEL AGREEMENT
        # ----------------------------------------------------

        st.divider()
        st.subheader("Classification and segmentation agreement")

        if predicted_fracture and predicted_pixels > 0:

            st.success(
                "The classifier predicts Fractured, and the "
                "independent segmenter predicts a non-empty region."
            )

        elif predicted_fracture and predicted_pixels == 0:

            st.warning(
                "MODEL DISAGREEMENT: The classifier predicts "
                "Fractured, but the segmentation model produced "
                "an empty mask at the current cutoff."
            )

        elif not predicted_fracture and predicted_pixels > 0:

            st.warning(
                "MODEL DISAGREEMENT: The classifier predicts "
                "Non-fractured, but the independent segmentation "
                "model produced a non-empty region. This may be "
                "a segmentation false positive."
            )

        else:

            st.info(
                "Both models produced negative-associated outputs "
                "at their current operating cutoffs. This does not "
                "establish that the image is clinically normal."
            )

        # ----------------------------------------------------
        # DOWNLOAD OUTPUTS
        # ----------------------------------------------------

        st.divider()
        st.subheader("Download segmentation outputs")

        download1, download2, download3 = st.columns(3)

        with download1:
            st.download_button(
                "Download binary mask",
                data=image_to_png_bytes(binary_mask_image),
                file_name="fracture_region_binary_mask.png",
                mime="image/png",
                use_container_width=True,
            )

        with download2:
            st.download_button(
                "Download mask overlay",
                data=image_to_png_bytes(mask_overlay),
                file_name="fracture_region_mask_overlay.png",
                mime="image/png",
                use_container_width=True,
            )

        with download3:
            st.download_button(
                "Download probability overlay",
                data=image_to_png_bytes(probability_overlay),
                file_name="fracture_probability_overlay.png",
                mime="image/png",
                use_container_width=True,
            )

        # ----------------------------------------------------
        # INDEPENDENT RANDOM FOREST MODELS
        # ----------------------------------------------------

        st.divider()
        st.header("3. Independent Random Forest research models")

        st.caption(
            "Additional models, separate from GradNorm and DeepLabV3; "
            "not jointly trained or clinically validated."
        )

        rf_score = float(result["rf_classifier_score"])
        rf_threshold = float(result["rf_classifier_threshold"])
        rf_prediction = bool(result["rf_predicted_fracture"])

        st.subheader("Random Forest image-level classification")

        a, b, c = st.columns(3)
        a.metric("RF fracture-class score", f"{rf_score * 100:.2f}%")
        b.metric("Saved RF threshold", f"{rf_threshold:.2f}")
        c.metric(
            "RF output",
            "Fractured" if rf_prediction else "Non-fractured"
        )

        st.caption(
            "Experimental model score; not a clinically calibrated probability."
        )

        if rf_prediction == predicted_fracture:
            st.info(
                "GradNorm and RF returned the same binary output. "
                "Agreement is not clinical confirmation."
            )
        else:
            st.warning(
                "GradNorm and RF disagree on this image. "
                "Both outputs remain experimental."
            )

        st.subheader(
            "V3 multi-scale Random Forest candidate-region localization"
        )

        st.warning(
            "Experimental candidate-region response. V3 can highlight normal "
            "bone texture and miss annotated fracture regions; it is not "
            "verified segmentation."
        )

        rf_gray_image = Image.fromarray(
            result["rf_localization_gray"],
            mode="L",
        ).convert("RGB")

        rf_content = result["rf_localization_content"]
        rf_probability_map = result["rf_localization_probability"]
        rf_valid = rf_probability_map[rf_content]

        rf_heat = create_heatmap_overlay(
            rf_gray_image,
            rf_probability_map,
            color_map="turbo",
            alpha=0.48,
        )

        rf_mask_725 = (
            (rf_probability_map >= RF_LOCALIZATION_THRESHOLD_SENSITIVE)
            & rf_content
        )

        rf_mask_825 = (
            (rf_probability_map >= RF_LOCALIZATION_THRESHOLD_CONSERVATIVE)
            & rf_content
        )

        rf_overlay_725 = create_mask_overlay(
            rf_gray_image,
            rf_mask_725,
            alpha=0.62,
        )

        rf_overlay_825 = create_mask_overlay(
            rf_gray_image,
            rf_mask_825,
            alpha=0.62,
        )

        rf_area_725 = (
            100.0 * int(rf_mask_725.sum())
            / max(int(rf_content.sum()), 1)
        )

        rf_area_825 = (
            100.0 * int(rf_mask_825.sum())
            / max(int(rf_content.sum()), 1)
        )

        x, y, z = st.columns(3)

        x.metric(
            "Maximum V3 response",
            f"{float(rf_valid.max()):.4f}",
        )

        y.metric(
            "Highlighted area at 0.725",
            f"{rf_area_725:.3f}%",
        )

        z.metric(
            "Highlighted area at 0.825",
            f"{rf_area_825:.3f}%",
        )

        panels = st.columns(4)

        for col, image, caption in zip(
            panels,
            [rf_gray_image, rf_heat, rf_overlay_725, rf_overlay_825],
            [
                "V3 aligned grayscale input",
                "Continuous V3 probability heatmap",
                "Sensitive view — 0.725",
                "Conservative view — 0.825",
            ],
        ):
            col.image(
                image,
                caption=caption,
                use_container_width=True,
            )

        st.caption(
            "V3 views are shown at the 192 × 192 letterboxed model resolution; "
            "black padding is excluded from area calculations."
        )

        d1, d2, d3 = st.columns(3)

        d1.download_button(
            "Download V3 heatmap",
            image_to_png_bytes(rf_heat),
            "rf_v3_probability_overlay.png",
            "image/png",
            use_container_width=True,
        )

        d2.download_button(
            "Download V3 mask 0.725",
            image_to_png_bytes(create_binary_mask_image(rf_mask_725)),
            "rf_v3_mask_0725.png",
            "image/png",
            use_container_width=True,
        )

        d3.download_button(
            "Download V3 mask 0.825",
            image_to_png_bytes(create_binary_mask_image(rf_mask_825)),
            "rf_v3_mask_0825.png",
            "image/png",
            use_container_width=True,
        )

        # ----------------------------------------------------
        # TECHNICAL DETAILS
        # ----------------------------------------------------

        with st.expander("Technical prediction details"):

            st.markdown("### GradNorm classification model")

            st.json(
                {
                    "model": classification_metadata["model"],
                    "protocol": classification_metadata["protocol"],
                    "seed": classification_metadata["seed"],
                    "best_epoch": classification_metadata["best_epoch"],
                    "fracture_score": score,
                    "raw_classification_logit": result["classification_logit"],
                    "classification_cutoff": CLASSIFICATION_THRESHOLD,
                    "predicted_class": (
                        "Fractured"
                        if predicted_fracture
                        else "Non-fractured"
                    ),
                    "checkpoint_sha256": classification_metadata["checkpoint_sha256"],
                }
            )

            st.markdown("### Legacy segmentation model")

            st.json(
                {
                    "model": segmentation_metadata["model"],
                    "stage": segmentation_metadata["stage"],
                    "seed": segmentation_metadata["seed"],
                    "checkpoint_epoch": segmentation_metadata["checkpoint_epoch"],
                    "input_resolution": segmentation_metadata["input_resolution"],
                    "output_dimensions": [
                        int(probability_map.shape[1]),
                        int(probability_map.shape[0]),
                    ],
                    "visualization_cutoff": segmentation_threshold,
                    "maximum_probability": maximum_probability,
                    "mean_probability": mean_probability,
                    "percentile_99": percentile_99,
                    "predicted_pixels": predicted_pixels,
                    "predicted_area_percentage": predicted_area_percentage,
                    "checkpoint_sha256": segmentation_metadata["checkpoint_sha256"],
                }
            )

            st.markdown("### Independent Random Forest models")

            st.json({
                "classifier_model": random_forest_metadata["classifier_model"],
                "classifier_features": 1900,
                "classifier_score": rf_score,
                "classifier_threshold": rf_threshold,
                "classifier_output": "Fractured" if rf_prediction else "Non-fractured",
                "classifier_checkpoint_sha256": random_forest_metadata["classifier_hash"],
                "localizer_model": random_forest_metadata["localizer_model"],
                "localizer_features": 293,
                "localizer_sensitive_threshold": 0.725,
                "localizer_conservative_threshold": 0.825,
                "localizer_max_probability": float(rf_valid.max()),
                "localizer_area_percent_0725": rf_area_725,
                "localizer_area_percent_0825": rf_area_825,
                "localizer_checkpoint_sha256": random_forest_metadata["localizer_hash"],
            })

        # ----------------------------------------------------
        # GROQ EVIDENCE COPILOT
        # ----------------------------------------------------

        evidence_board = create_copilot_evidence_board(
            original_image=original_image,
            gradcam_overlay=result["gradcam_overlay"],
            probability_overlay=probability_overlay,
            mask_overlay=mask_overlay,
            segmentation_threshold=segmentation_threshold,
        )

        copilot_evidence = {
            "model_prediction": (
                "Fractured"
                if predicted_fracture
                else "Non-fractured"
            ),
            "classification_score_not_calibrated": round(score, 6),
            "classification_cutoff": CLASSIFICATION_THRESHOLD,
            "classification_model": classification_metadata["model"],
            "classification_validation_auroc": round(
                classification_metadata["validation_auroc"],
                6,
            ),
            "classification_validation_ap": round(
                classification_metadata["validation_ap"],
                6,
            ),
            "gradcam_generated": result["gradcam_generated"],
            "independent_rf_classifier": random_forest_metadata["classifier_model"],
            "rf_classifier_score_not_calibrated": round(rf_score, 6),
            "rf_classifier_threshold": rf_threshold,
            "rf_classifier_prediction": "Fractured" if rf_prediction else "Non-fractured",
            "rf_v3_localizer": random_forest_metadata["localizer_model"],
            "rf_v3_threshold_sensitive": 0.725,
            "rf_v3_threshold_conservative": 0.825,
            "rf_v3_max_probability": round(float(rf_valid.max()), 6),
            "rf_v3_area_percent_0725": round(rf_area_725, 6),
            "rf_v3_area_percent_0825": round(rf_area_825, 6),
            "segmentation_model": segmentation_metadata["model"],
            "segmentation_stage": segmentation_metadata["stage"],
            "segmentation_display_cutoff": segmentation_threshold,
            "segmentation_max_probability": round(maximum_probability, 6),
            "segmentation_mean_probability": round(mean_probability, 6),
            "segmentation_percentile_99": round(percentile_99, 6),
            "segmentation_predicted_pixels": predicted_pixels,
            "segmentation_probability_p99": round(
                float(np.percentile(probability_map, 99)),
                6,
            ),
            "segmentation_probability_max": round(
                float(np.max(probability_map)),
                6,
            ),
            "segmentation_predicted_area_percent": round(
                predicted_area_percentage,
                6,
            ),
            "legacy_segmentation_validation_positive_mean_dice": round(
                segmentation_metadata["historical_validation"][
                    "positive_mean_dice"
                ],
                6,
            ),
            "legacy_segmentation_validation_positive_mean_iou": round(
                segmentation_metadata["historical_validation"][
                    "positive_mean_iou"
                ],
                6,
            ),
            "important_limitations": [
                "Binary classifier only; it does not classify anatomical sites.",
                "Groq vision region estimate is unvalidated and may be wrong.",
                "Grad-CAM is not a fracture boundary.",
                "Legacy segmentation is a candidate region, not ground truth.",
                "GradNorm, DeepLabV3, RF classifier and V3 RF localizer are separate research models.",
                "V3 RF localization may highlight normal bone texture and may miss lesions.",
                "Research outputs are not clinical diagnosis.",
            ],
        }

        render_groq_copilot(
            case_id=upload_hash,
            evidence=copilot_evidence,
            evidence_board=evidence_board,
        )

        # ----------------------------------------------------
        # FRACTURE RECOVERY AND SAFETY EDUCATION
        # ----------------------------------------------------

        render_fracture_recovery_guide(
            case_id=upload_hash,
            predicted_fracture=predicted_fracture,
            classification_score=score,
            original_image=original_image,
            anatomy_estimate=result.get("anatomy_estimate"),
            anatomy_error=result.get("anatomy_error"),
            anatomy_estimate_requested=result.get(
                "anatomy_estimate_requested",
                False,
            ),
        )

else:

    st.info(
        "Upload an X-ray image and click Analyze X-ray to begin."
    )


# ============================================================
# 27. RESEARCH AND MEDICAL DISCLAIMER
# ============================================================

st.divider()
st.header("Research limitations and medical disclaimer")

st.warning(
    """
    This application is an experimental research and educational
    prototype. It is not a medical device and must not be used to
    diagnose, rule out fractures, or make clinical treatment decisions.

    Classification and segmentation are produced by multiple separately
    trained models with different experimental protocols and validation
    cohorts. GradNorm, DeepLabV3, image-level Random Forest classifier and
    V3 Random Forest localizer are independent research models. They do not
    form a jointly trained or independently validated diagnostic system.

    The segmentation model predicts fracture-associated regions.
    It does not guarantee exact fracture boundaries or clinical
    correctness. False-positive and missed regions are possible.

    Grad-CAM is a classification explanation, not a segmentation
    mask or clinical annotation. The V3 Random Forest heatmap is an experimental
    candidate-region response and can highlight normal bone texture or miss lesions.
    The optional Groq vision feature only estimates the visible anatomical region;
    it is not clinically validated and must be checked against the radiology report.

    All clinical decisions require qualified healthcare professionals
    and appropriate imaging assessment.
    """
)

st.caption(
    "FracAtlas Bone Fracture AI | "
    "GradNorm classification — Seed 42 | "
    "DeepLabV3 Stage 6.109 | Independent RF classifier + V3 RF localizer"
)