from __future__ import annotations

import base64
import hashlib
import importlib
import io
import json
import os
import sys
from datetime import datetime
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
# APPLICATION AND MODEL CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="FracAtlas | X-ray review",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

ROOT = Path(__file__).resolve().parent
CODE_ROOT = ROOT / "code"

if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from models.multitask_architecture_v1 import MobileNetV3SmallMultiTask384

DEVICE = torch.device("cpu")
CPU_THREADS = 8
MAX_UPLOAD_MB = 15

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ============================================================
# GRADNORM CLASSIFICATION MODEL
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
# LEGACY DEEPLAB SEGMENTATION MODEL
# ============================================================

SEGMENTATION_STAGE = "6.109"
SEGMENTATION_SEED = 6109

SEGMENTATION_INPUT_SIZE = 384
SEGMENTATION_THRESHOLD = 0.10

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

SEGMENTATION_CHECKPOINT = (
    SEGMENTATION_DIR / "best_validation_checkpoint.pt"
)

SEGMENTATION_SUMMARY = (
    SEGMENTATION_DIR / "training_summary.json"
)


# ============================================================
# RANDOM FOREST MODELS
# ============================================================

RF_SCRIPTS_DIR = CODE_ROOT / "scripts"

RF_CLASSIFIER_CHECKPOINT = (
    ROOT
    / "results/experiments/random_forest_hog_lbp_glcm_v1"
    / "random_forest_model.joblib"
)

RF_LOCALIZER_CHECKPOINT = (
    ROOT
    / "results/experiments"
    / "rf_patch_localizer_v3_hard_negative_20261113_211429_340453"
    / "rf_patch_localizer_v3.joblib"
)

RF_THRESHOLD_SENSITIVE = 0.725
RF_THRESHOLD_CONSERVATIVE = 0.825


# ============================================================
# GROQ CONFIGURATION
# ============================================================

GROQ_DEFAULT_MODEL = "qwen/qwen3.8-27b"
GROQ_MAX_IMAGE_EDGE = 1280
GROQ_HISTORY_LIMIT = 6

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


# ============================================================
# UTILITIES
# ============================================================

def configure_cpu() -> None:

    if torch.cuda.is_available():
        raise RuntimeError(
            "This application is configured for CPU-only inference."
        )

    torch.set_num_threads(CPU_THREADS)


def sha256_file(path: Path) -> str:

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:

    return hashlib.sha256(data).hexdigest()


def image_to_png_bytes(image: Image.Image) -> bytes:

    buffer = io.BytesIO()

    image.save(
        buffer,
        format="PNG",
    )

    return buffer.getvalue()


def get_setting(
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

    return get_setting("GROQ_API_KEY")


def get_groq_model_name() -> str:

    return get_setting(
        "GROQ_VISION_MODEL",
        GROQ_DEFAULT_MODEL,
    )


def get_groq_client():

    if not get_groq_api_key():
        raise RuntimeError(
            "Groq is not configured. Add GROQ_API_KEY to .streamlit/secrets.toml."
        )

    try:
        from groq import Groq

    except ImportError as exc:
        raise RuntimeError(
            "Groq SDK is missing. Install it with: python -m pip install groq"
        ) from exc

    return Groq(
        api_key=get_groq_api_key(),
        timeout=75.0,
        max_retries=1,
    )


def image_to_groq_data_uri(
    image: Image.Image,
) -> str:

    image = image.convert("RGB")

    image.thumbnail(
        (GROQ_MAX_IMAGE_EDGE, GROQ_MAX_IMAGE_EDGE),
        Image.Resampling.LANCZOS,
    )

    buffer = io.BytesIO()

    image.save(
        buffer,
        format="JPEG",
        quality=84,
        optimize=True,
    )

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")

    return f"data:image/jpeg;base64,{encoded}"


# ============================================================
# MODEL LOADING AND CHECKPOINT VERIFICATION
# ============================================================

@st.cache_resource(show_spinner="Loading fracture classification model...")
def load_classification_model():

    configure_cpu()

    if not GRADNORM_CHECKPOINT.is_file():
        raise FileNotFoundError(GRADNORM_CHECKPOINT)

    if not GRADNORM_SUMMARY.is_file():
        raise FileNotFoundError(GRADNORM_SUMMARY)

    with GRADNORM_SUMMARY.open(
        "r",
        encoding="utf-8",
    ) as handle:
        summary = json.load(handle)

    checks = [
        (
            summary.get("status") == "COMPLETED",
            "GradNorm run is not completed.",
        ),
        (
            int(summary.get("seed", -1)) == GRADNORM_SEED,
            "GradNorm seed mismatch.",
        ),
        (
            summary.get("run_name") == GRADNORM_RUN_NAME,
            "GradNorm run-name mismatch.",
        ),
        (
            summary.get("protocol_id") == GRADNORM_PROTOCOL,
            "GradNorm protocol mismatch.",
        ),
        (
            summary.get("checkpoint_source_sha256")
            == GRADNORM_BASELINE_SHA256,
            "GradNorm baseline provenance mismatch.",
        ),
    ]

    for valid, message in checks:
        if not valid:
            raise RuntimeError(message)

    recorded_path = Path(
        summary["checkpoint_path"]
    ).resolve()

    expected_path = GRADNORM_CHECKPOINT.resolve()

    if recorded_path != expected_path:
        raise RuntimeError("GradNorm checkpoint path mismatch.")

    if not recorded_path.is_relative_to(ROOT.resolve()):
        raise RuntimeError("GradNorm checkpoint is outside the project.")

    actual_hash = sha256_file(GRADNORM_CHECKPOINT)

    expected_hash = str(
        summary.get("checkpoint_sha256", "")
    ).lower()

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

    checkpoint_checks = [
        (
            int(checkpoint.get("seed", -1)) == GRADNORM_SEED,
            "Checkpoint seed mismatch.",
        ),
        (
            checkpoint.get("protocol_id") == GRADNORM_PROTOCOL,
            "Checkpoint protocol mismatch.",
        ),
        (
            checkpoint.get("model_type") == "windowed_gradnorm_multitask",
            "Unexpected GradNorm model type.",
        ),
        (
            checkpoint.get("checkpoint_source_sha256")
            == GRADNORM_BASELINE_SHA256,
            "GradNorm baseline hash mismatch.",
        ),
        (
            int(checkpoint.get("input_resolution", -1))
            == GRADNORM_INPUT_SIZE,
            "GradNorm input size mismatch.",
        ),
        (
            int(checkpoint.get("mask_resolution", -1))
            == GRADNORM_LOCALIZATION_SIZE,
            "GradNorm localization size mismatch.",
        ),
        (
            int(checkpoint.get("epoch", -1))
            == int(summary.get("best_epoch", -2)),
            "GradNorm epoch mismatch.",
        ),
    ]

    for valid, message in checkpoint_checks:
        if not valid:
            raise RuntimeError(message)

    model = MobileNetV3SmallMultiTask384()

    if model.checkpoint_sha256 != GRADNORM_BASELINE_SHA256:
        raise RuntimeError("GradNorm encoder initialization mismatch.")

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(DEVICE)
    model.eval()

    classification = summary["best_validation_classification"]

    metadata = {
        "validation_auroc": float(classification["auroc"]),
        "validation_ap": float(classification["average_precision"]),
        "best_epoch": int(summary["best_epoch"]),
        "checkpoint_sha256": actual_hash,
    }

    return model, metadata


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


@st.cache_resource(show_spinner="Loading fracture-region model...")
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

    checks = [
        (
            abs(
                float(checkpoint.get("stage", -1))
                - float(SEGMENTATION_STAGE)
            ) <= 1e-6,
            "Legacy segmentation stage mismatch.",
        ),
        (
            int(checkpoint.get("epoch", -1)) == 3,
            "Legacy segmentation epoch mismatch.",
        ),
        (
            int(checkpoint.get("seed", -1)) == SEGMENTATION_SEED,
            "Legacy segmentation seed mismatch.",
        ),
        (
            checkpoint.get("source_checkpoint_sha256")
            == SEGMENTATION_SOURCE_CHECKPOINT_SHA256,
            "Legacy source checkpoint provenance mismatch.",
        ),
        (
            checkpoint.get("test_evaluated") is False,
            "Unexpected legacy test-evaluation metadata.",
        ),
        (
            isinstance(checkpoint.get("model_state_dict"), dict),
            "Legacy model_state_dict is missing.",
        ),
    ]

    for valid, message in checks:
        if not valid:
            raise RuntimeError(message)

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


@st.cache_resource(show_spinner="Loading additional image analysis...")
def load_random_forest_models():

    import joblib

    for path in (
        RF_CLASSIFIER_CHECKPOINT,
        RF_LOCALIZER_CHECKPOINT,
    ):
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
        raise RuntimeError(
            "RF image-classifier model schema mismatch."
        )

    if (
        int(localizer.n_features_in_) != 293
        or list(localizer.classes_) != [0, 1]
    ):
        raise RuntimeError(
            "V3 localizer model schema mismatch."
        )

    if list(localizer_bundle["feature_names"]) != list(
        localizer_module.feature_names()
    ):
        raise RuntimeError(
            "V3 localizer feature-name mismatch."
        )

    if (
        int(localizer_bundle["image_size"]) != 192
        or int(localizer_bundle["patch_size"]) != 15
    ):
        raise RuntimeError(
            "V3 localizer geometry mismatch."
        )

    metadata = {
        "classifier_model": "Random Forest HOG + LBP + GLCM",
        "classifier_features": 1900,
        "classifier_threshold": float(
            classifier_bundle.get("threshold", 0.50)
        ),
        "classifier_hash": sha256_file(RF_CLASSIFIER_CHECKPOINT),
        "localizer_model": "V3 multi-scale Random Forest with hard-negative mining",
        "localizer_features": 293,
        "localizer_input_size": 192,
        "localizer_patch_size": 15,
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
# PREPROCESSING AND INFERENCE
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

    canvas.paste(
        resized,
        (
            (target_size - new_width) // 2,
            (target_size - new_height) // 2,
        ),
    )

    return canvas


def preprocess_classifier(
    image: Image.Image,
) -> tuple[torch.Tensor, Image.Image]:

    processed = letterbox_classifier_image(image)

    tensor = TF.to_tensor(processed)

    tensor = TF.normalize(
        tensor,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
    )

    return tensor.unsqueeze(0).to(DEVICE), processed


def preprocess_segmentation(
    image: Image.Image,
) -> torch.Tensor:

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


@torch.inference_mode()
def predict_classification(
    model: nn.Module,
    image_tensor: torch.Tensor,
) -> tuple[float, float]:

    model.eval()

    output = model(image_tensor)

    logits = output["classification_logits"]

    if logits.shape != (1,):
        raise RuntimeError(
            f"Invalid classification output shape: {logits.shape}"
        )

    probability = float(torch.sigmoid(logits).item())
    raw_logit = float(logits.item())

    if not np.isfinite([probability, raw_logit]).all():
        raise RuntimeError(
            "Non-finite classification output."
        )

    return probability, raw_logit


def generate_positive_gradcam(
    model: nn.Module,
    image_tensor: torch.Tensor,
) -> np.ndarray:

    activations: dict[str, torch.Tensor] = {}
    gradients: dict[str, torch.Tensor] = {}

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

            output["classification_logits"][0].backward()

        if "value" not in activations or "value" not in gradients:
            raise RuntimeError(
                "Grad-CAM activations or gradients were not captured."
            )

        activation = activations["value"].detach()
        gradient = gradients["value"].detach()

        weights = gradient.mean(
            dim=(2, 3),
            keepdim=True,
        )

        cam = F.relu(
            (weights * activation).sum(
                dim=1,
                keepdim=True,
            )
        )

        cam = F.interpolate(
            cam,
            size=(
                GRADNORM_INPUT_SIZE,
                GRADNORM_INPUT_SIZE,
            ),
            mode="bilinear",
            align_corners=False,
        )[0, 0]

        cam = (
            cam - cam.min()
        ) / (
            cam.max() - cam.min() + 1e-8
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


@torch.inference_mode()
def predict_segmentation(
    model: nn.Module,
    image: Image.Image,
) -> np.ndarray:

    model.eval()

    output = model(
        preprocess_segmentation(image)
    )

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
        size=(image.height, image.width),
        mode="bilinear",
        align_corners=False,
    )

    probability_map = torch.sigmoid(
        logits
    )[0, 0].cpu().numpy()

    if probability_map.shape != (image.height, image.width):
        raise RuntimeError(
            "Segmentation dimensions do not match original image."
        )

    if not np.isfinite(probability_map).all():
        raise RuntimeError(
            "Non-finite segmentation probabilities."
        )

    return np.clip(
        probability_map,
        0.0,
        1.0,
    )


def predict_random_forest_classification(
    image_bytes: bytes,
    image_id: str,
    resources: dict,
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

    features = np.asarray(
        features,
        dtype=np.float32,
    )

    if (
        features.shape != (1900,)
        or not np.isfinite(features).all()
    ):
        raise RuntimeError(
            "Invalid RF image-classifier feature vector."
        )

    positive_index = list(model.classes_).index(1)

    score = float(
        model.predict_proba(
            features.reshape(1, -1)
        )[0, positive_index]
    )

    threshold = float(
        bundle.get("threshold", 0.50)
    )

    if not np.isfinite(score) or not 0 <= score <= 1:
        raise RuntimeError(
            "Invalid RF classifier score."
        )

    return score, threshold, bool(score >= threshold)


def predict_random_forest_localization(
    image: Image.Image,
    resources: dict,
):

    module = resources["localizer_module"]

    gray_image = ImageOps.exif_transpose(
        image
    ).convert("L")

    square, (x0, y0, x1, y1) = module.rf_code.letterbox(
        gray_image,
        int(module.SIZE),
    )

    gray = np.asarray(
        square,
        dtype=np.uint8,
    )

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
    ).astype(
        np.float32,
        copy=False,
    )

    if (
        probability.shape != (192, 192)
        or not np.isfinite(probability).all()
    ):
        raise RuntimeError(
            "V3 probability-map shape or values are invalid."
        )

    probability[~content] = 0.0

    return (
        gray,
        content,
        np.clip(probability, 0.0, 1.0),
    )


# ============================================================
# IMAGE VISUALIZATION
# ============================================================

def create_raw_probability_heatmap(
    probability_map: np.ndarray,
) -> Image.Image:

    if probability_map.ndim != 2:
        raise ValueError(
            "Probability map must be two-dimensional."
        )

    figure, axis = plt.subplots(figsize=(6, 5))

    plotted = axis.imshow(
        probability_map,
        cmap="magma",
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )

    axis.axis("off")

    figure.colorbar(
        plotted,
        ax=axis,
        fraction=0.046,
        pad=0.04,
    )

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

    colors = plt.get_cmap(color_map)(
        np.clip(probability_map, 0.0, 1.0)
    )[..., :3]

    overlay = (
        (1.0 - alpha) * base
        + alpha * colors
    )

    overlay = np.clip(
        overlay,
        0.0,
        1.0,
    )

    return Image.fromarray(
        (overlay * 255).astype(np.uint8)
    )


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


def create_binary_mask(
    mask: np.ndarray,
    threshold: float,
) -> np.ndarray:

    return mask >= threshold


def create_binary_mask_image(
    mask: np.ndarray,
) -> Image.Image:

    return Image.fromarray(
        mask.astype(np.uint8) * 255
    )


# ============================================================
# GROQ: ANATOMICAL REGION ESTIMATE
# ============================================================

def estimate_anatomical_region_from_xray(
    image: Image.Image,
) -> dict[str, Any]:

    client = get_groq_client()
    image_uri = image_to_groq_data_uri(image)

    system_prompt = (
        "You are an anatomy recognition assistant in a research prototype. "
        "Identify only the dominant visible anatomical region. Do not diagnose "
        "fracture presence, type, severity, displacement or treatment. Use only "
        "the permitted labels. If uncertain, choose Unclear / cannot determine. "
        "Confidence is subjective, not a clinical probability. Return JSON only."
    )

    user_prompt = f"""Identify the dominant visible anatomical region in this radiograph.
Allowed values: {json.dumps(ANATOMICAL_REGION_CHOICES)}
Return JSON with keys is_recognizable_xray, anatomical_region, confidence_percent,
view, laterality, visual_basis, alternatives. Do not say whether a fracture exists."""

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

    if not raw:
        raise RuntimeError(
            "Groq returned an empty anatomical estimate."
        )

    data = json.loads(raw)

    region = str(
        data.get("anatomical_region", "")
    ).strip()

    if region not in ANATOMICAL_REGION_CHOICES:
        region = "Unclear / cannot determine"

    try:
        confidence = max(
            0,
            min(100, int(float(data.get("confidence_percent", 0)))),
        )
    except (TypeError, ValueError):
        confidence = 0

    alternatives = data.get("alternatives", [])

    if not isinstance(alternatives, list):
        alternatives = []

    return {
        "is_recognizable_xray": bool(
            data.get("is_recognizable_xray", False)
        ),
        "anatomical_region": region,
        "confidence_percent": confidence,
        "view": str(data.get("view", "unknown"))[:80],
        "laterality": str(data.get("laterality", "not clear"))[:40],
        "visual_basis": str(data.get("visual_basis", ""))[:400],
        "alternatives": [
            str(x)
            for x in alternatives[:3]
            if str(x) in ANATOMICAL_REGION_CHOICES
        ],
        "status": "UNVERIFIED_AI_ESTIMATE",
    }


# ============================================================
# GROQ: PATIENT EXPLANATION AND RECOVERY GUIDE
# ============================================================

PATIENT_SYSTEM_PROMPT = """You are the patient-friendly explanation assistant in FracAtlas.
You are not a doctor, radiologist, therapist or medical device. Use clear everyday language.

The binary classifier cannot confirm or rule out a fracture. Grad-CAM, segmentation
masks and Random Forest heatmaps are experimental candidate regions, not confirmed
fracture boundaries. Never infer exact fracture path, length, displacement, severity,
stability, bone, joint involvement or healing stage from these model outputs.

If a radiology report is supplied, explain only facts explicitly present in the text.
Treat it as user-provided and not independently verified. An AI body-region estimate
is unverified. Do not invent clinical facts.

Explain everyday function, general healing stages, sleep comfort, daily monitoring,
precautions, nutrition and questions for the clinician when relevant. Do not give
personal treatment instructions, medicines or doses, exercises, rehabilitation,
weight-bearing, cast changes, sleep positions or return-to-activity dates.

Warning signs include rapidly worsening pain/swelling, new numbness or tingling,
cold/pale/blue fingers or toes, inability to move them, a tight/damaged cast, wound
problems, fever or worsening redness. New one-sided calf/thigh pain or swelling needs
urgent assessment. Sudden breathlessness, chest pain, coughing blood or collapse
require emergency help. Do not diagnose the cause."""

RECOVERY_SYSTEM_PROMPT = """You are a careful orthopaedic recovery education assistant.
You are not a doctor, radiologist, therapist or medical device. Give general education
only. The treating clinician's diagnosis, radiology report and individual instructions
take priority.

The body region may be an unvalidated AI estimate and may be wrong. A user-selected
region from a report is not independently verified here. Never infer exact bone,
fracture line, type, displacement, joint involvement, severity, stability, surgery,
cast type, healing stage or prognosis from an AI map or region label.

Explain how an injury in the confirmed region may affect daily activities as possibilities.
Describe general healing stages: early response, repair/callus formation and remodelling.
Do not give personal healing dates or promises.

Include general sleep comfort only. Exact position and elevation must be checked with
the treating team. Never advise changing/removing prescribed support. Include a daily
monitoring checklist for pain trend, swelling, sensation, finger/toe colour and warmth,
movement already allowed, cast/brace fit, skin pressure and wound changes. Explain
that a diary cannot measure bone union.

Include urgent warning signs: rapidly worsening pain/swelling, new numbness/tingling,
cold/pale/blue fingers or toes, inability to move them, a tight/damaged cast, burning,
wound discharge or bad smell, fever/chills or worsening redness. New one-sided calf
or thigh pain/swelling needs urgent assessment. Sudden breathlessness, chest pain,
coughing blood or collapse require emergency help.

Discuss bathing, cast/brace care, lifting, walking, driving, work/study, permitted
movement, imaging and rehabilitation as questions for the treating team. Give balanced
food examples. Food does not cure a fracture. Do not prescribe medicines, doses,
supplements, exercises, rehabilitation, weight-bearing, cast changes, surgery or
return-to-activity dates. Never invent case facts."""


def call_groq_with_evidence(
    question: str,
    evidence: dict[str, Any],
    evidence_board: Image.Image,
    history: list[dict[str, str]] | None = None,
    max_completion_tokens: int = 1000,
) -> str:

    client = get_groq_client()

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": PATIENT_SYSTEM_PROMPT,
        }
    ]

    if history:
        for item in history[-GROQ_HISTORY_LIMIT:]:

            if item.get("role") in {"user", "assistant"}:

                messages.append({
                    "role": item["role"],
                    "content": str(item.get("content", ""))[:2500],
                })

    user_content = [
        {
            "type": "text",
            "text": (
                "CASE INFORMATION (research outputs only):\n"
                + json.dumps(
                    evidence,
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n\nThe attached board contains the original X-ray and research overlays. "
                "Do not infer exact fracture boundaries from these images.\n\n"
                + question[:1500]
            ),
        },
        {
            "type": "image_url",
            "image_url": {
                "url": image_to_groq_data_uri(evidence_board),
            },
        },
    ]

    messages.append({
        "role": "user",
        "content": user_content,
    })

    response = client.chat.completions.create(
        model=get_groq_model_name(),
        messages=messages,
        temperature=0.2,
        max_completion_tokens=max_completion_tokens,
        stream=False,
    )

    answer = response.choices[0].message.content

    if not answer or not str(answer).strip():
        raise RuntimeError(
            "Groq returned an empty explanation."
        )

    return str(answer).strip()


def request_patient_recovery_education(
    *,
    fracture_site: str,
    region_source: str,
    treatment_stage: str,
    diet_preference: str,
    sleep_concern: str,
    daily_activities: list[str],
    radiology_summary: str,
    patient_concern: str,
) -> str:

    client = get_groq_client()

    prompt = f"""Create a detailed, easy-to-read patient fracture education guide.

Body region: {fracture_site}
How region was selected: {region_source}
Care stage: {treatment_stage}
Diet preference: {diet_preference}
Sleep concern: {sleep_concern}
Activities of concern: {', '.join(daily_activities) if daily_activities else 'Not specified'}
Radiology report text: {radiology_summary or 'Not provided'}
Patient concern: {patient_concern or 'Not specified'}

Use headings:
1. What this body region does and possible effects on daily life.
2. What the report says in plain language. Explain only supplied details. If no report
   is supplied, say the exact fracture path cannot be established by this app.
3. General bone healing: early response, repair/callus formation and remodelling.
4. Sleep and rest. Give general comfort information only; position/elevation must be
   confirmed with the treating team. Never change a prescribed support.
5. Morning/evening monitoring for pain, swelling, sensation, colour/temperature,
   permitted movement, cast/brace fit and wounds. A diary cannot measure bone union.
6. Precautions for this care stage, framed as clinician questions.
7. Practical food examples for the selected diet, including protein, calcium,
   vitamin C and vitamin D sources where appropriate. No supplement doses.
8. Warning signs and when to seek urgent/emergency help.
9. Questions for the next orthopaedic appointment.
10. What this app cannot determine.

The report is user-supplied and not independently verified. The AI region estimate
is not a diagnosis. Heatmaps and masks are not confirmed fracture paths. Do not infer
fracture type, line, length, displacement or severity."""

    response = client.chat.completions.create(
        model=get_groq_model_name(),
        messages=[
            {
                "role": "system",
                "content": RECOVERY_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        temperature=0.2,
        max_completion_tokens=2200,
        stream=False,
    )

    answer = response.choices[0].message.content

    if not answer or not str(answer).strip():
        raise RuntimeError(
            "Groq returned an empty recovery guide."
        )

    return str(answer).strip()


# ============================================================
# EVIDENCE BOARD FOR GROQ
# ============================================================

def create_evidence_board(
    original: Image.Image,
    gradcam: Image.Image | None,
    probability_overlay: Image.Image,
    mask_overlay: Image.Image,
) -> Image.Image:

    width, height = 1200, 900
    margin, gap = 24, 18

    panel_w = (width - 2 * margin - gap) // 2
    panel_h = (height - 2 * margin - gap) // 2

    board = Image.new(
        "RGB",
        (width, height),
        (15, 28, 45),
    )

    draw = ImageDraw.Draw(board)

    panels = [
        ("Original X-ray", original),
        ("Classification Grad-CAM", gradcam),
        ("Segmentation probability", probability_overlay),
        ("Candidate mask overlay", mask_overlay),
    ]

    positions = [
        (margin, margin),
        (margin + panel_w + gap, margin),
        (margin, margin + panel_h + gap),
        (margin + panel_w + gap, margin + panel_h + gap),
    ]

    for (label, image), (x, y) in zip(panels, positions):

        draw.rounded_rectangle(
            (x, y, x + panel_w, y + panel_h),
            radius=14,
            fill=(29, 45, 63),
            outline=(75, 105, 132),
            width=2,
        )

        draw.text(
            (x + 14, y + 12),
            label,
            fill=(238, 244, 251),
        )

        if image is None:
            draw.text(
                (x + 18, y + 70),
                "Not generated",
                fill=(190, 205, 220),
            )
            continue

        preview = image.convert("RGB")

        preview.thumbnail(
            (panel_w - 24, panel_h - 60),
            Image.Resampling.LANCZOS,
        )

        px = x + (panel_w - preview.width) // 2
        py = y + 44 + (panel_h - 44 - preview.height) // 2

        board.paste(
            preview,
            (px, py),
        )

    return board


# ============================================================
# CLEAN DARK MEDICAL UI
# ============================================================

st.markdown(
    """
    <style>
    :root {
        --page: #0a1726;
        --surface: #122338;
        --surface-2: #172c43;
        --border: rgba(158, 184, 211, .16);
        --text: #eaf1f8;
        --muted: #9eafc2;
        --accent: #75b6d5;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 16% 0%, rgba(44, 94, 132, .22), transparent 34%),
            radial-gradient(ellipse at 92% 8%, rgba(41, 75, 112, .17), transparent 30%),
            linear-gradient(145deg, #081522 0%, #0b1929 52%, #0e2033 100%);
        color: var(--text);
    }

    [data-testid="stHeader"] {
        background: rgba(8, 21, 34, .88);
    }

    [data-testid="stMainBlockContainer"] {
        max-width: 1220px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"] {
        background: #0e1e30;
        border-right: 1px solid var(--border);
    }

    h1, h2, h3, h4 {
        color: #f3f7fb !important;
        letter-spacing: -.02em;
    }

    p, li, label {
        color: #dce6f0;
    }

    [data-testid="stCaptionContainer"] {
        color: var(--muted);
    }

    .fa-brand {
        font-size: 2.05rem;
        font-weight: 740;
        color: #f4f8fc;
        letter-spacing: -.045em;
    }

    .fa-subtitle {
        margin-top: 3px;
        color: #9fb3c8;
        font-size: .98rem;
    }

    .fa-eyebrow {
        color: #8eabc3;
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .14em;
        text-transform: uppercase;
    }

    .fa-result-wrap {
        display: grid;
        grid-template-columns: minmax(0, 1.25fr) minmax(230px, .75fr);
        gap: 14px;
        margin: 18px 0 10px 0;
    }

    .fa-card {
        min-height: 142px;
        background: linear-gradient(
            145deg,
            rgba(24, 43, 64, .96),
            rgba(17, 33, 51, .96)
        );
        border: 1px solid rgba(151, 181, 208, .17);
        border-radius: 16px;
        padding: 21px 23px;
        box-shadow: 0 12px 32px rgba(0,0,0,.13);
    }

    .fa-result-positive {
        border-left: 4px solid #d47782;
    }

    .fa-result-negative {
        border-left: 4px solid #65b7a7;
    }

    .fa-result-title {
        color: #f4f7fb;
        font-size: clamp(1.55rem, 3vw, 2.15rem);
        font-weight: 760;
        line-height: 1.16;
        margin-top: 8px;
    }

    .fa-result-copy {
        color: #b9c8d8;
        font-size: .9rem;
        margin-top: 9px;
        line-height: 1.45;
    }

    .fa-region-title {
        color: #f1f6fb;
        font-size: 1.35rem;
        font-weight: 680;
        margin-top: 13px;
    }

    .fa-region-copy {
        color: #9fb2c6;
        font-size: .86rem;
        margin-top: 7px;
        line-height: 1.4;
    }

    .fa-disclaimer {
        color: #9eafc2;
        font-size: .80rem;
        line-height: 1.5;
        margin: 7px 2px 22px 2px;
    }

    .fa-section-note {
        color: #9eafc2;
        font-size: .87rem;
        margin-top: -8px;
        margin-bottom: 16px;
    }

    .fa-image-card {
        background: rgba(18, 35, 54, .72);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 10px;
    }

    [data-testid="stTabs"] [data-baseweb="tab-list"] {
        background: rgba(16, 32, 49, .90);
        border: 1px solid rgba(148, 177, 204, .14);
        border-radius: 13px;
        padding: 5px;
        gap: 5px;
        margin: 17px 0 20px 0;
    }

    [data-testid="stTabs"] [data-baseweb="tab"] {
        color: #b8c8d8;
        border-radius: 9px;
        min-height: 42px;
        padding: 0 17px;
        background: transparent;
    }

    [data-testid="stTabs"] [aria-selected="true"] {
        color: #f6f9fc !important;
        background: #24415d !important;
        border-bottom: none !important;
    }

    [data-testid="stTabs"] [data-baseweb="tab-highlight"] {
        display: none;
    }

    [data-testid="stTabs"] [data-baseweb="tab-border"] {
        display: none;
    }

    [data-testid="stMetric"] {
        background: rgba(20, 39, 58, .88);
        border: 1px solid var(--border);
        border-radius: 13px;
        padding: 13px 15px;
    }

    [data-testid="stMetricLabel"] {
        color: #aabbd0;
    }

    [data-testid="stMetricValue"] {
        color: #eff5fb;
    }

    [data-testid="stExpander"] details {
        background: rgba(18, 35, 54, .82);
        border: 1px solid var(--border);
        border-radius: 13px;
    }

    [data-testid="stForm"] {
        background: rgba(18, 35, 54, .82);
        border: 1px solid var(--border);
        border-radius: 13px;
        padding: 16px;
    }

    [data-testid="stFileUploader"] section {
        background: rgba(18, 35, 54, .80);
        border: 1px dashed rgba(117, 182, 213, .34);
        border-radius: 13px;
    }

    input, textarea {
        background-color: #14273d !important;
        color: #f4f7fb !important;
    }

    [data-baseweb="select"] > div {
        background-color: #14273d;
        border-color: rgba(158,184,211,.22);
    }

    div.stButton > button,
    div.stDownloadButton > button {
        min-height: 2.55rem;
        border-radius: 9px;
        font-weight: 620;
        border-color: rgba(129, 165, 195, .30);
    }

    div.stButton > button[kind="primary"] {
        background: linear-gradient(100deg, #286b92, #347fa3);
        border: 1px solid #5f9fbe;
        color: #ffffff;
    }

    [data-testid="stAlert"] {
        border-radius: 12px;
    }

    hr {
        border-color: rgba(158,184,211,.13);
    }

    @media (max-width: 760px) {
        .fa-result-wrap {
            grid-template-columns: 1fr;
        }

        .fa-card {
            min-height: unset;
        }

        [data-testid="stMainBlockContainer"] {
            padding-left: 1rem;
            padding-right: 1rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div style="display:flex;align-items:center;justify-content:space-between;gap:20px;flex-wrap:wrap;">
      <div>
        <div class="fa-brand">FracAtlas</div>
        <div class="fa-subtitle">X-ray insights and recovery support</div>
      </div>
      <div style="color:#8ea5bc;font-size:.82rem;letter-spacing:.04em;">
        RESEARCH AND EDUCATION PROTOTYPE
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="fa-disclaimer">Analyze sends the X-ray to Groq for body-region estimation. '
    'Scan explanations send the merged evidence image; recovery-guide requests send the '
    'selected text details. Use de-identified material you are authorised to share.</div>',
    unsafe_allow_html=True,
)


# ============================================================
# ADVANCED ANALYSIS SETTINGS
# ============================================================

with st.sidebar:

    st.markdown("### Analysis settings")

    segmentation_threshold = st.slider(
        "Segmentation visualization cutoff",
        min_value=0.001,
        max_value=0.500,
        value=SEGMENTATION_THRESHOLD,
        step=0.001,
        format="%.3f",
        help=(
            "Changes only the displayed binary mask. The probability map and model "
            "weights are unchanged. The default 0.10 is retained from the prior workflow."
        ),
    )

    show_gradcam = st.checkbox(
        "Generate fracture-positive Grad-CAM",
        value=True,
        help="Grad-CAM is generated only when the classifier output is positive.",
    )

    st.caption(
        "Classification cutoff: 0.50. No new classifier threshold calibration is performed."
    )

    st.divider()

    st.markdown("### Available analysis")
    st.write("GradNorm classification")
    st.write("DeepLabV3 segmentation")
    st.write("Random Forest image classification")
    st.write("V3 multi-scale localization")


# ============================================================
# LOAD ALL FOUR RESEARCH COMPONENTS
# ============================================================

try:

    classification_model, classification_metadata = (
        load_classification_model()
    )

    segmentation_model, segmentation_metadata = (
        load_segmentation_model()
    )

    random_forest_resources = load_random_forest_models()

except Exception as error:

    st.error(
        f"Analysis components could not be loaded: {error}"
    )

    st.stop()


# ============================================================
# UPLOAD AND IMAGE PREVIEW
# ============================================================

st.subheader("Upload X-ray")

uploaded_file = st.file_uploader(
    "Choose a JPG, JPEG or PNG radiograph",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed",
)

if uploaded_file is None:

    st.markdown(
        '<div class="fa-card"><div class="fa-eyebrow">Ready for a scan</div>'
        '<div class="fa-result-title" style="font-size:1.35rem;">Upload an X-ray to begin</div>'
        '<div class="fa-result-copy">Your image preview and analysis will appear here.</div></div>',
        unsafe_allow_html=True,
    )

    st.stop()


image_bytes = uploaded_file.getvalue()

if len(image_bytes) > MAX_UPLOAD_MB * 1024 * 1024:

    st.error(
        f"The image must be smaller than {MAX_UPLOAD_MB} MB."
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
        f"This image could not be opened: {error}"
    )

    st.stop()


# ============================================================
# IMAGE IDENTIFIERS
# ============================================================

upload_hash = sha256_bytes(image_bytes)

# Both identifiers are defined before any widget key uses them.
case_id = upload_hash
result_key = f"fracatlas_result_{case_id}"


# ============================================================
# VISIBLE ORIGINAL X-RAY PREVIEW
# ============================================================

preview_col, preview_meta = st.columns([1.55, 1])

with preview_col:

    st.image(
        original_image,
        caption="Uploaded X-ray",
        use_container_width=True,
    )

with preview_meta:

    st.markdown("#### Image details")

    st.write(
        f"**Dimensions:** {original_image.width} × {original_image.height} px"
    )

    st.write(
        f"**File size:** {len(image_bytes) / (1024 * 1024):.2f} MB"
    )

    st.write(
        f"**Format:** {uploaded_file.type or 'Image'}"
    )

    st.caption(
        "Review the original image before starting analysis."
    )


analyze_button = st.button(
    "Analyze X-ray",
    type="primary",
    use_container_width=True,
    key=f"analyze_{case_id}",
)


# ============================================================
# RUN CLASSIFIER, SEGMENTER, RANDOM FOREST MODELS AND GROQ
# ============================================================

if analyze_button:

    try:

        with st.spinner("Analyzing the X-ray..."):

            classifier_tensor, classifier_input = preprocess_classifier(
                original_image
            )

            classification_score, classification_logit = predict_classification(
                classification_model,
                classifier_tensor,
            )

            predicted_fracture = (
                classification_score >= CLASSIFICATION_THRESHOLD
            )

            gradcam = None
            gradcam_overlay = None

            if predicted_fracture and show_gradcam:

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

            segmentation_probability = predict_segmentation(
                segmentation_model,
                original_image,
            )

            (
                rf_score,
                rf_threshold,
                rf_prediction,
            ) = predict_random_forest_classification(
                image_bytes,
                uploaded_file.name,
                random_forest_resources,
            )

            (
                rf_gray,
                rf_content,
                rf_probability,
            ) = predict_random_forest_localization(
                original_image,
                random_forest_resources,
            )

        anatomy_estimate = None
        anatomy_error = None

        if get_groq_api_key():

            try:

                with st.spinner("Estimating the visible body region..."):

                    anatomy_estimate = estimate_anatomical_region_from_xray(
                        original_image
                    )

            except Exception as error:

                anatomy_error = str(error)

        else:

            anatomy_error = "Groq API key is not configured."

        st.session_state[result_key] = {
            "classification_score": classification_score,
            "classification_logit": classification_logit,
            "predicted_fracture": predicted_fracture,
            "classifier_input": classifier_input,
            "gradcam": gradcam,
            "gradcam_overlay": gradcam_overlay,
            "gradcam_requested": bool(show_gradcam),
            "segmentation_probability": segmentation_probability,
            "rf_score": rf_score,
            "rf_threshold": rf_threshold,
            "rf_prediction": rf_prediction,
            "rf_gray": rf_gray,
            "rf_content": rf_content,
            "rf_probability": rf_probability,
            "anatomy_estimate": anatomy_estimate,
            "anatomy_error": anatomy_error,
        }

    except Exception as error:

        st.error(
            f"Analysis could not be completed: {error}"
        )

        st.exception(error)
        st.stop()


# ============================================================
# RESTORE RESULT AFTER STREAMLIT RERUN
# ============================================================

result = st.session_state.get(result_key)

if result is None:

    st.caption(
        "Press Analyze X-ray to see your classification and image results."
    )

    st.stop()


score = float(result["classification_score"])
predicted_fracture = bool(result["predicted_fracture"])

probability_map = result["segmentation_probability"]
estimate = result.get("anatomy_estimate")

if probability_map.shape != (
    original_image.height,
    original_image.width,
):

    st.error(
        "Segmentation dimensions do not match the uploaded X-ray."
    )

    st.stop()


# ============================================================
# BUILD ALL TEN VISUAL OUTPUTS
# ============================================================

binary_mask = create_binary_mask(
    probability_map,
    segmentation_threshold,
)

binary_mask_image = create_binary_mask_image(
    binary_mask
)

raw_probability_heatmap = create_raw_probability_heatmap(
    probability_map
)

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

rf_gray_image = Image.fromarray(
    result["rf_gray"],
    mode="L",
).convert("RGB")

rf_content = result["rf_content"]
rf_probability = result["rf_probability"]

rf_valid = rf_probability[rf_content]

if rf_valid.size == 0:

    st.error(
        "V3 localization returned no valid image area."
    )

    st.stop()


rf_heatmap = create_heatmap_overlay(
    rf_gray_image,
    rf_probability,
    color_map="turbo",
    alpha=0.48,
)

rf_mask_725 = (
    (rf_probability >= RF_THRESHOLD_SENSITIVE)
    & rf_content
)

rf_mask_825 = (
    (rf_probability >= RF_THRESHOLD_CONSERVATIVE)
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

rf_mask_725_image = create_binary_mask_image(rf_mask_725)
rf_mask_825_image = create_binary_mask_image(rf_mask_825)

rf_area_725 = (
    100.0 * int(rf_mask_725.sum())
    / max(int(rf_content.sum()), 1)
)

rf_area_825 = (
    100.0 * int(rf_mask_825.sum())
    / max(int(rf_content.sum()), 1)
)


# ============================================================
# RESULT SUMMARY
# ============================================================

result_label = (
    "FRACTURED"
    if predicted_fracture
    else "NOT FRACTURED"
)

result_class = (
    "fa-result-positive"
    if predicted_fracture
    else "fa-result-negative"
)

result_copy = (
    "The classifier output crossed its current fracture threshold."
    if predicted_fracture
    else "The classifier output did not cross its current fracture threshold."
)

region = (
    estimate.get(
        "anatomical_region",
        "Unclear / cannot determine",
    )
    if estimate
    else "Not available"
)

region_note = (
    "AI visual estimate. Confirm against the radiology report."
    if estimate
    else "A body-region estimate could not be obtained."
)

st.markdown(
    f"""
    <div class="fa-result-wrap">
      <div class="fa-card {result_class}">
        <div class="fa-eyebrow">Classification result</div>
        <div class="fa-result-title">{result_label}</div>
        <div class="fa-result-copy">{result_copy}</div>
      </div>
      <div class="fa-card">
        <div class="fa-eyebrow">Estimated body region</div>
        <div class="fa-region-title">{region}</div>
        <div class="fa-region-copy">{region_note}</div>
      </div>
    </div>
    <div class="fa-disclaimer">
      Research-model output only. This is not a medical diagnosis. A positive result does not
      confirm a fracture, and a negative result does not rule one out. Clinical interpretation
      requires the radiology report and a qualified healthcare professional.
    </div>
    """,
    unsafe_allow_html=True,
)


score_col, cutoff_col, rf_result_col = st.columns(3)

score_col.metric(
    "GradNorm fracture-class score",
    f"{score * 100:.2f}%",
)

cutoff_col.metric(
    "Classification cutoff",
    f"{CLASSIFICATION_THRESHOLD:.2f}",
)

rf_result_col.metric(
    "Independent RF output",
    "FRACTURED" if result["rf_prediction"] else "NOT FRACTURED",
)

st.caption(
    "The GradNorm score is a sigmoid model output, not a clinically calibrated probability. "
    "The classification cutoff remains 0.50."
)

if estimate:

    anatomy_cols = st.columns(3)

    anatomy_cols[0].metric(
        "Vision-model confidence",
        f"{estimate.get('confidence_percent', 0)}%",
    )

    anatomy_cols[1].metric(
        "Estimated view",
        estimate.get("view", "unknown"),
    )

    anatomy_cols[2].metric(
        "Laterality",
        estimate.get("laterality", "not clear"),
    )

    st.caption(
        "The vision model's confidence is subjective and not clinically calibrated. "
        "Verify the region and side against the radiology report."
    )

    if estimate.get("visual_basis"):

        with st.expander("How the body-region estimate was made"):

            st.write(estimate["visual_basis"])

            if estimate.get("alternatives"):
                st.write(
                    "Other possible regions: "
                    + ", ".join(estimate["alternatives"])
                )


# ============================================================
# PATIENT NAVIGATION
# ============================================================

scan_tab, care_tab, ask_tab = st.tabs(
    [
        "Scan results",
        "Care and recovery",
        "Ask about this scan",
    ]
)


# ============================================================
# SCAN RESULTS — ALL IMAGE OUTPUTS
# ============================================================

with scan_tab:

    st.subheader("Classification images")

    st.markdown(
        '<div class="fa-section-note">The original X-ray and the classifier attention view.</div>',
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)

    with col1:

        st.image(
            original_image,
            caption="Original X-ray",
            use_container_width=True,
        )

    with col2:

        if result.get("gradcam_overlay") is not None and show_gradcam:

            st.image(
                result["gradcam_overlay"],
                caption="Grad-CAM classification attention",
                use_container_width=True,
            )

        else:

            st.image(
                original_image,
                caption=(
                    "Grad-CAM not generated for this run. Enable it in Analysis settings and run Analyze X-ray again."
                    if predicted_fracture and (
                        not show_gradcam
                        or not result.get("gradcam_requested", False)
                    )
                    else "Grad-CAM is not generated for a negative classifier output."
                ),
                use_container_width=True,
            )

    st.caption(
        "Grad-CAM shows image regions influencing the classifier output. It is not a fracture outline."
    )

    # --------------------------------------------------------
    # SEGMENTATION IMAGES
    # --------------------------------------------------------

    st.divider()
    st.subheader("Pixel-level region views")

    st.markdown(
        '<div class="fa-section-note">Four views from the independent segmentation model.</div>',
        unsafe_allow_html=True,
    )

    seg1, seg2 = st.columns(2)

    with seg1:

        st.image(
            raw_probability_heatmap,
            caption="Raw segmentation probability map",
            use_container_width=True,
        )

    with seg2:

        st.image(
            probability_overlay,
            caption="Probability heatmap over the X-ray",
            use_container_width=True,
        )

    seg3, seg4 = st.columns(2)

    with seg3:

        st.image(
            mask_overlay,
            caption="Red candidate-region overlay",
            use_container_width=True,
        )

    with seg4:

        st.image(
            binary_mask_image,
            caption="Binary segmentation mask",
            use_container_width=True,
        )

    highlighted_area = 100.0 * float(binary_mask.mean())

    st.caption(
        f"Highlighted image area at the current research visualization cutoff ({segmentation_threshold:.3f}): "
        f"{highlighted_area:.3f}%. This is not a confirmed fracture measurement."
    )

    # --------------------------------------------------------
    # SEGMENTATION STATISTICS
    # --------------------------------------------------------

    predicted_pixels = int(binary_mask.sum())
    total_pixels = int(binary_mask.size)

    max_probability = float(probability_map.max())
    mean_probability = float(probability_map.mean())
    p99_probability = float(np.percentile(probability_map, 99))

    diag_cols = st.columns(4)

    diag_cols[0].metric(
        "Predicted mask pixels",
        f"{predicted_pixels:,}",
    )

    diag_cols[1].metric(
        "Maximum pixel score",
        f"{max_probability:.4f}",
    )

    diag_cols[2].metric(
        "Mean pixel score",
        f"{mean_probability:.4f}",
    )

    diag_cols[3].metric(
        "99th percentile",
        f"{p99_probability:.4f}",
    )

    if predicted_pixels == 0:

        st.warning(
            "The current segmentation cutoff produced an empty mask. This does not mean "
            "the X-ray is fracture-free. The segmenter may have produced weak scores, "
            "missed a region, or the cutoff may be too high for this output."
        )

    elif max_probability < segmentation_threshold:

        st.warning(
            "No pixel crossed the selected cutoff. Review the score distribution below."
        )

    # --------------------------------------------------------
    # SEGMENTATION DIAGNOSTICS
    # --------------------------------------------------------

    with st.expander(
        "Segmentation probability diagnostics",
        expanded=(predicted_pixels == 0),
    ):

        st.caption(
            "These are diagnostics of the existing probability map. Alternative cutoffs are "
            "shown for inspection only; they do not change the selected cutoff or model. "
            "Do not choose a clinical threshold from one image."
        )

        percentile_levels = [
            0,
            25,
            50,
            75,
            90,
            95,
            99,
            99.9,
            100,
        ]

        percentile_rows = [
            {
                "Percentile": f"P{level:g}",
                "Pixel score": round(
                    float(np.percentile(probability_map, level)),
                    6,
                ),
            }
            for level in percentile_levels
        ]

        st.markdown("**Probability distribution**")

        st.dataframe(
            percentile_rows,
            use_container_width=True,
            hide_index=True,
        )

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

            count = int(
                np.count_nonzero(
                    probability_map >= diagnostic_threshold
                )
            )

            threshold_rows.append({
                "Cutoff": round(diagnostic_threshold, 3),
                "Predicted pixels": count,
                "Image area (%)": round(
                    100.0 * count / max(total_pixels, 1),
                    5,
                ),
                "Selected": (
                    "Yes"
                    if abs(
                        diagnostic_threshold - segmentation_threshold
                    ) < 1e-9
                    else ""
                ),
            })

        st.markdown("**Alternative cutoff comparison (diagnostic only)**")

        st.dataframe(
            threshold_rows,
            use_container_width=True,
            hide_index=True,
        )

        if max_probability < 0.01:

            st.error(
                "The maximum pixel score is below 0.01. This is an extremely weak output. "
                "Check input preprocessing, checkpoint provenance and model limitations; "
                "do not lower the cutoff just to create a visible mask."
            )

        elif p99_probability < segmentation_threshold:

            st.warning(
                "At least 99% of pixels are below the selected cutoff. Inspect the probability "
                "distribution and interpret the mask cautiously."
            )

    # --------------------------------------------------------
    # RANDOM FOREST LOCALIZATION IMAGES
    # --------------------------------------------------------

    st.divider()
    st.subheader("Additional localization views")

    st.markdown(
        '<div class="fa-section-note">Experimental Random Forest localization outputs.</div>',
        unsafe_allow_html=True,
    )

    rf1, rf2 = st.columns(2)

    with rf1:

        st.image(
            rf_gray_image,
            caption="V3 aligned grayscale image",
            use_container_width=True,
        )

    with rf2:

        st.image(
            rf_heatmap,
            caption="V3 probability heatmap",
            use_container_width=True,
        )

    rf3, rf4 = st.columns(2)

    with rf3:

        st.image(
            rf_overlay_725,
            caption="V3 sensitive candidate-region view",
            use_container_width=True,
        )

    with rf4:

        st.image(
            rf_overlay_825,
            caption="V3 conservative candidate-region view",
            use_container_width=True,
        )

    st.caption(
        "Random Forest localization can highlight normal bone texture or miss fracture-associated regions."
    )

    # --------------------------------------------------------
    # MODEL AGREEMENT
    # --------------------------------------------------------

    st.divider()
    st.subheader("Model agreement")

    st.markdown(
        '<div class="fa-section-note">Independent outputs are compared, not combined into a single diagnosis.</div>',
        unsafe_allow_html=True,
    )

    seg_nonempty = predicted_pixels > 0
    rf_prediction = bool(result["rf_prediction"])

    agree_col1, agree_col2, agree_col3 = st.columns(3)

    agree_col1.metric(
        "GradNorm",
        "FRACTURED" if predicted_fracture else "NOT FRACTURED",
    )

    agree_col2.metric(
        "Random Forest",
        "FRACTURED" if rf_prediction else "NOT FRACTURED",
    )

    agree_col3.metric(
        "DeepLab mask",
        "NON-EMPTY" if seg_nonempty else "EMPTY",
    )

    if predicted_fracture == rf_prediction:

        st.info(
            "GradNorm and the independent Random Forest classifier returned the same class. "
            "Agreement is not clinical confirmation."
        )

    else:

        st.warning(
            "GradNorm and the independent Random Forest classifier disagree. "
            "Review the radiology report; neither model output should be treated as a diagnosis."
        )

    if predicted_fracture and seg_nonempty:

        st.info(
            "The classifier is positive and the segmenter produced a non-empty mask. "
            "This is output-level agreement only; the mask may include non-fracture texture."
        )

    elif predicted_fracture and not seg_nonempty:

        st.warning(
            "Output difference: the classifier is positive but the segmentation mask is empty "
            "at the selected cutoff."
        )

    elif not predicted_fracture and seg_nonempty:

        st.warning(
            "Output difference: the classifier is negative but the segmenter produced a "
            "non-empty candidate region. This may be a false-positive region."
        )

    else:

        st.info(
            "Both outputs are negative-associated at their current operating settings. "
            "This does not establish that the X-ray is clinically normal."
        )

    # --------------------------------------------------------
    # RANDOM FOREST METRICS
    # --------------------------------------------------------

    st.divider()
    st.subheader("Random Forest classifier and localization metrics")

    rf_metric_cols = st.columns(4)

    rf_metric_cols[0].metric(
        "RF class score",
        f"{float(result['rf_score']) * 100:.2f}%",
    )

    rf_metric_cols[1].metric(
        "Stored RF cutoff",
        f"{float(result['rf_threshold']):.3f}",
    )

    rf_metric_cols[2].metric(
        "V3 maximum response",
        f"{float(rf_valid.max()):.4f}",
    )

    rf_metric_cols[3].metric(
        "V3 valid pixels",
        f"{int(rf_content.sum()):,}",
    )

    st.caption(
        f"V3 sensitive highlighted area (0.725): {rf_area_725:.3f}%  |  "
        f"V3 conservative highlighted area (0.825): {rf_area_825:.3f}%. "
        "The V3 views are at 192 × 192 model resolution; black padding is excluded from area calculations."
    )

    # --------------------------------------------------------
    # DOWNLOAD ALL IMAGE OUTPUTS
    # --------------------------------------------------------

    with st.expander("Save image results"):

        downloads = [
            (
                "Original X-ray",
                original_image,
                "fracatlas_original_xray.png",
            ),
            (
                "Grad-CAM",
                (
                    result["gradcam_overlay"]
                    if result.get("gradcam_overlay") is not None
                    else original_image
                ),
                "fracatlas_gradcam.png",
            ),
            (
                "Segmentation probability map",
                raw_probability_heatmap,
                "fracatlas_probability_map.png",
            ),
            (
                "Segmentation probability overlay",
                probability_overlay,
                "fracatlas_probability_overlay.png",
            ),
            (
                "Segmentation mask overlay",
                mask_overlay,
                "fracatlas_mask_overlay.png",
            ),
            (
                "Binary segmentation mask",
                binary_mask_image,
                "fracatlas_binary_mask.png",
            ),
            (
                "V3 grayscale input",
                rf_gray_image,
                "fracatlas_v3_grayscale.png",
            ),
            (
                "V3 heatmap",
                rf_heatmap,
                "fracatlas_v3_heatmap.png",
            ),
            (
                "V3 sensitive mask",
                rf_mask_725_image,
                "fracatlas_v3_mask_0725.png",
            ),
            (
                "V3 conservative mask",
                rf_mask_825_image,
                "fracatlas_v3_mask_0825.png",
            ),
        ]

        for start in range(0, len(downloads), 2):

            dcols = st.columns(2)

            for col, (label, image, filename) in zip(
                dcols,
                downloads[start:start + 2],
            ):

                col.download_button(
                    f"Download {label}",
                    data=image_to_png_bytes(image),
                    file_name=filename,
                    mime="image/png",
                    use_container_width=True,
                    key=f"download_{case_id}_{filename}",
                )

    # --------------------------------------------------------
    # VERIFIED MODEL DETAILS
    # --------------------------------------------------------

    with st.expander("Verified model and experiment details"):

        st.markdown("**GradNorm classification**")

        g1, g2, g3 = st.columns(3)

        g1.metric(
            "Validation AUROC",
            f"{classification_metadata['validation_auroc']:.4f}",
        )

        g2.metric(
            "Validation average precision",
            f"{classification_metadata['validation_ap']:.4f}",
        )

        g3.metric(
            "Selected epoch",
            classification_metadata["best_epoch"],
        )

        st.caption(
            f"Seed: {GRADNORM_SEED}  |  Protocol: {GRADNORM_PROTOCOL}"
        )

        st.code(
            classification_metadata["checkpoint_sha256"],
            language="text",
        )

        st.divider()
        st.markdown("**DeepLabV3 segmentation**")

        legacy = segmentation_metadata["historical_validation"]

        s1, s2, s3 = st.columns(3)

        s1.metric(
            "Historical validation Dice",
            f"{legacy['positive_mean_dice']:.4f}",
        )

        s2.metric(
            "Historical validation IoU",
            f"{legacy['positive_mean_iou']:.4f}",
        )

        s3.metric(
            "Historical cutoff",
            f"{legacy['threshold']:.2f}",
        )

        st.caption(
            f"Stage {SEGMENTATION_STAGE}  |  Seed {SEGMENTATION_SEED}  |  "
            f"Checkpoint epoch {segmentation_metadata['checkpoint_epoch']}  |  "
            f"Validation cohort: {legacy['images']} images "
            f"({legacy['positive_images']} positive, {legacy['negative_images']} negative)."
        )

        st.caption(
            f"Negative images with predicted regions in the historical validation report: "
            f"{legacy['negative_images_with_prediction']}"
        )

        st.code(
            segmentation_metadata["checkpoint_sha256"],
            language="text",
        )

        st.divider()
        st.markdown("**Independent Random Forest components**")

        r1, r2, r3 = st.columns(3)

        r1.metric(
            "Classifier features",
            random_forest_resources["metadata"].get("classifier_features", 1900),
        )

        r2.metric(
            "V3 features",
            random_forest_resources["metadata"].get("localizer_features", 293),
        )

        r3.metric(
            "V3 input",
            "192 × 192",
        )

        st.write(
            f"Classifier: {random_forest_resources['metadata']['classifier_model']}  |  "
            f"Saved cutoff: {random_forest_resources['metadata']['classifier_threshold']:.3f}"
        )

        st.write(
            random_forest_resources["metadata"]["localizer_model"]
        )

        with st.expander("Random Forest checkpoint hashes"):

            st.code(
                random_forest_resources["metadata"]["classifier_hash"]
            )

            st.code(
                random_forest_resources["metadata"]["localizer_hash"]
            )

        st.warning(
            "These components were trained independently and may use different cohorts and "
            "operating thresholds. Their outputs do not form a jointly trained or clinically "
            "validated diagnostic system."
        )


# ============================================================
# CARE AND RECOVERY
# ============================================================

with care_tab:

    st.subheader("Recovery and everyday care")

    st.markdown(
        '<div class="fa-section-note">Confirm the body region against the radiology report, then create a guide.</div>',
        unsafe_allow_html=True,
    )

    if estimate:

        st.info(
            f"AI-estimated region: {estimate.get('anatomical_region', 'Unclear')}  |  "
            f"View: {estimate.get('view', 'unknown')}  |  "
            f"Side: {estimate.get('laterality', 'not clear')}  |  "
            f"Subjective vision confidence: {estimate.get('confidence_percent', 0)}%. "
            "This is an unverified estimate, not a radiology finding."
        )

    suggested_region = (
        estimate.get("anatomical_region")
        if estimate
        else "Unclear / cannot determine"
    )

    default_region_index = (
        ANATOMICAL_REGION_CHOICES.index(suggested_region)
        if suggested_region in ANATOMICAL_REGION_CHOICES
        else len(ANATOMICAL_REGION_CHOICES) - 1
    )

    c1, c2 = st.columns(2)

    with c1:

        region = st.selectbox(
            "Confirm or correct the body region",
            ANATOMICAL_REGION_CHOICES,
            index=default_region_index,
            key=f"region_{case_id}",
            help="Use the region written in the radiology report when available. The AI estimate may be incorrect.",
        )

        care_stage = st.selectbox(
            "Current care stage",
            [
                "Awaiting assessment",
                "Recently diagnosed",
                "Cast, splint or brace",
                "After surgery",
                "Follow-up and healing",
                "Returning to activity after clinician clearance",
            ],
            key=f"stage_{case_id}",
        )

        diet = st.selectbox(
            "Food preference",
            [
                "No preference",
                "Vegetarian",
                "Vegan",
                "Eggetarian",
                "Non-vegetarian",
            ],
            key=f"diet_{case_id}",
        )

    with c2:

        sleep_concern = st.selectbox(
            "Sleep concern",
            [
                "No specific concern",
                "Pain or discomfort at night",
                "Finding a comfortable position",
                "Cast or brace discomfort",
                "Waking frequently",
                "Worried about moving the injured area",
            ],
            key=f"sleep_{case_id}",
        )

        activities = st.multiselect(
            "Activities you are concerned about",
            [
                "Walking",
                "Stairs",
                "Dressing or bathing",
                "Hand use or grip",
                "Lifting or reaching",
                "Cooking or eating",
                "Work or study",
                "Sleep",
                "Breathing deeply or coughing",
            ],
            key=f"activities_{case_id}",
        )

    report_text = st.text_area(
        "Radiology report summary (optional)",
        max_chars=1200,
        placeholder="Paste relevant report wording only. Remove personal identifiers.",
        key=f"report_{case_id}",
    )

    patient_concern = st.text_area(
        "What would you most like explained? (optional)",
        max_chars=500,
        placeholder="For example: sleep, daily activities, report wording or precautions.",
        key=f"concern_{case_id}",
    )

    region_source = (
        "Unverified AI visual estimate"
        if estimate and region == suggested_region
        else "User-selected region; compare with the official report"
    )

    st.caption(
        "When you create the guide, the selected details and report text are sent to Groq. "
        "The X-ray is not sent again for this text-only request."
    )

    create_guide = st.button(
        "Create my recovery guide",
        type="primary",
        use_container_width=True,
        key=f"create_guide_{case_id}",
    )

    if create_guide:

        if not get_groq_api_key():

            st.error(
                "Groq is not configured. Add GROQ_API_KEY to .streamlit/secrets.toml."
            )

        elif region == "Unclear / cannot determine":

            st.warning(
                "Select the body region from the radiology report or ask your clinician to confirm it."
            )

        else:

            try:

                with st.spinner("Preparing your recovery guide..."):

                    guide = request_patient_recovery_education(
                        fracture_site=region,
                        region_source=region_source,
                        treatment_stage=care_stage,
                        diet_preference=diet,
                        sleep_concern=sleep_concern,
                        daily_activities=activities,
                        radiology_summary=report_text.strip(),
                        patient_concern=patient_concern.strip(),
                    )

                st.session_state[
                    f"guide_{case_id}"
                ] = guide

            except Exception as error:

                st.error(
                    f"Could not create the recovery guide: {error}"
                )

    saved_guide = st.session_state.get(
        f"guide_{case_id}"
    )

    if saved_guide:

        st.markdown(saved_guide)

        st.download_button(
            "Download recovery guide",
            data=saved_guide.encode("utf-8"),
            file_name="fracatlas_recovery_guide.txt",
            mime="text/plain",
            key=f"guide_download_{case_id}",
        )

    with st.expander("Sleep, cast care and everyday precautions"):

        st.markdown(
            "- Keep a prescribed cast, splint or brace in the position set by your care team.\n"
            "- Pillows may support an injured limb comfortably, but exact sleep position and elevation depend on the injury. Ask your clinician.\n"
            "- Do not remove, loosen, cut or reshape a prescribed support.\n"
            "- Keep a cast dry unless the treating team confirms otherwise.\n"
            "- Confirm walking, lifting, bathing, driving, work, exercises and weight-bearing with your treating team."
        )

    with st.expander("Food and nutrition"):

        diet_foods = {
            "Vegan": (
                "Dal, beans, rajma, chickpeas, tofu, fortified plant milk, "
                "nuts, seeds and suitable leafy greens."
            ),
            "Vegetarian": (
                "Dal, beans, chickpeas, tofu, paneer, milk, curd, nuts, "
                "seeds and suitable leafy greens."
            ),
            "Eggetarian": (
                "Eggs, dal, beans, chickpeas, tofu, milk, curd, nuts and seeds."
            ),
            "Non-vegetarian": (
                "Dal, beans, eggs, fish, chicken, dairy, tofu, nuts and seeds."
            ),
            "No preference": (
                "Include protein foods, calcium-rich foods, fruit and vegetables."
            ),
        }

        st.write(diet_foods[diet])

        st.caption(
            "A balanced diet supports general health but does not cure a fracture. "
            "Avoid nicotine and do not start high-dose supplements without medical advice."
        )

    with st.expander("First aid and immediate safety"):

        st.warning(
            "For a suspected serious fracture, seek prompt medical assessment and keep the injured "
            "area as still and supported as possible. Do not try to straighten a deformed limb or "
            "push exposed bone back into a wound. For an open injury, cover the wound with a clean "
            "dressing and seek urgent medical help. Avoid moving someone with a possible spine, "
            "neck or pelvic injury unless there is immediate danger."
        )

        st.markdown(
            "Seek emergency help for severe bleeding, an open fracture, suspected spine/neck/pelvic "
            "injury, a cold/blue/pale or numb limb, rapidly worsening severe pain/swelling, or "
            "breathing difficulty/chest injury."
        )

    with st.expander("Warning signs"):

        st.warning(
            "Seek urgent medical advice for worsening pain/swelling, new numbness or tingling, "
            "cold/pale/blue fingers or toes, difficulty moving them, cast problems, fever or wound discharge. "
            "New one-sided calf/thigh pain or swelling also needs urgent assessment. Sudden breathlessness, "
            "chest pain, coughing blood or collapse require emergency help."
        )

    st.divider()
    st.subheader("Daily check-in")

    st.caption(
        "A symptom diary for your appointment. It does not measure bone healing and is stored only in this active session."
    )

    with st.form(f"daily_checkin_{case_id}"):

        d1, d2 = st.columns(2)

        with d1:

            pain = st.slider(
                "Pain today",
                0,
                10,
                0,
            )

            swelling = st.selectbox(
                "Swelling compared with yesterday",
                [
                    "Improving",
                    "No change",
                    "Worsening",
                    "Unsure",
                ],
            )

            sensation = st.selectbox(
                "New numbness or tingling",
                [
                    "No",
                    "Yes",
                ],
            )

        with d2:

            colour = st.selectbox(
                "Fingers/toes pale, blue or colder",
                [
                    "No",
                    "Yes",
                    "Not applicable",
                ],
            )

            cast_wound = st.selectbox(
                "Cast or wound concern",
                [
                    "No",
                    "Tightness or rubbing",
                    "Damaged or wet cast",
                    "Discharge, smell, fever or worsening redness",
                ],
            )

            calf = st.selectbox(
                "New one-sided calf or thigh pain/swelling",
                [
                    "No",
                    "Yes",
                ],
            )

        breathing = st.selectbox(
            "Sudden breathlessness, chest pain, coughing blood or collapse",
            [
                "No",
                "Yes",
            ],
        )

        save_checkin = st.form_submit_button(
            "Save check-in",
            use_container_width=True,
        )

    if save_checkin:

        entry = {
            "Time": datetime.now().astimezone().strftime("%d %b %Y, %H:%M"),
            "Pain": pain,
            "Swelling": swelling,
            "Numbness/tingling": sensation,
            "Colour/temperature": colour,
            "Cast/wound": cast_wound,
            "Calf/thigh": calf,
            "Chest/breathing": breathing,
        }

        log_key = f"checkin_log_{case_id}"

        log = st.session_state.setdefault(
            log_key,
            [],
        )

        log.append(entry)
        st.session_state[log_key] = log[-14:]

        st.success("Check-in saved for this session.")

        if breathing == "Yes":

            st.error("Seek emergency medical help now.")

        elif calf == "Yes":

            st.error(
                "Seek urgent medical assessment today for new one-sided calf or thigh pain/swelling."
            )

        elif sensation == "Yes" or colour == "Yes":

            st.error(
                "Seek immediate advice from your fracture service or urgent care."
            )

        elif swelling == "Worsening" or cast_wound != "No":

            st.warning(
                "Contact your treating fracture service promptly for these changes."
            )

    saved_checkins = st.session_state.get(
        f"checkin_log_{case_id}",
        [],
    )

    if saved_checkins:

        st.dataframe(
            list(reversed(saved_checkins[-7:])),
            use_container_width=True,
            hide_index=True,
        )

    with st.expander("Trusted patient information"):

        st.markdown(
            "[MedlinePlus: Fractures](https://medlineplus.gov/fractures.html)  \n"
            "[NHS: Broken arm or wrist](https://www.nhs.uk/conditions/broken-arm-or-wrist/)  \n"
            "[NHS: Broken leg](https://www.nhs.uk/conditions/broken-leg/)  \n"
            "[AAOS: Care of casts and splints](https://orthoinfo.aaos.org/en/recovery/care-of-casts-and-splints/)  \n"
            "[NHS: Deep vein thrombosis](https://www.nhs.uk/conditions/deep-vein-thrombosis-dvt/)"
        )


# ============================================================
# ASK ABOUT THIS SCAN
# ============================================================

with ask_tab:

    st.subheader("Ask about this scan")

    st.markdown(
        '<div class="fa-section-note">Ask about the scan, report wording, highlighted areas, sleep or recovery.</div>',
        unsafe_allow_html=True,
    )

    if not get_groq_api_key():

        st.info(
            "Groq is not configured. Add GROQ_API_KEY to .streamlit/secrets.toml."
        )

    else:

        evidence_board = create_evidence_board(
            original=original_image,
            gradcam=result.get("gradcam_overlay"),
            probability_overlay=probability_overlay,
            mask_overlay=mask_overlay,
        )

        with st.expander("Preview the image sent with your question"):

            st.image(
                evidence_board,
                use_container_width=True,
            )

        case_evidence = {
            "model_classification": (
                "FRACTURED"
                if predicted_fracture
                else "NOT FRACTURED"
            ),
            "classification_score_not_clinical_probability": round(
                score,
                5,
            ),
            "current_classification_threshold": CLASSIFICATION_THRESHOLD,
            "ai_body_region_estimate": (
                estimate.get("anatomical_region")
                if estimate
                else "Unavailable"
            ),
            "body_region_estimate_is_unverified": True,
            "segmentation_candidate_area_percent": round(
                100.0 * float(binary_mask.mean()),
                4,
            ),
            "segmentation_cutoff": float(segmentation_threshold),
            "segmentation_mask_nonempty": bool(binary_mask.any()),
            "segmentation_max_pixel_score": round(
                float(probability_map.max()),
                5,
            ),
            "independent_random_forest_output": (
                "Flagged"
                if result["rf_prediction"]
                else "Not flagged"
            ),
            "gradnorm_and_rf_agree": bool(
                predicted_fracture == bool(result["rf_prediction"])
            ),
            "limitations": [
                "These are separate research components.",
                "Heatmaps and masks are not confirmed fracture boundaries.",
                "The app cannot establish exact fracture line, path, displacement or severity.",
                "A radiology report and clinician assessment are required.",
            ],
        }

        history_key = f"chat_history_{case_id}"

        history = st.session_state.setdefault(
            history_key,
            [],
        )

        if st.button(
            "Generate scan explanation",
            type="primary",
            use_container_width=True,
            key=f"explain_{case_id}",
        ):

            prompt = (
                "Explain this case for a patient in clear language. State the research "
                "classification output, what the highlighted areas can and cannot establish, "
                "what information the radiology report is needed to confirm, possible daily "
                "effects of the estimated body region, questions for the clinician and urgent "
                "warning signs. Do not diagnose or infer an exact fracture path."
            )

            try:

                with st.spinner("Preparing your scan explanation..."):

                    answer = call_groq_with_evidence(
                        prompt,
                        case_evidence,
                        evidence_board,
                        history=[],
                        max_completion_tokens=1100,
                    )

                history[:] = [
                    {
                        "role": "user",
                        "content": "Generate scan explanation.",
                    },
                    {
                        "role": "assistant",
                        "content": answer,
                    },
                ]

            except Exception as error:

                st.error(
                    f"Could not generate the explanation: {error}"
                )

        for message in history:

            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        question = st.chat_input(
            "Ask about your scan or recovery...",
            key=f"chat_input_{case_id}",
        )

        if question:

            prior_history = list(history)

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):

                try:

                    with st.spinner("Preparing your answer..."):

                        answer = call_groq_with_evidence(
                            question,
                            case_evidence,
                            evidence_board,
                            history=prior_history,
                            max_completion_tokens=900,
                        )

                    st.markdown(answer)

                    history.extend([
                        {
                            "role": "user",
                            "content": question[:1000],
                        },
                        {
                            "role": "assistant",
                            "content": answer[:5000],
                        },
                    ])

                    del history[:-GROQ_HISTORY_LIMIT]

                except Exception as error:

                    st.error(
                        f"Could not answer: {error}"
                    )

        if history and st.button(
            "Clear conversation",
            key=f"clear_chat_{case_id}",
        ):

            st.session_state[history_key] = []
            st.rerun()


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "FracAtlas is an experimental research and education prototype, not a medical device. "
    "It cannot diagnose or rule out a fracture, determine the exact fracture path, or "
    "replace assessment by a qualified healthcare professional. Seek emergency help "
    "for urgent symptoms."
)