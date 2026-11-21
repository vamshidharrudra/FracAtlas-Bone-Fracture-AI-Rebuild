
from pathlib import Path
from io import BytesIO
from datetime import datetime

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageFile
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

CHECKPOINT = (
    ROOT
    / "experiments"
    / "stage_6_33_controlled_segmentation_run2"
    / "best_validation_checkpoint.pt"
)

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

ImageFile.LOAD_TRUNCATED_IMAGES = False

st.set_page_config(
    page_title="FracAtlas | Research Dashboard",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# STYLING
# ============================================================

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .hero {
        padding: 1.25rem 1.4rem;
        border: 1px solid rgba(128,128,128,0.3);
        border-radius: 14px;
        margin-bottom: 1.2rem;
    }
    .hero-subtitle {
        font-size: 0.95rem;
        opacity: 0.8;
    }
    .section-note {
        font-size: 0.85rem;
        opacity: 0.75;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">
        <h1>🦴 FracAtlas Bone Fracture AI</h1>
        <div class="hero-subtitle">
            Research dashboard · Image segmentation · Model inference
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.warning(
    "Research prototype only. This model is not clinically validated "
    "and must not be used to diagnose fractures or make treatment decisions."
)


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def load_model():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found:\n{CHECKPOINT}"
        )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    if not isinstance(checkpoint, dict):
        raise RuntimeError("Unexpected checkpoint format.")

    state = checkpoint.get("model_state_dict", checkpoint)

    if not isinstance(state, dict):
        raise RuntimeError(
            "Could not find a model state dictionary in the checkpoint."
        )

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

    if model.aux_classifier is not None:
        model.aux_classifier[4] = nn.Conv2d(
            model.aux_classifier[4].in_channels,
            1,
            kernel_size=1,
        )

    # Auxiliary classifier parameters are not required for inference.
    state = {
        key: value
        for key, value in state.items()
        if not key.startswith("aux_classifier.")
    }

    result = model.load_state_dict(state, strict=False)

    missing = [
        key for key in result.missing_keys
        if not key.startswith("aux_classifier.")
    ]

    unexpected = [
        key for key in result.unexpected_keys
        if not key.startswith("aux_classifier.")
    ]

    if missing or unexpected:
        raise RuntimeError(
            "Checkpoint/model mismatch.\n"
            f"Missing keys: {missing}\n"
            f"Unexpected keys: {unexpected}"
        )

    model.eval()
    return model


# ============================================================
# IMAGE PROCESSING
# ============================================================

def prepare_image(image):
    image = image.convert("RGB")
    original_size = image.size

    resized = image.resize(
        (256, 256),
        Image.Resampling.BILINEAR,
    )

    array = np.asarray(resized, dtype=np.float32) / 255.0

    tensor = (
        torch.from_numpy(array)
        .permute(2, 0, 1)
        .unsqueeze(0)
    )

    tensor = (tensor - MEAN) / STD

    return image, original_size, tensor


def predict(model, tensor, original_size):
    with torch.inference_mode():
        output = model(tensor)["out"]
        probability = torch.sigmoid(output)[0, 0].cpu().numpy()

    # Resize prediction to the original uploaded image dimensions.
    probability_image = Image.fromarray(
        np.clip(probability * 255.0, 0, 255).astype(np.uint8)
    )

    probability_image = probability_image.resize(
        original_size,
        Image.Resampling.BILINEAR,
    )

    return (
        np.asarray(probability_image, dtype=np.float32) / 255.0
    )


def make_mask(probability, threshold):
    return probability >= threshold


def make_overlay(image, mask, opacity):
    base = np.asarray(image.convert("RGB"), dtype=np.float32)

    red = np.zeros_like(base)
    red[:, :, 0] = 255.0

    alpha = (
        mask.astype(np.float32) * opacity
    )[:, :, np.newaxis]

    blended = base * (1.0 - alpha) + red * alpha

    return Image.fromarray(
        np.clip(blended, 0, 255).astype(np.uint8)
    )


def mask_to_image(mask):
    return Image.fromarray(mask.astype(np.uint8) * 255)


def image_to_png_bytes(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def make_report(
    filename,
    image_format,
    width,
    height,
    threshold,
    opacity,
    highlighted_pixels,
    total_pixels,
    highlighted_percentage,
    max_output,
):
    report = f"""
FRACATLAS BONE FRACTURE AI
Research Inference Report
========================================

IMAGE INFORMATION
Filename: {filename}
Image format: {image_format}
Image dimensions: {width} x {height}
Total pixels: {total_pixels:,}

MODEL INFORMATION
Architecture: DeepLabV3
Backbone: MobileNetV3-Large
Checkpoint: stage_6_33_controlled_segmentation_run2
Input resolution: 256 x 256
Inference device: CPU

INFERENCE SETTINGS
Segmentation threshold: {threshold:.2f}
Overlay opacity: {opacity:.2f}

PREDICTION SUMMARY
Highlighted pixels: {highlighted_pixels:,}
Highlighted area: {highlighted_percentage:.4f}%
Maximum sigmoid output: {max_output:.4f}

REPORT NOTES
The highlighted area is the proportion of image pixels selected
by the current segmentation threshold. It is not a measure of
fracture severity, diagnostic confidence, or clinical risk.

The maximum sigmoid output is an uncalibrated model output,
not a validated clinical probability.

This model has not been clinically validated. This report is
for research and demonstration purposes only. Do not use it
to diagnose, rule out, or make treatment decisions.

Report generated: {datetime.now().astimezone().isoformat(timespec="seconds")}
========================================
"""
    return report.strip().encode("utf-8")


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.header("⚙️ Inference controls")

    threshold = st.slider(
        "Segmentation threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05,
        key="threshold",
        help="Pixels at or above this threshold are included in the mask.",
    )

    opacity = st.slider(
        "Overlay opacity",
        min_value=0.10,
        max_value=0.90,
        value=0.45,
        step=0.05,
        key="opacity",
    )

    if st.button("Reset settings", use_container_width=True):
        st.session_state["threshold"] = 0.50
        st.session_state["opacity"] = 0.45
        st.rerun()

    st.divider()

    st.subheader("Model details")
    st.write("**Architecture:** DeepLabV3")
    st.write("**Backbone:** MobileNetV3-Large")
    st.write("**Device:** CPU")
    st.write("**Input size:** 256 × 256")

    st.divider()
    st.caption("FracAtlas research prototype")


# ============================================================
# UPLOAD
# ============================================================

st.subheader("1. Upload X-ray")

uploaded_file = st.file_uploader(
    "Choose an image file",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
    help="Supported image formats: PNG, JPG, JPEG, BMP and TIFF.",
)

if uploaded_file is None:
    st.info("Upload an X-ray to display image information and segmentation results.")

    st.markdown("### Dashboard workflow")
    step1, step2, step3 = st.columns(3)

    with step1:
        st.markdown("**1 · Upload**")
        st.write("Select an X-ray image from your computer.")

    with step2:
        st.markdown("**2 · Inspect**")
        st.write("View the original image, overlay and binary mask.")

    with step3:
        st.markdown("**3 · Export**")
        st.write("Download prediction images and a research report.")

    st.stop()


# ============================================================
# IMAGE VALIDATION
# ============================================================

filename = Path(uploaded_file.name).name

try:
    uploaded_file.seek(0)
    check_image = Image.open(uploaded_file)
    check_image.verify()

    uploaded_file.seek(0)
    source_image = Image.open(uploaded_file)

    image_format = source_image.format or "Unknown"
    original, original_size, tensor = prepare_image(source_image)

except Exception as exc:
    st.error(f"Could not read the uploaded image: {exc}")
    st.stop()


# ============================================================
# INFERENCE
# ============================================================

try:
    with st.spinner("Loading model and generating segmentation..."):
        model = load_model()
        probability = predict(model, tensor, original_size)

except Exception as exc:
    st.error(f"Inference failed: {exc}")
    st.stop()


# ============================================================
# RESULTS
# ============================================================

mask = make_mask(probability, threshold)
overlay = make_overlay(original, mask, opacity)
mask_image = mask_to_image(mask)

width, height = original.size
total_pixels = int(mask.size)
highlighted_pixels = int(mask.sum())

highlighted_percentage = (
    100.0 * highlighted_pixels / total_pixels
    if total_pixels
    else 0.0
)

max_output = float(probability.max())


# ============================================================
# IMAGE INFORMATION
# ============================================================

st.divider()
st.subheader("2. Image information")

info1, info2, info3 = st.columns(3)

info1.metric("Filename", filename)
info2.metric("Dimensions", f"{width} × {height}")
info3.metric("Format", image_format.upper())

with st.expander("View additional image details"):
    st.write(f"**Width:** {width} pixels")
    st.write(f"**Height:** {height} pixels")
    st.write(f"**Total pixels:** {total_pixels:,}")
    st.write(f"**Uploaded file size:** {uploaded_file.size:,} bytes")


# ============================================================
# PREDICTION SUMMARY
# ============================================================

st.divider()
st.subheader("3. Segmentation summary")

metric1, metric2, metric3, metric4 = st.columns(4)

metric1.metric(
    "Highlighted pixels",
    f"{highlighted_pixels:,}",
)

metric2.metric(
    "Highlighted area",
    f"{highlighted_percentage:.2f}%",
)

metric3.metric(
    "Threshold",
    f"{threshold:.2f}",
)

metric4.metric(
    "Maximum sigmoid output",
    f"{max_output:.3f}",
)

st.caption(
    "Highlighted area is the proportion of pixels selected by the threshold. "
    "It does not indicate fracture severity."
)


# ============================================================
# FOUR-VIEW RESULTS
# ============================================================

st.divider()
st.subheader("4. Inspect segmentation")

tab_original, tab_overlay, tab_mask, tab_compare = st.tabs(
    [
        "Original X-ray",
        "Prediction overlay",
        "Binary mask",
        "Compare",
    ]
)

with tab_original:
    st.markdown("**Original uploaded image**")
    st.image(original, use_container_width=True)

with tab_overlay:
    st.markdown("**Model prediction overlay**")
    st.image(overlay, use_container_width=True)
    st.caption(
        "Red pixels are selected by the current segmentation threshold."
    )

with tab_mask:
    st.markdown("**Binary segmentation mask**")
    st.image(mask_image, use_container_width=True)
    st.caption("White = selected pixels. Black = unselected pixels.")

with tab_compare:
    st.markdown("**Side-by-side comparison**")

    compare1, compare2 = st.columns(2)

    with compare1:
        st.image(
            original,
            caption="Original X-ray",
            use_container_width=True,
        )

    with compare2:
        st.image(
            overlay,
            caption="Prediction overlay",
            use_container_width=True,
        )

    st.markdown("**Binary mask**")
    st.image(mask_image, use_container_width=True)


# ============================================================
# DOWNLOADS AND REPORT
# ============================================================

st.divider()
st.subheader("5. Export results")

report_bytes = make_report(
    filename=filename,
    image_format=image_format,
    width=width,
    height=height,
    threshold=threshold,
    opacity=opacity,
    highlighted_pixels=highlighted_pixels,
    total_pixels=total_pixels,
    highlighted_percentage=highlighted_percentage,
    max_output=max_output,
)

export1, export2, export3 = st.columns(3)

with export1:
    st.download_button(
        "Download overlay PNG",
        data=image_to_png_bytes(overlay),
        file_name="fracture_prediction_overlay.png",
        mime="image/png",
        use_container_width=True,
    )

with export2:
    st.download_button(
        "Download mask PNG",
        data=image_to_png_bytes(mask_image),
        file_name="fracture_prediction_mask.png",
        mime="image/png",
        use_container_width=True,
    )

with export3:
    st.download_button(
        "Download text report",
        data=report_bytes,
        file_name="fracatlas_inference_report.txt",
        mime="text/plain",
        use_container_width=True,
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "FracAtlas Bone Fracture AI · Research inference dashboard"
)

st.warning(
    "This application is an experimental research prototype. Predictions "
    "may contain false positives or miss fractures. The model has not been "
    "clinically validated. Do not use the output for diagnosis or treatment."
)
