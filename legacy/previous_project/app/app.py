
from pathlib import Path
import io

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from torchvision import models

# --------------------------------------------------
# FRACTLAS PROJECT PATHS
# Save this file as: app/app.py
# --------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = (
    ROOT / "experiments" / "stage_5_13_mobilenet_finetuned"
    / "best_validation_checkpoint.pt"
)
THRESHOLD = 0.19
DEVICE = torch.device("cpu")

st.set_page_config(
    page_title="FracAtlas Bone Fracture AI",
    page_icon="🩻",
    layout="wide",
)

st.markdown("""
<style>
.block-container {
    max-width: 1250px;
    padding-top: 1.6rem;
    padding-bottom: 2rem;
}
.hero {
    padding: 1.5rem;
    border-radius: 16px;
    background: linear-gradient(120deg, #102a43, #243b53);
    color: white;
    margin-bottom: 1rem;
}
.hero h1 {color: white; margin-bottom: .4rem;}
.hero p {color: #d9e2ec; margin: 0;}
</style>
<div class="hero">
<h1>🩻 FracAtlas — Bone Fracture AI</h1>
<p>MobileNetV3-Small · Research demonstration · Grad-CAM visualization</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading trained model...")
def load_model():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found:\n{CHECKPOINT}"
        )

    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=None)

    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, 2)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )
    model.to(DEVICE)
    model.eval()

    return model, weights.transforms()


def generate_gradcam(model, tensor, original_image):
    """Experimental model heatmap; not a verified fracture outline."""
    target_layer = model.features[-1]
    activations = []
    gradients = []

    def forward_hook(module, inputs, output):
        activations.append(output)

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    h1 = target_layer.register_forward_hook(forward_hook)
    h2 = target_layer.register_full_backward_hook(backward_hook)

    try:
        model.zero_grad(set_to_none=True)

        # Gradients are required for Grad-CAM.
        with torch.enable_grad():
            input_tensor = tensor.detach().clone().requires_grad_(True)
            logits = model(input_tensor)
            fracture_logit = logits[:, 1].sum()
            fracture_logit.backward()

        feature_map = activations[0]
        gradient = gradients[0]

        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * feature_map).sum(dim=1, keepdim=True))

        cam = F.interpolate(
            cam,
            size=(original_image.height, original_image.width),
            mode="bilinear",
            align_corners=False,
        )

        cam = cam[0, 0].detach().cpu().numpy()
        cam -= cam.min()

        if cam.max() > 1e-8:
            cam /= cam.max()

        return cam

    finally:
        h1.remove()
        h2.remove()
        model.zero_grad(set_to_none=True)


def create_overlay(image, heatmap):
    image_array = np.asarray(image.convert("RGB")).astype(np.float32) / 255.0
    heat_rgb = plt.get_cmap("jet")(heatmap)[..., :3]

    overlay = 0.60 * image_array + 0.40 * heat_rgb
    overlay = np.clip(overlay * 255, 0, 255).astype(np.uint8)

    return Image.fromarray(overlay)


with st.sidebar:
    st.header("Model information")
    st.write("**Architecture:** MobileNetV3-Small")
    st.write("**Device:** CPU")
    st.write(f"**Decision threshold:** {THRESHOLD:.0%}")
    st.caption(
        "The threshold was selected using validation data. "
        "It is not a clinically validated cutoff."
    )

    st.divider()
    st.header("Heatmap guide")
    st.write(
        "Warmer colors show regions that contributed more strongly "
        "to the model's fracture-class score. They are not confirmed "
        "fracture locations."
    )


try:
    model, transform = load_model()
    st.success("Trained model loaded successfully.")
except Exception as exc:
    st.error(f"Could not load the model: {exc}")
    st.stop()


left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("1. Upload X-ray")

    uploaded = st.file_uploader(
        "Choose an X-ray image",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
    )

    image = None

    if uploaded is not None:
        try:
            image = ImageOps.exif_transpose(
                Image.open(io.BytesIO(uploaded.getvalue()))
            ).convert("RGB")

            st.image(
                image,
                caption=uploaded.name,
                use_container_width=True,
            )

        except Exception as exc:
            st.error(f"Could not open this image: {exc}")
            st.stop()
    else:
        st.info("Upload an X-ray to preview it.")


with right:
    st.subheader("2. Prediction and heatmap")

    if uploaded is not None and image is not None:
        if st.button(
            "Analyze X-ray",
            type="primary",
            use_container_width=True,
        ):
            try:
                tensor = transform(image).unsqueeze(0).to(DEVICE)

                with st.spinner("Analyzing X-ray..."):
                    with torch.inference_mode():
                        scores = torch.softmax(model(tensor), dim=1)[0]

                    fracture_score = float(scores[1].item())
                    nonfracture_score = float(scores[0].item())

                    heatmap = generate_gradcam(
                        model, tensor, image
                    )
                    overlay = create_overlay(image, heatmap)

                    threshold_label = (
                        "FRACTURE"
                        if fracture_score >= THRESHOLD
                        else "NON-FRACTURE"
                    )

                    highest_score_label = (
                        "FRACTURE"
                        if fracture_score >= nonfracture_score
                        else "NON-FRACTURE"
                    )

                    st.session_state["fracatlas_result"] = {
                        "fracture": fracture_score,
                        "nonfracture": nonfracture_score,
                        "label": threshold_label,
                        "highest_label": highest_score_label,
                        "heatmap": heatmap,
                        "overlay": overlay,
                        "original": image.copy(),
                    }

            except Exception as exc:
                st.error(f"Analysis failed: {exc}")

    result = st.session_state.get("fracatlas_result")

    if result:
        st.markdown("### Threshold-based model output")

        if result["label"] == "FRACTURE":
            st.warning(f"**Model output: {result['label']}**")
        else:
            st.info(f"**Model output: {result['label']}**")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Fracture score",
                f"{result['fracture']:.1%}",
            )
            st.progress(result["fracture"])

        with col2:
            st.metric(
                "Non-fracture score",
                f"{result['nonfracture']:.1%}",
            )
            st.progress(result["nonfracture"])

        if result["label"] != result["highest_label"]:
            st.warning(
                f"The highest-scoring class is "
                f"**{result['highest_label']}**, but the fracture score "
                f"({result['fracture']:.1%}) exceeds the "
                f"{THRESHOLD:.0%} research threshold. "
                f"The threshold-based output is therefore "
                f"**{result['label']}**."
            )

        st.divider()
        st.markdown("### Grad-CAM heatmap overlay")

        st.image(
            result["overlay"],
            caption=(
                "Warm colors indicate stronger Grad-CAM response. "
                "This is not a confirmed fracture outline."
            ),
            use_container_width=True,
        )

        if st.checkbox("Compare original image and heatmap"):
            original_col, heat_col = st.columns(2)

            with original_col:
                st.image(
                    result["original"],
                    caption="Original X-ray",
                    use_container_width=True,
                )

            with heat_col:
                fig, ax = plt.subplots(figsize=(5, 5))
                ax.imshow(result["heatmap"], cmap="jet", vmin=0, vmax=1)
                ax.axis("off")
                ax.set_title("Grad-CAM intensity")
                st.pyplot(fig)
                plt.close(fig)

    else:
        st.info("Upload an image and click Analyze X-ray.")


st.divider()
st.subheader("Important limitation")

st.warning(
    "Research demonstration only — not a medical device. "
    "Grad-CAM is an approximate explanation of model behavior; it does "
    "not reliably identify or outline the actual fracture. Scores are "
    "not calibrated clinical probabilities. Do not use this app to make "
    "diagnosis or treatment decisions."
)

st.caption(
    "Checkpoint: experiments/stage_5_13_mobilenet_finetuned/"
    "best_validation_checkpoint.pt"
)
