from pathlib import Path
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageFile
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "experiments" / "stage_6_33_controlled_segmentation_run2" / "best_validation_checkpoint.pt"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
ImageFile.LOAD_TRUNCATED_IMAGES = False

st.set_page_config(page_title="FracAtlas Research Demo", layout="wide")
st.title("Fracture Segmentation â€” Research Demo")
st.warning("Experimental research prototype only. Not clinically validated. Do not use for diagnosis or treatment decisions.")

@st.cache_resource
def load_model():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model = deeplabv3_mobilenet_v3_large(
        weights=None, weights_backbone=None, num_classes=21, aux_loss=True
    )
    model.classifier[4] = nn.Conv2d(model.classifier[4].in_channels, 1, 1)
    model.aux_classifier[4] = nn.Conv2d(model.aux_classifier[4].in_channels, 1, 1)

    state = ckpt.get("model_state_dict", ckpt.get("model", ckpt))
    state = {k: v for k, v in state.items() if not k.startswith("aux_classifier.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad_missing = [k for k in missing if not k.startswith("aux_classifier.")]
    if bad_missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={bad_missing[:8]}, unexpected={unexpected[:8]}")
    return model.eval()

def preprocess(image):
    image = image.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return (tensor - MEAN) / STD

def make_overlay(image, probability, threshold, opacity=0.45):
    image = image.convert("RGB")
    w, h = image.size
    p_img = Image.fromarray(np.clip(probability * 255, 0, 255).astype(np.uint8))
    p_img = p_img.resize((w, h), Image.Resampling.BILINEAR)
    mask = np.asarray(p_img).astype(np.float32) / 255.0 >= threshold
    arr = np.asarray(image).astype(np.float32).copy()
    arr[mask] = (1.0 - opacity) * arr[mask] + opacity * np.array([255, 0, 0])
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), mask

def _image_bytes(image, fmt="PNG"):
    import io
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()

st.write("Upload an X-ray to view predicted pixel regions. A highlighted region is a model prediction, not confirmation of a fracture.")
uploaded = st.file_uploader("Upload X-ray", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
threshold = st.slider("Visualization threshold (exploratory only)", 0.05, 0.95, 0.50, 0.05)
opacity = st.slider("Overlay opacity", 0.10, 0.90, 0.45, 0.05)

if uploaded:
    try:
        uploaded_bytes = uploaded.getvalue()
        import io
        with Image.open(io.BytesIO(uploaded_bytes)) as check_image:
            check_image.verify()
        with Image.open(io.BytesIO(uploaded_bytes)) as opened_image:
            image = opened_image.convert("RGB")
        with st.spinner("Running segmentation..."):
            model = load_model()
            with torch.no_grad():
                logits = model(preprocess(image))["out"]
                probability = torch.sigmoid(logits)[0, 0].cpu().numpy()

        overlay, mask = make_overlay(image, probability, threshold, opacity)
        left, right = st.columns(2)
        left.subheader("Original image")
        left.image(image, use_container_width=True)
        right.subheader("Predicted region overlay")
        right.image(overlay, use_container_width=True)

        st.subheader("Predicted mask")
        mask_image = Image.fromarray(mask.astype("uint8") * 255)
        st.image(
            mask_image,
            caption="White = predicted pixels above the display threshold",
            use_container_width=True,
        )

        st.metric("Pixels highlighted", f"{100 * mask.mean():.3f}%")
        st.metric("Highlighted pixel count", f"{int(mask.sum()):,}")

        st.download_button(
            "Download overlay image",
            data=_image_bytes(overlay, "PNG"),
            file_name="segmentation_overlay.png",
            mime="image/png",
        )
        st.download_button(
            "Download binary predicted mask",
            data=_image_bytes(mask_image, "PNG"),
            file_name="predicted_mask.png",
            mime="image/png",
        )

        st.caption(
            "The threshold changes the display only; it is not a validated diagnostic cutoff."
        )
    except Exception as exc:
        st.error(f"Could not process image: {exc}")

st.divider()
st.caption("Research use only. Performance on uploaded images is unknown. Not a diagnostic tool.")

