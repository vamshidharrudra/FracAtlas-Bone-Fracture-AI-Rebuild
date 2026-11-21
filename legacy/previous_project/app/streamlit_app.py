from pathlib import Path
import hashlib
import io

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "experiments" / "stage_6_6_unet_segmentation" / "best_validation_checkpoint.pt"
MANIFESTS = [
    ROOT / "data_splits_clean" / "train.csv",
    ROOT / "data_splits_clean" / "valid.csv",
    ROOT / "data_splits_clean" / "test.csv",
]
IMAGE_SIZE = 256
DEVICE = torch.device("cpu")


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = ConvBlock(3, 32)
        self.enc2 = ConvBlock(32, 64)
        self.enc3 = ConvBlock(64, 128)
        self.enc4 = ConvBlock(128, 256)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(256, 384)
        self.up4 = nn.ConvTranspose2d(384, 256, 2, stride=2)
        self.dec4 = ConvBlock(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = ConvBlock(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = ConvBlock(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = ConvBlock(64, 32)
        self.output = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.output(d1)


@st.cache_data
def load_labels():
    frames = []
    for path in MANIFESTS:
        if path.exists():
            df = pd.read_csv(path, dtype={"sha256": str})
            needed = {"sha256", "label", "label_name", "image_id", "relative_path"}
            if needed.issubset(df.columns):
                frames.append(df[list(needed)].copy())

    if not frames:
        return {}

    data = pd.concat(frames, ignore_index=True).drop_duplicates("sha256")
    result = {}
    for _, row in data.iterrows():
        key = str(row["sha256"]).lower().strip()
        if key and key != "nan":
            result[key] = {
                "label": int(row["label"]),
                "label_name": str(row["label_name"]),
                "image_id": str(row["image_id"]),
                "relative_path": str(row["relative_path"]),
            }
    return result


@st.cache_resource
def load_model(checkpoint_path, checkpoint_mtime):
    checkpoint = torch.load(
        checkpoint_path, map_location=DEVICE, weights_only=False
    )
    model = UNet()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(DEVICE)
    model.eval()
    return model, checkpoint


def png_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


st.set_page_config(
    page_title="FracAtlas Pixel Segmentation",
    page_icon="🦴",
    layout="wide",
)
st.title("FracAtlas | Pixel-Level Segmentation")
st.write(
    "The dataset label and the segmentation model output are shown separately."
)
st.warning(
    "Research prototype only. The best validation Dice was approximately 0.156. "
    "The segmentation can be wrong and must not be used for medical decisions."
)

if not CHECKPOINT.exists():
    st.error(f"Model checkpoint not found: {CHECKPOINT}")
    st.stop()

try:
    model, checkpoint = load_model(str(CHECKPOINT), CHECKPOINT.stat().st_mtime)
except Exception as exc:
    st.error(f"Could not load model: {exc}")
    st.stop()

labels = load_labels()
st.caption(
    f"Model: UNet-small | Best epoch: {checkpoint.get('best_epoch', '?')} | "
    f"Validation Dice: {checkpoint.get('best_validation_dice', float('nan')):.3f}"
)

uploaded = st.file_uploader(
    "Upload an X-ray image",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
)

threshold = st.slider(
    "Mask threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.50,
    step=0.05,
    help="Changes the displayed mask only; it does not retrain or improve the model.",
)

if uploaded is not None:
    raw_bytes = uploaded.getvalue()
    digest = hashlib.sha256(raw_bytes).hexdigest().lower()
    matched_label = labels.get(digest)

    try:
        with Image.open(io.BytesIO(raw_bytes)) as src:
            original = ImageOps.exif_transpose(src).convert("RGB")

        if matched_label is not None:
            dataset_name = matched_label["label_name"].replace("_", " ").title()
            st.subheader(f"Dataset label: {dataset_name}")
            st.write(
                f"Image ID: `{matched_label['image_id']}`  |  "
                f"Label value: `{matched_label['label']}`"
            )
            st.caption(
                "This is the existing FracAtlas label for an exact file-hash match. "
                "It is not the segmentation model's prediction."
            )
        else:
            st.info(
                "Dataset label: **Not matched**. This uploaded file's exact SHA-256 "
                "hash was not found in the clean manifests. No dataset label is assumed."
            )

        width, height = original.size
        resized = original.resize(
            (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR
        )
        array = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array.transpose(2, 0, 1).copy()).unsqueeze(0)

        with torch.inference_mode():
            logits = model(tensor.to(DEVICE))
            probability = torch.sigmoid(logits)[0, 0].cpu().numpy()

        probability_image = Image.fromarray(
            np.clip(probability * 255, 0, 255).astype(np.uint8)
        ).resize((width, height), Image.Resampling.BILINEAR)

        probability_full = np.asarray(probability_image).astype(np.float32) / 255.0
        mask = probability_full >= threshold
        mask_image = Image.fromarray(mask.astype(np.uint8) * 255)

        original_array = np.asarray(original).astype(np.float32)
        overlay_array = original_array.copy()
        green = np.zeros_like(overlay_array)
        green[:, :, 1] = 255
        overlay_array[mask] = (
            0.45 * overlay_array[mask] + 0.55 * green[mask]
        )
        overlay = Image.fromarray(np.clip(overlay_array, 0, 255).astype(np.uint8))

        st.subheader("Segmentation results")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.image(original, caption="Original X-ray", use_container_width=True)
        with c2:
            st.image(mask_image, caption="Predicted pixel mask", use_container_width=True)
        with c3:
            st.image(overlay, caption="Green = model-selected pixels", use_container_width=True)

        st.metric("Image pixels selected by model", f"{mask.mean() * 100:.2f}%")
        st.caption(
            "Selected pixel area is not the probability of fracture. "
            "The segmentation model can select pixels on non-fractured images."
        )

        c1, c2 = st.columns(2)
        with c1:
            st.download_button(
                "Download predicted mask",
                data=png_bytes(mask_image),
                file_name="predicted_mask.png",
                mime="image/png",
            )
        with c2:
            st.download_button(
                "Download overlay",
                data=png_bytes(overlay),
                file_name="predicted_overlay.png",
                mime="image/png",
            )

    except Exception as exc:
        st.error(f"Could not process this image: {exc}")
