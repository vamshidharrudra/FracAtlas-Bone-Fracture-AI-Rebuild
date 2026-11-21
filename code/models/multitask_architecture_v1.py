
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import mobilenet_v3_small


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

SELECTION_FILE = (
    ROOT
    / "results"
    / "validation_analysis"
    / "final_model_selection_v1.json"
)

EXPECTED_CHECKPOINT_SHA256 = (
    "ecb711054d471b27c31bf0119c0cdecd6324f48280c007"
    "f8e3140906839f86c5"
)

INPUT_SIZE = 384
OUTPUT_SIZE = 96
CPU_THREADS = 8

OUTPUT_DIR = (
    ROOT
    / "results"
    / "architecture_probe"
    / "multitask_smoke_test_v1"
)


# ============================================================
# CHECKPOINT LOADING
# ============================================================

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_frozen_baseline_state():
    if not SELECTION_FILE.is_file():
        raise FileNotFoundError(SELECTION_FILE)

    with SELECTION_FILE.open("r", encoding="utf-8") as file:
        selection = json.load(file)

    if selection.get("status") != "FROZEN_BEFORE_TEST_ACCESS":
        raise ValueError("Baseline selection is not frozen.")

    selected = selection["selected_model"]

    if selected["run_name"] != "mobilenet_frozen_full_v1":
        raise ValueError("Unexpected baseline run.")

    if selected["model_name"] != "mobilenet_v3_small":
        raise ValueError("Unexpected baseline architecture.")

    checkpoint_path = Path(selected["checkpoint_path"])

    expected_hash = selected["checkpoint_sha256"].lower()

    if expected_hash != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("Frozen checkpoint manifest hash changed.")

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    actual_hash = sha256_file(checkpoint_path)

    if actual_hash != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("Frozen checkpoint SHA-256 mismatch.")

    # Keep safe loading enabled.
    from torch.torch_version import TorchVersion

    with torch.serialization.safe_globals([TorchVersion]):
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

    if not isinstance(checkpoint, dict):
        raise ValueError("Invalid checkpoint structure.")

    state_dict = checkpoint.get("model_state_dict")

    if not isinstance(state_dict, dict):
        raise ValueError("model_state_dict missing.")

    return checkpoint_path, state_dict, actual_hash


# ============================================================
# ENCODER AND CLASSIFICATION HEAD
# ============================================================

class MobileNetV3Base(nn.Module):
    """
    MobileNetV3-Small with the exact binary classifier
    structure used by the frozen FracAtlas baseline.

    Encoder and classification head are fully trainable
    during the new matched experiments.
    """

    def __init__(self):
        super().__init__()

        self.encoder = mobilenet_v3_small(weights=None)

        # Original baseline uses a binary output.
        if len(self.encoder.classifier) != 4:
            raise RuntimeError(
                "Unexpected MobileNetV3-Small classifier structure."
            )

        original_final = self.encoder.classifier[3]

        if not isinstance(original_final, nn.Linear):
            raise RuntimeError(
                "Expected classifier[3] to be a Linear layer."
            )

        self.encoder.classifier[3] = nn.Linear(
            original_final.in_features,
            1,
        )

        # Restore the exact frozen baseline initialization.
        checkpoint_path, state_dict, checkpoint_hash = (
            load_frozen_baseline_state()
        )

        incompatible = self.encoder.load_state_dict(
            state_dict,
            strict=True,
        )

        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                f"Checkpoint loading mismatch: {incompatible}"
            )

        self.checkpoint_path = str(checkpoint_path)
        self.checkpoint_sha256 = checkpoint_hash

        for parameter in self.encoder.parameters():
            parameter.requires_grad = True

    def extract_features(self, x):
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(
                "Expected input tensor shape [B, 3, H, W]."
            )

        if x.shape[-2:] != (INPUT_SIZE, INPUT_SIZE):
            raise ValueError(
                f"Expected {INPUT_SIZE}x{INPUT_SIZE}; "
                f"received {tuple(x.shape[-2:])}"
            )

        feature4 = None
        feature8 = None
        feature16 = None

        for index, layer in enumerate(self.encoder.features):
            x = layer(x)

            if index == 1:
                feature4 = x

            elif index == 3:
                feature8 = x

            elif index == 8:
                feature16 = x

        feature32 = x

        return {
            "stride4": feature4,
            "stride8": feature8,
            "stride16": feature16,
            "stride32": feature32,
        }

    def classify(self, feature32):
        pooled = self.encoder.avgpool(feature32)
        pooled = torch.flatten(pooled, 1)

        logits = self.encoder.classifier(pooled)

        return logits.squeeze(-1)

    def checkpoint_metadata(self):
        return {
            "checkpoint_path": self.checkpoint_path,
            "checkpoint_sha256": self.checkpoint_sha256,
            "encoder_initialization": "Frozen MobileNetV3-Small baseline",
            "initialization_verified": True,
            "encoder_trainable": True,
            "classification_head": (
                "Binary head with baseline-compatible layer structure"
            ),
        }


# ============================================================
# CLASSIFICATION-ONLY CONTROL
# ============================================================

class MobileNetV3SmallClassifier384(MobileNetV3Base):
    """
    Matched classification-only control.

    Input: 384 x 384
    Output: binary fracture logit
    """

    def __init__(self):
        super().__init__()

    def forward(self, x):
        features = self.extract_features(x)

        logits = self.classify(features["stride32"])

        return {
            "classification_logits": logits,
            "localization_logits": None,
        }


# ============================================================
# LOCALIZATION DECODER
# ============================================================

class ConvNormAct(nn.Module):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        groups: int = 8,
    ):
        super().__init__()

        if out_channels % groups != 0:
            raise ValueError(
                "Output channels must be divisible by GroupNorm groups."
            )

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DecoderBlock(nn.Module):

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        self.block = nn.Sequential(
            ConvNormAct(in_channels, out_channels),
            ConvNormAct(out_channels, out_channels),
        )

    def forward(self, x):
        return self.block(x)


class FractureLocalizationDecoder(nn.Module):
    """
    Four-level feature-pyramid decoder.

    MobileNet encoder:
        stride 32: 576 channels
        stride 16: 48 channels
        stride 8:  24 channels
        stride 4:  16 channels

    Output:
        stride 4: 96 x 96 logits
    """

    def __init__(self):
        super().__init__()

        # Lateral feature projections.
        self.lateral32 = nn.Conv2d(576, 128, 1)
        self.lateral16 = nn.Conv2d(48, 96, 1)
        self.lateral8 = nn.Conv2d(24, 64, 1)
        self.lateral4 = nn.Conv2d(16, 48, 1)

        # Decoder fusion blocks.
        self.decode16 = DecoderBlock(128 + 96, 96)
        self.decode8 = DecoderBlock(96 + 64, 64)
        self.decode4 = DecoderBlock(64 + 48, 48)

        self.segmentation_head = nn.Conv2d(
            48,
            1,
            kernel_size=1,
        )

    def forward(self, features):
        f4 = features["stride4"]
        f8 = features["stride8"]
        f16 = features["stride16"]
        f32 = features["stride32"]

        # Deep semantic features.
        x = self.lateral32(f32)

        # Stride 32 -> stride 16.
        x = F.interpolate(
            x,
            size=f16.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        x = torch.cat(
            [x, self.lateral16(f16)],
            dim=1,
        )

        x = self.decode16(x)

        # Stride 16 -> stride 8.
        x = F.interpolate(
            x,
            size=f8.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        x = torch.cat(
            [x, self.lateral8(f8)],
            dim=1,
        )

        x = self.decode8(x)

        # Stride 8 -> stride 4.
        x = F.interpolate(
            x,
            size=f4.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        x = torch.cat(
            [x, self.lateral4(f4)],
            dim=1,
        )

        x = self.decode4(x)

        return self.segmentation_head(x)


# ============================================================
# MULTI-TASK MODEL
# ============================================================

class MobileNetV3SmallMultiTask384(MobileNetV3Base):
    """
    Shared encoder with two learning objectives:

    1. Binary fracture classification.
    2. Fracture-region localization.

    Input: 384 x 384
    Localization output: 96 x 96
    """

    def __init__(self):
        super().__init__()

        self.localization_decoder = FractureLocalizationDecoder()

    def forward(self, x):
        features = self.extract_features(x)

        classification_logits = self.classify(
            features["stride32"]
        )

        localization_logits = self.localization_decoder(
            features
        )

        expected_shape = (
            x.shape[0],
            1,
            OUTPUT_SIZE,
            OUTPUT_SIZE,
        )

        if localization_logits.shape != expected_shape:
            raise RuntimeError(
                "Unexpected localization output shape: "
                f"{localization_logits.shape}"
            )

        return {
            "classification_logits": classification_logits,
            "localization_logits": localization_logits,
        }


# ============================================================
# GRADIENT AND PARAMETER HELPERS
# ============================================================

def count_parameters(model):
    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return {
        "total": total,
        "trainable": trainable,
    }


def gradient_norm(module):
    squared_norm = 0.0

    for parameter in module.parameters():
        if parameter.grad is not None:
            squared_norm += float(
                parameter.grad.detach().float().pow(2).sum()
            )

    return squared_norm ** 0.5


# ============================================================
# SMOKE TEST
# ============================================================

def main():
    print("=" * 76)
    print("FRACATLAS MULTI-TASK MODEL SMOKE TEST V1")
    print("=" * 76)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output already exists; refusing to overwrite:\n{OUTPUT_DIR}"
        )

    torch.set_num_threads(CPU_THREADS)
    torch.manual_seed(42)

    print("\nEnvironment:")
    print("PyTorch:", torch.__version__)
    print("Device: CPU")
    print("Threads:", torch.get_num_threads())
    print("Input resolution:", INPUT_SIZE)
    print("Expected localization map:", OUTPUT_SIZE)

    # --------------------------------------------------------
    # 1. Control model
    # --------------------------------------------------------

    print("\nInitializing classification-only control...")

    control = MobileNetV3SmallClassifier384()
    control.train()

    control_parameters = count_parameters(control)

    control_input = torch.randn(
        1, 3, INPUT_SIZE, INPUT_SIZE
    )

    start = time.perf_counter()

    control_output = control(control_input)

    control_forward_time = time.perf_counter() - start

    if control_output["classification_logits"].shape != (1,):
        raise RuntimeError("Control classification output is invalid.")

    if control_output["localization_logits"] is not None:
        raise RuntimeError("Control unexpectedly generated localization.")

    print("Control initialization: PASS")
    print(
        "Control parameters:",
        f"{control_parameters['total']:,}",
    )
    print(
        "Control trainable parameters:",
        f"{control_parameters['trainable']:,}",
    )
    print(
        "Control output shape:",
        tuple(control_output["classification_logits"].shape),
    )

    del control_input, control_output, control

    # --------------------------------------------------------
    # 2. Multi-task model
    # --------------------------------------------------------

    print("\nInitializing multi-task model...")

    multitask = MobileNetV3SmallMultiTask384()
    multitask.train()

    multitask_parameters = count_parameters(multitask)

    multitask_input = torch.randn(
        1, 3, INPUT_SIZE, INPUT_SIZE
    )

    classification_target = torch.tensor(
        [1.0],
        dtype=torch.float32,
    )

    localization_target = torch.zeros(
        1, 1, OUTPUT_SIZE, OUTPUT_SIZE,
        dtype=torch.float32,
    )

    # Synthetic target used only to test the computational
    # graph, not as experimental training data.
    localization_target[:, :, 40:50, 40:50] = 1.0

    start = time.perf_counter()

    output = multitask(multitask_input)

    multitask_forward_time = time.perf_counter() - start

    classification_logits = output["classification_logits"]
    localization_logits = output["localization_logits"]

    if classification_logits.shape != (1,):
        raise RuntimeError("Multi-task classification shape invalid.")

    if localization_logits.shape != (
        1, 1, OUTPUT_SIZE, OUTPUT_SIZE
    ):
        raise RuntimeError(
            f"Invalid localization shape: {localization_logits.shape}"
        )

    # --------------------------------------------------------
    # 3. Verify gradient flow through both tasks
    # --------------------------------------------------------

    classification_loss = F.binary_cross_entropy_with_logits(
        classification_logits,
        classification_target,
    )

    localization_loss = F.binary_cross_entropy_with_logits(
        localization_logits,
        localization_target,
    )

    # Equal weighting is used only for this smoke test.
    total_loss = classification_loss + localization_loss

    total_loss.backward()

    encoder_gradient = gradient_norm(
        multitask.encoder
    )

    decoder_gradient = gradient_norm(
        multitask.localization_decoder
    )

    classifier_gradient = gradient_norm(
        multitask.encoder.classifier
    )

    if encoder_gradient <= 0:
        raise RuntimeError("Encoder did not receive gradients.")

    if decoder_gradient <= 0:
        raise RuntimeError("Localization decoder received no gradients.")

    if classifier_gradient <= 0:
        raise RuntimeError("Classification head received no gradients.")

    print("Multi-task initialization: PASS")
    print(
        "Multi-task parameters:",
        f"{multitask_parameters['total']:,}",
    )
    print(
        "Multi-task trainable parameters:",
        f"{multitask_parameters['trainable']:,}",
    )

    print(
        "Classification output:",
        tuple(classification_logits.shape),
    )

    print(
        "Localization output:",
        tuple(localization_logits.shape),
    )

    print("\nGradient verification:")
    print("Encoder gradient norm:", encoder_gradient)
    print("Classifier gradient norm:", classifier_gradient)
    print("Decoder gradient norm:", decoder_gradient)

    if not multitask.checkpoint_metadata()["initialization_verified"]:
        raise RuntimeError("Encoder initialization not verified.")

    # --------------------------------------------------------
    # 4. Save smoke-test report
    # --------------------------------------------------------

    summary = {
        "stage": "33B",
        "status": "PASS",
        "architecture": "MobileNetV3-Small Multi-Task",
        "input_resolution": INPUT_SIZE,
        "localization_output_resolution": OUTPUT_SIZE,
        "feature_taps": {
            "stride4": {"channels": 16, "size": 96},
            "stride8": {"channels": 24, "size": 48},
            "stride16": {"channels": 48, "size": 24},
            "stride32": {"channels": 576, "size": 12},
        },
        "checkpoint": multitask.checkpoint_metadata(),
        "control_parameters": control_parameters,
        "multitask_parameters": multitask_parameters,
        "classification_output_shape": list(
            classification_logits.shape
        ),
        "localization_output_shape": list(
            localization_logits.shape
        ),
        "classification_loss": float(classification_loss.detach()),
        "localization_loss": float(localization_loss.detach()),
        "total_smoke_test_loss": float(total_loss.detach()),
        "encoder_gradient_norm": encoder_gradient,
        "classifier_gradient_norm": classifier_gradient,
        "decoder_gradient_norm": decoder_gradient,
        "control_forward_seconds_batch1": control_forward_time,
        "multitask_forward_seconds_batch1": multitask_forward_time,
        "synthetic_target_used_only_for_smoke_test": True,
        "experimental_training_performed": False,
        "real_dataset_loaded": False,
        "test_data_used": False,
        "frozen_checkpoint_modified": False,
        "frozen_baseline_modified": False,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    with (OUTPUT_DIR / "smoke_test_summary.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 76)
    print("MULTI-TASK MODEL SMOKE TEST COMPLETED")
    print("=" * 76)

    print("Checkpoint compatibility: PASS")
    print("Classification branch: PASS")
    print("Localization branch: PASS")
    print("Encoder gradient flow: PASS")
    print("Classification gradient flow: PASS")
    print("Localization gradient flow: PASS")

    print("\nReport:")
    print(OUTPUT_DIR / "smoke_test_summary.json")

    print("\nExperimental training performed: NO")
    print("Frozen checkpoint modified: NO")
    print("Test data used: NO")


if __name__ == "__main__":
    main()
