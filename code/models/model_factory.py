
from __future__ import annotations

import torch.nn as nn

from torchvision.models import (
    mobilenet_v3_small,
    resnet18,
    MobileNet_V3_Small_Weights,
    ResNet18_Weights,
)


SUPPORTED_MODELS = {
    "mobilenet_v3_small",
    "resnet18",
}


def create_model(
    model_name: str,
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> nn.Module:
    """
    Create a binary fracture classification model.

    Output:
        One raw logit per input image.

    Supported models:
        mobilenet_v3_small
        resnet18
    """

    model_name = model_name.strip().lower()

    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model: {model_name}. "
            f"Supported: {sorted(SUPPORTED_MODELS)}"
        )

    # --------------------------------------------------------
    # MobileNetV3-Small
    # --------------------------------------------------------

    if model_name == "mobilenet_v3_small":

        weights = (
            MobileNet_V3_Small_Weights.DEFAULT
            if pretrained
            else None
        )

        model = mobilenet_v3_small(
            weights=weights
        )

        input_features = (
            model.classifier[-1].in_features
        )

        model.classifier[-1] = nn.Linear(
            input_features,
            1,
        )

    # --------------------------------------------------------
    # ResNet-18
    # --------------------------------------------------------

    elif model_name == "resnet18":

        weights = (
            ResNet18_Weights.DEFAULT
            if pretrained
            else None
        )

        model = resnet18(
            weights=weights
        )

        input_features = model.fc.in_features

        model.fc = nn.Linear(
            input_features,
            1,
        )

    # --------------------------------------------------------
    # Freeze backbone when requested
    # --------------------------------------------------------

    if freeze_backbone:

        for parameter in model.parameters():
            parameter.requires_grad = False

        if model_name == "mobilenet_v3_small":

            for parameter in model.classifier.parameters():
                parameter.requires_grad = True

        elif model_name == "resnet18":

            for parameter in model.fc.parameters():
                parameter.requires_grad = True

    return model


def set_training_mode(
    model: nn.Module,
    model_name: str,
    freeze_backbone: bool,
) -> None:
    """
    Set training/evaluation modes correctly.

    Frozen backbone BatchNorm layers remain in evaluation mode.
    The classifier remains in training mode.
    """

    model.train()

    if not freeze_backbone:
        return

    model_name = model_name.strip().lower()

    if model_name == "mobilenet_v3_small":

        model.features.eval()
        model.classifier.train()

    elif model_name == "resnet18":

        backbone_modules = [
            model.conv1,
            model.bn1,
            model.relu,
            model.maxpool,
            model.layer1,
            model.layer2,
            model.layer3,
            model.layer4,
            model.avgpool,
        ]

        for module in backbone_modules:
            module.eval()

        model.fc.train()


def count_parameters(
    model: nn.Module,
) -> dict[str, int]:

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
        "total_parameters": total,
        "trainable_parameters": trainable,
        "frozen_parameters": total - trainable,
    }
