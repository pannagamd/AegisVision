"""Architecture-agnostic model factory for AegisVision."""

from __future__ import annotations

from typing import Any

import torch.nn as nn
from torchvision.models import (
    MobileNet_V3_Small_Weights,
    ResNet50_Weights,
    mobilenet_v3_small,
    resnet50,
)

from src.models.normalize import NormalizedModel, wrap_with_normalize
from src.models.resnet import build_resnet18


def _freeze_except_prefixes(module: nn.Module, trainable_prefixes: tuple[str, ...]) -> None:
    for name, param in module.named_parameters():
        param.requires_grad = any(name.startswith(prefix) for prefix in trainable_prefixes)


def _build_mobilenet_v3_small(
    num_classes: int,
    pretrained: bool,
    dropout: float,
    freeze_backbone: bool,
) -> NormalizedModel:
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    backbone = mobilenet_v3_small(weights=weights)
    in_features = backbone.classifier[3].in_features
    if dropout > 0.0 and isinstance(backbone.classifier[2], nn.Dropout):
        backbone.classifier[2].p = float(dropout)
    backbone.classifier[3] = nn.Linear(in_features, num_classes)
    if freeze_backbone:
        _freeze_except_prefixes(backbone, ("classifier.",))
    return wrap_with_normalize(backbone)


def _build_resnet50(
    num_classes: int,
    pretrained: bool,
    dropout: float,
    freeze_backbone: bool,
) -> NormalizedModel:
    weights = ResNet50_Weights.DEFAULT if pretrained else None
    backbone = resnet50(weights=weights)
    if num_classes != 1000 or dropout > 0.0:
        in_features = backbone.fc.in_features
        if dropout > 0.0:
            backbone.fc = nn.Sequential(
                nn.Dropout(p=float(dropout)),
                nn.Linear(in_features, num_classes),
            )
        else:
            backbone.fc = nn.Linear(in_features, num_classes)
    if freeze_backbone:
        _freeze_except_prefixes(backbone, ("fc.",))
    return wrap_with_normalize(backbone)


def build_model(config: dict[str, Any], num_classes: int | None = None) -> nn.Module:
    """Build a normalized classifier matching ``config['model']['architecture']``."""
    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {})

    resolved_classes = num_classes if num_classes is not None else data_cfg.get("num_classes")
    if resolved_classes is None:
        raise ValueError("num_classes must be provided or specified under data.num_classes")
    resolved_classes = int(resolved_classes)
    if resolved_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {resolved_classes}")

    arch = str(model_cfg.get("architecture", "resnet18")).lower()
    pretrained = bool(model_cfg.get("pretrained", True))
    dropout = float(model_cfg.get("dropout", 0.0))
    freeze_backbone = bool(model_cfg.get("freeze_backbone", False))

    if arch == "resnet18":
        return build_resnet18(config, num_classes=resolved_classes)
    if arch == "mobilenet_v3_small":
        return _build_mobilenet_v3_small(
            num_classes=resolved_classes,
            pretrained=pretrained,
            dropout=dropout,
            freeze_backbone=freeze_backbone,
        )
    if arch == "resnet50":
        return _build_resnet50(
            num_classes=resolved_classes,
            pretrained=pretrained,
            dropout=dropout,
            freeze_backbone=freeze_backbone,
        )
    raise ValueError(
        f"Unsupported architecture '{arch}'; expected 'resnet18', 'mobilenet_v3_small', or 'resnet50'"
    )
