"""Configurable ResNet-18 model with built-in ImageNet normalization."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


class AegisResNet18(nn.Module):
    """ResNet-18 classifier with built-in ImageNet normalization and replaceable head.

    Keeping ImageNet normalization inside ``forward`` allows datasets and
    adversarial attacks (such as FGSM) to operate directly in pixel space
    ``[0, 1]`` while still feeding normalized tensors to the ResNet backbone.
    """

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        dropout: float = 0.0,
        freeze_backbone: bool = False,
        mean: Sequence[float] = IMAGENET_MEAN,
        std: Sequence[float] = IMAGENET_STD,
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")

        self.num_classes = num_classes
        self.pretrained = pretrained
        self.dropout = float(dropout)

        mean_tensor = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        std_tensor = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("mean", mean_tensor)
        self.register_buffer("std", std_tensor)

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)
        self._in_features = self.backbone.fc.in_features

        self.replace_head(num_classes=num_classes, dropout=self.dropout)
        if freeze_backbone:
            self.set_backbone_trainable(False)

    def replace_head(self, num_classes: int, dropout: float = 0.0) -> None:
        """Replace the final linear classification head for a target class count."""
        self.num_classes = num_classes
        self.dropout = float(dropout)
        if self.dropout > 0.0:
            self.backbone.fc = nn.Sequential(
                nn.Dropout(p=self.dropout),
                nn.Linear(self._in_features, num_classes),
            )
        else:
            self.backbone.fc = nn.Linear(self._in_features, num_classes)

    def set_backbone_trainable(self, trainable: bool) -> None:
        """Freeze or unfreeze all backbone layers while keeping the head trainable."""
        for name, param in self.backbone.named_parameters():
            if name.startswith("fc."):
                param.requires_grad = True
            else:
                param.requires_grad = trainable

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize a batch of images in [0, 1] using ImageNet mean and std."""
        if x.ndim != 4:
            raise ValueError(f"Expected 4D input tensor (B, C, H, W), got shape {tuple(x.shape)}")
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        elif x.shape[1] != 3:
            raise ValueError(f"Expected 1 or 3 image channels, got {x.shape[1]}")
        return (x - self.mean) / self.std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize inputs and return raw class logits."""
        normalized = self.normalize(x)
        return self.backbone(normalized)


def build_resnet18(config: dict[str, Any], num_classes: int | None = None) -> AegisResNet18:
    """Construct an AegisResNet18 instance from a parsed YAML configuration."""
    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {})

    resolved_classes = num_classes if num_classes is not None else data_cfg.get("num_classes")
    if resolved_classes is None:
        raise ValueError("num_classes must be provided or specified under data.num_classes")

    arch = str(model_cfg.get("architecture", "resnet18")).lower()
    if arch != "resnet18":
        raise ValueError(f"Unsupported architecture '{arch}'; expected 'resnet18'")

    return AegisResNet18(
        num_classes=int(resolved_classes),
        pretrained=bool(model_cfg.get("pretrained", True)),
        dropout=float(model_cfg.get("dropout", 0.0)),
        freeze_backbone=bool(model_cfg.get("freeze_backbone", False)),
    )
