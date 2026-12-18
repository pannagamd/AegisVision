"""Reusable input normalization layer and model wrapper for AegisVision.

Keeping normalization inside the model graph (separate from the backbone) lets
datasets emit pixel-space ``[0, 1]`` tensors and ensures white-box/black-box
attacks measure perturbations directly in ``[0, 1]`` pixel space.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def normalize_batch(
    x: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Normalize a 4D batch ``(B, C, H, W)`` in ``[0, 1]`` using channel stats.

    Single-channel grayscale inputs are repeated across 3 channels to match
    standard ImageNet-pretrained backbones.
    """
    if x.ndim != 4:
        raise ValueError(f"Expected 4D input tensor (B, C, H, W), got shape {tuple(x.shape)}")
    if x.shape[1] == 1:
        x = x.repeat(1, 3, 1, 1)
    elif x.shape[1] != 3:
        raise ValueError(f"Expected 1 or 3 image channels, got {x.shape[1]}")
    return (x - mean) / std


class Normalize(nn.Module):
    """Channel-wise input normalization layer backed by registered buffers."""

    def __init__(
        self,
        mean: Sequence[float] = IMAGENET_MEAN,
        std: Sequence[float] = IMAGENET_STD,
    ) -> None:
        super().__init__()
        if len(mean) != 3 or len(std) != 3:
            raise ValueError(
                f"mean and std must each have length 3, got {len(mean)} and {len(std)}"
            )
        mean_tensor = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        std_tensor = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
        if torch.any(std_tensor <= 0):
            raise ValueError("All std values must be strictly positive")

        self.register_buffer("mean", mean_tensor)
        self.register_buffer("std", std_tensor)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return normalize_batch(x, self.mean, self.std)


class NormalizedModel(nn.Module):
    """Wrapper pairing a ``Normalize`` layer with any classification backbone."""

    def __init__(
        self,
        backbone: nn.Module,
        mean: Sequence[float] = IMAGENET_MEAN,
        std: Sequence[float] = IMAGENET_STD,
    ) -> None:
        super().__init__()
        self.normalizer = Normalize(mean=mean, std=std)
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(self.normalizer(x))


def wrap_with_normalize(
    backbone: nn.Module,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> NormalizedModel:
    """Wrap an unnormalized backbone so it accepts ``[0, 1]`` pixel-space inputs."""
    return NormalizedModel(backbone=backbone, mean=mean, std=std)
