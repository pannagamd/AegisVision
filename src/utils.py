"""Shared configuration, reproducibility, and I/O helpers for AegisVision."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if it does not exist, returning its Path."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file into a Python dictionary."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError(f"Expected YAML mapping at top level in {path}")
    return config


def validate_config(
    config: dict[str, Any],
    required_sections: tuple[str, ...] = ("data", "model", "training", "evaluation", "attack"),
) -> None:
    """Validate required sections and values in an experiment config."""
    for section in required_sections:
        if section not in config or not isinstance(config[section], dict):
            raise ValueError(f"Config missing required section: '{section}'")

    data_cfg = config["data"]
    valid_types = {"image_folder", "train_test_image_folder", "medmnist"}
    if "dataset_type" not in data_cfg or data_cfg["dataset_type"] not in valid_types:
        raise ValueError(
            "data.dataset_type must be 'image_folder', 'train_test_image_folder', or 'medmnist'"
        )
    if not data_cfg.get("data_dir"):
        raise ValueError("data.data_dir must be a non-empty path")
    if int(data_cfg.get("image_size", 0)) <= 0:
        raise ValueError("data.image_size must be positive")
    if int(data_cfg.get("batch_size", 0)) <= 0:
        raise ValueError("data.batch_size must be positive")

    if data_cfg["dataset_type"] == "image_folder" and "split_ratios" in data_cfg:
        ratios = data_cfg["split_ratios"]
        total = float(ratios.get("train", 0)) + float(ratios.get("val", 0)) + float(ratios.get("test", 0))
        if not np.isclose(total, 1.0, atol=1e-4):
            raise ValueError(f"data.split_ratios must sum to 1.0, got {total}")

    if data_cfg["dataset_type"] == "train_test_image_folder" and "val_ratio" in data_cfg:
        val_ratio = float(data_cfg["val_ratio"])
        if not (0.0 < val_ratio < 1.0):
            raise ValueError(f"data.val_ratio must be strictly between 0 and 1, got {val_ratio}")

    if "manifest_path" in data_cfg and data_cfg["manifest_path"] is not None:
        if not str(data_cfg["manifest_path"]).strip():
            raise ValueError("data.manifest_path must be a non-empty path when provided")

    if bool(data_cfg.get("require_manifest", False)) and not data_cfg.get("manifest_path"):
        raise ValueError("data.require_manifest is true, so data.manifest_path must be provided")

    if "attack" in config and isinstance(config["attack"], dict):
        attack_cfg = config["attack"]
        epsilons = attack_cfg.get("epsilons", [])
        if not isinstance(epsilons, list) or len(epsilons) == 0:
            raise ValueError("attack.epsilons must be a non-empty list of numbers")
        if any(float(eps) < 0 for eps in epsilons):
            raise ValueError("attack.epsilons values must be non-negative")


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(preferred: str | None = None) -> torch.device:
    """Select computation device ('cuda' if available unless 'cpu' is requested)."""
    if preferred is not None:
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_json(payload: dict[str, Any], path: str | Path) -> Path:
    """Write a dictionary to a formatted JSON file, creating parent directories."""
    out_path = Path(path)
    ensure_dir(out_path.parent)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return out_path


def save_yaml(payload: dict[str, Any], path: str | Path) -> Path:
    """Write a dictionary to a YAML file, creating parent directories."""
    out_path = Path(path)
    ensure_dir(out_path.parent)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)
    return out_path
