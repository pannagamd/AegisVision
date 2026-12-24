"""Pretrained ResNet-50 evaluation on a fixed 1,000-image ImageNet-1K validation subset."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder

from src.models.factory import build_model
from src.utils import ensure_dir, get_device, load_config, save_json, set_seed, validate_config


def _to_rgb(image: Image.Image) -> Image.Image:
    return image.convert("RGB") if image.mode != "RGB" else image


def build_imagenet_eval_transform(resize_size: int = 256, image_size: int = 224) -> transforms.Compose:
    """Standard ImageNet validation preprocessing emitting [0, 1] RGB tensors.

    ImageNet mean/std normalization is applied inside ``NormalizedModel``.
    """
    return transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.CenterCrop(image_size),
            transforms.Lambda(_to_rgb),
            transforms.ToTensor(),
        ]
    )


class _IndexedImageFolderSubset(Dataset):
    def __init__(self, base: ImageFolder, indices: list[int], transform: transforms.Compose) -> None:
        self.base = base
        self.indices = indices
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, target = self.base.samples[self.indices[idx]]
        with Image.open(path) as img:
            img.load()
            image = _to_rgb(img).copy()
        return self.transform(image), int(target)


@torch.no_grad()
def evaluate_imagenet_subset(
    config: dict[str, Any],
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate pretrained ResNet-50 on a fixed seeded subset of ImageNet-1K val."""
    validate_config(config, required_sections=("data", "model", "evaluation"))
    seed = int(config.get("seed", 42))
    set_seed(seed)
    resolved_device = device or get_device()

    data_cfg = config["data"]
    data_dir = Path(data_cfg["data_dir"])
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"ImageNet-1K validation directory not found: {data_dir}. "
            "Attach an authorized ImageNet-1K validation dataset and pass --data-dir."
        )

    base = ImageFolder(root=str(data_dir))
    if len(base) == 0:
        raise ValueError(f"No images found under ImageNet directory: {data_dir}")

    subset_size = min(int(data_cfg.get("subset_size", 1000)), len(base))
    rng = np.random.default_rng(seed)
    selected_indices = sorted(
        int(i) for i in rng.choice(len(base), size=subset_size, replace=False)
    )

    resize_size = int(data_cfg.get("resize_size", 256))
    image_size = int(data_cfg.get("image_size", 224))
    transform = build_imagenet_eval_transform(resize_size=resize_size, image_size=image_size)
    subset_ds = _IndexedImageFolderSubset(base=base, indices=selected_indices, transform=transform)

    loader = DataLoader(
        subset_ds,
        batch_size=int(data_cfg.get("batch_size", 64)),
        shuffle=False,
        num_workers=int(data_cfg.get("num_workers", 2)),
        pin_memory=bool(data_cfg.get("pin_memory", True) and torch.cuda.is_available()),
    )

    num_classes = int(data_cfg.get("num_classes", len(base.classes)))
    model = build_model(config, num_classes=num_classes).to(resolved_device)
    model.eval()

    top1_correct = 0
    top5_correct = 0
    total = 0
    top_k = min(5, num_classes)

    for images, targets in loader:
        images = images.to(resolved_device, non_blocking=True)
        targets = targets.to(resolved_device, non_blocking=True)
        logits = model(images)
        _, topk_preds = logits.topk(top_k, dim=1, largest=True, sorted=True)
        top1_correct += int((topk_preds[:, 0] == targets).sum().item())
        top5_correct += int((topk_preds == targets.unsqueeze(1)).any(dim=1).sum().item())
        total += int(targets.size(0))

    subset_records = []
    for idx in selected_indices:
        path_str, target = base.samples[idx]
        rel_path = Path(path_str).relative_to(data_dir).as_posix()
        subset_records.append(
            {
                "index": idx,
                "rel_path": rel_path,
                "class_idx": int(target),
                "class_name": base.classes[int(target)],
            }
        )

    eval_cfg = config.get("evaluation", {})
    exp_name = config.get("experiment_name", "imagenet_resnet50_val1k")
    manifest_out = Path(
        eval_cfg.get("subset_manifest_out", "data/processed/imagenet_val1k_manifest.json")
    )
    ensure_dir(manifest_out.parent)
    save_json(
        {
            "schema_version": "1.0",
            "seed": seed,
            "data_dir": str(data_dir),
            "subset_size": subset_size,
            "num_classes_found": len(base.classes),
            "class_to_idx": {str(k): int(v) for k, v in base.class_to_idx.items()},
            "samples": subset_records,
        },
        manifest_out,
    )

    metrics = {
        "experiment_name": exp_name,
        "architecture": str(config.get("model", {}).get("architecture", "resnet50")),
        "weights_version": (
            "ResNet50_Weights.DEFAULT" if bool(config.get("model", {}).get("pretrained", True)) else "none"
        ),
        "preprocessing": {
            "resize": resize_size,
            "center_crop": image_size,
            "tensor_range": [0.0, 1.0],
            "in_model_normalization": "ImageNet mean/std",
        },
        "seed": seed,
        "num_samples": total,
        "top1_accuracy": float(top1_correct / total) if total > 0 else 0.0,
        "top5_accuracy": float(top5_correct / total) if total > 0 else 0.0,
        "subset_manifest": str(manifest_out),
    }
    metrics_out = Path(eval_cfg.get("metrics_dir", "results/metrics")) / f"{exp_name}_metrics.json"
    save_json(metrics, metrics_out)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ResNet-50 on ImageNet-1K 1k val subset.")
    parser.add_argument("--config", default="configs/imagenet_resnet50_val1k.yaml")
    parser.add_argument("--data-dir", default=None, help="Override data.data_dir.")
    parser.add_argument("--subset-size", type=int, default=None, help="Override data.subset_size.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.data_dir is not None:
        config["data"]["data_dir"] = args.data_dir
    if args.subset_size is not None:
        config["data"]["subset_size"] = args.subset_size

    metrics = evaluate_imagenet_subset(config)
    print(
        f"ImageNet subset eval complete | n={metrics['num_samples']} "
        f"| top1={metrics['top1_accuracy']:.4f} | top5={metrics['top5_accuracy']:.4f}"
    )


if __name__ == "__main__":
    main()
