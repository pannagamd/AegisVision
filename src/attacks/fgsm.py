"""Fast Gradient Sign Method (FGSM) attack and robustness evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.datasets.loaders import create_dataloaders
from src.models.resnet import build_resnet18
from src.utils import ensure_dir, get_device, load_config, save_json, set_seed, validate_config


def fgsm_attack(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
    loss_fn: nn.Module | None = None,
    clip_min: float = 0.0,
    clip_max: float = 1.0,
) -> torch.Tensor:
    """Generate FGSM adversarial examples in pixel space [clip_min, clip_max].

    Args:
        model: Target classifier (expects [0, 1] normalized inputs inside forward).
        images: Clean input tensor of shape (B, C, H, W).
        labels: Ground-truth class indices of shape (B,).
        epsilon: Perturbation magnitude (L-infinity bound).
        loss_fn: Loss function; defaults to ``nn.CrossEntropyLoss()``.
        clip_min: Minimum valid pixel value.
        clip_max: Maximum valid pixel value.

    Returns:
        Adversarial image tensor detached from the computation graph.
    """
    if epsilon < 0:
        raise ValueError(f"epsilon must be non-negative, got {epsilon}")
    if epsilon == 0:
        return images.detach().clone()

    criterion = loss_fn or nn.CrossEntropyLoss()
    was_training = model.training
    model.eval()

    adv_images = images.detach().clone().requires_grad_(True)
    outputs = model(adv_images)
    loss = criterion(outputs, labels)

    model.zero_grad(set_to_none=True)
    loss.backward()

    if adv_images.grad is None:
        raise RuntimeError("Failed to compute input gradients for FGSM attack")

    perturbed = adv_images.detach() + float(epsilon) * adv_images.grad.detach().sign()
    perturbed = torch.clamp(perturbed, min=clip_min, max=clip_max)

    if was_training:
        model.train()
    return perturbed.detach()


def evaluate_fgsm_robustness(
    model: nn.Module,
    dataloader: DataLoader,
    epsilons: Sequence[float],
    device: torch.device,
    clip_min: float = 0.0,
    clip_max: float = 1.0,
) -> dict[str, Any]:
    """Evaluate model accuracy across a list of FGSM epsilon values."""
    model.eval()
    model.to(device)
    loss_fn = nn.CrossEntropyLoss()

    eps_list = [float(e) for e in epsilons]
    results_per_epsilon: list[dict[str, float | int]] = []
    accuracies: list[float] = []

    for eps in eps_list:
        correct = 0
        total = 0
        for images, targets in dataloader:
            images = images.to(device)
            targets = targets.to(device)

            adv_images = fgsm_attack(
                model=model,
                images=images,
                labels=targets,
                epsilon=eps,
                loss_fn=loss_fn,
                clip_min=clip_min,
                clip_max=clip_max,
            )

            with torch.no_grad():
                logits = model(adv_images)
                preds = torch.argmax(logits, dim=1)
                correct += int((preds == targets).sum().item())
                total += int(targets.size(0))

        acc = float(correct / total) if total > 0 else 0.0
        accuracies.append(acc)
        results_per_epsilon.append(
            {
                "epsilon": eps,
                "accuracy": acc,
                "correct": correct,
                "total": total,
            }
        )

    return {
        "attack": "fgsm",
        "epsilons": eps_list,
        "accuracies": accuracies,
        "results_per_epsilon": results_per_epsilon,
    }


def save_accuracy_vs_epsilon_plot(
    epsilons: Sequence[float],
    accuracies: Sequence[float],
    save_path: str | Path,
    title: str = "FGSM Robustness: Accuracy vs Epsilon",
) -> Path:
    """Plot and save Accuracy vs Epsilon curve as a PNG file."""
    out_path = Path(save_path)
    ensure_dir(out_path.parent)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(epsilons, [a * 100.0 for a in accuracies], marker="o", linewidth=2)
    ax.set_title(title)
    ax.set_xlabel("Epsilon (L-infinity perturbation)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0.0, 105.0)
    ax.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_fgsm_evaluation(
    config: dict[str, Any],
    checkpoint_path: str | Path,
    split: str = "test",
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Load a checkpoint and evaluate FGSM robustness across configured epsilons."""
    validate_config(config)
    set_seed(int(config.get("seed", 42)))
    resolved_device = device or get_device()

    bundle = create_dataloaders(config)
    split_map = {
        "train": bundle.train_loader,
        "val": bundle.val_loader,
        "test": bundle.test_loader,
    }
    if split not in split_map:
        raise ValueError(f"Unsupported split '{split}'; choose from train, val, test")

    ckpt = torch.load(checkpoint_path, map_location=resolved_device, weights_only=False)
    num_classes = int(ckpt.get("num_classes", bundle.num_classes))

    model_cfg = dict(config)
    model_cfg["model"] = dict(config.get("model", {}))
    model_cfg["model"]["pretrained"] = False
    model = build_resnet18(model_cfg, num_classes=num_classes)
    model.load_state_dict(ckpt["model_state_dict"])

    attack_cfg = config.get("attack", {})
    epsilons = attack_cfg.get("epsilons", [0.0, 0.01, 0.03, 0.05])
    clip_min = float(attack_cfg.get("clip_min", 0.0))
    clip_max = float(attack_cfg.get("clip_max", 1.0))

    summary = evaluate_fgsm_robustness(
        model=model,
        dataloader=split_map[split],
        epsilons=epsilons,
        device=resolved_device,
        clip_min=clip_min,
        clip_max=clip_max,
    )

    exp_name = config.get("experiment_name", "experiment")
    summary["experiment_name"] = exp_name
    summary["split"] = split
    summary["checkpoint_path"] = str(checkpoint_path)

    eval_cfg = config.get("evaluation", {})
    metrics_path = Path(eval_cfg.get("metrics_dir", "results/metrics")) / f"{exp_name}_fgsm_metrics.json"
    plot_path = Path(eval_cfg.get("plots_dir", "results/plots")) / f"{exp_name}_fgsm_accuracy_vs_epsilon.png"

    save_json(summary, metrics_path)
    save_accuracy_vs_epsilon_plot(
        epsilons=summary["epsilons"],
        accuracies=summary["accuracies"],
        save_path=plot_path,
        title=f"{exp_name} FGSM Robustness ({split})",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FGSM robustness evaluation on a checkpoint.")
    parser.add_argument("--config", required=True, help="Path to YAML experiment config.")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint (.pth).")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--data-dir", default=None, help="Optional override for data.data_dir.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.data_dir is not None:
        config["data"]["data_dir"] = args.data_dir

    summary = run_fgsm_evaluation(config=config, checkpoint_path=args.checkpoint, split=args.split)
    for item in summary["results_per_epsilon"]:
        print(f"eps={item['epsilon']:.4f} | accuracy={item['accuracy']:.4f}")


if __name__ == "__main__":
    main()
