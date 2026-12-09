"""Config-driven ResNet-18 training pipeline for AegisVision."""

from __future__ import annotations

import argparse
import contextlib
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.datasets.loaders import DataBundle, create_dataloaders
from src.models.resnet import build_resnet18
from src.utils import ensure_dir, get_device, load_config, save_json, set_seed, validate_config


def _create_grad_scaler(use_amp: bool) -> Any:
    """Create a GradScaler compatible across PyTorch 2.x versions."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=use_amp)
        except TypeError:
            pass
    return torch.cuda.amp.GradScaler(enabled=use_amp)


def _autocast_ctx(device: torch.device, use_amp: bool) -> Any:
    """Return an AMP autocast context manager compatible across PyTorch versions."""
    if not use_amp:
        return contextlib.nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=device.type, enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def _train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float]:
    """Run one training epoch and return (average_loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, targets in dataloader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with _autocast_ctx(device, use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = targets.size(0)
        running_loss += float(loss.item()) * batch_size
        preds = torch.argmax(logits, dim=1)
        correct += int((preds == targets).sum().item())
        total += int(batch_size)

    avg_loss = running_loss / total if total > 0 else 0.0
    accuracy = correct / total if total > 0 else 0.0
    return avg_loss, accuracy


@torch.no_grad()
def _validate_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float]:
    """Evaluate model on the validation split and return (average_loss, accuracy)."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, targets in dataloader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with _autocast_ctx(device, use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        batch_size = targets.size(0)
        running_loss += float(loss.item()) * batch_size
        preds = torch.argmax(logits, dim=1)
        correct += int((preds == targets).sum().item())
        total += int(batch_size)

    avg_loss = running_loss / total if total > 0 else 0.0
    accuracy = correct / total if total > 0 else 0.0
    return avg_loss, accuracy


def _save_checkpoint(
    path: Path,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    best_val_acc: float,
    config: dict[str, Any],
    bundle: DataBundle,
) -> None:
    """Persist model, optimizer, scheduler, and metadata to a checkpoint file."""
    ensure_dir(path.parent)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_acc": best_val_acc,
            "num_classes": bundle.num_classes,
            "class_names": bundle.class_names,
            "config": config,
        },
        path,
    )


def train_model(
    config: dict[str, Any],
    data_bundle: DataBundle | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Train ResNet-18 using Adam, cosine LR scheduling, AMP, and checkpointing."""
    validate_config(config)
    set_seed(int(config.get("seed", 42)))

    resolved_device = device or get_device()
    bundle = data_bundle or create_dataloaders(config)

    train_cfg = config["training"]
    epochs = int(train_cfg.get("epochs", 20))
    lr = float(train_cfg.get("learning_rate", 3e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    eta_min = float(train_cfg.get("eta_min", 1e-6))

    use_amp = bool(train_cfg.get("mixed_precision", True)) and resolved_device.type == "cuda"

    model = build_resnet18(config, num_classes=bundle.num_classes).to(resolved_device)
    criterion = nn.CrossEntropyLoss()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=eta_min
    )
    scaler = _create_grad_scaler(use_amp)

    exp_name = config.get("experiment_name", "experiment")
    checkpoint_dir = ensure_dir(train_cfg.get("checkpoint_dir", "models/checkpoints"))
    log_dir = ensure_dir(train_cfg.get("log_dir", "results/metrics"))

    best_ckpt_path = checkpoint_dir / f"{exp_name}_best.pth"
    last_ckpt_path = checkpoint_dir / f"{exp_name}_last.pth"
    log_path = log_dir / f"{exp_name}_train_log.json"

    best_val_acc = -1.0
    best_epoch = 0
    history: list[dict[str, float | int]] = []
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        train_loss, train_acc = _train_one_epoch(
            model=model,
            dataloader=bundle.train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=resolved_device,
            use_amp=use_amp,
        )
        val_loss, val_acc = _validate_one_epoch(
            model=model,
            dataloader=bundle.val_loader,
            criterion=criterion,
            device=resolved_device,
            use_amp=use_amp,
        )
        scheduler.step()

        current_lr = float(optimizer.param_groups[0]["lr"])
        epoch_time = time.time() - epoch_start

        record: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
            "lr": current_lr,
            "epoch_time_sec": round(epoch_time, 3),
        }
        history.append(record)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            _save_checkpoint(
                path=best_ckpt_path,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                best_val_acc=best_val_acc,
                config=config,
                bundle=bundle,
            )

        _save_checkpoint(
            path=last_ckpt_path,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            best_val_acc=best_val_acc,
            config=config,
            bundle=bundle,
        )

        print(
            f"Epoch [{epoch}/{epochs}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} lr={current_lr:.2e}"
        )

    summary: dict[str, Any] = {
        "experiment_name": exp_name,
        "device": str(resolved_device),
        "mixed_precision": use_amp,
        "num_classes": bundle.num_classes,
        "class_names": bundle.class_names,
        "split_sizes": bundle.split_sizes,
        "best_epoch": best_epoch,
        "best_val_acc": float(best_val_acc),
        "total_time_sec": round(time.time() - start_time, 3),
        "best_checkpoint": str(best_ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
        "history": history,
    }
    save_json(summary, log_path)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AegisVision ResNet-18 classifier.")
    parser.add_argument("--config", required=True, help="Path to YAML experiment config.")
    parser.add_argument("--data-dir", default=None, help="Override data.data_dir from config.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training.epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override data.batch_size.")
    parser.add_argument("--lr", type=float, default=None, help="Override training.learning_rate.")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet pretrained weights.")
    parser.add_argument("--checkpoint-dir", default=None, help="Override training.checkpoint_dir.")
    parser.add_argument("--log-dir", default=None, help="Override training.log_dir.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    if args.data_dir is not None:
        config["data"]["data_dir"] = args.data_dir
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        config["data"]["batch_size"] = args.batch_size
    if args.lr is not None:
        config["training"]["learning_rate"] = args.lr
    if args.no_pretrained:
        config["model"]["pretrained"] = False
    if args.checkpoint_dir is not None:
        config["training"]["checkpoint_dir"] = args.checkpoint_dir
    if args.log_dir is not None:
        config["training"]["log_dir"] = args.log_dir

    summary = train_model(config)
    print(
        f"Training finished | best_epoch={summary['best_epoch']} "
        f"| best_val_acc={summary['best_val_acc']:.4f} "
        f"| best_ckpt={summary['best_checkpoint']}"
    )


if __name__ == "__main__":
    main()
