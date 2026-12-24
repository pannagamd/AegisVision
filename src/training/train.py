"""Config-driven training pipeline for AegisVision (ResNet-18 & MobileNetV3-Small)."""

from __future__ import annotations

import argparse
import contextlib
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader

from src.datasets.loaders import DataBundle, create_dataloaders
from src.models.factory import build_model
from src.utils import (
    ensure_dir,
    get_device,
    load_config,
    save_json,
    save_yaml,
    set_seed,
    validate_config,
)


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


def _capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, and PyTorch RNG states for deterministic resume."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any] | None) -> None:
    """Restore RNG states from a checkpoint if available."""
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in state["cuda"]])


def compute_training_class_weights(
    bundle: DataBundle,
    mode: str = "none",
) -> tuple[torch.Tensor | None, dict[str, int]]:
    """Compute class weights strictly from training-split class counts."""
    train_counts_map = bundle.class_counts.get("train")
    if not train_counts_map:
        counts_arr = np.zeros(bundle.num_classes, dtype=np.int64)
        for _, targets in bundle.train_loader:
            for t in targets.view(-1).tolist():
                counts_arr[int(t)] += 1
        train_counts_map = {
            bundle.class_names[i]: int(counts_arr[i]) for i in range(bundle.num_classes)
        }
    else:
        counts_arr = np.array(
            [int(train_counts_map.get(name, 0)) for name in bundle.class_names],
            dtype=np.int64,
        )

    normalized_mode = str(mode).lower()
    if normalized_mode in ("none", "off", "false", ""):
        return None, train_counts_map
    if normalized_mode != "balanced":
        raise ValueError(f"Unsupported training.class_weighting='{mode}'; expected 'none' or 'balanced'")

    total = float(counts_arr.sum())
    weights = np.zeros(bundle.num_classes, dtype=np.float32)
    nonzero_classes = int(np.sum(counts_arr > 0))
    for idx, count in enumerate(counts_arr):
        if count > 0 and nonzero_classes > 0:
            weights[idx] = float(total / (nonzero_classes * float(count)))
    return torch.tensor(weights, dtype=torch.float32), train_counts_map


def _build_optimizer(
    model: nn.Module,
    train_cfg: dict[str, Any],
) -> torch.optim.Optimizer:
    opt_name = str(train_cfg.get("optimizer", "adam")).lower()
    lr = float(train_cfg.get("learning_rate", 3e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    if opt_name == "adam":
        return torch.optim.Adam(trainable_params, lr=lr, weight_decay=weight_decay)
    if opt_name == "adamw":
        return torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    if opt_name == "sgd":
        momentum = float(train_cfg.get("momentum", 0.9))
        return torch.optim.SGD(
            trainable_params, lr=lr, momentum=momentum, weight_decay=weight_decay
        )
    raise ValueError(f"Unsupported optimizer '{opt_name}'; expected 'adam', 'adamw', or 'sgd'")


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    train_cfg: dict[str, Any],
    epochs: int,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    sched_name = str(train_cfg.get("scheduler", "cosine")).lower()
    eta_min = float(train_cfg.get("eta_min", 1e-6))
    if sched_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(epochs, 1), eta_min=eta_min
        )
    if sched_name in ("none", "off", "false", ""):
        return None
    raise ValueError(f"Unsupported scheduler '{sched_name}'; expected 'cosine' or 'none'")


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
) -> tuple[float, float, float]:
    """Evaluate model on validation split and return (avg_loss, acc, balanced_acc)."""
    model.eval()
    running_loss = 0.0
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []

    for images, targets in dataloader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with _autocast_ctx(device, use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        batch_size = targets.size(0)
        running_loss += float(loss.item()) * batch_size
        preds = torch.argmax(logits, dim=1)
        all_targets.append(targets.cpu().numpy())
        all_preds.append(preds.cpu().numpy())

    if not all_targets:
        return 0.0, 0.0, 0.0

    y_true = np.concatenate(all_targets, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)
    total = int(y_true.size)
    avg_loss = running_loss / total if total > 0 else 0.0
    accuracy = float(np.mean(y_true == y_pred))
    balanced_acc = float(balanced_accuracy_score(y_true, y_pred))
    return avg_loss, accuracy, balanced_acc


def _save_checkpoint(
    path: Path,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    scaler: Any,
    best_val_acc: float,
    best_score: float,
    best_epoch: int,
    selection_metric: str,
    epochs_without_improvement: int,
    history: list[dict[str, float | int]],
    config: dict[str, Any],
    bundle: DataBundle,
    class_weights: list[float] | None,
    train_class_counts: dict[str, int],
) -> None:
    """Persist model, optimizer, scheduler, scaler, RNG state, and metadata."""
    ensure_dir(path.parent)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict(),
            "rng_state": _capture_rng_state(),
            "best_val_acc": best_val_acc,
            "best_score": best_score,
            "best_epoch": best_epoch,
            "selection_metric": selection_metric,
            "epochs_without_improvement": epochs_without_improvement,
            "history": history,
            "num_classes": bundle.num_classes,
            "class_names": bundle.class_names,
            "train_class_counts": train_class_counts,
            "class_weights": class_weights,
            "config": config,
        },
        path,
    )


def train_model(
    config: dict[str, Any],
    data_bundle: DataBundle | None = None,
    device: torch.device | None = None,
    resume_from: str | Path | None = None,
) -> dict[str, Any]:
    """Train a classifier with configurable weighting, early stopping, and resume."""
    validate_config(config)
    seed = int(config.get("seed", 42))
    set_seed(seed)

    resolved_device = device or get_device()
    bundle = data_bundle or create_dataloaders(config)

    train_cfg = config["training"]
    epochs = int(train_cfg.get("epochs", 20))
    use_amp = bool(train_cfg.get("mixed_precision", True)) and resolved_device.type == "cuda"

    selection_metric = str(train_cfg.get("selection_metric", "val_acc")).lower()
    if selection_metric not in ("val_acc", "val_balanced_acc"):
        raise ValueError(
            f"Unsupported training.selection_metric='{selection_metric}'; "
            "expected 'val_acc' or 'val_balanced_acc'"
        )
    patience_raw = train_cfg.get("early_stopping_patience", None)
    patience = int(patience_raw) if patience_raw is not None else None

    class_weighting = str(train_cfg.get("class_weighting", "none"))
    weights_tensor, train_class_counts = compute_training_class_weights(
        bundle=bundle, mode=class_weighting
    )
    class_weights_list = weights_tensor.tolist() if weights_tensor is not None else None
    criterion = nn.CrossEntropyLoss(
        weight=weights_tensor.to(resolved_device) if weights_tensor is not None else None
    )

    model = build_model(config, num_classes=bundle.num_classes).to(resolved_device)
    optimizer = _build_optimizer(model, train_cfg)
    scheduler = _build_scheduler(optimizer, train_cfg, epochs)
    scaler = _create_grad_scaler(use_amp)

    exp_name = config.get("experiment_name", "experiment")
    checkpoint_dir = ensure_dir(train_cfg.get("checkpoint_dir", "models/checkpoints"))
    log_dir = ensure_dir(train_cfg.get("log_dir", "results/metrics"))

    best_ckpt_path = checkpoint_dir / f"{exp_name}_best.pth"
    last_ckpt_path = checkpoint_dir / f"{exp_name}_last.pth"
    log_path = log_dir / f"{exp_name}_train_log.json"
    resolved_cfg_path = log_dir / f"{exp_name}_config.yaml"
    save_yaml(config, resolved_cfg_path)

    best_val_acc = -1.0
    best_score = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    start_epoch = 1
    history: list[dict[str, float | int]] = []
    resumed_from_str: str | None = None

    if resume_from is not None:
        resume_path = Path(resume_from)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        ckpt = torch.load(resume_path, map_location=resolved_device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt and ckpt["optimizer_state_dict"] is not None:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        _restore_rng_state(ckpt.get("rng_state"))

        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_acc = float(ckpt.get("best_val_acc", -1.0))
        best_score = float(ckpt.get("best_score", best_val_acc))
        best_epoch = int(ckpt.get("best_epoch", 0))
        epochs_without_improvement = int(ckpt.get("epochs_without_improvement", 0))
        history = list(ckpt.get("history", []))
        resumed_from_str = str(resume_path)

    start_time = time.time()
    stopped_early = False

    def _build_summary() -> dict[str, Any]:
        return {
            "experiment_name": exp_name,
            "architecture": str(config.get("model", {}).get("architecture", "resnet18")),
            "seed": seed,
            "device": str(resolved_device),
            "mixed_precision": use_amp,
            "class_weighting": class_weighting,
            "train_class_counts": train_class_counts,
            "class_weights": class_weights_list,
            "selection_metric": selection_metric,
            "early_stopping_patience": patience,
            "stopped_early": stopped_early,
            "resumed_from": resumed_from_str,
            "num_classes": bundle.num_classes,
            "class_names": bundle.class_names,
            "split_sizes": bundle.split_sizes,
            "best_epoch": best_epoch,
            "best_val_acc": float(best_val_acc),
            "best_score": float(best_score),
            "total_time_sec": round(time.time() - start_time, 3),
            "best_checkpoint": str(best_ckpt_path),
            "last_checkpoint": str(last_ckpt_path),
            "resolved_config": str(resolved_cfg_path),
            "history": history,
        }

    for epoch in range(start_epoch, epochs + 1):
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
        val_loss, val_acc, val_balanced_acc = _validate_one_epoch(
            model=model,
            dataloader=bundle.val_loader,
            criterion=criterion,
            device=resolved_device,
            use_amp=use_amp,
        )
        if scheduler is not None:
            scheduler.step()

        current_lr = float(optimizer.param_groups[0]["lr"])
        epoch_time = time.time() - epoch_start

        record: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
            "val_balanced_acc": round(val_balanced_acc, 6),
            "lr": current_lr,
            "epoch_time_sec": round(epoch_time, 3),
        }
        history.append(record)

        if val_acc > best_val_acc:
            best_val_acc = val_acc

        monitored_value = val_balanced_acc if selection_metric == "val_balanced_acc" else val_acc
        if monitored_value > best_score:
            best_score = monitored_value
            best_epoch = epoch
            epochs_without_improvement = 0
            _save_checkpoint(
                path=best_ckpt_path,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                best_val_acc=best_val_acc,
                best_score=best_score,
                best_epoch=best_epoch,
                selection_metric=selection_metric,
                epochs_without_improvement=epochs_without_improvement,
                history=history,
                config=config,
                bundle=bundle,
                class_weights=class_weights_list,
                train_class_counts=train_class_counts,
            )
        else:
            epochs_without_improvement += 1

        _save_checkpoint(
            path=last_ckpt_path,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            best_val_acc=best_val_acc,
            best_score=best_score,
            best_epoch=best_epoch,
            selection_metric=selection_metric,
            epochs_without_improvement=epochs_without_improvement,
            history=history,
            config=config,
            bundle=bundle,
            class_weights=class_weights_list,
            train_class_counts=train_class_counts,
        )
        save_json(_build_summary(), log_path)

        print(
            f"Epoch [{epoch}/{epochs}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
            f"val_bal_acc={val_balanced_acc:.4f} lr={current_lr:.2e}"
        )

        if patience is not None and epochs_without_improvement >= patience:
            stopped_early = True
            print(
                f"Early stopping triggered at epoch {epoch} "
                f"(no {selection_metric} improvement for {patience} epochs)."
            )
            break

    summary = _build_summary()
    save_json(summary, log_path)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AegisVision baseline classifier.")
    parser.add_argument("--config", required=True, help="Path to YAML experiment config.")
    parser.add_argument("--data-dir", default=None, help="Override data.data_dir from config.")
    parser.add_argument("--manifest-path", default=None, help="Override data.manifest_path.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training.epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override data.batch_size.")
    parser.add_argument("--lr", type=float, default=None, help="Override training.learning_rate.")
    parser.add_argument("--experiment-name", default=None, help="Override experiment_name.")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet pretrained weights.")
    parser.add_argument("--checkpoint-dir", default=None, help="Override training.checkpoint_dir.")
    parser.add_argument("--log-dir", default=None, help="Override training.log_dir.")
    parser.add_argument("--resume", default=None, help="Path to _last.pth checkpoint to resume from.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    if args.data_dir is not None:
        config["data"]["data_dir"] = args.data_dir
    if args.manifest_path is not None:
        config["data"]["manifest_path"] = args.manifest_path
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        config["data"]["batch_size"] = args.batch_size
    if args.lr is not None:
        config["training"]["learning_rate"] = args.lr
    if args.experiment_name is not None:
        config["experiment_name"] = args.experiment_name
    if args.no_pretrained:
        config["model"]["pretrained"] = False
    if args.checkpoint_dir is not None:
        config["training"]["checkpoint_dir"] = args.checkpoint_dir
    if args.log_dir is not None:
        config["training"]["log_dir"] = args.log_dir

    summary = train_model(config, resume_from=args.resume)
    print(
        f"Training finished | best_epoch={summary['best_epoch']} "
        f"| best_val_acc={summary['best_val_acc']:.4f} "
        f"| best_score={summary['best_score']:.4f} ({summary['selection_metric']}) "
        f"| best_ckpt={summary['best_checkpoint']}"
    )


if __name__ == "__main__":
    main()
