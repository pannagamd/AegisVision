"""Model evaluation, medical/classification metrics, and confusion matrix plotting."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader

from src.datasets.loaders import create_dataloaders
from src.models.factory import build_model
from src.utils import ensure_dir, get_device, load_config, save_json, set_seed, validate_config


def _safe_divide(numerator: float, denominator: float) -> float | None:
    """Return float division or None when denominator is zero."""
    if denominator == 0:
        return None
    return float(numerator / denominator)


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    y_prob: np.ndarray | None = None,
    class_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute accuracy, confusion matrix, sensitivity, specificity, and ROC-AUC.

    For binary tasks, top-level ``sensitivity`` and ``specificity`` correspond to
    the positive class (index 1). For multi-class tasks, they report the macro
    average across classes, alongside per-class values.
    """
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    if y_true_arr.size == 0:
        raise ValueError("Cannot compute metrics on empty predictions")
    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true_arr.shape} vs y_pred {y_pred_arr.shape}")

    if y_prob is not None:
        y_prob_arr = np.asarray(y_prob, dtype=np.float64)
        num_classes = y_prob_arr.shape[1] if y_prob_arr.ndim == 2 else 2
    elif class_names is not None:
        y_prob_arr = None
        num_classes = len(class_names)
    else:
        y_prob_arr = None
        num_classes = int(max(y_true_arr.max(), y_pred_arr.max())) + 1

    labels = list(range(num_classes))
    resolved_names = (
        list(class_names) if class_names is not None else [str(idx) for idx in labels]
    )

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    acc = float(accuracy_score(y_true_arr, y_pred_arr))

    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    tn = float(cm.sum()) - (tp + fp + fn)
    supports = cm.sum(axis=1).astype(int)

    per_class: dict[str, dict[str, float | int | None]] = {}
    sens_list: list[float] = []
    spec_list: list[float] = []

    for idx, name in enumerate(resolved_names):
        sens = _safe_divide(tp[idx], tp[idx] + fn[idx])
        spec = _safe_divide(tn[idx], tn[idx] + fp[idx])
        if sens is not None:
            sens_list.append(sens)
        if spec is not None:
            spec_list.append(spec)
        per_class[name] = {
            "sensitivity": sens,
            "specificity": spec,
            "support": int(supports[idx]),
        }

    if num_classes == 2:
        sensitivity = per_class[resolved_names[1]]["sensitivity"]
        specificity = per_class[resolved_names[1]]["specificity"]
    else:
        sensitivity = float(np.mean(sens_list)) if sens_list else None
        specificity = float(np.mean(spec_list)) if spec_list else None
    balanced_accuracy = float(np.mean(sens_list)) if sens_list else None

    auc: float | None = None
    auc_note: str | None = None
    if y_prob_arr is not None:
        unique_classes = np.unique(y_true_arr)
        try:
            if num_classes == 2:
                if len(unique_classes) == 2:
                    probs_pos = y_prob_arr[:, 1] if y_prob_arr.ndim == 2 else y_prob_arr
                    auc = float(roc_auc_score(y_true_arr, probs_pos))
                else:
                    auc_note = "AUC undefined: only one class present in ground truth"
            else:
                if len(unique_classes) == num_classes:
                    auc = float(
                        roc_auc_score(y_true_arr, y_prob_arr, multi_class="ovr", average="macro")
                    )
                else:
                    auc_note = (
                        f"AUC undefined: {len(unique_classes)}/{num_classes} classes present in ground truth"
                    )
        except ValueError as exc:
            auc_note = f"AUC computation skipped: {exc}"

    result: dict[str, Any] = {
        "num_samples": int(y_true_arr.size),
        "num_classes": int(num_classes),
        "accuracy": acc,
        "balanced_accuracy": balanced_accuracy,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "auc": auc,
        "confusion_matrix": cm.tolist(),
        "class_names": resolved_names,
        "per_class": per_class,
    }
    if auc_note is not None:
        result["auc_note"] = auc_note
    return result


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    class_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run inference on a DataLoader and compute full evaluation metrics."""
    model.eval()
    model.to(device)

    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for images, targets in dataloader:
        images = images.to(device)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        all_targets.append(targets.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)
    y_prob = np.concatenate(all_probs, axis=0)

    return compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        class_names=class_names,
    )


def save_confusion_matrix_plot(
    cm: np.ndarray | Sequence[Sequence[int]],
    class_names: Sequence[str] | None,
    save_path: str | Path,
    title: str = "Confusion Matrix",
) -> Path:
    """Render and save a confusion matrix heatmap as a PNG file."""
    cm_arr = np.asarray(cm, dtype=np.int64)
    num_classes = cm_arr.shape[0]
    labels = list(class_names) if class_names is not None else [str(i) for i in range(num_classes)]

    out_path = Path(save_path)
    ensure_dir(out_path.parent)

    figsize = (7, 6) if num_classes <= 12 else (11, 9)
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    if num_classes <= 20:
        ticks = np.arange(num_classes)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)

    if num_classes <= 15:
        threshold = cm_arr.max() / 2.0 if cm_arr.size > 0 else 0.0
        for i in range(num_classes):
            for j in range(num_classes):
                color = "white" if cm_arr[i, j] > threshold else "black"
                ax.text(j, i, str(cm_arr[i, j]), ha="center", va="center", color=color, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def evaluate_checkpoint(
    config: dict[str, Any],
    checkpoint_path: str | Path,
    split: str = "test",
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Load a saved checkpoint and evaluate it on the requested dataset split."""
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
    class_names = ckpt.get("class_names", bundle.class_names)

    model_cfg = dict(config)
    model_cfg["model"] = dict(config.get("model", {}))
    model_cfg["model"]["pretrained"] = False  # Checkpoint supplies weights
    model = build_model(model_cfg, num_classes=num_classes)
    model.load_state_dict(ckpt["model_state_dict"])

    metrics = evaluate_model(
        model=model,
        dataloader=split_map[split],
        device=resolved_device,
        class_names=class_names,
    )
    metrics["experiment_name"] = config.get("experiment_name", "experiment")
    metrics["split"] = split
    metrics["checkpoint_path"] = str(checkpoint_path)

    eval_cfg = config.get("evaluation", {})
    exp_name = metrics["experiment_name"]
    metrics_path = Path(eval_cfg.get("metrics_dir", "results/metrics")) / f"{exp_name}_{split}_metrics.json"
    cm_path = (
        Path(eval_cfg.get("confusion_matrix_dir", "results/confusion_matrices"))
        / f"{exp_name}_{split}_cm.png"
    )

    save_json(metrics, metrics_path)
    save_confusion_matrix_plot(
        cm=metrics["confusion_matrix"],
        class_names=class_names,
        save_path=cm_path,
        title=f"{exp_name} ({split}) Confusion Matrix",
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained AegisVision ResNet-18 checkpoint.")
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

    metrics = evaluate_checkpoint(config=config, checkpoint_path=args.checkpoint, split=args.split)
    print(
        f"Evaluation complete | split={args.split} | accuracy={metrics['accuracy']:.4f} "
        f"| balanced_acc={metrics['balanced_accuracy']} "
        f"| auc={metrics['auc']} | sensitivity={metrics['sensitivity']} | specificity={metrics['specificity']}"
    )


if __name__ == "__main__":
    main()
