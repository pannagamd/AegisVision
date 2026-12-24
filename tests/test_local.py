"""Lightweight CPU-only local verification tests for AegisVision.

These tests use synthetic data and ``pretrained=False`` so they never download
datasets or pretrained ImageNet weights and never execute full training.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from src.attacks.fgsm import (
    evaluate_fgsm_robustness,
    fgsm_attack,
    save_accuracy_vs_epsilon_plot,
)
from src.datasets.loaders import (
    _extract_scalar_label,
    create_dataloaders,
    stratified_train_val_test_split,
)
from src.datasets.prepare_roadsigns import (
    compute_sha256,
    prepare_cleaned_roadsigns_dataset,
    prepare_roadsigns_dataset,
    validate_manifest_sha256_disjoint,
)
from src.evaluation.evaluate import (
    compute_classification_metrics,
    evaluate_checkpoint,
    evaluate_model,
    save_confusion_matrix_plot,
)
from src.evaluation.imagenet_eval import evaluate_imagenet_subset
from src.models.factory import build_model
from src.models.normalize import IMAGENET_MEAN, IMAGENET_STD, Normalize, wrap_with_normalize
from src.models.resnet import AegisResNet18, build_resnet18
from src.training.train import compute_training_class_weights, train_model
from src.utils import load_config, validate_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILES = [
    PROJECT_ROOT / "configs" / "roadsigns.yaml",
    PROJECT_ROOT / "configs" / "pneumoniamnist.yaml",
    PROJECT_ROOT / "configs" / "pathmnist.yaml",
    PROJECT_ROOT / "configs" / "roadsigns_resnet18_cleaned_v1.yaml",
    PROJECT_ROOT / "configs" / "pneumoniamnist_resnet18_baseline_v1.yaml",
    PROJECT_ROOT / "configs" / "pathmnist_resnet18_baseline_v1.yaml",
    PROJECT_ROOT / "configs" / "pneumoniamnist_resnet18_v2.yaml",
    PROJECT_ROOT / "configs" / "bloodmnist_resnet18_v1.yaml",
    PROJECT_ROOT / "configs" / "organamnist_resnet18_v1.yaml",
    PROJECT_ROOT / "configs" / "roadsigns_mobilenetv3_cleaned_v1.yaml",
]


def _create_synthetic_image_folder(
    root: Path,
    num_classes: int = 3,
    per_class: int = 20,
    seed: int = 42,
) -> Path:
    """Create a tiny class-per-folder RGB PNG dataset for testing."""
    rng = np.random.default_rng(seed)
    for c in range(num_classes):
        class_dir = root / f"class_{c}"
        class_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(per_class):
            arr = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(class_dir / f"img_{idx:03d}.png")
    return root


@pytest.mark.parametrize("config_path", CONFIG_FILES)
def test_config_loading_and_validation(config_path: Path) -> None:
    config = load_config(config_path)
    validate_config(config)
    assert "experiment_name" in config
    assert "data" in config and "model" in config and "training" in config


def test_resnet18_cpu_init_and_forward() -> None:
    model = AegisResNet18(num_classes=5, pretrained=False, dropout=0.1)
    model.eval()

    x_rgb = torch.rand(2, 3, 64, 64)
    logits = model(x_rgb)
    assert logits.shape == (2, 5)

    x_gray = torch.rand(2, 1, 64, 64)
    logits_gray = model(x_gray)
    assert logits_gray.shape == (2, 5)

    model.replace_head(num_classes=2, dropout=0.0)
    assert model(x_rgb).shape == (2, 2)

    model.set_backbone_trainable(False)
    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert all("fc." in name for name in trainable_names)


def test_normalize_wrapper_consistency_and_compat() -> None:
    norm = Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    model = AegisResNet18(num_classes=4, pretrained=False)
    model.eval()

    # Existing checkpoint keys must remain intact for strict=True loading.
    state_keys = set(model.state_dict().keys())
    assert "mean" in state_keys
    assert "std" in state_keys
    assert any(k.startswith("backbone.") for k in state_keys)

    x_rgb = torch.rand(2, 3, 32, 32)
    x_gray = torch.rand(2, 1, 32, 32)
    assert torch.allclose(norm(x_rgb), model.normalize(x_rgb))
    assert torch.allclose(norm(x_gray), model.normalize(x_gray))

    wrapped = wrap_with_normalize(model.backbone, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    wrapped.eval()
    assert torch.allclose(wrapped(x_rgb), model(x_rgb))
    assert torch.allclose(wrapped(x_gray), model(x_gray))

    with pytest.raises(ValueError, match="Expected 4D"):
        norm(torch.rand(3, 32, 32))
    with pytest.raises(ValueError, match="Expected 1 or 3"):
        norm(torch.rand(2, 4, 32, 32))
    with pytest.raises(ValueError, match="strictly positive"):
        Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 0.0, 1.0))


def test_build_resnet18_from_config() -> None:
    cfg = load_config(PROJECT_ROOT / "configs" / "pneumoniamnist.yaml")
    cfg["model"]["pretrained"] = False
    model = build_resnet18(cfg)
    assert model.num_classes == 2


def test_image_folder_loader_and_stratified_split(tmp_path: Path) -> None:
    data_dir = _create_synthetic_image_folder(tmp_path / "roadsigns", num_classes=3, per_class=20)
    cfg = load_config(PROJECT_ROOT / "configs" / "roadsigns.yaml")
    cfg["data"]["dataset_type"] = "image_folder"
    cfg["data"]["data_dir"] = str(data_dir)
    cfg["data"]["image_size"] = 32
    cfg["data"]["batch_size"] = 8
    cfg["data"]["num_workers"] = 0
    cfg["data"]["pin_memory"] = False

    bundle = create_dataloaders(cfg)
    assert bundle.num_classes == 3
    assert bundle.class_names == ["class_0", "class_1", "class_2"]
    assert bundle.split_sizes == {"train": 42, "val": 9, "test": 9}

    images, labels = next(iter(bundle.train_loader))
    assert images.shape == (8, 3, 32, 32)
    assert 0.0 <= float(images.min()) <= float(images.max()) <= 1.0
    assert labels.dtype == torch.int64

    # Reproducibility check for stratified split
    targets = [c for c in range(3) for _ in range(20)]
    tr1, va1, te1 = stratified_train_val_test_split(targets, seed=42)
    tr2, va2, te2 = stratified_train_val_test_split(targets, seed=42)
    assert np.array_equal(tr1, tr2)
    assert np.array_equal(va1, va2)
    assert np.array_equal(te1, te2)


def test_stratified_split_handles_tiny_classes() -> None:
    # Classes with 1..6 and 20 samples should split cleanly with a warning
    targets = [0] * 1 + [1] * 2 + [2] * 3 + [3] * 4 + [4] * 5 + [5] * 6 + [6] * 20
    with pytest.warns(UserWarning, match="small class"):
        tr, va, te = stratified_train_val_test_split(targets, seed=42)
    all_assigned = np.sort(np.concatenate([tr, va, te]))
    assert np.array_equal(all_assigned, np.arange(len(targets)))
    assert len(np.intersect1d(tr, va)) == 0
    assert len(np.intersect1d(tr, te)) == 0
    assert len(np.intersect1d(va, te)) == 0


def test_train_test_image_folder_loader(tmp_path: Path) -> None:
    dataset_root = tmp_path / "Dataset"
    _create_synthetic_image_folder(dataset_root / "train", num_classes=3, per_class=20)
    _create_synthetic_image_folder(dataset_root / "test", num_classes=3, per_class=5)

    cfg = load_config(PROJECT_ROOT / "configs" / "roadsigns.yaml")
    assert cfg["data"]["dataset_type"] == "train_test_image_folder"
    assert cfg["data"]["num_classes"] == 85

    # Default num_classes=85 should reject a 3-class dataset
    cfg["data"]["data_dir"] = str(dataset_root)
    with pytest.raises(ValueError, match="Expected 85 classes"):
        create_dataloaders(cfg)

    cfg["data"]["num_classes"] = 3
    cfg["data"]["image_size"] = 32
    cfg["data"]["batch_size"] = 8
    cfg["data"]["num_workers"] = 0
    cfg["data"]["pin_memory"] = False

    bundle1 = create_dataloaders(cfg)
    bundle2 = create_dataloaders(cfg)
    assert bundle1.num_classes == 3
    assert bundle1.class_names == ["class_0", "class_1", "class_2"]
    assert bundle1.split_sizes == {"train": 51, "val": 9, "test": 15}

    # Verify reproducibility of train/val split from official train folder
    assert bundle1.train_loader.dataset.indices == bundle2.train_loader.dataset.indices
    assert bundle1.val_loader.dataset.indices == bundle2.val_loader.dataset.indices

    # Verify official test images are never present in train or val
    train_paths = {
        Path(bundle1.train_loader.dataset.base_dataset.samples[i][0])
        for i in bundle1.train_loader.dataset.indices
    }
    val_paths = {
        Path(bundle1.val_loader.dataset.base_dataset.samples[i][0])
        for i in bundle1.val_loader.dataset.indices
    }
    test_paths = {
        Path(bundle1.test_loader.dataset.base_dataset.samples[i][0])
        for i in bundle1.test_loader.dataset.indices
    }
    assert all(p.parts[-3] == "train" for p in train_paths | val_paths)
    assert all(p.parts[-3] == "test" for p in test_paths)
    assert train_paths.isdisjoint(test_paths)
    assert val_paths.isdisjoint(test_paths)

    # Verify mismatch between train and test classes raises ValueError
    extra_cls_dir = dataset_root / "test" / "class_extra"
    extra_cls_dir.mkdir(parents=True)
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8), mode="RGB").save(extra_cls_dir / "x.png")
    with pytest.raises(ValueError, match="do not contain the same classes"):
        create_dataloaders(cfg)


def test_medmnist_loader_mocked_no_download(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class DummyMedMNIST(torch.utils.data.Dataset):
        def __init__(self, split, transform=None, target_transform=None, download=False, as_rgb=False, root="", size=None):
            self.split = split
            self.transform = transform
            self.target_transform = target_transform
            self.length = 6

        def __len__(self) -> int:
            return self.length

        def __getitem__(self, idx: int):
            img = Image.fromarray(np.full((28, 28, 3), idx * 20, dtype=np.uint8), mode="RGB")
            target = np.array([idx % 2], dtype=np.int64)
            if self.transform is not None:
                img = self.transform(img)
            if self.target_transform is not None:
                target = self.target_transform(target)
            return img, target

    import medmnist
    monkeypatch.setattr(medmnist, "PneumoniaMNIST", DummyMedMNIST)

    assert _extract_scalar_label(np.array([1])) == 1

    medmnist_dir = tmp_path / "medmnist"
    medmnist_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(PROJECT_ROOT / "configs" / "pneumoniamnist.yaml")
    cfg["data"]["data_dir"] = str(medmnist_dir)
    cfg["data"]["download"] = False
    cfg["data"]["image_size"] = 32
    cfg["data"]["batch_size"] = 4
    cfg["data"]["num_workers"] = 0
    cfg["data"]["pin_memory"] = False

    bundle = create_dataloaders(cfg)
    assert bundle.num_classes == 2
    assert bundle.class_names == ["normal", "pneumonia"]
    images, labels = next(iter(bundle.test_loader))
    assert images.shape == (4, 3, 32, 32)
    assert labels.dtype == torch.int64


def test_fgsm_attack_and_robustness_eval(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = AegisResNet18(num_classes=3, pretrained=False)
    model.eval()

    x = torch.rand(4, 3, 32, 32)
    y = torch.tensor([0, 1, 2, 1], dtype=torch.int64)

    adv_zero = fgsm_attack(model, x, y, epsilon=0.0)
    assert torch.allclose(adv_zero, x)

    eps = 0.05
    adv = fgsm_attack(model, x, y, epsilon=eps)
    assert adv.shape == x.shape
    assert float(adv.min()) >= 0.0 and float(adv.max()) <= 1.0
    max_diff = float((adv - x).abs().max())
    assert max_diff <= eps + 1e-6
    assert max_diff > 0.0

    loader = DataLoader(TensorDataset(x, y), batch_size=2)
    summary = evaluate_fgsm_robustness(
        model=model,
        dataloader=loader,
        epsilons=[0.0, 0.05],
        device=torch.device("cpu"),
    )
    assert len(summary["accuracies"]) == 2
    plot_path = save_accuracy_vs_epsilon_plot(
        epsilons=summary["epsilons"],
        accuracies=summary["accuracies"],
        save_path=tmp_path / "fgsm_curve.png",
    )
    assert plot_path.is_file() and plot_path.stat().st_size > 0


def test_evaluation_metrics_and_cm_plot(tmp_path: Path) -> None:
    # Binary metrics check
    y_true_bin = [0, 0, 1, 1, 1, 0]
    y_pred_bin = [0, 1, 1, 1, 0, 0]
    y_prob_bin = np.array(
        [[0.9, 0.1], [0.4, 0.6], [0.2, 0.8], [0.1, 0.9], [0.7, 0.3], [0.8, 0.2]]
    )
    bin_metrics = compute_classification_metrics(
        y_true_bin, y_pred_bin, y_prob_bin, class_names=["normal", "pneumonia"]
    )
    assert np.isclose(bin_metrics["accuracy"], 4 / 6)
    assert np.isclose(bin_metrics["sensitivity"], 2 / 3)
    assert np.isclose(bin_metrics["specificity"], 2 / 3)
    assert bin_metrics["auc"] is not None

    # Multi-class metrics check
    y_true_mc = [0, 1, 2, 0, 1, 2]
    y_pred_mc = [0, 1, 2, 0, 2, 1]
    y_prob_mc = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [0.7, 0.2, 0.1],
            [0.1, 0.3, 0.6],
            [0.1, 0.6, 0.3],
        ]
    )
    mc_metrics = compute_classification_metrics(
        y_true_mc, y_pred_mc, y_prob_mc, class_names=["c0", "c1", "c2"]
    )
    assert np.isclose(mc_metrics["accuracy"], 4 / 6)
    assert mc_metrics["auc"] is not None

    # Model evaluation + CM PNG export
    model = AegisResNet18(num_classes=2, pretrained=False)
    x = torch.rand(4, 3, 32, 32)
    y = torch.tensor([0, 1, 0, 1], dtype=torch.int64)
    eval_res = evaluate_model(model, DataLoader(TensorDataset(x, y), batch_size=2), torch.device("cpu"))
    assert eval_res["num_samples"] == 4

    cm_path = save_confusion_matrix_plot(
        cm=bin_metrics["confusion_matrix"],
        class_names=["normal", "pneumonia"],
        save_path=tmp_path / "cm.png",
    )
    assert cm_path.is_file() and cm_path.stat().st_size > 0


def test_training_pipeline_smoke_cpu(tmp_path: Path) -> None:
    data_dir = _create_synthetic_image_folder(tmp_path / "tiny_data", num_classes=2, per_class=10)
    cfg = load_config(PROJECT_ROOT / "configs" / "roadsigns.yaml")
    cfg["experiment_name"] = "smoke_test"
    cfg["data"]["dataset_type"] = "image_folder"
    cfg["data"]["data_dir"] = str(data_dir)
    cfg["data"]["image_size"] = 32
    cfg["data"]["batch_size"] = 4
    cfg["data"]["num_workers"] = 0
    cfg["data"]["pin_memory"] = False
    cfg["model"]["pretrained"] = False
    cfg["training"]["epochs"] = 1
    cfg["training"]["mixed_precision"] = False
    cfg["training"]["checkpoint_dir"] = str(tmp_path / "checkpoints")
    cfg["training"]["log_dir"] = str(tmp_path / "logs")

    summary = train_model(cfg, device=torch.device("cpu"))
    assert Path(summary["best_checkpoint"]).is_file()
    assert Path(summary["last_checkpoint"]).is_file()

    log_file = tmp_path / "logs" / "smoke_test_train_log.json"
    assert log_file.is_file()
    loaded_log = json.loads(log_file.read_text(encoding="utf-8"))
    assert len(loaded_log["history"]) == 1


def _snapshot_tree(root: Path) -> dict[str, str]:
    """Return {relative_posix_path: sha256} for every file under root."""
    return {
        p.relative_to(root).as_posix(): compute_sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_roadsigns_audit_duplicates_conflicts_leakage_and_manifest(tmp_path: Path) -> None:
    dataset_root = tmp_path / "Dataset"
    _create_synthetic_image_folder(dataset_root / "train", num_classes=3, per_class=10, seed=42)
    _create_synthetic_image_folder(dataset_root / "test", num_classes=3, per_class=4, seed=1042)

    # 1. Exact duplicate within train (same class)
    src_img = dataset_root / "train" / "class_0" / "img_000.png"
    (dataset_root / "train" / "class_0" / "dup_exact.png").write_bytes(src_img.read_bytes())

    # 2. Exact duplicate with conflicting label in train (class_0 -> class_1)
    (dataset_root / "train" / "class_1" / "dup_conflict.png").write_bytes(src_img.read_bytes())

    # 3. Exact train/test leakage (train class_2 image copied into test class_2)
    leak_src = dataset_root / "train" / "class_2" / "img_001.png"
    (dataset_root / "test" / "class_2" / "dup_leak.png").write_bytes(leak_src.read_bytes())

    # 4. Near-duplicate across train (class_0) and test (class_1) -> near-dup + leakage + conflict
    base_arr = np.full((32, 32, 3), 120, dtype=np.uint8)
    base_arr[:, 16:] = 200
    near_a = Image.fromarray(base_arr, mode="RGB")
    near_b_arr = base_arr.copy()
    near_b_arr[0, 0, 0] = 121  # 1-pixel tweak: different SHA-256, identical dHash
    near_b = Image.fromarray(near_b_arr, mode="RGB")
    near_a.save(dataset_root / "train" / "class_0" / "near_a.png")
    near_b.save(dataset_root / "test" / "class_1" / "near_b.png")

    before_snapshot = _snapshot_tree(dataset_root)

    manifest_path = tmp_path / "out" / "manifest.json"
    audit_path = tmp_path / "out" / "audit.json"
    audit1, manifest1 = prepare_roadsigns_dataset(
        data_dir=dataset_root,
        val_ratio=0.15,
        seed=42,
        expected_num_classes=3,
        hamming_threshold=5,
        manifest_out=manifest_path,
        audit_out=audit_path,
    )
    assert manifest1 is not None
    assert manifest_path.is_file() and audit_path.is_file()

    # Source dataset must remain 100% untouched (no deletion, move, or modification)
    after_snapshot = _snapshot_tree(dataset_root)
    assert before_snapshot == after_snapshot

    summary = audit1["summary"]
    assert audit1["auto_excluded"] is False
    assert summary["exact_duplicate_groups"] >= 2
    assert summary["exact_conflicting_label_groups"] >= 1
    assert summary["exact_train_test_leakage_groups"] >= 1
    assert summary["near_duplicate_pairs"] >= 1
    assert summary["near_train_test_leakage_pairs"] >= 1
    assert summary["near_conflicting_label_pairs"] >= 1

    # Manifest schema & disjoint splits & official test preservation
    assert manifest1["schema_version"] == "1.0"
    assert manifest1["num_classes"] == 3
    assert manifest1["class_to_idx"] == {"class_0": 0, "class_1": 1, "class_2": 2}
    train_paths = {e["rel_path"] for e in manifest1["splits"]["train"]}
    val_paths = {e["rel_path"] for e in manifest1["splits"]["val"]}
    test_paths = {e["rel_path"] for e in manifest1["splits"]["test"]}
    assert train_paths.isdisjoint(val_paths)
    assert train_paths.isdisjoint(test_paths)
    assert val_paths.isdisjoint(test_paths)
    assert all(p.startswith("test/") for p in test_paths)
    assert len(test_paths) == 14  # 3*4 + dup_leak + near_b

    # Deterministic split reproduction across repeated runs
    _, manifest2 = prepare_roadsigns_dataset(
        data_dir=dataset_root,
        val_ratio=0.15,
        seed=42,
        expected_num_classes=3,
        hamming_threshold=5,
        manifest_out=None,
        audit_out=None,
    )
    assert manifest2 is not None
    assert manifest1["splits"] == manifest2["splits"]

    # Manifest-backed DataLoader reload & deterministic batch reproduction (num_workers=0 and >0)
    for workers in (0, 2):
        cfg = load_config(PROJECT_ROOT / "configs" / "roadsigns.yaml")
        cfg["data"]["data_dir"] = str(dataset_root)
        cfg["data"]["manifest_path"] = str(manifest_path)
        cfg["data"]["num_classes"] = 3
        cfg["data"]["image_size"] = 32
        cfg["data"]["batch_size"] = 8
        cfg["data"]["num_workers"] = workers
        cfg["data"]["pin_memory"] = False
        validate_config(cfg)

        b1 = create_dataloaders(cfg)
        b2 = create_dataloaders(cfg)
        assert b1.split_sizes == manifest1["split_sizes"]
        assert b1.class_to_idx == manifest1["class_to_idx"]
        assert b1.class_counts == manifest1["class_counts"]

        imgs1_e1, lbls1_e1 = next(iter(b1.train_loader))
        imgs2_e1, lbls2_e1 = next(iter(b2.train_loader))
        assert torch.equal(lbls1_e1, lbls2_e1)
        assert torch.allclose(imgs1_e1, imgs2_e1)

        # Repeated epochs must advance augmentations while staying reproducible across loaders
        imgs1_e2, lbls1_e2 = next(iter(b1.train_loader))
        imgs2_e2, lbls2_e2 = next(iter(b2.train_loader))
        assert torch.equal(lbls1_e2, lbls2_e2)
        assert torch.allclose(imgs1_e2, imgs2_e2)
        assert not torch.allclose(imgs1_e1, imgs1_e2)

        val_imgs1, val_lbls1 = next(iter(b1.val_loader))
        val_imgs2, val_lbls2 = next(iter(b2.val_loader))
        assert torch.equal(val_lbls1, val_lbls2)
        assert torch.allclose(val_imgs1, val_imgs2)


def test_roadsigns_exact_duplicate_cleaning_policy(tmp_path: Path) -> None:
    dataset_root = tmp_path / "Dataset"
    _create_synthetic_image_folder(dataset_root / "train", num_classes=4, per_class=8, seed=42)
    _create_synthetic_image_folder(dataset_root / "test", num_classes=4, per_class=3, seed=1042)

    # Make class_3 in train contain ONLY a single image that also leaks into test -> becomes empty after cleaning
    c3_train = dataset_root / "train" / "class_3"
    for p in sorted(c3_train.glob("*.png"))[1:]:
        p.unlink()
    c3_only = next(c3_train.glob("*.png"))
    (dataset_root / "test" / "class_3" / "leak_c3.png").write_bytes(c3_only.read_bytes())

    # Same-label exact duplicate in class_0 -> deterministic keep min rel_path (dup_a < dup_z)
    c0_src = dataset_root / "train" / "class_0" / "img_000.png"
    (dataset_root / "train" / "class_0" / "img_000_dup_z.png").write_bytes(c0_src.read_bytes())

    # Conflicting-label exact duplicate across class_0 and class_1 -> both quarantined
    conflict_arr = np.full((32, 32, 3), 77, dtype=np.uint8)
    conflict_img = Image.fromarray(conflict_arr, mode="RGB")
    conflict_img.save(dataset_root / "train" / "class_0" / "conflict_x.png")
    conflict_img.save(dataset_root / "train" / "class_1" / "conflict_y.png")

    # Near-duplicate between train class_1 and test class_2 -> must NOT be excluded
    near_arr = np.full((32, 32, 3), 140, dtype=np.uint8)
    near_arr[:, 16:] = 220
    Image.fromarray(near_arr, mode="RGB").save(dataset_root / "train" / "class_1" / "near_keep.png")
    near_test = near_arr.copy()
    near_test[0, 0, 0] = 141
    Image.fromarray(near_test, mode="RGB").save(dataset_root / "test" / "class_2" / "near_test.png")

    before_snapshot = _snapshot_tree(dataset_root)

    # First generate original uncleaned manifest & audit
    orig_manifest_path = tmp_path / "out" / "roadsigns_manifest.json"
    orig_audit_path = tmp_path / "out" / "roadsigns_dataset_audit.json"
    prepare_roadsigns_dataset(
        data_dir=dataset_root,
        val_ratio=0.15,
        seed=42,
        expected_num_classes=4,
        hamming_threshold=5,
        manifest_out=orig_manifest_path,
        audit_out=orig_audit_path,
    )
    orig_manifest_bytes = orig_manifest_path.read_bytes()
    orig_audit_bytes = orig_audit_path.read_bytes()

    cleaned_manifest_path = tmp_path / "out" / "roadsigns_cleaned_manifest.json"
    cleaning_report_path = tmp_path / "out" / "roadsigns_cleaning_report.json"

    report1, cleaned1 = prepare_cleaned_roadsigns_dataset(
        data_dir=dataset_root,
        val_ratio=0.15,
        seed=42,
        expected_num_classes=4,
        hamming_threshold=5,
        cleaned_manifest_out=cleaned_manifest_path,
        cleaning_report_out=cleaning_report_path,
    )

    # Source dataset and original audit/manifest must remain completely untouched
    assert _snapshot_tree(dataset_root) == before_snapshot
    assert orig_manifest_path.read_bytes() == orig_manifest_bytes
    assert orig_audit_path.read_bytes() == orig_audit_bytes
    assert cleaned_manifest_path.is_file() and cleaning_report_path.is_file()

    # Check exclusion reasons
    reasons = report1["excluded_counts_by_reason"]
    assert reasons["exact_test_leakage"] == 1
    assert reasons["exact_conflicting_labels"] == 2
    assert reasons["exact_same_label_duplicate"] == 1
    assert report1["total_excluded"] == 4

    # Official test set preserved intact (4*3 + leak_c3 + near_test = 14)
    assert cleaned1["split_sizes"]["test"] == 14
    # Near-duplicate in train must still be present
    all_cleaned_train_paths = {
        e["rel_path"] for e in cleaned1["splits"]["train"] + cleaned1["splits"]["val"]
    }
    assert "train/class_1/near_keep.png" in all_cleaned_train_paths
    assert "train/class_0/img_000.png" in all_cleaned_train_paths
    assert "train/class_0/img_000_dup_z.png" not in all_cleaned_train_paths
    assert "train/class_0/conflict_x.png" not in all_cleaned_train_paths
    assert "train/class_1/conflict_y.png" not in all_cleaned_train_paths

    # Class mapping preserved and empty class reported explicitly
    assert cleaned1["num_classes"] == 4
    assert cleaned1["class_to_idx"] == {"class_0": 0, "class_1": 1, "class_2": 2, "class_3": 3}
    assert report1["empty_train_classes"] == ["class_3"]

    # Zero exact SHA-256 overlap across all three splits
    assert validate_manifest_sha256_disjoint(cleaned1) == {
        "train_val": 0,
        "train_test": 0,
        "val_test": 0,
    }

    # Deterministic reproduction
    report2, cleaned2 = prepare_cleaned_roadsigns_dataset(
        data_dir=dataset_root,
        val_ratio=0.15,
        seed=42,
        expected_num_classes=4,
        hamming_threshold=5,
        cleaned_manifest_out=None,
        cleaning_report_out=None,
    )
    assert cleaned1["splits"] == cleaned2["splits"]
    assert report1["excluded_records"] == report2["excluded_records"]

    # Reload via DataLoader
    cfg = load_config(PROJECT_ROOT / "configs" / "roadsigns.yaml")
    cfg["data"]["data_dir"] = str(dataset_root)
    cfg["data"]["manifest_path"] = str(cleaned_manifest_path)
    cfg["data"]["num_classes"] = 4
    cfg["data"]["image_size"] = 32
    cfg["data"]["batch_size"] = 8
    cfg["data"]["num_workers"] = 0
    cfg["data"]["pin_memory"] = False
    bundle = create_dataloaders(cfg)
    assert bundle.split_sizes == cleaned1["split_sizes"]


def test_require_manifest_blocks_fallback(tmp_path: Path) -> None:
    cfg = load_config(PROJECT_ROOT / "configs" / "roadsigns_resnet18_cleaned_v1.yaml")
    cfg["data"]["manifest_path"] = None
    with pytest.raises(ValueError, match="require_manifest"):
        validate_config(cfg)
    with pytest.raises(ValueError, match="require_manifest"):
        create_dataloaders(cfg)


def test_model_factory_and_mobilenet_eval_reload(tmp_path: Path) -> None:
    for arch in ("resnet18", "mobilenet_v3_small", "resnet50"):
        cfg = {
            "data": {"num_classes": 5},
            "model": {"architecture": arch, "pretrained": False, "dropout": 0.1, "freeze_backbone": False},
        }
        model = build_model(cfg)
        model.eval()
        out = model(torch.rand(2, 3, 64, 64))
        assert out.shape == (2, 5)

    # Train 1 epoch of mobilenet_v3_small and verify evaluate_checkpoint reloads it
    data_dir = _create_synthetic_image_folder(tmp_path / "mn_data", num_classes=3, per_class=8)
    cfg = load_config(PROJECT_ROOT / "configs" / "roadsigns.yaml")
    cfg["experiment_name"] = "mn_smoke"
    cfg["data"]["dataset_type"] = "image_folder"
    cfg["data"]["data_dir"] = str(data_dir)
    cfg["data"]["num_classes"] = 3
    cfg["data"]["image_size"] = 64
    cfg["data"]["batch_size"] = 4
    cfg["data"]["num_workers"] = 0
    cfg["data"]["pin_memory"] = False
    cfg["model"]["architecture"] = "mobilenet_v3_small"
    cfg["model"]["pretrained"] = False
    cfg["training"]["epochs"] = 1
    cfg["training"]["mixed_precision"] = False
    cfg["training"]["checkpoint_dir"] = str(tmp_path / "ckpt")
    cfg["training"]["log_dir"] = str(tmp_path / "logs")
    cfg["evaluation"]["metrics_dir"] = str(tmp_path / "logs")
    cfg["evaluation"]["confusion_matrix_dir"] = str(tmp_path / "cm")

    summary = train_model(cfg, device=torch.device("cpu"))
    metrics = evaluate_checkpoint(cfg, summary["best_checkpoint"], split="test", device=torch.device("cpu"))
    assert "balanced_accuracy" in metrics and metrics["num_classes"] == 3


def test_class_weights_and_resume_training(tmp_path: Path) -> None:
    data_dir = _create_synthetic_image_folder(tmp_path / "imb_data", num_classes=2, per_class=10)
    # Remove 5 images from class_0 so class_0=5, class_1=10
    for p in sorted((data_dir / "class_0").glob("*.png"))[5:]:
        p.unlink()

    cfg = load_config(PROJECT_ROOT / "configs" / "pneumoniamnist_resnet18_v2.yaml")
    cfg["experiment_name"] = "resume_test"
    cfg["data"]["dataset_type"] = "image_folder"
    cfg["data"]["data_dir"] = str(data_dir)
    cfg["data"]["image_size"] = 32
    cfg["data"]["batch_size"] = 4
    cfg["data"]["num_workers"] = 0
    cfg["data"]["pin_memory"] = False
    cfg["model"]["pretrained"] = False
    cfg["training"]["epochs"] = 1
    cfg["training"]["mixed_precision"] = False
    cfg["training"]["checkpoint_dir"] = str(tmp_path / "ckpt")
    cfg["training"]["log_dir"] = str(tmp_path / "logs")

    bundle = create_dataloaders(cfg)
    weights, counts = compute_training_class_weights(bundle, mode="balanced")
    assert weights is not None and weights.shape == (2,)
    assert counts["class_0"] < counts["class_1"]
    assert float(weights[0]) > float(weights[1])

    s1 = train_model(cfg, data_bundle=bundle, device=torch.device("cpu"))
    assert len(s1["history"]) == 1

    cfg["training"]["epochs"] = 2
    s2 = train_model(
        cfg,
        data_bundle=bundle,
        device=torch.device("cpu"),
        resume_from=s1["last_checkpoint"],
    )
    assert len(s2["history"]) == 2
    assert s2["history"][1]["epoch"] == 2

    # Teammate disposable fine-tuning check (no pretrained download)
    ckpt = torch.load(s2["best_checkpoint"], map_location="cpu", weights_only=False)
    m_cfg = load_config(PROJECT_ROOT / "configs" / "pneumoniamnist_resnet18_v2.yaml")
    m_cfg["model"]["pretrained"] = False
    m = build_model(m_cfg, num_classes=int(ckpt["num_classes"]))
    m.load_state_dict(ckpt["model_state_dict"], strict=True)
    m.train()
    opt = torch.optim.Adam(m.parameters(), lr=1e-4)
    loss = torch.nn.CrossEntropyLoss()(m(torch.rand(2, 3, 32, 32)), torch.tensor([0, 1]))
    opt.zero_grad()
    loss.backward()
    opt.step()


def test_imagenet_subset_eval_synthetic(tmp_path: Path) -> None:
    data_dir = _create_synthetic_image_folder(tmp_path / "inet_val", num_classes=5, per_class=3)
    cfg = load_config(PROJECT_ROOT / "configs" / "imagenet_resnet50_val1k.yaml")
    cfg["data"]["data_dir"] = str(data_dir)
    cfg["data"]["subset_size"] = 6
    cfg["data"]["num_classes"] = 5
    cfg["data"]["resize_size"] = 40
    cfg["data"]["image_size"] = 32
    cfg["data"]["batch_size"] = 3
    cfg["data"]["num_workers"] = 0
    cfg["data"]["pin_memory"] = False
    cfg["model"]["pretrained"] = False
    cfg["evaluation"]["metrics_dir"] = str(tmp_path / "metrics")
    cfg["evaluation"]["subset_manifest_out"] = str(tmp_path / "inet_manifest.json")

    res = evaluate_imagenet_subset(cfg, device=torch.device("cpu"))
    assert res["num_samples"] == 6
    assert 0.0 <= res["top1_accuracy"] <= 1.0
    assert Path(res["subset_manifest"]).is_file()
