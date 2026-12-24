"""Dataset loading, transforms, and reproducible stratified splitting."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import json
from pathlib import Path
import random
from typing import Any, Iterator, Sequence
import warnings

import medmnist
import numpy as np
import torch
from medmnist import INFO
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder

from src.utils import ensure_dir


@dataclass
class DataBundle:
    """Container holding train/val/test DataLoaders and dataset metadata."""

    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    num_classes: int
    class_names: list[str]
    split_sizes: dict[str, int]
    class_to_idx: dict[str, int] = field(default_factory=dict)
    class_counts: dict[str, dict[str, int]] = field(default_factory=dict)


def _to_rgb(image: Image.Image) -> Image.Image:
    """Convert any PIL image (e.g., grayscale or RGBA) to 3-channel RGB."""
    return image.convert("RGB") if image.mode != "RGB" else image


def _extract_scalar_label(target: Any) -> int:
    """Convert MedMNIST array-like target labels into a scalar Python int."""
    arr = np.asarray(target).reshape(-1)
    return int(arr[0])


def build_transforms(
    image_size: int,
    augmentation_cfg: dict[str, Any] | None = None,
) -> tuple[transforms.Compose, transforms.Compose]:
    """Build train and eval transforms outputting [0, 1] RGB tensors.

    Normalization is intentionally omitted here because ``AegisResNet18``
    applies ImageNet normalization inside ``forward``.
    """
    aug = augmentation_cfg or {}
    train_ops: list[Any] = [
        transforms.Resize((image_size, image_size)),
        transforms.Lambda(_to_rgb),
    ]

    if bool(aug.get("random_horizontal_flip", False)):
        train_ops.append(transforms.RandomHorizontalFlip(p=0.5))

    rotation_deg = float(aug.get("random_rotation_degrees", 0.0))
    if rotation_deg > 0.0:
        train_ops.append(transforms.RandomRotation(degrees=rotation_deg))

    train_ops.append(transforms.ToTensor())

    eval_ops = [
        transforms.Resize((image_size, image_size)),
        transforms.Lambda(_to_rgb),
        transforms.ToTensor(),
    ]

    return transforms.Compose(train_ops), transforms.Compose(eval_ops)


class _IsolatedTransformRNG:
    """Isolated per-dataset / per-worker RNG state for deterministic transforms."""

    def __init__(self, seed: int | None) -> None:
        self.seed = seed
        self._initialized = False
        self._torch_state: torch.Tensor | None = None
        self._py_state: Any = None
        self._np_state: Any = None

    def _ensure_initialized(self) -> None:
        if self._initialized or self.seed is None:
            return
        effective_seed = int(self.seed)

        gen = torch.Generator()
        gen.manual_seed(effective_seed)
        self._torch_state = gen.get_state()
        self._py_state = random.Random(effective_seed).getstate()
        self._np_state = np.random.RandomState(effective_seed).get_state()
        self._initialized = True

    @contextlib.contextmanager
    def activate(self) -> Iterator[None]:
        if self.seed is None or torch.utils.data.get_worker_info() is not None:
            yield
            return
        self._ensure_initialized()
        prev_torch = torch.get_rng_state()
        prev_py = random.getstate()
        prev_np = np.random.get_state()
        try:
            torch.set_rng_state(self._torch_state)
            random.setstate(self._py_state)
            np.random.set_state(self._np_state)
            yield
        finally:
            self._torch_state = torch.get_rng_state()
            self._py_state = random.getstate()
            self._np_state = np.random.get_state()
            torch.set_rng_state(prev_torch)
            random.setstate(prev_py)
            np.random.set_state(prev_np)


class TransformSubset(Dataset):
    """Subset of an ImageFolder dataset with its own split-specific transform."""

    def __init__(
        self,
        base_dataset: ImageFolder,
        indices: Sequence[int],
        transform: transforms.Compose | None = None,
        seed: int | None = None,
    ) -> None:
        self.base_dataset = base_dataset
        self.indices = [int(i) for i in indices]
        self.transform = transform
        self._rng = _IsolatedTransformRNG(seed)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, target = self.base_dataset.samples[self.indices[idx]]
        image = _to_rgb(self.base_dataset.loader(path))
        if self.transform is not None:
            with self._rng.activate():
                image = self.transform(image)
        return image, int(target)


def stratified_train_val_test_split(
    targets: Sequence[int],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Perform reproducible stratified 70:15:15 train/validation/test splitting.

    Classes too small for two-stage scikit-learn stratification (e.g. fewer than
    5 samples under a 70:15:15 split) are distributed per-class with a warning
    instead of raising a ValueError.
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if not np.isclose(total_ratio, 1.0, atol=1e-4):
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.4f}")
    if min(train_ratio, val_ratio, test_ratio) <= 0.0:
        raise ValueError("All split ratios (train, val, test) must be > 0")

    targets_arr = np.asarray(targets, dtype=np.int64)
    all_indices = np.arange(len(targets_arr))
    rng = np.random.default_rng(seed)

    # A class needs at least 1 train sample and at least 2 samples in (val + test)
    # after proportional allocation so both val and test receive >= 1 sample.
    unique_classes, counts = np.unique(targets_arr, return_counts=True)
    small_classes: set[int] = set()
    for cls, count in zip(unique_classes, counts):
        n_train_est = int(np.ceil(count * train_ratio))
        n_temp_est = int(count) - n_train_est
        if count < 3 or n_train_est < 1 or n_temp_est < 2:
            small_classes.add(int(cls))

    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []

    if small_classes:
        warnings.warn(
            f"Found {len(small_classes)} small class(es) {sorted(small_classes)} with too few "
            "samples for full two-stage stratification; splitting them per-class.",
            UserWarning,
            stacklevel=2,
        )
        for cls in sorted(small_classes):
            cls_idx = all_indices[targets_arr == cls].copy()
            rng.shuffle(cls_idx)
            n = len(cls_idx)
            if n == 1:
                train_parts.append(cls_idx)
            elif n == 2:
                train_parts.append(cls_idx[:1])
                val_parts.append(cls_idx[1:])
            else:
                n_val = max(1, int(round(n * val_ratio)))
                n_test = max(1, int(round(n * test_ratio)))
                if n_val + n_test >= n:
                    n_val = 1
                    n_test = 1
                n_train = n - n_val - n_test
                train_parts.append(cls_idx[:n_train])
                val_parts.append(cls_idx[n_train : n_train + n_val])
                test_parts.append(cls_idx[n_train + n_val :])

    normal_mask = ~np.isin(targets_arr, list(small_classes))
    if np.any(normal_mask):
        normal_indices = all_indices[normal_mask]
        normal_targets = targets_arr[normal_mask]

        train_idx, temp_idx, _, temp_targets = train_test_split(
            normal_indices,
            normal_targets,
            train_size=train_ratio,
            stratify=normal_targets,
            random_state=seed,
        )

        val_fraction_of_temp = val_ratio / (val_ratio + test_ratio)
        _, temp_counts = np.unique(temp_targets, return_counts=True)
        if np.min(temp_counts) >= 2:
            val_idx, test_idx = train_test_split(
                temp_idx,
                train_size=val_fraction_of_temp,
                stratify=temp_targets,
                random_state=seed,
            )
        else:
            val_idx, test_idx = train_test_split(
                temp_idx,
                train_size=val_fraction_of_temp,
                random_state=seed,
            )
        train_parts.append(train_idx)
        val_parts.append(val_idx)
        test_parts.append(test_idx)

    final_train = np.concatenate(train_parts) if train_parts else np.array([], dtype=np.int64)
    final_val = np.concatenate(val_parts) if val_parts else np.array([], dtype=np.int64)
    final_test = np.concatenate(test_parts) if test_parts else np.array([], dtype=np.int64)

    rng.shuffle(final_train)
    rng.shuffle(final_val)
    rng.shuffle(final_test)
    return final_train, final_val, final_test


def stratified_train_val_split(
    targets: Sequence[int],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Perform a reproducible stratified train/validation split (e.g. 85:15).

    Small classes that cannot supply at least one sample to both splits under
    scikit-learn stratification are split per-class with a warning.
    """
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be strictly between 0 and 1, got {val_ratio}")

    targets_arr = np.asarray(targets, dtype=np.int64)
    all_indices = np.arange(len(targets_arr))
    rng = np.random.default_rng(seed)

    unique_classes, counts = np.unique(targets_arr, return_counts=True)
    small_classes: set[int] = set()
    for cls, count in zip(unique_classes, counts):
        if count < 2 or int(np.floor(count * val_ratio)) < 1:
            small_classes.add(int(cls))

    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []

    if small_classes:
        warnings.warn(
            f"Found {len(small_classes)} small class(es) {sorted(small_classes)} with too few "
            "samples for stratified train/val splitting; splitting them per-class.",
            UserWarning,
            stacklevel=2,
        )
        for cls in sorted(small_classes):
            cls_idx = all_indices[targets_arr == cls].copy()
            rng.shuffle(cls_idx)
            if len(cls_idx) == 1:
                train_parts.append(cls_idx)
            else:
                n_val = max(1, int(round(len(cls_idx) * val_ratio)))
                if n_val >= len(cls_idx):
                    n_val = len(cls_idx) - 1
                train_parts.append(cls_idx[:-n_val])
                val_parts.append(cls_idx[-n_val:])

    normal_mask = ~np.isin(targets_arr, list(small_classes))
    if np.any(normal_mask):
        normal_indices = all_indices[normal_mask]
        normal_targets = targets_arr[normal_mask]
        train_idx, val_idx = train_test_split(
            normal_indices,
            test_size=val_ratio,
            stratify=normal_targets,
            random_state=seed,
        )
        train_parts.append(train_idx)
        val_parts.append(val_idx)

    final_train = np.concatenate(train_parts) if train_parts else np.array([], dtype=np.int64)
    final_val = np.concatenate(val_parts) if val_parts else np.array([], dtype=np.int64)
    rng.shuffle(final_train)
    rng.shuffle(final_val)
    return final_train, final_val


class ManifestDataset(Dataset):
    """Dataset backed by a persisted split manifest JSON with relative paths."""

    def __init__(
        self,
        data_dir: Path,
        entries: Sequence[dict[str, Any]],
        transform: transforms.Compose | None = None,
        seed: int | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.entries = list(entries)
        self.transform = transform
        self._rng = _IsolatedTransformRNG(seed)
        self.samples: list[tuple[Path, int]] = []
        for entry in self.entries:
            img_path = self.data_dir / Path(entry["rel_path"])
            if not img_path.is_file():
                raise FileNotFoundError(f"Manifest image not found: {img_path}")
            self.samples.append((img_path, int(entry["class_idx"])))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, target = self.samples[idx]
        with Image.open(path) as img:
            img.load()
            image = _to_rgb(img).copy()
        if self.transform is not None:
            with self._rng.activate():
                image = self.transform(image)
        return image, target


def _compute_class_counts(targets: Sequence[int], class_names: Sequence[str]) -> dict[str, int]:
    """Count samples per class name in deterministic class-index order."""
    counts = {name: 0 for name in class_names}
    for t in targets:
        name = class_names[int(t)]
        counts[name] = counts.get(name, 0) + 1
    return counts


def _seed_worker(worker_id: int) -> None:
    """Seed NumPy and Python stdlib RNGs inside each DataLoader worker."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _make_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    seed: int = 42,
) -> DataLoader:
    """Create a DataLoader with deterministic generator and worker seeding."""
    effective_pin_memory = bool(pin_memory and torch.cuda.is_available())
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=effective_pin_memory,
        worker_init_fn=_seed_worker,
        generator=generator,
    )


def _load_image_folder_bundle(
    data_cfg: dict[str, Any],
    train_transform: transforms.Compose,
    eval_transform: transforms.Compose,
    seed: int,
) -> DataBundle:
    """Load a class-per-folder dataset and apply stratified 70:15:15 splitting."""
    data_dir = Path(data_cfg["data_dir"])
    if not data_dir.is_dir():
        raise FileNotFoundError(f"ImageFolder dataset directory not found: {data_dir}")

    base_dataset = ImageFolder(root=str(data_dir))
    if len(base_dataset) == 0:
        raise ValueError(f"No images found in ImageFolder directory: {data_dir}")

    ratios = data_cfg.get("split_ratios", {"train": 0.70, "val": 0.15, "test": 0.15})
    train_idx, val_idx, test_idx = stratified_train_val_test_split(
        targets=base_dataset.targets,
        train_ratio=float(ratios.get("train", 0.70)),
        val_ratio=float(ratios.get("val", 0.15)),
        test_ratio=float(ratios.get("test", 0.15)),
        seed=seed,
    )

    train_ds = TransformSubset(base_dataset, train_idx, transform=train_transform, seed=seed)
    val_ds = TransformSubset(base_dataset, val_idx, transform=eval_transform, seed=seed)
    test_ds = TransformSubset(base_dataset, test_idx, transform=eval_transform, seed=seed)

    batch_size = int(data_cfg.get("batch_size", 64))
    num_workers = int(data_cfg.get("num_workers", 2))
    pin_memory = bool(data_cfg.get("pin_memory", True))

    return DataBundle(
        train_loader=_make_dataloader(train_ds, batch_size, True, num_workers, pin_memory, seed),
        val_loader=_make_dataloader(val_ds, batch_size, False, num_workers, pin_memory, seed),
        test_loader=_make_dataloader(test_ds, batch_size, False, num_workers, pin_memory, seed),
        num_classes=len(base_dataset.classes),
        class_names=list(base_dataset.classes),
        split_sizes={"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        class_to_idx={str(k): int(v) for k, v in base_dataset.class_to_idx.items()},
        class_counts={
            "train": _compute_class_counts([base_dataset.targets[int(i)] for i in train_idx], base_dataset.classes),
            "val": _compute_class_counts([base_dataset.targets[int(i)] for i in val_idx], base_dataset.classes),
            "test": _compute_class_counts([base_dataset.targets[int(i)] for i in test_idx], base_dataset.classes),
        },
    )


def _load_train_test_image_folder_bundle(
    data_cfg: dict[str, Any],
    train_transform: transforms.Compose,
    eval_transform: transforms.Compose,
    seed: int,
) -> DataBundle:
    """Load an official train/test class-per-folder dataset (e.g. Indian Traffic Signs).

    Only ``<data_dir>/train`` is split into training and validation subsets
    (default 85% train / 15% validation). ``<data_dir>/test`` is reserved
    strictly for final test evaluation.
    """
    data_dir = Path(data_cfg["data_dir"])
    train_dir = data_dir / "train"
    test_dir = data_dir / "test"

    if not train_dir.is_dir():
        raise FileNotFoundError(f"Official train directory not found: {train_dir}")
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Official test directory not found: {test_dir}")

    train_base = ImageFolder(root=str(train_dir))
    test_base = ImageFolder(root=str(test_dir))
    if len(train_base) == 0:
        raise ValueError(f"No images found in official train directory: {train_dir}")
    if len(test_base) == 0:
        raise ValueError(f"No images found in official test directory: {test_dir}")

    train_classes = set(train_base.classes)
    test_classes = set(test_base.classes)
    if train_classes != test_classes:
        missing_in_test = sorted(train_classes - test_classes)
        extra_in_test = sorted(test_classes - train_classes)
        raise ValueError(
            "Train and test directories do not contain the same classes. "
            f"Missing in test: {missing_in_test}; extra in test: {extra_in_test}"
        )

    if train_base.class_to_idx != test_base.class_to_idx:
        raise ValueError("Class-to-index mismatch between train and test ImageFolder mappings")

    expected_num_classes = data_cfg.get("num_classes")
    if expected_num_classes is not None and len(train_base.classes) != int(expected_num_classes):
        raise ValueError(
            f"Expected {int(expected_num_classes)} classes in train and test, "
            f"but found {len(train_base.classes)}"
        )

    val_ratio = float(data_cfg.get("val_ratio", 0.15))
    train_idx, val_idx = stratified_train_val_split(
        targets=train_base.targets,
        val_ratio=val_ratio,
        seed=seed,
    )

    train_ds = TransformSubset(train_base, train_idx, transform=train_transform, seed=seed)
    val_ds = TransformSubset(train_base, val_idx, transform=eval_transform, seed=seed)
    test_ds = TransformSubset(
        test_base,
        list(range(len(test_base))),
        transform=eval_transform,
        seed=seed,
    )

    batch_size = int(data_cfg.get("batch_size", 64))
    num_workers = int(data_cfg.get("num_workers", 2))
    pin_memory = bool(data_cfg.get("pin_memory", True))

    return DataBundle(
        train_loader=_make_dataloader(train_ds, batch_size, True, num_workers, pin_memory, seed),
        val_loader=_make_dataloader(val_ds, batch_size, False, num_workers, pin_memory, seed),
        test_loader=_make_dataloader(test_ds, batch_size, False, num_workers, pin_memory, seed),
        num_classes=len(train_base.classes),
        class_names=list(train_base.classes),
        split_sizes={"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        class_to_idx={str(k): int(v) for k, v in train_base.class_to_idx.items()},
        class_counts={
            "train": _compute_class_counts([train_base.targets[int(i)] for i in train_idx], train_base.classes),
            "val": _compute_class_counts([train_base.targets[int(i)] for i in val_idx], train_base.classes),
            "test": _compute_class_counts(test_base.targets, train_base.classes),
        },
    )


def _load_manifest_bundle(
    data_cfg: dict[str, Any],
    train_transform: transforms.Compose,
    eval_transform: transforms.Compose,
    seed: int,
) -> DataBundle:
    """Load train/val/test splits from a persisted split manifest JSON."""
    manifest_path = Path(data_cfg["manifest_path"])
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    if "schema_version" not in manifest or "splits" not in manifest:
        raise ValueError(f"Invalid manifest format in {manifest_path}")

    splits = manifest["splits"]
    for split_name in ("train", "val", "test"):
        if split_name not in splits:
            raise ValueError(f"Manifest missing required split '{split_name}'")

    seen: dict[str, str] = {}
    for split_name in ("train", "val", "test"):
        for entry in splits[split_name]:
            rel_path = entry["rel_path"]
            if rel_path in seen:
                raise ValueError(
                    f"Manifest leakage: '{rel_path}' appears in both '{seen[rel_path]}' and '{split_name}'"
                )
            seen[rel_path] = split_name

    num_classes = int(manifest["num_classes"])
    expected_num_classes = data_cfg.get("num_classes")
    if expected_num_classes is not None and num_classes != int(expected_num_classes):
        raise ValueError(
            f"Manifest num_classes={num_classes} does not match config num_classes={int(expected_num_classes)}"
        )

    class_names = list(manifest["class_names"])
    class_to_idx = {str(k): int(v) for k, v in manifest["class_to_idx"].items()}
    data_dir = Path(data_cfg["data_dir"])

    train_ds = ManifestDataset(
        data_dir=data_dir, entries=splits["train"], transform=train_transform, seed=seed
    )
    val_ds = ManifestDataset(
        data_dir=data_dir, entries=splits["val"], transform=eval_transform, seed=seed
    )
    test_ds = ManifestDataset(
        data_dir=data_dir, entries=splits["test"], transform=eval_transform, seed=seed
    )

    batch_size = int(data_cfg.get("batch_size", 64))
    num_workers = int(data_cfg.get("num_workers", 2))
    pin_memory = bool(data_cfg.get("pin_memory", True))

    return DataBundle(
        train_loader=_make_dataloader(train_ds, batch_size, True, num_workers, pin_memory, seed),
        val_loader=_make_dataloader(val_ds, batch_size, False, num_workers, pin_memory, seed),
        test_loader=_make_dataloader(test_ds, batch_size, False, num_workers, pin_memory, seed),
        num_classes=num_classes,
        class_names=class_names,
        split_sizes={"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        class_to_idx=class_to_idx,
        class_counts=manifest.get("class_counts", {}),
    )


def _load_medmnist_bundle(
    data_cfg: dict[str, Any],
    train_transform: transforms.Compose,
    eval_transform: transforms.Compose,
) -> DataBundle:
    """Load official train/val/test splits for a MedMNIST2D dataset."""
    dataset_name = str(data_cfg["dataset_name"]).lower()
    if dataset_name not in INFO:
        raise ValueError(f"Unknown MedMNIST dataset '{dataset_name}'")

    info = INFO[dataset_name]
    dataset_cls = getattr(medmnist, info["python_class"])
    download = bool(data_cfg.get("download", True))
    data_dir = Path(data_cfg["data_dir"])
    if download:
        ensure_dir(data_dir)
    elif not data_dir.is_dir():
        raise FileNotFoundError(f"MedMNIST dataset directory not found: {data_dir}")
    medmnist_size = data_cfg.get("medmnist_size", None)
    if medmnist_size is not None:
        medmnist_size = int(medmnist_size)

    common_kwargs: dict[str, Any] = {
        "root": str(data_dir),
        "download": download,
        "as_rgb": True,
        "target_transform": _extract_scalar_label,
    }
    if medmnist_size is not None:
        common_kwargs["size"] = medmnist_size

    train_ds = dataset_cls(split="train", transform=train_transform, **common_kwargs)
    val_ds = dataset_cls(split="val", transform=eval_transform, **common_kwargs)
    test_ds = dataset_cls(split="test", transform=eval_transform, **common_kwargs)

    label_map = info["label"]
    class_names = [str(label_map[str(i)]) for i in range(len(label_map))]

    batch_size = int(data_cfg.get("batch_size", 64))
    num_workers = int(data_cfg.get("num_workers", 2))
    pin_memory = bool(data_cfg.get("pin_memory", True))

    class_counts: dict[str, dict[str, int]] = {}
    for split_name, ds in (("train", train_ds), ("val", val_ds), ("test", test_ds)):
        raw_labels = getattr(ds, "labels", None)
        if raw_labels is not None:
            flat_labels = np.asarray(raw_labels).reshape(-1).astype(int).tolist()
            class_counts[split_name] = _compute_class_counts(flat_labels, class_names)

    return DataBundle(
        train_loader=_make_dataloader(train_ds, batch_size, True, num_workers, pin_memory),
        val_loader=_make_dataloader(val_ds, batch_size, False, num_workers, pin_memory),
        test_loader=_make_dataloader(test_ds, batch_size, False, num_workers, pin_memory),
        num_classes=len(class_names),
        class_names=class_names,
        split_sizes={"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        class_to_idx={name: idx for idx, name in enumerate(class_names)},
        class_counts=class_counts,
    )


def create_dataloaders(config: dict[str, Any]) -> DataBundle:
    """Create train, validation, and test DataLoaders from an experiment config."""
    data_cfg = config["data"]
    seed = int(config.get("seed", 42))
    image_size = int(data_cfg.get("image_size", 224))
    train_transform, eval_transform = build_transforms(
        image_size=image_size,
        augmentation_cfg=data_cfg.get("augmentation"),
    )

    if bool(data_cfg.get("require_manifest", False)) and not data_cfg.get("manifest_path"):
        raise ValueError("data.require_manifest is true, so data.manifest_path must be set")

    if data_cfg.get("manifest_path"):
        return _load_manifest_bundle(
            data_cfg=data_cfg,
            train_transform=train_transform,
            eval_transform=eval_transform,
            seed=seed,
        )

    dataset_type = str(data_cfg["dataset_type"]).lower()
    if dataset_type == "image_folder":
        return _load_image_folder_bundle(
            data_cfg=data_cfg,
            train_transform=train_transform,
            eval_transform=eval_transform,
            seed=seed,
        )
    if dataset_type == "train_test_image_folder":
        return _load_train_test_image_folder_bundle(
            data_cfg=data_cfg,
            train_transform=train_transform,
            eval_transform=eval_transform,
            seed=seed,
        )
    if dataset_type == "medmnist":
        return _load_medmnist_bundle(
            data_cfg=data_cfg,
            train_transform=train_transform,
            eval_transform=eval_transform,
        )
    raise ValueError(f"Unsupported dataset_type '{dataset_type}'")
