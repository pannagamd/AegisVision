"""Non-destructive dataset audit and reproducible manifest generator for Road Signs.

Scans an official ``train/`` and ``test/`` class-per-folder dataset without
deleting, moving, renaming, or modifying any source image. Produces:
1. A reviewable audit report JSON covering exact (SHA-256) duplicates,
   perceptual near-duplicates (dHash), conflicting labels, and train/test leakage.
2. A versioned, deterministic train/val/test split manifest JSON preserving the
   official ``test/`` split and ``class_to_idx`` mapping.
"""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image
from torchvision.datasets import ImageFolder

from src.datasets.loaders import stratified_train_val_split
from src.utils import ensure_dir, load_config, save_json, set_seed

SCHEMA_VERSION = "1.0"
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


@dataclass(frozen=True)
class ImageRecord:
    """Metadata and content hashes for a single image file."""

    source_split: str  # "train" or "test"
    rel_path: str
    class_idx: int
    class_name: str
    sha256: str
    dhash_int: int
    dhash_hex: str


def compute_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_dhash(path: Path, hash_size: int = 8) -> tuple[int, str]:
    """Compute 64-bit difference hash (dHash) from an image file."""
    with Image.open(path) as img:
        gray = img.convert("L").resize(
            (hash_size + 1, hash_size), Image.Resampling.BILINEAR
        )
        pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.reshape(-1)
    packed = np.packbits(bits)
    dhash_int = int.from_bytes(packed.tobytes(), byteorder="big", signed=False)
    return dhash_int, f"{dhash_int:016x}"


def hamming_distance_matrix(hashes: np.ndarray, row_start: int, row_end: int) -> np.ndarray:
    """Compute Hamming distances from ``hashes[row_start:row_end]`` to all ``hashes``."""
    chunk = hashes[row_start:row_end, None]
    xored = np.bitwise_xor(chunk, hashes[None, :]).view(np.uint8)
    return _POPCOUNT_LUT[xored].reshape(row_end - row_start, len(hashes), 8).sum(axis=2)


def _scan_image_folder(
    base_dataset: ImageFolder,
    source_split: str,
    data_root: Path,
) -> list[ImageRecord]:
    """Collect immutable ImageRecord entries for every image in an ImageFolder."""
    records: list[ImageRecord] = []
    for path_str, target in base_dataset.samples:
        file_path = Path(path_str)
        rel_path = file_path.relative_to(data_root).as_posix()
        sha256 = compute_sha256(file_path)
        dhash_int, dhash_hex = compute_dhash(file_path)
        records.append(
            ImageRecord(
                source_split=source_split,
                rel_path=rel_path,
                class_idx=int(target),
                class_name=base_dataset.classes[int(target)],
                sha256=sha256,
                dhash_int=dhash_int,
                dhash_hex=dhash_hex,
            )
        )
    return records


def _count_classes(records: Sequence[ImageRecord], class_names: Sequence[str]) -> dict[str, int]:
    """Return ordered per-class counts for a sequence of ImageRecord."""
    counts = {name: 0 for name in class_names}
    for rec in records:
        counts[rec.class_name] = counts.get(rec.class_name, 0) + 1
    return counts


def audit_records(
    records: Sequence[ImageRecord],
    class_names: Sequence[str],
    hamming_threshold: int = 5,
    chunk_size: int = 512,
) -> dict[str, Any]:
    """Audit exact duplicates, perceptual near-duplicates, label conflicts, and leakage."""
    if hamming_threshold < 0:
        raise ValueError(f"hamming_threshold must be >= 0, got {hamming_threshold}")

    by_sha: dict[str, list[ImageRecord]] = defaultdict(list)
    for rec in records:
        by_sha[rec.sha256].append(rec)

    exact_groups: list[dict[str, Any]] = []
    exact_conflicting_labels: list[dict[str, Any]] = []
    exact_leakage: list[dict[str, Any]] = []

    for sha, grp in sorted(by_sha.items()):
        if len(grp) < 2:
            continue
        splits_present = sorted({r.source_split for r in grp})
        labels_present = sorted({r.class_name for r in grp})
        has_leakage = splits_present == ["test", "train"]
        has_conflict = len(labels_present) > 1
        group_entry = {
            "sha256": sha,
            "count": len(grp),
            "source_splits": splits_present,
            "classes": labels_present,
            "has_train_test_leakage": has_leakage,
            "has_conflicting_labels": has_conflict,
            "samples": [
                {
                    "source_split": r.source_split,
                    "rel_path": r.rel_path,
                    "class_name": r.class_name,
                    "class_idx": r.class_idx,
                }
                for r in grp
            ],
        }
        exact_groups.append(group_entry)
        if has_leakage:
            exact_leakage.append(group_entry)
        if has_conflict:
            exact_conflicting_labels.append(group_entry)

    # Near-duplicate search via dHash Hamming distance (excluding exact SHA-256 pairs)
    near_pairs: list[dict[str, Any]] = []
    near_leakage: list[dict[str, Any]] = []
    near_conflicts: list[dict[str, Any]] = []

    n = len(records)
    if n > 1:
        hash_arr = np.array([r.dhash_int for r in records], dtype=np.uint64)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            dists = hamming_distance_matrix(hash_arr, start, end)
            for local_i in range(end - start):
                i = start + local_i
                rec_i = records[i]
                # Only inspect upper triangle j > i
                row = dists[local_i, i + 1 :]
                matches = np.where(row <= hamming_threshold)[0]
                for offset in matches:
                    j = i + 1 + int(offset)
                    rec_j = records[j]
                    if rec_i.sha256 == rec_j.sha256:
                        continue
                    dist_val = int(row[offset])
                    is_leakage = rec_i.source_split != rec_j.source_split
                    is_conflict = rec_i.class_name != rec_j.class_name
                    pair_entry = {
                        "hamming_distance": dist_val,
                        "has_train_test_leakage": is_leakage,
                        "has_conflicting_labels": is_conflict,
                        "a": {
                            "source_split": rec_i.source_split,
                            "rel_path": rec_i.rel_path,
                            "class_name": rec_i.class_name,
                            "dhash": rec_i.dhash_hex,
                        },
                        "b": {
                            "source_split": rec_j.source_split,
                            "rel_path": rec_j.rel_path,
                            "class_name": rec_j.class_name,
                            "dhash": rec_j.dhash_hex,
                        },
                    }
                    near_pairs.append(pair_entry)
                    if is_leakage:
                        near_leakage.append(pair_entry)
                    if is_conflict:
                        near_conflicts.append(pair_entry)

    train_records = [r for r in records if r.source_split == "train"]
    test_records = [r for r in records if r.source_split == "test"]

    return {
        "schema_version": SCHEMA_VERSION,
        "hamming_threshold": int(hamming_threshold),
        "auto_excluded": False,
        "total_images": len(records),
        "train_source_images": len(train_records),
        "test_source_images": len(test_records),
        "summary": {
            "exact_duplicate_groups": len(exact_groups),
            "exact_train_test_leakage_groups": len(exact_leakage),
            "exact_conflicting_label_groups": len(exact_conflicting_labels),
            "near_duplicate_pairs": len(near_pairs),
            "near_train_test_leakage_pairs": len(near_leakage),
            "near_conflicting_label_pairs": len(near_conflicts),
        },
        "source_class_counts": {
            "train_source": _count_classes(train_records, class_names),
            "test": _count_classes(test_records, class_names),
        },
        "exact_duplicate_groups": exact_groups,
        "near_duplicate_pairs": near_pairs,
        "train_test_leakage": {
            "exact": exact_leakage,
            "near": near_leakage,
        },
        "conflicting_labels": {
            "exact": exact_conflicting_labels,
            "near": near_conflicts,
        },
    }


def _record_to_manifest_entry(rec: ImageRecord) -> dict[str, Any]:
    return {
        "rel_path": rec.rel_path,
        "class_idx": rec.class_idx,
        "class_name": rec.class_name,
        "sha256": rec.sha256,
        "dhash": rec.dhash_hex,
    }


def validate_manifest_disjoint(manifest: dict[str, Any]) -> None:
    """Validate that no rel_path appears in more than one split."""
    splits = manifest["splits"]
    seen: dict[str, str] = {}
    for split_name in ("train", "val", "test"):
        for entry in splits[split_name]:
            rel_path = entry["rel_path"]
            if rel_path in seen:
                raise ValueError(
                    f"Duplicate rel_path '{rel_path}' found in both '{seen[rel_path]}' and '{split_name}'"
                )
            seen[rel_path] = split_name


def validate_manifest_sha256_disjoint(manifest: dict[str, Any]) -> dict[str, int]:
    """Verify zero exact SHA-256 overlap across train, val, and test splits."""
    splits = manifest["splits"]
    train_hashes = {e["sha256"] for e in splits["train"]}
    val_hashes = {e["sha256"] for e in splits["val"]}
    test_hashes = {e["sha256"] for e in splits["test"]}

    overlaps = {
        "train_val": len(train_hashes & val_hashes),
        "train_test": len(train_hashes & test_hashes),
        "val_test": len(val_hashes & test_hashes),
    }
    if any(v > 0 for v in overlaps.values()):
        raise ValueError(f"Exact SHA-256 overlap detected across splits: {overlaps}")
    return overlaps


def apply_exact_duplicate_cleaning_policy(
    train_records: Sequence[ImageRecord],
    test_records: Sequence[ImageRecord],
    class_names: Sequence[str],
) -> tuple[list[ImageRecord], dict[str, Any]]:
    """Apply deterministic exact-duplicate cleaning to the training pool only.

    Policy:
    1. Preserve ``test_records`` intact.
    2. Exclude any training-pool sample whose SHA-256 appears in ``test_records``.
    3. Quarantine all training-pool samples in any SHA-256 group with conflicting labels.
    4. For remaining same-label exact-duplicate SHA-256 groups in the training pool,
       sort by ``rel_path`` and keep the first, excluding the rest.
    5. Leave near-duplicates untouched (audit findings only).
    """
    test_hashes = {r.sha256 for r in test_records}

    by_sha: dict[str, list[ImageRecord]] = defaultdict(list)
    for rec in sorted(train_records, key=lambda r: r.rel_path):
        by_sha[rec.sha256].append(rec)

    retained: list[ImageRecord] = []
    excluded_records: list[dict[str, Any]] = []
    reason_counts = {
        "exact_test_leakage": 0,
        "exact_conflicting_labels": 0,
        "exact_same_label_duplicate": 0,
    }

    for sha in sorted(by_sha.keys()):
        grp = by_sha[sha]
        if sha in test_hashes:
            for rec in grp:
                reason_counts["exact_test_leakage"] += 1
                excluded_records.append(
                    {
                        "rel_path": rec.rel_path,
                        "class_idx": rec.class_idx,
                        "class_name": rec.class_name,
                        "sha256": rec.sha256,
                        "reason": "exact_test_leakage",
                    }
                )
            continue

        distinct_labels = sorted({r.class_name for r in grp})
        if len(distinct_labels) > 1:
            for rec in grp:
                reason_counts["exact_conflicting_labels"] += 1
                excluded_records.append(
                    {
                        "rel_path": rec.rel_path,
                        "class_idx": rec.class_idx,
                        "class_name": rec.class_name,
                        "sha256": rec.sha256,
                        "reason": "exact_conflicting_labels",
                        "conflicting_classes": distinct_labels,
                    }
                )
            continue

        # Same-label group (len >= 1): keep deterministically sorted first item
        kept = grp[0]
        retained.append(kept)
        for dup in grp[1:]:
            reason_counts["exact_same_label_duplicate"] += 1
            excluded_records.append(
                {
                    "rel_path": dup.rel_path,
                    "class_idx": dup.class_idx,
                    "class_name": dup.class_name,
                    "sha256": dup.sha256,
                    "reason": "exact_same_label_duplicate",
                    "kept_rel_path": kept.rel_path,
                }
            )

    retained.sort(key=lambda r: r.rel_path)
    counts_before = _count_classes(train_records, class_names)
    counts_after = _count_classes(retained, class_names)
    empty_classes = [c for c in class_names if counts_after[c] == 0]
    single_sample_classes = [c for c in class_names if counts_after[c] == 1]

    cleaning_info = {
        "policy": {
            "preserve_official_test": True,
            "exclude_exact_test_leakage": True,
            "quarantine_exact_conflicting_labels": True,
            "deduplicate_exact_same_label_by": "min_rel_path",
            "exclude_near_duplicates": False,
        },
        "train_pool_before": len(train_records),
        "train_pool_after": len(retained),
        "total_excluded": len(excluded_records),
        "excluded_counts_by_reason": reason_counts,
        "test_preserved": len(test_records),
        "empty_train_classes": empty_classes,
        "single_sample_train_classes": single_sample_classes,
        "train_class_counts_before": counts_before,
        "train_class_counts_after": counts_after,
        "excluded_records": excluded_records,
    }
    return retained, cleaning_info


def prepare_roadsigns_dataset(
    data_dir: str | Path,
    val_ratio: float = 0.15,
    seed: int = 42,
    expected_num_classes: int | None = 85,
    hamming_threshold: int = 5,
    manifest_out: str | Path | None = "data/processed/roadsigns_manifest.json",
    audit_out: str | Path | None = "results/metrics/roadsigns_dataset_audit.json",
    audit_only: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Audit official train/test road-sign dataset and optionally write split manifest."""
    set_seed(seed)
    root = Path(data_dir)
    train_dir = root / "train"
    test_dir = root / "test"
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Official train directory not found: {train_dir}")
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Official test directory not found: {test_dir}")

    train_base = ImageFolder(root=str(train_dir))
    test_base = ImageFolder(root=str(test_dir))
    if len(train_base) == 0 or len(test_base) == 0:
        raise ValueError("Both train and test directories must contain at least one image")
    if train_base.class_to_idx != test_base.class_to_idx:
        raise ValueError("Class-to-index mismatch between train and test ImageFolder mappings")
    if expected_num_classes is not None and len(train_base.classes) != int(expected_num_classes):
        raise ValueError(
            f"Expected {int(expected_num_classes)} classes, found {len(train_base.classes)}"
        )

    train_records = _scan_image_folder(train_base, "train", root)
    test_records = _scan_image_folder(test_base, "test", root)
    all_records = train_records + test_records

    audit_report = audit_records(
        records=all_records,
        class_names=train_base.classes,
        hamming_threshold=hamming_threshold,
    )
    audit_report["data_dir"] = str(root)
    if audit_out is not None:
        save_json(audit_report, audit_out)

    if audit_only:
        return audit_report, None

    train_idx, val_idx = stratified_train_val_split(
        targets=train_base.targets,
        val_ratio=val_ratio,
        seed=seed,
    )
    split_train = [train_records[int(i)] for i in train_idx]
    split_val = [train_records[int(i)] for i in val_idx]
    split_test = list(test_records)

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset_name": "roadsigns",
        "dataset_type": "train_test_image_folder",
        "seed": int(seed),
        "val_ratio": float(val_ratio),
        "num_classes": len(train_base.classes),
        "class_names": list(train_base.classes),
        "class_to_idx": {str(k): int(v) for k, v in train_base.class_to_idx.items()},
        "split_sizes": {
            "train": len(split_train),
            "val": len(split_val),
            "test": len(split_test),
        },
        "class_counts": {
            "train": _count_classes(split_train, train_base.classes),
            "val": _count_classes(split_val, train_base.classes),
            "test": _count_classes(split_test, train_base.classes),
        },
        "audit_summary": audit_report["summary"],
        "splits": {
            "train": [_record_to_manifest_entry(r) for r in split_train],
            "val": [_record_to_manifest_entry(r) for r in split_val],
            "test": [_record_to_manifest_entry(r) for r in split_test],
        },
    }
    validate_manifest_disjoint(manifest)

    if manifest_out is not None:
        save_json(manifest, manifest_out)
    return audit_report, manifest


def prepare_cleaned_roadsigns_dataset(
    data_dir: str | Path,
    val_ratio: float = 0.15,
    seed: int = 42,
    expected_num_classes: int | None = 85,
    hamming_threshold: int = 5,
    cleaned_manifest_out: str | Path | None = "data/processed/roadsigns_cleaned_manifest.json",
    cleaning_report_out: str | Path | None = "results/metrics/roadsigns_cleaning_report.json",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply exact-duplicate cleaning policy and generate a separate cleaned manifest.

    Preserves all original dataset files, the official test split, the original
    class-to-index mapping, and any existing uncleaned audit/manifest files.
    """
    set_seed(seed)
    root = Path(data_dir)
    train_dir = root / "train"
    test_dir = root / "test"
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Official train directory not found: {train_dir}")
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Official test directory not found: {test_dir}")

    train_base = ImageFolder(root=str(train_dir))
    test_base = ImageFolder(root=str(test_dir))
    if len(train_base) == 0 or len(test_base) == 0:
        raise ValueError("Both train and test directories must contain at least one image")
    if train_base.class_to_idx != test_base.class_to_idx:
        raise ValueError("Class-to-index mismatch between train and test ImageFolder mappings")
    if expected_num_classes is not None and len(train_base.classes) != int(expected_num_classes):
        raise ValueError(
            f"Expected {int(expected_num_classes)} classes, found {len(train_base.classes)}"
        )

    train_records = _scan_image_folder(train_base, "train", root)
    test_records = _scan_image_folder(test_base, "test", root)

    retained_train, cleaning_info = apply_exact_duplicate_cleaning_policy(
        train_records=train_records,
        test_records=test_records,
        class_names=train_base.classes,
    )
    if not retained_train:
        raise ValueError("No training samples remain after exact-duplicate cleaning")

    retained_targets = [r.class_idx for r in retained_train]
    train_idx, val_idx = stratified_train_val_split(
        targets=retained_targets,
        val_ratio=val_ratio,
        seed=seed,
    )
    split_train = [retained_train[int(i)] for i in train_idx]
    split_val = [retained_train[int(i)] for i in val_idx]
    split_test = list(test_records)

    cleaned_manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset_name": "roadsigns",
        "dataset_type": "train_test_image_folder",
        "cleaned": True,
        "seed": int(seed),
        "val_ratio": float(val_ratio),
        "hamming_threshold": int(hamming_threshold),
        "num_classes": len(train_base.classes),
        "class_names": list(train_base.classes),
        "class_to_idx": {str(k): int(v) for k, v in train_base.class_to_idx.items()},
        "split_sizes": {
            "train": len(split_train),
            "val": len(split_val),
            "test": len(split_test),
        },
        "class_counts": {
            "train": _count_classes(split_train, train_base.classes),
            "val": _count_classes(split_val, train_base.classes),
            "test": _count_classes(split_test, train_base.classes),
        },
        "cleaning_summary": {
            "train_pool_before": cleaning_info["train_pool_before"],
            "train_pool_after": cleaning_info["train_pool_after"],
            "total_excluded": cleaning_info["total_excluded"],
            "excluded_counts_by_reason": cleaning_info["excluded_counts_by_reason"],
            "empty_train_classes": cleaning_info["empty_train_classes"],
            "single_sample_train_classes": cleaning_info["single_sample_train_classes"],
        },
        "splits": {
            "train": [_record_to_manifest_entry(r) for r in split_train],
            "val": [_record_to_manifest_entry(r) for r in split_val],
            "test": [_record_to_manifest_entry(r) for r in split_test],
        },
    }
    validate_manifest_disjoint(cleaned_manifest)
    sha256_overlap = validate_manifest_sha256_disjoint(cleaned_manifest)

    cleaning_report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "data_dir": str(root),
        "seed": int(seed),
        "val_ratio": float(val_ratio),
        "num_classes": len(train_base.classes),
        "sha256_overlap": sha256_overlap,
        "split_sizes": cleaned_manifest["split_sizes"],
        "split_class_counts": cleaned_manifest["class_counts"],
        **cleaning_info,
    }

    if cleaned_manifest_out is not None:
        save_json(cleaned_manifest, cleaned_manifest_out)
    if cleaning_report_out is not None:
        save_json(cleaning_report, cleaning_report_out)
    return cleaning_report, cleaned_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit Indian Road Signs dataset and generate reproducible split manifest."
    )
    parser.add_argument("--config", default="configs/roadsigns.yaml", help="Path to YAML config.")
    parser.add_argument("--data-dir", default=None, help="Override data.data_dir from config.")
    parser.add_argument(
        "--manifest-out",
        default="data/processed/roadsigns_manifest.json",
        help="Output path for the split manifest JSON.",
    )
    parser.add_argument(
        "--audit-out",
        default="results/metrics/roadsigns_dataset_audit.json",
        help="Output path for the dataset audit JSON.",
    )
    parser.add_argument(
        "--hamming-threshold",
        type=int,
        default=5,
        help="Maximum dHash Hamming distance for near-duplicate flagging.",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Only run the audit report without generating a manifest.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Apply exact-duplicate cleaning policy and write separate cleaned manifest/report.",
    )
    parser.add_argument(
        "--cleaned-manifest-out",
        default="data/processed/roadsigns_cleaned_manifest.json",
        help="Output path for the cleaned split manifest JSON (used with --clean).",
    )
    parser.add_argument(
        "--cleaning-report-out",
        default="results/metrics/roadsigns_cleaning_report.json",
        help="Output path for the cleaning report JSON (used with --clean).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    data_dir = args.data_dir or data_cfg["data_dir"]
    seed = int(cfg.get("seed", 42))
    val_ratio = float(data_cfg.get("val_ratio", 0.15))
    num_classes = data_cfg.get("num_classes")
    resolved_classes = int(num_classes) if num_classes is not None else None

    if args.clean:
        cleaning_report, cleaned_manifest = prepare_cleaned_roadsigns_dataset(
            data_dir=data_dir,
            val_ratio=val_ratio,
            seed=seed,
            expected_num_classes=resolved_classes,
            hamming_threshold=args.hamming_threshold,
            cleaned_manifest_out=args.cleaned_manifest_out,
            cleaning_report_out=args.cleaning_report_out,
        )
        print(
            f"Cleaning complete | train_before={cleaning_report['train_pool_before']} "
            f"| train_after={cleaning_report['train_pool_after']} "
            f"| excluded={cleaning_report['total_excluded']} "
            f"| split_sizes={cleaned_manifest['split_sizes']} "
            f"| empty_classes={cleaning_report['empty_train_classes']} "
            f"| single_sample_classes={cleaning_report['single_sample_train_classes']}"
        )
        return

    audit_report, manifest = prepare_roadsigns_dataset(
        data_dir=data_dir,
        val_ratio=val_ratio,
        seed=seed,
        expected_num_classes=resolved_classes,
        hamming_threshold=args.hamming_threshold,
        manifest_out=None if args.audit_only else args.manifest_out,
        audit_out=args.audit_out,
        audit_only=args.audit_only,
    )
    summary = audit_report["summary"]
    print(
        f"Audit complete | total={audit_report['total_images']} "
        f"| exact_dups={summary['exact_duplicate_groups']} "
        f"| near_dups={summary['near_duplicate_pairs']} "
        f"| exact_leakage={summary['exact_train_test_leakage_groups']} "
        f"| near_leakage={summary['near_train_test_leakage_pairs']} "
        f"| conflicts=(exact:{summary['exact_conflicting_label_groups']}, "
        f"near:{summary['near_conflicting_label_pairs']})"
    )
    if manifest is not None:
        print(f"Manifest saved | split_sizes={manifest['split_sizes']} | out={args.manifest_out}")


if __name__ == "__main__":
    main()
