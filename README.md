# AegisVision

Adversarial robustness research benchmark evaluating CNNs (ResNet-18, MobileNetV3-Small, ResNet-50) across Indian Road Signs, MedMNIST (PneumoniaMNIST, BloodMNIST, OrganAMNIST, PathMNIST), and ImageNet-1K.

## Project Structure

```text
AegisVision/
├── configs/                    # YAML configs (roadsigns, medmnist, mobilenetv3, imagenet)
├── data/
│   ├── raw/                    # Raw datasets (excluded from git)
│   └── processed/              # Cleaned split manifests (roadsigns_cleaned_manifest.json)
├── models/checkpoints/         # Saved _best.pth / _last.pth checkpoints (excluded from git)
├── notebooks/                  # Kaggle recovery, verification, and baseline notebooks
├── results/
│   ├── clean_baselines.csv     # Verified clean-baseline summary table (tracked)
│   ├── clean_baselines.md      # Readable clean-baseline report (tracked)
│   ├── metrics/                # Per-run configs, logs, and JSON metrics (excluded from git)
│   ├── plots/                  # Curves & plots (excluded from git)
│   └── confusion_matrices/     # Confusion matrix PNGs (excluded from git)
├── scripts/
│   ├── setup_kaggle_connection.py  # Store Kaggle Jupyter URL in OS keyring
│   └── run_kaggle_notebook.py      # Execute notebooks remotely on Kaggle GPU
├── src/
│   ├── utils.py                # Config loading, validation, seeding, JSON/YAML helpers
│   ├── models/                 # Normalize, NormalizedModel, AegisResNet18, build_model factory
│   ├── datasets/               # Loaders, ManifestDataset, prepare_roadsigns.py
│   ├── training/train.py       # Training loop (class weights, early stopping, AMP, resume)
│   ├── evaluation/             # evaluate.py (metrics + CM) & imagenet_eval.py
│   └── attacks/fgsm.py         # FGSM evaluation in [0, 1] pixel space
└── tests/test_local.py         # Offline CPU verification suite
```

## Architecture & Reproducibility Highlights

- **In-Model ImageNet Normalization (`Normalize` / `AegisResNet18`)**: Datasets emit `[0, 1]` RGB tensors without `transforms.Normalize`. ImageNet normalization `(x - mean) / std` runs once inside the model's `forward()`.
- **Deterministic Road Signs Cleaning (`prepare_roadsigns.py`)**: Preserves the official `test/` split (`1,288` images) and generates `data/processed/roadsigns_cleaned_manifest.json` (`2,534` train / `451` val / `1,288` test across `85` classes) with zero exact SHA-256 cross-split overlap.
- **Resume & Tracking**: Training saves `_best.pth`, `_last.pth`, resolved `_config.yaml`, and `_train_log.json` after every epoch, supporting `--resume <last.pth>`.

## Quick Start

### 1. Local Environment & Offline Tests
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 -m pytest -v tests/test_local.py
```

### 2. Kaggle Remote Notebook Execution
Configure the Kaggle Jupyter Server URL once (stored in OS keyring, never in repo files):
```bash
python3 scripts/setup_kaggle_connection.py
python3 scripts/run_kaggle_notebook.py notebooks/kaggle_baselines.ipynb
```

### 3. Road Signs Dataset Audit & Cleaned Manifest
```bash
python -m src.datasets.prepare_roadsigns \
  --config configs/roadsigns.yaml \
  --data-dir data/raw/roadsigns/Dataset
python -m src.datasets.prepare_roadsigns \
  --clean --config configs/roadsigns.yaml \
  --data-dir data/raw/roadsigns/Dataset
```

### 4. Training, Resume, and Evaluation
```bash
# Train a clean baseline (examples)
python -m src.training.train --config configs/pneumoniamnist_resnet18_v2.yaml
python -m src.training.train --config configs/bloodmnist_resnet18_v1.yaml
python -m src.training.train --config configs/organamnist_resnet18_v1.yaml
python -m src.training.train --config configs/roadsigns_mobilenetv3_cleaned_v1.yaml

# Resume an interrupted run
python -m src.training.train --config configs/bloodmnist_resnet18_v1.yaml --resume models/checkpoints/bloodmnist_resnet18_v1_last.pth

# Evaluate a checkpoint on the test split
python -m src.evaluation.evaluate \
  --config configs/roadsigns_resnet18_cleaned_v1.yaml \
  --checkpoint models/checkpoints/roadsigns_resnet18_cleaned_v1_best.pth \
  --split test

# Evaluate pretrained ResNet-50 on ImageNet-1K 1,000-image validation subset
python -m src.evaluation.imagenet_eval \
  --config configs/imagenet_resnet50_val1k.yaml \
  --data-dir /kaggle/input/<imagenet-val-dir>
```

### 5. Reloading a Baseline Checkpoint (Teammate Handoff)
```python
import torch
from src.models import build_model
from src.utils import load_config

cfg = load_config("configs/roadsigns_resnet18_cleaned_v1.yaml")
cfg["model"]["pretrained"] = False  # Checkpoint supplies weights; no download needed
ckpt = torch.load("models/checkpoints/roadsigns_resnet18_cleaned_v1_best.pth", map_location="cuda", weights_only=False)
model = build_model(cfg, num_classes=int(ckpt["num_classes"])).cuda()
model.load_state_dict(ckpt["model_state_dict"], strict=True)
model.eval()
```

See [results/clean_baselines.md](results/clean_baselines.md) and [results/clean_baselines.csv](results/clean_baselines.csv) for verified clean-baseline metrics.
