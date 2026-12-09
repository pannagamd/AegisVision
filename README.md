# AegisVision

Adversarial robustness research benchmark evaluating ResNet-18 models across Road Signs, PneumoniaMNIST, and PathMNIST datasets under Fast Gradient Sign Method (FGSM) attacks.

## Project Structure

```text
AegisVision/
├── configs/
│   ├── roadsigns.yaml          # Class-per-folder Road Signs config (70:15:15 split)
│   ├── pneumoniamnist.yaml     # Binary PneumoniaMNIST config
│   └── pathmnist.yaml          # 9-class PathMNIST config
├── data/
│   ├── raw/                    # Raw datasets (excluded from git)
│   └── processed/              # Processed artifacts (excluded from git)
├── models/
│   └── checkpoints/            # Saved best/last .pth checkpoints
├── results/
│   ├── metrics/                # Training logs & evaluation/FGSM JSON metrics
│   ├── plots/                  # Accuracy vs. epsilon PNG plots
│   └── confusion_matrices/     # Confusion matrix PNG heatmaps
├── src/
│   ├── __init__.py
│   ├── utils.py                # Config loading, validation, seeding, JSON helpers
│   ├── models/
│   │   ├── __init__.py
│   │   └── resnet.py           # ResNet-18 with built-in ImageNet normalization
│   ├── datasets/
│   │   ├── __init__.py
│   │   └── loaders.py          # ImageFolder (70:15:15 stratified) & MedMNIST loaders
│   ├── training/
│   │   ├── __init__.py
│   │   └── train.py            # Config-driven training loop (Adam, CosineLR, AMP)
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── evaluate.py         # Accuracy, CM, AUC, sensitivity, specificity
│   └── attacks/
│       ├── __init__.py
│       └── fgsm.py             # FGSM attack & accuracy-vs-epsilon evaluation
├── tests/
│   └── test_local.py           # Lightweight CPU verification tests (synthetic data)
├── requirements.txt
└── README.md
```

## Architecture Highlights

- **Built-in ImageNet Normalization (`AegisResNet18`)**: Pixel normalization `(x - mean) / std` is registered as buffers inside the model's `forward()` pass. Datasets emit `[0, 1]` tensors, enabling FGSM perturbations to operate cleanly in bounded `[0, 1]` pixel space.
- **Reproducible Splits**: Class-per-folder datasets (Road Signs) use deterministic stratified `70:15:15` train/validation/test splits via `sklearn.model_selection.train_test_split`, with separate train augmentation and clean eval transforms.
- **Automated Experiment Outputs**: Training saves `_best.pth` and `_last.pth` checkpoints plus `_train_log.json`; evaluation saves `_metrics.json` and confusion matrix `.png`; FGSM saves `_fgsm_metrics.json` and accuracy-vs-epsilon `.png`.

## Local Setup (CPU Verification Only)

1. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run lightweight local verification tests (no dataset downloads, no pretrained weight downloads, no full training):
   ```bash
   python -m pytest -v tests/test_local.py
   ```

## Kaggle Execution Instructions (GPU Training & Evaluation)

1. **Clone the repository and checkout `pannaga` in a Kaggle Notebook (with GPU T4/P100 enabled):**
   ```bash
   !git clone -b pannaga <YOUR_REPO_URL> AegisVision
   %cd AegisVision
   !pip install -q medmnist PyYAML
   ```
2. **Train models:**
   - **Road Signs** (point `--data-dir` to your mounted Kaggle Road Signs class-per-folder directory):
     ```bash
     !python -m src.training.train --config configs/roadsigns.yaml --data-dir /kaggle/input/<roadsigns-dataset-folder>
     ```
   - **PneumoniaMNIST** (automatically downloads via `medmnist` into `data/raw/medmnist`):
     ```bash
     !python -m src.training.train --config configs/pneumoniamnist.yaml
     ```
   - **PathMNIST**:
     ```bash
     !python -m src.training.train --config configs/pathmnist.yaml
     ```
3. **Evaluate clean test performance (metrics JSON + confusion matrix PNG):**
   ```bash
   !python -m src.evaluation.evaluate --config configs/roadsigns.yaml --checkpoint models/checkpoints/roadsigns_resnet18_best.pth --data-dir /kaggle/input/<roadsigns-dataset-folder>
   !python -m src.evaluation.evaluate --config configs/pneumoniamnist.yaml --checkpoint models/checkpoints/pneumoniamnist_resnet18_best.pth
   !python -m src.evaluation.evaluate --config configs/pathmnist.yaml --checkpoint models/checkpoints/pathmnist_resnet18_best.pth
   ```
4. **Run FGSM adversarial robustness evaluation (FGSM JSON + accuracy-vs-epsilon PNG):**
   ```bash
   !python -m src.attacks.fgsm --config configs/roadsigns.yaml --checkpoint models/checkpoints/roadsigns_resnet18_best.pth --data-dir /kaggle/input/<roadsigns-dataset-folder>
   !python -m src.attacks.fgsm --config configs/pneumoniamnist.yaml --checkpoint models/checkpoints/pneumoniamnist_resnet18_best.pth
   !python -m src.attacks.fgsm --config configs/pathmnist.yaml --checkpoint models/checkpoints/pathmnist_resnet18_best.pth
   ```
