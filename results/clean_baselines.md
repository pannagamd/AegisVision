# AegisVision — Clean Baselines Summary

| Dataset | Architecture | Run ID | Train / Val / Test | Clean Acc | Balanced Acc | AUC | Checkpoint Location | Status |
|---|---|---|---|---:|---:|---:|---|---|
| Indian Road Signs (85) | `resnet18` | `roadsigns_resnet18_cleaned_v1` | 2534 / 451 / 1288 | 92.93% | — | 0.99819 | `models/checkpoints/roadsigns_resnet18_cleaned_v1_best.pth` | Reproduced & Verified (primary) |
| Indian Road Signs (85) | `mobilenet_v3_small` | `roadsigns_mobilenetv3_cleaned_v1` | 2534 / 451 / 1288 | 87.03% | 77.01% | 0.99245 | `models/checkpoints/roadsigns_mobilenetv3_cleaned_v1_best.pth` | Newly Trained & Verified (transfer target) |
| PneumoniaMNIST (2) | `resnet18` | `pneumoniamnist_resnet18_baseline_v1` | 4708 / 524 / 624 | 88.62% | 84.83% | 0.98108 | `models/checkpoints/pneumoniamnist_resnet18_baseline_v1_best.pth` | Reproduced & Verified (primary) |
| PneumoniaMNIST (2) | `resnet18` | `pneumoniamnist_resnet18_v2` | 4708 / 524 / 624 | 87.98% | 84.06% | 0.97219 | `models/checkpoints/pneumoniamnist_resnet18_v2_best.pth` | Newly Trained & Verified (comparison) |
| BloodMNIST (8) | `resnet18` | `bloodmnist_resnet18_v1` | 11959 / 1712 / 3421 | 97.66% | 97.73% | 0.99858 | `models/checkpoints/bloodmnist_resnet18_v1_best.pth` | Newly Trained & Verified (primary) |
| OrganAMNIST (11) | `resnet18` | `organamnist_resnet18_v1` | 34561 / 6491 / 17778 | 94.84% | 94.78% | 0.99772 | `models/checkpoints/organamnist_resnet18_v1_best.pth` | Newly Trained & Verified (primary) |
| PathMNIST (9) | `resnet18` | `pathmnist_resnet18_baseline_v1` | 89996 / 10004 / 7180 | 90.25% | — | 0.98921 | `models/checkpoints/pathmnist_resnet18_baseline_v1_best.pth` | Reproduced & Verified (supplementary) |
| ImageNet-1K val (1k subset) | `resnet50` | `imagenet_resnet50_val1k` | 0 / 0 / 1000 | Pending | Pending | — | `ResNet50_Weights.DEFAULT` | Pending (ImageNet-1K val not attached) |

## Notes & Comparisons

- **Road Signs comparability:** The cleaned split (`2,534` train / `451` val / `1,288` test across `85` classes) excludes `696` exact test-leakage training samples, `32` conflicting-label training samples, and `725` exact same-label training duplicates. The older `95.89%` uncleaned score is not directly comparable because `696` training images were exact SHA-256 duplicates of official test images.
- **PneumoniaMNIST v1 vs v2 (`n=624`: 234 Normal, 390 Pneumonia):**
  - **v1 (`pneumoniamnist_resnet18_baseline_v1`, primary):** Accuracy `88.62%`, Balanced Acc `84.83%`, Sensitivity `100.00%`, Specificity `69.66%`, AUC `0.98108`, Confusion Matrix `[[163, 71], [0, 390]]` (`71` normal misclassified, `0` pneumonia missed).
  - **v2 (`pneumoniamnist_resnet18_v2`, class-weighted comparison):** Accuracy `87.98%`, Balanced Acc `84.06%`, Sensitivity `99.74%`, Specificity `68.38%`, AUC `0.97219`, Confusion Matrix `[[160, 74], [1, 389]]` (`74` normal misclassified, `1` pneumonia missed).
