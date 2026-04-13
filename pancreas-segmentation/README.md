# 3D Deep Learning for Pancreas Segmentation

Systematic benchmark of six 3D CNN architectures for automatic pancreas segmentation from CT volumes, plus a novel **two-stage coarse-to-fine pipeline** empirically motivated by the benchmark results.

---

## Novel Contribution

Our benchmark reveals two **complementary** performance profiles:

| Model | Strength | Weakness |
|-------|----------|----------|
| **nnU-Net** | Accuracy 83.3% — suppresses background | Recall 0.142 — misses pancreas |
| **V-Net** | Dice 0.2644 — captures pancreas | Precision 0.160 — over-segments |

We propose a **two-stage pipeline** that assigns each model to its strength:
1. **Stage 1 — nnU-Net**: localizes the pancreatic region via 3D bounding box extraction
2. **Stage 2 — V-Net**: performs fine-grained segmentation on the cropped sub-volume

This pairing is **empirically justified** by our own benchmark, not heuristic design.

---

## Models Implemented

| Model | Parameters | Architecture |
|-------|-----------|-------------|
| 3D U-Net | 1.40M | Encoder-decoder + skip connections |
| V-Net | 1.43M | U-Net + additive residual connections |
| Attention U-Net | 1.41M | U-Net + attention gates |
| nnU-Net | 5.65M | Adaptive depth U-Net |
| UNet++ | 7.07M | Nested dense skip connections |
| DeepLabV3+ 3D | 2.91M | Encoder + ASPP bottleneck |

---

## Benchmark Results (Validation Set)

| Model | Dice | Accuracy | Precision | Recall | F1 | AUC |
|-------|------|----------|-----------|--------|----|-----|
| U-Net | 0.1780 | 0.6628 | 0.1119 | 0.4352 | 0.1780 | 0.601 |
| **V-Net** | **0.2644** | 0.6484 | 0.1604 | **0.7529** | **0.2644** | **0.766** |
| Attention U-Net | 0.1549 | 0.0839 | 0.0839 | 1.0000 | 0.1549 | 0.551 |
| **nnU-Net** | 0.1249 | **0.8330** | 0.1115 | 0.1420 | 0.1249 | 0.615 |
| UNet++ | 0.1551 | 0.0887 | 0.0841 | 0.9968 | 0.1551 | 0.499 |
| DeepLabV3+ 3D | 0.1570 | 0.1143 | 0.0853 | 0.9826 | 0.1570 | 0.437 |

---

## Project Structure

```
pancreas-segmentation/
├── src/
│   ├── __init__.py        # Public API
│   ├── losses.py          # Dice coefficient, combined loss
│   ├── dataset.py         # DICOM loading, preprocessing, patch extraction
│   ├── models.py          # All 6 architectures + build_model() factory
│   ├── train.py           # Training loop, callbacks, data splitting
│   ├── evaluate.py        # Metrics, ROC curves, confusion matrices
│   └── pipeline.py        # Two-stage pipeline (novel contribution)
├── scripts/
│   └── run_training.py    # Full training + evaluation script
├── configs/
│   └── config.yaml        # All hyperparameters
├── notebooks/
│   └── pancreas-ct.ipynb  # Original Kaggle notebook
├── results/               # Saved figures (gitignored)
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/<your-username>/pancreas-segmentation.git
cd pancreas-segmentation
pip install -r requirements.txt
```

---

## Dataset

Download the **NIH Pancreas-CT** dataset from [Kaggle](https://www.kaggle.com/datasets/salihayesilyurt/pancreas-ct).

Expected structure:
```
/kaggle/input/pancreas-ct/
    Pancreas-CT/
        Pancreas-CT/
            PANCREAS_0001/ ... PANCREAS_0082/
        metadata.csv
    TCIA_pancreas_labels-02-05-2017/
        TCIA_pancreas_labels-02-05-2017/
            label0001.nii ... label0082.nii
```

---

## Usage

### Train all models + run pipeline

```bash
python scripts/run_training.py
```

### Use individual modules

```python
from src.models import build_model
from src.train import train_model, split_data
from src.pipeline import two_stage_pipeline, evaluate_pipeline, ablation_study

# Build and train V-Net
model = build_model('vnet', input_shape=(128, 128, 16, 1))
history, t = train_model(model, X_train, y_train, X_val, y_val, model_name='vnet')

# Run two-stage pipeline
results = evaluate_pipeline(nnu_net_model, vnet_model, X_val, y_val)
ablation_study(nnu_net_model, vnet_model, X_val, y_val)
```

### Adjust hyperparameters

Edit `configs/config.yaml` — no code changes needed.

---

## Experimental Setup

| Hyperparameter | Value |
|---------------|-------|
| Learning rate | 1e-4 (Adam) |
| Batch size | 2 |
| Patch size | 128 × 128 × 16 |
| Patch overlap | 50% |
| Min pancreas % | 5% |
| HU windowing | [−125, 275] |
| Max epochs | 50 (early stopping, patience=10) |
| LR reduction | factor=0.2, patience=5 |
| Val split | 70/30 |

---

## Citation

If you use this code, please cite:

```
@misc{pancreas_segmentation_2025,
  title   = {3D Deep Learning for Pancreas Segmentation: A Systematic Benchmark
             and Novel Two-Stage Coarse-to-Fine Pipeline},
  year    = {2025},
  url     = {https://github.com/<your-username>/pancreas-segmentation}
}
```
