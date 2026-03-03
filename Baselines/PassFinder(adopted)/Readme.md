# PassFinder Baseline

**ICSME 2026 — Baseline Comparison**

Adapted from PassFinder (Liu et al.) for snippet-level 3-class credential detection.

---

## Setup

```bash
pip install torch numpy pandas scikit-learn matplotlib seaborn termcolor tqdm
```

Update paths in `train.py` and `run_full_exp.py`:

```python
TRAIN_CSV = 'data/splits/train.csv'
VAL_CSV   = 'data/splits/val.csv'
TEST_CSV  = 'data/splits/test.csv'
MODEL_DIR = 'outputs/passfinder/'
```

---

## Running

```bash
python run_full_exp.py
```

Or directly:

```bash
python train.py --seed 42
```

---

## Key Settings

| | Value |
|--|--|
| Model | PassFinder ContextModel (6 conv + 3 FC) |
| Input | One-hot encoded characters |
| Loss | Focal Loss (γ=2.0) + SQRT weights |
| Optimizer | Adam, LR=1e-4 |
| Epochs | 32 |
| Batch size | 128 |
| Max length | 800 |
| Seed | 42 |

---

## Outputs

```
outputs/passfinder/seed_42/
├── credential_model_best_seed42.pth.tar
├── test_predictions_seed42.csv
└── training_history_seed42.txt
```
