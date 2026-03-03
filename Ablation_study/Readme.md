# Ablation Study

**ICSME 2026 — Architectural Contribution Analysis**

6 model variants on fixed train/val/test splits. Single seed (42).

---

## Model Variants

| # | Variant | Components |
|---|---------|-----------|
| 1 | Full Model | CharCNN + CodeBERT + Adapter |
| 2 | CharCNN Only | CharCNN alone |
| 3 | CodeBERT Only | CodeBERT alone |
| 4 | No Adapter | CharCNN + CodeBERT (no adapter) |
| 5 | CharCNN + Adapter | CharCNN with adapter |
| 6 | CodeBERT + Adapter | CodeBERT with adapter |

---

## Setup

```bash
pip install torch transformers numpy pandas scikit-learn tqdm matplotlib seaborn
```

Update paths in `main()`:

```python
TRAIN_CSV_PATH = 'data/splits/train.csv'
VAL_CSV_PATH   = 'data/splits/val.csv'
TEST_CSV_PATH  = 'data/splits/test.csv'
OUTPUT_DIR     = 'outputs/ablation/'
```

## Running

```bash
python ablation_study_seed42_fixed.py
```

All 6 variants run sequentially. 

}
```
