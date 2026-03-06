
# KEYSENTINEL Baseline

Adapted from KEYSENTINEL (Zhou et al., IEEE S&P 2025) for snippet-level 3-class credential detection.

---

## Configurations

Two configurations are included:

| Config | Loss | Class Weights | Used in Paper |
|--------|------|---------------|---------------|
| `original` | CrossEntropy | Linear inverse frequency | No |
| `fair` | Focal Loss (γ=2.0) | SQRT-normalized | **Yes** |

The `fair` configuration uses identical training setup to the proposed method, isolating architectural differences from training methodology differences.

---

## Threshold Adaptations (Snippet-Level)

Original KEYSENTINEL targets file-level secrets. Thresholds were relaxed for snippet-level:

| Filter | Original | Adapted |
|--------|----------|---------|
| T1 min length | 6 chars | 4 chars |
| T3 entropy (short) | 2.4 | 2.0 |
| T3 entropy (segments) | 3.0 | 2.5 |
| T4 word ratio | < 35% | < 50% |

Without these adaptations, the filtering pipeline discards most candidates in short code snippets, producing degenerate results.

---

## Setup

```bash
pip install torch numpy pandas scikit-learn matplotlib seaborn
```

Update paths at the top of `keysentinel_baseline_two_configs.py`:

```python
TRAIN_CSV              = 'data/splits/train.csv'
VAL_CSV                = 'data/splits/val.csv'
TEST_CSV               = 'data/splits/test.csv'
KEYSENTINEL_REGEX_JSON = 'data/keysentinel/regex_machine_human_v2.json'
OUTPUT_ROOT            = 'outputs/keysentinel/'
```

## Running

```bash
# Fair comparison (used in paper)
python keysentinel_baseline_two_configs.py --config fair

# Original configuration (for reference)
python keysentinel_baseline_two_configs.py --config original
```

---

## Outputs

```
outputs/keysentinel/
├── keysentinel_baseline_focal_sqrt_seed42/   ← fair (paper results)
│   ├── test_predictions.csv
│   ├── results_seed42.pkl
│   ├── t5_textcnn_seed42.pth
│   └── confusion_matrices_seed42/
└── keysentinel_baseline_original_seed42/     ← original (reference)
    └── ...
```

---
  year      = {2026}
}
```
