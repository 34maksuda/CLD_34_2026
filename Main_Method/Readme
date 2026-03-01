# Separating Secrets from Placeholders: A Hybrid CNN-CodeBERT Framework for Multi-Class Credential Leakage Detection

**ICSME 2026 Submission — Reproducibility Guide**

---

## Overview

This repository contains the implementation of a three-class credential leakage detection framework that distinguishes between:

| Label | Class | Description |
|-------|-------|-------------|
| `0` | No Leak | Code with no credential-related content |
| `1` | Genuine Leak | Real, hardcoded credentials (passwords, API keys, tokens) |
| `2` | Placeholder/Weak | Example, dummy, or weak credentials (e.g., `password123`, `YOUR_API_KEY`) |

The model combines a **Character-level CNN** with **CodeBERT** embeddings via a language adapter, trained and evaluated across 10 programming languages.

---

## Requirements

### Hardware
- GPU with at least **16GB VRAM** recommended (tested on NVIDIA A100)
- Minimum **32GB RAM**
- ~**20GB disk space** for model checkpoints and outputs

### Software

```bash
# Python version
Python 3.8+

# Core dependencies
pip install torch==2.0.1+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
pip install transformers==4.35.0
pip install scikit-learn==1.3.0
pip install pandas==2.0.3
pip install numpy==1.24.3
pip install tqdm==4.66.1
pip install matplotlib==3.7.2
pip install seaborn==0.12.2
```

Or install all at once:

```bash
pip install -r requirements.txt
```

---

## Dataset

The dataset contains **9,400+ manually annotated code snippets** across 10 programming languages: C, C++, C#, Go, Java, JavaScript, PHP, Python, Ruby, TypeScript.

### Pre-generated Splits

The dataset is split into fixed train/val/test sets. These splits are fixed and do **not** change across seeds — only model initialization and training order vary per seed.

```
Dataset/outputs/Dataset_splits/
├── train.csv       # ~70% of data
├── val.csv         # ~15% of data
└── test.csv        # ~15% of data
```

### Required CSV Columns

Each CSV file must contain these three columns:

| Column | Type | Description |
|--------|------|-------------|
| `code_snippets` | string | Raw source code |
| `label` | int | Class label: 0, 1, or 2 |
| `language` | string | Programming language (e.g., `python`, `java`) |

### Language Name Normalization

The code automatically normalizes language names. Accepted aliases:

| Alias | Normalized |
|-------|-----------|
| `py` | `python` |
| `js` | `javascript` |
| `ts` | `typescript` |
| `cpp`, `c++` | `c++` |
| `cs`, `csharp` | `c#` |
| `rb` | `ruby` |
| `golang` | `go` |

---

## Running the Experiment

### Step 1 — Update Paths

Open the script and update these four paths at the top of `main()`:

```python
TRAIN_CSV_PATH = '/your/path/to/train.csv'
VAL_CSV_PATH   = '/your/path/to/val.csv'
TEST_CSV_PATH  = '/your/path/to/test.csv'
OUTPUT_DIR     = '/your/path/to/output/directory'
```

### Step 2 — Run

```bash
python train_cross_language_rq1_FIXED_v3_with_per_class_mcc_FIXED_SPLITS_SAFE.py
```

### Step 3 — Expected Runtime

| Hardware | Approximate Time per Seed | Total (4 Seeds) |
|----------|--------------------------|-----------------|
| A100 40GB | ~45–60 min | ~3–4 hours |
| V100 32GB | ~75–90 min | ~5–6 hours |
| RTX 3090 | ~90–120 min | ~6–8 hours |

---

## Model Configuration

All hyperparameters are fixed in the script. No tuning required for reproduction.

| Hyperparameter | Value |
|----------------|-------|
| Character max length | 800 |
| CodeBERT max length | 256 |
| Char embedding dim | 32 |
| Char CNN filters | 32 per filter size |
| Filter sizes | [3, 5, 7] |
| Dropout | 0.2 |
| Batch size | 32 |
| Base learning rate | 3e-5 |
| CodeBERT LR | 6e-6 (0.2× base) |
| Optimizer | AdamW (weight decay=0.01) |
| Loss function | Focal Loss (γ=2.0) |
| Class weights | SQRT-normalized inverse frequency |
| Max epochs | 15 |
| Early stopping patience | 5 (based on val MCC) |
| LR scheduler | LinearLR (1.0 → 0.1) |
| Seeds | [42, 123, 456, 789] |

### CodeBERT Freezing Strategy

The **first 6 layers** of CodeBERT are frozen (parameters not updated). The remaining 6 layers are fine-tuned with a reduced learning rate (6e-6).

---

## Outputs

After running, the output directory will contain:

```
Output_CLD_main_method_FIXED_SPLITS/
├── training_FIXED_SPLITS_<timestamp>.log          # Full training log
├── char_tokenizer_fixed_splits.pkl                # Saved character tokenizer
│
├── best_model_seed42.pth                          # Best checkpoint per seed
├── best_model_seed123.pth
├── best_model_seed456.pth
├── best_model_seed789.pth
│
├── results_seed42.pkl                             # Per-seed detailed results
├── results_seed123.pkl
├── results_seed456.pkl
├── results_seed789.pkl
│
├── test_predictions_seed42.csv                    # Per-sample predictions + probabilities
├── test_predictions_seed123.csv
├── test_predictions_seed456.csv
├── test_predictions_seed789.csv
│
├── aggregated_results_FIXED_SPLITS_with_per_class_mcc.pkl  # Final aggregated results
│
├── confusion_matrices_seed42/                     # Per-language confusion matrix PNGs
│   ├── python_confusion_matrix.png
│   ├── java_confusion_matrix.png
│   └── ...
└── confusion_matrices_seed123/
    └── ...
```

### Prediction CSV Format

Each `test_predictions_seed{N}.csv` file has the following columns:

| Column | Description |
|--------|-------------|
| `code_snippet` | Original code |
| `language` | Programming language |
| `true_label` | Ground truth (0/1/2) |
| `predicted_label` | Model prediction (0/1/2) |
| `prob_no_leak` | Softmax probability for class 0 |
| `prob_genuine_leak` | Softmax probability for class 1 |
| `prob_placeholder_weak_leak` | Softmax probability for class 2 |
| `correct` | True/False |

---

## Evaluation Metrics

The framework reports the following metrics:

- **Overall:** MCC, Macro-F1, Macro-Precision, Macro-Recall, Accuracy
- **Per-class:** Precision, Recall, F1, MCC (One-vs-Rest), Support
- **Per-language:** MCC, Macro-F1, Precision, Recall, Accuracy
- **Stability:** Mean ± Std across 4 seeds for all metrics

Primary metric for model selection (early stopping) is **validation MCC**.

---

## Key Design Decisions

**Why three classes instead of two?**
Binary detectors conflate placeholder credentials with genuine leaks, causing high false positive rates in practice. The three-class formulation explicitly models this distinction.

**Why fixed splits across seeds?**
Seeds control only model initialization and batch ordering — not data splitting. This ensures all seeds are evaluated on identical test samples, making seed variance a measure of training stability rather than data variance.

**Why Focal Loss?**
Class imbalance exists across the three categories. Focal Loss (γ=2.0) down-weights easy examples and focuses training on harder, misclassified samples. Combined with SQRT-normalized class weights, this prevents the model from collapsing to majority-class prediction.

**Why Character CNN + CodeBERT?**
CodeBERT captures semantic context (variable names, comments, surrounding code). The Character CNN captures structural patterns in credential strings (entropy, length, character set composition) that are invisible at the token level.

---

## Reported Results

Results reported in the paper are **mean ± std across 4 seeds** [42, 123, 456, 789] on the fixed test set.

| Metric | Value |
|--------|-------|
| Overall MCC | reported in paper |
| Macro-F1 | reported in paper |
| Per-language Mean MCC | reported in paper |

---

## Citation

If you use this code or dataset, please cite:

```
@inproceedings{credential2026icsme,
  title     = {Separating Secrets from Placeholders: A Hybrid CNN-CodeBERT Framework 
               for Multi-Class Credential Leakage Detection},
  booktitle = {Proceedings of the IEEE International Conference on Software Maintenance 
               and Evolution (ICSME)},
  year      = {2026}
}
```

---

## Contact

For questions about the dataset, annotation process, or experimental setup, please open an issue in this repository.
