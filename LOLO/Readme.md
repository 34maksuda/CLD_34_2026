# Leave-One-Language-Out (LOLO) Cross-Validation

**ICSME 2026 — Generalizability Evaluation**

---

## Overview

This script evaluates the generalizability of the credential detection model using **Leave-One-Language-Out (LOLO)** cross-validation. In each run, the model is trained on 9 programming languages and tested on the 1 held-out language — with no samples from the test language seen during training.

This experiment answers: *Can the model generalize to an unseen programming language?*

---

## How It Works

```
Full Dataset (10 languages)
        │
        ├── Test Set     → 1 held-out language (100% of that language)
        │
        └── Train Pool   → remaining 9 languages
                │
                ├── Train → 90% (stratified by label + language)
                └── Val   → 10% (stratified by label + language)
```

Run the script **10 times** — once per language — to get the full LOLO evaluation.

---

## Requirements

Same as the main method. See the Main_method `README.md` for installation instructions.

---

## Dataset

A single CSV file containing all languages combined:

```
data/RC_CCLD_dataset.csv in Datasets folder
```

### Required Columns

| Column | Type | Description |
|--------|------|-------------|
| `code_snippets` | string | Raw source code |
| `label` | int | Class label: 0, 1, or 2 |
| `language` | string | Programming language |

### Supported Languages

`c`, `c++`, `c#`, `go`, `java`, `javascript`, `php`, `python`, `ruby`, `typescript`

---

## Running the Experiment

### Step 1 — Update Paths

Open the script and update these two paths at the top:

```python
DATA_CSV_PATH   = 'data/RC_CCLD_dataset.csv'
OUTPUT_BASE_DIR = 'outputs/lolo/'
```

### Step 2 — Run for Each Language

```bash
python train_lolo_single.py --test_language python
python train_lolo_single.py --test_language java
python train_lolo_single.py --test_language javascript
python train_lolo_single.py --test_language c
python train_lolo_single.py --test_language c++
python train_lolo_single.py --test_language c#
python train_lolo_single.py --test_language go
python train_lolo_single.py --test_language ruby
python train_lolo_single.py --test_language php
python train_lolo_single.py --test_language typescript
```

### Step 3 — Run All at Once (Optional)

```bash
for lang in python java javascript c "c++" "c#" go ruby php typescript; do
    python train_lolo_single.py --test_language "$lang"
done
```

---

## Model Configuration

Identical to the main method for fair comparison.

---

## Outputs

Each run creates a separate folder per held-out language:

```
outputs/lolo/
├── test_python/
│   ├── char_tokenizer.pkl
│   ├── model_python.pth
│   ├── results_python.pkl
│   └── predictions_python_seed42.csv
│
├── test_java/
│   └── ...
│
└── test_typescript/
    └── ...
---

## Key Design Decisions

**Why LOLO instead of standard cross-validation?**
Standard k-fold does not test generalization across languages. LOLO simulates a realistic deployment scenario where a model trained on known languages must detect credentials in code from a new, unseen language.

**Why 90/10 train/val split within the training pool?**
The validation set is used only for early stopping — it never contains samples from the held-out test language. Stratification by both label and language ensures balanced class representation in validation.

**Why the same hyperparameters as the main method?**
Fair comparison requires identical training conditions. Any difference in performance between LOLO and the main method reflects the impact of held-out language data, not differences in training setup.

