# Separating Secrets from Placeholders: A Hybrid CNN-CodeBERT Framework for Multi-Class Credential Leakage Detection

**ICSME 2026**

---

## Overview

This repository contains the code and dataset for our 3-class credential leakage detection framework, which distinguishes between:

- **Class 0:** No Leak
- **Class 1:** Genuine Leak
- **Class 2:** Placeholder/Weak Leak

---

## Repository Structure

```
├── data/                          # Dataset (see data/README.md)
│   ├── Sanitized_CCLD_dataset.csv
│   └── splits/
│       ├── train.csv
│       ├── val.csv
│       └── test.csv
│
├── main_method/                   # Proposed hybrid model (RQ1, RQ2)
├── ablation/                      # Ablation study (RQ3)
├── lolo/                          # Leave-One-Language-Out evaluation (RQ4)
├── baselines/
│   ├── keysentinel/               # KEYSENTINEL baseline
│   └── passfinder/                # PassFinder baseline
```

---

## Experiments

| Folder | Description | Data Used |
|--------|-------------|-----------|
| `main_method/` | Proposed CharCNN + CodeBERT + Adapter model, 4 seeds | train/val/test splits |
| `ablation/` | 6 architectural variants, seed 42 | train/val/test splits |
| `lolo/` | Leave-One-Language-Out cross-validation | Full dataset |
| `baselines/keysentinel/` | KEYSENTINEL adapted for snippet-level 3-class task | train/val/test splits |
| `baselines/passfinder/` | PassFinder adapted for snippet-level 3-class task | train/val/test splits |

Each folder contains its own `README.md` with setup and run instructions.

---

## Setup

```bash
pip install torch transformers numpy pandas scikit-learn tqdm matplotlib seaborn
```

  year      = {2026}
}
```
