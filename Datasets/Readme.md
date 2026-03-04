
# Dataset

**ICSME 2026 — Credential Leakage Detection Dataset**

---

## Files

| File | Used In |
|------|---------|
| `Sanitized_CCLD_dataset.csv` | LOLO cross-validation only |
| `splits/train.csv` | Main method, Ablation, KEYSENTINEL, PassFinder |
| `splits/val.csv` | Main method, Ablation, KEYSENTINEL, PassFinder |
| `splits/test.csv` | Main method, Ablation, KEYSENTINEL, PassFinder |

---

## Labels

| Label | Class |
|-------|-------|
| 0 | No Leak |
| 1 | Genuine Leak |
| 2 | Placeholder/Weak Leak |

> **Note:** Only samples with label `0` (No Leak) are included in the public release. Labels `1` and `2` are withheld due to security concerns.

---

## Columns

All experiments use only three columns:

| Column | Description |
|--------|-------------|
| `code_snippets` | Source code snippet |
| `label` | Class label (0 only in public release) |
| `language` | Programming language |

Additional columns in `Sanitized_CCLD_dataset.csv` contain supplementary metadata and are not used in any experiment.

---

## Languages

10 programming languages: C, C++, C#, Go, Java, JavaScript, PHP, Python, Ruby, TypeScript.
