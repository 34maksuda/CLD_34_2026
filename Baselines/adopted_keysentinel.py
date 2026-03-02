"""
KEYSENTINEL Baseline - Two Training Configurations for Fair Comparison
========================================================================

This script implements KEYSENTINEL with TWO training configurations:

CONFIGURATION 1: ORIGINAL
- Loss Function: CrossEntropy with linear inverse frequency weights
- Purpose: Faithful implementation of KEYSENTINEL as published
- Output Directory: keysentinel_baseline_original_seed42/

CONFIGURATION 2: FAIR COMPARISON  
- Loss Function: Focal Loss (γ=2.0) with SQRT class weights
- Purpose: Fair comparison under identical training setup to main method
- Output Directory: keysentinel_baseline_focal_sqrt_seed42/

ARCHITECTURE: IDENTICAL in both configurations
- All 910 regex patterns from KEYSENTINEL repository
- Complete T1-T6 filtering pipeline with adapted thresholds
- TextCNN classifier (6 conv + 3 FC layers)
- Candidate-extraction paradigm (context discarding)

ONLY DIFFERENCE: Training methodology (loss function + class weights)

This design allows reviewers to:
1. Verify faithful KEYSENTINEL implementation (Configuration 1)
2. Evaluate fair comparison (Configuration 2)
3. Isolate architectural contribution from training methodology

ADAPTED FOR SNIPPET-LEVEL TASK:
- T1 minimum length: 4 chars (vs 6 for file-level)
- T3 entropy thresholds: 2.0/<30, 2.5/segments (vs 2.4/3.0 for file-level)
- T4 word ratio: <50% (vs <35% for file-level)
- T5 retrained on candidate-level labels from snippets
- 3-class mapping: 0=No Leak, 1=Genuine Leak, 2=Placeholder/Weak

Run:
    # For Original configuration without focal loss:
    python keysentinel_baseline_two_configs.py --config original
    
    # For Fair Comparison configuration with focal loss:
    python keysentinel_baseline_two_configs.py --config fair

Requirements:
    pip install torch numpy pandas scikit-learn matplotlib seaborn

Author: Adapted from KEYSENTINEL (Zhou et al., IEEE S&P 2025)
"""

import os
import re
import sys
import json
import math
import time
import pickle
import argparse
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, matthews_corrcoef, f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION SELECTOR - TOGGLE BETWEEN EXPERIMENTS
# ============================================================

# Parse command line argument for configuration
parser = argparse.ArgumentParser(description='KEYSENTINEL Baseline with Two Configurations')
parser.add_argument('--config', type=str, default='fair', choices=['original', 'fair'],
                    help='Training configuration: "original" (CE+Linear) or "fair" (Focal+SQRT)')
args = parser.parse_args()

USE_FOCAL_LOSS = (args.config == 'fair')

# Set experiment name and configuration label
if USE_FOCAL_LOSS:
    EXPERIMENT_NAME = "keysentinel_baseline_focal_sqrt_seed42"
    CONFIG_LABEL = "FAIR COMPARISON"
    CONFIG_DESCRIPTION = "Focal Loss (γ=2.0) + SQRT Class Weights"
else:
    EXPERIMENT_NAME = "keysentinel_baseline_original_seed42"
    CONFIG_LABEL = "ORIGINAL"
    CONFIG_DESCRIPTION = "CrossEntropy + Linear Inverse Frequency Weights"

# ============================================================
# FILE PATHS CONFIGURATION
# ============================================================

# INPUT: Three separate CSV files (pre-split)
TRAIN_CSV = "/Data/CLD/CCLD_Final/Dataset/outputs/Dataset_splits/train.csv"
VAL_CSV = "/Data/CLD/CCLD_Final/Dataset/outputs/Dataset_splits/val.csv"
TEST_CSV = "/Data/CLD/CCLD_Final/Dataset/outputs/Dataset_splits/test.csv"

# KEYSENTINEL 910 regex patterns
KEYSENTINEL_REGEX_JSON = "/Data/CLD/CCLD_Final/KEYSENTINEL/regex_machine_human_v2.json"

# Output directory
OUTPUT_ROOT = "/Data/CLD/CCLD_Final/KEYSENTINEL/adopted_keysentinel_output"

# Create output directory for this configuration
OUTPUT_DIR = os.path.join(OUTPUT_ROOT, EXPERIMENT_NAME)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Output files
PREDICTIONS_CSV = os.path.join(OUTPUT_DIR, "test_predictions.csv")
RESULTS_PKL = os.path.join(OUTPUT_DIR, "results_seed42.pkl")
AGGREGATED_PKL = os.path.join(OUTPUT_DIR, "aggregated_results.pkl")
CONFUSION_DIR = os.path.join(OUTPUT_DIR, "confusion_matrices_seed42")
T5_MODEL_PATH = os.path.join(OUTPUT_DIR, "t5_textcnn_seed42.pth")
LOG_FILE = os.path.join(OUTPUT_DIR, "keysentinel_run.log")

os.makedirs(CONFUSION_DIR, exist_ok=True)

# ============================================================
# KEYSENTINEL HYPERPARAMETERS
# ============================================================

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# T1: String-assisted filter (LENIENT for snippets)
T1_MIN_LENGTH = 4  # Original: 6, Adapted: 4

# T3: Entropy thresholds (LENIENT for snippets)
T3_ENTROPY_THRESHOLD_SHORT = 2.0  # Original: 2.4, Adapted: 2.0
T3_ENTROPY_THRESHOLD_SEG = 2.5    # Original: 3.0, Adapted: 2.5
T3_SEGMENT_LENGTH = 8

# T4: Semantic filter (LENIENT for snippets)
T4_WORD_RATIO_THRESHOLD = 0.50  # Original: 0.35, Adapted: 0.50
T4_MIN_WORD_LENGTH = 4

# T5: TextCNN architecture (PRESERVED from paper)
T5_MAX_LEN = 30
T5_EMBED_DIM = 64
T5_NUM_FILTERS = 128
T5_KERNEL_SIZES = (3, 5, 7)
T5_DROPOUT = 0.2
T5_BATCH_SIZE = 256
T5_LEARNING_RATE = 1e-3
T5_EPOCHS = 5
T5_MAX_CANDIDATES_PER_SNIPPET = 50

# Similar secret merging
MERGE_SIMILARITY_THRESHOLD = 0.8

# Aggregation thresholds
TAU_STRONG = 0.50
TAU_PLACEHOLDER = 0.60

# ============================================================
# LOGGING SETUP
# ============================================================

class Logger:
    def __init__(self, log_file: str):
        self.terminal = sys.stdout
        self.log = open(log_file, 'w', encoding='utf-8')
    
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.flush()
    
    def flush(self):
        self.terminal.flush()
        self.log.flush()

def setup_logging():
    sys.stdout = Logger(LOG_FILE)
    sys.stderr = sys.stdout
    print("=" * 80)
    print(f"KEYSENTINEL BASELINE - {CONFIG_LABEL}")
    print("=" * 80)
    print(f"Configuration: {CONFIG_LABEL}")
    print(f"Training Setup: {CONFIG_DESCRIPTION}")
    print(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Device: {DEVICE}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Log file: {LOG_FILE}")
    
    if USE_FOCAL_LOSS:
        print("\n✓ Purpose: Fair comparison with identical training setup to main method")
        print("  - Loss Function: Focal Loss (γ=2.0)")
        print("  - Class Weights: SQRT-normalized inverse frequency")
        print("  - Architecture: KEYSENTINEL (context-discarding) - UNCHANGED")
    else:
        print("\n✓ Purpose: Faithful implementation of KEYSENTINEL as published")
        print("  - Loss Function: CrossEntropy")
        print("  - Class Weights: Linear inverse frequency")
        print("  - Architecture: KEYSENTINEL (context-discarding)")
    
    print("\nFilter Thresholds (Adapted for Snippet-Level):")
    print(f"  T1 min length: {T1_MIN_LENGTH} chars (original: 6)")
    print(f"  T3 entropy: {T3_ENTROPY_THRESHOLD_SHORT}/<30, {T3_ENTROPY_THRESHOLD_SEG}/segments (original: 2.4/3.0)")
    print(f"  T4 word ratio: <{T4_WORD_RATIO_THRESHOLD} (original: <0.35)")
    print("=" * 80)

def log_section(title: str):
    print(f"\n{'='*80}")
    print(f"{title}")
    print(f"{'='*80}")

# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def safe_div(a: float, b: float, default: float = 0.0) -> float:
    return a / b if b != 0 else default

def shannon_entropy(s: str) -> float:
    """Calculate Shannon entropy of string."""
    if not s:
        return 0.0
    freq = {}
    for ch in s:
        freq[ch] = freq.get(ch, 0) + 1
    n = len(s)
    ent = 0.0
    for count in freq.values():
        p = count / n
        ent -= p * math.log2(p)
    return ent

def segment_entropy(s: str, seg_len: int = 8) -> float:
    """Calculate average entropy across segments."""
    if not s:
        return 0.0
    s = s.strip()
    if len(s) <= seg_len:
        return shannon_entropy(s)
    
    entropies = []
    for i in range(0, len(s), seg_len):
        seg = s[i:i + seg_len]
        if seg:
            entropies.append(shannon_entropy(seg))
    
    return sum(entropies) / max(len(entropies), 1)

def jaro_winkler_similarity(s1: str, s2: str) -> float:
    """Approximate Jaro-Winkler similarity."""
    return SequenceMatcher(None, s1, s2).ratio()

# ============================================================
# FOCAL LOSS (For Fair Comparison Configuration)
# ============================================================

class FocalLoss(nn.Module):
    """
    Focal Loss (Lin et al., 2017) for handling class imbalance.
    
    This implementation is IDENTICAL to the main method's focal loss
    to ensure fair comparison under identical training conditions.
    
    The focal loss focuses learning on hard examples by down-weighting
    easy examples, which is particularly effective for class imbalance.
    
    Reference: 
        Lin et al. "Focal Loss for Dense Object Detection" ICCV 2017
        https://arxiv.org/abs/1708.02002
    
    Args:
        alpha: Class weights (tensor of shape [num_classes])
        gamma: Focusing parameter (typically 2.0)
    """
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha  # Class weights (tensor)
        self.gamma = gamma  # Focusing parameter
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: Logits from model [batch_size, num_classes]
            targets: True labels [batch_size]
        
        Returns:
            Focal loss value (scalar)
        """
        # Standard cross-entropy loss
        ce_loss = F.cross_entropy(
            inputs, targets, 
            reduction='none', 
            weight=self.alpha
        )
        
        # Probability of correct class
        pt = torch.exp(-ce_loss)
        
        # Focal loss: down-weight easy examples
        focal_loss = ((1 - pt) ** self.gamma * ce_loss).mean()
        
        return focal_loss

# ============================================================
# CLASS WEIGHT COMPUTATION - TWO METHODS
# ============================================================

def compute_linear_class_weights(labels: List[int]) -> torch.Tensor:
    """
    Linear inverse frequency weighting (original KEYSENTINEL approach).
    
    Used in Configuration 1 (Original).
    
    This is the standard inverse frequency weighting:
    weight[c] = total_samples / (num_classes * count[c])
    
    Args:
        labels: List of integer labels
    
    Returns:
        Tensor of class weights, shape [num_classes]
    """
    class_counts = Counter(labels)
    total = len(labels)
    num_classes = len(class_counts)
    
    # Linear inverse frequency
    weights = torch.zeros(num_classes)
    for cls, count in class_counts.items():
        weights[cls] = total / (num_classes * count)
    
    # Normalize to mean = 1.0
    weights = weights / weights.mean()
    
    print(f"\n✓ Class weights computed (LINEAR method):")
    for cls in sorted(class_counts.keys()):
        print(f"    Class {cls}: {weights[cls]:.4f} (n={class_counts[cls]})")
    
    return weights

def compute_sqrt_class_weights(labels: List[int]) -> torch.Tensor:
    """
    SQRT inverse frequency weighting (from main method).
    
    Used in Configuration 2 (Fair Comparison).
    
    SQRT weighting is less aggressive than linear weighting,
    providing better balance for severe class imbalance:
    weight[c] = sqrt(total_samples / count[c])
    
    This implementation is IDENTICAL to the main method for fair comparison.
    
    Args:
        labels: List of integer labels
    
    Returns:
        Tensor of class weights, shape [num_classes]
    """
    class_counts = Counter(labels)
    total = len(labels)
    num_classes = len(class_counts)
    
    # SQRT weighting - less extreme than linear
    weights = torch.zeros(num_classes)
    for cls, count in class_counts.items():
        weights[cls] = np.sqrt(total / count)
    
    # Normalize to sum to num_classes
    weights = weights / weights.sum() * num_classes
    
    print(f"\n✓ Class weights computed (SQRT method):")
    for cls in sorted(class_counts.keys()):
        print(f"    Class {cls}: {weights[cls]:.4f} (n={class_counts[cls]})")
    
    return weights

# ============================================================
# LOAD 910 REGEX PATTERNS (C0)
# ============================================================

def load_keysentinel_patterns() -> List[Dict]:
    """Load all 910 regex patterns from KEYSENTINEL repository."""
    log_section("Loading KEYSENTINEL 910 Regex Patterns")
    
    if not os.path.exists(KEYSENTINEL_REGEX_JSON):
        raise FileNotFoundError(f"KEYSENTINEL regex file not found: {KEYSENTINEL_REGEX_JSON}")
    
    with open(KEYSENTINEL_REGEX_JSON, 'r', encoding='utf-8') as f:
        patterns = json.load(f)
    
    print(f"Loaded {len(patterns)} regex patterns")
    
    # Count by series
    series_counts = defaultdict(int)
    for p in patterns:
        series_counts[p.get('series', 'unknown')] += 1
    
    print(f"\nTop 10 pattern series:")
    for series, count in sorted(series_counts.items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"  {series}: {count}")
    
    return patterns

# ============================================================
# CANDIDATE EXTRACTION (C0)
# ============================================================

@dataclass
class Candidate:
    value: str
    rule_name: str
    series: str
    is_mechanical: str
    position: int

def extract_candidates_c0(snippet: str, patterns: List[Dict]) -> List[Candidate]:
    """C0: Extract candidates using all 910 KEYSENTINEL regex patterns."""
    if not isinstance(snippet, str):
        snippet = str(snippet)
    
    candidates = []
    seen = set()
    
    for pattern_info in patterns:
        try:
            regex = re.compile(pattern_info['regex'], re.IGNORECASE)
        except re.error:
            continue
        
        for match in regex.finditer(snippet):
            # Extract captured group or full match
            if regex.groups >= 1:
                value = match.group(1)
                pos = match.start(1)
            else:
                value = match.group(0)
                pos = match.start(0)
            
            if not value or len(value) < 3:
                continue
            
            # Deduplicate
            key = (value, pattern_info['rule_name'])
            if key in seen:
                continue
            seen.add(key)
            
            candidates.append(Candidate(
                value=value.strip(),
                rule_name=pattern_info['rule_name'],
                series=pattern_info.get('series', 'unknown'),
                is_mechanical=pattern_info.get('is_mechanical', 'unknown'),
                position=pos
            ))
    
    return candidates

# ============================================================
# T1: STRING-ASSISTED FILTER (LENIENT)
# ============================================================

def T1_string_assisted(candidates: List[Candidate]) -> List[Candidate]:
    """
    T1: String-assisted filter with LENIENT thresholds for snippet-level task.
    Adapted: min_length = 4 (vs 6 for file-level)
    """
    filtered = []
    
    for cand in candidates:
        val = cand.value
        
        # LENIENT: Skip only VERY short strings (4 vs original 6)
        if len(val) < T1_MIN_LENGTH:
            continue
        
        # Skip OBVIOUS paths/URLs only
        if re.search(r'^(https?://|www\.|/usr/|/home/|C:\\)', val, re.IGNORECASE):
            continue
        
        # Skip OBVIOUS natural language sentences only
        if val.count(' ') > 5 and len(val.split()) > 6:
            continue
        
        filtered.append(cand)
    
    return filtered

# ============================================================
# T2: PATTERN FILTER (LENIENT)
# ============================================================

def T2_pattern_filter(candidates: List[Candidate]) -> List[Candidate]:
    """
    T2: Pattern filter - only remove EXTREME placeholder patterns.
    LENIENT: Only filter patterns like "aaaaaa" (6+ repeated chars)
    """
    filtered = []
    
    # Only extreme placeholder patterns
    weak_patterns = [
        r'^[a]{6,}$',  # aaaaaa... (6+ chars, vs original 4+)
        r'^[1]{6,}$',  # 111111...
        r'^[0]{6,}$',  # 000000...
    ]
    
    for cand in candidates:
        val = cand.value.lower()
        
        is_weak = False
        for pattern in weak_patterns:
            if re.match(pattern, val):
                is_weak = True
                break
        
        if not is_weak:
            filtered.append(cand)
    
    return filtered

# ============================================================
# T3: ENTROPY FILTER (LENIENT)
# ============================================================

# Strong patterns to always keep
STRONG_PATTERNS = [
    re.compile(r'\bAKIA[0-9A-Z]{16}\b'),
    re.compile(r'\bAIza[0-9A-Za-z\-_]{35}\b'),
    re.compile(r'\beyJ[a-zA-Z0-9_\-]+\.[a-zA-Z0-9_\-]+\.[a-zA-Z0-9_\-]+\b'),
    re.compile(r'-----BEGIN (?:RSA |EC |)?PRIVATE KEY-----'),
]

def is_strong_pattern(s: str) -> bool:
    """Check if string matches definitive strong credential patterns."""
    return any(pattern.search(s) for pattern in STRONG_PATTERNS)

def T3_entropy_filter(candidates: List[Candidate]) -> List[Candidate]:
    """
    T3: Entropy filter with LENIENT thresholds for snippet-level task.
    Adapted: 2.0/<30 and 2.5/segments (vs 2.4/3.0 for file-level)
    """
    filtered = []
    
    for cand in candidates:
        val = cand.value.strip()
        
        # LENIENT: Lower thresholds (2.0 vs 2.4, 2.5 vs 3.0)
        if len(val) < 30:
            ent = shannon_entropy(val)
            threshold = T3_ENTROPY_THRESHOLD_SHORT
        else:
            ent = segment_entropy(val, T3_SEGMENT_LENGTH)
            threshold = T3_ENTROPY_THRESHOLD_SEG
        
        if ent >= threshold:
            filtered.append(cand)
        elif is_strong_pattern(val):
            # Always keep strong patterns regardless of entropy
            filtered.append(cand)
    
    return filtered

# ============================================================
# T4: SEMANTIC FILTER (LENIENT)
# ============================================================

def T4_semantic_filter(candidates: List[Candidate]) -> List[Candidate]:
    """
    T4: Semantic filter with LENIENT threshold for snippet-level task.
    Adapted: <50% word ratio (vs <35% for file-level)
    """
    filtered = []
    
    for cand in candidates:
        val = cand.value
        
        # Simple word tokenization
        tokens = re.findall(r'[a-zA-Z]{4,}', val)
        
        if not tokens:
            # No obvious words -> likely secret
            filtered.append(cand)
            continue
        
        # Calculate word-to-length ratio
        word_chars = sum(len(t) for t in tokens)
        ratio = word_chars / max(len(val), 1)
        
        # LENIENT: <50% word ratio (vs <35% original)
        if ratio < T4_WORD_RATIO_THRESHOLD:
            filtered.append(cand)
    
    return filtered

# ============================================================
# T6: PREFIX FILTER
# ============================================================

def T6_prefix_filter(candidates: List[Candidate]) -> List[Candidate]:
    """T6: Prefix filter for generic test/example prefixes."""
    filtered = []
    
    generic_prefixes = ['test', 'example', 'sample', 'demo', 'fake', 'mock']
    
    for cand in candidates:
        val_lower = cand.value.lower()
        
        # Check if value is ONLY a generic prefix repeated
        is_only_generic = any(
            val_lower == prefix * (len(val_lower) // len(prefix))
            for prefix in generic_prefixes
            if len(prefix) > 0 and len(val_lower) % len(prefix) == 0
        )
        
        if not is_only_generic:
            filtered.append(cand)
    
    return filtered

# ============================================================
# SIMILAR SECRET MERGING
# ============================================================

def merge_similar_candidates(candidates: List[Candidate]) -> List[Candidate]:
    """Merge similar candidates using Jaro-Winkler similarity."""
    if len(candidates) <= 1:
        return candidates
    
    merged = []
    seen = set()
    
    for i, cand1 in enumerate(candidates):
        if i in seen:
            continue
        
        group = [cand1]
        for j in range(i + 1, len(candidates)):
            if j in seen:
                continue
            
            cand2 = candidates[j]
            similarity = jaro_winkler_similarity(cand1.value, cand2.value)
            
            if similarity >= MERGE_SIMILARITY_THRESHOLD:
                group.append(cand2)
                seen.add(j)
        
        # Keep longest from group
        representative = max(group, key=lambda c: len(c.value))
        merged.append(representative)
    
    return merged

# ============================================================
# PLACEHOLDER DETECTION
# ============================================================

def is_placeholder_indicator(s: str) -> bool:
    """Check if string contains placeholder evidence."""
    s_upper = s.upper()
    markers = [
        'YOUR_', 'REPLACE', 'CHANGE_ME', 'CHANGEME', 'EXAMPLE',
        'DUMMY', 'PLACEHOLDER', 'INSERT_', 'TODO', 'TBD',
        '<API', '<TOKEN', '<KEY', '<SECRET', '<PASSWORD>',
        '{API', '{TOKEN', '{KEY', '{SECRET', '{PASSWORD}',
    ]
    return any(m in s_upper for m in markers)

# ============================================================
# T5: TEXT-CNN (3-Way Classifier)
# ============================================================

class CharVocab:
    """Character vocabulary for byte-level encoding."""
    PAD_IDX = 256
    VOCAB_SIZE = 257
    
    @staticmethod
    def encode(text: str, max_len: int) -> List[int]:
        """Encode string to byte indices."""
        if not isinstance(text, str):
            text = str(text)
        
        try:
            byte_seq = text.encode('utf-8', errors='ignore')
        except:
            byte_seq = b''
        
        ids = [int(b) for b in byte_seq[:max_len]]
        
        if len(ids) < max_len:
            ids += [CharVocab.PAD_IDX] * (max_len - len(ids))
        
        return ids

class TextCNN3Way(nn.Module):
    """
    KEYSENTINEL T5: Text-CNN architecture (6 conv + 3 FC layers).
    PRESERVED from paper exactly.
    """
    def __init__(self, embed_dim: int, num_filters: int, kernel_sizes: Tuple[int, ...], dropout: float):
        super().__init__()
        
        self.embedding = nn.Embedding(
            CharVocab.VOCAB_SIZE,
            embed_dim,
            padding_idx=CharVocab.PAD_IDX
        )
        
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, k, padding=k // 2)
            for k in kernel_sizes
        ])
        
        fc_input_dim = num_filters * len(kernel_sizes)
        self.fc1 = nn.Linear(fc_input_dim, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 3)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)
        emb = emb.transpose(1, 2)
        
        conv_outputs = []
        for conv in self.convs:
            h = F.relu(conv(emb))
            h = F.max_pool1d(h, kernel_size=h.size(2))
            h = h.squeeze(2)
            conv_outputs.append(h)
        
        z = torch.cat(conv_outputs, dim=1)
        z = self.dropout(F.relu(self.fc1(z)))
        z = self.dropout(F.relu(self.fc2(z)))
        z = self.fc3(z)
        
        return z

# ============================================================
# T5 TRAINING DATASET
# ============================================================

class CandidateDataset(Dataset):
    """Dataset for candidate-level training."""
    def __init__(self, strings: List[str], labels: List[int], max_len: int):
        self.strings = strings
        self.labels = labels
        self.max_len = max_len
    
    def __len__(self) -> int:
        return len(self.labels)
    
    def __getitem__(self, idx: int):
        s = self.strings[idx]
        y = int(self.labels[idx])
        x = torch.tensor(CharVocab.encode(s, self.max_len), dtype=torch.long)
        return x, torch.tensor(y, dtype=torch.long)

def build_candidate_training_data(df: pd.DataFrame, patterns: List[Dict]) -> Tuple[List[str], List[int]]:
    """
    Build candidate-level training data from snippet labels.
    WITH FALLBACK for cases where filters are too strict.
    """
    log_section(f"Building Candidate Training Dataset ({len(df)} snippets)")
    
    candidate_strings = []
    candidate_labels = []
    
    stats = {'c0': 0, 'c1': 0, 'c2': 0, 'c3': 0, 'c4': 0, 'c5': 0, 'c6': 0, 'fallback': 0}
    
    for idx, row in df.iterrows():
        snippet = row['code_snippets']
        label = int(row['label'])
        
        # Full pipeline: C0 -> T1-T6 -> Merge
        c0 = extract_candidates_c0(snippet, patterns)
        stats['c0'] += len(c0)
        
        c1 = T1_string_assisted(c0)
        stats['c1'] += len(c1)
        
        c2 = T2_pattern_filter(c1)
        stats['c2'] += len(c2)
        
        c3 = T3_entropy_filter(c2)
        stats['c3'] += len(c3)
        
        c4 = T4_semantic_filter(c3)
        stats['c4'] += len(c4)
        
        c5 = T6_prefix_filter(c4)
        stats['c5'] += len(c5)
        
        c6 = merge_similar_candidates(c5)
        stats['c6'] += len(c6)
        
        # FALLBACK: If filters removed everything, use C0 candidates
        if not c6 and c0:
            c6 = c0[:T5_MAX_CANDIDATES_PER_SNIPPET]
            stats['fallback'] += 1
        
        # Limit candidates per snippet
        if len(c6) > T5_MAX_CANDIDATES_PER_SNIPPET:
            c6 = c6[:T5_MAX_CANDIDATES_PER_SNIPPET]
        
        # Label all candidates with snippet label
        for cand in c6:
            candidate_strings.append(cand.value[:T5_MAX_LEN])
            candidate_labels.append(label)
        
        if (idx + 1) % 500 == 0:
            print(f"Processed {idx + 1}/{len(df)} snippets...")
    
    print(f"\nFilter Statistics (total candidates):")
    print(f"  C0 (Regex extraction): {stats['c0']}")
    print(f"  After T1 (String-assisted): {stats['c1']} ({100*stats['c1']/max(stats['c0'],1):.1f}%)")
    print(f"  After T2 (Pattern filter): {stats['c2']} ({100*stats['c2']/max(stats['c0'],1):.1f}%)")
    print(f"  After T3 (Entropy): {stats['c3']} ({100*stats['c3']/max(stats['c0'],1):.1f}%)")
    print(f"  After T4 (Semantic): {stats['c4']} ({100*stats['c4']/max(stats['c0'],1):.1f}%)")
    print(f"  After T6 (Prefix): {stats['c5']} ({100*stats['c5']/max(stats['c0'],1):.1f}%)")
    print(f"  After Merging: {stats['c6']} ({100*stats['c6']/max(stats['c0'],1):.1f}%)")
    print(f"  Fallback used: {stats['fallback']} snippets")
    
    print(f"\nTotal training candidates: {len(candidate_strings)}")
    
    # Count by class
    counts = {0: 0, 1: 0, 2: 0}
    for y in candidate_labels:
        counts[int(y)] += 1
    
    print(f"Candidate distribution:")
    print(f"  Class 0 (No Leak): {counts[0]}")
    print(f"  Class 1 (Genuine Leak): {counts[1]}")
    print(f"  Class 2 (Placeholder): {counts[2]}")
    
    return candidate_strings, candidate_labels

def train_t5_textcnn(train_strings: List[str], train_labels: List[int],
                     val_strings: List[str], val_labels: List[int]) -> None:
    """
    Train T5 TextCNN on candidate dataset.
    
    MODIFIED: Uses configuration-specific loss function and class weights.
    """
    log_section(f"Training T5 TextCNN - {CONFIG_LABEL}")
    
    if len(train_labels) < 50:
        raise ValueError(
            f"Insufficient training candidates: {len(train_labels)}. "
            f"Need at least 50. Consider making filters more lenient or checking your dataset."
        )
    
    # Create dataloaders
    train_dataset = CandidateDataset(train_strings, train_labels, T5_MAX_LEN)
    val_dataset = CandidateDataset(val_strings, val_labels, T5_MAX_LEN)
    
    train_loader = DataLoader(train_dataset, batch_size=T5_BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=T5_BATCH_SIZE, shuffle=False, num_workers=0)
    
    # Initialize model
    model = TextCNN3Way(
        embed_dim=T5_EMBED_DIM,
        num_filters=T5_NUM_FILTERS,
        kernel_sizes=T5_KERNEL_SIZES,
        dropout=T5_DROPOUT
    ).to(DEVICE)
    
    # CONFIGURATION-SPECIFIC: Compute class weights and loss function
    if USE_FOCAL_LOSS:
        print("\n" + "="*80)
        print("TRAINING CONFIGURATION: FAIR COMPARISON")
        print("="*80)
        print("✓ Using Focal Loss (γ=2.0) with SQRT class weights")
        print("✓ Identical training setup to main method")
        print("✓ Purpose: Fair comparison under equal conditions")
        print("="*80)
        
        class_weights = compute_sqrt_class_weights(train_labels).to(DEVICE)
        criterion = FocalLoss(alpha=class_weights, gamma=2.0).to(DEVICE)
    else:
        print("\n" + "="*80)
        print("TRAINING CONFIGURATION: ORIGINAL")
        print("="*80)
        print("✓ Using CrossEntropy with Linear inverse frequency weights")
        print("✓ Faithful KEYSENTINEL implementation")
        print("="*80)
        
        class_weights = compute_linear_class_weights(train_labels).to(DEVICE)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=T5_LEARNING_RATE)
    
    # Training loop
    best_val_f1 = 0.0
    best_state = None
    
    for epoch in range(1, T5_EPOCHS + 1):
        # Train
        model.train()
        total_loss = 0.0
        
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)
            
            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        
        # Validate
        model.eval()
        val_preds = []
        val_true = []
        
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch = x_batch.to(DEVICE)
                logits = model(x_batch)
                preds = torch.argmax(logits, dim=1).cpu().tolist()
                val_preds.extend(preds)
                val_true.extend(y_batch.tolist())
        
        # Macro F1
        val_f1 = f1_score(val_true, val_preds, average='macro', zero_division=0)
        
        print(f"Epoch {epoch}/{T5_EPOCHS}: Loss={avg_loss:.4f}, Val Macro F1={val_f1:.4f}")
        
        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {
                'model_state_dict': model.state_dict(),
                'config': {
                    'max_len': T5_MAX_LEN,
                    'embed_dim': T5_EMBED_DIM,
                    'num_filters': T5_NUM_FILTERS,
                    'kernel_sizes': list(T5_KERNEL_SIZES),
                    'dropout': T5_DROPOUT,
                },
                'best_val_f1': best_val_f1,
                'training_config': CONFIG_LABEL,
                'use_focal_loss': USE_FOCAL_LOSS,
            }
    
    # Save model
    torch.save(best_state, T5_MODEL_PATH)
    print(f"\nSaved best model: {T5_MODEL_PATH}")
    print(f"Best validation macro F1: {best_val_f1:.4f}")
    print(f"Training configuration: {CONFIG_LABEL}")

def load_t5_model() -> TextCNN3Way:
    """Load trained T5 model."""
    checkpoint = torch.load(T5_MODEL_PATH, map_location=DEVICE)
    cfg = checkpoint['config']
    
    model = TextCNN3Way(
        embed_dim=cfg['embed_dim'],
        num_filters=cfg['num_filters'],
        kernel_sizes=tuple(cfg['kernel_sizes']),
        dropout=cfg['dropout']
    ).to(DEVICE)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Verify configuration matches
    if 'training_config' in checkpoint:
        loaded_config = checkpoint['training_config']
        if loaded_config != CONFIG_LABEL:
            print(f"\n⚠ WARNING: Loaded model trained with {loaded_config}, but running {CONFIG_LABEL}")
    
    return model

def t5_predict_batch(candidates: List[Candidate], model: TextCNN3Way) -> np.ndarray:
    """Get T5 predictions for candidate batch."""
    if not candidates:
        return np.zeros((0, 3), dtype=np.float32)
    
    strings = [c.value[:T5_MAX_LEN] for c in candidates]
    
    with torch.no_grad():
        x = torch.tensor(
            [CharVocab.encode(s, T5_MAX_LEN) for s in strings],
            dtype=torch.long,
            device=DEVICE
        )
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
    
    return probs

# ============================================================
# SNIPPET-LEVEL PREDICTION
# ============================================================

@dataclass
class SnippetPrediction:
    predicted_label: int
    prob_class_0: float
    prob_class_1: float
    prob_class_2: float
    confidence_score: float
    num_candidates: int
    strong_pattern_hit: bool
    placeholder_hit: bool

def predict_snippet(snippet: str, patterns: List[Dict], model: TextCNN3Way) -> SnippetPrediction:
    """
    Full KEYSENTINEL pipeline for one snippet:
    C0 -> T1 -> T2 -> T3 -> T4 -> T6 -> Merge -> T5 -> Aggregation
    """
    # C0: Extract candidates
    c0 = extract_candidates_c0(snippet, patterns)
    
    # T1-T6: Apply filters
    c1 = T1_string_assisted(c0)
    c2 = T2_pattern_filter(c1)
    c3 = T3_entropy_filter(c2)
    c4 = T4_semantic_filter(c3)
    c5 = T6_prefix_filter(c4)
    c6 = merge_similar_candidates(c5)
    
    # Check for strong patterns and placeholders
    strong_hit = any(is_strong_pattern(c.value) for c in c6)
    placeholder_hit = any(is_placeholder_indicator(c.value) for c in c6)
    
    # If no candidates survive filters
    if not c6:
        # Fallback: use C0 if available
        if c0:
            c6 = c0[:10]
        else:
            # No candidates at all
            if is_placeholder_indicator(snippet):
                pred = 2
                probs = [0.0, 0.0, 1.0]
            else:
                pred = 0
                probs = [1.0, 0.0, 0.0]
            
            return SnippetPrediction(
                predicted_label=pred,
                prob_class_0=probs[0],
                prob_class_1=probs[1],
                prob_class_2=probs[2],
                confidence_score=max(probs),
                num_candidates=0,
                strong_pattern_hit=False,
                placeholder_hit=is_placeholder_indicator(snippet)
            )
    
    # T5: Get predictions for all candidates
    probs = t5_predict_batch(c6, model)  # [N, 3]
    
    # Get max probabilities for each class
    p0_max = float(probs[:, 0].max())
    p1_max = float(probs[:, 1].max())
    p2_max = float(probs[:, 2].max())
    
    # Snippet-level aggregation (Priority: Strong > Placeholder > No Leak)
    if strong_hit or (p1_max >= TAU_STRONG):
        pred = 1
    elif placeholder_hit or (p2_max >= TAU_PLACEHOLDER):
        pred = 2
    else:
        pred = 0
    
    # Calculate snippet-level probabilities (average of candidates)
    prob_0 = float(probs[:, 0].mean())
    prob_1 = float(probs[:, 1].mean())
    prob_2 = float(probs[:, 2].mean())
    
    # Confidence score = max probability
    confidence = max(prob_0, prob_1, prob_2)
    
    return SnippetPrediction(
        predicted_label=pred,
        prob_class_0=prob_0,
        prob_class_1=prob_1,
        prob_class_2=prob_2,
        confidence_score=confidence,
        num_candidates=len(c6),
        strong_pattern_hit=strong_hit,
        placeholder_hit=placeholder_hit
    )

# ============================================================
# EVALUATION METRICS
# ============================================================

def compute_per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """Compute per-class metrics with One-vs-Rest MCC."""
    classes = [0, 1, 2]
    metrics = {}
    
    for c in classes:
        y_true_binary = (y_true == c).astype(int)
        y_pred_binary = (y_pred == c).astype(int)
        
        tn = np.sum((y_true_binary == 0) & (y_pred_binary == 0))
        fp = np.sum((y_true_binary == 0) & (y_pred_binary == 1))
        fn = np.sum((y_true_binary == 1) & (y_pred_binary == 0))
        tp = np.sum((y_true_binary == 1) & (y_pred_binary == 1))
        
        precision = safe_div(tp, tp + fp, 0.0)
        recall = safe_div(tp, tp + fn, 0.0)
        f1 = safe_div(2 * precision * recall, precision + recall, 0.0)
        mcc = matthews_corrcoef(y_true_binary, y_pred_binary)
        support = int(np.sum(y_true == c))
        
        metrics[f'class_{c}'] = {
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'mcc': float(mcc),
            'support': support
        }
    
    return metrics

def compute_overall_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """Compute overall metrics."""
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    
    macro_f1 = float(np.mean(f1))
    micro_f1 = accuracy
    total_support = support.sum()
    weighted_f1 = float(np.sum(f1 * support) / total_support) if total_support > 0 else 0.0
    overall_mcc = matthews_corrcoef(y_true, y_pred)
    
    return {
        'accuracy': float(accuracy),
        'macro_f1': float(macro_f1),
        'micro_f1': float(micro_f1),
        'weighted_f1': float(weighted_f1),
        'mcc': float(overall_mcc)
    }

def compute_language_metrics(df: pd.DataFrame) -> Dict:
    """Compute per-language metrics."""
    languages = df['language'].unique()
    lang_metrics = {}
    
    for lang in languages:
        lang_df = df[df['language'] == lang]
        y_true = lang_df['true_label'].values
        y_pred = lang_df['predicted_label'].values
        
        if len(y_true) == 0:
            continue
        
        per_class = compute_per_class_metrics(y_true, y_pred)
        overall = compute_overall_metrics(y_true, y_pred)
        
        lang_metrics[lang] = {
            'per_class': per_class,
            'overall': overall,
            'support': len(y_true)
        }
    
    return lang_metrics

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, 
                         language: str, output_path: str):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Leak', 'Genuine Leak', 'Placeholder/Weak'],
                yticklabels=['No Leak', 'Genuine Leak', 'Placeholder/Weak'])
    plt.title(f'Confusion Matrix - {language} ({CONFIG_LABEL})')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

def save_confusion_matrices(df: pd.DataFrame):
    """Save confusion matrices for each language."""
    log_section("Generating Confusion Matrices")
    
    languages = df['language'].unique()
    
    for lang in languages:
        lang_df = df[df['language'] == lang]
        y_true = lang_df['true_label'].values
        y_pred = lang_df['predicted_label'].values
        
        # PNG
        png_path = os.path.join(CONFUSION_DIR, f"{lang}_confusion_matrix.png")
        plot_confusion_matrix(y_true, y_pred, lang, png_path)
        
        # CSV
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
        csv_path = os.path.join(CONFUSION_DIR, f"{lang}_confusion_matrix.csv")
        cm_df = pd.DataFrame(cm, 
                            index=['True_0', 'True_1', 'True_2'],
                            columns=['Pred_0', 'Pred_1', 'Pred_2'])
        cm_df.to_csv(csv_path)
        
        print(f"Saved: {lang}")
    
    print(f"\nConfusion matrices saved to: {CONFUSION_DIR}")

# ============================================================
# MAIN PIPELINE
# ============================================================

def main():
    setup_logging()
    set_seed(SEED)
    
    # Load THREE separate CSV files (pre-split)
    log_section("Loading Pre-Split Datasets")
    
    print(f"Reading train.csv: {TRAIN_CSV}")
    train_df = pd.read_csv(TRAIN_CSV)
    
    print(f"Reading val.csv: {VAL_CSV}")
    val_df = pd.read_csv(VAL_CSV)
    
    print(f"Reading test.csv: {TEST_CSV}")
    test_df = pd.read_csv(TEST_CSV)
    
    # Validate required columns
    required_cols = ['code_snippets', 'label', 'language']
    for name, df in [('train', train_df), ('val', val_df), ('test', test_df)]:
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"{name}.csv missing columns: {missing}")
    
    # Process dataframes
    for df in [train_df, val_df, test_df]:
        df['code_snippets'] = df['code_snippets'].fillna('').astype(str)
        df['label'] = df['label'].astype(int)
        df['language'] = df['language'].astype(str)
    
    # Drop empty snippets
    train_df = train_df[train_df['code_snippets'].str.strip().astype(bool)].reset_index(drop=True)
    val_df = val_df[val_df['code_snippets'].str.strip().astype(bool)].reset_index(drop=True)
    test_df = test_df[test_df['code_snippets'].str.strip().astype(bool)].reset_index(drop=True)
    
    print(f"\nDataset sizes:")
    print(f"  Train: {len(train_df)} samples")
    print(f"  Val: {len(val_df)} samples")
    print(f"  Test: {len(test_df)} samples")
    
    print(f"\nLabel distribution (combined):")
    all_labels = pd.concat([train_df['label'], val_df['label'], test_df['label']])
    print(all_labels.value_counts().sort_index())
    
    print(f"\nLanguage distribution (combined):")
    all_langs = pd.concat([train_df['language'], val_df['language'], test_df['language']])
    print(all_langs.value_counts())
    
    # Load KEYSENTINEL patterns
    patterns = load_keysentinel_patterns()
    
    # Build candidate training data and train T5
    if not os.path.exists(T5_MODEL_PATH):
        print(f"\nT5 model not found for {CONFIG_LABEL}, training from scratch...")
        
        train_strings, train_labels = build_candidate_training_data(train_df, patterns)
        val_strings, val_labels = build_candidate_training_data(val_df, patterns)
        
        # Train T5 (uses configuration-specific loss and weights)
        train_t5_textcnn(train_strings, train_labels, val_strings, val_labels)
    else:
        print(f"\nFound existing T5 model: {T5_MODEL_PATH}")
    
    # Load T5 model
    log_section("Loading T5 Model")
    model = load_t5_model()
    print("Model loaded successfully")
    
    # Predict on test set
    log_section(f"Predicting on Test Set - {CONFIG_LABEL}")
    
    predictions = []
    
    for idx, row in test_df.iterrows():
        snippet = row['code_snippets']
        true_label = int(row['label'])
        language = row['language']
        
        # Get prediction
        pred = predict_snippet(snippet, patterns, model)
        
        predictions.append({
            'sample_id': int(idx),
            'code_snippet': snippet,
            'language': language,
            'true_label': true_label,
            'predicted_label': pred.predicted_label,
            'prob_class_0': pred.prob_class_0,
            'prob_class_1': pred.prob_class_1,
            'prob_class_2': pred.prob_class_2,
            'confidence_score': pred.confidence_score,
            'correct': int(pred.predicted_label == true_label)
        })
        
        if (idx + 1) % 100 == 0:
            print(f"Processed {idx + 1}/{len(test_df)} test samples...")
    
    # Save predictions CSV with exact column order
    pred_df = pd.DataFrame(predictions)
    pred_df = pred_df[[
        'sample_id',
        'code_snippet',
        'language',
        'true_label',
        'predicted_label',
        'prob_class_0',
        'prob_class_1',
        'prob_class_2',
        'confidence_score',
        'correct'
    ]]
    pred_df.to_csv(PREDICTIONS_CSV, index=False)
    print(f"\nSaved predictions: {PREDICTIONS_CSV}")
    
    # Compute metrics
    log_section(f"Computing Metrics - {CONFIG_LABEL}")
    
    y_true = pred_df['true_label'].values
    y_pred = pred_df['predicted_label'].values
    
    per_class_metrics = compute_per_class_metrics(y_true, y_pred)
    overall_metrics = compute_overall_metrics(y_true, y_pred)
    language_metrics = compute_language_metrics(pred_df)
    
    # Print results
    print("\n" + "="*80)
    print(f"OVERALL METRICS - {CONFIG_LABEL}")
    print("="*80)
    for metric, value in overall_metrics.items():
        print(f"{metric:20s}: {value:.4f}")
    
    print("\n" + "="*80)
    print(f"PER-CLASS METRICS (One-vs-Rest) - {CONFIG_LABEL}")
    print("="*80)
    for class_name, metrics in per_class_metrics.items():
        print(f"\n{class_name}:")
        for metric, value in metrics.items():
            if metric == 'support':
                print(f"  {metric:15s}: {value}")
            else:
                print(f"  {metric:15s}: {value:.4f}")
    
    print("\n" + "="*80)
    print(f"PER-LANGUAGE METRICS - {CONFIG_LABEL}")
    print("="*80)
    for lang, metrics in sorted(language_metrics.items()):
        print(f"\n{lang} (n={metrics['support']}):")
        for metric, value in metrics['overall'].items():
            print(f"  {metric:15s}: {value:.4f}")
    
    # Save results
    results = {
        'configuration': CONFIG_LABEL,
        'use_focal_loss': USE_FOCAL_LOSS,
        'overall_metrics': overall_metrics,
        'per_class_metrics': per_class_metrics,
        'language_metrics': language_metrics,
        'predictions': predictions,
        'seed': SEED,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'filter_config': {
            'T1_min_length': T1_MIN_LENGTH,
            'T3_entropy_short': T3_ENTROPY_THRESHOLD_SHORT,
            'T3_entropy_seg': T3_ENTROPY_THRESHOLD_SEG,
            'T4_word_ratio': T4_WORD_RATIO_THRESHOLD,
        },
        'training_config': {
            'loss_function': 'Focal Loss (gamma=2.0)' if USE_FOCAL_LOSS else 'CrossEntropy',
            'class_weights': 'SQRT inverse frequency' if USE_FOCAL_LOSS else 'Linear inverse frequency',
        }
    }
    
    with open(RESULTS_PKL, 'wb') as f:
        pickle.dump(results, f)
    print(f"\nSaved results: {RESULTS_PKL}")
    
    # Aggregated results
    aggregated = {'seed_42': results}
    with open(AGGREGATED_PKL, 'wb') as f:
        pickle.dump(aggregated, f)
    print(f"Saved aggregated results: {AGGREGATED_PKL}")
    
    # Save confusion matrices
    save_confusion_matrices(pred_df)
    
    # Final summary
    log_section(f"EXPERIMENT COMPLETE - {CONFIG_LABEL}")
    print(f"Configuration: {CONFIG_LABEL}")
    print(f"Training Setup: {CONFIG_DESCRIPTION}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Predictions CSV: {PREDICTIONS_CSV}")
    print(f"Results pickle: {RESULTS_PKL}")
    print(f"Confusion matrices: {CONFUSION_DIR}")
    print(f"Log file: {LOG_FILE}")
    
    # Print summary table
    print("\n" + "="*80)
    print("RESULTS SUMMARY")
    print("="*80)
    print(f"Configuration: {CONFIG_LABEL}")
    print(f"\nOverall:")
    print(f"  Accuracy:    {overall_metrics['accuracy']:.4f}")
    print(f"  Macro F1:    {overall_metrics['macro_f1']:.4f}")
    print(f"  Weighted F1: {overall_metrics['weighted_f1']:.4f}")
    print(f"  MCC:         {overall_metrics['mcc']:.4f}")
    print(f"\nPer-Class F1 Scores:")
    print(f"  Class 0 (No Leak):     {per_class_metrics['class_0']['f1']:.4f}")
    print(f"  Class 1 (Genuine Leak): {per_class_metrics['class_1']['f1']:.4f}")
    print(f"  Class 2 (Placeholder): {per_class_metrics['class_2']['f1']:.4f}")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()