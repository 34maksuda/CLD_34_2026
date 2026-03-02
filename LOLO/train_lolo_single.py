# -*- coding: utf-8 -*-
"""
train_lolo_single.py - Leave-One-Language-Out Cross-Validation (FIXED VERSION)
Trains on 9 languages, tests on 1 held-out language
Usage: python train_lolo_single.py --test_language python
"""

import os
import sys
import time
import gc
import warnings
import argparse
import random
import pickle
import csv
from datetime import datetime
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from transformers import RobertaTokenizer, RobertaModel

from sklearn.model_selection import train_test_split
from sklearn.metrics import (precision_score, recall_score, f1_score, matthews_corrcoef,
                              confusion_matrix, classification_report, accuracy_score)

# ==================== CONFIGURATION ====================
SEED = 42
DATA_CSV_PATH   = '/umbc/rs/pi_leizhang/users/mstmakb1/CLD/CCLD_Final/Dataset/RC_CCLD_dataset(ICSME-2026).csv'
OUTPUT_BASE_DIR = '/umbc/rs/pi_leizhang/users/mstmakb1/CLD/CCLD_Final/ICSME_LOLO/F_Outputs'

# Model hyperparameters
CHAR_MAX_LENGTH     = 800
CODEBERT_MAX_LENGTH = 256
CHAR_EMBED_DIM      = 32
CHAR_NUM_FILTERS    = 32
FILTER_SIZES        = [3, 5, 7]
DROPOUT             = 0.2
BATCH_SIZE          = 32
LEARNING_RATE       = 3e-5
NUM_EPOCHS          = 15
NUM_CLASSES         = 3
CODEBERT_MODEL_NAME = "microsoft/codebert-base"

# ==================== SETUP ====================
warnings.filterwarnings("ignore", category=UserWarning, module='transformers.modeling_utils')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

if torch.cuda.is_available():
    torch.cuda.empty_cache()
    print(f"GPU: {torch.cuda.get_device_name(0)}")

def set_seed(seed):
    """Set all random seeds for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ==================== FOCAL LOSS ====================
class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma * ce_loss).mean()
        return focal_loss

# ==================== HELPER FUNCTIONS ====================
def compute_class_weights(labels, num_classes=3):
    """Compute SQRT class weights - consistent with main method"""
    class_counts = Counter(labels)
    total = len(labels)

    weights = torch.zeros(num_classes)
    for cls in range(num_classes):
        count = class_counts[cls]
        weights[cls] = np.sqrt(total / count)

    weights = weights / weights.sum() * num_classes

    print(f"\n✓ Class weights (SQRT method):")
    for cls in range(num_classes):
        print(f"    Class {cls}: {weights[cls]:.4f} (n={class_counts[cls]})")

    return weights

def print_data_summary(df, name="Dataset"):
    """Print dataset summary"""
    print(f"\n{'='*70}")
    print(f"{name} Summary")
    print(f"{'='*70}")
    print(f"Total samples: {len(df)}")
    print(f"\nLabel distribution:")
    for label, count in sorted(df['label'].value_counts().items()):
        print(f"  Class {label}: {count:>5} ({count/len(df)*100:>5.2f}%)")
    print(f"\nLanguage distribution:")
    for lang, count in sorted(df['language'].value_counts().items()):
        print(f"  {lang:>12}: {count:>5} ({count/len(df)*100:>5.2f}%)")
    print(f"{'='*70}\n")

def print_confusion_matrix_with_labels(cm, title="Confusion Matrix"):
    """
    Print confusion matrix with proper class labels.
    Consistent with main method - no backslash in f-string.
    """
    class_labels = ['0-No Leak', '1-Genuine Leak', '2-Placeholder/Weak Leak']

    print(f"\n{title}")
    print("=" * 80)

    # Header
    header_col   = "True / Pred"
    header_parts = [header_col.ljust(27)]
    for label in class_labels:
        header_parts.append(label.ljust(24))
    print("".join(header_parts))
    print("-" * 80)

    # Rows
    for i, true_label in enumerate(class_labels):
        row_parts = [true_label.ljust(27)]
        for j in range(len(class_labels)):
            row_parts.append(str(cm[i][j]).ljust(24))
        print("".join(row_parts))

    print("=" * 80 + "\n")

# ==================== TOKENIZERS ====================
class CharacterTokenizer:
    def __init__(self, max_length=800):
        self.max_length = max_length
        self.char_to_idx = {'<PAD>': 0, '<UNK>': 1}
        self.idx_to_char = {0: '<PAD>', 1: '<UNK>'}
        self.vocab_size = 2

    def fit(self, texts):
        unique_chars = set()
        for text in texts:
            if not isinstance(text, str):
                text = str(text)
            unique_chars.update(text)
        for char in sorted(unique_chars):
            if char not in self.char_to_idx:
                self.char_to_idx[char] = self.vocab_size
                self.idx_to_char[self.vocab_size] = char
                self.vocab_size += 1
        print(f"Character vocab size: {self.vocab_size}")

    def encode(self, text):
        if not isinstance(text, str):
            text = str(text)
        text = text[:self.max_length]
        indices = [self.char_to_idx.get(c, self.char_to_idx['<UNK>']) for c in text]
        if len(indices) < self.max_length:
            indices += [self.char_to_idx['<PAD>']] * (self.max_length - len(indices))
        return indices

class CodeBERTTokenizerWrapper:
    def __init__(self, model_name="microsoft/codebert-base", max_length=256):
        self.tokenizer = RobertaTokenizer.from_pretrained(model_name)
        self.max_length = max_length
        self.vocab_size = len(self.tokenizer)

    def encode(self, text):
        if not isinstance(text, str):
            text = str(text)
        encoded = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return encoded['input_ids'].squeeze(0), encoded['attention_mask'].squeeze(0)

# ==================== MODEL ====================
class CrossLanguageCredentialModel(nn.Module):
    def __init__(self, char_vocab_size, char_embed_dim, char_num_filters,
                 filter_sizes, output_dim, dropout,
                 codebert_model_name="microsoft/codebert-base"):
        super().__init__()

        self.char_embedding = nn.Embedding(char_vocab_size, char_embed_dim, padding_idx=0)

        self.char_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_channels=char_embed_dim, out_channels=char_num_filters,
                          kernel_size=fs, padding=fs//2),
                nn.ReLU(),
                nn.AdaptiveMaxPool1d(1)
            ) for fs in filter_sizes
        ])

        self.char_layernorm = nn.LayerNorm(char_num_filters * len(filter_sizes))

        self.codebert = RobertaModel.from_pretrained(codebert_model_name)
        for param in self.codebert.encoder.layer[:6].parameters():
            param.requires_grad = False
        codebert_output_dim = self.codebert.config.hidden_size

        combined_char_features_dim = char_num_filters * len(filter_sizes)
        self.char_projection = nn.Sequential(
            nn.Linear(combined_char_features_dim, codebert_output_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.codebert_projection = nn.Sequential(
            nn.Linear(codebert_output_dim, codebert_output_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        combined_projected_dim = (codebert_output_dim // 2) * 2
        self.language_adapter = nn.Sequential(
            nn.Linear(combined_projected_dim, combined_projected_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(combined_projected_dim // 2)
        )
        self.classifier = nn.Sequential(
            nn.Linear(combined_projected_dim // 2, combined_projected_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(combined_projected_dim // 4, output_dim)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, char_text, codebert_input_ids, codebert_attention_mask):
        char_embedded = self.char_embedding(char_text).permute(0, 2, 1)
        char_outputs  = [conv(char_embedded).squeeze(-1) for conv in self.char_convs]
        char_features = self.char_layernorm(torch.cat(char_outputs, dim=1))
        char_projected = self.char_projection(char_features)

        codebert_cls = self.codebert(
            input_ids=codebert_input_ids,
            attention_mask=codebert_attention_mask
        ).last_hidden_state[:, 0, :]
        codebert_projected = self.codebert_projection(codebert_cls)

        combined = torch.cat((char_projected, codebert_projected), dim=1)
        adapted  = self.language_adapter(self.dropout(combined))
        return self.classifier(adapted)

# ==================== DATASET ====================
class CredentialDataset(Dataset):
    def __init__(self, char_encoded_texts, codebert_input_ids, codebert_attention_masks,
                 labels, languages=None, code_snippets=None):
        self.char_encoded_texts      = char_encoded_texts
        self.codebert_input_ids      = codebert_input_ids
        self.codebert_attention_masks = codebert_attention_masks
        self.labels        = labels
        self.languages     = languages
        self.code_snippets = code_snippets

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {
            'char_text':               torch.tensor(self.char_encoded_texts[idx],      dtype=torch.long),
            'codebert_input_ids':      torch.tensor(self.codebert_input_ids[idx],      dtype=torch.long),
            'codebert_attention_mask': torch.tensor(self.codebert_attention_masks[idx], dtype=torch.long),
            'label':                   torch.tensor(int(self.labels[idx]),              dtype=torch.long),
        }
        if self.languages is not None:
            item['language'] = self.languages[idx]
        if self.code_snippets is not None:
            item['code_snippet'] = self.code_snippets[idx]
        return item

# ==================== TRAINING & EVALUATION ====================
def train_epoch(model, dataloader, optimizer, criterion, epoch):
    """Training function"""
    model.train()
    running_loss = 0.0
    all_preds    = []
    all_labels   = []

    pbar = tqdm(dataloader, desc=f"Train Epoch {epoch}", ncols=100)
    for batch in pbar:
        char_text    = batch['char_text'].to(device)
        codebert_ids = batch['codebert_input_ids'].to(device)
        codebert_mask = batch['codebert_attention_mask'].to(device)
        labels       = batch['label'].to(device)

        optimizer.zero_grad()
        outputs = model(char_text, codebert_ids, codebert_mask)
        loss    = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        running_loss += loss.item()
        preds = torch.argmax(outputs.detach(), dim=1).cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.detach().cpu().numpy().tolist())
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    avg_loss  = running_loss / len(dataloader)
    precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    recall    = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    f1        = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    mcc       = matthews_corrcoef(all_labels, all_preds) if len(set(all_labels)) > 1 else 0.0
    return avg_loss, precision, recall, f1, mcc

def evaluate(model, dataloader, criterion):
    """Evaluation function"""
    model.eval()
    running_loss = 0.0
    all_preds    = []
    all_labels   = []

    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Evaluating", ncols=100)
        for batch in pbar:
            char_text     = batch['char_text'].to(device)
            codebert_ids  = batch['codebert_input_ids'].to(device)
            codebert_mask = batch['codebert_attention_mask'].to(device)
            labels        = batch['label'].to(device)

            outputs = model(char_text, codebert_ids, codebert_mask)
            loss    = criterion(outputs, labels)
            running_loss += loss.item()

            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    avg_loss  = running_loss / len(dataloader) if len(dataloader) > 0 else 0.0
    precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    recall    = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    f1        = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    mcc       = matthews_corrcoef(all_labels, all_preds) if len(set(all_labels)) > 1 else 0.0
    return avg_loss, precision, recall, f1, mcc, all_preds, all_labels

def export_predictions_csv(model, dataloader, output_csv_path, test_language):
    """Export predictions to CSV for error analysis"""
    model.eval()
    results = []

    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Generating predictions", ncols=100)
        for batch in pbar:
            char_text     = batch['char_text'].to(device)
            codebert_ids  = batch['codebert_input_ids'].to(device)
            codebert_mask = batch['codebert_attention_mask'].to(device)
            labels        = batch['label'].cpu().numpy()
            languages     = batch['language']
            code_snippets = batch['code_snippet']

            logits = model(char_text, codebert_ids, codebert_mask)
            probs  = F.softmax(logits, dim=1).cpu().numpy()
            preds  = torch.argmax(logits, dim=1).cpu().numpy()

            for i in range(len(labels)):
                results.append({
                    'code_snippets':   code_snippets[i],
                    'label':           int(labels[i]),
                    'language':        languages[i],
                    'predicted_label': int(preds[i]),
                    'prob_no_leak':    float(probs[i][0]),
                    'prob_genuine_leak': float(probs[i][1]),
                    'prob_placeholder_weak_leak': float(probs[i][2]),
                    'correct':         bool(labels[i] == preds[i])
                })

    fieldnames = ['code_snippets', 'label', 'language', 'predicted_label',
                  'prob_no_leak', 'prob_genuine_leak', 'prob_placeholder_weak_leak', 'correct']

    with open(output_csv_path, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(results)

    correct_count = sum(1 for r in results if r['correct'])
    print(f"\n✓ Predictions exported to: {output_csv_path}")
    print(f"  Total samples:       {len(results)}")
    print(f"  Correct predictions: {correct_count} ({correct_count/len(results)*100:.2f}%)")
    return results

# ==================== MAIN ====================
def main():
    parser = argparse.ArgumentParser(description='LOLO Cross-Validation for Credential Detection')
    parser.add_argument('--test_language', type=str, required=True,
                        help='Language to hold out for testing (e.g., python)')
    args = parser.parse_args()

    test_language = args.test_language.lower().strip()

    print(f"\n{'='*80}")
    print(f"LEAVE-ONE-LANGUAGE-OUT CROSS-VALIDATION (FIXED VERSION)")
    print(f"{'='*80}")
    print(f"Test Language : {test_language.upper()}")
    print(f"Seed          : {SEED}")
    print(f"{'='*80}\n")

    set_seed(SEED)

    # Create output directory
    output_dir = os.path.join(OUTPUT_BASE_DIR, f'test_{test_language}')
    os.makedirs(output_dir, exist_ok=True)

    # Load data
    print(f"Loading data from: {DATA_CSV_PATH}")
    if not os.path.exists(DATA_CSV_PATH):
        raise FileNotFoundError(f"CSV file not found: {DATA_CSV_PATH}")

    df = pd.read_csv(DATA_CSV_PATH)

    # Validate required columns
    required_cols = ['code_snippets', 'label', 'language']
    for c in required_cols:
        if c not in df.columns:
            raise ValueError(f"Required column '{c}' not found in CSV")

    # Clean data
    df = df.dropna(subset=required_cols).copy()
    df['language'] = df['language'].astype(str).str.lower().str.strip()

    # FIXED: explicit int cast - consistent with main method
    df['label'] = df['label'].astype(int)

    # Language normalization
    language_mapping = {
        'js': 'javascript', 'ts': 'typescript', 'csharp': 'c#', 'c-sharp': 'c#', 'cs': 'c#',
        'cpp': 'c++', 'c++': 'c++', 'py': 'python', 'python': 'python',
        'go': 'go', 'golang': 'go', 'rb': 'ruby', 'ruby': 'ruby',
        'php': 'php', 'typescript': 'typescript', 'javascript': 'javascript', 'c': 'c',
        'java': 'java'
    }
    for old, new in language_mapping.items():
        df.loc[df['language'] == old, 'language'] = new

    df = df[~df['language'].isin(['', 'nan', 'none'])].copy()
    df = df.reset_index(drop=True)

    print(f"Total dataset: {len(df)} samples")
    print(f"Languages in dataset: {sorted(df['language'].unique())}")

    # Check if test language exists
    if test_language not in df['language'].values:
        raise ValueError(f"Test language '{test_language}' not found in dataset! "
                         f"Available: {sorted(df['language'].unique())}")

    # LOLO split: test = held-out language, train pool = all other 9 languages
    test_df        = df[df['language'] == test_language].copy().reset_index(drop=True)
    train_pool_df  = df[df['language'] != test_language].copy().reset_index(drop=True)

    print(f"\n{'='*70}")
    print(f"LOLO SPLIT: Hold-out language = {test_language.upper()}")
    print(f"{'='*70}")
    print(f"Test set  (held-out language) : {len(test_df)} samples")
    print(f"Train pool (9 languages)      : {len(train_pool_df)} samples")

    print_data_summary(test_df,       f"Test Set ({test_language.upper()})")
    print_data_summary(train_pool_df, "Training Pool (9 languages)")

    # Split training pool into train/val (90/10) - stratified by label + language
    print(f"\n{'='*70}")
    print(f"Splitting Training Pool: 90% Train / 10% Val")
    print(f"Stratification: Label + Language")
    print(f"{'='*70}")

    train_pool_df['stratify_col'] = (train_pool_df['language'].astype(str) + '_' +
                                     train_pool_df['label'].astype(str))

    train_df, val_df = train_test_split(
        train_pool_df,
        test_size=0.1,
        random_state=SEED,
        stratify=train_pool_df['stratify_col']
    )
    train_df = train_df.reset_index(drop=True)
    val_df   = val_df.reset_index(drop=True)

    print(f"\nTrain : {len(train_df)} samples ({len(train_df)/len(train_pool_df)*100:.1f}%)")
    print(f"Val   : {len(val_df)} samples ({len(val_df)/len(train_pool_df)*100:.1f}%)")

    print_data_summary(train_df, "Training Set")
    print_data_summary(val_df,   "Validation Set")

    # Validate all 3 classes present in training data
    train_labels_list = train_df['label'].astype(int).tolist()
    unique_train_labels = set(train_labels_list)
    required_labels     = {0, 1, 2}

    if unique_train_labels != required_labels:
        missing = required_labels - unique_train_labels
        raise ValueError(
            f"Training data missing required labels: {missing}. "
            f"All 3 classes (0, 1, 2) must be present. Found: {sorted(unique_train_labels)}"
        )
    print(f"\n✓ Training data validation: All 3 classes present")

    # Warning for val/test sets
    for split_df, split_name in [(val_df, 'Validation'), (test_df, f'Test ({test_language})')]:
        split_labels = set(split_df['label'].astype(int).tolist())
        if split_labels != required_labels:
            print(f"⚠ WARNING: {split_name} set missing some classes: {required_labels - split_labels}")
        else:
            print(f"✓ {split_name} set: All 3 classes present")

    # Compute class weights
    class_weights = compute_class_weights(train_labels_list).to(device)

    # Fit tokenizers on train + val ONLY (NOT test)
    print(f"\n{'='*70}")
    print("Fitting Tokenizers on Train only")
    print(f"{'='*70}")
    all_train_texts = train_df['code_snippets'].tolist()

    char_tokenizer = CharacterTokenizer(CHAR_MAX_LENGTH)
    char_tokenizer.fit(all_train_texts)

    char_tokenizer_path = os.path.join(output_dir, 'char_tokenizer.pkl')
    with open(char_tokenizer_path, 'wb') as f:
        pickle.dump(char_tokenizer, f)
    print(f"✓ Character tokenizer saved to: {char_tokenizer_path}")

    codebert_tokenizer = CodeBERTTokenizerWrapper(CODEBERT_MODEL_NAME, CODEBERT_MAX_LENGTH)
    print(f"✓ CodeBERT tokenizer loaded")

    # Encode datasets
    print(f"\n{'='*70}")
    print("Encoding Datasets")
    print(f"{'='*70}")

    def encode_dataset(df, desc):
        char_enc = np.array([char_tokenizer.encode(x)
                             for x in tqdm(df['code_snippets'], desc=f"Char {desc}", ncols=100)])
        cb_ids, cb_masks = [], []
        for txt in tqdm(df['code_snippets'], desc=f"CodeBERT {desc}", ncols=100):
            ids, masks = codebert_tokenizer.encode(txt)
            cb_ids.append(ids.numpy())
            cb_masks.append(masks.numpy())
        return (char_enc, np.array(cb_ids), np.array(cb_masks),
                np.array(df['label'].astype(int).tolist()),
                df['language'].tolist(),
                df['code_snippets'].tolist())

    train_char, train_cb_ids, train_cb_masks, train_labels_arr, train_langs, train_snippets = encode_dataset(train_df, "Train")
    val_char,   val_cb_ids,   val_cb_masks,   val_labels,       val_langs,   val_snippets   = encode_dataset(val_df,   "Val")
    test_char,  test_cb_ids,  test_cb_masks,  test_labels_arr,  test_langs,  test_snippets  = encode_dataset(test_df,  "Test")

    # FIXED: keyword arguments for all datasets - consistent with main method
    train_dataset = CredentialDataset(
        train_char, train_cb_ids, train_cb_masks, train_labels_arr,
        languages=train_langs
    )
    val_dataset = CredentialDataset(
        val_char, val_cb_ids, val_cb_masks, val_labels,
        languages=val_langs
    )
    test_dataset = CredentialDataset(
        test_char, test_cb_ids, test_cb_masks, test_labels_arr,
        languages=test_langs,
        code_snippets=test_snippets
    )

    # FIXED: seed-specific Generator for training DataLoader
    train_generator = torch.Generator()
    train_generator.manual_seed(SEED)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, generator=train_generator)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"\n✓ DataLoaders created")
    print(f"  Train batches : {len(train_loader)}")
    print(f"  Val batches   : {len(val_loader)}")
    print(f"  Test batches  : {len(test_loader)}")

    # Initialize model
    print(f"\n{'='*70}")
    print("Initializing Model")
    print(f"{'='*70}")

    model = CrossLanguageCredentialModel(
        char_vocab_size=char_tokenizer.vocab_size,
        char_embed_dim=CHAR_EMBED_DIM,
        char_num_filters=CHAR_NUM_FILTERS,
        filter_sizes=FILTER_SIZES,
        output_dim=NUM_CLASSES,
        dropout=DROPOUT,
        codebert_model_name=CODEBERT_MODEL_NAME
    ).to(device)

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters     : {total_params:,}")
    print(f"Trainable parameters : {trainable_params:,}")

    # Loss and optimizer
    criterion = FocalLoss(alpha=class_weights, gamma=2.0).to(device)
    print(f"✓ Using Focal Loss (gamma=2.0) with SQRT class weights")

    codebert_params = list(model.codebert.parameters())
    other_params    = [p for p in model.parameters()
                       if not any(p is cp for cp in codebert_params)]
    optimizer = optim.AdamW([
        {'params': other_params,    'lr': LEARNING_RATE},
        {'params': codebert_params, 'lr': LEARNING_RATE * 0.2}
    ], weight_decay=0.01)
    print(f"✓ AdamW (LR={LEARNING_RATE:.0e}, CodeBERT LR={LEARNING_RATE*0.2:.0e})")

    scheduler = optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1.0, end_factor=0.1, total_iters=NUM_EPOCHS
    )

    # Training loop
    print(f"\n{'='*70}")
    print(f"Training: Hold-out language = {test_language.upper()}")
    print(f"{'='*70}")

    best_val_mcc     = -1.0
    best_model_state = None
    patience         = 5
    patience_counter = 0
    training_start   = time.time()

    for epoch in range(NUM_EPOCHS):
        print(f"\n{'='*60}\nEpoch {epoch+1}/{NUM_EPOCHS}\n{'='*60}")

        train_loss, train_prec, train_rec, train_f1, train_mcc = train_epoch(
            model, train_loader, optimizer, criterion, epoch+1
        )
        print(f"Train - Loss: {train_loss:.4f}, P: {train_prec:.4f}, R: {train_rec:.4f}, "
              f"F1: {train_f1:.4f}, MCC: {train_mcc:.4f}")

        val_loss, val_prec, val_rec, val_f1, val_mcc, _, _ = evaluate(
            model, val_loader, criterion
        )
        print(f"Val   - Loss: {val_loss:.4f}, P: {val_prec:.4f}, R: {val_rec:.4f}, "
              f"F1: {val_f1:.4f}, MCC: {val_mcc:.4f}")

        scheduler.step()

        if val_mcc > best_val_mcc:
            best_val_mcc     = val_mcc
            patience_counter = 0
            best_model_state = {
                'epoch':            epoch,
                'model_state_dict': model.state_dict(),
                'val_mcc':          val_mcc,
                'val_f1':           val_f1
            }
            print(f"✓ New best model (Val MCC={best_val_mcc:.4f})")
        else:
            patience_counter += 1
            print(f"No improvement. Patience: {patience_counter}/{patience}")

        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    training_time = time.time() - training_start
    h = int(training_time // 3600)
    m = int((training_time % 3600) // 60)
    s = int(training_time % 60)
    print(f"\n{'='*70}")
    print(f"Training Complete: {h:02d}:{m:02d}:{s:02d}")
    print(f"{'='*70}")

    # Load best model
    if best_model_state:
        model.load_state_dict(best_model_state['model_state_dict'])
        print(f"✓ Loaded best model from epoch {best_model_state['epoch']+1}")

    # Final evaluation on held-out test language
    print(f"\n{'='*70}")
    print(f"FINAL EVALUATION: {test_language.upper()} (Held-out)")
    print(f"{'='*70}")

    test_loss, test_prec, test_rec, test_f1, test_mcc, test_preds, test_true = evaluate(
        model, test_loader, criterion
    )
    test_acc = accuracy_score(test_true, test_preds)

    print(f"\nTest Results ({test_language.upper()}):")
    print(f"  Precision : {test_prec:.4f}")
    print(f"  Recall    : {test_rec:.4f}")
    print(f"  F1-Score  : {test_f1:.4f}")
    print(f"  MCC       : {test_mcc:.4f}")
    print(f"  Accuracy  : {test_acc:.4f}")

    # FIXED: correct class names - consistent with main method
    print(f"\nPer-class metrics:")
    print(classification_report(
        test_true, test_preds,
        target_names=['0-No Leak', '1-Genuine Leak', '2-Placeholder/Weak Leak']
    ))

    # FIXED: labeled confusion matrix - consistent with main method
    cm = confusion_matrix(test_true, test_preds, labels=[0, 1, 2])
    print_confusion_matrix_with_labels(
        cm, f"Confusion Matrix - {test_language.upper()} (Held-out)"
    )

    # Export predictions CSV
    predictions_csv = os.path.join(output_dir, f'predictions_{test_language}_seed{SEED}.csv')
    export_predictions_csv(model, test_loader, predictions_csv, test_language)

    # Save results
    results = {
        'test_language':        test_language,
        'seed':                 SEED,
        'training_languages':   sorted([lang for lang in df['language'].unique()
                                        if lang != test_language]),
        'num_train_samples':    len(train_df),
        'num_val_samples':      len(val_df),
        'num_test_samples':     len(test_df),
        'best_epoch':           best_model_state['epoch'] if best_model_state else None,
        'best_val_mcc':         best_val_mcc,
        'test_metrics': {
            'precision': test_prec,
            'recall':    test_rec,
            'f1_score':  test_f1,
            'mcc':       test_mcc,
            'accuracy':  test_acc
        },
        'confusion_matrix':          cm.tolist(),
        'training_time_seconds':     int(training_time),
        'split_method':              'LOLO_90_10_train_val'
    }

    results_path = os.path.join(output_dir, f'results_{test_language}.pkl')
    with open(results_path, 'wb') as f:
        pickle.dump(results, f)
    print(f"\n✓ Results saved to: {results_path}")

    model_path = os.path.join(output_dir, f'model_{test_language}.pth')
    torch.save({
        'test_language':    test_language,
        'seed':             SEED,
        'model_state_dict': model.state_dict(),
        'results':          results
    }, model_path)
    print(f"✓ Model saved to: {model_path}")

    print(f"\n{'='*80}")
    print(f"LOLO COMPLETE: {test_language.upper()}")
    print(f"{'='*80}\n")

    return results

if __name__ == "__main__":
    main()