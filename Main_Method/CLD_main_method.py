import os
import sys
import time
import gc
import warnings
import random
import pickle
import csv
from datetime import datetime
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from transformers import RobertaTokenizer, RobertaModel

from sklearn.metrics import (precision_score, recall_score, f1_score, matthews_corrcoef, 
                              confusion_matrix, classification_report, accuracy_score,
                              precision_recall_fscore_support)

# ==================== LOGGING SETUP ====================
class Logger:
    """Custom logger that writes to both console and file"""
    def __init__(self, log_file):
        self.terminal = sys.stdout
        self.log = open(log_file, 'w', encoding='utf-8')
        
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()
        
    def flush(self):
        self.terminal.flush()
        self.log.flush()

LOG_FILE = None
logger = None

print(f"{'='*80}")
print(f"FIXED Cross-Language Training Session Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"{'='*80}\n")

# ==================== BASIC SETUP ====================
warnings.filterwarnings("ignore", category=UserWarning, module='transformers.modeling_utils')

SEEDS = [42, 123, 456, 789]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

if torch.cuda.is_available():
    torch.cuda.empty_cache()
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

def set_seed(seed):
    """Set all random seeds for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_memory_info():
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        print(f"GPU Memory - Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")

# ==================== FIX #2: FOCAL LOSS ====================
class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance - focuses on hard examples"""
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha  # class weights
        self.gamma = gamma  # focusing parameter
        
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)  # probability of correct class
        focal_loss = ((1 - pt) ** self.gamma * ce_loss).mean()
        return focal_loss

# ==================== HELPER FUNCTIONS ====================
def check_dataframe(df, name="DataFrame"):
    print(f"\n--- {name} Check ---")
    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    for col in df.columns:
        print(f"  {col}: {df[col].dtype}")
        nan_count = df[col].isna().sum()
        if nan_count > 0:
            print(f"    • {nan_count} NaN values ({(nan_count/len(df))*100:.2f}%)")

def sanity_check_data(df, name="Dataset"):
    """Comprehensive data validation"""
    print(f"\n{'='*60}")
    print(f"SANITY CHECK: {name}")
    print(f"{'='*60}")
    
    print(f"✓ Total samples: {len(df)}")
    print(f"✓ NaN in code_snippets: {df['code_snippets'].isna().sum()}")
    print(f"✓ NaN in labels: {df['label'].isna().sum()}")
    print(f"✓ NaN in language: {df['language'].isna().sum()}")
    
    print(f"\n✓ Label distribution:")
    for label, count in sorted(df['label'].value_counts().items()):
        print(f"    Class {label}: {count} ({count/len(df)*100:.2f}%)")
    
    print(f"\n✓ Language distribution:")
    for lang, count in sorted(df['language'].value_counts().items()):
        print(f"    {lang}: {count} ({count/len(df)*100:.2f}%)")
    
    print(f"\n✓ Per-language class distribution:")
    for lang in sorted(df['language'].unique()):
        lang_df = df[df['language'] == lang]
        print(f"  {lang} (n={len(lang_df)}):")
        for label in sorted(lang_df['label'].unique()):
            count = len(lang_df[lang_df['label'] == label])
            print(f"    Class {label}: {count} ({count/len(lang_df)*100:.1f}%)")
    
    invalid_labels = df[~df['label'].isin([0, 1, 2])]
    if len(invalid_labels) > 0:
        print(f"\n⚠ WARNING: {len(invalid_labels)} invalid labels found!")
        print(invalid_labels['label'].value_counts())
    else:
        print(f"\n✓ All labels are valid (0, 1, 2)")
    
    empty_snippets = df[df['code_snippets'].str.strip().str.len() == 0]
    if len(empty_snippets) > 0:
        print(f"\n⚠ WARNING: {len(empty_snippets)} empty code snippets found!")
    else:
        print(f"✓ No empty code snippets")
    
    print(f"{'='*60}\n")

def print_confusion_matrix_with_labels(cm, title="Confusion Matrix"):
    """Print confusion matrix with labels in a formatted way"""
    labels = ['0-No Leak', '1-Genuine Leak', '2-Placeholder/Weak Leak']
    
    print(f"\n{title}")
    print("=" * 80)
    
    # Header
    header_parts = ["True / Pred".ljust(25)]
    for label in labels:
        header_parts.append(label.ljust(22))
    print("".join(header_parts))
    print("-" * 80)
    
    # Rows
    for i, true_label in enumerate(labels):
        row_parts = [true_label.ljust(25)]
        for j in range(len(labels)):
            row_parts.append(str(cm[i][j]).ljust(22))
        print("".join(row_parts))
    
    print("=" * 80 + "\n")

# ==================== FIX #1: SQRT CLASS WEIGHTS ====================
def compute_class_weights(labels):
    """Compute SQRT class weights for better imbalance handling"""
    class_counts = Counter(labels)
    total = len(labels)
    num_classes = len(class_counts)
    
    # SQRT weighting - less extreme than linear inverse
    weights = torch.zeros(num_classes)
    for cls, count in class_counts.items():
        weights[cls] = np.sqrt(total / count)
    
    # Normalize to sum to num_classes
    weights = weights / weights.sum() * num_classes
    
    print(f"\n✓ Class weights computed (SQRT method):")
    for cls in sorted(class_counts.keys()):
        print(f"    Class {cls}: {weights[cls]:.4f} (n={class_counts[cls]})")
    
    return weights

# ==================== NEW: PER-CLASS MCC CALCULATION ====================
def calculate_per_class_mcc_from_cm(cm):
    """
    Calculate per-class MCC from confusion matrix using One-vs-Rest approach
    
    Args:
        cm: Confusion matrix (numpy array or list), shape (n_classes, n_classes)
    
    Returns:
        dict: {class_id: mcc_value}
    """
    cm = np.array(cm)
    num_classes = cm.shape[0]
    per_class_mcc = {}
    
    for i in range(num_classes):
        # One-vs-Rest binary classification for class i
        TP = cm[i, i]  # True Positives
        FP = cm[:, i].sum() - cm[i, i]  # False Positives (column sum - diagonal)
        FN = cm[i, :].sum() - cm[i, i]  # False Negatives (row sum - diagonal)
        TN = cm.sum() - TP - FP - FN     # True Negatives (everything else)
        
        # MCC formula: (TP*TN - FP*FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))
        numerator = (TP * TN) - (FP * FN)
        denominator = np.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
        
        if denominator == 0:
            mcc = 0.0  # Handle edge case where denominator is zero
        else:
            mcc = numerator / denominator
        
        per_class_mcc[i] = mcc
    
    return per_class_mcc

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

    def fit(self, texts):
        print(f"CodeBERT tokenizer vocab size: {self.vocab_size}")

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
class CrossLanguageCredentialModel1(nn.Module):
    def __init__(self, char_vocab_size, char_embed_dim, char_num_filters,
                 filter_sizes, output_dim, dropout, codebert_model_name="microsoft/codebert-base"):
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
        # Freeze early layers but keep them in training mode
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
        char_embedded = self.char_embedding(char_text)
        char_embedded = char_embedded.permute(0, 2, 1)

        char_outputs = []
        for conv in self.char_convs:
            conv_out = conv(char_embedded)
            conv_out = conv_out.squeeze(-1)
            char_outputs.append(conv_out)

        char_features = torch.cat(char_outputs, dim=1)
        char_features = self.char_layernorm(char_features)
        char_projected = self.char_projection(char_features)

        codebert_outputs = self.codebert(input_ids=codebert_input_ids, attention_mask=codebert_attention_mask)
        codebert_cls = codebert_outputs.last_hidden_state[:, 0, :]
        codebert_projected = self.codebert_projection(codebert_cls)

        combined = torch.cat((char_projected, codebert_projected), dim=1)
        adapted = self.language_adapter(self.dropout(combined))
        logits = self.classifier(adapted)
        return logits

# ==================== DATASET ====================
class CrossLanguageCredentialDataset(Dataset):
    def __init__(self, char_encoded_texts, codebert_input_ids, codebert_attention_masks, labels, languages=None, code_snippets=None):
        self.char_encoded_texts = char_encoded_texts
        self.codebert_input_ids = codebert_input_ids
        self.codebert_attention_masks = codebert_attention_masks
        self.labels = labels
        self.languages = languages
        self.code_snippets = code_snippets

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {
            'char_text': torch.tensor(self.char_encoded_texts[idx], dtype=torch.long),
            'codebert_input_ids': torch.tensor(self.codebert_input_ids[idx], dtype=torch.long),
            'codebert_attention_mask': torch.tensor(self.codebert_attention_masks[idx], dtype=torch.long),
            'label': torch.tensor(int(self.labels[idx]), dtype=torch.long),
            'index': idx
        }
        if self.languages:
            item['language'] = self.languages[idx]
        if self.code_snippets:
            item['code_snippet'] = self.code_snippets[idx]
        return item

# ==================== TRAINING & EVALUATION ====================
def train_cross_language(model, dataloader, optimizer, criterion, epoch):
    """Training function - FIXED: proper train mode"""
    model.train()
    
    running_loss = 0.0
    all_preds = []
    all_labels = []

    pbar = tqdm(dataloader, desc=f"Train Epoch {epoch}", position=0, leave=True, ncols=100)
    for batch in pbar:
        char_text = batch['char_text'].to(device)
        codebert_ids = batch['codebert_input_ids'].to(device)
        codebert_mask = batch['codebert_attention_mask'].to(device)
        labels = batch['label'].to(device)

        optimizer.zero_grad()
        outputs = model(char_text, codebert_ids, codebert_mask)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        running_loss += loss.item()
        preds = torch.argmax(outputs.detach(), dim=1).cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.detach().cpu().numpy().tolist())
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    mcc = matthews_corrcoef(all_labels, all_preds) if len(set(all_labels)) > 1 else 0.0

    avg_loss = running_loss / len(dataloader)
    return avg_loss, precision, recall, f1, mcc

def evaluate_cross_language(model, dataloader, criterion):
    """Overall evaluation across all languages"""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_langs = []

    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Evaluating", position=0, leave=True, ncols=100)
        for batch in pbar:
            char_text = batch['char_text'].to(device)
            codebert_ids = batch['codebert_input_ids'].to(device)
            codebert_mask = batch['codebert_attention_mask'].to(device)
            labels = batch['label'].to(device)

            outputs = model(char_text, codebert_ids, codebert_mask)
            loss = criterion(outputs, labels)
            running_loss += loss.item()

            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.detach().cpu().numpy().tolist())
            if 'language' in batch:
                all_langs.extend(batch['language'])
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    avg_loss = running_loss / len(dataloader) if len(dataloader) > 0 else 0.0
    precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    mcc = matthews_corrcoef(all_labels, all_preds) if len(set(all_labels)) > 1 else 0.0

    return avg_loss, precision, recall, f1, mcc, all_preds, all_labels, all_langs

def evaluate_per_class_metrics(model, dataloader, criterion):
    """
    MODIFIED: Evaluate per-class precision, recall, F1, AND MCC
    Returns metrics for each class separately including MCC
    """
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in dataloader:
            char_text = batch['char_text'].to(device)
            codebert_ids = batch['codebert_input_ids'].to(device)
            codebert_mask = batch['codebert_attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(char_text, codebert_ids, codebert_mask)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
    
    # Compute per-class P/R/F1
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, labels=[0, 1, 2], zero_division=0
    )
    
    # Compute confusion matrix and per-class MCC
    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1, 2])
    per_class_mcc = calculate_per_class_mcc_from_cm(cm)
    
    # Combine all metrics
    per_class_metrics = {
        0: {'precision': precision[0], 'recall': recall[0], 'f1': f1[0], 'support': support[0], 'mcc': per_class_mcc[0]},
        1: {'precision': precision[1], 'recall': recall[1], 'f1': f1[1], 'support': support[1], 'mcc': per_class_mcc[1]},
        2: {'precision': precision[2], 'recall': recall[2], 'f1': f1[2], 'support': support[2], 'mcc': per_class_mcc[2]}
    }
    
    return per_class_metrics

def evaluate_and_export_predictions(model, dataloader, criterion, output_csv_path, seed):
    """Export predictions to CSV with probabilities"""
    model.eval()
    results = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Generating predictions", position=0, leave=True, ncols=100)
        for batch in pbar:
            char_text = batch['char_text'].to(device)
            codebert_ids = batch['codebert_input_ids'].to(device)
            codebert_mask = batch['codebert_attention_mask'].to(device)
            labels = batch['label'].cpu().numpy()
            languages = batch['language']
            code_snippets = batch['code_snippet']
            
            logits = model(char_text, codebert_ids, codebert_mask)
            probs = F.softmax(logits, dim=1).cpu().numpy()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            
            for i in range(len(labels)):
                result = {
                    'code_snippet': code_snippets[i],
                    'language': languages[i],
                    'true_label': int(labels[i]),
                    'predicted_label': int(preds[i]),
                    'prob_no_leak': float(probs[i][0]),
                    'prob_genuine_leak': float(probs[i][1]),
                    'prob_placeholder_weak_leak': float(probs[i][2]),
                    'correct': bool(labels[i] == preds[i])
                }
                results.append(result)
    
    fieldnames = ['code_snippet', 'language', 'true_label', 'predicted_label', 
                  'prob_no_leak', 'prob_genuine_leak', 'prob_placeholder_weak_leak', 'correct']
    
    with open(output_csv_path, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(results)
    
    print(f"✓ Predictions exported to: {output_csv_path}")
    print(f"  Total samples: {len(results)}")
    print(f"  Correct: {sum(1 for r in results if r['correct'])} ({sum(1 for r in results if r['correct'])/len(results)*100:.2f}%)")
    
    return results

def save_confusion_matrix_png(cm, language, output_path, seed):
    """Save confusion matrix as PNG"""
    plt.figure(figsize=(10, 8))
    labels = ['0-No Leak', '1-Genuine Leak', '2-Placeholder/Weak Leak']
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels,
                cbar_kws={'label': 'Count'}, linewidths=0.5, linecolor='gray')
    
    plt.title(f'Confusion Matrix - {language.upper()} (Seed {seed})', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
    plt.tight_layout()
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Confusion matrix PNG for {language} saved")

def evaluate_per_language_with_cm(model, dataloader, criterion, output_dir, seed):
    """Evaluate per language AND save confusion matrices"""
    model.eval()
    lang_results = defaultdict(lambda: {'preds': [], 'labels': []})
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Per-language eval", position=0, leave=True, ncols=100)
        for batch in pbar:
            char_text = batch['char_text'].to(device)
            codebert_ids = batch['codebert_input_ids'].to(device)
            codebert_mask = batch['codebert_attention_mask'].to(device)
            labels = batch['label'].to(device)
            languages = batch['language']
            
            outputs = model(char_text, codebert_ids, codebert_mask)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            labels_np = labels.cpu().numpy()
            
            for i, lang in enumerate(languages):
                lang_results[lang]['preds'].append(preds[i])
                lang_results[lang]['labels'].append(labels_np[i])
    
    language_metrics = {}
    all_mccs = []
    all_f1s = []
    
    cm_dir = os.path.join(output_dir, f'confusion_matrices_seed{seed}')
    os.makedirs(cm_dir, exist_ok=True)
    
    for lang in sorted(lang_results.keys()):
        preds = lang_results[lang]['preds']
        labels = lang_results[lang]['labels']
        
        mcc = matthews_corrcoef(labels, preds)
        f1 = f1_score(labels, preds, average='macro', zero_division=0)
        cm = confusion_matrix(labels, preds, labels=[0, 1, 2])
        
        language_metrics[lang] = {
            'mcc': mcc,
            'f1': f1,
            'precision': precision_score(labels, preds, average='macro', zero_division=0),
            'recall': recall_score(labels, preds, average='macro', zero_division=0),
            'accuracy': accuracy_score(labels, preds),
            'num_samples': len(labels),
            'confusion_matrix': cm.tolist(),
            'class_distribution': {
                'class_0': labels.count(0),
                'class_1': labels.count(1),
                'class_2': labels.count(2)
            }
        }
        
        all_mccs.append(mcc)
        all_f1s.append(f1)
        
        cm_png_path = os.path.join(cm_dir, f'{lang}_confusion_matrix.png')
        save_confusion_matrix_png(cm, lang, cm_png_path, seed)
    
    stats = {
        'mean_mcc': np.mean(all_mccs),
        'std_mcc': np.std(all_mccs),
        'min_mcc': np.min(all_mccs),
        'max_mcc': np.max(all_mccs),
        'mean_f1': np.mean(all_f1s),
        'std_f1': np.std(all_f1s),
        'num_languages_above_60_mcc': sum(1 for mcc in all_mccs if mcc > 0.60),
        'num_languages_above_70_mcc': sum(1 for mcc in all_mccs if mcc > 0.70)
    }
    
    return language_metrics, stats

def print_per_language_results(language_metrics, stats):
    """Pretty print per-language results"""
    print(f"\n{'='*80}")
    print(f"PER-LANGUAGE EVALUATION RESULTS (RQ1)")
    print(f"{'='*80}\n")
    
    print(f"{'Language':<12} | {'Samples':<8} | {'MCC':<6} | {'F1':<6} | {'Precision':<9} | {'Recall':<6} | {'Accuracy':<8}")
    print(f"{'-'*12}-|-{'-'*8}-|-{'-'*6}-|-{'-'*6}-|-{'-'*9}-|-{'-'*6}-|-{'-'*8}")
    
    for lang in sorted(language_metrics.keys()):
        metrics = language_metrics[lang]
        print(f"{lang:<12} | {metrics['num_samples']:<8} | {metrics['mcc']:.4f} | "
              f"{metrics['f1']:.4f} | {metrics['precision']:.4f}   | "
              f"{metrics['recall']:.4f} | {metrics['accuracy']:.4f}")
    
    print(f"{'-'*12}-|-{'-'*8}-|-{'-'*6}-|-{'-'*6}-|-{'-'*9}-|-{'-'*6}-|-{'-'*8}")
    print(f"{'AVERAGE':<12} | {'':<8} | {stats['mean_mcc']:.4f} | "
          f"{stats['mean_f1']:.4f} | {'':<9} | {'':<6} | {'':<8}")
    
    print(f"\n{'='*80}\n")

def print_per_class_table(all_seed_per_class_metrics):
    """
    MODIFIED: Print beautiful per-class metrics table across all seeds INCLUDING MCC
    """
    print(f"\n{'='*120}")
    print(f"PER-CLASS PERFORMANCE WITH MCC ACROSS ALL SEEDS (FIXED MODEL)")
    print(f"{'='*120}\n")
    
    class_names = {
        0: 'Class 0 - No Leak',
        1: 'Class 1 - Genuine Leak',
        2: 'Class 2 - Placeholder/Weak Leak'
    }
    
    metrics_names = ['Precision', 'Recall', 'F1', 'MCC']
    
    # Header
    print(f"| {'Class':<29} | {'Metric':<9} | {'Seed 42':<7} | {'Seed 123':<8} | {'Seed 456':<8} | {'Seed 789':<8} | {'Mean ± Std':<13} | {'Stability':<9} |")
    print(f"|{'-'*31}|{'-'*11}|{'-'*9}|{'-'*10}|{'-'*10}|{'-'*10}|{'-'*15}|{'-'*11}|")
    
    for cls in [0, 1, 2]:
        for metric_idx, metric in enumerate(metrics_names):
            metric_key = metric.lower()
            
            # Collect values across seeds
            values = []
            for seed in SEEDS:
                val = all_seed_per_class_metrics[seed][cls][metric_key]
                values.append(val)
            
            mean_val = np.mean(values)
            std_val = np.std(values)
            
            # Determine stability
            if std_val < 0.02:
                stability = "Stable"
            elif std_val < 0.05:
                stability = "Moderate"
            else:
                stability = "Unstable"
            
            # Format row
            if metric_idx == 0:
                class_label = class_names[cls]
            else:
                class_label = ""
            
            print(f"| {class_label:<29} | {metric:<9} | {values[0]:.2f}    | {values[1]:.2f}     | {values[2]:.2f}     | {values[3]:.2f}     | {mean_val:.2f} ± {std_val:.3f}  | {stability:<9} |")
    
    print(f"|{'-'*31}|{'-'*11}|{'-'*9}|{'-'*10}|{'-'*10}|{'-'*10}|{'-'*15}|{'-'*11}|")
    print(f"\n{'='*120}\n")

# ==================== MAIN ====================
def main():
    global LOG_FILE, logger
    
    try:
        # Configuration
        TRAIN_CSV_PATH = 'data/splits/train.csv'
        VAL_CSV_PATH   = 'data/splits/val.csv'
        TEST_CSV_PATH  = 'data/splits/test.csv'
        OUTPUT_DIR     = 'outputs/'
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        LOG_FILE = os.path.join(OUTPUT_DIR, f"training_FIXED_SPLITS_{timestamp}.log")
        
        try:
            logger = Logger(LOG_FILE)
            sys.stdout = logger
            sys.stderr = sys.stdout
            print(f"{'='*80}")
            print(f"FIXED SPLITS Cross-Language Training Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"Log file: {LOG_FILE}")
            print(f"{'='*80}\n")
        except Exception as e:
            print(f"Warning: Could not setup logger: {e}")
        
        # Model configuration
        CHAR_MAX_LENGTH = 800
        CODEBERT_MAX_LENGTH = 256
        CHAR_EMBED_DIM = 32
        CHAR_NUM_FILTERS = 32
        FILTER_SIZES = [3, 5, 7]
        DROPOUT = 0.2
        BATCH_SIZE = 32
        LEARNING_RATE = 3e-5
        NUM_EPOCHS = 15
        NUM_CLASSES = 3
        CODEBERT_MODEL_NAME = "microsoft/codebert-base"

        print("=" * 80)
        print("FIXED CROSS-LANGUAGE CREDENTIAL DETECTION - FIXED SPLITS VERSION")
        print("=" * 80)
        print("\nKEY CHANGES:")
        print("  ✓ Using PRE-GENERATED train/val/test splits")
        print("  ✓ Splits are FIXED across all seeds")
        print("  ✓ Seeds only control model initialization and training randomness")
        print("  ✓ Fixed dataset argument mismatch bug")
        print("  ✓ Confusion matrix with proper labels")
        print("\nFIXES APPLIED:")
        print("  ✓ Fix #1: SQRT class weights (instead of linear inverse)")
        print("  ✓ Fix #2: Focal Loss with gamma=2.0 (focuses on hard examples)")
        print("  ✓ Fix #3: CodeBERT LR = 0.2 * base_lr (instead of 0.1)")
        print("  ✓ Bonus: Dropout reduced to 0.2 (from 0.3)")
        print("  ✓ NEW: Per-class MCC added to metrics table\n")
        
        # Load FIXED splits
        print(f"\n{'='*80}")
        print(f"LOADING PRE-GENERATED FIXED SPLITS")
        print(f"{'='*80}\n")
        
        # Verify files exist
        for path, name in [(TRAIN_CSV_PATH, 'train'), (VAL_CSV_PATH, 'val'), (TEST_CSV_PATH, 'test')]:
            if not os.path.exists(path):
                raise FileNotFoundError(f"{name}.csv file not found: {path}")
        
        # Load all three splits
        train_df_full = pd.read_csv(TRAIN_CSV_PATH)
        val_df_full = pd.read_csv(VAL_CSV_PATH)
        test_df_full = pd.read_csv(TEST_CSV_PATH)
        
        print(f"✓ Loaded train.csv: {len(train_df_full)} samples")
        print(f"✓ Loaded val.csv: {len(val_df_full)} samples")
        print(f"✓ Loaded test.csv: {len(test_df_full)} samples")
        print(f"✓ Total samples: {len(train_df_full) + len(val_df_full) + len(test_df_full)}")
        
        # Validate required columns
        required_cols = ['code_snippets', 'label', 'language']
        for df, name in [(train_df_full, 'train'), (val_df_full, 'val'), (test_df_full, 'test')]:
            for col in required_cols:
                if col not in df.columns:
                    raise ValueError(f"Required column '{col}' not found in {name}.csv")
        
        # Clean and normalize data (consistent across all splits)
        def clean_dataframe(df):
            df_clean = df.dropna(subset=required_cols).copy()
            df_clean['language'] = df_clean['language'].astype(str).str.lower().str.strip()
            
            # Explicitly cast label to int
            df_clean['label'] = df_clean['label'].astype(int)
            
            # Language normalization
            language_mapping = {
                'js': 'javascript', 'ts': 'typescript', 'csharp': 'c#', 'c-sharp': 'c#', 'cs': 'c#',
                'cpp': 'c++', 'c++': 'c++', 'py': 'python', 'python': 'python',
                'go': 'go', 'golang': 'go', 'rb': 'ruby', 'ruby': 'ruby',
                'php': 'php', 'typescript': 'typescript', 'javascript': 'javascript', 'c': 'c',
                'java': 'java'
            }
            for old, new in language_mapping.items():
                df_clean.loc[df_clean['language'] == old, 'language'] = new
            
            df_clean = df_clean[~df_clean['language'].isin(['', 'nan', 'none'])].copy()
            return df_clean.reset_index(drop=True)
        
        train_df_full = clean_dataframe(train_df_full)
        val_df_full = clean_dataframe(val_df_full)
        test_df_full = clean_dataframe(test_df_full)
        
        # Sanity checks on FIXED splits
        sanity_check_data(train_df_full, "FIXED Training Set")
        sanity_check_data(val_df_full, "FIXED Validation Set")
        sanity_check_data(test_df_full, "FIXED Test Set")
        
        # Fit tokenizers ONCE using train + val (NOT test)
        print(f"\n{'='*80}")
        print(f"FITTING TOKENIZERS (ONCE) - Using train")
        print(f"{'='*80}\n")
        
        all_texts = train_df_full['code_snippets'].tolist()
        
        char_tokenizer = CharacterTokenizer(CHAR_MAX_LENGTH)
        char_tokenizer.fit(all_texts)
        
        tokenizer_path = os.path.join(OUTPUT_DIR, 'char_tokenizer_fixed_splits.pkl')
        with open(tokenizer_path, 'wb') as f:
            pickle.dump(char_tokenizer, f)
        print(f"✓ Character tokenizer saved to: {tokenizer_path}")
        
        codebert_tokenizer = CodeBERTTokenizerWrapper(CODEBERT_MODEL_NAME, CODEBERT_MAX_LENGTH)
        codebert_tokenizer.fit(all_texts)
        
        # Store results
        all_seed_results = {}
        all_seed_per_class_metrics = {}
        
        # Run with 4 seeds - data is FIXED, only model/training randomness varies
        for seed_idx, seed in enumerate(SEEDS):
            print(f"\n{'='*80}")
            print(f"RUNNING WITH SEED {seed} ({seed_idx + 1}/{len(SEEDS)})")
            print(f"DATA SPLITS ARE FIXED - ONLY MODEL INITIALIZATION VARIES")
            print(f"{'='*80}\n")
            
            # Set seed for reproducibility
            set_seed(seed)
            seed_start_time = time.time()
            
            # Use FIXED dataframes (no splitting!)
            train_df = train_df_full.copy()
            val_df = val_df_full.copy()
            test_df = test_df_full.copy()
            
            print(f"Using FIXED splits (no re-splitting):")
            print(f"  Train:      {len(train_df)} ({len(train_df)/(len(train_df)+len(val_df)+len(test_df))*100:.1f}%)")
            print(f"  Validation: {len(val_df)} ({len(val_df)/(len(train_df)+len(val_df)+len(test_df))*100:.1f}%)")
            print(f"  Test:       {len(test_df)} ({len(test_df)/(len(train_df)+len(val_df)+len(test_df))*100:.1f}%)")
            
            # Compute SQRT class weights
            train_labels = train_df['label'].astype(int).tolist()
            class_weights = compute_class_weights(train_labels).to(device)

            # Encode data
            print(f"\n{'='*80}")
            print(f"ENCODING DATA (Seed {seed})")
            print(f"{'='*80}\n")
            
            def encode_dataset(df, desc):
                char_enc = np.array([char_tokenizer.encode(x) for x in tqdm(df['code_snippets'], desc=f"Char {desc}", ncols=100)])
                cb_ids, cb_masks = [], []
                for txt in tqdm(df['code_snippets'], desc=f"CodeBERT {desc}", ncols=100):
                    ids, masks = codebert_tokenizer.encode(txt)
                    cb_ids.append(ids.numpy())
                    cb_masks.append(masks.numpy())
                return char_enc, np.array(cb_ids), np.array(cb_masks), np.array(df['label'].astype(int).tolist()), df['language'].tolist()

            train_char, train_cb_ids, train_cb_masks, train_labels_arr, train_langs = encode_dataset(train_df, "train")
            val_char, val_cb_ids, val_cb_masks, val_labels, val_langs = encode_dataset(val_df, "validation")
            test_char, test_cb_ids, test_cb_masks, test_labels, test_langs = encode_dataset(test_df, "test")

            # Create datasets with keyword arguments
            print(f"\n✓ Creating datasets with keyword arguments (bug fix)")
            
            train_dataset = CrossLanguageCredentialDataset(
                train_char, train_cb_ids, train_cb_masks, train_labels_arr,
                languages=train_langs
            )
            
            val_dataset = CrossLanguageCredentialDataset(
                val_char, val_cb_ids, val_cb_masks, val_labels,
                languages=val_langs
            )
            
            test_dataset = CrossLanguageCredentialDataset(
                test_char, test_cb_ids, test_cb_masks, test_labels,
                languages=test_langs,
                code_snippets=test_df['code_snippets'].tolist()
            )

            # Create dataloaders with seed-specific generator for training
            train_generator = torch.Generator()
            train_generator.manual_seed(seed)
            
            train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, 
                                    num_workers=0, generator=train_generator)
            val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
            test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
            
            print(f"✓ DataLoaders created with seed-specific generator for training shuffle")

            # Model initialization (seed-dependent)
            print(f"\n{'='*80}")
            print(f"INITIALIZING MODEL (Seed {seed})")
            print(f"{'='*80}\n")
            
            model = CrossLanguageCredentialModel1(
                char_vocab_size=char_tokenizer.vocab_size,
                char_embed_dim=CHAR_EMBED_DIM,
                char_num_filters=CHAR_NUM_FILTERS,
                filter_sizes=FILTER_SIZES,
                output_dim=NUM_CLASSES,
                dropout=DROPOUT,
                codebert_model_name=CODEBERT_MODEL_NAME
            ).to(device)

            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Total: {total_params:,}, Trainable: {trainable_params:,}")

            # Use Focal Loss
            criterion = FocalLoss(alpha=class_weights, gamma=2.0).to(device)
            print(f"✓ Using Focal Loss (gamma=2.0) with SQRT class weights")
            
            # Better CodeBERT learning rate
            codebert_params = list(model.codebert.parameters())
            other_params = [p for p in model.parameters() if not any(p is cp for cp in codebert_params)]
            optimizer = optim.AdamW([
                {'params': other_params, 'lr': LEARNING_RATE},
                {'params': codebert_params, 'lr': LEARNING_RATE * 0.2}
            ], weight_decay=0.01)
            print(f"✓ CodeBERT LR: {LEARNING_RATE * 0.2:.2e} (0.2x base)")

            scheduler = optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.1, total_iters=NUM_EPOCHS)

            # Training loop
            print(f"\n{'='*80}")
            print(f"STARTING TRAINING (Seed {seed})")
            print(f"{'='*80}\n")
            
            best_val_mcc = -1.0
            best_model_state = None
            patience = 5
            patience_counter = 0

            for epoch in range(NUM_EPOCHS):
                print(f"\n{'='*60}\nEpoch {epoch+1}/{NUM_EPOCHS}\n{'='*60}")
                
                train_loss, train_prec, train_rec, train_f1, train_mcc = train_cross_language(model, train_loader, optimizer, criterion, epoch+1)
                print(f"Train - Loss: {train_loss:.4f}, P: {train_prec:.4f}, R: {train_rec:.4f}, F1: {train_f1:.4f}, MCC: {train_mcc:.4f}")

                val_loss, val_prec, val_rec, val_f1, val_mcc, _, _, _ = evaluate_cross_language(model, val_loader, criterion)
                print(f"Val   - Loss: {val_loss:.4f}, P: {val_prec:.4f}, R: {val_rec:.4f}, F1: {val_f1:.4f}, MCC: {val_mcc:.4f}")

                scheduler.step()

                if val_mcc > best_val_mcc:
                    best_val_mcc = val_mcc
                    patience_counter = 0
                    best_model_state = {
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'val_mcc': val_mcc,
                        'val_f1': val_f1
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

            # Final evaluation
            seed_time = time.time() - seed_start_time
            h, m, s = int(seed_time // 3600), int((seed_time % 3600) // 60), int(seed_time % 60)
            print(f"\n{'='*60}\nTraining Complete (Seed {seed}): {h:02d}:{m:02d}:{s:02d}\n{'='*60}")

            if best_model_state:
                model.load_state_dict(best_model_state['model_state_dict'])
                print(f"Loaded best model from epoch {best_model_state['epoch']+1}")
            
            # Overall test evaluation
            print(f"\n{'='*80}")
            print(f"OVERALL TEST SET EVALUATION (Seed {seed})")
            print(f"{'='*80}\n")
            
            final_loss, final_prec, final_rec, final_f1, final_mcc, final_preds, final_labels, _ = evaluate_cross_language(model, test_loader, criterion)
            
            print(f"\nOVERALL TEST RESULTS:")
            print(f"  Loss: {final_loss:.4f}")
            print(f"  Precision: {final_prec:.4f}")
            print(f"  Recall: {final_rec:.4f}")
            print(f"  F1: {final_f1:.4f}")
            print(f"  MCC: {final_mcc:.4f}")
            print(f"  Accuracy: {accuracy_score(final_labels, final_preds):.4f}")
            
            print("\nPer-class metrics:")
            print(classification_report(final_labels, final_preds, 
                                       target_names=['0-No Leak', '1-Genuine Leak', '2-Placeholder/Weak Leak']))
            
            # Collect per-class metrics INCLUDING MCC
            per_class_metrics = evaluate_per_class_metrics(model, test_loader, criterion)
            all_seed_per_class_metrics[seed] = per_class_metrics
            
            print(f"\n{'='*80}")
            print(f"PER-CLASS METRICS WITH MCC (Seed {seed})")
            print(f"{'='*80}\n")
            
            for cls in [0, 1, 2]:
                class_name = ['0-No Leak', '1-Genuine Leak', '2-Placeholder/Weak Leak'][cls]
                metrics = per_class_metrics[cls]
                print(f"\n{class_name}:")
                print(f"  Precision: {metrics['precision']:.4f}")
                print(f"  Recall:    {metrics['recall']:.4f}")
                print(f"  F1:        {metrics['f1']:.4f}")
                print(f"  MCC:       {metrics['mcc']:.4f}")
                print(f"  Support:   {metrics['support']}")
            
            # Print confusion matrix with labels
            cm = confusion_matrix(final_labels, final_preds, labels=[0, 1, 2])
            print_confusion_matrix_with_labels(cm, f"Confusion Matrix (Seed {seed})")

            # Per-language evaluation
            print(f"\n{'='*80}")
            print(f"PER-LANGUAGE PERFORMANCE (Seed {seed})")
            print(f"{'='*80}\n")
            
            language_metrics, stats = evaluate_per_language_with_cm(model, test_loader, criterion, OUTPUT_DIR, seed)
            print_per_language_results(language_metrics, stats)
            
            # Export predictions
            predictions_csv_path = os.path.join(OUTPUT_DIR, f'test_predictions_seed{seed}.csv')
            prediction_results = evaluate_and_export_predictions(model, test_loader, criterion, predictions_csv_path, seed)

            # Save results
            seed_results = {
                'seed': seed,
                'best_epoch': best_model_state['epoch'] if best_model_state else None,
                'best_val_mcc': best_val_mcc,
                'overall': {
                    'loss': final_loss,
                    'precision': final_prec,
                    'recall': final_rec,
                    'f1': final_f1,
                    'mcc': final_mcc,
                    'accuracy': accuracy_score(final_labels, final_preds)
                },
                'per_class': per_class_metrics,
                'per_language': language_metrics,
                'statistics': stats,
                'confusion_matrix': cm.tolist(),
                'training_time_seconds': int(seed_time),
                'data_split_method': 'FIXED_PRE_GENERATED_SPLITS'
            }
            
            all_seed_results[seed] = seed_results
            
            seed_results_path = os.path.join(OUTPUT_DIR, f'results_seed{seed}.pkl')
            with open(seed_results_path, 'wb') as f:
                pickle.dump(seed_results, f)

            # Save model
            model_path = os.path.join(OUTPUT_DIR, f"best_model_seed{seed}.pth")
            torch.save({
                'seed': seed,
                'model_state_dict': model.state_dict(),
                'char_vocab_size': char_tokenizer.vocab_size,
                'config': {
                    'char_embed_dim': CHAR_EMBED_DIM,
                    'char_num_filters': CHAR_NUM_FILTERS,
                    'filter_sizes': FILTER_SIZES,
                    'dropout': DROPOUT,
                    'num_classes': NUM_CLASSES
                },
                'results': seed_results,
                'data_split_method': 'FIXED_PRE_GENERATED_SPLITS'
            }, model_path)
            print(f"✓ Model saved to: {model_path}")
            
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        # Print beautiful per-class table WITH MCC
        print_per_class_table(all_seed_per_class_metrics)

        # Aggregate results
        print(f"\n{'='*80}")
        print(f"AGGREGATED RESULTS ACROSS ALL SEEDS (FIXED SPLITS)")
        print(f"{'='*80}\n")
        
        overall_mccs = [all_seed_results[s]['overall']['mcc'] for s in SEEDS]
        overall_f1s = [all_seed_results[s]['overall']['f1'] for s in SEEDS]
        overall_accs = [all_seed_results[s]['overall']['accuracy'] for s in SEEDS]
        
        print(f"Overall Performance (mean ± std across {len(SEEDS)} seeds):")
        print(f"  MCC:      {np.mean(overall_mccs):.4f} ± {np.std(overall_mccs):.4f}")
        print(f"  F1:       {np.mean(overall_f1s):.4f} ± {np.std(overall_f1s):.4f}")
        print(f"  Accuracy: {np.mean(overall_accs):.4f} ± {np.std(overall_accs):.4f}")
        
        # Per-language aggregated
        all_langs = set()
        for seed in SEEDS:
            all_langs.update(all_seed_results[seed]['per_language'].keys())
        all_langs = sorted(all_langs)
        
        print(f"\n{'='*80}")
        print(f"PER-LANGUAGE AGGREGATED (ACROSS {len(SEEDS)} SEEDS - FIXED SPLITS)")
        print(f"{'='*80}\n")
        
        print(f"{'Language':<12} | {'MCC (mean±std)':<18} | {'F1 (mean±std)':<18}")
        print(f"{'-'*12}-|-{'-'*18}-|-{'-'*18}")
        
        lang_aggregate = {}
        for lang in all_langs:
            lang_mccs = [all_seed_results[s]['per_language'][lang]['mcc'] for s in SEEDS if lang in all_seed_results[s]['per_language']]
            lang_f1s = [all_seed_results[s]['per_language'][lang]['f1'] for s in SEEDS if lang in all_seed_results[s]['per_language']]
            
            mean_mcc = np.mean(lang_mccs)
            std_mcc = np.std(lang_mccs)
            mean_f1 = np.mean(lang_f1s)
            std_f1 = np.std(lang_f1s)
            
            lang_aggregate[lang] = {
                'mcc_mean': mean_mcc,
                'mcc_std': std_mcc,
                'f1_mean': mean_f1,
                'f1_std': std_f1
            }
            
            print(f"{lang:<12} | {mean_mcc:.4f} ± {std_mcc:.4f}   | {mean_f1:.4f} ± {std_f1:.4f}")
        
        # Save aggregated
        aggregated_results = {
            'seeds': SEEDS,
            'data_split_method': 'FIXED_PRE_GENERATED_SPLITS',
            'split_files': {
                'train': TRAIN_CSV_PATH,
                'val': VAL_CSV_PATH,
                'test': TEST_CSV_PATH
            },
            'fixes_applied': ['SQRT_weights', 'Focal_Loss_gamma2', 'CodeBERT_LR_0.2x', 'Dropout_0.2', 'Per_Class_MCC', 'Fixed_Splits', 'Dataset_Arg_Fix'],
            'overall_aggregated': {
                'mcc_mean': np.mean(overall_mccs),
                'mcc_std': np.std(overall_mccs),
                'f1_mean': np.mean(overall_f1s),
                'f1_std': np.std(overall_f1s),
                'accuracy_mean': np.mean(overall_accs),
                'accuracy_std': np.std(overall_accs)
            },
            'per_class_aggregated': all_seed_per_class_metrics,
            'per_language_aggregated': lang_aggregate,
            'individual_seed_results': all_seed_results
        }
        
        agg_results_path = os.path.join(OUTPUT_DIR, 'aggregated_results_FIXED_SPLITS_with_per_class_mcc.pkl')
        with open(agg_results_path, 'wb') as f:
            pickle.dump(aggregated_results, f)
        print(f"\n✓ Aggregated results saved to: {agg_results_path}")
        
        print(f"\n{'='*80}")
        print(f"ALL EXPERIMENTS COMPLETE (FIXED SPLITS VERSION)")
        print(f"{'='*80}")
        print(f"Session Ended: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Results saved to: {OUTPUT_DIR}")
        print(f"{'='*80}\n")

    except Exception as e:
        print(f"\n{'='*60}")
        print("ERROR OCCURRED")
        print(f"{'='*60}")
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    finally:
        if hasattr(sys.stdout, 'log') and hasattr(sys.stdout, 'terminal'):
            try:
                sys.stdout.log.close()
                sys.stdout = sys.stdout.terminal
            except:
                pass

if __name__ == "__main__":
    main()