# -*- coding: utf-8 -*-
"""
Ablation Study - Seed 42 Only - FIXED VERSION
Uses same fixed train/val/test splits as main method
6 Model Variants:
1. Full Model: CharCNN + CodeBERT + Adapter
2. CharCNN Only
3. CodeBERT Only
4. CharCNN + CodeBERT (No Adapter)
5. CharCNN + Adapter
6. CodeBERT + Adapter
"""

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
print(f"Ablation Study Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"{'='*80}\n")

# ==================== BASIC SETUP ====================
warnings.filterwarnings("ignore", category=UserWarning, module='transformers.modeling_utils')

SEED = 42

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

if torch.cuda.is_available():
    torch.cuda.empty_cache()
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ==================== FOCAL LOSS ====================
class FocalLoss(nn.Module):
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
    else:
        print(f"\n✓ All labels are valid (0, 1, 2)")

    empty_snippets = df[df['code_snippets'].str.strip().str.len() == 0]
    if len(empty_snippets) > 0:
        print(f"\n⚠ WARNING: {len(empty_snippets)} empty code snippets found!")
    else:
        print(f"✓ No empty code snippets")

    print(f"{'='*60}\n")

def print_confusion_matrix_with_labels(cm, title="Confusion Matrix"):
    """Print confusion matrix with proper class labels"""
    class_labels = ['0-No Leak', '1-Genuine Leak', '2-Placeholder/Weak Leak']

    print(f"\n{title}")
    print("=" * 80)

    # Header - no backslash in f-string
    header_col = "True / Pred"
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

# ==================== SQRT CLASS WEIGHTS ====================
def compute_class_weights(labels):
    class_counts = Counter(labels)
    total = len(labels)
    num_classes = len(class_counts)

    weights = torch.zeros(num_classes)
    for cls, count in class_counts.items():
        weights[cls] = np.sqrt(total / count)

    weights = weights / weights.sum() * num_classes

    print(f"\n✓ Class weights computed (SQRT method):")
    for cls in sorted(class_counts.keys()):
        print(f"    Class {cls}: {weights[cls]:.4f} (n={class_counts[cls]})")

    return weights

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

# ==================== MODEL VARIANTS ====================

# 1. FULL MODEL: CharCNN + CodeBERT + Adapter
class FullModel(nn.Module):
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
        char_outputs = [conv(char_embedded).squeeze(-1) for conv in self.char_convs]
        char_features = self.char_layernorm(torch.cat(char_outputs, dim=1))
        char_projected = self.char_projection(char_features)

        codebert_cls = self.codebert(
            input_ids=codebert_input_ids,
            attention_mask=codebert_attention_mask
        ).last_hidden_state[:, 0, :]
        codebert_projected = self.codebert_projection(codebert_cls)

        combined = torch.cat((char_projected, codebert_projected), dim=1)
        adapted = self.language_adapter(self.dropout(combined))
        return self.classifier(adapted)


# 2. CharCNN ONLY
class CharCNNOnly(nn.Module):
    def __init__(self, char_vocab_size, char_embed_dim, char_num_filters,
                 filter_sizes, output_dim, dropout, codebert_model_name=None):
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

        combined_char_features_dim = char_num_filters * len(filter_sizes)
        self.classifier = nn.Sequential(
            nn.Linear(combined_char_features_dim, combined_char_features_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(combined_char_features_dim // 2, output_dim)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, char_text, codebert_input_ids=None, codebert_attention_mask=None):
        char_embedded = self.char_embedding(char_text).permute(0, 2, 1)
        char_outputs = [conv(char_embedded).squeeze(-1) for conv in self.char_convs]
        char_features = self.char_layernorm(torch.cat(char_outputs, dim=1))
        return self.classifier(self.dropout(char_features))


# 3. CodeBERT ONLY
class CodeBERTOnly(nn.Module):
    def __init__(self, char_vocab_size, char_embed_dim, char_num_filters,
                 filter_sizes, output_dim, dropout, codebert_model_name="microsoft/codebert-base"):
        super().__init__()

        self.codebert = RobertaModel.from_pretrained(codebert_model_name)
        for param in self.codebert.encoder.layer[:6].parameters():
            param.requires_grad = False
        codebert_output_dim = self.codebert.config.hidden_size

        self.classifier = nn.Sequential(
            nn.Linear(codebert_output_dim, codebert_output_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(codebert_output_dim // 2, output_dim)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, char_text=None, codebert_input_ids=None, codebert_attention_mask=None):
        codebert_cls = self.codebert(
            input_ids=codebert_input_ids,
            attention_mask=codebert_attention_mask
        ).last_hidden_state[:, 0, :]
        return self.classifier(self.dropout(codebert_cls))


# 4. CharCNN + CodeBERT (No Adapter)
class NoAdapterModel(nn.Module):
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
        # NO ADAPTER - directly to classifier
        self.classifier = nn.Sequential(
            nn.Linear(combined_projected_dim, combined_projected_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(combined_projected_dim // 4, output_dim)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, char_text, codebert_input_ids, codebert_attention_mask):
        char_embedded = self.char_embedding(char_text).permute(0, 2, 1)
        char_outputs = [conv(char_embedded).squeeze(-1) for conv in self.char_convs]
        char_features = self.char_layernorm(torch.cat(char_outputs, dim=1))
        char_projected = self.char_projection(char_features)

        codebert_cls = self.codebert(
            input_ids=codebert_input_ids,
            attention_mask=codebert_attention_mask
        ).last_hidden_state[:, 0, :]
        codebert_projected = self.codebert_projection(codebert_cls)

        combined = torch.cat((char_projected, codebert_projected), dim=1)
        return self.classifier(self.dropout(combined))


# 5. CharCNN + Adapter
class CharCNNWithAdapter(nn.Module):
    def __init__(self, char_vocab_size, char_embed_dim, char_num_filters,
                 filter_sizes, output_dim, dropout, codebert_model_name=None):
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

        combined_char_features_dim = char_num_filters * len(filter_sizes)
        self.language_adapter = nn.Sequential(
            nn.Linear(combined_char_features_dim, combined_char_features_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(combined_char_features_dim // 2)
        )
        self.classifier = nn.Sequential(
            nn.Linear(combined_char_features_dim // 2, combined_char_features_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(combined_char_features_dim // 4, output_dim)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, char_text, codebert_input_ids=None, codebert_attention_mask=None):
        char_embedded = self.char_embedding(char_text).permute(0, 2, 1)
        char_outputs = [conv(char_embedded).squeeze(-1) for conv in self.char_convs]
        char_features = self.char_layernorm(torch.cat(char_outputs, dim=1))
        adapted = self.language_adapter(self.dropout(char_features))
        return self.classifier(adapted)


# 6. CodeBERT + Adapter
class CodeBERTWithAdapter(nn.Module):
    def __init__(self, char_vocab_size, char_embed_dim, char_num_filters,
                 filter_sizes, output_dim, dropout, codebert_model_name="microsoft/codebert-base"):
        super().__init__()

        self.codebert = RobertaModel.from_pretrained(codebert_model_name)
        for param in self.codebert.encoder.layer[:6].parameters():
            param.requires_grad = False
        codebert_output_dim = self.codebert.config.hidden_size

        self.language_adapter = nn.Sequential(
            nn.Linear(codebert_output_dim, codebert_output_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(codebert_output_dim // 2)
        )
        self.classifier = nn.Sequential(
            nn.Linear(codebert_output_dim // 2, codebert_output_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(codebert_output_dim // 4, output_dim)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, char_text=None, codebert_input_ids=None, codebert_attention_mask=None):
        codebert_cls = self.codebert(
            input_ids=codebert_input_ids,
            attention_mask=codebert_attention_mask
        ).last_hidden_state[:, 0, :]
        adapted = self.language_adapter(self.dropout(codebert_cls))
        return self.classifier(adapted)


# ==================== DATASET ====================
class CrossLanguageCredentialDataset(Dataset):
    def __init__(self, char_encoded_texts, codebert_input_ids, codebert_attention_masks,
                 labels, languages=None, code_snippets=None):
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

    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, labels=[0, 1, 2], zero_division=0
    )

    per_class_metrics = {
        0: {'precision': precision[0], 'recall': recall[0], 'f1': f1[0], 'support': support[0]},
        1: {'precision': precision[1], 'recall': recall[1], 'f1': f1[1], 'support': support[1]},
        2: {'precision': precision[2], 'recall': recall[2], 'f1': f1[2], 'support': support[2]}
    }
    return per_class_metrics

def evaluate_per_language(model, dataloader, criterion):
    model.eval()
    language_results = defaultdict(lambda: {'preds': [], 'labels': []})

    with torch.no_grad():
        for batch in dataloader:
            char_text = batch['char_text'].to(device)
            codebert_ids = batch['codebert_input_ids'].to(device)
            codebert_mask = batch['codebert_attention_mask'].to(device)
            labels = batch['label'].to(device)
            languages = batch['language']

            outputs = model(char_text, codebert_ids, codebert_mask)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()

            for i, lang in enumerate(languages):
                language_results[lang]['preds'].append(preds[i])
                language_results[lang]['labels'].append(labels[i].cpu().item())

    language_metrics = {}
    for lang, data in language_results.items():
        preds = data['preds']
        labels = data['labels']
        language_metrics[lang] = {
            'precision': precision_score(labels, preds, average='macro', zero_division=0),
            'recall': recall_score(labels, preds, average='macro', zero_division=0),
            'f1': f1_score(labels, preds, average='macro', zero_division=0),
            'mcc': matthews_corrcoef(labels, preds) if len(set(labels)) > 1 else 0.0,
            'accuracy': accuracy_score(labels, preds),
            'support': len(labels)
        }
    return language_metrics

# ==================== MAIN ====================
def main():
    global LOG_FILE, logger

    try:
        # ======================================================
        # FIXED: Same split paths as main method
        # ======================================================
        TRAIN_CSV_PATH = '/CLD/CCLD_Final/Dataset/outputs/Dataset_splits/train.csv'
        VAL_CSV_PATH   = '/CLD/CCLD_Final/Dataset/outputs/Dataset_splits/val.csv'
        TEST_CSV_PATH  = '/CLD/CCLD_Final/Dataset/outputs/Dataset_splits/test.csv'
        OUTPUT_DIR     = '/CLD/CCLD_Final/ICSME_2026/Output/ablation_study'

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        LOG_FILE = os.path.join(OUTPUT_DIR, f"ablation_study_{timestamp}.log")

        try:
            logger = Logger(LOG_FILE)
            sys.stdout = logger
            sys.stderr = sys.stdout
            print(f"{'='*80}")
            print(f"Ablation Study Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"Log file: {LOG_FILE}")
            print(f"{'='*80}\n")
        except Exception as e:
            print(f"Warning: Could not setup logger: {e}")

        # Model configuration
        CHAR_MAX_LENGTH    = 800
        CODEBERT_MAX_LENGTH = 256
        CHAR_EMBED_DIM     = 32
        CHAR_NUM_FILTERS   = 32
        FILTER_SIZES       = [3, 5, 7]
        DROPOUT            = 0.2
        BATCH_SIZE         = 32
        LEARNING_RATE      = 3e-5
        NUM_EPOCHS         = 15
        NUM_CLASSES        = 3
        CODEBERT_MODEL_NAME = "microsoft/codebert-base"

        print("=" * 80)
        print("ABLATION STUDY - 6 MODEL VARIANTS (FIXED SPLITS VERSION)")
        print("=" * 80)
        print("\nModel Variants:")
        print("  1. Full Model:               CharCNN + CodeBERT + Adapter")
        print("  2. CharCNN Only:             CharCNN alone")
        print("  3. CodeBERT Only:            CodeBERT alone")
        print("  4. No Adapter:               CharCNN + CodeBERT (No Adapter)")
        print("  5. CharCNN + Adapter:        CharCNN with Adapter")
        print("  6. CodeBERT + Adapter:       CodeBERT with Adapter")
        print(f"\nSeed: {SEED}")
        print(f"Using FIXED splits from: train.csv / val.csv / test.csv")
        print("=" * 80)

        # ======================================================
        # Load FIXED splits (same as main method)
        # ======================================================
        print(f"\n{'='*80}")
        print(f"LOADING PRE-GENERATED FIXED SPLITS")
        print(f"{'='*80}\n")

        for path, name in [(TRAIN_CSV_PATH, 'train'), (VAL_CSV_PATH, 'val'), (TEST_CSV_PATH, 'test')]:
            if not os.path.exists(path):
                raise FileNotFoundError(f"{name}.csv not found: {path}")

        train_df = pd.read_csv(TRAIN_CSV_PATH)
        val_df   = pd.read_csv(VAL_CSV_PATH)
        test_df  = pd.read_csv(TEST_CSV_PATH)

        print(f"✓ Loaded train.csv : {len(train_df)} samples")
        print(f"✓ Loaded val.csv   : {len(val_df)} samples")
        print(f"✓ Loaded test.csv  : {len(test_df)} samples")
        print(f"✓ Total            : {len(train_df)+len(val_df)+len(test_df)} samples")

        # Validate columns
        required_cols = ['code_snippets', 'label', 'language']
        for df, name in [(train_df, 'train'), (val_df, 'val'), (test_df, 'test')]:
            for col in required_cols:
                if col not in df.columns:
                    raise ValueError(f"Required column '{col}' not found in {name}.csv")

        # Clean and normalize (consistent with main method)
        def clean_dataframe(df):
            df_clean = df.dropna(subset=required_cols).copy()
            df_clean['language'] = df_clean['language'].astype(str).str.lower().str.strip()
            # FIXED: explicit int cast
            df_clean['label'] = df_clean['label'].astype(int)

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

        train_df = clean_dataframe(train_df)
        val_df   = clean_dataframe(val_df)
        test_df  = clean_dataframe(test_df)

        sanity_check_data(train_df, "FIXED Training Set")
        sanity_check_data(val_df,   "FIXED Validation Set")
        sanity_check_data(test_df,  "FIXED Test Set")

        # Set seed
        set_seed(SEED)

        # Compute SQRT class weights from training set
        train_labels_list = train_df['label'].astype(int).tolist()
        class_weights = compute_class_weights(train_labels_list).to(device)

        # Fit tokenizers ONCE on train only (NOT Val+test)
        print("\n=== Fitting Tokenizers (train only) ===")
        all_texts = train_df['code_snippets'].tolist()

        char_tokenizer = CharacterTokenizer(CHAR_MAX_LENGTH)
        char_tokenizer.fit(all_texts)

        tokenizer_path = os.path.join(OUTPUT_DIR, 'char_tokenizer_ablation.pkl')
        with open(tokenizer_path, 'wb') as f:
            pickle.dump(char_tokenizer, f)
        print(f"✓ Character tokenizer saved to: {tokenizer_path}")

        codebert_tokenizer = CodeBERTTokenizerWrapper(CODEBERT_MODEL_NAME, CODEBERT_MAX_LENGTH)
        codebert_tokenizer.fit(all_texts)

        # Encode data ONCE (shared across all ablations)
        print("\n=== Encoding Data ===")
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
                    df['language'].tolist())

        train_char, train_cb_ids, train_cb_masks, train_labels_arr, train_langs = encode_dataset(train_df, "train")
        val_char,   val_cb_ids,   val_cb_masks,   val_labels,       val_langs   = encode_dataset(val_df,   "val")
        test_char,  test_cb_ids,  test_cb_masks,  test_labels,      test_langs  = encode_dataset(test_df,  "test")

        # FIXED: keyword arguments for all datasets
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

        # DataLoaders with seed-specific generator for train shuffle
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

        # Define ablation configurations
        ablation_configs = [
            {'name': '1_Full_Model',       'model_class': FullModel},
            {'name': '2_CharCNN_Only',     'model_class': CharCNNOnly},
            {'name': '3_CodeBERT_Only',    'model_class': CodeBERTOnly},
            {'name': '4_No_Adapter',       'model_class': NoAdapterModel},
            {'name': '5_CharCNN_Adapter',  'model_class': CharCNNWithAdapter},
            {'name': '6_CodeBERT_Adapter', 'model_class': CodeBERTWithAdapter},
        ]

        ablation_results = {}

        # ==================== RUN EACH ABLATION ====================
        for config in ablation_configs:
            ablation_name = config['name']
            model_class   = config['model_class']

            print(f"\n{'='*80}")
            print(f"RUNNING ABLATION: {ablation_name}")
            print(f"{'='*80}\n")

            # Reset seed for each ablation for fair comparison
            set_seed(SEED)
            ablation_start_time = time.time()

            # Initialize model
            model = model_class(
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
            print(f"Parameters - Total: {total_params:,}, Trainable: {trainable_params:,}")

            # Loss
            criterion = FocalLoss(alpha=class_weights, gamma=2.0).to(device)
            print(f"✓ Focal Loss (gamma=2.0) with SQRT class weights")

            # Optimizer with differential LR for CodeBERT
            codebert_params = []
            other_params    = []
            for pname, param in model.named_parameters():
                if param.requires_grad:
                    if 'codebert' in pname:
                        codebert_params.append(param)
                    else:
                        other_params.append(param)

            if codebert_params:
                optimizer = optim.AdamW([
                    {'params': other_params,    'lr': LEARNING_RATE},
                    {'params': codebert_params, 'lr': LEARNING_RATE * 0.2}
                ], weight_decay=0.01)
                print(f"✓ AdamW (LR={LEARNING_RATE:.0e}, CodeBERT LR={LEARNING_RATE*0.2:.0e})")
            else:
                optimizer = optim.AdamW([
                    {'params': other_params, 'lr': LEARNING_RATE}
                ], weight_decay=0.01)
                print(f"✓ AdamW (LR={LEARNING_RATE:.0e}, no CodeBERT params)")
            scheduler = optim.lr_scheduler.LinearLR(
                optimizer, start_factor=1.0, end_factor=0.1, total_iters=NUM_EPOCHS
            )

            print(f"✓ Epochs: {NUM_EPOCHS}, Early stopping patience: 5\n")

            # Training loop
            best_val_mcc     = -1.0
            patience         = 5
            patience_counter = 0
            best_model_state = None

            for epoch in range(NUM_EPOCHS):
                print(f"\n--- Epoch {epoch+1}/{NUM_EPOCHS} ---")

                train_loss, train_prec, train_rec, train_f1, train_mcc = train_cross_language(
                    model, train_loader, optimizer, criterion, epoch+1
                )
                print(f"Train - Loss: {train_loss:.4f}, P: {train_prec:.4f}, R: {train_rec:.4f}, F1: {train_f1:.4f}, MCC: {train_mcc:.4f}")

                val_loss, val_prec, val_rec, val_f1, val_mcc, _, _, _ = evaluate_cross_language(
                    model, val_loader, criterion
                )
                print(f"Val   - Loss: {val_loss:.4f}, P: {val_prec:.4f}, R: {val_rec:.4f}, F1: {val_f1:.4f}, MCC: {val_mcc:.4f}")
                scheduler.step()

                if val_mcc > best_val_mcc:
                    best_val_mcc     = val_mcc
                    patience_counter = 0
                    best_model_state = {
                        'epoch':            epoch,
                        'model_state_dict': model.state_dict(),
                        'val_mcc':          val_mcc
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

            # Load best model
            if best_model_state:
                model.load_state_dict(best_model_state['model_state_dict'])
                print(f"\nLoaded best model from epoch {best_model_state['epoch']+1}")

            # Final test evaluation
            print(f"\n=== Test Set Evaluation: {ablation_name} ===")
            test_loss, test_prec, test_rec, test_f1, test_mcc, test_preds, test_labels_out, _ = evaluate_cross_language(
                model, test_loader, criterion
            )

            print(f"\nOVERALL TEST RESULTS:")
            print(f"  Loss:      {test_loss:.4f}")
            print(f"  Precision: {test_prec:.4f}")
            print(f"  Recall:    {test_rec:.4f}")
            print(f"  F1:        {test_f1:.4f}")
            print(f"  MCC:       {test_mcc:.4f}")
            print(f"  Accuracy:  {accuracy_score(test_labels_out, test_preds):.4f}")

            # FIXED: correct class names in classification_report
            print("\nPer-class metrics:")
            print(classification_report(
                test_labels_out, test_preds,
                target_names=['0-No Leak', '1-Genuine Leak', '2-Placeholder/Weak Leak']
            ))

            # Per-class metrics
            per_class_metrics = evaluate_per_class_metrics(model, test_loader, criterion)

            for cls in [0, 1, 2]:
                class_name = ['0-No Leak', '1-Genuine Leak', '2-Placeholder/Weak Leak'][cls]
                m = per_class_metrics[cls]
                print(f"  {class_name}: P={m['precision']:.4f}, R={m['recall']:.4f}, F1={m['f1']:.4f}, Support={m['support']}")

            # FIXED: Confusion matrix with proper labels
            cm = confusion_matrix(test_labels_out, test_preds, labels=[0, 1, 2])
            print_confusion_matrix_with_labels(cm, f"Confusion Matrix - {ablation_name}")

            # Per-language evaluation
            print(f"\n{'='*60}")
            print(f"PER-LANGUAGE PERFORMANCE ({ablation_name})")
            print(f"{'='*60}")

            language_metrics = evaluate_per_language(model, test_loader, criterion)

            print(f"\n{'Language':<12} | {'MCC':<8} | {'F1':<8} | {'Acc':<8} | {'Support':<8}")
            print(f"{'-'*12}-|-{'-'*8}-|-{'-'*8}-|-{'-'*8}-|-{'-'*8}")
            for lang in sorted(language_metrics.keys()):
                m = language_metrics[lang]
                print(f"{lang:<12} | {m['mcc']:<8.4f} | {m['f1']:<8.4f} | {m['accuracy']:<8.4f} | {m['support']:<8}")

            # Save results
            ablation_time = time.time() - ablation_start_time
            h = int(ablation_time // 3600)
            m = int((ablation_time % 3600) // 60)
            s = int(ablation_time % 60)
            print(f"\n{ablation_name} Complete: {h:02d}:{m:02d}:{s:02d}")

            ablation_results[ablation_name] = {
                'seed':                 SEED,
                'best_epoch':           best_model_state['epoch'] if best_model_state else None,
                'best_val_mcc':         best_val_mcc,
                'overall': {
                    'loss':      test_loss,
                    'precision': test_prec,
                    'recall':    test_rec,
                    'f1':        test_f1,
                    'mcc':       test_mcc,
                    'accuracy':  accuracy_score(test_labels_out, test_preds)
                },
                'per_class':              per_class_metrics,
                'per_language':           language_metrics,
                'confusion_matrix':       cm.tolist(),
                'training_time_seconds':  int(ablation_time),
                'data_split_method':      'FIXED_PRE_GENERATED_SPLITS'
            }

            result_path = os.path.join(OUTPUT_DIR, f'{ablation_name}_results.pkl')
            with open(result_path, 'wb') as f:
                pickle.dump(ablation_results[ablation_name], f)
            print(f"✓ Results saved to: {result_path}")

            model_path = os.path.join(OUTPUT_DIR, f"{ablation_name}_model.pth")
            torch.save({
                'ablation_name':  ablation_name,
                'seed':           SEED,
                'model_state_dict': model.state_dict(),
                'char_vocab_size': char_tokenizer.vocab_size,
                'config': {
                    'char_embed_dim':  CHAR_EMBED_DIM,
                    'char_num_filters': CHAR_NUM_FILTERS,
                    'filter_sizes':    FILTER_SIZES,
                    'dropout':         DROPOUT,
                    'num_classes':     NUM_CLASSES
                },
                'results':           ablation_results[ablation_name],
                'data_split_method': 'FIXED_PRE_GENERATED_SPLITS'
            }, model_path)
            print(f"✓ Model saved to: {model_path}\n")

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        # ==================== COMPARISON TABLE ====================
        print(f"\n{'='*80}")
        print(f"ABLATION STUDY COMPARISON TABLE")
        print(f"{'='*80}\n")

        print(f"{'Ablation':<30} | {'MCC':<8} | {'F1':<8} | {'Acc':<8} | {'Prec':<8} | {'Rec':<8}")
        print(f"{'-'*30}-|-{'-'*8}-|-{'-'*8}-|-{'-'*8}-|-{'-'*8}-|-{'-'*8}")

        for config in ablation_configs:
            aname   = config['name']
            metrics = ablation_results[aname]['overall']
            print(f"{aname:<30} | {metrics['mcc']:<8.4f} | {metrics['f1']:<8.4f} | "
                  f"{metrics['accuracy']:<8.4f} | {metrics['precision']:<8.4f} | {metrics['recall']:<8.4f}")

        # Save comparison CSV
        comparison_data = []
        for config in ablation_configs:
            aname   = config['name']
            results = ablation_results[aname]
            comparison_data.append({
                'Ablation':               aname,
                'MCC':                    results['overall']['mcc'],
                'F1':                     results['overall']['f1'],
                'Accuracy':               results['overall']['accuracy'],
                'Precision':              results['overall']['precision'],
                'Recall':                 results['overall']['recall'],
                'Training_Time_Seconds':  results['training_time_seconds']
            })

        comparison_df = pd.DataFrame(comparison_data)
        comparison_csv_path = os.path.join(OUTPUT_DIR, 'ablation_comparison.csv')
        comparison_df.to_csv(comparison_csv_path, index=False)
        print(f"\n✓ Comparison CSV saved to: {comparison_csv_path}")

        all_results_path = os.path.join(OUTPUT_DIR, 'all_ablation_results.pkl')
        with open(all_results_path, 'wb') as f:
            pickle.dump(ablation_results, f)
        print(f"✓ All results saved to: {all_results_path}")

        print(f"\n{'='*80}")
        print(f"ABLATION STUDY COMPLETE")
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