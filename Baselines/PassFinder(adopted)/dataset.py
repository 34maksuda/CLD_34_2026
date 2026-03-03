import string
import csv
import torch
from torch.utils.data import Dataset


class CredentialDataset(Dataset):
    def __init__(self, data_path, alphabet, max_length=800):
        """
        Credential detector dataset for PassFinder ContextModel.
        
        Args:
            data_path (str): Path to CSV file
            alphabet (str): String of allowed characters
            max_length (int): Maximum length of a sequence
        """
        self.data_path = data_path
        self.max_length = max_length
        self.alphabet = alphabet
        self._load_data(data_path)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        X = self.onehot_encode(index)
        y = self.labels_tensor[index]
        return X, y

    # ================== Internal methods ==================

    def _load_data(self, data_path):
        self.data = []
        self.labels = []

        with open(data_path, 'r', encoding='utf-8') as f:
            rdr = csv.reader(line.replace('\0', '') for line in f)
            next(rdr, None)  # Skip header if present
            for row in rdr:
                if len(row) < 2:
                    continue  # skip malformed rows
                sequence, label = row[0], row[1]
                if self._has_bad_chars(sequence):
                    continue
                if len(sequence) > self.max_length:
                    sequence = sequence[:self.max_length]
                self.data.append(sequence)
                self.labels.append(int(label))

        self.labels_tensor = torch.LongTensor(self.labels)

    def _has_bad_chars(self, s):
        """Return True if string contains non-printable characters"""
        for char in s:
            if char not in string.printable:
                return True
        return False

    # ================== Encoding ==================

    def onehot_encode(self, index):
        """
        One-hot encode a single sequence for ContextModel.
        Shape: (alphabet_size, max_length)
        """
        sequence = self.data[index]
        X = torch.zeros(len(self.alphabet), self.max_length)
        for i, char in enumerate(sequence):
            idx = self.char_to_index(char)
            if idx != -1:
                X[idx, i] = 1.0
        return X

    def char_to_index(self, character):
        """Return index of character in alphabet, -1 if not found"""
        return self.alphabet.find(character)

    # ================== Utility ==================

    def get_class_weight(self, method='sqrt'):
        """
        Compute class weights for imbalanced datasets.
        
        Args:
            method: 'linear' for inverse frequency, 'sqrt' for square root (default)
        
        Returns:
            class_weight: list of weights per class
            num_class: list of number of samples per class
        """
        import numpy as np
        
        num_samples = len(self.labels)
        classes = sorted(set(self.labels))
        num_class = [self.labels.count(c) for c in classes]
        
        if method == 'sqrt':
            # SQRT weighting - less extreme than linear inverse (same as proposed method)
            class_weight = [np.sqrt(num_samples / float(n)) for n in num_class]
            # Normalize to sum to number of classes
            total_weight = sum(class_weight)
            class_weight = [w / total_weight * len(classes) for w in class_weight]
        else:  # linear (original method)
            class_weight = [num_samples / float(n) for n in num_class]
        
        return class_weight, num_class