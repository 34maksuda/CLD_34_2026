import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse
import os
import string
import csv
from torch.utils.data import DataLoader
from dataset import CredentialDataset
from model import ContextModel
import random
import numpy as np

# ==================== FOCAL LOSS FOR CLASS IMBALANCE ====================
class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance - focuses on hard examples
    Reference: Lin et al. "Focal Loss for Dense Object Detection" (ICCV 2017)
    
    This is the SAME loss function used in the proposed hybrid method,
    ensuring fair comparison by controlling for training methodology.
    """
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        """
        Args:
            alpha: Class weights (Tensor or None)
            gamma: Focusing parameter (default: 2.0)
            reduction: 'mean', 'sum', or 'none'
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha  # class weights
        self.gamma = gamma  # focusing parameter
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        """
        Args:
            inputs: Predictions (logits), shape [batch_size, num_classes]
            targets: Ground truth labels, shape [batch_size]
        """
        # Calculate cross entropy
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        
        # Calculate pt (probability of correct class)
        pt = torch.exp(-ce_loss)
        
        # Calculate focal loss: (1 - pt)^gamma * ce_loss
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        # Apply reduction
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

# ============================================================================
# CONFIGURATION - EDIT THESE PATHS FOR YOUR SETUP
# ============================================================================
DEFAULT_SEED = 42
DEFAULT_TRAIN_PATH = "/CLD/CCLD_Final/Dataset/outputs/Dataset_splits/train.csv"
DEFAULT_VAL_PATH = "/CLD/CCLD_Final/Dataset/outputs/Dataset_splits/val.csv"
DEFAULT_TEST_PATH = "/CLD/CCLD_Final/Dataset/outputs/Dataset_splits/test.csv"
DEFAULT_SAVE_FOLDER = "/CLD/CCLD_Final/Passfinder_Focal/models_credential"
DEFAULT_MAX_LENGTH = 800
DEFAULT_BATCH_SIZE = 128
DEFAULT_EPOCHS = 32
DEFAULT_LR = 0.0001
USE_CUDA = True

# IMPORTANT: For fair comparison with proposed hybrid method
# - Using Focal Loss (gamma=2.0) instead of NLLLoss
# - Using SQRT class weights instead of linear inverse weights
# This ensures any performance difference is due to architecture (char-only vs char+CodeBERT)
# rather than training methodology
USE_CLASS_WEIGHT = True  # Must be True for SQRT weighting
# ============================================================================

# -----------------------------
# Helper: Set global seed
# -----------------------------
def set_global_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# -----------------------------
# Training step
# -----------------------------
def train_epoch(epoch, model, optimizer, train_loader, criterion, args):
    model.train()
    total_loss, correct, total = 0, 0, 0

    for batch_idx, (inputs, target) in enumerate(train_loader):
        if args.cuda:
            inputs, target = inputs.cuda(), target.cuda()

        optimizer.zero_grad()
        logit = model(inputs)
        loss = criterion(logit, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_norm)
        optimizer.step()

        total_loss += loss.item()
        pred = logit.argmax(dim=1)
        correct += (pred == target).sum().item()
        total += target.size(0)

        if args.verbose and (batch_idx + 1) % args.log_interval == 0:
            print(f"Epoch {epoch} [{batch_idx+1}/{len(train_loader)}]\t"
                  f"Loss: {loss.item():.6f}\tAcc: {100.*correct/total:.2f}%")

    avg_loss = total_loss / len(train_loader)
    accuracy = 100. * correct / total
    return avg_loss, accuracy

# -----------------------------
# Validation step
# -----------------------------
def eval_model(model, data_loader, criterion, args):
    model.eval()
    total_loss, correct, total = 0, 0, 0

    with torch.no_grad():
        for inputs, target in data_loader:
            if args.cuda:
                inputs, target = inputs.cuda(), target.cuda()
            logit = model(inputs)
            loss = criterion(logit, target)
            total_loss += loss.item()
            pred = logit.argmax(dim=1)
            correct += (pred == target).sum().item()
            total += target.size(0)

    avg_loss = total_loss / len(data_loader)
    accuracy = 100. * correct / total
    return avg_loss, accuracy

# -----------------------------
# Save checkpoint
# -----------------------------
def save_checkpoint(state, filename):
    torch.save(state, filename)

# -----------------------------
# Test evaluation with detailed predictions
# -----------------------------
def evaluate_test_set(model, test_path, alphabet, max_length, args):
    """
    Evaluate on test set and generate detailed predictions CSV
    """
    print("\n" + "="*80)
    print("EVALUATING ON TEST SET")
    print("="*80)
    
    # Load test dataset
    test_dataset = CredentialDataset(test_path, alphabet, max_length)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers,
                            drop_last=False)
    
    print(f"Test samples: {len(test_dataset)}")
    
    # Read original CSV to get code snippets and languages
    original_data = []
    with open(test_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(line.replace('\0', '') for line in f)
        next(reader, None)  # Skip header
        for row in reader:
            if len(row) >= 3:
                original_data.append({
                    'code_snippet': row[0],
                    'label': int(row[1]),
                    'language': row[2]
                })
    
    # Run inference
    model.eval()
    all_predictions = []
    all_labels = []
    all_probabilities = []
    
    with torch.no_grad():
        for inputs, target in test_loader:
            if args.cuda:
                inputs, target = inputs.cuda(), target.cuda()
            
            logit = model(inputs)
            probs = torch.exp(logit)  # Convert log probabilities to probabilities
            pred = logit.argmax(dim=1)
            
            all_predictions.extend(pred.cpu().numpy().tolist())
            all_labels.extend(target.cpu().numpy().tolist())
            all_probabilities.extend(probs.cpu().numpy().tolist())
    
    # Calculate overall metrics
    correct = sum(1 for p, t in zip(all_predictions, all_labels) if p == t)
    accuracy = 100. * correct / len(all_predictions)
    
    print(f"\nTest Set Results:")
    print(f"  Total samples: {len(all_predictions)}")
    print(f"  Correct: {correct}")
    print(f"  Accuracy: {accuracy:.2f}%")
    
    # Calculate per-class metrics
    from collections import Counter
    class_names = {0: "No leakage", 1: "Genuine leakage", 2: "Weak leakage"}
    
    print("\nPer-class accuracy:")
    for class_id in [0, 1, 2]:
        class_correct = sum(1 for p, t in zip(all_predictions, all_labels) 
                          if t == class_id and p == t)
        class_total = sum(1 for t in all_labels if t == class_id)
        
        if class_total > 0:
            class_acc = 100. * class_correct / class_total
            print(f"  {class_names[class_id]}: {class_acc:.2f}% ({class_correct}/{class_total})")
    
    # Generate detailed predictions CSV
    output_csv = os.path.join(args.save_folder, f'test_predictions_seed{args.seed}.csv')
    
    print(f"\nGenerating detailed predictions CSV: {output_csv}")
    
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        
        # Write header
        writer.writerow([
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
        ])
        
        # Write predictions
        for sample_id, (pred, true_label, probs) in enumerate(zip(all_predictions, all_labels, all_probabilities)):
            # Get original data
            if sample_id < len(original_data):
                code_snippet = original_data[sample_id]['code_snippet']
                language = original_data[sample_id]['language']
            else:
                code_snippet = ""
                language = "unknown"
            
            # Calculate confidence score (max probability)
            confidence_score = max(probs)
            
            # Check if prediction is correct
            is_correct = (pred == true_label)
            
            writer.writerow([
                sample_id,
                code_snippet,
                language,
                true_label,
                pred,
                probs[0],
                probs[1],
                probs[2],
                confidence_score,
                is_correct
            ])
    
    print(f"✓ Test predictions saved: {output_csv}")
    
    # Print confusion matrix info
    print("\n" + "="*80)
    print("CONFUSION MATRIX SUMMARY")
    print("="*80)
    
    from metric import print_f_score, calculate_extended_metrics, print_extended_metrics
    
    print("\nPer-class metrics:")
    print_f_score(all_predictions, all_labels)
    
    print("\nOverall metrics:")
    metrics = calculate_extended_metrics(all_predictions, all_labels)
    print_extended_metrics(metrics)
    
    return accuracy, metrics

# -----------------------------
# Main training function
# -----------------------------
def main(args):
    # Set seed
    set_global_seed(args.seed)

    alphabet = string.printable
    print("="*80)
    print(f"TRAINING CREDENTIAL LEAKAGE DETECTION MODEL (SEED = {args.seed})")
    print("="*80)

    # Load datasets
    print("\nLoading datasets...")
    train_dataset = CredentialDataset(args.train_path, alphabet, args.max_length)
    val_dataset = CredentialDataset(args.val_path, alphabet, args.max_length)
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")

    # Class weights - SQRT method (same as proposed method for fair comparison)
    weights, num_class = train_dataset.get_class_weight(method='sqrt')
    print("\nClass distribution (train set) with SQRT weights:")
    class_names = {0: "No leakage", 1: "Genuine leakage", 2: "Weak leakage"}
    for i, (w, n) in enumerate(zip(weights, num_class)):
        print(f"  Class {i} ({class_names[i]}): {n} samples ({n/len(train_dataset)*100:.2f}%), weight: {w:.4f}")

    # Data loaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=args.shuffle, num_workers=args.num_workers,
                              drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers,
                            drop_last=False)

    # Model
    model = ContextModel(len(alphabet), args.max_length)
    if args.cuda:
        model = model.cuda()
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Loss function - FOCAL LOSS (same as proposed method for fair comparison)
    if args.class_weight:
        weight_tensor = torch.FloatTensor(weights)
        if args.cuda:
            weight_tensor = weight_tensor.cuda()
        criterion = FocalLoss(alpha=weight_tensor, gamma=2.0)
        print("\n" + "="*60)
        print("Using Focal Loss (gamma=2.0) with SQRT class weights")
        print("This matches the proposed hybrid method's training setup")
        print("="*60)
    else:
        criterion = FocalLoss(alpha=None, gamma=2.0)
        print("Using Focal Loss (gamma=2.0) without class weights")

    # Optimizer
    if args.optimizer == 'Adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    elif args.optimizer == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)
    else:
        raise ValueError(f"Unknown optimizer: {args.optimizer}")

    # Learning rate scheduler
    if args.dynamic_lr:
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=args.milestones, gamma=args.decay_factor)
        print(f"Using MultiStepLR: milestones={args.milestones}, gamma={args.decay_factor}")

    # Load checkpoint if continuing
    start_epoch, best_val_acc = 0, 0
    if args.continue_from:
        print(f"\nLoading checkpoint from {args.continue_from}")
        checkpoint = torch.load(args.continue_from, map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch = checkpoint['epoch']
        best_val_acc = checkpoint.get('best_val_acc', 0)
        print(f"Resuming from epoch {start_epoch}, best val acc: {best_val_acc:.2f}%")

    # Ensure save directory exists
    os.makedirs(args.save_folder, exist_ok=True)

    # ----------------- Training loop -----------------
    train_losses, train_accs, val_losses, val_accs = [], [], [], []

    for epoch in range(start_epoch, args.epochs):
        # Train
        train_loss, train_acc = train_epoch(epoch, model, optimizer, train_loader, criterion, args)
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        # Validate
        val_loss, val_acc = eval_model(model, val_loader, criterion, args)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print(f'\nEpoch {epoch}/{args.epochs-1}:')
        print(f'  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%')
        print(f'  Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%')

        # Scheduler step
        if args.dynamic_lr:
            scheduler.step()
            print(f'  Learning rate: {optimizer.param_groups[0]["lr"]:.6f}')

        # Save checkpoints
        is_best = val_acc > best_val_acc
        best_val_acc = max(val_acc, best_val_acc)

        if args.checkpoint and (epoch + 1) % args.save_interval == 0:
            checkpoint_path = os.path.join(args.save_folder, f'credential_model_epoch_{epoch}.pth.tar')
            save_checkpoint({
                'epoch': epoch + 1,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'train_loss': train_loss,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'val_acc': val_acc,
                'best_val_acc': best_val_acc
            }, checkpoint_path)
            print(f'  Checkpoint saved: {checkpoint_path}')

        if is_best:
            best_path = os.path.join(args.save_folder, f'credential_model_best_seed{args.seed}.pth.tar')
            save_checkpoint({
                'epoch': epoch + 1,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'train_loss': train_loss,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'val_acc': val_acc,
                'best_val_acc': best_val_acc
            }, best_path)
            print(f'  ★ Best model saved: {best_path} (Val Acc: {val_acc:.2f}%)')

    print("\n" + "="*80)
    print("TRAINING COMPLETE")
    print("="*80)
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Model saved to: {args.save_folder}")

    # Save training history
    if args.log_result:
        history_path = os.path.join(args.save_folder, f'training_history_seed{args.seed}.txt')
        with open(history_path, 'w') as f:
            f.write("Epoch,Train_Loss,Train_Acc,Val_Loss,Val_Acc\n")
            for i, (tl, ta, vl, va) in enumerate(zip(train_losses, train_accs, val_losses, val_accs)):
                f.write(f"{i},{tl:.6f},{ta:.4f},{vl:.6f},{va:.4f}\n")
        print(f"Training history saved to: {history_path}")

    # ----------------- Test Set Evaluation -----------------
    if args.test_path:
        print("\n" + "="*80)
        print("LOADING BEST MODEL FOR TEST EVALUATION")
        print("="*80)
        
        # Load best model
        best_model_path = os.path.join(args.save_folder, f'credential_model_best_seed{args.seed}.pth.tar')
        if os.path.exists(best_model_path):
            print(f"Loading best model from: {best_model_path}")
            checkpoint = torch.load(best_model_path, map_location='cpu', weights_only=False)
            model.load_state_dict(checkpoint['state_dict'])
            
            if args.cuda:
                model = model.cuda()
            
            # Evaluate on test set and generate predictions CSV
            test_acc, test_metrics = evaluate_test_set(model, args.test_path, alphabet, args.max_length, args)
            
            print("\n" + "="*80)
            print("ALL TASKS COMPLETE")
            print("="*80)
            print(f"✓ Training complete")
            print(f"✓ Best validation accuracy: {best_val_acc:.2f}%")
            print(f"✓ Test accuracy: {test_acc:.2f}%")
            print(f"✓ Test MCC: {test_metrics['overall_mcc']:.4f}")
            print(f"✓ Test predictions saved to: {args.save_folder}/test_predictions_seed{args.seed}.csv")
        else:
            print(f"Warning: Best model not found at {best_model_path}")
            print("Skipping test evaluation.")
    else:
        print("\nNo test path provided. Skipping test evaluation.")

# -----------------------------
# CLI interface
# -----------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Credential Leakage Detection Model')

    # ALL ARGUMENTS NOW HAVE DEFAULTS - NO NEED TO PASS ANYTHING
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED, help=f'Random seed [default: {DEFAULT_SEED}]')
    parser.add_argument('--task', type=str, default='context', choices=['password', 'context'])
    parser.add_argument('--train_path', type=str, default=DEFAULT_TRAIN_PATH, help='Path to training CSV')
    parser.add_argument('--val_path', type=str, default=DEFAULT_VAL_PATH, help='Path to validation CSV')
    parser.add_argument('--test_path', type=str, default=DEFAULT_TEST_PATH, help='Path to test CSV')
    parser.add_argument('--max_length', type=int, default=DEFAULT_MAX_LENGTH, help=f'Maximum sequence length [default: {DEFAULT_MAX_LENGTH}]')
    parser.add_argument('--lr', type=float, default=DEFAULT_LR)
    parser.add_argument('--epochs', type=int, default=DEFAULT_EPOCHS)
    parser.add_argument('--batch_size', type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument('--max_norm', type=int, default=400)
    parser.add_argument('--optimizer', type=str, default='Adam', choices=['Adam', 'SGD'])
    parser.add_argument('--class_weight', action='store_true', default=USE_CLASS_WEIGHT)
    parser.add_argument('--dynamic_lr', action='store_true', default=False)
    parser.add_argument('--milestones', nargs='+', type=int, default=[10, 20, 25])
    parser.add_argument('--decay_factor', type=float, default=0.5)
    parser.add_argument('--shuffle', action='store_true', default=True)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--cuda', action='store_true', default=USE_CUDA)
    parser.add_argument('--verbose', action='store_true', default=False)
    parser.add_argument('--log_interval', type=int, default=100)
    parser.add_argument('--continue_from', type=str, default='')
    parser.add_argument('--checkpoint', action='store_true', default=True)
    parser.add_argument('--save_folder', type=str, default=DEFAULT_SAVE_FOLDER)
    parser.add_argument('--save_interval', type=int, default=5)
    parser.add_argument('--log_result', action='store_true', default=True)

    args = parser.parse_args()

    if args.cuda and not torch.cuda.is_available():
        print("Warning: CUDA not available, using CPU")
        args.cuda = False

    main(args)