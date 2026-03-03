from termcolor import cprint, colored as c
import numpy as np
from sklearn.metrics import matthews_corrcoef, confusion_matrix, classification_report, f1_score
import matplotlib.pyplot as plt
import seaborn as sns


def inc(d, label):
    """Original PassFinder helper function"""
    if label in d:
        d[label] += 1
    else:
        d[label] = 1


def precision_recall(output, target):
    """Original PassFinder precision_recall calculation - unchanged"""
    assert len(output) == len(target), "output len: {} != target len: {}".format(len(output), len(target))
    labels = set(target)
    TP = {}
    TP_plus_FN = {}
    TP_plus_FP = {}

    for i in range(len(output)):
        inc(TP_plus_FN, target[i])
        inc(TP_plus_FP, output[i])
        if target[i] == output[i]:
            inc(TP, output[i])

    for label in labels:
        if label not in TP_plus_FN:
            TP_plus_FN[label] = 0
        if label not in TP_plus_FP:
            TP_plus_FP[label] = 0

    precision = {label: 0. if TP_plus_FP[label] == 0 else ((TP[label] if label in TP else 0) / float(TP_plus_FP[label]))
                 for label in labels}
    recall = {label: 0. if TP_plus_FN[label] == 0 else ((TP[label] if label in TP else 0) / float(TP_plus_FN[label]))
              for label in labels}

    return precision, recall, TP, TP_plus_FN, TP_plus_FP


def F_score(p, r):
    """Original PassFinder F-score calculation - unchanged"""
    f_scores = {
        label: None if p[label] == 0 and r[label] == 0 else (
            0 if p[label] == 0 or r[label] == 0 else 2 / (1 / p[label] + 1 / r[label]))
        for label in p
    }
    return f_scores


def print_f_score(output, target):
    """
    Original PassFinder print_f_score function adapted for 3 classes
    Core logic unchanged, only class names adapted
    """
    p, r, TP, TP_plus_FN, TP_plus_FP = precision_recall(output, target)
    f = F_score(p, r)
    
    # Class name mapping for credential detection (adapted from 2 to 3 classes)
    class_names = {0: "No leakage", 1: "Genuine leakage", 2: "Weak leakage"}
    
    # Original PassFinder printing style
    for label in sorted(f.keys()):
        class_name = class_names.get(label, f"Class {label}")
        
        cprint("Label: " + c(f"{label} ({class_name})", 'red') +
               "\tPrec: " + c("  {:.2f}".format(p[label] * 100)[-5:], 'green') + '%' +
               " ({:d}/{:d})".format((TP[label] if label in TP else 0), TP_plus_FP[label]).ljust(14) +
               "Recall: " + c("  {:.2f}".format((r[label] if label in r else 0) * 100)[-5:], 'green') + "%" +
               " ({:d}/{:d})".format((TP[label] if label in TP else 0), TP_plus_FN[label]).ljust(14) +
               "F-Score: " + (
                   "  N/A" if f[label] is None else (c("  {:.2f}".format(f[label] * 100)[-5:], "green") + "%"))
               )
    
    return p, r, f


def calculate_extended_metrics(output, target):
    """
    Calculate additional metrics requested:
    - Per-class: Precision, Recall, F1 (from PassFinder)
    - Overall: Accuracy, Macro-F1, Weighted-F1, MCC
    """
    p, r, TP, TP_plus_FN, TP_plus_FP = precision_recall(output, target)
    f = F_score(p, r)
    
    # Overall MCC
    overall_mcc = matthews_corrcoef(target, output)
    
    # Macro-averaged metrics (from PassFinder's per-class metrics)
    macro_precision = np.mean([p[label] for label in p.keys()])
    macro_recall = np.mean([r[label] for label in r.keys() if label in r])
    macro_f1 = np.mean([f[label] for label in f.keys() if f[label] is not None])
    
    # Weighted F1 (sklearn)
    weighted_f1 = f1_score(target, output, average='weighted')
    
    # Accuracy
    correct = sum(1 for i in range(len(output)) if output[i] == target[i])
    accuracy = correct / len(output)
    
    return {
        'per_class_precision': p,
        'per_class_recall': r,
        'per_class_f1': f,
        'accuracy': accuracy,
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'overall_mcc': overall_mcc
    }


def print_extended_metrics(metrics):
    """Print all requested metrics"""
    print("\n" + "="*80)
    print("OVERALL METRICS")
    print("="*80)
    accuracy = metrics["accuracy"] * 100
    macro_f1 = metrics["macro_f1"] * 100
    weighted_f1 = metrics["weighted_f1"] * 100
    overall_mcc = metrics["overall_mcc"]
    print(f"Accuracy:          {c(f'{accuracy:.2f}%', 'green')}")
    print(f"Macro-F1:          {c(f'{macro_f1:.2f}%', 'green')}")
    print(f"Weighted-F1:       {c(f'{weighted_f1:.2f}%', 'green')}")
    print(f"Overall MCC:       {c(f'{overall_mcc:.4f}', 'cyan')}")
    print("="*80)


def plot_confusion_matrix(output, target, title="Confusion Matrix", save_path=None):
    """
    Plot 3x3 confusion matrix heatmap
    """
    labels = sorted(set(target))
    class_names = {0: "No leakage", 1: "Genuine", 2: "Placeholder/Weak"}
    label_names = [class_names.get(label, str(label)) for label in labels]
    
    cm = confusion_matrix(target, output, labels=labels)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=label_names, yticklabels=label_names,
                cbar_kws={'label': 'Count'}, ax=ax, annot_kws={'size': 14})
    
    ax.set_xlabel('Predicted Label', fontsize=14, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=14, fontweight='bold')
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nConfusion matrix saved to: {save_path}")
    
    return fig


def print_classification_report(output, target):
    """Print sklearn's detailed classification report"""
    labels = sorted(set(target))
    class_names = {0: "No leakage", 1: "Genuine leakage", 2: "Placeholder/Weak leakage"}
    target_names = [class_names.get(label, str(label)) for label in labels]
    
    print("\n" + "="*80)
    print("DETAILED CLASSIFICATION REPORT")
    print("="*80)
    print(classification_report(target, output, labels=labels, target_names=target_names, digits=4))


def evaluate_model(output, target, model_name="PassFinder", save_confusion_matrix=None):
    """
    Complete evaluation for PassFinder reproduction
    
    Returns all requested metrics:
    - Per-class: Precision, Recall, F1-score
    - Overall: Accuracy, Macro-F1, Weighted-F1, MCC
    - Confusion Matrix visualization
    
    Usage:
        results = evaluate_model(predictions, true_labels, 
                                model_name="PassFinder",
                                save_confusion_matrix="confusion_matrix.png")
    """
    print("\n" + "="*80)
    print(f"EVALUATION: {model_name}")
    print("="*80)
    
    # PassFinder's original per-class metrics
    p, r, f = print_f_score(output, target)
    
    # Calculate extended metrics
    metrics = calculate_extended_metrics(output, target)
    
    # Print overall metrics
    print_extended_metrics(metrics)
    
    # Detailed classification report
    print_classification_report(output, target)
    
    # Plot confusion matrix
    fig = plot_confusion_matrix(output, target, 
                                title=f"Confusion Matrix - {model_name}",
                                save_path=save_confusion_matrix)
    plt.show()
    
    return metrics