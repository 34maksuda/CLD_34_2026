import torch
import string
import csv
from tqdm import tqdm
from sklearn.metrics import matthews_corrcoef


def char_to_index(character, alphabet):
    """Get index of character in alphabet"""
    return alphabet.find(character)


def one_hot_encode(seq, alphabet, max_length=800):
    """
    One-hot encode sequence - MUST match dataset.py encoding exactly
    CRITICAL FIX: Removed [::-1] reversal to match fixed dataset.py
    """
    X = torch.zeros(len(alphabet), max_length)
    for index_char, char in enumerate(seq):  # FIXED - no reversal
        if index_char >= max_length:
            break
        if char_to_index(char, alphabet) != -1:
            X[char_to_index(char, alphabet)][index_char] = 1.0
    return X


def predict(text, model, max_length, alphabet, cuda=False):
    """Basic prediction function for 3-class credential detection"""
    assert isinstance(text, str)
    with torch.no_grad():
        model.eval()
        x = one_hot_encode(text, alphabet, max_length)
        x = torch.unsqueeze(x, 0)
        if cuda:
            x = x.cuda()
        output = model(x)
        _, predicted = torch.max(output, 1)
        return predicted, torch.exp(output)


def predict_finetuned(text, model, max_length, alphabet, cuda=False):
    """
    Fine-tuned prediction with custom logic for 3-class credential detection
    Uses 0.2 threshold following original PassFinder approach
    """
    assert isinstance(text, str)
    with torch.no_grad():
        model.eval()
        x = one_hot_encode(text, alphabet, max_length)
        x = torch.unsqueeze(x, 0)
        if cuda:
            x = x.cuda()
        output = model(x)
        prob = torch.exp(output)[0]
        
        # Original PassFinder threshold logic
        # Class 0: No leakage, Class 1: Genuine leakage, Class 2: Weak leakage
        if prob[0] > 0.2:  # Same threshold as original PassFinder
            pred = 0
        else:
            # Between Genuine and weak leakage, choose the higher probability
            if prob[1] > prob[2]:
                pred = 1  # Genuine leakage
            else:
                pred = 2  # Weak leakage
        
        return pred, prob


def predict_single_text_direct(text, model, alphabet, max_length=800, cuda=False):
    """Direct prediction without loading model (model already loaded)"""
    assert isinstance(text, str)
    with torch.no_grad():
        model.eval()
        x = one_hot_encode(text, alphabet, max_length)
        x = torch.unsqueeze(x, 0)
        if cuda:
            x = x.cuda()
        output = model(x)
        prob = torch.exp(output)[0]
        predicted_class = torch.argmax(prob).item()
        return predicted_class, prob.cpu().numpy()


def check_bad_strings(s):
    """Check if string contains non-printable characters"""
    printable = string.printable
    for i in s:
        if i not in printable:
            return True
    return False


def predict_csv(csv_path, model, max_length, alphabet, cuda=False, output_path=None):
    """
    Predict on CSV file with code_snippets, labels, languages format
    Matches the format from make_data.py
    """
    predictions = []
    probabilities = []
    actual_labels = []
    languages = []
    code_snippets = []
    
    # Read CSV file
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(line.replace('\0', '') for line in f)
        header = next(reader)  # Skip header: code_snippets, labels, languages
        rows = list(reader)
        
    print(f"Processing {len(rows)} samples...")
    
    # Process each row
    for row in tqdm(rows, desc="Predicting"):
        if len(row) < 3:
            continue
            
        code_snippet, label, language = row[0], int(row[1]), row[2].lower()
        
        # Skip if contains non-printable characters (matches dataset.py)
        if check_bad_strings(code_snippet):
            continue
        
        # Truncate if too long (matches dataset.py)
        if len(code_snippet) > max_length:
            code_snippet = code_snippet[:max_length]
        
        # Make prediction
        pred, prob = predict(code_snippet, model, max_length, alphabet, cuda)
        
        predictions.append(pred.item())
        probabilities.append(prob[0].cpu().numpy())
        actual_labels.append(label)
        languages.append(language)
        code_snippets.append(code_snippet)
    
    # Save results if output path provided
    if output_path:
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['code_snippet', 'actual_label', 'predicted_label', 
                           'prob_no_leak', 'prob_Genuine_leak', 'prob_weak_leak', 'language'])
            
            for i in range(len(predictions)):
                writer.writerow([
                    code_snippets[i],
                    actual_labels[i],
                    predictions[i],
                    probabilities[i][0],
                    probabilities[i][1],
                    probabilities[i][2],
                    languages[i]
                ])
    
    return predictions, probabilities, actual_labels, languages


def predict_csv_finetuned(csv_path, model, max_length, alphabet, cuda=False, output_path=None):
    """Predict on CSV file using fine-tuned logic"""
    predictions = []
    probabilities = []
    actual_labels = []
    languages = []
    code_snippets = []
    
    # Read CSV file
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(line.replace('\0', '') for line in f)
        header = next(reader)
        rows = list(reader)
        
    print(f"Processing {len(rows)} samples with fine-tuned logic...")
    
    # Process each row
    for row in tqdm(rows, desc="Predicting"):
        if len(row) < 3:
            continue
            
        code_snippet, label, language = row[0], int(row[1]), row[2].lower()
        
        if check_bad_strings(code_snippet):
            continue
        
        if len(code_snippet) > max_length:
            code_snippet = code_snippet[:max_length]
        
        # Make prediction using fine-tuned logic
        pred, prob = predict_finetuned(code_snippet, model, max_length, alphabet, cuda)
        
        predictions.append(pred)
        probabilities.append(prob.cpu().numpy())
        actual_labels.append(label)
        languages.append(language)
        code_snippets.append(code_snippet)
    
    # Save results if output path provided
    if output_path:
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['code_snippet', 'actual_label', 'predicted_label', 
                           'prob_no_leak', 'prob_genuine_leak', 'prob_weak_leak', 'language'])
            
            for i in range(len(predictions)):
                writer.writerow([
                    code_snippets[i],
                    actual_labels[i],
                    predictions[i],
                    probabilities[i][0],
                    probabilities[i][1],
                    probabilities[i][2],
                    languages[i]
                ])
    
    return predictions, probabilities, actual_labels, languages


def calculate_mcc(predictions, actual_labels):
    """Calculate Matthews Correlation Coefficient"""
    return matthews_corrcoef(actual_labels, predictions)


def calculate_per_class_mcc(predictions, actual_labels):
    """Calculate MCC for each class using one-vs-rest approach"""
    labels = sorted(set(actual_labels))
    per_class_mcc = {}
    
    for label in labels:
        # Convert to binary classification: current class vs rest
        binary_target = [1 if t == label else 0 for t in actual_labels]
        binary_predictions = [1 if p == label else 0 for p in predictions]
        
        mcc = matthews_corrcoef(binary_target, binary_predictions)
        per_class_mcc[label] = mcc
    
    return per_class_mcc


def evaluate_predictions(predictions, actual_labels, languages=None):
    """Evaluate predictions and print comprehensive metrics"""
    from collections import Counter
    
    correct = sum(1 for p, a in zip(predictions, actual_labels) if p == a)
    total = len(predictions)
    accuracy = correct / total
    
    print(f"\n{'='*80}")
    print("EVALUATION RESULTS")
    print('='*80)
    print(f"Total samples: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Overall accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Calculate MCC scores
    overall_mcc = calculate_mcc(predictions, actual_labels)
    per_class_mcc = calculate_per_class_mcc(predictions, actual_labels)
    
    print(f"\nOverall MCC: {overall_mcc:.4f}")
    
    # MCC interpretation
    if overall_mcc >= 0.9:
        mcc_interp = "Excellent"
    elif overall_mcc >= 0.7:
        mcc_interp = "Strong"
    elif overall_mcc >= 0.5:
        mcc_interp = "Moderate"
    elif overall_mcc >= 0.3:
        mcc_interp = "Weak"
    elif overall_mcc >= 0.1:
        mcc_interp = "Very weak"
    else:
        mcc_interp = "No correlation"
    print(f"MCC Interpretation: {mcc_interp} correlation")
    
    # Per-class metrics
    print(f"\n{'='*80}")
    print("PER-CLASS METRICS")
    print('='*80)
    class_names = {0: "No leakage", 1: "Genuine leakage", 2: "Weak leakage"}
    
    for class_id in [0, 1, 2]:
        class_correct = sum(1 for p, a in zip(predictions, actual_labels) 
                          if a == class_id and p == a)
        class_total = sum(1 for a in actual_labels if a == class_id)
        
        if class_total > 0:
            class_acc = class_correct / class_total
            class_mcc = per_class_mcc.get(class_id, 0.0)
            print(f"\n{class_names[class_id]}:")
            print(f"  Accuracy: {class_acc:.4f} ({class_correct}/{class_total})")
            print(f"  MCC: {class_mcc:.4f}")
    
    # Confusion information
    print(f"\n{'='*80}")
    print("PREDICTION DISTRIBUTION")
    print('='*80)
    pred_dist = Counter(predictions)
    actual_dist = Counter(actual_labels)
    
    for class_id in [0, 1, 2]:
        print(f"{class_names[class_id]}:")
        print(f"  Predicted: {pred_dist.get(class_id, 0)}")
        print(f"  Actual: {actual_dist.get(class_id, 0)}")
    
    # Per-language accuracy if languages provided
    if languages:
        print(f"\n{'='*80}")
        print("PER-LANGUAGE ACCURACY")
        print('='*80)
        lang_stats = {}
        
        for p, a, l in zip(predictions, actual_labels, languages):
            if l not in lang_stats:
                lang_stats[l] = {'correct': 0, 'total': 0}
            lang_stats[l]['total'] += 1
            if p == a:
                lang_stats[l]['correct'] += 1
        
        for lang, stats in sorted(lang_stats.items()):
            if stats['total'] > 0:
                acc = stats['correct'] / stats['total']
                print(f"  {lang}: {acc:.4f} ({stats['correct']}/{stats['total']})")


def predict_single_text(text, model_path, alphabet, max_length=800, cuda=False, use_finetuned=False):
    """Predict on a single text string by loading model from checkpoint"""
    from model import ContextModel
    
    # Load model from checkpoint
    checkpoint = torch.load(model_path, map_location='cpu')
    model = ContextModel(len(alphabet))
    model.load_state_dict(checkpoint['state_dict'])
    
    if cuda and torch.cuda.is_available():
        model = model.cuda()
    
    # Make prediction
    if use_finetuned:
        pred, prob = predict_finetuned(text, model, max_length, alphabet, cuda)
    else:
        pred, prob = predict(text, model, max_length, alphabet, cuda)
        pred = pred.item()
        prob = prob[0].cpu().numpy()
    
    # Class names
    class_names = {0: "No leakage", 1: "Genuine leakage", 2: "Weak leakage"}
    
    print(f"\nText: {text[:100]}...")
    print(f"Prediction: {pred} ({class_names[pred]})")
    print(f"Probabilities:")
    print(f"  No leakage: {prob[0]:.4f}")
    print(f"  Genuine leakage: {prob[1]:.4f}")
    print(f"  Weak leakage: {prob[2]:.4f}")
    
    return pred, prob


# Example usage
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Predict credential leakage in code')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--test_csv', type=str, required=True,
                       help='Path to test CSV file')
    parser.add_argument('--output_path', type=str, default=None,
                       help='Path to save prediction results')
    parser.add_argument('--cuda', action='store_true', default=False,
                       help='Use GPU if available')
    parser.add_argument('--finetuned', action='store_true', default=False,
                       help='Use fine-tuned prediction logic')
    parser.add_argument('--max_length', type=int, default=800,
                       help='Maximum sequence length')
    
    args = parser.parse_args()
    
    # Setup
    alphabet = string.printable
    
    print("="*80)
    print("CREDENTIAL LEAKAGE DETECTION - INFERENCE")
    print("="*80)
    print(f"Model: {args.model_path}")
    print(f"Test data: {args.test_csv}")
    print(f"Max length: {args.max_length}")
    print(f"Using GPU: {args.cuda and torch.cuda.is_available()}")
    print(f"Fine-tuned logic: {args.finetuned}")
    
    # Load model
    from model import ContextModel
    checkpoint = torch.load(args.model_path, map_location='cpu', weights_only=False)
    model = ContextModel(len(alphabet))
    model.load_state_dict(checkpoint['state_dict'])
    
    if args.cuda and torch.cuda.is_available():
        model = model.cuda()
        print(f"GPU: {torch.cuda.get_device_name()}")
    
    # Make predictions
    if args.finetuned:
        predictions, probabilities, actual_labels, languages = predict_csv_finetuned(
            args.test_csv, model, args.max_length, alphabet,
            cuda=args.cuda and torch.cuda.is_available(),
            output_path=args.output_path
        )
    else:
        predictions, probabilities, actual_labels, languages = predict_csv(
            args.test_csv, model, args.max_length, alphabet,
            cuda=args.cuda and torch.cuda.is_available(),
            output_path=args.output_path
        )
    
    # Evaluate
    evaluate_predictions(predictions, actual_labels, languages)
    
    # Use metric.py functions for comprehensive evaluation
    print("\n" + "="*80)
    print("DETAILED METRICS (from metric.py)")
    print("="*80)
    
    from metric import print_f_score, calculate_extended_metrics, print_extended_metrics
    print_f_score(predictions, actual_labels)
    
    metrics = calculate_extended_metrics(predictions, actual_labels)
    print_extended_metrics(metrics)
    
    if args.output_path:
        print(f"\nPredictions saved to: {args.output_path}")