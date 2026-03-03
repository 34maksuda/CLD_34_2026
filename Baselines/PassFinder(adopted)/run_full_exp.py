import os
import sys
import torch
import random
import numpy as np
import pandas as pd

# =============================================================================
# SEED LIST – RUN FULL EXPERIMENT FOR EACH OF THESE SEEDS
# =============================================================================
SEED_LIST = [42]

# =============================================================================
# PATH CONFIGURATION - MUST MATCH train.py!
# =============================================================================
TRAIN_CSV = "/CLD/CCLD_Final/Dataset/outputs/Dataset_splits/train.csv"
VAL_CSV = "/CLD/CCLD_Final/Dataset/outputs/Dataset_splits/val.csv"
TEST_CSV = "/CLD/CCLD_Final/Dataset/outputs/Dataset_splits/test.csv"
MODEL_DIR = "/CLD/CCLD_Final/Passfinder_Focal/models_credential"

# =============================================================================
# TRAINING CONFIGURATION
# =============================================================================
MAX_LENGTH = 800
BATCH_SIZE = 128
EPOCHS = 32
LEARNING_RATE = 0.0001
USE_CLASS_WEIGHT = True
NUM_WORKERS = 2

# =============================================================================
# Helper for setting seeds
# =============================================================================
def set_global_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# =============================================================================
# Logging helper
# =============================================================================
def log_print(message, log_file):
    print(message)
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(message + '\n')

# =============================================================================
# Train and Evaluate (calls train.py which does both)
# =============================================================================
def train_and_evaluate(log_file, seed, save_folder):
    log_print("\n" + "="*80, log_file)
    log_print(f"TRAINING AND EVALUATING MODEL (SEED = {seed})", log_file)
    log_print("="*80, log_file)

    set_global_seed(seed)
    
    # Import train.py's main function
    from train import main as train_main
    import argparse

    os.makedirs(save_folder, exist_ok=True)

    # Verify files exist
    log_print(f"\nVerifying input files:", log_file)
    for label, path in [("Train", TRAIN_CSV), ("Val", VAL_CSV), ("Test", TEST_CSV)]:
        if os.path.exists(path):
            log_print(f"  ✓ {label}: {path}", log_file)
        else:
            log_print(f"  ✗ {label}: NOT FOUND - {path}", log_file)
            raise FileNotFoundError(f"{label} file not found: {path}")

    log_print(f"\nConfiguration:", log_file)
    log_print(f"  Save folder: {save_folder}", log_file)
    log_print(f"  Max length: {MAX_LENGTH}", log_file)
    log_print(f"  Batch size: {BATCH_SIZE}", log_file)
    log_print(f"  Epochs: {EPOCHS}", log_file)
    log_print(f"  Learning rate: {LEARNING_RATE}", log_file)
    log_print(f"  Class weight: {USE_CLASS_WEIGHT}", log_file)
    log_print(f"  CUDA available: {torch.cuda.is_available()}", log_file)

    # Create arguments namespace for train.py
    args = argparse.Namespace(
        seed=seed,
        task='context',
        train_path=TRAIN_CSV,
        val_path=VAL_CSV,
        test_path=TEST_CSV,  # train.py will automatically evaluate on test!
        max_length=MAX_LENGTH,
        lr=LEARNING_RATE,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        max_norm=400,
        optimizer='Adam',
        class_weight=USE_CLASS_WEIGHT,
        dynamic_lr=False,
        milestones=[10, 20, 25],
        decay_factor=0.5,
        shuffle=True,
        dropout=0.5,
        num_workers=NUM_WORKERS,
        cuda=torch.cuda.is_available(),
        verbose=False,
        log_interval=100,
        continue_from='',
        checkpoint=True,
        save_folder=save_folder,
        save_interval=5,
        log_result=True
    )

    log_print(f"\nStarting training with seed {seed}...", log_file)
    log_print("(This will train the model AND evaluate on test set automatically)", log_file)
    
    # Redirect stdout to capture training output
    original_stdout = sys.stdout
    
    # Create a tee-like object that writes to both console and log file
    class TeeOutput:
        def __init__(self, *files):
            self.files = files
        def write(self, obj):
            for f in self.files:
                f.write(obj)
                f.flush()
        def flush(self):
            for f in self.files:
                f.flush()
    
    log_handle = open(log_file, 'a', encoding='utf-8')
    sys.stdout = TeeOutput(original_stdout, log_handle)
    
    try:
        # This will train AND evaluate on test (including generating test_predictions.csv)
        train_main(args)
    finally:
        sys.stdout = original_stdout
        log_handle.close()
    
    log_print(f"\n✓ Training and evaluation complete for seed {seed}", log_file)
    
    # Check if outputs were created
    model_path = os.path.join(save_folder, f'credential_model_best_seed{seed}.pth.tar')
    pred_csv = os.path.join(save_folder, f'test_predictions_seed{seed}.csv')
    history_path = os.path.join(save_folder, f'training_history_seed{seed}.txt')
    
    log_print("\nGenerated files:", log_file)
    if os.path.exists(model_path):
        log_print(f"  ✓ Model: {os.path.basename(model_path)}", log_file)
    else:
        log_print(f"  ✗ Model not found: {model_path}", log_file)
    
    if os.path.exists(pred_csv):
        log_print(f"  ✓ Predictions CSV: {os.path.basename(pred_csv)}", log_file)
    else:
        log_print(f"  ✗ Predictions CSV not found: {pred_csv}", log_file)
    
    if os.path.exists(history_path):
        log_print(f"  ✓ Training history: {os.path.basename(history_path)}", log_file)
    else:
        log_print(f"  ✗ Training history not found: {history_path}", log_file)

# =============================================================================
# MAIN MULTI-SEED LOOP
# =============================================================================
def main_multi_seed():
    print("\n" + "="*100)
    print(" PASSFINDER - MULTI-SEED EXPERIMENT")
    print("="*100)
    print(f"\nSeeds to run: {SEED_LIST}")
    print(f"Total experiments: {len(SEED_LIST)}")
    print(f"\nInput files:")
    print(f"  Train: {TRAIN_CSV}")
    print(f"  Val:   {VAL_CSV}")
    print(f"  Test:  {TEST_CSV}")
    print(f"\nOutput directory: {MODEL_DIR}")
    print(f"\nConfiguration:")
    print(f"  Max length: {MAX_LENGTH}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Learning rate: {LEARNING_RATE}")
    print(f"  Class weight: {USE_CLASS_WEIGHT}")
    print("\n" + "="*100)
    
    # Verify input files exist before starting
    print("\nVerifying input files...")
    all_files_exist = True
    for label, path in [("Train", TRAIN_CSV), ("Val", VAL_CSV), ("Test", TEST_CSV)]:
        if os.path.exists(path):
            print(f"  ✓ {label}: Found")
        else:
            print(f"  ✗ {label}: NOT FOUND - {path}")
            all_files_exist = False
    
    if not all_files_exist:
        print("\n✗ ERROR: Some input files are missing. Please check paths and try again.")
        return
    
    # Confirm before starting
    print("\n" + "="*100)
    response = input("\nPress Enter to start all experiments (or Ctrl+C to cancel)...")
    
    # Create main output directory
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # Create summary file
    summary_file = os.path.join(MODEL_DIR, "all_seeds_summary.txt")
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("PASSFINDER MULTI-SEED EXPERIMENT SUMMARY\n")
        f.write("="*80 + "\n")
        f.write(f"Seeds: {SEED_LIST}\n")
        f.write(f"Epochs: {EPOCHS}\n")
        f.write(f"Max length: {MAX_LENGTH}\n")
        f.write(f"Batch size: {BATCH_SIZE}\n")
        f.write(f"Train CSV: {TRAIN_CSV}\n")
        f.write(f"Val CSV: {VAL_CSV}\n")
        f.write(f"Test CSV: {TEST_CSV}\n")
        f.write("="*80 + "\n\n")
    
    results_summary = []
    
    for idx, seed in enumerate(SEED_LIST, 1):
        print("\n" + "="*100)
        print(f" EXPERIMENT {idx}/{len(SEED_LIST)}: SEED = {seed}")
        print("="*100)

        # Seed-specific paths
        seed_log_dir = os.path.join(MODEL_DIR, f"seed_{seed}")
        os.makedirs(seed_log_dir, exist_ok=True)
        log_file = os.path.join(seed_log_dir, f"experiment_log_seed{seed}.txt")

        # Initialize log file
        with open(log_file, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write(f"PASSFINDER EXPERIMENT - SEED {seed}\n")
            f.write(f"Started: {pd.Timestamp.now()}\n")
            f.write("="*80 + "\n")

        try:
            # Train model and evaluate (train.py does both!)
            train_and_evaluate(log_file, seed, seed_log_dir)

            # Read test results from the predictions CSV
            pred_csv = os.path.join(seed_log_dir, f'test_predictions_seed{seed}.csv')
            if os.path.exists(pred_csv):
                df = pd.read_csv(pred_csv)
                accuracy = (df['correct'].sum() / len(df)) * 100
                
                log_print(f"\n" + "="*80, log_file)
                log_print(f"SEED {seed} COMPLETE", log_file)
                log_print("="*80, log_file)
                log_print(f"Test Accuracy: {accuracy:.2f}%", log_file)
                log_print(f"Test samples: {len(df)}", log_file)
                log_print(f"Predictions saved to: {pred_csv}", log_file)
                
                results_summary.append({
                    'seed': seed,
                    'accuracy': accuracy,
                    'test_samples': len(df),
                    'status': 'SUCCESS'
                })
                
                print(f"\n✓ Seed {seed} finished. Test Accuracy = {accuracy:.2f}%")
            else:
                log_print(f"\nWarning: Predictions CSV not found for seed {seed}", log_file)
                results_summary.append({
                    'seed': seed,
                    'accuracy': None,
                    'test_samples': None,
                    'status': 'FAILED - No predictions CSV'
                })
                print(f"\n✗ Seed {seed} failed - no predictions CSV generated")

        except Exception as e:
            error_msg = f"ERROR in seed {seed}: {str(e)}"
            log_print(f"\n{error_msg}", log_file)
            print(f"\n✗ {error_msg}")
            results_summary.append({
                'seed': seed,
                'accuracy': None,
                'test_samples': None,
                'status': f'FAILED - {str(e)}'
            })
            import traceback
            traceback.print_exc()
        
        print(f"\nLog file: {log_file}")
        print(f"Progress: {idx}/{len(SEED_LIST)} experiments complete")

    # Write final summary
    print("\n" + "="*100)
    print(" ALL EXPERIMENTS COMPLETE")
    print("="*100)
    
    with open(summary_file, 'a', encoding='utf-8') as f:
        f.write("\n" + "="*80 + "\n")
        f.write("RESULTS SUMMARY\n")
        f.write("="*80 + "\n\n")
        
        for result in results_summary:
            f.write(f"Seed {result['seed']}:\n")
            f.write(f"  Status: {result['status']}\n")
            if result['accuracy'] is not None:
                f.write(f"  Test Accuracy: {result['accuracy']:.2f}%\n")
                f.write(f"  Test Samples: {result['test_samples']}\n")
            f.write("\n")
        
        # Calculate statistics if we have results
        successful_results = [r for r in results_summary if r['accuracy'] is not None]
        if successful_results:
            accuracies = [r['accuracy'] for r in successful_results]
            f.write("="*80 + "\n")
            f.write("OVERALL STATISTICS\n")
            f.write("="*80 + "\n")
            f.write(f"Successful runs: {len(successful_results)}/{len(SEED_LIST)}\n")
            f.write(f"Mean accuracy: {np.mean(accuracies):.2f}%\n")
            f.write(f"Std accuracy: {np.std(accuracies):.2f}%\n")
            f.write(f"Min accuracy: {np.min(accuracies):.2f}%\n")
            f.write(f"Max accuracy: {np.max(accuracies):.2f}%\n")
    
    print(f"\n✓ Summary saved to: {summary_file}")
    print("\nResults by seed:")
    for result in results_summary:
        status_symbol = "✓" if result['status'] == 'SUCCESS' else "✗"
        acc_str = f"{result['accuracy']:.2f}%" if result['accuracy'] is not None else "N/A"
        print(f"  {status_symbol} Seed {result['seed']}: {acc_str} - {result['status']}")
    
    # Print statistics
    successful_results = [r for r in results_summary if r['accuracy'] is not None]
    if successful_results:
        accuracies = [r['accuracy'] for r in successful_results]
        print(f"\n📊 Overall Statistics:")
        print(f"  Successful runs: {len(successful_results)}/{len(SEED_LIST)}")
        print(f"  Mean accuracy: {np.mean(accuracies):.2f}% ± {np.std(accuracies):.2f}%")
        print(f"  Range: {np.min(accuracies):.2f}% - {np.max(accuracies):.2f}%")

# =============================================================================
# ENTRY POINT
# =============================================================================
if __name__ == '__main__':
    main_multi_seed()