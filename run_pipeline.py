"""
Master Pipeline Runner: Machine Learning based Pancreatic Tumor Detection using CT images
Executes:
  1. Synthetic CT Phantom Dataset generation (or loading from existing scans)
  2. 3-Step CT Preprocessing (HU Windowing -> Denoising -> CLAHE & Normalization)
  3. Feature Extraction & Baseline SVM Classifier training
  4. 2D CNN Deep Learning model training
  5. Comprehensive Performance Comparison (SVM vs CNN)
"""

import os
import sys
import json
import numpy as np

# Ensure root directory is on Python path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from src.dataset import generate_synthetic_dataset, load_dataset_from_directory, split_data
from src.svm_model import PancreaticSVMClassifier
from src.cnn_model import PancreaticCNNClassifier, TORCH_AVAILABLE
from src.evaluate import (
    compute_metrics, plot_comparison_metrics, plot_roc_curves, plot_confusion_matrices
)


def run():
    print("=" * 75)
    print(" PANCREATIC TUMOR DETECTION IN CT IMAGES: END-TO-END PIPELINE")
    print("=" * 75)

    base_data_dir = os.path.join(CURRENT_DIR, "data")
    models_dir = os.path.join(CURRENT_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)

    # 1. Dataset Verification & Generation
    tumor_raw = os.path.join(base_data_dir, "raw", "tumor")
    normal_raw = os.path.join(base_data_dir, "raw", "normal")
    has_tumor_files = os.path.exists(tumor_raw) and len(os.listdir(tumor_raw)) > 0
    has_normal_files = os.path.exists(normal_raw) and len(os.listdir(normal_raw)) > 0

    if not (has_tumor_files and has_normal_files):
        print("\n[Stage 1/5] No local CT dataset found. Generating realistic CT phantom benchmark...", flush=True)
        n_t, n_n = generate_synthetic_dataset(base_data_dir, n_samples_per_class=35, seed=42)
        print(f" -> Generated {n_t} Tumor CT slices and {n_n} Normal CT slices.", flush=True)
        print(f" -> Curated demo cases saved to: {os.path.join(base_data_dir, 'sample_demo')}", flush=True)
    else:
        print("\n[Stage 1/5] Found existing CT dataset in data/raw.", flush=True)

    # 2. Loading Dataset with 3-Step Preprocessing Pipeline
    print("\n[Stage 2/5] Executing 3-Step CT Image Preprocessing Pipeline on all slices...")
    print("   Step 1: Pancreatic HU Windowing (WL=40, WW=350 soft-tissue contrast)")
    print("   Step 2: Edge-Preserving Denoising (Bilateral filtering)")
    print("   Step 3: Contrast Enhancement (CLAHE 8x8) & Float Normalization [0, 1]")
    X, y, filenames = load_dataset_from_directory(base_data_dir, target_size=(224, 224))
    print(f" -> Total preprocessed slices: {len(X)} | Tumor: {np.sum(y == 1)}, Normal: {np.sum(y == 0)}")

    # Stratified Train / Val / Test split (65% train, 15% val, 20% test)
    splits = split_data(X, y, test_size=0.20, val_size=0.15, random_state=42)
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    X_test, y_test = splits["X_test"], splits["y_test"]
    print(f" -> Split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")

    # 3. Baseline SVM Classifier
    print("\n[Stage 3/5] Training Baseline Machine Learning Classifier (SVM)...")
    svm_classifier = PancreaticSVMClassifier(c_param=2.0, kernel="rbf")
    svm_classifier.train(X_train, y_train, X_val, y_val)
    svm_save_path = os.path.join(models_dir, "svm_model.joblib")
    svm_classifier.save(svm_save_path)

    # 4. Deep Learning 2D CNN Model
    print("\n[Stage 4/5] Training Deep Learning 2D CNN Model...")
    if not TORCH_AVAILABLE:
        print(" [Warning] PyTorch is not yet available in current environment. Please install torch.")
        return

    cnn_classifier = PancreaticCNNClassifier()
    cnn_classifier.train(X_train, y_train, X_val, y_val, epochs=12, batch_size=8, lr=0.001)
    cnn_save_path = os.path.join(models_dir, "cnn_model.pt")
    cnn_classifier.save(cnn_save_path)

    # 5. Comparative Evaluation on Held-Out Test Set
    print("\n[Stage 5/5] Comparative Evaluation (Baseline SVM vs. 2D CNN) on Held-Out Test Set...")
    # SVM Predictions
    svm_preds, svm_probs = svm_classifier.predict_batch(X_test)
    svm_tumor_probs = svm_probs[:, 1]
    svm_metrics = compute_metrics(y_test, svm_preds, svm_tumor_probs)

    # CNN Predictions
    cnn_preds, cnn_probs = cnn_classifier.predict_batch(X_test)
    cnn_tumor_probs = cnn_probs[:, 1]
    cnn_metrics = compute_metrics(y_test, cnn_preds, cnn_tumor_probs)

    # Display comparison table
    print("\n" + "=" * 65)
    print("      PERFORMANCE COMPARISON: BASELINE SVM vs. 2D CNN")
    print("=" * 65)
    print(f"{'Metric':<25} | {'Baseline SVM':<16} | {'2D CNN':<16}")
    print("-" * 65)
    print(f"{'Accuracy':<25} | {svm_metrics['accuracy'] * 100:>14.2f}% | {cnn_metrics['accuracy'] * 100:>14.2f}%")
    print(f"{'Precision (PPV)':<25} | {svm_metrics['precision'] * 100:>14.2f}% | {cnn_metrics['precision'] * 100:>14.2f}%")
    print(f"{'Sensitivity / Recall':<25} | {svm_metrics['sensitivity'] * 100:>14.2f}% | {cnn_metrics['sensitivity'] * 100:>14.2f}%")
    print(f"{'Specificity (TNR)':<25} | {svm_metrics['specificity'] * 100:>14.2f}% | {cnn_metrics['specificity'] * 100:>14.2f}%")
    print(f"{'F1-Score':<25} | {svm_metrics['f1_score'] * 100:>14.2f}% | {cnn_metrics['f1_score'] * 100:>14.2f}%")
    print(f"{'ROC-AUC':<25} | {svm_metrics['auc']:>15.3f} | {cnn_metrics['auc']:>15.3f}")
    print("=" * 65)

    # Save visual charts
    plot_comparison_metrics(
        svm_metrics, cnn_metrics, os.path.join(models_dir, "metrics_comparison.png")
    )
    plot_roc_curves(
        y_test, svm_tumor_probs, cnn_tumor_probs, os.path.join(models_dir, "roc_curve.png")
    )
    plot_confusion_matrices(
        y_test, svm_preds, cnn_preds, os.path.join(models_dir, "confusion_matrices.png")
    )

    # Save JSON summary
    results_payload = {
        "dataset_size": len(X),
        "test_size": len(X_test),
        "svm_metrics": svm_metrics,
        "cnn_metrics": cnn_metrics
    }
    with open(os.path.join(models_dir, "evaluation_results.json"), "w") as f:
        json.dump(results_payload, f, indent=2)

    print("\nSaved artifacts:")
    print(f" -> Comparison Chart:     {os.path.join(models_dir, 'metrics_comparison.png')}")
    print(f" -> ROC Curves:           {os.path.join(models_dir, 'roc_curve.png')}")
    print(f" -> Confusion Matrices:   {os.path.join(models_dir, 'confusion_matrices.png')}")
    print(f" -> Evaluation Summary:   {os.path.join(models_dir, 'evaluation_results.json')}")
    print("\nPipeline execution complete! You can now launch the Streamlit app:")
    print("   python -m streamlit run app.py")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Pancreatic Tumor Detection Pipeline")
    parser.add_argument("--e10", action="store_true", help="Also run the fair E1-E10 per-technique SVM/CNN evaluation (saves separate *_10 files)")
    args = parser.parse_args()
    if args.e10:
        from run_objective1_experiments import run_objective1_10_experiments
        run_objective1_10_experiments(train_cnn=True)
    else:
        run()
