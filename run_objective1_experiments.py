"""
Master Script: Objective 1 - Controlled Preprocessing Ablation Study (E1 to E7)
Conference Paper: "An Adaptive Image Preprocessing Framework for Pancreatic CT Image Analysis"

Executes:
  1. Image Quality Assessment (Contrast, SNR, Entropy, Edge Preservation Index) across E1-E7
  2. Downstream Classification Evaluation (Accuracy, Sensitivity, Specificity, F1, ROC-AUC)
  3. Publication-quality comparative plots and JSON summary export
"""

import os
import sys
import json
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from src.preprocessing import EXPERIMENTS_REGISTRY
from src.image_quality import evaluate_image_quality
from src.feature_extraction import extract_radiomic_features
from src.dataset import generate_conference_dataset, load_conference_split


def run_objective1_experiments():
    print("=" * 80)
    print(" OBJECTIVE 1: CONTROLLED PREPROCESSING ABLATION STUDY (E1 - E7)")
    print(" Conference: 'An Adaptive Image Preprocessing Framework for Pancreatic CT Image Analysis'")
    print("=" * 80)

    base_dir = CURRENT_DIR
    ds_root = os.path.join(base_dir, "pancreatic_ct", "DATASET")
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    # 1. Verify / Generate Conference Dataset
    test_normal = os.path.join(ds_root, "test", "test", "normal")
    if not os.path.exists(test_normal) or len(os.listdir(test_normal)) == 0:
        print("[Dataset] Initializing conference dataset structure (train/train & test/test)...")
        generate_conference_dataset(base_dir, n_train_per_class=40, n_test_per_class=15)
        print(" -> Dataset successfully partitioned.")
    else:
        print("[Dataset] Found existing conference dataset structure in pancreatic_ct/DATASET.")

    # Load raw reference test images for IQA edge preservation comparison
    raw_test_imgs = []
    for split_sub in ["normal", "pancreatic_tumor"]:
        p_dir = os.path.join(ds_root, "test", "test", split_sub)
        for f in sorted(os.listdir(p_dir))[:15]:
            img = cv2.imread(os.path.join(p_dir, f), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                raw_test_imgs.append(img)

    experiment_keys = ["E1", "E2", "E3", "E4", "E5", "E6", "E7"]
    results = {}

    print("\nRunning controlled evaluation across 7 experiments...")
    print("-" * 80)
    print(f"{'Exp':<4} | {'Method Description':<34} | {'Contrast':<8} | {'SNR (dB)':<8} | {'Entropy':<7} | {'EPI':<6} | {'Test Acc':<8}")
    print("-" * 80)

    for exp_id in experiment_keys:
        exp_info = EXPERIMENTS_REGISTRY[exp_id]
        exp_name = exp_info["name"]
        prep_fn = exp_info["func"]

        # --- A. Image Quality Assessment (IQA) ---
        iqa_contrasts = []
        iqa_snrs = []
        iqa_entropies = []
        iqa_epis = []

        for ref_img in raw_test_imgs:
            proc_uint8, _ = prep_fn(ref_img, target_size=(224, 224))
            metrics = evaluate_image_quality(proc_uint8, ref_img)
            iqa_contrasts.append(metrics["contrast_rms"])
            iqa_snrs.append(metrics["snr_db"])
            iqa_entropies.append(metrics["entropy"])
            iqa_epis.append(metrics["edge_preservation_index"])

        avg_contrast = float(np.mean(iqa_contrasts))
        avg_snr = float(np.mean(iqa_snrs))
        avg_entropy = float(np.mean(iqa_entropies))
        avg_epi = float(np.mean(iqa_epis))

        # --- B. Downstream Classification (Controlled Data Split & Fixed Seed) ---
        X_train_norm, y_train, _ = load_conference_split(base_dir, split="train", exp_key=exp_id)
        X_test_norm, y_test, _ = load_conference_split(base_dir, split="test", exp_key=exp_id)

        # Extract radiomic features under identical feature extraction
        X_tr_feats = np.array([extract_radiomic_features(img) for img in X_train_norm])
        X_te_feats = np.array([extract_radiomic_features(img) for img in X_test_norm])

        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr_feats)
        X_te_scaled = scaler.transform(X_te_feats)

        clf = SVC(C=2.0, kernel="rbf", probability=True, random_state=42)
        clf.fit(X_tr_scaled, y_train)

        y_pred = clf.predict(X_te_scaled)
        y_prob = clf.predict_proba(X_te_scaled)[:, 1]

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))  # Sensitivity
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        try:
            auc = float(roc_auc_score(y_test, y_prob))
        except Exception:
            auc = 0.5

        results[exp_id] = {
            "id": exp_id,
            "name": exp_name,
            "category": exp_info["category"],
            "description": exp_info["description"],
            "iqa": {
                "rms_contrast": avg_contrast,
                "snr_db": avg_snr,
                "entropy_bits": avg_entropy,
                "edge_preservation_index": avg_epi
            },
            "classification": {
                "accuracy": acc,
                "precision": prec,
                "sensitivity": rec,
                "specificity": spec,
                "f1_score": f1,
                "roc_auc": auc
            }
        }

        print(f"{exp_id:<4} | {exp_name:<34} | {avg_contrast:>8.3f} | {avg_snr:>8.2f} | {avg_entropy:>7.2f} | {avg_epi:>6.3f} | {acc * 100:>7.1f}%")

    print("-" * 80)

    # Save results to JSON
    json_path = os.path.join(models_dir, "objective1_ablation_results.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Saved] Detailed ablation JSON: {json_path}")

    # --- C. Generate Publication-Quality Plots ---
    plot_ablation_charts(results, models_dir)

    print("\nObjective 1 Controlled Experiments Completed Successfully!")
    return results


def plot_ablation_charts(results: dict, output_dir: str):
    """Generates comparative charts for IQA metrics and classification accuracy."""
    exp_ids = list(results.keys())
    exp_labels = [f"{k}\n({results[k]['name'][:12]}..)" for k in exp_ids]

    accuracies = [results[k]["classification"]["accuracy"] * 100 for k in exp_ids]
    sensitivities = [results[k]["classification"]["sensitivity"] * 100 for k in exp_ids]
    epis = [results[k]["iqa"]["edge_preservation_index"] for k in exp_ids]
    contrasts = [results[k]["iqa"]["rms_contrast"] for k in exp_ids]
    snrs = [results[k]["iqa"]["snr_db"] for k in exp_ids]
    entropies = [results[k]["iqa"]["entropy_bits"] for k in exp_ids]

    # 1. Classification Performance Comparison Bar Chart
    fig, ax1 = plt.subplots(figsize=(10, 5), dpi=150)
    x = np.arange(len(exp_ids))
    w = 0.35

    c1 = ["#94A3B8" if k != "E7" else "#10B981" for k in exp_ids]
    c2 = ["#64748B" if k != "E7" else "#059669" for k in exp_ids]

    rects1 = ax1.bar(x - w/2, accuracies, w, label="Test Accuracy (%)", color=c1, edgecolor="black")
    rects2 = ax1.bar(x + w/2, sensitivities, w, label="Sensitivity / Recall (%)", color=c2, edgecolor="black")

    ax1.set_ylabel("Score (%)", fontsize=11, fontweight="bold")
    ax1.set_title("Objective 1: Controlled Downstream Classification (E1 to E7)\nProposed Adaptive Preprocessing (E7) vs Conventional Pipelines", fontsize=12, fontweight="bold", pad=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(exp_labels, fontsize=9.5)
    ax1.set_ylim(0, 115)
    ax1.legend(loc="upper left")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    for rects in [rects1, rects2]:
        for rect in rects:
            h = rect.get_height()
            ax1.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h),
                         xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")

    plt.tight_layout()
    chart1_path = os.path.join(output_dir, "objective1_classification_ablation.png")
    plt.savefig(chart1_path)
    plt.close()

    # 2. Image Quality Assessment (IQA) Comparison Multi-plot
    fig, ((ax_c, ax_s), (ax_e, ax_epi)) = plt.subplots(2, 2, figsize=(11, 7.5), dpi=150)

    # Contrast
    ax_c.bar(exp_ids, contrasts, color=["#3B82F6" if k != "E7" else "#10B981" for k in exp_ids], edgecolor="black")
    ax_c.set_title("RMS Contrast (Higher = Better Contrast)", fontsize=10, fontweight="bold")
    ax_c.grid(axis="y", linestyle="--", alpha=0.4)

    # SNR
    ax_s.bar(exp_ids, snrs, color=["#6366F1" if k != "E7" else "#10B981" for k in exp_ids], edgecolor="black")
    ax_s.set_title("Signal-to-Noise Ratio [SNR dB] (Higher = Less Noise)", fontsize=10, fontweight="bold")
    ax_s.grid(axis="y", linestyle="--", alpha=0.4)

    # Entropy
    ax_e.bar(exp_ids, entropies, color=["#EC4899" if k != "E7" else "#10B981" for k in exp_ids], edgecolor="black")
    ax_e.set_title("Shannon Information Entropy [bits] (Higher = Richer Details)", fontsize=10, fontweight="bold")
    ax_e.grid(axis="y", linestyle="--", alpha=0.4)

    # Edge Preservation Index (EPI)
    ax_epi.bar(exp_ids, epis, color=["#F59E0B" if k != "E7" else "#10B981" for k in exp_ids], edgecolor="black")
    ax_epi.set_title("Edge Preservation Index [EPI Beta] (Closer to 1 = Preserved Edges)", fontsize=10, fontweight="bold")
    ax_epi.set_ylim(0, 1.15)
    ax_epi.grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle("Objective 1: Quantitative Image Quality Assessment (IQA) Metrics across E1-E7", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout()
    chart2_path = os.path.join(output_dir, "objective1_iqa_metrics.png")
    plt.savefig(chart2_path)
    plt.close()

    print(f"[Saved] Classification chart: {chart1_path}")
    print(f"[Saved] IQA metrics chart:   {chart2_path}")


if __name__ == "__main__":
    run_objective1_experiments()
