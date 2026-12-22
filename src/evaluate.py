"""
Module: evaluate.py
Description: Comparative Evaluation and Benchmarking (SVM Baseline vs. 2D CNN, plus E1-E10).
Calculates Accuracy, Precision, Recall (Sensitivity), Specificity, F1-Score, and ROC-AUC.
Generates publication-quality comparison charts and confusion matrices.
"""

import os
from typing import Dict, Any
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless / script execution
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix
)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """
    Computes standard oncology evaluation metrics:
      - Accuracy
      - Precision (Positive Predictive Value)
      - Sensitivity / Recall (True Positive Rate)
      - Specificity (True Negative Rate)
      - F1-Score
      - ROC-AUC
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    accuracy = float(accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    sensitivity = float(recall_score(y_true, y_pred, zero_division=0))  # Recall
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        auc = 0.5

    return {
        "accuracy": accuracy,
        "precision": precision,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1_score": f1,
        "auc": auc,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn)
    }


def plot_comparison_metrics(
    svm_metrics: Dict[str, float],
    cnn_metrics: Dict[str, float],
    save_path: str
) -> None:
    """
    Plots a multi-metric bar chart comparing SVM vs. CNN.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    metric_keys = ["accuracy", "precision", "sensitivity", "specificity", "f1_score", "auc"]
    metric_labels = ["Accuracy", "Precision", "Sensitivity", "Specificity", "F1-Score", "ROC-AUC"]

    svm_vals = [svm_metrics[k] * 100 for k in metric_keys]
    cnn_vals = [cnn_metrics[k] * 100 for k in metric_keys]

    x = np.arange(len(metric_labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
    rects1 = ax.bar(x - width / 2, svm_vals, width, label="Baseline SVM", color="#4A90E2", edgecolor="black", alpha=0.9)
    rects2 = ax.bar(x + width / 2, cnn_vals, width, label="2D CNN", color="#E94E77", edgecolor="black", alpha=0.9)

    ax.set_ylabel("Score (%)", fontsize=12, fontweight="bold")
    ax.set_title("Performance Comparison: Baseline SVM vs. 2D CNN (Pancreatic Tumor Detection)", fontsize=13, fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.legend(frameon=True, facecolor="#F8F9FA", edgecolor="gray")
    ax.set_ylim(0, 115)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for rects in [rects1, rects2]:
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f"{height:.1f}%",
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_roc_curves(
    y_true: np.ndarray,
    svm_prob: np.ndarray,
    cnn_prob: np.ndarray,
    save_path: str
) -> None:
    """
    Plots overlaid ROC curves for SVM and CNN with AUC annotations.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fpr_svm, tpr_svm, _ = roc_curve(y_true, svm_prob)
    auc_svm = roc_auc_score(y_true, svm_prob)

    fpr_cnn, tpr_cnn, _ = roc_curve(y_true, cnn_prob)
    auc_cnn = roc_auc_score(y_true, cnn_prob)

    plt.figure(figsize=(7, 6), dpi=150)
    plt.plot(fpr_svm, tpr_svm, color="#4A90E2", lw=2.2, label=f"Baseline SVM (AUC = {auc_svm:.3f})")
    plt.plot(fpr_cnn, tpr_cnn, color="#E94E77", lw=2.5, label=f"2D CNN (AUC = {auc_cnn:.3f})")
    plt.plot([0, 1], [0, 1], color="gray", lw=1.5, linestyle="--", label="Chance Level (AUC = 0.500)")

    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.05])
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight="bold")
    plt.ylabel("True Positive Rate (Sensitivity)", fontsize=11, fontweight="bold")
    plt.title("Receiver Operating Characteristic (ROC) Comparison", fontsize=12, fontweight="bold", pad=12)
    plt.legend(loc="lower right", frameon=True, facecolor="#F8F9FA")
    plt.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_confusion_matrices(
    y_true: np.ndarray,
    svm_pred: np.ndarray,
    cnn_pred: np.ndarray,
    save_path: str
) -> None:
    """
    Plots side-by-side confusion matrices for SVM and CNN.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cm_svm = confusion_matrix(y_true, svm_pred, labels=[0, 1])
    cm_cnn = confusion_matrix(y_true, cnn_pred, labels=[0, 1])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=150)
    classes = ["Normal", "Tumor"]

    for ax, cm, title, cmap in zip(
        axes, [cm_svm, cm_cnn], ["Baseline SVM", "2D CNN"], ["Blues", "Reds"]
    ):
        ax.imshow(cm, interpolation="nearest", cmap=cmap)
        ax.set_title(f"Confusion Matrix: {title}", fontsize=12, fontweight="bold", pad=10)
        tick_marks = np.arange(len(classes))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(classes, fontsize=10)
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(classes, fontsize=10)

        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                color = "white" if cm[i, j] > thresh else "black"
                ax.text(j, i, format(cm[i, j], "d"),
                        ha="center", va="center",
                        color=color, fontsize=14, fontweight="bold")

        ax.set_ylabel("True Ground Truth", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


# =========================================================================
# E1 - E10 COMPARATIVE PLOTTING UTILITIES
# =========================================================================

def plot_ablation_iqa_10(results: Dict[str, Any], save_path: str) -> None:
    """Plots 2x2 quantitative IQA comparison across E1-E10."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    exp_ids = [k for k in [f"E{i}" for i in range(1, 11)] if k in results]
    contrasts = [results[k]["iqa"]["rms_contrast"] for k in exp_ids]
    snrs = [results[k]["iqa"]["snr_db"] for k in exp_ids]
    entropies = [results[k]["iqa"]["entropy_bits"] for k in exp_ids]
    epis = [results[k]["iqa"]["edge_preservation_index"] for k in exp_ids]

    def _bar_colors(highlight_id: str = "E7", base: str = "#3B82F6"):
        return ["#10B981" if k == highlight_id else ("#8B5CF6" if k in ("E8", "E9", "E10") else base) for k in exp_ids]

    fig, ((ax_c, ax_s), (ax_e, ax_epi)) = plt.subplots(2, 2, figsize=(13, 8), dpi=150)

    ax_c.bar(exp_ids, contrasts, color=_bar_colors("E7", "#3B82F6"), edgecolor="black")
    ax_c.set_title("RMS Contrast (E1-E10)", fontsize=11, fontweight="bold")
    ax_c.grid(axis="y", linestyle="--", alpha=0.4)

    ax_s.bar(exp_ids, snrs, color=_bar_colors("E7", "#6366F1"), edgecolor="black")
    ax_s.set_title("Signal-to-Noise Ratio [SNR dB] (E1-E10)", fontsize=11, fontweight="bold")
    ax_s.grid(axis="y", linestyle="--", alpha=0.4)

    ax_e.bar(exp_ids, entropies, color=_bar_colors("E7", "#EC4899"), edgecolor="black")
    ax_e.set_title("Shannon Information Entropy [bits] (E1-E10)", fontsize=11, fontweight="bold")
    ax_e.grid(axis="y", linestyle="--", alpha=0.4)

    ax_epi.bar(exp_ids, epis, color=_bar_colors("E7", "#F59E0B"), edgecolor="black")
    ax_epi.set_title("Edge Preservation Index [EPI] (E1-E10)", fontsize=11, fontweight="bold")
    ax_epi.set_ylim(0, 1.15)
    ax_epi.grid(axis="y", linestyle="--", alpha=0.4)

    for ax, vals in zip([ax_c, ax_s, ax_e, ax_epi], [contrasts, snrs, entropies, epis]):
        for idx, v in enumerate(vals):
            ax.annotate(f"{v:.2f}", xy=(idx, v), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    plt.suptitle("Objective 1 (E1-E10): Quantitative Image Quality Assessment (IQA)", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_ablation_classification_10(results: Dict[str, Any], save_path: str) -> None:
    """Plots SVM vs. 2D CNN test accuracy and F1-score across E1-E10."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    exp_ids = [k for k in [f"E{i}" for i in range(1, 11)] if k in results]
    x = np.arange(len(exp_ids))

    svm_acc = [results[k]["svm"]["accuracy"] * 100 for k in exp_ids]
    svm_f1 = [results[k]["svm"]["f1_score"] * 100 for k in exp_ids]
    has_cnn = all("cnn" in results[k] and results[k]["cnn"] is not None for k in exp_ids)

    fig, ax = plt.subplots(figsize=(13, 5.5), dpi=150)
    if has_cnn:
        cnn_acc = [results[k]["cnn"]["accuracy"] * 100 for k in exp_ids]
        cnn_f1 = [results[k]["cnn"]["f1_score"] * 100 for k in exp_ids]
        w = 0.20
        r1 = ax.bar(x - 1.5 * w, svm_acc, w, label="SVM Accuracy (%)", color="#2563EB", edgecolor="black")
        r2 = ax.bar(x - 0.5 * w, svm_f1, w, label="SVM F1-Score (%)", color="#60A5FA", edgecolor="black")
        r3 = ax.bar(x + 0.5 * w, cnn_acc, w, label="CNN Accuracy (%)", color="#DC2626", edgecolor="black")
        r4 = ax.bar(x + 1.5 * w, cnn_f1, w, label="CNN F1-Score (%)", color="#F87171", edgecolor="black")
        all_rects = [r1, r2, r3, r4]
    else:
        w = 0.35
        r1 = ax.bar(x - w / 2, svm_acc, w, label="SVM Accuracy (%)", color="#2563EB", edgecolor="black")
        r2 = ax.bar(x + w / 2, svm_f1, w, label="SVM F1-Score (%)", color="#10B981", edgecolor="black")
        all_rects = [r1, r2]

    labels = [f"{k}\n{results[k]['name'][:14]}" for k in exp_ids]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Score (%)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 118)
    ax.set_title("Controlled Classification Performance Across E1-E10 (Identical Splits & Hyperparameters)", fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="upper right", ncol=2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for rects in all_rects:
        for rect in rects:
            h = rect.get_height()
            ax.annotate(f"{h:.0f}%", xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_ablation_confusion_matrices_10(results: Dict[str, Any], model_key: str, save_path: str) -> None:
    """Plots a 2x5 grid of confusion matrices across E1-E10 for `svm` or `cnn`."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    exp_ids = [k for k in [f"E{i}" for i in range(1, 11)] if k in results and results[k].get(model_key)]
    if not exp_ids:
        return

    fig, axes = plt.subplots(2, 5, figsize=(16, 6.8), dpi=140)
    cmap = "Blues" if model_key == "svm" else "Reds"
    classes = ["Normal", "Tumor"]

    for ax, eid in zip(axes.ravel(), exp_ids):
        m = results[eid][model_key]
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], dtype=np.int32)
        ax.imshow(cm, interpolation="nearest", cmap=cmap)
        ax.set_title(f"{eid}: Acc {m['accuracy']*100:.1f}%", fontsize=10, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(classes, fontsize=8.5)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(classes, fontsize=8.5)
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black", fontsize=12, fontweight="bold")

    plt.suptitle(f"E1-E10 Confusion Matrices ({model_key.upper()}) on Held-Out Test Set", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path)
    plt.close()
