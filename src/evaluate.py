"""
Module: evaluate.py
Description: Comparative Evaluation and Benchmarking (SVM Baseline vs. 2D CNN).
Calculates Accuracy, Precision, Recall (Sensitivity), Specificity, F1-Score, and ROC-AUC.
Generates publication-quality comparison charts and confusion matrices.
"""

import os
from typing import Dict, Any, Tuple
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

    # Attach value labels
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
        im = ax.imshow(cm, interpolation="nearest", cmap=cmap)
        ax.set_title(f"Confusion Matrix: {title}", fontsize=12, fontweight="bold", pad=10)
        tick_marks = np.arange(len(classes))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(classes, fontsize=10)
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(classes, fontsize=10)

        # Print counts in each quadrant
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
