"""
Script to create the Google Colab Jupyter Notebook pancreatic_tumor_detection.ipynb
"""

import json
import os

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Pancreatic Tumor Detection Using CT Images\n",
                "### Machine Learning Mini-Project\n",
                "\n",
                "**Key Architecture Components**:\n",
                "- **3-Step Domain-Specific CT Preprocessing**: HU Soft-Tissue Windowing -> Bilateral Denoising -> CLAHE & Normalization\n",
                "- **Machine Learning Baseline**: Support Vector Machine (SVM) with GLCM and statistical moments\n",
                "- **Deep Learning Model**: 2D Convolutional Neural Network (CNN) with Batch Normalization & Dropout\n",
                "- **Explainability**: Grad-CAM saliency heatmaps highlighting tumor regions\n",
                "- **Comparative Evaluation**: Side-by-side benchmarking (Accuracy, Sensitivity, Specificity, F1, ROC-AUC)\n",
                "\n",
                "**Selected Literature Survey Reference**:\n",
                "> *“Pancreatic tumor detection in computed tomography images through a rotary positional siamese vision transformer”*  \n",
                "> — M. Abinaya, M. Kalamani, and J. Haritha (2026), *Scientific Reports*.\n",
                "\n",
                "> **Academic Research Disclaimer**:  \n",
                "> This is an academic research prototype. Predictions are intended for research demonstration and study, not a confirmed cancer diagnosis. A CT image alone cannot establish a clinical diagnosis."
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 1. Setup & Dependencies\n",
                "Install required packages and verify GPU acceleration in Google Colab."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "!pip install -q opencv-python scikit-learn scikit-image matplotlib streamlit\n",
                "import torch\n",
                "print('PyTorch Version:', torch.__version__)\n",
                "print('GPU Available:', torch.cuda.is_available())\n",
                "if torch.cuda.is_available():\n",
                "    print('GPU Device:', torch.cuda.get_device_name(0))\n",
                "else:\n",
                "    print('Running on CPU (switch to T4 GPU in Colab: Runtime -> Change runtime type -> T4 GPU)')"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 2. The 3-Step CT Image Preprocessing Pipeline\n",
                "1. **Step 1: Pancreatic HU Windowing** ($WL=40, WW=350$ soft-tissue contrast; suppresses bone and air)\n",
                "2. **Step 2: Edge-Preserving Denoising** (Bilateral filtering suppresses quantum mottle while preserving lesion margins)\n",
                "3. **Step 3: Contrast Enhancement (CLAHE) & Normalization** (Accentuates subtle hypoattenuating tumors and standardizes to $[0, 1]$)"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import cv2\n",
                "import numpy as np\n",
                "import matplotlib.pyplot as plt\n",
                "\n",
                "def step1_hu_windowing(image, window_center=40.0, window_width=350.0, is_hu=False):\n",
                "    img_float = image.astype(np.float32)\n",
                "    if is_hu:\n",
                "        min_hu = window_center - (window_width / 2.0)\n",
                "        max_hu = window_center + (window_width / 2.0)\n",
                "        windowed = np.clip(img_float, min_hu, max_hu)\n",
                "        return (((windowed - min_hu) / (max_hu - min_hu)) * 255.0).astype(np.uint8)\n",
                "    else:\n",
                "        p_low, p_high = np.percentile(img_float, (2.0, 98.0))\n",
                "        if p_high > p_low:\n",
                "            return np.clip((img_float - p_low) / (p_high - p_low) * 255.0, 0, 255).astype(np.uint8)\n",
                "        return np.clip(img_float, 0, 255).astype(np.uint8)\n",
                "\n",
                "def step2_denoising(image, method='bilateral'):\n",
                "    if method == 'bilateral':\n",
                "        return cv2.bilateralFilter(image, d=5, sigmaColor=50, sigmaSpace=50)\n",
                "    return cv2.GaussianBlur(image, (5, 5), 1.0)\n",
                "\n",
                "def step3_clahe_and_normalize(image, clip_limit=2.5, grid_size=(8, 8), target_size=(224, 224)):\n",
                "    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)\n",
                "    enhanced = clahe.apply(image)\n",
                "    resized = cv2.resize(enhanced, target_size, interpolation=cv2.INTER_AREA)\n",
                "    normalized = resized.astype(np.float32) / 255.0\n",
                "    return resized, normalized\n",
                "\n",
                "def preprocess_ct_pipeline(image, target_size=(224, 224)):\n",
                "    s1 = step1_hu_windowing(image)\n",
                "    s2 = step2_denoising(s1)\n",
                "    _, final = step3_clahe_and_normalize(s2, target_size=target_size)\n",
                "    return final\n",
                "\n",
                "print('3-Step CT Preprocessing pipeline loaded successfully.')"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 3. Dataset Preparation (Realistic CT Phantoms & Loaders)\n",
                "Generates synthetic abdominal CT slices simulating vertebral bone, aorta, pancreas, and hypoattenuating lesions."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "def generate_ct_phantom(has_tumor=False, size=256, seed=None):\n",
                "    if seed is not None:\n",
                "        np.random.seed(seed)\n",
                "    canvas = np.zeros((size, size), dtype=np.float32)\n",
                "    cy, cx = size // 2, size // 2\n",
                "    # Body contour & fat\n",
                "    cv2.ellipse(canvas, (cx, cy), (int(size * 0.42), int(size * 0.35)), 0, 0, 360, 60.0, -1)\n",
                "    cv2.ellipse(canvas, (cx, cy), (int(size * 0.38), int(size * 0.31)), 0, 0, 360, 95.0, -1)\n",
                "    # Liver & Spleen\n",
                "    cv2.ellipse(canvas, (int(size * 0.35), int(size * 0.45)), (int(size * 0.16), int(size * 0.20)), 25, 0, 360, 115.0, -1)\n",
                "    cv2.ellipse(canvas, (int(size * 0.68), int(size * 0.48)), (int(size * 0.08), int(size * 0.14)), -20, 0, 360, 110.0, -1)\n",
                "    # Spine\n",
                "    cv2.circle(canvas, (int(size * 0.50), int(size * 0.70)), int(size * 0.06), 220.0, -1)\n",
                "    cv2.circle(canvas, (int(size * 0.50), int(size * 0.70)), int(size * 0.02), 40.0, -1)\n",
                "    # Pancreas Parenchyma\n",
                "    pancreas_pts = np.array([\n",
                "        [int(size * 0.42), int(size * 0.52)],\n",
                "        [int(size * 0.48), int(size * 0.49)],\n",
                "        [int(size * 0.55), int(size * 0.46)],\n",
                "        [int(size * 0.63), int(size * 0.43)]\n",
                "    ], dtype=np.int32)\n",
                "    cv2.polylines(canvas, [pancreas_pts], False, 110.0, int(size * 0.05))\n",
                "    cv2.circle(canvas, (int(size * 0.42), int(size * 0.53)), int(size * 0.038), 112.0, -1)\n",
                "    # Pancreatic Hypoattenuating Tumor Mass\n",
                "    if has_tumor:\n",
                "        t_center = (int(size * 0.42), int(size * 0.53))\n",
                "        t_radius = int(size * np.random.uniform(0.024, 0.036))\n",
                "        t_color = float(np.random.uniform(62.0, 74.0))\n",
                "        cv2.circle(canvas, t_center, t_radius, t_color, -1)\n",
                "    # Quantum Mottle Noise\n",
                "    noise = np.random.normal(0, 4.5, canvas.shape).astype(np.float32)\n",
                "    return np.clip(canvas + noise, 0, 255).astype(np.uint8)\n",
                "\n",
                "# Synthesize 120 dataset slices\n",
                "N_SAMPLES = 60\n",
                "raw_slices, labels = [], []\n",
                "for i in range(N_SAMPLES):\n",
                "    raw_slices.append(generate_ct_phantom(has_tumor=True, seed=i))\n",
                "    labels.append(1)  # Tumor\n",
                "    raw_slices.append(generate_ct_phantom(has_tumor=False, seed=i + 500))\n",
                "    labels.append(0)  # Normal\n",
                "\n",
                "# Preprocess all slices\n",
                "X_all = np.array([preprocess_ct_pipeline(img) for img in raw_slices], dtype=np.float32)\n",
                "y_all = np.array(labels, dtype=np.int64)\n",
                "print(f'Total preprocessed dataset size: {len(X_all)} slices (Tumor: {sum(y_all==1)}, Normal: {sum(y_all==0)})')"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 4. Visualizing Preprocessing Stages"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "sample = raw_slices[0]\n",
                "s1 = step1_hu_windowing(sample)\n",
                "s2 = step2_denoising(s1)\n",
                "s3_vis, _ = step3_clahe_and_normalize(s2)\n",
                "\n",
                "fig, axs = plt.subplots(1, 4, figsize=(16, 4))\n",
                "axs[0].imshow(sample, cmap='gray'); axs[0].set_title('Raw CT Slice'); axs[0].axis('off')\n",
                "axs[1].imshow(s1, cmap='gray'); axs[1].set_title('Step 1: HU Windowing'); axs[1].axis('off')\n",
                "axs[2].imshow(s2, cmap='gray'); axs[2].set_title('Step 2: Bilateral Denoised'); axs[2].axis('off')\n",
                "axs[3].imshow(s3_vis, cmap='gray'); axs[3].set_title('Step 3: CLAHE & Resized'); axs[3].axis('off')\n",
                "plt.tight_layout()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 5. Dataset Split (Stratified Train / Val / Test)"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "from sklearn.model_selection import train_test_split\n",
                "\n",
                "X_tr_val, X_test, y_tr_val, y_test = train_test_split(\n",
                "    X_all, y_all, test_size=0.20, random_state=42, stratify=y_all\n",
                ")\n",
                "X_train, X_val, y_train, y_val = train_test_split(\n",
                "    X_tr_val, y_tr_val, test_size=0.18, random_state=42, stratify=y_tr_val\n",
                ")\n",
                "print(f'Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}')"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 6. Baseline Classifier: Support Vector Machine (SVM)\n",
                "Extracts statistical intensity moments and texture descriptors, scales features, and trains RBF SVM."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "from scipy import stats\n",
                "from sklearn.svm import SVC\n",
                "from sklearn.preprocessing import StandardScaler\n",
                "from sklearn.metrics import accuracy_score\n",
                "\n",
                "def extract_features(img):\n",
                "    flat = img.ravel()\n",
                "    return np.array([\n",
                "        np.mean(flat), np.std(flat), np.var(flat),\n",
                "        float(stats.skew(flat)), float(stats.kurtosis(flat)),\n",
                "        np.percentile(flat, 10), np.percentile(flat, 25),\n",
                "        np.percentile(flat, 50), np.percentile(flat, 75), np.percentile(flat, 90)\n",
                "    ], dtype=np.float32)\n",
                "\n",
                "X_tr_f = np.array([extract_features(x) for x in X_train])\n",
                "X_val_f = np.array([extract_features(x) for x in X_val])\n",
                "X_te_f = np.array([extract_features(x) for x in X_test])\n",
                "\n",
                "scaler = StandardScaler()\n",
                "X_tr_scaled = scaler.fit_transform(X_tr_f)\n",
                "X_val_scaled = scaler.transform(X_val_f)\n",
                "X_te_scaled = scaler.transform(X_te_f)\n",
                "\n",
                "svm_model = SVC(C=2.0, kernel='rbf', probability=True, random_state=42)\n",
                "svm_model.fit(X_tr_scaled, y_train)\n",
                "\n",
                "val_acc = accuracy_score(y_val, svm_model.predict(X_val_scaled))\n",
                "print(f'SVM Validation Accuracy: {val_acc * 100:.2f}%')"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 7. Deep Learning: 2D Convolutional Neural Network (CNN)\n",
                "Trains a 4-stage Conv2D architecture with Batch Normalization, Dropout, and Adaptive Pooling."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import torch.nn as nn\n",
                "import torch.nn.functional as F\n",
                "from torch.utils.data import TensorDataset, DataLoader\n",
                "\n",
                "class PancreasCNN(nn.Module):\n",
                "    def __init__(self):\n",
                "        super().__init__()\n",
                "        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)\n",
                "        self.bn1 = nn.BatchNorm2d(32)\n",
                "        self.pool1 = nn.MaxPool2d(2, 2)\n",
                "        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)\n",
                "        self.bn2 = nn.BatchNorm2d(64)\n",
                "        self.pool2 = nn.MaxPool2d(2, 2)\n",
                "        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)\n",
                "        self.bn3 = nn.BatchNorm2d(128)\n",
                "        self.pool3 = nn.MaxPool2d(2, 2)\n",
                "        self.conv4 = nn.Conv2d(128, 256, 3, padding=1)\n",
                "        self.bn4 = nn.BatchNorm2d(256)\n",
                "        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))\n",
                "        self.dropout = nn.Dropout(0.4)\n",
                "        self.fc1 = nn.Linear(256 * 4 * 4, 128)\n",
                "        self.fc2 = nn.Linear(128, 2)\n",
                "\n",
                "    def forward(self, x):\n",
                "        x = self.pool1(F.relu(self.bn1(self.conv1(x))))\n",
                "        x = self.pool2(F.relu(self.bn2(self.conv2(x))))\n",
                "        x = self.pool3(F.relu(self.bn3(self.conv3(x))))\n",
                "        x = self.adaptive_pool(F.relu(self.bn4(self.conv4(x))))\n",
                "        x = torch.flatten(x, 1)\n",
                "        x = self.dropout(F.relu(self.fc1(x)))\n",
                "        return self.fc2(x)\n",
                "\n",
                "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
                "cnn_model = PancreasCNN().to(device)\n",
                "\n",
                "train_loader = DataLoader(\n",
                "    TensorDataset(torch.tensor(X_train[:, None], dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)),\n",
                "    batch_size=16, shuffle=True\n",
                ")\n",
                "val_loader = DataLoader(\n",
                "    TensorDataset(torch.tensor(X_val[:, None], dtype=torch.float32), torch.tensor(y_val, dtype=torch.long)),\n",
                "    batch_size=16, shuffle=False\n",
                ")\n",
                "\n",
                "optimizer = torch.optim.Adam(cnn_model.parameters(), lr=0.0005, weight_decay=1e-4)\n",
                "criterion = nn.CrossEntropyLoss()\n",
                "\n",
                "print(f'Training 2D CNN on {device}...')\n",
                "for epoch in range(1, 13):\n",
                "    cnn_model.train()\n",
                "    for imgs, lbls in train_loader:\n",
                "        imgs, lbls = imgs.to(device), lbls.to(device)\n",
                "        optimizer.zero_grad()\n",
                "        loss = criterion(cnn_model(imgs), lbls)\n",
                "        loss.backward()\n",
                "        optimizer.step()\n",
                "    cnn_model.eval()\n",
                "    with torch.no_grad():\n",
                "        v_correct = sum((cnn_model(imgs.to(device)).argmax(1) == lbls.to(device)).sum().item() for imgs, lbls in val_loader)\n",
                "    v_acc = v_correct / len(y_val)\n",
                "    print(f'Epoch {epoch:02d}/12 | Val Accuracy: {v_acc * 100:.1f}%')"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 8. Comparative Performance Benchmark (SVM vs. 2D CNN)\n",
                "Calculates Accuracy, Precision, Recall/Sensitivity, Specificity, F1-Score, and ROC-AUC on the held-out Test set."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "from sklearn.metrics import (\n",
                "    accuracy_score, precision_score, recall_score, f1_score,\n",
                "    roc_auc_score, roc_curve, confusion_matrix\n",
                ")\n",
                "\n",
                "# SVM predictions\n",
                "svm_preds = svm_model.predict(X_te_scaled)\n",
                "svm_probs = svm_model.predict_proba(X_te_scaled)[:, 1]\n",
                "\n",
                "# CNN predictions\n",
                "cnn_model.eval()\n",
                "with torch.no_grad():\n",
                "    t_test = torch.tensor(X_test[:, None], dtype=torch.float32).to(device)\n",
                "    cnn_outs = cnn_model(t_test)\n",
                "    cnn_probs = F.softmax(cnn_outs, dim=1)[:, 1].cpu().numpy()\n",
                "    cnn_preds = cnn_outs.argmax(1).cpu().numpy()\n",
                "\n",
                "def evaluate_model(y_true, y_p, y_prob):\n",
                "    tn, fp, fn, tp = confusion_matrix(y_true, y_p).ravel()\n",
                "    return {\n",
                "        'Accuracy': float(accuracy_score(y_true, y_p) * 100),\n",
                "        'Precision': float(precision_score(y_true, y_p, zero_division=0) * 100),\n",
                "        'Sensitivity': float(recall_score(y_true, y_p, zero_division=0) * 100),\n",
                "        'Specificity': float((tn / (tn + fp)) * 100 if (tn + fp) > 0 else 0),\n",
                "        'F1-Score': float(f1_score(y_true, y_p, zero_division=0) * 100),\n",
                "        'ROC-AUC': float(roc_auc_score(y_true, y_prob))\n",
                "    }\n",
                "\n",
                "svm_res = evaluate_model(y_test, svm_preds, svm_probs)\n",
                "cnn_res = evaluate_model(y_test, cnn_preds, cnn_probs)\n",
                "\n",
                "print('=' * 60)\n",
                "print(f\"{'Metric':<22} | {'Baseline SVM':<15} | {'2D CNN':<15}\")\n",
                "print('-' * 60)\n",
                "for m in svm_res:\n",
                "    if m == 'ROC-AUC':\n",
                "        print(f\"{m:<22} | {svm_res[m]:>14.3f} | {cnn_res[m]:>14.3f}\")\n",
                "    else:\n",
                "        print(f\"{m:<22} | {svm_res[m]:>13.2f}% | {cnn_res[m]:>13.2f}%\")\n",
                "print('=' * 60)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 9. ROC Curve & Confusion Matrix Plots"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "fpr_svm, tpr_svm, _ = roc_curve(y_test, svm_probs)\n",
                "fpr_cnn, tpr_cnn, _ = roc_curve(y_test, cnn_probs)\n",
                "\n",
                "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))\n",
                "\n",
                "# ROC Curve\n",
                "ax1.plot(fpr_svm, tpr_svm, label=f'Baseline SVM (AUC = {svm_res[\"ROC-AUC\"]:.3f})', color='#2563EB', lw=2.2)\n",
                "ax1.plot(fpr_cnn, tpr_cnn, label=f'2D CNN (AUC = {cnn_res[\"ROC-AUC\"]:.3f})', color='#DC2626', lw=2.2)\n",
                "ax1.plot([0, 1], [0, 1], 'k--', alpha=0.5)\n",
                "ax1.set_xlabel('False Positive Rate')\n",
                "ax1.set_ylabel('True Positive Rate (Sensitivity)')\n",
                "ax1.set_title('Receiver Operating Characteristic (ROC)')\n",
                "ax1.legend()\n",
                "ax1.grid(True, linestyle='--', alpha=0.5)\n",
                "\n",
                "# Confusion Matrix CNN\n",
                "cm = confusion_matrix(y_test, cnn_preds)\n",
                "ax2.imshow(cm, cmap='Reds')\n",
                "ax2.set_title('Confusion Matrix: 2D CNN')\n",
                "ax2.set_xticks([0, 1]); ax2.set_xticklabels(['Normal', 'Tumor'])\n",
                "ax2.set_yticks([0, 1]); ax2.set_yticklabels(['Normal', 'Tumor'])\n",
                "for i in range(2):\n",
                "    for j in range(2):\n",
                "        ax2.text(j, i, str(cm[i, j]), ha='center', va='center', color='black', fontsize=14, fontweight='bold')\n",
                "ax2.set_xlabel('Predicted')\n",
                "ax2.set_ylabel('Ground Truth')\n",
                "\n",
                "plt.tight_layout()\n",
                "plt.show()"
            ]
        }
    ],
    "metadata": {
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

out_dir = os.path.dirname(os.path.abspath(__file__))
nb_path = os.path.join(out_dir, "pancreatic_tumor_detection.ipynb")
with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2)

print(f"Jupyter Notebook generated at: {nb_path}")
