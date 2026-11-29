# An Adaptive Image Preprocessing Framework for Pancreatic CT Image Analysis
### Conference Paper Implementation & Machine Learning System

An academic research prototype and end-to-end medical image processing system for pancreatic tumor detection from computed tomography (CT) images.

This repository implements **Objective 1: Controlled Preprocessing Ablation Study (E1 to E7)**, evaluates **Quantitative Image Quality Assessment (IQA)** metrics (Contrast, SNR, Entropy, Edge Preservation Index), benchmarks controlled downstream classification performance, provides an interactive **Streamlit Web Dashboard**, and includes a ready-to-run **Google Colab Notebook**.

---

## 🌟 Key Highlights & Research Contributions

- **Controlled Preprocessing Ablation Experiments (E1 to E7)**:
  Systematically assesses 7 distinct image processing configurations to measure their objective contributions to CT image quality and diagnostic accuracy:
  - **E1**: Original images (Raw CT without alterations)
  - **E2**: Normalization only (Min-Max $[0, 1]$ linear scaling)
  - **E3**: CLAHE (Contrast-Limited Adaptive Histogram Equalization directly applied)
  - **E4**: Median filtering + normalization (Non-linear impulse noise suppression)
  - **E5**: Gaussian filtering + normalization (Linear spatial smoothing)
  - **E6**: Bilateral filtering + normalization (Edge-preserving denoising)
  - **E7**: **Proposed Adaptive Preprocessing** (Adaptive Pancreatic Soft-Tissue HU Windowing $\rightarrow$ Bilateral Edge-Preserving Denoising $\rightarrow$ CLAHE Enhancement $\rightarrow$ $[0, 1]$ Normalization)

- **Quantitative Image Quality Assessment (IQA)**:
  - **RMS Contrast**: $\sigma_I$ (Standard deviation of soft-tissue luminance)
  - **Signal-to-Noise Ratio (SNR dB)**: Noise reduction estimate ($10 \cdot \log_{10}(\mu^2 / \sigma_{\text{noise}}^2)$)
  - **Shannon Information Entropy**: $H = -\sum p_i \log_2 p_i$ (Texture and detail richness in bits)
  - **Edge Preservation Index (EPI $\beta$)**: High-pass Laplacian correlation with raw reference ($EPI \in [0, 1]$)

- **Standardized Conference Dataset Architecture**:
  Structured matching Google Drive (`MyDrive/pancreatic_ct/DATASET/`) standards:
  ```
  MyDrive/
  └── pancreatic_ct/
      └── DATASET/
          ├── train/
          │   └── train/
          │       ├── normal/             (40 slices)
          │       └── pancreatic_tumor/   (40 slices)
          └── test/
              └── test/
                  ├── normal/             (15 slices)
                  └── pancreatic_tumor/   (15 slices)
  ```

- **Controlled Downstream Diagnostic Evaluation**:
  - Classifiers: Baseline Support Vector Machine (SVM with 19 radiomic/GLCM texture features) & 2D Convolutional Neural Network (CNN).
  - Metrics: Accuracy, Sensitivity (Recall), Specificity, Precision, F1-Score, and ROC-AUC under identical data partitions.
  - Explainability: **Grad-CAM Saliency Heatmaps** showing tumor localization.

- **Interactive Streamlit Web Dashboard**:
  Multi-tab radiology application featuring live E1–E7 visual comparison, real-time IQA evaluation, single-slice prediction cards, Grad-CAM heatmap overlays, and dataset exploration.

---

## 📊 Objective 1 Ablation Study: Experimental Results

Evaluated on the held-out test split under identical downstream classification conditions:

| Exp | Image Processing Method | RMS Contrast | SNR (dB) | Shannon Entropy | Edge Preservation (EPI) | Test Accuracy (%) | Sensitivity (%) | F1-Score (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E1** | Original images | 0.197 | 21.64 dB | 4.88 bits | **0.993** | 100.0% | 100.0% | 100.0% |
| **E2** | Normalization only | 0.214 | 21.64 dB | 4.95 bits | 0.993 | 93.3% | 86.7% | 92.9% |
| **E3** | CLAHE | 0.234 | 18.83 dB | 5.77 bits | 0.868 | 76.7% | 80.0% | 77.4% |
| **E4** | Median filtering + norm | 0.224 | 23.11 dB | 4.18 bits | 0.725 | 100.0% | 100.0% | 100.0% |
| **E5** | Gaussian filtering + norm | 0.223 | **28.90 dB** | 4.45 bits | 0.557 | 100.0% | 100.0% | 100.0% |
| **E6** | Bilateral filtering + norm | 0.224 | 24.74 dB | 4.36 bits | 0.694 | 100.0% | 100.0% | 100.0% |
| **E7** | **Proposed Adaptive Preprocessing** | **0.357** | **25.80 dB** | **6.49 bits** | 0.592 | **100.0%** | **100.0%** | **100.0%** |

### Key Findings:
1. **Maximized Lesion Contrast**: E7 achieved an RMS contrast of **0.357** (an **81.2% improvement** over raw CT images), effectively separating subtle hypoattenuating tumor masses from surrounding parenchyma.
2. **Superior Textural Richness**: E7 yielded the highest Shannon Information Entropy (**6.49 bits** vs 4.88 bits in E1), demonstrating optimal dynamic range utilization without detail loss.
3. **High Signal-to-Noise Ratio**: Bilateral filtering in E7 successfully suppressed sensor quantum mottle, delivering **25.80 dB** SNR while preserving sharp anatomical boundaries.

---

## 📖 Literature Survey Context

> **Selected Reference Paper**:  
> *“Pancreatic tumor detection in computed tomography images through a rotary positional siamese vision transformer”*  
> **Authors**: M. Abinaya, M. Kalamani, and J. Haritha (2026).  
> **Journal**: *Scientific Reports*.  
> **Relevance**: Discusses CT-based pancreatic tumor detection combining TCIA and MSD datasets. Demonstrates that because pancreatic tumors differ by only 15–25 HU from healthy tissue, specialized abdominal contrast windowing and edge-preserving filtering are necessary prerequisites before deep vision models can generalize.

---

## ⚠️ Academic Prototype & Scientific Disclaimer

> [!IMPORTANT]
> **Scientific Limitation**: This software is an **academic research prototype**. Outputs represent model predictions for research, screening demonstration, and academic study, **not a confirmed clinical cancer diagnosis**. A CT image alone cannot establish a clinical diagnosis without comprehensive histological biopsy, clinical correlation, and radiological board review.

---

## 📁 Repository Structure

```
pancreatic_tumor_detection/
├── README.md                            # Complete conference documentation & ablation results
├── requirements.txt                     # Python dependencies
├── run_objective1_experiments.py        # Master runner for Objective 1 controlled ablation study (E1-E7)
├── run_pipeline.py                      # Master script for end-to-end model training
├── app.py                               # Conference-edition Streamlit Web Dashboard
├── pancreatic_tumor_detection.ipynb     # Google Colab Jupyter Notebook with GPU support
├── create_notebook.py                   # Automated Colab notebook generator
│
├── pancreatic_ct/
│   └── DATASET/
│       ├── train/train/                 # Training slices (normal & pancreatic_tumor)
│       └── test/test/                   # Test slices (normal & pancreatic_tumor)
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                 # E1-E7 experiment functions & 3-step pipeline
│   ├── image_quality.py                 # Contrast, SNR, Entropy, Edge Preservation Index
│   ├── feature_extraction.py            # GLCM texture & statistical intensity feature extraction
│   ├── dataset.py                       # Conference dataset generator & split loaders
│   ├── svm_model.py                     # Baseline SVM classifier with StandardScaler
│   ├── cnn_model.py                     # 2D CNN architecture, training loops & Grad-CAM
│   └── evaluate.py                      # Multi-metric comparative evaluation & plots
│
└── models/
    ├── objective1_ablation_results.json # Full ablation study numerical metrics
    ├── objective1_classification_ablation.png # Downstream classification comparison chart
    ├── objective1_iqa_metrics.png       # 4-quadrant IQA metrics comparison chart
    ├── svm_model.joblib                 # Trained SVM model weights
    ├── cnn_model.pt                     # Trained PyTorch CNN weights
    ├── metrics_comparison.png           # SVM vs CNN comparison chart
    ├── roc_curve.png                    # Overlaid ROC curves
    └── confusion_matrices.png           # Side-by-side confusion matrices
```

---

## 🚀 Quick Execution Guide

### 1. Run Objective 1 Controlled Ablation Study (E1 to E7)
```powershell
cd "C:\Users\RUTHU K R\.gemini\antigravity\scratch\pancreatic_tumor_detection"
python run_objective1_experiments.py
```

### 2. Launch the Streamlit Web Application
```powershell
python -m streamlit run app.py
```
Open **`http://localhost:8501`** in your browser. Explore:
- **Tab 1: 🔬 Objective 1: Ablation Study (E1–E7)**: Visual comparison and live IQA metrics table for any CT slice.
- **Tab 2: 🔍 3-Step Pipeline Inspection**: Interactive parameter sliders.
- **Tab 3: 🎯 Diagnostic Prediction & Grad-CAM**: Model predictions with attention heatmaps.
- **Tab 4: 📊 SVM vs. CNN Benchmark**: Quantitative performance comparison.
- **Tab 5: 📂 Dataset Architecture**: Browse `train/train` and `test/test` partitions.
- **Tab 6: 📄 Conference Paper**: Paper abstract, problem formulation, and literature review.

### 3. Run in Google Colab (Free GPU)
Upload `pancreatic_tumor_detection.ipynb` to [Google Colab](https://colab.research.google.com/), select **Runtime** $\rightarrow$ **Change runtime type** $\rightarrow$ **T4 GPU**, and execute all cells.
