# Machine Learning based Pancreatic Tumor Detection using CT Images

An academic research prototype and end-to-end machine learning system designed to detect pancreatic tumors from abdominal computed tomography (CT) images.

This project implements a domain-specific **3-step CT image preprocessing pipeline**, extracts radiomic texture features for a **Baseline Support Vector Machine (SVM)** classifier, trains a **Deep Learning 2D CNN**, provides an interactive **Streamlit Web Application** with **Grad-CAM explainability**, and includes a ready-to-run **Google Colab Notebook**.

---

## 🌟 Key Highlights

- **3-Step Domain-Specific CT Preprocessing**:
  1. *Step 1: Pancreatic HU Windowing* (Window Level $WL = 40\text{ HU}$, Window Width $WW = 350\text{ HU}$) to isolate retroperitoneal soft-tissue contrast while eliminating dense skeletal bone and visceral bowel gas artifacts.
  2. *Step 2: Edge-Preserving Denoising* (Bilateral filtering) to suppress high-frequency CT quantum mottle while preserving delicate pancreatic parenchymal and tumor margins.
  3. *Step 3: Contrast Enhancement (CLAHE) & Normalization* (Adaptive histogram equalization with $8 \times 8$ grid tiles) to accentuate subtle hypoattenuating pancreatic lesions, followed by uniform resizing ($224 \times 224$) and $[0, 1]$ floating-point normalization.
- **Machine Learning Baseline (SVM)**: Feature extraction combining first-order intensity moments (mean, variance, skewness, kurtosis, percentiles) and Haralick GLCM texture metrics (contrast, dissimilarity, homogeneity, energy, correlation, ASM) classified by an RBF Support Vector Machine.
- **Deep Learning Model (2D CNN)**: 4-stage convolutional architecture with Batch Normalization, Dropout regularization ($p=0.4$), and Adaptive Average Pooling, with Grad-CAM heatmaps showing lesion localization.
- **Comparative Evaluation**: Side-by-side benchmarking across Accuracy, Precision, Recall / Sensitivity, Specificity, F1-Score, and ROC-AUC.
- **Interactive Streamlit Web Dashboard**: Live multi-step preprocessing viewer, real-time prediction card with probability gauges, Grad-CAM overlays, and benchmark charts.
- **Ready-for-Colab**: Includes `pancreatic_tumor_detection.ipynb` for instant execution in Google Colab with GPU acceleration.

---

## 📖 Literature Survey Context

This project draws insight from recent advances in medical imaging and computed tomography:

> **Selected Reference Paper**:  
> *“Pancreatic tumor detection in computed tomography images through a rotary positional siamese vision transformer”*  
> **Authors**: M. Abinaya, M. Kalamani, and J. Haritha (2026).  
> **Journal**: *Scientific Reports*.  
> **Key Insights**: Discusses CT-based pancreatic tumor detection using a Siamese Vision Transformer combining the TCIA and MSD datasets. The paper emphasizes that because pancreatic tumors are frequently isodense or minimally hypoattenuating compared to healthy parenchyma, raw CT images cannot simply be fed into generic networks without specialized abdominal contrast standardization.

---

## ⚠️ Academic Prototype & Scientific Limitation

> [!IMPORTANT]
> **Scientific Limitation**: This software is an **academic research prototype**. Its output represents a machine learning model prediction for research, study, and educational demonstration, **not a confirmed cancer diagnosis**. A CT image alone cannot establish a clinical diagnosis without comprehensive histological biopsy, clinical correlation, and radiological board review.

---

## 📁 Project Structure

```
pancreatic_tumor_detection/
│
├── README.md                          # Comprehensive project documentation
├── requirements.txt                   # Python dependencies
├── run_pipeline.py                    # Master script to run end-to-end pipeline
├── app.py                             # Interactive Streamlit Web Application
├── pancreatic_tumor_detection.ipynb   # Complete Google Colab notebook
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py               # 3-Step CT Preprocessing (Windowing, Denoising, CLAHE)
│   ├── feature_extraction.py          # GLCM texture & statistical feature extraction
│   ├── dataset.py                     # CT phantom generator & dataset loaders
│   ├── svm_model.py                   # Baseline SVM training, scaling & inference
│   ├── cnn_model.py                   # 2D CNN architecture, training & Grad-CAM
│   └── evaluate.py                    # Comparative metrics, ROC curves & confusion matrices
│
├── data/
│   ├── raw/
│   │   ├── tumor/                     # Tumor CT slices
│   │   └── normal/                    # Normal pancreatic CT slices
│   └── sample_demo/                   # Curated demo slices for UI testing
│
└── models/
    ├── svm_model.joblib               # Trained SVM model and scaler
    ├── cnn_model.pt                   # Trained PyTorch CNN model weights
    ├── evaluation_results.json        # Quantitative benchmark results
    ├── metrics_comparison.png         # Multi-metric comparison bar chart
    ├── roc_curve.png                  # Overlaid ROC curves (SVM vs. CNN)
    └── confusion_matrices.png         # Side-by-side confusion matrices
```

---

## 🚀 Quick Start Guide

### 1. Installation

Clone or open the project folder in your terminal:
```bash
cd pancreatic_tumor_detection
pip install -r requirements.txt
```

### 2. Run the End-to-End Pipeline

Execute the master pipeline script:
```bash
python run_pipeline.py
```
This script will:
1. Synthesize a realistic benchmark dataset of abdominal CT phantoms if no data exists.
2. Execute the **3-Step Preprocessing Pipeline** across all slices.
3. Extract radiomic & GLCM features and train the **Baseline SVM**.
4. Train the **2D CNN Deep Learning model** with early checkpointing.
5. Perform comparative evaluation on the held-out test split, saving metric charts and JSON summaries to `models/`.

### 3. Launch the Streamlit Web Application

Launch the interactive dashboard locally:
```bash
streamlit run app.py
```
The application will open in your web browser at `http://localhost:8501`.

---

## 🔬 The 3-Step Preprocessing Pipeline Explained

Medical CT images differ fundamentally from standard photography. Intensities represent calibrated electron densities in Hounsfield Units (HU):
- Air: $-1000\text{ HU}$
- Fat: $-100\text{ to }-50\text{ HU}$
- Pancreatic Parenchyma: $+30\text{ to }+50\text{ HU}$
- Bone: $+200\text{ to }+1000\text{ HU}$

| Step | Technique | Medical Justification |
| :--- | :--- | :--- |
| **Step 1: HU Windowing** | $WL = 40\text{ HU}, WW = 350\text{ HU}$ (maps $[-135, +215]\text{ HU} \rightarrow [0, 255]$) | Suppresses dense vertebral bone and intestinal gas, isolating the abdominal soft-tissue spectrum where the pancreas resides. |
| **Step 2: Denoising** | Bilateral Filtering ($d=5, \sigma_{\text{color}}=50, \sigma_{\text{space}}=50$) | Suppresses CT quantum mottle (radiation noise) while preserving steep intensity gradients at organ and tumor margins. |
| **Step 3: CLAHE & Norm** | Contrast-Limited Adaptive Histogram Equalization ($8\times 8$ tiles, clip $2.5$) | Amplifies local contrast around subtle hypoattenuating tumors without over-amplifying background noise; resizes to $224\times 224$ and normalizes to $[0, 1]$. |

---

## 📊 Connecting Real Clinical Datasets

To evaluate on official public challenge datasets:
1. **PANORAMA Dataset**: Download axial CT volumes from the [Radboudumc Grand Challenge](https://panorama.grand-challenge.org/).
2. **TCIA Pancreas-CT**: Download the 82 abdominal CT scans from [The Cancer Imaging Archive](https://wiki.cancerimagingarchive.net/display/Public/Pancreas-CT).
3. **MSD Task07 Pancreas**: Download the 420 portal-venous phase CT volumes from the [Medical Segmentation Decathlon](http://medicaldecathlon.com/).
4. Export axial 2D slices containing the pancreatic region into:
   - `data/raw/tumor/` (slices with confirmed tumor lesions)
   - `data/raw/normal/` (slices of healthy pancreatic parenchyma)
5. Re-run `python run_pipeline.py`.

---

## ☁️ Google Colab Execution

To run in Google Colab:
1. Upload the `pancreatic_tumor_detection.ipynb` file to Google Drive or open it directly in [Google Colab](https://colab.research.google.com/).
2. Select **Runtime** $\rightarrow$ **Change runtime type** $\rightarrow$ **T4 GPU**.
3. Run the notebook cells sequentially to experience full GPU acceleration!
