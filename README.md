# Machine Learning Based Pancreatic Tumor Detection Using CT Images
### Conference Edition: *An Adaptive Image Preprocessing Framework for Pancreatic CT Image Analysis*

An academic research prototype and end-to-end medical image processing system for pancreatic tumor detection from 2D CT slices and 3D CT volumes.

---

## Project Overview

Pancreatic Ductal Adenocarcinoma (PDAC) is difficult to detect on computed tomography (CT) scans due to subtle soft-tissue attenuation differences ($15\text{–}25\text{ HU}$ contrast between lesion and normal parenchyma), CT quantum noise, and surrounding high-density bone or gas structures. Many studies train a classifier on a fixed preprocessing pipeline without quantifying how individual preprocessing choices alter image quality and downstream predictions.

### Objectives
1. Implement and compare **10 CT preprocessing techniques (`T1–T10`)** in a single side-by-side frame (`2×5` grid) for any uploaded or selected CT slice.
2. Provide an **Adaptive & 7-Technique 2D/3D CT Preprocessing Lab** (`HU Windowing`, `NLM`, `Bilateral`, `Wavelet`, `3D Isotropic Resampling`, `ROI Extraction`, and `Z-Score Normalization`) that inspects scan characteristics rather than blindly applying every filter.
3. Run a controlled **Objective 1 Ablation Study (`E1–E7`, extendable to `E1–E10`)** using quantitative Image Quality Assessment (IQA) metrics: **RMS Contrast**, **Signal-to-Noise Ratio (SNR dB)**, **Shannon Entropy (bits)**, and **Edge Preservation Index (EPI)**.
4. Extract **19 radiomic, GLCM texture, and Sobel edge features** for a **Baseline RBF-SVM** classifier and compare against a **2D Convolutional Neural Network (CNN)** with **Grad-CAM** explainability.

---

## Technologies Used

- **Language:** Python (`3.10 – 3.14`)
- **Image Processing:** OpenCV (`opencv-python`), NumPy, SciPy, scikit-image, Pillow, PyWavelets (`PyWavelets`)
- **Medical Imaging Formats:** SimpleITK, NiBabel (`nibabel`), PyDICOM (`pydicom`), MONAI
- **Machine Learning & Deep Learning:** scikit-learn, joblib, PyTorch (`torch`)
- **Visualization & UI:** Matplotlib, Pandas, Streamlit

---

## Implemented Preprocessing, IQA, Feature Extraction & Models

### 1. 10-Technique Single-Frame Comparison (`src/ten_techniques.py`)
Uploading or selecting a CT slice evaluates all 10 techniques on the exact same input image and renders a downloadable `2×5` PNG frame with per-technique IQA metrics, equal-weight (`25%` each) Composite IQA Score (`0–100`), and SVM/CNN predictions:
- **T1:** Original CT Image (resized to `224×224`, scaled `[0, 1]`)
- **T2:** Min-Max Normalization (`[0, 1]` linear stretching)
- **T3:** CLAHE (`clipLimit=2.5`, `tileGridSize=(8, 8)`)
- **T4:** Median Filtering (`ksize=3`) + Min-Max Normalization
- **T5:** Gaussian Filtering (`ksize=(5, 5)`, `sigmaX=1.0`) + Min-Max Normalization
- **T6:** Bilateral Filtering (`d=5`, `sigmaColor=50.0`, `sigmaSpace=50.0`) + Min-Max Normalization
- **T7:** Non-Local Means Denoising (`apply_nlm_filtering`, adaptive `h`, `patch_size=5`, `patch_distance=6`) + Normalization
- **T8:** Wavelet Denoising (`apply_wavelet_denoising`, `db2`, `level=2`, `soft` MAD thresholding) + Normalization
- **T9:** HU Windowing (`WL=40, WW=350`, 2%–98% percentile fallback on 8-bit images) + Foreground Z-Score Normalization
- **T10:** Proposed Adaptive Preprocessing (`HU/percentile windowing -> Bilateral denoising -> CLAHE -> 224×224 [0, 1]`, matching `E7`)

### 2. Adaptive & 7-Technique 2D/3D Lab (`src/adaptive_preprocessing.py`, `src/ct_io.py`)
- Supports 2D slices (`PNG`, `JPG`, `TIFF`, `BMP`, single `DICOM`) and 3D volumes (`NIfTI .nii/.nii.gz`, `DICOM` series) read-only without mutating source files.
- Extracts calibrated Hounsfield Units (`RescaleSlope` / `RescaleIntercept`) and voxel spacing when present.
- Includes `apply_roi_extraction` (`foreground`, `manual_box`, `mask_guided` — never assuming tumor location without annotation), `apply_3d_isotropic_resampling` (`SimpleITK`/`MONAI`/`SciPy`), `apply_anisotropic_diffusion`, and `recommend_adaptive_pipeline` based on measured SNR, MAD noise $\sigma$, contrast, edge density, background ratio, and voxel anisotropy.

### 3. Image Quality Assessment (`src/image_quality.py`)
- **RMS Contrast** & Michelson Contrast
- **SNR (linear & dB)** via Gaussian high-frequency noise residual ($\sigma = 1.0$)
- **Shannon Entropy (bits)** from 256-bin histogram
- **Edge Preservation Index (EPI)** via $3 \times 3$ Laplacian correlation against raw CT
- **Composite IQA Score (`0–100`)**: Min-max normalizes the 4 metrics across the 10 compared techniques and weights each equally (`25%` each).

### 4. Feature Extraction & Classification (`src/feature_extraction.py`, `src/svm_model.py`, `src/cnn_model.py`)
- **19 Handcrafted Features (SVM Branch):** 10 first-order statistics (`mean`, `std`, `variance`, `skewness`, `kurtosis`, percentiles `p10/p25/p50/p75/p90`), 6 Haralick GLCM properties (`contrast`, `dissimilarity`, `homogeneity`, `energy`, `correlation`, `asm` quantized to 32 levels, distance `1`, averaged over $0^\circ, 45^\circ, 90^\circ, 135^\circ$), and 3 Sobel gradient edge features (`edge_mean`, `edge_std`, `edge_max`).
- **Baseline SVM:** `StandardScaler` fit on training split only + `SVC(C=2.0, kernel="rbf", gamma="scale", probability=True, random_state=42)`.
- **2D CNN + Grad-CAM:** 4-stage `PancreasCNN` (`32 -> 64 -> 128 -> 256` channels, `3×3` conv + `BatchNorm2d` + `ReLU` + pooling, `Dropout(0.3/0.2)`, `Linear(1024, 64) -> Linear(64, 2)`), plus Grad-CAM gradient hooks on Stage 4 (`conv4`) overlaid with `COLORMAP_JET`.

---

## Saved Experimental Results (Source of Truth: `models/*.json`)

All figures below come directly from the synthetic phantom benchmarks saved in `models/` (generated deterministically by `src/dataset.py` with `seed=42`, not real clinical patient scans):

1. **SVM vs. 2D CNN Benchmark (`models/evaluation_results.json`, `70` synthetic slices, `14` held-out test slices):**
   - **Baseline SVM:** Accuracy `100.0%`, Precision `100.0%`, Sensitivity `100.0%`, Specificity `100.0%`, F1-Score `100.0%`, ROC-AUC `1.000` (`TP=7, FP=0, TN=7, FN=0`)
   - **2D CNN:** Accuracy `50.0%`, Precision `50.0%`, Sensitivity `100.0%`, Specificity `0.0%`, F1-Score `66.7%`, ROC-AUC `1.000` (`TP=7, FP=7, TN=0, FN=0`) — predicts the positive class for all test samples due to the very small synthetic dataset (`45` train / `11` val / `14` test slices).

2. **Objective 1 Ablation `E1–E7` (`models/objective1_ablation_results.json`, `80` train / `30` test slices):**
   - `E7` (**Proposed Adaptive Preprocessing**) achieved the highest RMS Contrast (`0.357`) and Shannon Entropy (`6.492 bits`) with SNR `25.80 dB`, EPI `0.592`, and `100.0%` SVM test accuracy (matching `E1`, `E4`, `E5`, `E6` on the synthetic phantom test set, while `E3` CLAHE alone dropped SNR to `18.83 dB` and accuracy to `76.7%`).

3. **10-Technique Dataset Benchmark (`models/ten_technique_benchmark.json`, `80` train / `30` test slices):**
   - `T10` (**Proposed Adaptive Preprocessing**) ranked `#1` (`Score = 76.07/100`, `100.0%` SVM test accuracy, `1.000` ROC-AUC), followed by `T2` (`48.91`), `T3` (`48.20`), `T1` (`45.64`), `T5` (`42.87`), `T8` (`40.51`), `T6` (`39.00`), `T4` (`35.80`), `T7` (`35.78`), and `T9` (`34.54`).

---

## Streamlit Dashboard Features (`app.py`)

- **🏆 10-Technique Comparison (1 Frame):** Interactive `2×5` grid (`T1–T10`), PNG export, composite IQA ranking table, SVM/CNN predictions, and dataset benchmark runner.
- **🧪 Adaptive & 7-Technique CT Lab:** Automatic CT scan profiling, rule-based step recommendations, custom pipeline builder, side-by-side & step-by-step before/after views, and model inference.
- **🔬 Objective 1: Ablation Study (`E1–E7`):** Visual and tabular comparison plus saved ablation plots.
- **🔍 3-Step Pipeline Inspection:** Interactive windowing, denoising, and CLAHE sliders.
- **🎯 Diagnostic Prediction & Grad-CAM:** SVM and 2D CNN inference with Grad-CAM heatmap overlay.
- **📊 SVM vs. CNN Benchmark:** Saved ROC curve, metric bar charts, and confusion matrices.
- **📂 Dataset Architecture & 📄 Conference Paper:** Dataset hierarchy overview and methodology summary.

---

## Windows Installation & Execution (Step-by-Step)

### Step 1: Clone the Repository
```powershell
git clone https://github.com/ruthur479-pixel/pancreatic-tumor-detection.git
cd pancreatic-tumor-detection
```

### Step 2: Create and Activate a Virtual Environment
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```
*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, or use Command Prompt with `venv\Scripts\activate.bat`.)*

### Step 3: Install Dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Launch the Streamlit Application
```powershell
python -m streamlit run app.py
```
Open **`http://localhost:8501`** in your browser.

### Optional: Re-Train Models, Run Ablation Studies, or Run Tests
```powershell
python run_pipeline.py
python run_objective1_experiments.py
python run_objective1_experiments.py --ten
python test_quick.py
python test_app.py
python test_adaptive_preprocessing.py
```

---

## Project Folder Structure

```text
pancreatic_tumor_detection/
├── README.md
├── requirements.txt
├── .gitignore
├── .streamlit/
│   └── config.toml
├── app.py
├── run_pipeline.py
├── run_objective1_experiments.py
├── create_notebook.py
├── pancreatic_tumor_detection.ipynb
├── test_quick.py
├── test_app.py
├── test_adaptive_preprocessing.py
├── src/
│   ├── __init__.py
│   ├── ct_io.py
│   ├── dataset.py
│   ├── preprocessing.py
│   ├── adaptive_preprocessing.py
│   ├── ten_techniques.py
│   ├── image_quality.py
│   ├── feature_extraction.py
│   ├── svm_model.py
│   ├── cnn_model.py
│   └── evaluate.py
├── data/
│   ├── raw/                             # Synthetic CT phantom slices (normal/ & tumor/)
│   └── sample_demo/                     # Curated demo CT slices
├── pancreatic_ct/
│   └── DATASET/                         # Partitioned synthetic train/test splits
└── models/
    ├── svm_model.joblib                 # Trained RBF-SVM + StandardScaler
    ├── cnn_model.pt                     # Trained 2D CNN weights
    ├── evaluation_results.json
    ├── objective1_ablation_results.json
    ├── ten_technique_benchmark.json
    └── *.png                            # ROC, confusion matrices, IQA & ablation plots
```

---

## Limitations & Future Scope

- **Synthetic Training & Evaluation Data:** Local datasets in `data/raw/` and `pancreatic_ct/DATASET/` are synthetic CT phantoms (`generate_ct_phantom`, `seed=42`); high SVM accuracy (`100%`) reflects easy separability of synthetic phantoms and does not imply clinical diagnostic performance.
- **2D CNN Sample Size:** Training on only `45` training / `11` validation slices led to majority/single-class collapse (`50.0%` accuracy on `14` test slices).
- **Future Work:** Validate on independently sourced clinical CT datasets (**PANORAMA**, **TCIA Pancreas-CT**, **MSD Task07 Pancreas**) using strict patient-level cross-validation, calibrated HU DICOM volumes, and 3D volumetric segmentation/classification backbones.

---

## Disclaimer & Literature Reference

- **Literature Reference:** M. Abinaya, M. Kalamani, and J. Haritha (2026), *“Pancreatic tumor detection in computed tomography images through a rotary positional siamese vision transformer”*, *Scientific Reports*.
- **Research Prototype Notice:** This application is an academic research prototype. Outputs are machine learning predictions for study and demonstration only — **not a confirmed clinical diagnosis**.
