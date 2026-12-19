# Machine Learning-Based Pancreatic Tumor Detection Using CT Images
### Adaptive CT Image Preprocessing & Diagnostic Analysis Framework

An academic research prototype and end-to-end medical image processing system for pancreatic tumor detection from 2D CT slices and 3D CT volumes.

This repository combines:
1. **7 Advanced & Adaptive CT Preprocessing Techniques** (`src/adaptive_preprocessing.py`, `src/ct_io.py`) supporting both 2D slices (PNG/JPG/TIFF/DICOM) and 3D volumes (NIfTI `.nii`/`.nii.gz` & DICOM series).
2. **Objective 1: Controlled Preprocessing Ablation Study (E1–E7)** (`run_objective1_experiments.py`) evaluating Contrast, SNR, Shannon Entropy, Edge Preservation Index (EPI), and downstream classification accuracy.
3. **Baseline Machine Learning (SVM) & Deep Learning (2D CNN + Grad-CAM)** models (`models/svm_model.joblib`, `models/cnn_model.pt`).
4. **Interactive Streamlit Web Dashboard** (`app.py`) with an Adaptive Preprocessing Workbench, side-by-side Original vs. Processed views, step-by-step Before/After comparisons, and model predictions.

---

## 🌟 Implemented Features & Preprocessing Techniques

### 1. Advanced & Adaptive 2D/3D CT Preprocessing Lab
- **Hounsfield Unit (HU) Windowing**: Pancreatic soft-tissue presets (`WL=40, WW=350`, Portal Venous, Narrow Detail, General) that isolate parenchyma while preserving original HU intensity scale metadata.
- **Non-Local Means (NLM) Filtering**: Patch-based denoising to suppress CT quantum mottle while preserving tumour boundaries.
- **Bilateral Filtering**: Edge-preserving smoothing using OpenCV (2D) and SimpleITK / slice-wise fallback (3D).
- **Wavelet-Based Denoising**: Multi-resolution 2D & 3D DWT soft/hard thresholding using Donoho-Johnstone MAD noise estimation (`PyWavelets` with an exact pure-NumPy DWT fallback if native `.pyd` extensions are blocked by Windows Application Control).
- **3D Isotropic Resampling**: Standardizes voxel spacing (e.g., `1.0 x 1.0 x 1.0` mm) using `SimpleITK`, `MONAI Spacing`, or `SciPy` while preserving spatial metadata.
- **Region of Interest (ROI) Extraction**: Supports Mask-Guided (from segmentation annotation), Automated Abdominal Body Foreground Crop, or Manual Bounding Box — **never assuming tumour location without annotation**.
- **Z-Score Normalization**: Foreground-aware zero-mean, unit-variance standardization prior to AI inference.
- **Adaptive Decision Engine**: Inspects raw scan SNR, noise $\sigma$, contrast, edge density, background fraction, and voxel anisotropy to recommend *only* suitable preprocessing steps instead of blindly stacking every filter.

### 2. Controlled Ablation Study (E1 to E7) & Benchmark
- Evaluates **E1** (Original), **E2** (Normalization only), **E3** (CLAHE), **E4** (Median + norm), **E5** (Gaussian + norm), **E6** (Bilateral + norm), and **E7** (Proposed Adaptive Preprocessing) under an identical data split and classifier.

---

## 💻 Windows Installation & Setup (Step-by-Step)

Follow these instructions on any **Windows 10 / Windows 11** laptop:

### Prerequisites
- **Python 3.10 – 3.14** installed (with **"Add python.exe to PATH"** checked during installation)
- **Git** (or download the repository ZIP from GitHub and extract it)

### Step 1: Clone or Download the Repository
Open **PowerShell** (or Command Prompt) in the folder where you want to store projects and run:
```powershell
git clone https://github.com/<YOUR_USERNAME>/pancreatic-tumor-detection.git
cd pancreatic-tumor-detection
```
*(If you downloaded a ZIP from GitHub instead, extract it, open PowerShell inside the extracted `pancreatic_tumor_detection` folder, and continue to Step 2.)*

### Step 2: Create and Activate a Virtual Environment
Creating a virtual environment isolates dependencies cleanly on your laptop:
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```
> **PowerShell Execution Policy Note:**  
> If `.\venv\Scripts\Activate.ps1` gives a script-execution error on Windows, either run:
> ```powershell
> Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
> .\venv\Scripts\Activate.ps1
> ```
> or activate using Command Prompt (`cmd.exe`) with:
> ```cmd
> venv\Scripts\activate.bat
> ```

### Step 3: Install Dependencies
Upgrade `pip` and install all required packages from `requirements.txt`:
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```
> **Windows Application Control Note:**  
> On Windows machines with strict Application Control policies that block certain third-party `.pyd`/`.exe` binaries (`streamlit.exe`, `PyWavelets`, or `SimpleITK`), `python -m streamlit` runs safely through Python, and the preprocessing pipeline automatically activates its built-in `NumPy` DWT, `SciPy`, and `pydicom` fallbacks with zero loss of functionality.

---

## 🚀 Exact Command to Launch the Application

From inside the project folder (with your virtual environment activated), run:
```powershell
python -m streamlit run app.py
```
Your default browser will open automatically at **`http://localhost:8501`**.

---

## 📦 Datasets & Trained Models Availability

### Included in This Repository
All relative directories work automatically out of the box after cloning:
- **`data/sample_demo/`**: Curated 2D CT slices for immediate interactive testing.
- **`pancreatic_ct/DATASET/`**: Partitioned benchmark dataset (`train/train/{normal, pancreatic_tumor}` and `test/test/{normal, pancreatic_tumor}`).
- **`models/`**:
  - `svm_model.joblib` — Pre-trained Baseline SVM + `StandardScaler`
  - `cnn_model.pt` — Pre-trained 2D CNN PyTorch weights
  - `evaluation_results.json`, `objective1_ablation_results.json`, and comparison plots

### Obtaining Real Clinical Pancreatic CT Datasets (Optional)
To train or evaluate on real hospital scans, download any of these public datasets and place 2D axial slices into `data/raw/{tumor, normal}` or `pancreatic_ct/DATASET/{train/train, test/test}/{normal, pancreatic_tumor}`, or upload `.nii`/`.nii.gz`/`.dcm` files directly in the Streamlit sidebar:
1. **PANORAMA Dataset**: [Radboudumc PANORAMA Grand Challenge](https://panorama.grand-challenge.org/)
2. **TCIA Pancreas-CT**: [The Cancer Imaging Archive (Pancreas-CT)](https://wiki.cancerimagingarchive.net/display/Public/Pancreas-CT)
3. **MSD Task07 Pancreas**: [Medical Segmentation Decathlon](http://medicaldecathlon.com/)

### Re-Training Models or Running Tests Locally
If `models/` files are ever missing or if you add your own clinical dataset slices:
```powershell
# Re-train SVM and 2D CNN models
python run_pipeline.py

# Run Objective 1 controlled ablation study (E1-E7)
python run_objective1_experiments.py

# Run automated verification suites
python test_app.py
python test_adaptive_preprocessing.py
```

---

## 📁 Project Structure

```
pancreatic_tumor_detection/
├── README.md                            # Setup guide & documentation
├── requirements.txt                     # Python dependencies
├── .gitignore                           # Excludes venvs, caches, temp files & credentials
├── .streamlit/
│   └── config.toml                      # Portable Streamlit server config
├── app.py                               # Interactive Streamlit Web Dashboard
├── run_pipeline.py                      # End-to-end training & benchmark script
├── run_objective1_experiments.py        # Objective 1 ablation study (E1-E7)
├── pancreatic_tumor_detection.ipynb     # Google Colab notebook (GPU ready)
├── test_app.py                          # App & model verification tests
├── test_adaptive_preprocessing.py       # 2D/3D 7-technique & adaptive pipeline tests
│
├── src/
│   ├── __init__.py
│   ├── ct_io.py                         # Read-only 2D/3D CT loader (PNG/JPG/DICOM/NIfTI)
│   ├── adaptive_preprocessing.py        # 7 preprocessing techniques & adaptive engine
│   ├── preprocessing.py                 # 3-step pipeline, E1-E7 registry & unified exports
│   ├── image_quality.py                 # RMS Contrast, SNR (dB), Entropy & EPI metrics
│   ├── feature_extraction.py            # Radiomic & GLCM texture feature extraction
│   ├── dataset.py                       # Relative dataset loaders & split utilities
│   ├── svm_model.py                     # Baseline SVM classifier
│   ├── cnn_model.py                     # 2D CNN architecture & Grad-CAM explainability
│   └── evaluate.py                      # ROC, confusion matrix & comparison plots
│
├── data/
│   ├── raw/                             # Raw CT slices (tumor/ & normal/)
│   └── sample_demo/                     # Curated demo CT slices
│
├── pancreatic_ct/
│   └── DATASET/                         # Train/Test split dataset hierarchy
│
└── models/
    ├── svm_model.joblib                 # Trained SVM classifier
    ├── cnn_model.pt                     # Trained 2D CNN weights
    └── *.json / *.png                   # Benchmark summaries & plots
```

---

## ☁️ Google Colab Execution (Optional)

1. Upload `pancreatic_tumor_detection.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Select **Runtime** $\rightarrow$ **Change runtime type** $\rightarrow$ **T4 GPU**.
3. Run all cells sequentially.

---

## 📖 Literature Reference & Disclaimer

- **Literature Reference**: M. Abinaya, M. Kalamani, and J. Haritha (2026), *“Pancreatic tumor detection in computed tomography images through a rotary positional siamese vision transformer”*, *Scientific Reports*.
- **Academic Research Prototype Disclaimer**: This software is an academic research prototype. Outputs represent machine learning model predictions for research, education, and screening demonstration—**not a confirmed clinical cancer diagnosis**. A CT image alone cannot establish a clinical diagnosis without histological biopsy and radiological review.
