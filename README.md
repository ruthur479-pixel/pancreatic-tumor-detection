
# An Adaptive Image Preprocessing Framework for Pancreatic CT Image Analysis

### Conference Paper Implementation & Machine Learning System

An academic research prototype and medical image processing system for pancreatic tumor detection from Computed Tomography (CT) images.

This repository implements **Objective 1: Controlled Preprocessing Ablation Study (E1 to E7)**, evaluates **Quantitative Image Quality Assessment (IQA)** metrics, compares downstream classification performance using Support Vector Machine (SVM) and Convolutional Neural Network (CNN) models, and provides an interactive **Streamlit Web Dashboard** and a **Google Colab Jupyter Notebook**.

---

## 🌟 Key Highlights & Research Contributions

### 1. Controlled Preprocessing Ablation Experiments (E1 to E7)

The framework evaluates seven image preprocessing configurations to study their effects on CT image quality and downstream classification performance.

- **E1:** Original images (raw CT images without preprocessing).
- **E2:** Normalization only (Min-Max scaling to [0, 1]).
- **E3:** CLAHE (Contrast-Limited Adaptive Histogram Equalization).
- **E4:** Median filtering followed by normalization.
- **E5:** Gaussian filtering followed by normalization.
- **E6:** Bilateral filtering followed by normalization.
- **E7:** Proposed Adaptive Preprocessing:
  Adaptive pancreatic soft-tissue windowing → Bilateral edge-preserving denoising → CLAHE enhancement → [0, 1] normalization.

### 2. Quantitative Image Quality Assessment (IQA)

The framework evaluates image quality using the following metrics:

- **RMS Contrast:** Measures image intensity variation using standard deviation.
- **Signal-to-Noise Ratio (SNR):** Estimates the relationship between signal strength and noise, expressed in decibels (dB).
- **Shannon Information Entropy:** Measures image information content and intensity distribution.
- **Edge Preservation Index (EPI):** Evaluates how well image edges are preserved after preprocessing.

### 3. Dataset Architecture

The project supports a structured CT image dataset containing normal and pancreatic tumor image categories, organized into training and testing partitions.

**Dataset Availability**

The CT image dataset is not included in this GitHub repository because its original source and usage licence have not yet been verified.

Users who want to run the complete training and evaluation pipeline must obtain an appropriately licensed dataset from an authorized source and organize it according to the folder structure expected by the project.

This repository includes the project source code, trained model files, experimental result files, notebook, and documentation.

### 4. Controlled Downstream Diagnostic Evaluation

The framework supports two classification approaches:

- **Support Vector Machine (SVM):** Uses radiomic, GLCM texture, and statistical intensity features.
- **Convolutional Neural Network (CNN):** Uses a 2D CNN architecture for image classification.

Evaluation metrics include:

- Accuracy
- Sensitivity (Recall)
- Specificity
- Precision
- F1-Score
- ROC-AUC

**Explainability:** Grad-CAM heatmaps are used to visualize image regions that contribute to CNN predictions.

### 5. Interactive Streamlit Web Dashboard

The project provides a multi-tab Streamlit application featuring:

- E1–E7 preprocessing comparison.
- Image quality assessment metrics.
- Interactive preprocessing pipeline inspection.
- Single-slice prediction interface.
- Grad-CAM visualization.
- SVM and CNN performance comparison.
- Dataset exploration interface.
- Conference paper information.

---

## 📊 Objective 1: Ablation Study Experimental Results

The following are the experimental results recorded by the project for the evaluated dataset and test split.

| Exp | Image Processing Method | RMS Contrast | SNR (dB) | Shannon Entropy | EPI | Test Accuracy (%) | Sensitivity (%) | F1-Score (%) |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **E1** | Original images | 0.197 | 21.64 | 4.88 | 0.993 | 100.0 | 100.0 | 100.0 |
| **E2** | Normalization only | 0.214 | 21.64 | 4.95 | 0.993 | 93.3 | 86.7 | 92.9 |
| **E3** | CLAHE | 0.234 | 18.83 | 5.77 | 0.868 | 76.7 | 80.0 | 77.4 |
| **E4** | Median filtering + normalization | 0.224 | 23.11 | 4.18 | 0.725 | 100.0 | 100.0 | 100.0 |
| **E5** | Gaussian filtering + normalization | 0.223 | 28.90 | 4.45 | 0.557 | 100.0 | 100.0 | 100.0 |
| **E6** | Bilateral filtering + normalization | 0.224 | 24.74 | 4.36 | 0.694 | 100.0 | 100.0 | 100.0 |
| **E7** | Proposed Adaptive Preprocessing | **0.357** | 25.80 | **6.49** | 0.592 | 100.0 | 100.0 | 100.0 |

### Key Findings

1. **RMS Contrast:** E7 recorded an RMS contrast value of 0.357, compared with 0.197 for E1.
2. **Information Entropy:** E7 recorded the highest Shannon entropy value of 6.49 bits among the evaluated configurations.
3. **Signal-to-Noise Ratio:** E5 recorded the highest SNR of 28.90 dB, while E7 recorded 25.80 dB.
4. **Classification Performance:** The recorded results show 100% test accuracy for E1, E4, E5, E6, and E7 on the evaluated test split.

These results are specific to the dataset, experimental setup, and test split used. They should not be interpreted as a guarantee of performance on independent clinical datasets.

---

## 📖 Literature Survey Context

**Selected Reference Paper**

*Pancreatic tumor detection in computed tomography images through a rotary positional siamese vision transformer.*

**Authors:** M. Abinaya, M. Kalamani, and J. Haritha.

**Journal:** Scientific Reports.

This research is relevant to pancreatic tumor detection using CT images and deep learning approaches. It provides background for studying image preprocessing and feature representation in pancreatic CT analysis.

**Note:** Verify the complete publication details, publication year, DOI, and dataset information from the original journal publication before using this reference in the final conference paper.

---

## ⚠️ Academic Prototype & Scientific Disclaimer

This software is an **academic research prototype** developed for educational and research purposes.

The predictions and visualizations produced by the system are intended for experimentation and demonstration. They are not a confirmed clinical cancer diagnosis and must not be used as a substitute for professional medical evaluation.

Clinical diagnosis requires appropriate radiological interpretation, clinical information, and further medical investigations when indicated.

---

## 📁 Repository Structure

```text
pancreatic_tumor_detection/
│
├── README.md
├── requirements.txt
├── run_objective1_experiments.py
├── run_pipeline.py
├── app.py
├── pancreatic_tumor_detection.ipynb
├── create_notebook.py
├── test_adaptive_preprocessing.py
├── test_app.py
├── test_quick.py
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── adaptive_preprocessing.py
│   ├── ct_io.py
│   ├── image_quality.py
│   ├── feature_extraction.py
│   ├── dataset.py
│   ├── svm_model.py
│   ├── cnn_model.py
│   └── evaluate.py
│
└── models/
    ├── objective1_ablation_results.json
    ├── objective1_classification_ablation.png
    ├── objective1_iqa_metrics.png
    ├── svm_model.joblib
    ├── cnn_model.pt
    ├── metrics_comparison.png
    ├── roc_curve.png
    └── confusion_matrices.png
```

**Note:** The CT image dataset is not included in this repository. Some application features and training scripts may require a separately obtained dataset.

---

## 💻 Technologies Used

- **Programming Language:** Python
- **Web Framework:** Streamlit
- **Image Processing:** OpenCV, NumPy
- **Machine Learning:** Scikit-learn
- **Deep Learning:** PyTorch
- **Image Analysis:** Scikit-image
- **Data Visualization:** Matplotlib
- **Development Environment:** VS Code / Google Colab
- **Version Control:** Git and GitHub

---

## 🚀 Quick Execution Guide

### 1. Clone the GitHub Repository

```bash
git clone https://github.com/ruthur479-pixel/pancreatic-tumor-detection.git
cd pancreatic-tumor-detection
```

### 2. Create a Python Virtual Environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the Streamlit Web Application

```bash
python -m streamlit run app.py
```

Open the following address in your browser:

http://localhost:8501

### 5. Run Objective 1 Experiments

After obtaining and arranging an appropriately licensed CT dataset in the expected folder structure, execute:

```bash
python run_objective1_experiments.py
```

### 6. Run the Complete Training Pipeline

After configuring the required dataset:

```bash
python run_pipeline.py
```

### 7. Run Using Google Colab

1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `pancreatic_tumor_detection.ipynb`.
3. Select Runtime → Change runtime type.
4. Choose an available GPU runtime if required.
5. Follow the notebook instructions and execute the cells.

**Important:** The notebook and training scripts may require dataset path configuration and dataset upload or authorized cloud storage access.

---

## 👩‍💻 Project Purpose

This project explores how adaptive image preprocessing techniques can improve the visual quality of pancreatic CT images and how different preprocessing configurations affect downstream machine learning classification.

The main objective is to develop and evaluate an image preprocessing framework that can be integrated with machine learning techniques for academic pancreatic CT image analysis.

---

## 📜 License

No open-source licence has currently been specified for this repository. Please contact the repository owner before redistributing or reusing its contents.

---

**Project:** An Adaptive Image Preprocessing Framework for Pancreatic CT Image Analysis

**Domain:** Medical Image Processing | Machine Learning | Deep Learning
