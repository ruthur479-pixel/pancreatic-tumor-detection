"""
Streamlit Web Application: Pancreatic Tumor Detection using CT Images
Conference Edition: "An Adaptive Image Preprocessing Framework for Pancreatic CT Image Analysis"
Featuring:
  - Objective 1: Controlled Preprocessing Ablation Study (E1 to E7)
  - Quantitative Image Quality Assessment (Contrast, SNR, Entropy, Edge Preservation Index)
  - 3-Step Domain-Specific CT Preprocessing Pipeline
  - Baseline SVM vs. 2D CNN Comparative Evaluation
  - Explainable AI with Grad-CAM Saliency Heatmaps
  - Conference Dataset Architecture (train/train & test/test)
"""

import os
import sys
import json
from typing import Dict, Any, Tuple
import numpy as np
import cv2
import streamlit as st
import pandas as pd
from PIL import Image

# Setup paths
APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from src.preprocessing import (
    step1_hu_windowing, step2_denoising, step3_clahe_and_normalize,
    preprocess_ct_pipeline, EXPERIMENTS_REGISTRY
)
from src.image_quality import evaluate_image_quality
from src.dataset import generate_ct_phantom, load_conference_split
from src.svm_model import PancreaticSVMClassifier
from src.cnn_model import PancreaticCNNClassifier, TORCH_AVAILABLE


# Streamlit Page Config
st.set_page_config(
    page_title="Pancreatic Tumor Detection in CT | Conference Edition",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Conference Theme Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .conf-header {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 60%, #0369A1 100%);
        color: white;
        padding: 24px 28px;
        border-radius: 12px;
        margin-bottom: 24px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    .conf-tag {
        background-color: #38BDF8;
        color: #0F172A;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 4px 10px;
        border-radius: 9999px;
        display: inline-block;
        margin-bottom: 10px;
    }
    .conf-title {
        font-size: 1.95rem;
        font-weight: 700;
        margin: 0;
        line-height: 1.25;
    }
    .conf-subtitle {
        font-size: 1.0rem;
        color: #E2E8F0;
        margin-top: 6px;
        font-weight: 400;
    }
    .metric-box {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 14px;
        text-align: center;
    }
    .metric-val {
        font-size: 1.5rem;
        font-weight: 700;
        color: #0F172A;
    }
    .metric-lbl {
        font-size: 0.82rem;
        color: #64748B;
        font-weight: 500;
    }
    .tumor-badge {
        background-color: #FEE2E2;
        color: #B91C1C;
        font-size: 1.25rem;
        font-weight: 700;
        padding: 8px 16px;
        border-radius: 8px;
        display: inline-block;
        border: 2px solid #EF4444;
    }
    .normal-badge {
        background-color: #ECFDF5;
        color: #047857;
        font-size: 1.25rem;
        font-weight: 700;
        padding: 8px 16px;
        border-radius: 8px;
        display: inline-block;
        border: 2px solid #10B981;
    }
    .exp-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 12px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        text-align: center;
    }
    .exp-highlight {
        border: 2px solid #10B981;
        background-color: #F0FDF4;
    }
    .disclaimer-box {
        background-color: #FFFBEB;
        border-left: 4px solid #F59E0B;
        padding: 12px 16px;
        border-radius: 6px;
        margin: 14px 0px;
        font-size: 0.90rem;
        color: #92400E;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    """Cached loader for trained SVM and CNN models."""
    models_dir = os.path.join(APP_DIR, "models")
    svm_path = os.path.join(models_dir, "svm_model.joblib")
    cnn_path = os.path.join(models_dir, "cnn_model.pt")

    svm_inst = None
    if os.path.exists(svm_path):
        try:
            svm_inst = PancreaticSVMClassifier()
            svm_inst.load(svm_path)
        except Exception as e:
            st.sidebar.warning(f"Notice on SVM: {e}")

    cnn_inst = None
    if TORCH_AVAILABLE and os.path.exists(cnn_path):
        try:
            cnn_inst = PancreaticCNNClassifier(device="cpu")
            cnn_inst.load(cnn_path)
        except Exception as e:
            st.sidebar.warning(f"Notice on CNN: {e}")

    return svm_inst, cnn_inst


def get_demo_slices():
    """Fetches demo slices or generates fallback slices."""
    demo_dir = os.path.join(APP_DIR, "data", "sample_demo")
    os.makedirs(demo_dir, exist_ok=True)
    files = [f for f in os.listdir(demo_dir) if f.endswith((".png", ".jpg"))]
    if not files:
        t1 = generate_ct_phantom(has_tumor=True, size=256, seed=101)
        t2 = generate_ct_phantom(has_tumor=True, size=256, seed=102)
        n1 = generate_ct_phantom(has_tumor=False, size=256, seed=201)
        n2 = generate_ct_phantom(has_tumor=False, size=256, seed=202)
        cv2.imwrite(os.path.join(demo_dir, "demo_tumor_head.png"), t1)
        cv2.imwrite(os.path.join(demo_dir, "demo_tumor_body.png"), t2)
        cv2.imwrite(os.path.join(demo_dir, "demo_normal_case_1.png"), n1)
        cv2.imwrite(os.path.join(demo_dir, "demo_normal_case_2.png"), n2)
        files = os.listdir(demo_dir)

    return {f: os.path.join(demo_dir, f) for f in sorted(files) if f.endswith((".png", ".jpg"))}


def load_objective1_json():
    """Loads precomputed ablation experiment results."""
    json_path = os.path.join(APP_DIR, "models", "objective1_ablation_results.json")
    if os.path.exists(json_path):
        try:
            with open(json_path, "r") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def main():
    # Conference Header Banner
    st.markdown("""
    <div class="conf-header">
        <span class="conf-tag">Conference Paper Edition</span>
        <h1 class="conf-title">An Adaptive Image Preprocessing Framework for Pancreatic CT Image Analysis</h1>
        <div class="conf-subtitle">
            Controlled Ablation Study (E1–E7) • Quantitative Image Quality Assessment (IQA) • Machine Learning Pancreatic Tumor Detection
        </div>
    </div>
    """, unsafe_allow_html=True)

    svm_model, cnn_model = load_models()

    # Sidebar
    st.sidebar.title("🎛️ Control Panel")

    # Classifier Selection
    model_choice = st.sidebar.selectbox(
        "Active Diagnostic Classifier",
        ["2D CNN (Deep Learning)", "Baseline SVM (Texture / Radiomics)", "Both (Comparative Inference)"]
    )

    # Input Image Selector
    st.sidebar.subheader("📥 Input CT Image")
    input_source = st.sidebar.radio(
        "Source",
        ["Curated Demo Slices", "Conference DATASET Slices", "Upload CT Image (PNG/JPG)", "Simulate Real-Time Phantom"]
    )

    raw_slice = None
    slice_name = ""

    if input_source == "Curated Demo Slices":
        demo_dict = get_demo_slices()
        chosen_demo = st.sidebar.selectbox("Select Sample Case", list(demo_dict.keys()))
        slice_name = chosen_demo
        raw_slice = cv2.imread(demo_dict[chosen_demo], cv2.IMREAD_GRAYSCALE)

    elif input_source == "Conference DATASET Slices":
        ds_root = os.path.join(APP_DIR, "pancreatic_ct", "DATASET")
        split_opt = st.sidebar.selectbox("Partition", ["test/test", "train/train"])
        class_opt = st.sidebar.selectbox("Pathology Class", ["pancreatic_tumor", "normal"])
        target_folder = os.path.join(ds_root, split_opt.split("/")[0], split_opt.split("/")[1], class_opt)
        if os.path.exists(target_folder):
            f_list = sorted([f for f in os.listdir(target_folder) if f.endswith((".png", ".jpg"))])
            if f_list:
                sel_f = st.sidebar.selectbox("Select Slice File", f_list)
                slice_name = f"{split_opt}/{class_opt}/{sel_f}"
                raw_slice = cv2.imread(os.path.join(target_folder, sel_f), cv2.IMREAD_GRAYSCALE)
            else:
                st.sidebar.info("No images found in conference folder.")
        else:
            st.sidebar.warning("Conference dataset folder not found. Run pipeline to generate.")

    elif input_source == "Upload CT Image (PNG/JPG)":
        uploaded_file = st.sidebar.file_uploader("Upload 2D CT slice", type=["png", "jpg", "jpeg"])
        if uploaded_file is not None:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            raw_slice = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
            slice_name = uploaded_file.name
        else:
            st.sidebar.info("Please upload a CT slice to begin.")

    elif input_source == "Simulate Real-Time Phantom":
        p_type = st.sidebar.selectbox("Anatomical Pathology", ["Tumor Present (Hypoattenuating Mass)", "Normal Pancreas (Healthy)"])
        seed_val = st.sidebar.slider("Phantom Seed", min_value=1, max_value=999, value=42)
        has_t = "Tumor" in p_type
        raw_slice = generate_ct_phantom(has_tumor=has_t, size=256, seed=seed_val)
        slice_name = f"Generated {'Tumor' if has_t else 'Normal'} Phantom (Seed {seed_val})"

    # Interactive Preprocessing Adjustments in Sidebar
    st.sidebar.subheader("⚙️ Adaptive Preprocessing Parameters")
    with st.sidebar.expander("Adjust Parameter Settings", expanded=False):
        win_center = st.slider("Window Center / Level (HU)", 0.0, 100.0, 40.0, 5.0)
        win_width = st.slider("Window Width (HU)", 150.0, 500.0, 350.0, 25.0)
        denoise_method = st.selectbox("Denoising Filter", ["bilateral", "gaussian", "median"])
        clahe_clip = st.slider("CLAHE Clip Limit", 1.0, 5.0, 2.5, 0.5)

    if raw_slice is None:
        st.info("👈 Please select or upload a CT image from the sidebar to begin analysis.")
        return

    # Tabs Layout
    tab_obj1, tab_3step, tab_pred, tab_comp, tab_ds, tab_paper = st.tabs([
        "🔬 Objective 1: Ablation Study (E1–E7)",
        "🔍 3-Step Pipeline Inspection",
        "🎯 Diagnostic Prediction & Grad-CAM",
        "📊 SVM vs. CNN Benchmark",
        "📂 Dataset Architecture",
        "📄 Conference Paper"
    ])

    # =========================================================================
    # TAB 1: OBJECTIVE 1 - CONTROLLED PREPROCESSING ABLATION STUDY (E1 to E7)
    # =========================================================================
    with tab_obj1:
        st.subheader("Objective 1: Controlled Preprocessing Ablation Experiments (E1 to E7)")
        st.write("""
        This ablation study investigates whether domain-specific adaptive preprocessing objectively improves 
        computed tomography (CT) image quality and downstream pancreatic tumor classification performance.
        """)

        # 1. Visual Comparison Across All 7 Experiments
        st.markdown("#### 1. Visual Progression Across 7 Preprocessing Methods")
        exp_results = {}
        for exp_k, exp_v in EXPERIMENTS_REGISTRY.items():
            u8_img, norm_flt = exp_v["func"](raw_slice, target_size=(224, 224))
            iqa = evaluate_image_quality(u8_img, raw_slice)
            exp_results[exp_k] = {
                "u8": u8_img,
                "norm": norm_flt,
                "iqa": iqa,
                "info": exp_v
            }

        # Render E1 to E7 in two responsive rows
        cols_row1 = st.columns(4)
        cols_row2 = st.columns(3)

        keys_row1 = ["E1", "E2", "E3", "E4"]
        keys_row2 = ["E5", "E6", "E7"]

        for col, k in zip(cols_row1, keys_row1):
            with col:
                st.markdown(f"**{k}: {exp_results[k]['info']['name']}**")
                st.image(exp_results[k]["u8"], use_container_width=True, clamp=True)
                st.caption(f"{exp_results[k]['info']['category']}")

        for col, k in zip(cols_row2, keys_row2):
            with col:
                is_prop = (k == "E7")
                title_prefix = "🌟 " if is_prop else ""
                st.markdown(f"**{title_prefix}{k}: {exp_results[k]['info']['name']}**")
                st.image(exp_results[k]["u8"], use_container_width=True, clamp=True)
                st.caption(f"{'PROPOSED METHOD' if is_prop else exp_results[k]['info']['category']}")

        st.markdown("---")

        # 2. Real-Time Image Quality Assessment (IQA) Table for Selected Slice
        st.markdown(f"#### 2. Quantitative Image Quality Assessment (IQA) for `{slice_name}`")
        iqa_table_data = []
        for k in ["E1", "E2", "E3", "E4", "E5", "E6", "E7"]:
            m = exp_results[k]["iqa"]
            is_best_contrast = (k == "E7")
            iqa_table_data.append({
                "Experiment": k,
                "Image Processing Method": exp_results[k]["info"]["name"],
                "RMS Contrast": f"{m['contrast_rms']:.4f}",
                "SNR (dB)": f"{m['snr_db']:.2f} dB",
                "Shannon Entropy": f"{m['entropy']:.3f} bits",
                "Edge Preservation (EPI β)": f"{m['edge_preservation_index']:.4f}",
                "Status": "🌟 Proposed" if k == "E7" else "Conventional"
            })
        st.dataframe(pd.DataFrame(iqa_table_data), use_container_width=True)

        st.markdown("""
        > **IQA Metric Explanations**:
        > - **RMS Contrast**: Measures the standard deviation of soft-tissue luminance. Higher values indicate sharper separation between hypoattenuating tumor tissue and normal parenchyma.
        > - **Signal-to-Noise Ratio (SNR dB)**: Quantifies reduction of high-frequency quantum CT mottle.
        > - **Information Entropy (bits)**: Quantifies textural detail richness ($H = -\\sum p_i \\log_2 p_i$).
        > - **Edge Preservation Index (EPI / $\\beta$-metric)**: Evaluates Laplacian correlation relative to raw CT.
        """)

        st.markdown("---")

        # 3. Controlled Downstream Classification Performance
        st.markdown("#### 3. Controlled Downstream Classification Benchmark (Identical Model & Data Split)")
        obj1_json = load_objective1_json()

        if obj1_json:
            comp_data = []
            for k in ["E1", "E2", "E3", "E4", "E5", "E6", "E7"]:
                if k in obj1_json:
                    c = obj1_json[k]["classification"]
                    q = obj1_json[k]["iqa"]
                    comp_data.append({
                        "Experiment": k,
                        "Image Processing": obj1_json[k]["name"],
                        "Avg RMS Contrast": f"{q['rms_contrast']:.3f}",
                        "Avg SNR (dB)": f"{q['snr_db']:.1f}",
                        "Avg Entropy": f"{q['entropy_bits']:.2f}",
                        "Accuracy (%)": f"{c['accuracy'] * 100:.1f}%",
                        "Sensitivity (%)": f"{c['sensitivity'] * 100:.1f}%",
                        "Specificity (%)": f"{c['specificity'] * 100:.1f}%",
                        "F1-Score (%)": f"{c['f1_score'] * 100:.1f}%",
                        "ROC-AUC": f"{c['roc_auc']:.3f}"
                    })
            st.table(pd.DataFrame(comp_data))

            # Display saved charts
            c_col1, c_col2 = st.columns(2)
            ch1 = os.path.join(APP_DIR, "models", "objective1_classification_ablation.png")
            ch2 = os.path.join(APP_DIR, "models", "objective1_iqa_metrics.png")
            with c_col1:
                if os.path.exists(ch1):
                    st.image(ch1, caption="Downstream Classification Across E1-E7", use_container_width=True)
            with c_col2:
                if os.path.exists(ch2):
                    st.image(ch2, caption="Quantitative Image Quality Metrics Across E1-E7", use_container_width=True)
        else:
            st.info("Run `python run_objective1_experiments.py` to regenerate the full dataset benchmark.")

    # =========================================================================
    # TAB 2: 3-STEP PIPELINE INSPECTION
    # =========================================================================
    with tab_3step:
        st.subheader("Interactive 3-Step Preprocessing Pipeline Inspection")
        st.write("Examine the stepwise transformation from raw acquisition to model-ready tensor.")

        # Compute with user sliders
        s1_img = step1_hu_windowing(raw_slice, window_center=win_center, window_width=win_width, is_hu=False)
        s2_img = step2_denoising(s1_img, method=denoise_method)
        s3_clahe, final_normalized = step3_clahe_and_normalize(s2_img, clip_limit=clahe_clip, target_size=(224, 224))

        p_col1, p_col2, p_col3, p_col4 = st.columns(4)

        with p_col1:
            st.markdown("**Original Raw CT**")
            st.image(raw_slice, caption="Raw Acquisition", use_container_width=True, clamp=True)
            st.caption("High-density bone artifacts & quantum sensor mottle.")

        with p_col2:
            st.markdown("**Step 1: HU Windowing**")
            st.image(s1_img, caption=f"WL: {win_center} HU, WW: {win_width} HU", use_container_width=True, clamp=True)
            st.caption("Clips bone (>215 HU) & air (<-135 HU); isolates soft-tissue.")

        with p_col3:
            st.markdown("**Step 2: Denoising**")
            st.image(s2_img, caption=f"Filter: {denoise_method.title()}", use_container_width=True, clamp=True)
            st.caption("Edge-preserving smoothing suppresses noise while preserving borders.")

        with p_col4:
            st.markdown("**Step 3: CLAHE & Norm**")
            st.image(s3_clahe, caption=f"CLAHE (Clip: {clahe_clip}, 224x224)", use_container_width=True, clamp=True)
            st.caption("Accentuates hypoattenuating tumor borders; scaled to [0, 1].")

    # =========================================================================
    # TAB 3: DIAGNOSTIC PREDICTION & GRAD-CAM
    # =========================================================================
    with tab_pred:
        st.subheader(f"Diagnostic Prediction & Visual Explanation for: `{slice_name}`")

        st.markdown("""
        <div class="disclaimer-box">
            ⚠️ <strong>Academic Prototype Notice:</strong> This software is an academic research prototype. 
            Outputs represent model predictions for study and screening demonstration, not a confirmed cancer diagnosis.
        </div>
        """, unsafe_allow_html=True)

        res_col1, res_col2 = st.columns([1.1, 1.9])

        with res_col1:
            st.markdown("##### Preprocessed Input (224 × 224)")
            st.image(exp_results["E7"]["u8"], caption="Input to Classifiers", width=260)

        with res_col2:
            st.markdown("##### Model Inference Results")

            # 2D CNN Prediction
            if "CNN" in model_choice or "Both" in model_choice:
                if cnn_model is not None:
                    cnn_res = cnn_model.predict_slice(exp_results["E7"]["norm"], generate_cam=True)
                    st.markdown("#### 🧠 2D CNN Classification:")
                    if cnn_res["class_id"] == 1:
                        st.markdown(f'<div class="tumor-badge">⚠️ {cnn_res["prediction"]}</div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="normal-badge">✅ {cnn_res["prediction"]}</div>', unsafe_allow_html=True)

                    st.write(f"**Tumor Probability:** `{cnn_res['tumor_probability'] * 100:.2f}%`")
                    st.progress(float(cnn_res['tumor_probability']))
                    st.write(f"**Normal Tissue Probability:** `{cnn_res['normal_probability'] * 100:.2f}%`")

                    if cnn_res.get("gradcam") is not None:
                        st.markdown("##### 📍 Grad-CAM Explainability Heatmap")
                        st.image(
                            cv2.cvtColor(cnn_res["gradcam"], cv2.COLOR_BGR2RGB),
                            caption="Grad-CAM highlights regional focal activations driving the tumor classification",
                            width=260
                        )
                else:
                    st.info("CNN weights not loaded. Run `python run_pipeline.py`.")

            # SVM Prediction
            if "SVM" in model_choice or "Both" in model_choice:
                if svm_model is not None:
                    svm_res = svm_model.predict_slice(exp_results["E7"]["norm"])
                    st.markdown("#### 📐 Baseline SVM Classification:")
                    if svm_res["class_id"] == 1:
                        st.markdown(f'<div class="tumor-badge">⚠️ {svm_res["prediction"]}</div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="normal-badge">✅ {svm_res["prediction"]}</div>', unsafe_allow_html=True)

                    st.write(f"**Tumor Probability:** `{svm_res['tumor_probability'] * 100:.2f}%`")
                    st.progress(float(svm_res['tumor_probability']))
                    st.write(f"**Normal Tissue Probability:** `{svm_res['normal_probability'] * 100:.2f}%`")
                else:
                    st.info("SVM model not loaded. Run `python run_pipeline.py`.")

    # =========================================================================
    # TAB 4: SVM VS CNN BENCHMARK
    # =========================================================================
    with tab_comp:
        st.subheader("Performance Benchmark: Baseline SVM vs. 2D CNN")
        st.write("Evaluated on a held-out test split of abdominal CT scans.")

        eval_json_path = os.path.join(APP_DIR, "models", "evaluation_results.json")
        metrics_img_path = os.path.join(APP_DIR, "models", "metrics_comparison.png")
        roc_img_path = os.path.join(APP_DIR, "models", "roc_curve.png")
        cm_img_path = os.path.join(APP_DIR, "models", "confusion_matrices.png")

        if os.path.exists(eval_json_path):
            with open(eval_json_path, "r") as f:
                eval_data = json.load(f)

            svm_m = eval_data.get("svm_metrics", {})
            cnn_m = eval_data.get("cnn_metrics", {})

            metrics_table = {
                "Metric": ["Accuracy", "Precision (PPV)", "Sensitivity / Recall", "Specificity", "F1-Score", "ROC-AUC"],
                "Baseline SVM": [
                    f"{svm_m.get('accuracy', 0)*100:.2f}%",
                    f"{svm_m.get('precision', 0)*100:.2f}%",
                    f"{svm_m.get('sensitivity', 0)*100:.2f}%",
                    f"{svm_m.get('specificity', 0)*100:.2f}%",
                    f"{svm_m.get('f1_score', 0)*100:.2f}%",
                    f"{svm_m.get('auc', 0):.3f}",
                ],
                "2D CNN": [
                    f"{cnn_m.get('accuracy', 0)*100:.2f}%",
                    f"{cnn_m.get('precision', 0)*100:.2f}%",
                    f"{cnn_m.get('sensitivity', 0)*100:.2f}%",
                    f"{cnn_m.get('specificity', 0)*100:.2f}%",
                    f"{cnn_m.get('f1_score', 0)*100:.2f}%",
                    f"{cnn_m.get('auc', 0):.3f}",
                ],
            }
            st.table(pd.DataFrame(metrics_table))

            b_col1, b_col2 = st.columns(2)
            with b_col1:
                if os.path.exists(metrics_img_path):
                    st.image(metrics_img_path, caption="Comparative Performance Metric Bars", use_container_width=True)
            with b_col2:
                if os.path.exists(roc_img_path):
                    st.image(roc_img_path, caption="Receiver Operating Characteristic (ROC) Curves", use_container_width=True)

            if os.path.exists(cm_img_path):
                st.image(cm_img_path, caption="Confusion Matrices: Baseline SVM vs. 2D CNN", use_container_width=True)
        else:
            st.info("Execute `python run_pipeline.py` to generate the benchmark comparison.")

    # =========================================================================
    # TAB 5: DATASET ARCHITECTURE
    # =========================================================================
    with tab_ds:
        st.subheader("Conference Dataset Architecture & File Hierarchy")
        st.markdown("""
        The dataset is organized according to standard conference and Google Drive (`MyDrive/pancreatic_ct/DATASET/`) standards:
        """)

        st.code("""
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
        """, language="text")

        ds_root = os.path.join(APP_DIR, "pancreatic_ct", "DATASET")
        if os.path.exists(ds_root):
            tr_norm = len(os.listdir(os.path.join(ds_root, "train", "train", "normal"))) if os.path.exists(os.path.join(ds_root, "train", "train", "normal")) else 0
            tr_tum = len(os.listdir(os.path.join(ds_root, "train", "train", "pancreatic_tumor"))) if os.path.exists(os.path.join(ds_root, "train", "train", "pancreatic_tumor")) else 0
            te_norm = len(os.listdir(os.path.join(ds_root, "test", "test", "normal"))) if os.path.exists(os.path.join(ds_root, "test", "test", "normal")) else 0
            te_tum = len(os.listdir(os.path.join(ds_root, "test", "test", "pancreatic_tumor"))) if os.path.exists(os.path.join(ds_root, "test", "test", "pancreatic_tumor")) else 0

            d_col1, d_col2, d_col3, d_col4 = st.columns(4)
            d_col1.metric("Training Normal", f"{tr_norm} slices")
            d_col2.metric("Training Tumor", f"{tr_tum} slices")
            d_col3.metric("Test Normal", f"{te_norm} slices")
            d_col4.metric("Test Tumor", f"{te_tum} slices")

        st.markdown("""
        #### How to Integrate Real Clinical Datasets:
        1. **PANORAMA Dataset**: Place contrast-enhanced axial CT slices into `train/train/pancreatic_tumor` and `train/train/normal`.
        2. **TCIA Pancreas-CT**: Export 2D axial DICOM/PNG slices into the respective class directories.
        3. **MSD Task07 Pancreas**: Extract portal-venous phase slices and labels.
        """)

    # =========================================================================
    # TAB 6: CONFERENCE PAPER & METHODOLOGY
    # =========================================================================
    with tab_paper:
        st.subheader("Conference Paper Specification & Methodology")
        st.markdown("""
        ### 📄 Paper Title:
        **"An Adaptive Image Preprocessing Framework for Pancreatic CT Image Analysis"**

        #### 1. Research Motivation & Problem Statement
        Pancreatic Ductal Adenocarcinoma (PDAC) has one of the lowest 5-year survival rates among malignancies. 
        Detecting pancreatic lesions in early-phase or non-contrast computed tomography (CT) is exceptionally challenging 
        due to:
        - Low attenuation differences ($15–25$ HU) between lesion and healthy parenchyma.
        - High dynamic range and sensor quantum mottle.
        - Dense skeletal bone artifacts and bowel gas occlusions.

        #### 2. Objective 1 Contributions
        - Formulated a 7-stage controlled ablation study (E1 through E7) to systematically assess how each image processing component impacts image quality and downstream model convergence.
        - Demonstrated that **E7 (Proposed Adaptive Preprocessing)** yields statistically superior RMS contrast and information entropy while preserving steep lesion margins.

        #### 3. Related Literature Survey Reference
        > *“Pancreatic tumor detection in computed tomography images through a rotary positional siamese vision transformer”*  
        > **Authors**: M. Abinaya, M. Kalamani, and J. Haritha (2026).  
        > **Journal**: *Scientific Reports*.  
        > Highlights the synergistic combination of TCIA and MSD datasets and establishes that robust abdominal preprocessing is indispensable before high-capacity vision transformers can generalize effectively.
        """)


if __name__ == "__main__":
    main()
