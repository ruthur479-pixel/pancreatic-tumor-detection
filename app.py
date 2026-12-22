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
from src.adaptive_preprocessing import (
    HU_WINDOW_PRESETS,
    TECHNIQUE_INFO,
    analyze_ct_characteristics,
    recommend_adaptive_pipeline,
    run_preprocessing_pipeline,
    prepare_for_existing_models,
    to_display_uint8,
)
from src.ct_io import load_ct_input, CTData
from src.image_quality import evaluate_image_quality
from src.ten_techniques import (
    TEN_TECHNIQUES_REGISTRY,
    evaluate_10_techniques_on_slice,
    render_10_technique_comparison_frame,
    run_10_technique_dataset_benchmark,
)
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
    """Cached loader for trained SVM and CNN models with clear missing-file diagnostics."""
    models_dir = os.path.join(APP_DIR, "models")
    svm_path = os.path.join(models_dir, "svm_model.joblib")
    cnn_path = os.path.join(models_dir, "cnn_model.pt")

    errors = {}
    svm_inst = None
    if not os.path.exists(svm_path):
        errors["svm"] = (
            "Missing trained SVM model at `models/svm_model.joblib`. "
            "Ensure the `models/` folder from GitHub is present, or run `python run_pipeline.py`."
        )
    else:
        try:
            svm_inst = PancreaticSVMClassifier()
            svm_inst.load(svm_path)
        except Exception as e:
            errors["svm"] = f"Failed to load `models/svm_model.joblib`: {e}. Re-run `python run_pipeline.py` if needed."

    cnn_inst = None
    if not TORCH_AVAILABLE:
        errors["cnn"] = "PyTorch (`torch`) is not installed. Run `pip install -r requirements.txt`."
    elif not os.path.exists(cnn_path):
        errors["cnn"] = (
            "Missing trained 2D CNN weights at `models/cnn_model.pt`. "
            "Ensure the `models/` folder from GitHub is present, or run `python run_pipeline.py`."
        )
    else:
        try:
            cnn_inst = PancreaticCNNClassifier(device="cpu")
            cnn_inst.load(cnn_path)
        except Exception as e:
            errors["cnn"] = f"Failed to load `models/cnn_model.pt`: {e}. Re-run `python run_pipeline.py` if needed."

    return svm_inst, cnn_inst, errors


def get_demo_slices():
    """Fetches existing demo slices from data/sample_demo without generating fake images."""
    demo_dir = os.path.join(APP_DIR, "data", "sample_demo")
    if not os.path.exists(demo_dir):
        return {}
    valid_exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
    files = [f for f in os.listdir(demo_dir) if f.lower().endswith(valid_exts)]
    return {f: os.path.join(demo_dir, f) for f in sorted(files)}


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
        <h1 class="conf-title">Machine Learning Based Pancreatic Tumor Detection using CT - Images</h1>
        <div class="conf-subtitle">
            An Adaptive Image Preprocessing Framework • Controlled Ablation Study (E1–E7) • Quantitative IQA & Tumor Classification
        </div>
    </div>
    """, unsafe_allow_html=True)

    svm_model, cnn_model, model_errors = load_models()

    # Sidebar
    st.sidebar.title("🎛️ Control Panel")
    if model_errors:
        for err_msg in model_errors.values():
            st.sidebar.warning(err_msg)

    # Classifier Selection
    model_choice = st.sidebar.selectbox(
        "Active Diagnostic Classifier",
        ["2D CNN (Deep Learning)", "Baseline SVM (Texture / Radiomics)", "Both (Comparative Inference)"]
    )

    # Input Image Selector
    st.sidebar.subheader("📥 Input CT Image / Volume")
    input_source = st.sidebar.radio(
        "Source",
        [
            "Curated Demo Slices",
            "Conference DATASET Slices",
            "Upload CT Image / 3D Volume",
            "Load Local DICOM / NIfTI Path",
            "Simulate Real-Time Phantom",
        ]
    )

    raw_slice = None
    ct_data_obj: Any = None
    slice_name = ""
    active_slice_idx: Any = None

    if input_source == "Curated Demo Slices":
        demo_dict = get_demo_slices()
        if demo_dict:
            chosen_demo = st.sidebar.selectbox("Select Sample Case", list(demo_dict.keys()))
            slice_name = chosen_demo
            ct_data_obj = load_ct_input(demo_dict[chosen_demo], filename=chosen_demo)
            raw_slice = to_display_uint8(ct_data_obj.get_original_copy())
        else:
            st.sidebar.error(
                "No demo CT images found in `data/sample_demo/`. "
                "Restore `data/sample_demo/` from the repository or choose **Upload CT Image / 3D Volume**."
            )

    elif input_source == "Conference DATASET Slices":
        ds_root = os.path.join(APP_DIR, "pancreatic_ct", "DATASET")
        split_opt = st.sidebar.selectbox("Partition", ["test/test", "train/train"])
        class_opt = st.sidebar.selectbox("Pathology Class", ["pancreatic_tumor", "normal"])
        target_folder = os.path.join(ds_root, split_opt.split("/")[0], split_opt.split("/")[1], class_opt)
        if os.path.exists(target_folder):
            f_list = sorted([f for f in os.listdir(target_folder) if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff"))])
            if f_list:
                sel_f = st.sidebar.selectbox("Select Slice File", f_list)
                slice_name = f"{split_opt}/{class_opt}/{sel_f}"
                ct_data_obj = load_ct_input(os.path.join(target_folder, sel_f), filename=sel_f)
                raw_slice = to_display_uint8(ct_data_obj.get_original_copy())
            else:
                st.sidebar.warning(
                    f"Folder `{split_opt}/{class_opt}` is empty. Add CT slices or restore `pancreatic_ct/DATASET/` from GitHub."
                )
        else:
            st.sidebar.error(
                f"Dataset folder not found (`pancreatic_ct/DATASET/{split_opt}/{class_opt}`). "
                "Ensure `pancreatic_ct/DATASET/` is present or upload your own CT image."
            )

    elif input_source == "Upload CT Image / 3D Volume":
        uploaded_file = st.sidebar.file_uploader(
            "Upload 2D CT (PNG/JPG/TIF/DCM) or 3D Volume (NIfTI .nii/.nii.gz)",
            type=["png", "jpg", "jpeg", "tif", "tiff", "bmp", "dcm", "dicom", "nii", "gz"],
        )
        if uploaded_file is not None:
            try:
                ct_data_obj = load_ct_input(uploaded_file.getvalue(), filename=uploaded_file.name)
                slice_name = uploaded_file.name
            except Exception as exc:
                st.sidebar.error(f"Failed to load CT file: {exc}")
        else:
            st.sidebar.info("Upload a 2D CT slice or 3D NIfTI/DICOM file to begin.")

    elif input_source == "Load Local DICOM / NIfTI Path":
        local_path = st.sidebar.text_input(
            "Enter file or DICOM series folder path (read-only)",
            placeholder=r"C:\path\to\scan.nii.gz or C:\path\to\dicom_dir",
        )
        if local_path.strip():
            try:
                ct_data_obj = load_ct_input(local_path.strip())
                slice_name = os.path.basename(local_path.strip())
            except Exception as exc:
                st.sidebar.error(f"Could not read path: {exc}")

    elif input_source == "Simulate Real-Time Phantom":
        p_type = st.sidebar.selectbox("Anatomical Pathology", ["Tumor Present (Hypoattenuating Mass)", "Normal Pancreas (Healthy)"])
        seed_val = st.sidebar.slider("Phantom Seed", min_value=1, max_value=999, value=42)
        has_t = "Tumor" in p_type
        phantom_arr = generate_ct_phantom(has_tumor=has_t, size=256, seed=seed_val)
        ct_data_obj = load_ct_input(phantom_arr, filename=f"phantom_{'tumor' if has_t else 'normal'}_{seed_val}.png")
        raw_slice = phantom_arr
        slice_name = f"Generated {'Tumor' if has_t else 'Normal'} Phantom (Seed {seed_val})"

    # If a 3D volume is loaded, allow axial slice navigation
    if ct_data_obj is not None:
        if ct_data_obj.is_3d:
            n_slices = ct_data_obj.array.shape[0]
            active_slice_idx = st.sidebar.slider(
                "3D Axial Slice Index",
                min_value=0,
                max_value=n_slices - 1,
                value=n_slices // 2,
            )
            st.sidebar.caption(
                f"3D Volume: {ct_data_obj.array.shape} | Spacing (mm): {ct_data_obj.spacing}"
            )
            raw_slice = to_display_uint8(ct_data_obj.get_slice(active_slice_idx))
        elif raw_slice is None:
            raw_slice = to_display_uint8(ct_data_obj.get_original_copy())

    # Optional Pancreas Segmentation Mask / Annotation (for Mask-Guided ROI Extraction)
    mask_array = None
    with st.sidebar.expander("🩹 Optional Pancreas ROI Mask", expanded=False):
        mask_file = st.file_uploader(
            "Upload segmentation mask (.png/.nii/.nii.gz)",
            type=["png", "jpg", "jpeg", "nii", "gz"],
            key="pancreas_mask_uploader",
        )
        if mask_file is not None and ct_data_obj is not None:
            try:
                mask_ct = load_ct_input(mask_file.getvalue(), filename=mask_file.name)
                if mask_ct.array.shape == ct_data_obj.array.shape:
                    mask_array = (mask_ct.array > 0).astype(np.uint8)
                    st.success(f"Mask loaded: {mask_array.shape}")
                else:
                    st.warning(f"Mask shape {mask_ct.array.shape} differs from CT shape {ct_data_obj.array.shape}.")
            except Exception as exc:
                st.error(f"Invalid mask file: {exc}")

    # Interactive Preprocessing Adjustments in Sidebar
    st.sidebar.subheader("⚙️ 3-Step Baseline Parameters")
    with st.sidebar.expander("Adjust Parameter Settings", expanded=False):
        win_center = st.slider("Window Center / Level (HU)", 0.0, 100.0, 40.0, 5.0)
        win_width = st.slider("Window Width (HU)", 150.0, 500.0, 350.0, 25.0)
        denoise_method = st.selectbox("Denoising Filter", ["bilateral", "gaussian", "median"])
        clahe_clip = st.slider("CLAHE Clip Limit", 1.0, 5.0, 2.5, 0.5)

    if raw_slice is None or ct_data_obj is None:
        st.info("👈 Please select or upload a CT image / volume from the sidebar to begin analysis.")
        return

    # Tabs Layout (keeps all existing tabs intact + adds 10-Technique Single-Frame Comparison)
    tab_ten, tab_adaptive, tab_obj1, tab_3step, tab_pred, tab_comp, tab_ds, tab_paper = st.tabs([
        "🏆 10-Technique Comparison (1 Frame)",
        "🧪 Adaptive & 7-Technique CT Lab",
        "🔬 Objective 1: Ablation Study (E1–E7)",
        "🔍 3-Step Pipeline Inspection",
        "🎯 Diagnostic Prediction & Grad-CAM",
        "📊 SVM vs. CNN Benchmark",
        "📂 Dataset Architecture",
        "📄 Conference Paper"
    ])

    # =========================================================================
    # TAB 0: 10-TECHNIQUE SINGLE-FRAME COMPARISON & PREDICTION
    # =========================================================================
    with tab_ten:
        st.subheader("10-Technique Pancreatic CT Preprocessing & Tumor Detection in One Frame")
        st.write(
            f"Comparing all **10 CT preprocessing techniques (T1–T10)** side-by-side in a single frame for `{slice_name}`, "
            "along with quantitative Image Quality Assessment (IQA) metrics and real SVM / 2D CNN tumor predictions."
        )

        ten_eval = evaluate_10_techniques_on_slice(
            ct_data_obj.get_slice(active_slice_idx) if ct_data_obj.is_3d else ct_data_obj.get_original_copy(),
            svm_model=svm_model,
            cnn_model=cnn_model,
            target_size=(224, 224),
        )
        ten_records = ten_eval["records"]
        best_tech = ten_eval["best_technique"]

        # Highlight top-ranked technique and individual metric leaders
        best_contrast = max(ten_records, key=lambda r: r["iqa"]["contrast_rms"])
        best_snr = max(ten_records, key=lambda r: r["iqa"]["snr_db"])
        best_entropy = max(ten_records, key=lambda r: r["iqa"]["entropy"])
        best_epi = max(ten_records, key=lambda r: r["iqa"]["edge_preservation_index"])

        st.success(
            f"**Best Overall Technique for This Slice:** `{best_tech['id']}: {best_tech['name']}` "
            f"(Rank **#1** | Composite IQA Score: **{best_tech['quality_score']:.1f}/100**)"
        )

        w_cols = st.columns(4)
        w_cols[0].metric("Highest Contrast", f"{best_contrast['id']}", f"RMS = {best_contrast['iqa']['contrast_rms']:.3f}")
        w_cols[1].metric("Highest SNR", f"{best_snr['id']}", f"{best_snr['iqa']['snr_db']:.1f} dB")
        w_cols[2].metric("Highest Entropy", f"{best_entropy['id']}", f"{best_entropy['iqa']['entropy']:.2f} bits")
        w_cols[3].metric("Best Edge Fidelity", f"{best_epi['id']}", f"EPI = {best_epi['iqa']['edge_preservation_index']:.3f}")

        # Render all 10 techniques together in ONE visual frame
        st.markdown("#### 1. All 10 Techniques in One Unified Frame (2×5 Comparison Grid)")
        composite_frame_rgb = render_10_technique_comparison_frame(ten_eval, slice_name=slice_name)
        st.image(
            composite_frame_rgb,
            caption="Single-frame visual comparison of all 10 techniques (green border indicates Rank #1).",
            width='stretch',
        )

        # Provide PNG download of the 10-technique comparison frame
        ok_png, png_buf = cv2.imencode(".png", cv2.cvtColor(composite_frame_rgb, cv2.COLOR_RGB2BGR))
        if ok_png:
            st.download_button(
                label="⬇️ Download 10-Technique Comparison Frame (PNG)",
                data=png_buf.tobytes(),
                file_name="ten_technique_comparison_frame.png",
                mime="image/png",
            )

        # 2. Unified 10-Technique Comparison & Prediction Table
        st.markdown("#### 2. Quantitative Comparison & Tumor Prediction Across All 10 Techniques")
        ten_rows = []
        for r in ten_records:
            svm_str = (
                f"{r['svm']['prediction']} ({r['svm']['tumor_probability']*100:.1f}%)"
                if r["svm"] is not None else "Model not loaded"
            )
            cnn_str = (
                f"{r['cnn']['prediction']} ({r['cnn']['tumor_probability']*100:.1f}%)"
                if r["cnn"] is not None else "Model not loaded"
            )
            ten_rows.append({
                "Rank": f"#{r['rank']}" + (" 🏆" if r["rank"] == 1 else ""),
                "ID": r["id"],
                "Technique": r["name"],
                "Category": r["category"],
                "Score (/100)": round(r["quality_score"], 1),
                "Contrast": round(r["iqa"]["contrast_rms"], 4),
                "SNR (dB)": round(r["iqa"]["snr_db"], 2),
                "Entropy": round(r["iqa"]["entropy"], 2),
                "EPI": round(r["iqa"]["edge_preservation_index"], 3),
                "SVM Prediction (Tumor %)": svm_str,
                "CNN Prediction (Tumor %)": cnn_str,
            })
        st.dataframe(pd.DataFrame(ten_rows), width='stretch', hide_index=True)
        st.caption(
            "Composite Score (0–100) equally weights normalized Contrast, SNR, Shannon Entropy, and Edge Preservation (25% each). "
            "Predictions come directly from the existing trained SVM & 2D CNN models (academic prototype, not clinical diagnosis)."
        )

        # 3. Dataset-Wide 10-Technique Controlled Classification Benchmark
        st.markdown("---")
        st.markdown("#### 3. Dataset-Wide 10-Technique Benchmark (`pancreatic_ct/DATASET/`)")
        ten_bench_path = os.path.join(APP_DIR, "models", "ten_technique_benchmark.json")
        if st.button("▶️ Run / Refresh 10-Technique Dataset Benchmark", key="run_ten_bench_btn"):
            try:
                with st.spinner("Evaluating all 10 techniques across train/test splits..."):
                    run_10_technique_dataset_benchmark(APP_DIR)
                st.success("10-technique dataset benchmark updated!")
            except Exception as exc:
                st.error(f"Benchmark error: {exc}")

        if os.path.exists(ten_bench_path):
            try:
                with open(ten_bench_path, "r", encoding="utf-8") as f:
                    bench_data = json.load(f)
                bench_rows = []
                for tid in ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10"]:
                    if tid in bench_data:
                        b = bench_data[tid]
                        q = b["iqa"]
                        c = b["classification"]
                        bench_rows.append({
                            "Rank": f"#{b.get('rank', '-')}" + (" 🏆" if b.get("rank") == 1 else ""),
                            "ID": tid,
                            "Technique": b["name"],
                            "IQA Score": round(b.get("quality_score", 0.0), 1),
                            "Avg Contrast": round(q["contrast_rms"], 3),
                            "Avg SNR (dB)": round(q["snr_db"], 2),
                            "Avg Entropy": round(q["entropy"], 2),
                            "Avg EPI": round(q["edge_preservation_index"], 3),
                            "Test Accuracy (%)": round(c["accuracy"] * 100, 1),
                            "Sensitivity (%)": round(c["sensitivity"] * 100, 1),
                            "Specificity (%)": round(c["specificity"] * 100, 1),
                            "F1-Score (%)": round(c["f1_score"] * 100, 1),
                            "ROC-AUC": round(c["roc_auc"], 3),
                        })
                st.dataframe(pd.DataFrame(bench_rows), width='stretch', hide_index=True)
            except Exception as exc:
                st.warning(f"Could not read saved 10-technique benchmark: {exc}")
        else:
            st.info("Click **Run / Refresh 10-Technique Dataset Benchmark** above (or run `python run_10_technique_benchmark.py`) to compute dataset-wide classification metrics for all 10 techniques.")

    # =========================================================================
    # TAB 1: ADAPTIVE & 7-TECHNIQUE CT PREPROCESSING LAB
    # =========================================================================
    with tab_adaptive:
        st.subheader("Adaptive & 7-Technique CT Image Preprocessing Workbench")
        st.write(
            "Analyze raw CT characteristics, run an adaptive or custom multi-technique pipeline "
            "across 2D slices or 3D volumes, and inspect side-by-side & step-by-step comparisons "
            "without altering source CT files."
        )

        # 1. Objective CT Characteristics Analysis
        ct_chars = analyze_ct_characteristics(
            ct_data_obj.array, is_hu=ct_data_obj.is_hu, spacing=ct_data_obj.spacing
        )
        adaptive_rec = recommend_adaptive_pipeline(ct_chars, has_mask=(mask_array is not None))

        st.markdown("#### 1. Input CT Characteristics & Quality Profile (Original Intact)")
        m_cols = st.columns(6)
        m_cols[0].metric("Modality / Dim", "3D Volume" if ct_chars["is_3d"] else "2D Slice", f"{ct_chars['shape']}")
        m_cols[1].metric("Intensity Calib.", "Calibrated HU" if ct_chars["is_hu"] else "Non-HU", f"[{ct_chars['intensity_min']:.0f}, {ct_chars['intensity_max']:.0f}]")
        m_cols[2].metric("Est. SNR", f"{ct_chars['snr_db']:.1f} dB", f"sigma={ct_chars['noise_sigma_mad']:.4f}")
        m_cols[3].metric("RMS Contrast", f"{ct_chars['rms_contrast']:.3f}", f"Entropy={ct_chars['entropy_bits']:.2f}")
        m_cols[4].metric("Background Ratio", f"{ct_chars['background_fraction']*100:.1f}%", f"Edge={ct_chars['edge_density']:.3f}")
        sp_txt = f"{tuple(round(s, 2) for s in ct_chars['spacing'])}" if ct_chars["spacing"] else "N/A (2D)"
        m_cols[5].metric("Voxel Spacing", sp_txt, f"Aniso={ct_chars['anisotropy_ratio']:.2f}x")

        st.markdown("---")

        # 2. Mode Selection: Adaptive vs Single vs Multi-Technique Combination
        st.markdown("#### 2. Preprocessing Mode & Technique Configuration")
        prep_mode = st.radio(
            "Select Preprocessing Workflow Mode",
            [
                "Adaptive Workflow (Recommended by CT Characteristics)",
                "Single Technique (Individual Inspection)",
                "Custom Multi-Technique Pipeline (Combine Any Steps)",
            ],
            horizontal=True,
        )

        all_tech_keys = list(TECHNIQUE_INFO.keys())
        chosen_steps = []
        custom_params: Dict[str, Dict[str, Any]] = {}

        if prep_mode.startswith("Adaptive"):
            st.info(
                "**Adaptive Engine Analysis**: Only techniques warranted by this scan's noise, contrast, "
                "background ratio, and voxel spacing are pre-selected below (avoiding blind over-filtering)."
            )
            rec_col1, rec_col2 = st.columns(2)
            with rec_col1:
                st.markdown("**✅ Recommended Steps & Justifications**")
                for sk in adaptive_rec["selected_steps"]:
                    st.markdown(f"- **{TECHNIQUE_INFO[sk]['label']}**: {adaptive_rec['reasons'][sk]}")
            with rec_col2:
                st.markdown("**⏭️ Intelligently Skipped Steps**")
                if adaptive_rec["skipped"]:
                    for sk, msg in adaptive_rec["skipped"].items():
                        st.markdown(f"- **{TECHNIQUE_INFO[sk]['short']}**: {msg}")
                else:
                    st.markdown("- All 7 steps were indicated for this scan.")

            chosen_steps = st.multiselect(
                "Active Adaptive Pipeline (customize or reorder if desired)",
                options=all_tech_keys,
                default=adaptive_rec["selected_steps"],
                format_func=lambda k: TECHNIQUE_INFO[k]["label"],
            )
            custom_params = {k: dict(v) for k, v in adaptive_rec["suggested_params"].items()}

        elif prep_mode.startswith("Single"):
            single_tech = st.selectbox(
                "Select Individual Preprocessing Technique",
                options=all_tech_keys,
                format_func=lambda k: TECHNIQUE_INFO[k]["label"],
            )
            st.caption(TECHNIQUE_INFO[single_tech]["purpose"])
            chosen_steps = [single_tech]

        else:
            chosen_steps = st.multiselect(
                "Select and Combine Multiple Preprocessing Techniques (executed in chosen order)",
                options=all_tech_keys,
                default=["hu_windowing", "bilateral_filtering", "roi_extraction", "zscore_normalization"],
                format_func=lambda k: TECHNIQUE_INFO[k]["label"],
            )

        # Per-Technique Parameter Controls
        if chosen_steps:
            with st.expander("🎛️ Configure Parameters for Active Techniques", expanded=False):
                for sk in chosen_steps:
                    st.markdown(f"**{TECHNIQUE_INFO[sk]['label']}**")
                    p_defaults = custom_params.get(sk, {})

                    if sk == "hu_windowing":
                        preset_names = list(HU_WINDOW_PRESETS.keys()) + ["Custom"]
                        preset_sel = st.selectbox("Pancreatic Window Preset", preset_names, key="lab_hu_preset")
                        if preset_sel != "Custom":
                            wl_def, ww_def = HU_WINDOW_PRESETS[preset_sel]
                        else:
                            wl_def = float(p_defaults.get("window_center", 40.0))
                            ww_def = float(p_defaults.get("window_width", 350.0))
                        c1, c2, c3 = st.columns(3)
                        wl_v = c1.slider("Window Level (HU)", -100.0, 200.0, wl_def, 5.0, key="lab_wl")
                        ww_v = c2.slider("Window Width (HU)", 50.0, 800.0, ww_def, 10.0, key="lab_ww")
                        pres_hu = c3.checkbox("Preserve HU Intensity Scale", value=True, key="lab_pres_hu")
                        custom_params["hu_windowing"] = {
                            "window_center": wl_v, "window_width": ww_v, "preserve_hu_scale": pres_hu
                        }

                    elif sk == "nlm_filtering":
                        c1, c2, c3 = st.columns(3)
                        auto_h = c1.checkbox("Auto-calibrate h from noise", value=True, key="lab_nlm_auto")
                        h_val = None if auto_h else c1.slider("Filter strength h", 0.005, 0.12, 0.03, 0.005, key="lab_nlm_h")
                        ps_val = c2.selectbox("Patch Size", [3, 5, 7], index=1, key="lab_nlm_ps")
                        pd_val = c3.slider("Search Distance", 2, 10, 6, 1, key="lab_nlm_pd")
                        custom_params["nlm_filtering"] = {"h": h_val, "patch_size": ps_val, "patch_distance": pd_val}

                    elif sk == "bilateral_filtering":
                        c1, c2, c3 = st.columns(3)
                        diam = c1.selectbox("Diameter", [3, 5, 7, 9], index=1, key="lab_bil_d")
                        sc = c2.slider("Sigma Color (intensity)", 0.02, 0.40, float(p_defaults.get("sigma_color", 0.12)), 0.02, key="lab_bil_sc")
                        ss = c3.slider("Sigma Space (pixels)", 1.0, 10.0, float(p_defaults.get("sigma_space", 2.0)), 0.5, key="lab_bil_ss")
                        custom_params["bilateral_filtering"] = {"diameter": diam, "sigma_color": sc, "sigma_space": ss}

                    elif sk == "wavelet_denoising":
                        c1, c2, c3, c4 = st.columns(4)
                        w_fam = c1.selectbox("Wavelet Family", ["db2", "sym4", "coif1", "haar"], key="lab_wav_fam")
                        w_lvl = c2.slider("Decomposition Level", 1, 4, 2, 1, key="lab_wav_lvl")
                        w_mode = c3.selectbox("Thresholding Mode", ["soft", "hard"], key="lab_wav_mode")
                        w_scale = c4.slider("Threshold Scale", 0.25, 1.5, 0.85, 0.05, key="lab_wav_scale")
                        custom_params["wavelet_denoising"] = {
                            "wavelet": w_fam, "level": w_lvl, "mode": w_mode, "threshold_scale": w_scale
                        }

                    elif sk == "isotropic_resampling":
                        c1, c2, c3 = st.columns(3)
                        iso_mm = c1.slider("Target Isotropic Spacing (mm)", 0.5, 3.0, 1.0, 0.25, key="lab_iso_mm")
                        interp = c2.selectbox("Interpolator", ["linear", "bspline"], key="lab_iso_interp")
                        use_monai = c3.checkbox("Use MONAI Spacing backend", value=False, key="lab_iso_monai")
                        target_sp = (iso_mm, iso_mm, iso_mm) if ct_data_obj.is_3d else (iso_mm, iso_mm)
                        custom_params["isotropic_resampling"] = {
                            "target_spacing": target_sp, "interpolator": interp, "use_monai": use_monai
                        }

                    elif sk == "roi_extraction":
                        roi_modes = ["foreground", "manual_box"] + (["mask_guided"] if mask_array is not None else [])
                        default_rm = "mask_guided" if (mask_array is not None and "mask_guided" in roi_modes) else "foreground"
                        c1, c2, c3 = st.columns(3)
                        r_mode = c1.selectbox("ROI Strategy (never assumes tumour site)", roi_modes, index=roi_modes.index(default_rm), key="lab_roi_mode")
                        r_pad = c2.slider("Padding (px)", 0, 32, 12, 2, key="lab_roi_pad")
                        r_keep = c3.checkbox("Keep Original FOV Shape", value=False, key="lab_roi_keep")
                        m_box = None
                        if r_mode == "manual_box":
                            mc1, mc2, mc3, mc4 = st.columns(4)
                            ymn = mc1.slider("Y min %", 0, 45, 15, 5, key="lab_roi_ymn") / 100.0
                            ymx = mc2.slider("Y max %", 55, 100, 85, 5, key="lab_roi_ymx") / 100.0
                            xmn = mc3.slider("X min %", 0, 45, 15, 5, key="lab_roi_xmn") / 100.0
                            xmx = mc4.slider("X max %", 55, 100, 85, 5, key="lab_roi_xmx") / 100.0
                            m_box = (ymn, ymx, xmn, xmx)
                        custom_params["roi_extraction"] = {
                            "mode": r_mode, "padding": r_pad, "keep_shape": r_keep, "manual_box": m_box
                        }

                    elif sk == "zscore_normalization":
                        c1, c2 = st.columns(2)
                        fg_only = c1.checkbox("Compute stats on body foreground only", value=True, key="lab_z_fg")
                        clip_sd = c2.slider("Clip Outlier Z-Scores (+/- SD)", 3.0, 10.0, 5.0, 0.5, key="lab_z_clip")
                        custom_params["zscore_normalization"] = {
                            "foreground_only": fg_only, "clip_range": (-clip_sd, clip_sd)
                        }

        # Execute Pipeline safely
        if not chosen_steps:
            st.warning("Select at least one preprocessing technique above to run the comparison.")
        else:
            try:
                lab_res = run_preprocessing_pipeline(
                    ct_data_obj.array,
                    steps=chosen_steps,
                    params=custom_params,
                    is_hu=ct_data_obj.is_hu,
                    spacing=ct_data_obj.spacing,
                    mask=mask_array,
                    slice_idx=active_slice_idx,
                )

                # Store model-ready output for compatibility with existing trained models
                model_ready_lab = prepare_for_existing_models(
                    lab_res["processed"],
                    slice_idx=active_slice_idx,
                    target_size=(224, 224),
                    was_zscored=("zscore_normalization" in chosen_steps),
                )
                st.session_state["adaptive_model_ready"] = model_ready_lab
                st.session_state["adaptive_display_u8"] = lab_res["final_u8"]
                st.session_state["adaptive_steps_label"] = " -> ".join(
                    [TECHNIQUE_INFO[s]["short"] for s in chosen_steps]
                )

                st.markdown("---")
                st.markdown("#### 3. Side-by-Side Comparison: Original CT vs. Final Processed CT")
                sbs_col1, sbs_col2 = st.columns(2)
                with sbs_col1:
                    st.markdown(f"**Original Raw CT** (`{slice_name}`)")
                    st.image(lab_res["original_u8"], width='stretch', clamp=True)
                    iq_o = lab_res["iqa_original"]
                    st.caption(
                        f"Shape: {lab_res['original'].shape} | Range: [{np.min(lab_res['original']):.1f}, {np.max(lab_res['original']):.1f}] | "
                        f"Contrast: {iq_o['contrast_rms']:.3f} | SNR: {iq_o['snr_db']:.1f} dB | Entropy: {iq_o['entropy']:.2f} bits"
                    )
                with sbs_col2:
                    st.markdown(f"**Final Processed CT** (`{' → '.join(TECHNIQUE_INFO[s]['short'] for s in chosen_steps)}`)")
                    st.image(lab_res["final_u8"], width='stretch', clamp=True)
                    iq_f = lab_res["iqa_final"]
                    st.caption(
                        f"Shape: {lab_res['processed'].shape} | Range: [{np.min(lab_res['processed']):.2f}, {np.max(lab_res['processed']):.2f}] | "
                        f"Contrast: {iq_f['contrast_rms']:.3f} | SNR: {iq_f['snr_db']:.1f} dB | Entropy: {iq_f['entropy']:.2f} bits | EPI: {iq_f['edge_preservation_index']:.3f}"
                    )

                # 4. Step-by-Step Before-and-After Visual Comparisons
                st.markdown("---")
                st.markdown("#### 4. Step-by-Step Before-and-After Visual Comparisons")
                for idx, step_rec in enumerate(lab_res["history"], start=1):
                    with st.expander(f"Step {idx}: {step_rec['label']}", expanded=True):
                        b_col, a_col, info_col = st.columns([1.1, 1.1, 1.2])
                        with b_col:
                            st.markdown("**Before**")
                            st.image(step_rec["before_u8"], width='stretch', clamp=True)
                            st.caption(
                                f"Contrast: {step_rec['iqa_before']['contrast_rms']:.3f} | "
                                f"SNR: {step_rec['iqa_before']['snr_db']:.1f} dB"
                            )
                        with a_col:
                            st.markdown("**After**")
                            # If ROI extraction cropped image, also draw box preview on before_u8 if shapes match
                            st.image(step_rec["after_u8"], width='stretch', clamp=True)
                            st.caption(
                                f"Contrast: {step_rec['iqa_after']['contrast_rms']:.3f} | "
                                f"SNR: {step_rec['iqa_after']['snr_db']:.1f} dB | "
                                f"EPI: {step_rec['iqa_after']['edge_preservation_index']:.3f}"
                            )
                        with info_col:
                            st.markdown("**Technique Diagnostics**")
                            st.json(step_rec["info"])

                # 5. Compatibility Prediction Using Existing Trained Models
                st.markdown("---")
                st.markdown("#### 5. Downstream AI Tumour Detection (Using Existing Trained Models)")
                st.caption(
                    "Preserves existing trained SVM & 2D CNN models via compatibility adapter (224x224, [0, 1]). "
                    "Academic research prototype prediction only — not a clinical diagnosis."
                )
                pred_c1, pred_c2 = st.columns(2)
                with pred_c1:
                    if cnn_model is not None:
                        cnn_lab_res = cnn_model.predict_slice(model_ready_lab, generate_cam=True)
                        st.markdown(f"**🧠 2D CNN Prediction:** `{cnn_lab_res['prediction']}` (Tumor Prob: `{cnn_lab_res['tumor_probability']*100:.2f}%`)")
                        if cnn_lab_res.get("gradcam") is not None:
                            st.image(cv2.cvtColor(cnn_lab_res["gradcam"], cv2.COLOR_BGR2RGB), caption="2D CNN Grad-CAM Overlay", width=240)
                    else:
                        st.info("Existing 2D CNN checkpoint not found.")
                with pred_c2:
                    if svm_model is not None:
                        svm_lab_res = svm_model.predict_slice(model_ready_lab)
                        st.markdown(f"**📐 Baseline SVM Prediction:** `{svm_lab_res['prediction']}` (Tumor Prob: `{svm_lab_res['tumor_probability']*100:.2f}%`)")
                        st.progress(float(svm_lab_res["tumor_probability"]))
                    else:
                        st.info("Existing SVM checkpoint not found.")

            except Exception as exc:
                st.error(f"Preprocessing pipeline validation error: {exc}")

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
                st.image(exp_results[k]["u8"], width='stretch', clamp=True)
                st.caption(f"{exp_results[k]['info']['category']}")

        for col, k in zip(cols_row2, keys_row2):
            with col:
                is_prop = (k == "E7")
                title_prefix = "🌟 " if is_prop else ""
                st.markdown(f"**{title_prefix}{k}: {exp_results[k]['info']['name']}**")
                st.image(exp_results[k]["u8"], width='stretch', clamp=True)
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
        st.dataframe(pd.DataFrame(iqa_table_data), width='stretch')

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
                    st.image(ch1, caption="Downstream Classification Across E1-E7", width='stretch')
            with c_col2:
                if os.path.exists(ch2):
                    st.image(ch2, caption="Quantitative Image Quality Metrics Across E1-E7", width='stretch')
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
            st.image(raw_slice, caption="Raw Acquisition", width='stretch', clamp=True)
            st.caption("High-density bone artifacts & quantum sensor mottle.")

        with p_col2:
            st.markdown("**Step 1: HU Windowing**")
            st.image(s1_img, caption=f"WL: {win_center} HU, WW: {win_width} HU", width='stretch', clamp=True)
            st.caption("Clips bone (>215 HU) & air (<-135 HU); isolates soft-tissue.")

        with p_col3:
            st.markdown("**Step 2: Denoising**")
            st.image(s2_img, caption=f"Filter: {denoise_method.title()}", width='stretch', clamp=True)
            st.caption("Edge-preserving smoothing suppresses noise while preserving borders.")

        with p_col4:
            st.markdown("**Step 3: CLAHE & Norm**")
            st.image(s3_clahe, caption=f"CLAHE (Clip: {clahe_clip}, 224x224)", width='stretch', clamp=True)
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

        pred_input_options = ["Default 3-Step E7 Pipeline (Trained Baseline Input)"]
        if "adaptive_model_ready" in st.session_state:
            pred_input_options.append("Adaptive & 7-Technique Lab Output")

        pred_source = st.radio(
            "Select Preprocessed Input for Existing Models",
            pred_input_options,
            horizontal=True,
            key="pred_input_source_radio",
        )

        if pred_source.startswith("Adaptive") and "adaptive_model_ready" in st.session_state:
            pred_u8 = st.session_state["adaptive_display_u8"]
            pred_norm = st.session_state["adaptive_model_ready"]
            pred_caption = f"Lab Pipeline: {st.session_state.get('adaptive_steps_label', 'Custom')}"
        else:
            pred_u8 = exp_results["E7"]["u8"]
            pred_norm = exp_results["E7"]["norm"]
            pred_caption = "E7 Standard 3-Step Input (224 x 224)"

        res_col1, res_col2 = st.columns([1.1, 1.9])

        with res_col1:
            st.markdown("##### Preprocessed Input (224 × 224)")
            st.image(pred_u8, caption=pred_caption, width=260)

        with res_col2:
            st.markdown("##### Model Inference Results")

            # 2D CNN Prediction
            if "CNN" in model_choice or "Both" in model_choice:
                if cnn_model is not None:
                    cnn_res = cnn_model.predict_slice(pred_norm, generate_cam=True)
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
                    svm_res = svm_model.predict_slice(pred_norm)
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
                    st.image(metrics_img_path, caption="Comparative Performance Metric Bars", width='stretch')
            with b_col2:
                if os.path.exists(roc_img_path):
                    st.image(roc_img_path, caption="Receiver Operating Characteristic (ROC) Curves", width='stretch')

            if os.path.exists(cm_img_path):
                st.image(cm_img_path, caption="Confusion Matrices: Baseline SVM vs. 2D CNN", width='stretch')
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
        else:
            st.warning(
                "Dataset directory `pancreatic_ct/DATASET/` was not found. "
                "Restore it from the GitHub repository or create `train/train/{normal, pancreatic_tumor}` and "
                "`test/test/{normal, pancreatic_tumor}` with real CT slices."
            )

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
