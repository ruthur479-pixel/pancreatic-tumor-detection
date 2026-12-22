"""
Module: ten_techniques.py
Description: 10-Technique CT Preprocessing, Prediction, and Single-Frame Visual Comparison
for Pancreatic Tumor Detection.

Provides:
  - TEN_TECHNIQUES_REGISTRY (T1 through T10) covering baseline, normalization,
    contrast enhancement, spatial/frequency denoising, HU windowing, Z-score
    standardization, and the proposed adaptive pancreatic pipeline.
  - evaluate_10_techniques_on_slice(): Runs all 10 techniques on any 2D CT slice,
    computes quantitative Image Quality Assessment (IQA) metrics, runs real inference
    with the existing trained SVM and 2D CNN models, and computes a transparent
    multi-criteria IQA ranking so users can see which technique performs best.
  - render_10_technique_comparison_frame(): Renders all 10 techniques' processed CT
    images, IQA scores, and model predictions together in ONE 2x5 visual frame.
  - run_10_technique_dataset_benchmark(): Evaluates all 10 techniques on the real
    train/test dataset split (pancreatic_ct/DATASET/) for objective accuracy comparison.
"""

import os
import json
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.preprocessing import (
    preprocess_e1_original,
    preprocess_e2_normalization_only,
    preprocess_e3_clahe,
    preprocess_e4_median_norm,
    preprocess_e5_gaussian_norm,
    preprocess_e6_bilateral_norm,
    preprocess_e7_proposed_adaptive,
)
from src.adaptive_preprocessing import (
    apply_nlm_filtering,
    apply_wavelet_denoising,
    apply_hu_windowing,
    apply_zscore_normalization,
    to_display_uint8,
)
from src.image_quality import evaluate_image_quality


def _prep_t7_nlm_norm(
    image: np.ndarray, target_size: Tuple[int, int] = (224, 224)
) -> Tuple[np.ndarray, np.ndarray]:
    """T7: Non-Local Means (NLM) patch denoising + [0, 1] normalization."""
    den_arr, _ = apply_nlm_filtering(image, h=None, patch_size=5, patch_distance=6)
    _, norm_flt = preprocess_e2_normalization_only(den_arr, target_size=target_size)
    vis_u8 = np.clip(norm_flt * 255.0, 0, 255).astype(np.uint8)
    return vis_u8, norm_flt


def _prep_t8_wavelet_norm(
    image: np.ndarray, target_size: Tuple[int, int] = (224, 224)
) -> Tuple[np.ndarray, np.ndarray]:
    """T8: Wavelet-based DWT soft-thresholding denoising + [0, 1] normalization."""
    den_arr, _ = apply_wavelet_denoising(
        image, wavelet="db2", level=2, mode="soft", threshold_scale=0.85
    )
    _, norm_flt = preprocess_e2_normalization_only(den_arr, target_size=target_size)
    vis_u8 = np.clip(norm_flt * 255.0, 0, 255).astype(np.uint8)
    return vis_u8, norm_flt


def _prep_t9_hu_zscore(
    image: np.ndarray, target_size: Tuple[int, int] = (224, 224), is_hu: Optional[bool] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """T9: Pancreatic HU Windowing (WL=40, WW=350) + Foreground Z-Score Standardization."""
    win_arr, _ = apply_hu_windowing(
        image, window_center=40.0, window_width=350.0, is_hu=is_hu, preserve_hu_scale=True
    )
    z_arr, _ = apply_zscore_normalization(win_arr, foreground_only=True, clip_range=(-5.0, 5.0))
    vis_u8 = to_display_uint8(z_arr, robust_zscore=True)
    if (vis_u8.shape[1], vis_u8.shape[0]) != target_size:
        vis_u8 = cv2.resize(vis_u8, target_size, interpolation=cv2.INTER_AREA)
    norm_flt = vis_u8.astype(np.float32) / 255.0
    return vis_u8, norm_flt


TEN_TECHNIQUES_REGISTRY: Dict[str, Dict[str, Any]] = {
    "T1": {
        "id": "T1",
        "name": "Original CT Image",
        "category": "Baseline",
        "func": preprocess_e1_original,
        "description": "Unprocessed CT slice resized to 224x224 and scaled to [0, 1].",
    },
    "T2": {
        "id": "T2",
        "name": "Min-Max Normalization",
        "category": "Intensity Scaling",
        "func": preprocess_e2_normalization_only,
        "description": "Linear min-max intensity stretching to [0, 1].",
    },
    "T3": {
        "id": "T3",
        "name": "CLAHE",
        "category": "Histogram Equalization",
        "func": preprocess_e3_clahe,
        "description": "Contrast Limited Adaptive Histogram Equalization (clip=2.5, 8x8 tiles).",
    },
    "T4": {
        "id": "T4",
        "name": "Median Filtering",
        "category": "Non-Linear Denoising",
        "func": preprocess_e4_median_norm,
        "description": "3x3 median filter for impulse noise suppression + Min-Max normalization.",
    },
    "T5": {
        "id": "T5",
        "name": "Gaussian Filtering",
        "category": "Linear Smoothing",
        "func": preprocess_e5_gaussian_norm,
        "description": "5x5 Gaussian smoothing (sigma=1.0) + Min-Max normalization.",
    },
    "T6": {
        "id": "T6",
        "name": "Bilateral Filtering",
        "category": "Edge-Preserving Denoise",
        "func": preprocess_e6_bilateral_norm,
        "description": "Bilateral spatial-range filter (d=5, sigma=50) + Min-Max normalization.",
    },
    "T7": {
        "id": "T7",
        "name": "Non-Local Means Denoising",
        "category": "Patch Denoising",
        "func": _prep_t7_nlm_norm,
        "description": "Non-local patch similarity denoising + Min-Max normalization.",
    },
    "T8": {
        "id": "T8",
        "name": "Wavelet Denoising",
        "category": "Frequency Denoising",
        "func": _prep_t8_wavelet_norm,
        "description": "Daubechies-2 (level=2) multi-scale DWT soft thresholding + normalization.",
    },
    "T9": {
        "id": "T9",
        "name": "HU Windowing + Z-Score",
        "category": "Clinical Standardization",
        "func": _prep_t9_hu_zscore,
        "description": "Pancreatic soft-tissue HU windowing (WL=40, WW=350) + Z-score normalization.",
    },
    "T10": {
        "id": "T10",
        "name": "Proposed Adaptive Preprocessing",
        "category": "Proposed Adaptive",
        "func": preprocess_e7_proposed_adaptive,
        "description": "HU/percentile windowing + Bilateral denoising + CLAHE + 224x224 normalization.",
    },
}


def _compute_composite_quality_scores(records: List[Dict[str, Any]]) -> None:
    """
    Computes a transparent normalized composite image-quality score (0-100)
    across the 10 techniques using equal weights (25% each) on:
      - RMS Contrast
      - SNR (dB)
      - Shannon Entropy
      - Edge Preservation Index (EPI)
    """
    metric_keys = ["contrast_rms", "snr_db", "entropy", "edge_preservation_index"]
    norm_maps: Dict[str, List[float]] = {}
    for mk in metric_keys:
        vals = [float(r["iqa"][mk]) for r in records]
        vmin, vmax = min(vals), max(vals)
        if vmax - vmin > 1e-8:
            norm_maps[mk] = [(v - vmin) / (vmax - vmin) for v in vals]
        else:
            norm_maps[mk] = [1.0 for _ in vals]

    for idx, rec in enumerate(records):
        score = 25.0 * sum(norm_maps[mk][idx] for mk in metric_keys)
        rec["quality_score"] = float(round(score, 2))

    # Assign ranks (1 = highest composite score)
    ordered = sorted(range(len(records)), key=lambda i: records[i]["quality_score"], reverse=True)
    for rank, i in enumerate(ordered, start=1):
        records[i]["rank"] = rank


def evaluate_10_techniques_on_slice(
    raw_slice: np.ndarray,
    svm_model: Optional[Any] = None,
    cnn_model: Optional[Any] = None,
    target_size: Tuple[int, int] = (224, 224),
) -> Dict[str, Any]:
    """
    Applies all 10 preprocessing techniques (T1..T10) to `raw_slice`, computes IQA
    metrics, runs real inference using the provided trained SVM and CNN models,
    and ranks all 10 techniques cleanly.
    """
    if raw_slice is None or np.asarray(raw_slice).size == 0:
        raise ValueError("Input CT slice is empty.")

    arr = np.asarray(raw_slice, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[2] in (3, 4) and arr.shape[0] > 16 and arr.shape[1] > 16:
        arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
        arr = cv2.cvtColor(
            arr_u8, cv2.COLOR_RGB2GRAY if arr.shape[2] == 3 else cv2.COLOR_RGBA2GRAY
        ).astype(np.float32)
    elif arr.ndim == 3:
        arr = arr[arr.shape[0] // 2]

    if arr.ndim != 2 or min(arr.shape) < 8:
        raise ValueError(f"Expected a valid 2D CT slice (>=8x8), got shape {arr.shape}.")

    # Detect true calibrated HU values when present (vs standard 8-bit PNG/JPG images)
    arr_min, arr_max = float(np.min(arr)), float(np.max(arr))
    is_hu = (arr_min <= -150.0) and (arr_max >= 150.0)
    ref_u8 = to_display_uint8(arr)

    records: List[Dict[str, Any]] = []
    for tid in ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10"]:
        spec = TEN_TECHNIQUES_REGISTRY[tid]
        try:
            if tid == "T9":
                src_in = arr if is_hu else ref_u8
                vis_u8, norm_flt = _prep_t9_hu_zscore(src_in, target_size=target_size, is_hu=is_hu)
            elif tid == "T10":
                src_in = arr if is_hu else ref_u8
                vis_u8, norm_flt = preprocess_e7_proposed_adaptive(
                    src_in, is_hu=is_hu, target_size=target_size
                )
            else:
                vis_u8, norm_flt = spec["func"](ref_u8, target_size=target_size)

            iqa = evaluate_image_quality(vis_u8, ref_u8)

            svm_res = None
            if svm_model is not None and getattr(svm_model, "is_trained", False):
                svm_res = svm_model.predict_slice(norm_flt)

            cnn_res = None
            if cnn_model is not None and getattr(cnn_model, "is_trained", False):
                cnn_res = cnn_model.predict_slice(norm_flt, generate_cam=False)

            records.append({
                "id": tid,
                "name": spec["name"],
                "category": spec["category"],
                "description": spec["description"],
                "vis_u8": vis_u8,
                "norm_flt": norm_flt,
                "iqa": iqa,
                "svm": svm_res,
                "cnn": cnn_res,
                "error": None,
            })
        except Exception as exc:
            # Keep other techniques running if one encounters an unexpected error
            fallback_vis = cv2.resize(ref_u8, target_size, interpolation=cv2.INTER_AREA)
            fallback_flt = fallback_vis.astype(np.float32) / 255.0
            records.append({
                "id": tid,
                "name": spec["name"],
                "category": spec["category"],
                "description": spec["description"],
                "vis_u8": fallback_vis,
                "norm_flt": fallback_flt,
                "iqa": {
                    "contrast_rms": 0.0,
                    "contrast_michelson": 0.0,
                    "snr_db": 0.0,
                    "snr_linear": 0.0,
                    "entropy": 0.0,
                    "edge_preservation_index": 0.0,
                },
                "svm": None,
                "cnn": None,
                "error": str(exc),
            })

    _compute_composite_quality_scores(records)
    best_record = min(records, key=lambda r: r["rank"])

    return {
        "records": records,
        "best_technique": best_record,
        "ref_u8": ref_u8,
    }


def render_10_technique_comparison_frame(
    eval_result: Dict[str, Any],
    slice_name: str = "CT Slice",
) -> np.ndarray:
    """
    Renders all 10 techniques' processed CT slices, IQA metrics, and model
    predictions into ONE unified 2x5 visual comparison frame (RGB uint8 numpy array)
    with non-overlapping titles and captions.
    Highlights the top-ranked technique with a green frame border.
    """
    records = eval_result["records"]
    best_id = eval_result["best_technique"]["id"]

    fig, axes = plt.subplots(2, 5, figsize=(22, 11.2), dpi=130)
    fig.patch.set_facecolor("#0F172A")

    for ax, rec in zip(axes.ravel(), records):
        is_best = (rec["id"] == best_id)
        ax.imshow(rec["vis_u8"], cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([])
        ax.set_yticks([])

        border_color = "#10B981" if is_best else "#475569"
        border_lw = 3.5 if is_best else 1.2
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(border_lw)

        rank_badge = f"#{rec['rank']}" + (" BEST" if is_best else "")
        title_color = "#34D399" if is_best else "#F8FAFC"
        ax.set_title(
            f"{rec['id']}: {rec['name']}\n[{rank_badge} | Score: {rec['quality_score']:.1f}/100]",
            fontsize=10.0,
            fontweight="bold",
            color=title_color,
            pad=8,
        )

        iqa = rec["iqa"]
        iqa_line = (
            f"C:{iqa['contrast_rms']:.3f} | SNR:{iqa['snr_db']:.1f}dB | "
            f"H:{iqa['entropy']:.2f} | EPI:{iqa['edge_preservation_index']:.2f}"
        )

        pred_parts = []
        if rec["svm"] is not None:
            s_lbl = "Tumor" if rec["svm"]["class_id"] == 1 else "Normal"
            pred_parts.append(f"SVM:{s_lbl} ({rec['svm']['tumor_probability']*100:.0f}%)")
        if rec["cnn"] is not None:
            c_lbl = "Tumor" if rec["cnn"]["class_id"] == 1 else "Normal"
            pred_parts.append(f"CNN:{c_lbl} ({rec['cnn']['tumor_probability']*100:.0f}%)")
        pred_line = " | ".join(pred_parts) if pred_parts else "Predictions unavailable"

        ax.set_xlabel(
            f"{iqa_line}\n{pred_line}",
            fontsize=8.2,
            color="#E2E8F0",
            labelpad=6,
        )

    fig.suptitle(
        f"10-Technique Pancreatic CT Preprocessing & Tumor Detection Comparison — {slice_name}\n"
        f"Top-Ranked Technique: {eval_result['best_technique']['id']} ({eval_result['best_technique']['name']}) "
        f"| Composite IQA Score: {eval_result['best_technique']['quality_score']:.1f}/100",
        fontsize=14,
        fontweight="bold",
        color="#FFFFFF",
        y=0.97,
    )
    # Explicit spacing prevents Row 1 footers from overlapping Row 2 titles
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.07, hspace=0.40, wspace=0.14)

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    rgb = np.array(rgba[:, :, :3], copy=True)
    plt.close(fig)
    return rgb


def run_10_technique_dataset_benchmark(base_dir: str) -> Dict[str, Any]:
    """
    Runs a controlled benchmark of all 10 techniques (T1..T10) across the
    `pancreatic_ct/DATASET/` train and test splits using an identical RBF SVM
    classifier (`C=2.0, gamma='scale', random_state=42`) and StandardScaler
    fitted strictly on training data.
    """
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
    )

    ds_root = os.path.join(base_dir, "pancreatic_ct", "DATASET")
    if not os.path.exists(ds_root):
        raise FileNotFoundError(
            f"Conference dataset not found at '{ds_root}'. "
            "Restore 'pancreatic_ct/DATASET/' before running the 10-technique dataset benchmark."
        )

    def _load_raw_split(split_name: str) -> Tuple[List[np.ndarray], np.ndarray]:
        split_dir = os.path.join(ds_root, split_name, split_name)
        imgs: List[np.ndarray] = []
        lbls: List[int] = []
        for sub, lbl in [("normal", 0), ("pancreatic_tumor", 1)]:
            sub_dir = os.path.join(split_dir, sub)
            if not os.path.exists(sub_dir):
                continue
            for f in sorted(os.listdir(sub_dir)):
                if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
                    im = cv2.imread(os.path.join(sub_dir, f), cv2.IMREAD_GRAYSCALE)
                    if im is not None:
                        imgs.append(im)
                        lbls.append(lbl)
        if not imgs:
            raise FileNotFoundError(f"No CT images found in '{split_dir}'.")
        return imgs, np.array(lbls, dtype=np.int64)

    from src.feature_extraction import extract_radiomic_features

    raw_train, y_train = _load_raw_split("train")
    raw_test, y_test = _load_raw_split("test")

    results: Dict[str, Any] = {}
    records_for_rank: List[Dict[str, Any]] = []

    for tid in ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10"]:
        spec = TEN_TECHNIQUES_REGISTRY[tid]
        fn = spec["func"]

        tr_feats = []
        for im in raw_train:
            _, n_flt = fn(im, target_size=(224, 224))
            tr_feats.append(extract_radiomic_features(n_flt))
        X_tr = np.array(tr_feats, dtype=np.float32)

        te_feats = []
        iqas = []
        for im in raw_test:
            u8, n_flt = fn(im, target_size=(224, 224))
            te_feats.append(extract_radiomic_features(n_flt))
            iqas.append(evaluate_image_quality(u8, im))
        X_te = np.array(te_feats, dtype=np.float32)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        clf = SVC(C=2.0, kernel="rbf", probability=True, random_state=42)
        clf.fit(X_tr_s, y_train)
        y_pred = clf.predict(X_te_s)
        y_prob = clf.predict_proba(X_te_s)[:, 1]

        tn, fp, fn_cnt, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
        avg_iqa = {
            "contrast_rms": float(np.mean([q["contrast_rms"] for q in iqas])),
            "snr_db": float(np.mean([q["snr_db"] for q in iqas])),
            "entropy": float(np.mean([q["entropy"] for q in iqas])),
            "edge_preservation_index": float(np.mean([q["edge_preservation_index"] for q in iqas])),
        }
        cls_metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "sensitivity": float(recall_score(y_test, y_pred, zero_division=0)),
            "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
            "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, y_prob)),
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn_cnt),
        }

        rec = {
            "id": tid,
            "name": spec["name"],
            "category": spec["category"],
            "iqa": avg_iqa,
            "classification": cls_metrics,
        }
        records_for_rank.append(rec)
        results[tid] = rec

    _compute_composite_quality_scores(records_for_rank)

    out_json = os.path.join(base_dir, "models", "ten_technique_benchmark.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results
