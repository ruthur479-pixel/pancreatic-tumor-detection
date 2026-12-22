"""
Module: preprocessing.py
Description: Dedicated 3-Step CT Image Preprocessing Pipeline for Pancreatic Tumor Detection.

Pipeline Steps:
  1. Step 1: Pancreatic HU Windowing (Hounsfield Unit Intensity Rescaling)
     - Maps raw CT / abdominal soft-tissue intensities to optimal contrast range (WL: 40 HU, WW: 350 HU).
  2. Step 2: Edge-Preserving Denoising
     - Bilateral filtering to reduce CT quantum mottle and sensor noise while preserving lesion borders.
  3. Step 3: Contrast Enhancement (CLAHE) & Normalization
     - Contrast-Limited Adaptive Histogram Equalization to accentuate subtle hypoattenuating tumor margins,
       followed by uniform resizing (224x224) and [0, 1] floating-point normalization.
"""

from typing import Tuple, Dict, Any, Union, Optional
import numpy as np
import cv2


def step1_hu_windowing(
    image: np.ndarray,
    window_center: float = 40.0,
    window_width: float = 350.0,
    is_hu: bool = False
) -> np.ndarray:
    """
    Step 1: Pancreatic / Abdominal HU Windowing.
    
    In abdominal CT scans, pancreas parenchyma is typically in the +30 to +50 HU range.
    A window of WL=40, WW=350 clips out dense skeletal bone (>215 HU) and visceral gas (<-135 HU),
    optimizing soft-tissue contrast.

    Args:
        image: Input CT image (2D numpy array, uint8, uint16, or float).
        window_center: Level/Center in Hounsfield Units (default 40 HU).
        window_width: Width in Hounsfield Units (default 350 HU).
        is_hu: True if input array is calibrated in raw Hounsfield Units.

    Returns:
        np.ndarray: Windowed image scaled to uint8 [0, 255].
    """
    img_float = image.astype(np.float32)

    if is_hu:
        min_hu = window_center - (window_width / 2.0)  # -135 HU
        max_hu = window_center + (window_width / 2.0)  # +215 HU
        windowed = np.clip(img_float, min_hu, max_hu)
        windowed = ((windowed - min_hu) / (max_hu - min_hu)) * 255.0
        return np.clip(windowed, 0, 255).astype(np.uint8)
    else:
        # For standard 8-bit / 16-bit images without raw HU calibration:
        # Use percentile contrast stretching to suppress extreme background/bone artifacts
        p_low, p_high = np.percentile(img_float, (2.0, 98.0))
        if p_high > p_low:
            stretched = (img_float - p_low) / (p_high - p_low) * 255.0
            return np.clip(stretched, 0, 255).astype(np.uint8)
        else:
            return np.clip(img_float, 0, 255).astype(np.uint8)


def step2_denoising(
    image: np.ndarray,
    method: str = "bilateral",
    diameter: int = 5,
    sigma_color: float = 50.0,
    sigma_space: float = 50.0
) -> np.ndarray:
    """
    Step 2: Edge-Preserving Denoising.
    
    Medical CT scans suffer from quantum noise (mottle) due to radiation dose limits.
    Bilateral filtering smooths planar soft-tissue regions while preserving sharp tumor margins
    and vascular boundaries.

    Args:
        image: 2D uint8 image from Step 1.
        method: 'bilateral' or 'gaussian'.
        diameter: Diameter of each pixel neighborhood.
        sigma_color: Filter sigma in the color/intensity space.
        sigma_space: Filter sigma in the coordinate space.

    Returns:
        np.ndarray: Denoised uint8 image.
    """
    if method == "bilateral":
        # Bilateral filter preserves sharp lesion borders
        denoised = cv2.bilateralFilter(
            image, d=diameter, sigmaColor=sigma_color, sigmaSpace=sigma_space
        )
    elif method == "gaussian":
        denoised = cv2.GaussianBlur(image, (5, 5), sigmaX=1.0)
    elif method == "median":
        denoised = cv2.medianBlur(image, 3)
    elif method == "nlm":
        from src.adaptive_preprocessing import apply_nlm_filtering, to_display_uint8
        den_f, _ = apply_nlm_filtering(image)
        denoised = to_display_uint8(den_f)
    elif method == "wavelet":
        from src.adaptive_preprocessing import apply_wavelet_denoising, to_display_uint8
        den_f, _ = apply_wavelet_denoising(image)
        denoised = to_display_uint8(den_f)
    else:
        denoised = image.copy()

    return denoised


def step3_clahe_and_normalize(
    image: np.ndarray,
    clip_limit: float = 2.5,
    grid_size: Tuple[int, int] = (8, 8),
    target_size: Optional[Tuple[int, int]] = (224, 224)
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Step 3: Contrast Enhancement (CLAHE) & Normalization.
    
    Pancreatic tumors are subtle and often isodense/hypoattenuating with surrounding tissue.
    CLAHE amplifies local contrast without over-amplifying noise, followed by resizing
    and float [0, 1] normalization.

    Args:
        image: 2D uint8 image from Step 2.
        clip_limit: Threshold for contrast limiting in CLAHE.
        grid_size: Size of contextual grid tiles for adaptive equalization.
        target_size: (width, height) to resize for deep learning and feature extraction.

    Returns:
        Tuple[np.ndarray, np.ndarray]:
            - enhanced_uint8: Resized CLAHE image in uint8 [0, 255] for visualization.
            - normalized_float: Float32 image scaled to [0.0, 1.0] for model inference.
    """
    # 1. Apply CLAHE
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
    clahe_img = clahe.apply(image)

    # 2. Resize to standard model dimension (224 x 224) when target_size is specified
    if target_size is not None and (clahe_img.shape[1], clahe_img.shape[0]) != target_size:
        resized_img = cv2.resize(clahe_img, target_size, interpolation=cv2.INTER_AREA)
    else:
        resized_img = clahe_img

    # 3. Floating-point [0.0, 1.0] normalization
    normalized_float = resized_img.astype(np.float32) / 255.0

    return resized_img, normalized_float


def preprocess_ct_pipeline(
    image: np.ndarray,
    is_hu: bool = False,
    target_size: Tuple[int, int] = (224, 224),
    return_intermediates: bool = False,
    use_adaptive: bool = False,
    spacing: Tuple[float, ...] = None,
    mask: np.ndarray = None,
) -> Union[np.ndarray, Dict[str, Any]]:
    """
    Executes the CT preprocessing pipeline.
    Preserves the default 3-step pipeline for existing model compatibility, and optionally
    routes through the 7-technique adaptive preprocessing workflow when `use_adaptive=True`.
    """
    if use_adaptive:
        from src.adaptive_preprocessing import (
            analyze_ct_characteristics,
            recommend_adaptive_pipeline,
            run_preprocessing_pipeline,
            prepare_for_existing_models,
        )
        chars = analyze_ct_characteristics(image, is_hu=is_hu, spacing=spacing)
        rec = recommend_adaptive_pipeline(chars, has_mask=(mask is not None))
        res = run_preprocessing_pipeline(
            image,
            steps=rec["selected_steps"],
            params=rec["suggested_params"],
            is_hu=is_hu,
            spacing=spacing,
            mask=mask,
        )
        model_ready = prepare_for_existing_models(
            res["processed"],
            target_size=target_size,
            was_zscored=("zscore_normalization" in rec["selected_steps"]),
        )
        if return_intermediates:
            res["recommendation"] = rec
            res["final_normalized"] = model_ready
            return res
        return model_ready

    # Default 3-step pipeline (preserved intact for existing models)
    # Step 1: HU Windowing
    s1_windowed = step1_hu_windowing(image, window_center=40.0, window_width=350.0, is_hu=is_hu)

    # Step 2: Denoising
    s2_denoised = step2_denoising(s1_windowed, method="bilateral")

    # Step 3: CLAHE & Normalization
    s3_clahe, final_normalized = step3_clahe_and_normalize(
        s2_denoised, clip_limit=2.5, grid_size=(8, 8), target_size=target_size
    )

    if return_intermediates:
        return {
            "raw": image,
            "step1_windowed": s1_windowed,
            "step2_denoised": s2_denoised,
            "step3_clahe": s3_clahe,
            "final_normalized": final_normalized,
        }

    return final_normalized


# =========================================================================
# CONTROLLED EXPERIMENTS FOR OBJECTIVE 1 (E1 TO E7 ABLATION STUDY)
# =========================================================================

def preprocess_e1_original(image: np.ndarray, target_size: Optional[Tuple[int, int]] = (224, 224)) -> Tuple[np.ndarray, np.ndarray]:
    """E1: Original images (resized, unenhanced)."""
    img_uint8 = np.clip(image, 0, 255).astype(np.uint8)
    if target_size is not None and (img_uint8.shape[1], img_uint8.shape[0]) != target_size:
        resized = cv2.resize(img_uint8, target_size, interpolation=cv2.INTER_AREA)
    else:
        resized = img_uint8
    norm_float = resized.astype(np.float32) / 255.0
    return resized, norm_float


def preprocess_e2_normalization_only(image: np.ndarray, target_size: Optional[Tuple[int, int]] = (224, 224)) -> Tuple[np.ndarray, np.ndarray]:
    """E2: Normalization only (Min-Max [0, 1] linear stretching)."""
    img_f = image.astype(np.float32)
    i_min, i_max = float(np.min(img_f)), float(np.max(img_f))
    if i_max > i_min:
        norm_255 = ((img_f - i_min) / (i_max - i_min) * 255.0).astype(np.uint8)
    else:
        norm_255 = np.clip(img_f, 0, 255).astype(np.uint8)

    if target_size is not None and (norm_255.shape[1], norm_255.shape[0]) != target_size:
        resized = cv2.resize(norm_255, target_size, interpolation=cv2.INTER_AREA)
    else:
        resized = norm_255
    norm_float = resized.astype(np.float32) / 255.0
    return resized, norm_float


def preprocess_e3_clahe(image: np.ndarray, clip_limit: float = 2.5, grid_size: Tuple[int, int] = (8, 8), target_size: Optional[Tuple[int, int]] = (224, 224)) -> Tuple[np.ndarray, np.ndarray]:
    """E3: CLAHE directly applied without filtering or windowing."""
    _, norm_e2 = preprocess_e2_normalization_only(image, target_size=target_size)
    uint8_img = np.clip(norm_e2 * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
    enhanced = clahe.apply(uint8_img)
    norm_float = enhanced.astype(np.float32) / 255.0
    return enhanced, norm_float


def preprocess_e4_median_norm(image: np.ndarray, ksize: int = 3, target_size: Optional[Tuple[int, int]] = (224, 224)) -> Tuple[np.ndarray, np.ndarray]:
    """E4: Median filtering + normalization."""
    raw_uint8 = np.clip(image, 0, 255).astype(np.uint8)
    denoised = cv2.medianBlur(raw_uint8, ksize)
    return preprocess_e2_normalization_only(denoised, target_size=target_size)


def preprocess_e5_gaussian_norm(image: np.ndarray, ksize: Tuple[int, int] = (5, 5), sigma: float = 1.0, target_size: Optional[Tuple[int, int]] = (224, 224)) -> Tuple[np.ndarray, np.ndarray]:
    """E5: Gaussian filtering + normalization."""
    raw_uint8 = np.clip(image, 0, 255).astype(np.uint8)
    denoised = cv2.GaussianBlur(raw_uint8, ksize, sigmaX=sigma)
    return preprocess_e2_normalization_only(denoised, target_size=target_size)


def preprocess_e6_bilateral_norm(image: np.ndarray, d: int = 5, sigma_color: float = 50.0, sigma_space: float = 50.0, target_size: Optional[Tuple[int, int]] = (224, 224)) -> Tuple[np.ndarray, np.ndarray]:
    """E6: Bilateral filtering + normalization."""
    raw_uint8 = np.clip(image, 0, 255).astype(np.uint8)
    denoised = cv2.bilateralFilter(raw_uint8, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    return preprocess_e2_normalization_only(denoised, target_size=target_size)


def preprocess_e7_proposed_adaptive(image: np.ndarray, is_hu: bool = False, target_size: Optional[Tuple[int, int]] = (224, 224)) -> Tuple[np.ndarray, np.ndarray]:
    """E7: Proposed adaptive preprocessing (HU Windowing + Bilateral Denoising + CLAHE + Normalization)."""
    # 1. HU Windowing
    s1 = step1_hu_windowing(image, window_center=40.0, window_width=350.0, is_hu=is_hu)
    # 2. Bilateral Denoising
    s2 = step2_denoising(s1, method="bilateral", diameter=5, sigma_color=50.0, sigma_space=50.0)
    # 3. CLAHE & Normalization
    s3, norm_float = step3_clahe_and_normalize(s2, clip_limit=2.5, grid_size=(8, 8), target_size=target_size)
    return s3, norm_float


def preprocess_e8_nlm_norm(
    image: np.ndarray,
    h: float = 7.0,
    template_window_size: int = 7,
    search_window_size: int = 21,
    target_size: Optional[Tuple[int, int]] = (224, 224),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    E8: Non-Local Means (NLM) Denoising + Min-Max Normalization.
    Uses OpenCV `cv2.fastNlMeansDenoising` to preserve fine pancreatic structures while suppressing mottle.
    """
    img_f = np.asarray(image, dtype=np.float32)
    i_min, i_max = float(np.min(img_f)), float(np.max(img_f))
    if i_min < 0.0 or i_max > 255.0:
        src_u8 = ((img_f - i_min) / max(i_max - i_min, 1e-6) * 255.0).astype(np.uint8)
    else:
        src_u8 = np.clip(img_f, 0, 255).astype(np.uint8)

    denoised = cv2.fastNlMeansDenoising(
        src_u8,
        None,
        h=float(h),
        templateWindowSize=int(template_window_size),
        searchWindowSize=int(search_window_size),
    )
    return preprocess_e2_normalization_only(denoised, target_size=target_size)


def preprocess_e9_anisotropic_norm(
    image: np.ndarray,
    n_iter: int = 10,
    kappa: float = 0.08,
    gamma: float = 0.10,
    option: int = 2,
    target_size: Optional[Tuple[int, int]] = (224, 224),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    E9: Anisotropic Diffusion Filtering + Min-Max Normalization.
    Perona-Malik edge-preserving PDE diffusion with CFL-stable parameters.
    """
    from src.adaptive_preprocessing import apply_anisotropic_diffusion
    diffused, _ = apply_anisotropic_diffusion(
        image, n_iter=n_iter, kappa=kappa, gamma=gamma, option=option
    )
    return preprocess_e2_normalization_only(diffused, target_size=target_size)


def preprocess_e10_wavelet_norm(
    image: np.ndarray,
    wavelet: str = "db2",
    level: int = 2,
    mode: str = "soft",
    threshold_scale: float = 0.85,
    target_size: Optional[Tuple[int, int]] = (224, 224),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    E10: Wavelet-Based Denoising + Min-Max Normalization.
    Multi-level DWT decomposition (PyWavelets when available, NumPy DWT fallback),
    soft thresholding on detail coefficients, reconstruction, and normalization.
    """
    from src.adaptive_preprocessing import apply_wavelet_denoising
    denoised, _ = apply_wavelet_denoising(
        image, wavelet=wavelet, level=level, mode=mode, threshold_scale=threshold_scale
    )
    return preprocess_e2_normalization_only(denoised, target_size=target_size)


EXPERIMENTS_REGISTRY = {
    "E1": {
        "id": "E1",
        "name": "Original images",
        "category": "Baseline",
        "func": preprocess_e1_original,
        "params": {},
        "description": "Raw CT slice without contrast stretching or artifact filtering."
    },
    "E2": {
        "id": "E2",
        "name": "Normalization only",
        "category": "Standard Scaling",
        "func": preprocess_e2_normalization_only,
        "params": {"scaling": "min-max [0, 1]"},
        "description": "Linear Min-Max stretching to [0, 1] range without spatial filtering."
    },
    "E3": {
        "id": "E3",
        "name": "CLAHE",
        "category": "Histogram Equalization",
        "func": preprocess_e3_clahe,
        "params": {"clip_limit": 2.5, "grid_size": (8, 8)},
        "description": "Contrast-Limited Adaptive Histogram Equalization applied directly."
    },
    "E4": {
        "id": "E4",
        "name": "Median filtering + normalization",
        "category": "Non-linear Denoising",
        "func": preprocess_e4_median_norm,
        "params": {"ksize": 3},
        "description": "3x3 Median filter suppressing impulse noise + min-max normalization."
    },
    "E5": {
        "id": "E5",
        "name": "Gaussian filtering + normalization",
        "category": "Linear Smoothing",
        "func": preprocess_e5_gaussian_norm,
        "params": {"ksize": (5, 5), "sigma": 1.0},
        "description": "5x5 Gaussian blur (sigma=1.0) smoothing sensor mottle + normalization."
    },
    "E6": {
        "id": "E6",
        "name": "Bilateral filtering + normalization",
        "category": "Edge-Preserving Denoising",
        "func": preprocess_e6_bilateral_norm,
        "params": {"d": 5, "sigma_color": 50.0, "sigma_space": 50.0},
        "description": "Bilateral filter smoothing soft-tissue while preserving borders + normalization."
    },
    "E7": {
        "id": "E7",
        "name": "Proposed adaptive preprocessing",
        "category": "Proposed Adaptive Pipeline",
        "func": preprocess_e7_proposed_adaptive,
        "params": {"window_center": 40.0, "window_width": 350.0, "bilateral_d": 5, "clahe_clip": 2.5, "clahe_grid": (8, 8)},
        "description": "Combined Adaptive HU Windowing + Bilateral Denoising + CLAHE + Normalization."
    }
}

EXPERIMENTS_REGISTRY_10: Dict[str, Dict[str, Any]] = {
    **EXPERIMENTS_REGISTRY,
    "E8": {
        "id": "E8",
        "name": "Non-Local Means Denoising",
        "category": "Patch-Based Denoising",
        "func": preprocess_e8_nlm_norm,
        "params": {"h": 7.0, "template_window_size": 7, "search_window_size": 21},
        "description": "OpenCV Non-Local Means filtering reducing CT quantum noise while preserving lesion borders + Min-Max normalization."
    },
    "E9": {
        "id": "E9",
        "name": "Anisotropic Diffusion Filtering",
        "category": "Edge-Preserving PDE Diffusion",
        "func": preprocess_e9_anisotropic_norm,
        "params": {"n_iter": 10, "kappa": 0.08, "gamma": 0.10, "option": 2},
        "description": "Perona-Malik edge-preserving diffusion with CFL-stable parameters + Min-Max normalization."
    },
    "E10": {
        "id": "E10",
        "name": "Wavelet-Based Denoising",
        "category": "Multi-Resolution Frequency Denoising",
        "func": preprocess_e10_wavelet_norm,
        "params": {"wavelet": "db2", "level": 2, "mode": "soft", "threshold_scale": 0.85},
        "description": "2D DWT decomposition, MAD detail-band soft thresholding, reconstruction + Min-Max normalization."
    },
}


def letterbox_to_square(image: np.ndarray, target_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
    """
    Resizes an image to `target_size` while preserving its original aspect ratio
    via centered zero/edge padding (avoids stretching rectangular CT scans).
    """
    arr = np.asarray(image)
    h, w = arr.shape[:2]
    tw, th = int(target_size[0]), int(target_size[1])
    if (w, h) == (tw, th):
        return np.array(arr, copy=True)
    if h == w:
        return cv2.resize(arr, (tw, th), interpolation=cv2.INTER_AREA)

    scale = min(tw / max(w, 1), th / max(h, 1))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    pad_val = float(np.min(arr)) if arr.size > 0 else 0.0
    canvas = np.full((th, tw), pad_val, dtype=resized.dtype)
    y_off = (th - new_h) // 2
    x_off = (tw - new_w) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
    return canvas


def apply_experiment_safely(
    exp_id: str,
    image: np.ndarray,
    is_hu: bool = False,
    target_size: Optional[Tuple[int, int]] = None,
    model_size: Tuple[int, int] = (224, 224),
) -> Dict[str, Any]:
    """
    Applies a single experiment (E1-E10) safely to `image` without mutating the source array.

    - Preserves original aspect ratio in `vis_u8` when `target_size=None`.
    - Produces `model_flt` (`model_size` float32 [0, 1]) via aspect-preserving letterbox
      (identical to direct resize when input is square).
    - Uses verified `is_hu` ONLY for E7, never applying inappropriate HU windowing on ordinary PNGs.
    - Returns structured error metadata if the technique fails so other techniques keep running.
    """
    if exp_id not in EXPERIMENTS_REGISTRY_10:
        return {"ok": False, "error": f"Unknown experiment ID '{exp_id}'."}

    spec = EXPERIMENTS_REGISTRY_10[exp_id]
    try:
        if image is None or np.asarray(image).size == 0:
            raise ValueError("Input image is empty.")

        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[arr.shape[0] // 2]
        if arr.ndim != 2 or min(arr.shape) < 8:
            raise ValueError(f"Expected a valid 2D CT image (>=8x8), got shape {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

        # For non-E7 techniques on raw HU scans (<0 or >255), map full dynamic range safely
        # to [0, 255] float32 so E1/E4/E5/E6/E8 do not clip negative HU values to zero.
        arr_min, arr_max = float(np.min(arr)), float(np.max(arr))
        is_eight_bit_range = (arr_min >= 0.0 and arr_max <= 255.0)

        if exp_id == "E7":
            # Only allow HU windowing when verified HU data is supplied
            vis_u8, norm_flt = spec["func"](arr, is_hu=bool(is_hu and not is_eight_bit_range), target_size=target_size)
        else:
            if not is_eight_bit_range and arr_max > arr_min:
                scaled_in = ((arr - arr_min) / (arr_max - arr_min) * 255.0).astype(np.float32)
            else:
                scaled_in = arr
            vis_u8, norm_flt = spec["func"](scaled_in, target_size=target_size)

        model_flt = letterbox_to_square(norm_flt, target_size=model_size).astype(np.float32)
        model_flt = np.clip(model_flt, 0.0, 1.0)

        return {
            "ok": True,
            "id": exp_id,
            "name": spec["name"],
            "category": spec["category"],
            "description": spec["description"],
            "params": spec.get("params", {}),
            "vis_u8": vis_u8,
            "norm_flt": norm_flt,
            "model_flt": model_flt,
            "error": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "id": exp_id,
            "name": spec["name"],
            "category": spec["category"],
            "description": spec["description"],
            "params": spec.get("params", {}),
            "vis_u8": None,
            "norm_flt": None,
            "model_flt": None,
            "error": str(exc),
        }

# Re-export the advanced & adaptive preprocessing techniques for unified pipeline access
from src.adaptive_preprocessing import (  # noqa: E402, F401
    HU_WINDOW_PRESETS,
    TECHNIQUE_INFO,
    apply_hu_windowing,
    apply_nlm_filtering,
    apply_bilateral_filtering,
    apply_anisotropic_diffusion,
    apply_wavelet_denoising,
    apply_3d_isotropic_resampling,
    apply_roi_extraction,
    apply_zscore_normalization,
    analyze_ct_characteristics,
    recommend_adaptive_pipeline,
    run_preprocessing_pipeline,
    prepare_for_existing_models,
    to_display_uint8,
)

