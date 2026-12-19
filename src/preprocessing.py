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

from typing import Tuple, Dict, Any, Union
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
    target_size: Tuple[int, int] = (224, 224)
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

    # 2. Resize to standard model dimension (224 x 224)
    if (clahe_img.shape[1], clahe_img.shape[0]) != target_size:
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

def preprocess_e1_original(image: np.ndarray, target_size: Tuple[int, int] = (224, 224)) -> Tuple[np.ndarray, np.ndarray]:
    """E1: Original images (resized, unenhanced)."""
    img_uint8 = np.clip(image, 0, 255).astype(np.uint8)
    if (img_uint8.shape[1], img_uint8.shape[0]) != target_size:
        resized = cv2.resize(img_uint8, target_size, interpolation=cv2.INTER_AREA)
    else:
        resized = img_uint8
    norm_float = resized.astype(np.float32) / 255.0
    return resized, norm_float


def preprocess_e2_normalization_only(image: np.ndarray, target_size: Tuple[int, int] = (224, 224)) -> Tuple[np.ndarray, np.ndarray]:
    """E2: Normalization only (Min-Max [0, 1] linear stretching)."""
    img_f = image.astype(np.float32)
    i_min, i_max = float(np.min(img_f)), float(np.max(img_f))
    if i_max > i_min:
        norm_255 = ((img_f - i_min) / (i_max - i_min) * 255.0).astype(np.uint8)
    else:
        norm_255 = np.clip(img_f, 0, 255).astype(np.uint8)

    if (norm_255.shape[1], norm_255.shape[0]) != target_size:
        resized = cv2.resize(norm_255, target_size, interpolation=cv2.INTER_AREA)
    else:
        resized = norm_255
    norm_float = resized.astype(np.float32) / 255.0
    return resized, norm_float


def preprocess_e3_clahe(image: np.ndarray, clip_limit: float = 2.5, grid_size: Tuple[int, int] = (8, 8), target_size: Tuple[int, int] = (224, 224)) -> Tuple[np.ndarray, np.ndarray]:
    """E3: CLAHE directly applied without filtering or windowing."""
    _, norm_e2 = preprocess_e2_normalization_only(image, target_size=target_size)
    uint8_img = np.clip(norm_e2 * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
    enhanced = clahe.apply(uint8_img)
    norm_float = enhanced.astype(np.float32) / 255.0
    return enhanced, norm_float


def preprocess_e4_median_norm(image: np.ndarray, ksize: int = 3, target_size: Tuple[int, int] = (224, 224)) -> Tuple[np.ndarray, np.ndarray]:
    """E4: Median filtering + normalization."""
    raw_uint8 = np.clip(image, 0, 255).astype(np.uint8)
    denoised = cv2.medianBlur(raw_uint8, ksize)
    return preprocess_e2_normalization_only(denoised, target_size=target_size)


def preprocess_e5_gaussian_norm(image: np.ndarray, ksize: Tuple[int, int] = (5, 5), sigma: float = 1.0, target_size: Tuple[int, int] = (224, 224)) -> Tuple[np.ndarray, np.ndarray]:
    """E5: Gaussian filtering + normalization."""
    raw_uint8 = np.clip(image, 0, 255).astype(np.uint8)
    denoised = cv2.GaussianBlur(raw_uint8, ksize, sigmaX=sigma)
    return preprocess_e2_normalization_only(denoised, target_size=target_size)


def preprocess_e6_bilateral_norm(image: np.ndarray, d: int = 5, sigma_color: float = 50.0, sigma_space: float = 50.0, target_size: Tuple[int, int] = (224, 224)) -> Tuple[np.ndarray, np.ndarray]:
    """E6: Bilateral filtering + normalization."""
    raw_uint8 = np.clip(image, 0, 255).astype(np.uint8)
    denoised = cv2.bilateralFilter(raw_uint8, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    return preprocess_e2_normalization_only(denoised, target_size=target_size)


def preprocess_e7_proposed_adaptive(image: np.ndarray, is_hu: bool = False, target_size: Tuple[int, int] = (224, 224)) -> Tuple[np.ndarray, np.ndarray]:
    """E7: Proposed adaptive preprocessing (HU Windowing + Bilateral Denoising + CLAHE + Normalization)."""
    # 1. HU Windowing
    s1 = step1_hu_windowing(image, window_center=40.0, window_width=350.0, is_hu=is_hu)
    # 2. Bilateral Denoising
    s2 = step2_denoising(s1, method="bilateral", diameter=5, sigma_color=50.0, sigma_space=50.0)
    # 3. CLAHE & Normalization
    s3, norm_float = step3_clahe_and_normalize(s2, clip_limit=2.5, grid_size=(8, 8), target_size=target_size)
    return s3, norm_float


EXPERIMENTS_REGISTRY = {
    "E1": {
        "id": "E1",
        "name": "Original images",
        "category": "Baseline",
        "func": preprocess_e1_original,
        "description": "Raw CT slice without contrast stretching or artifact filtering."
    },
    "E2": {
        "id": "E2",
        "name": "Normalization only",
        "category": "Standard Scaling",
        "func": preprocess_e2_normalization_only,
        "description": "Linear Min-Max stretching to [0, 1] range without spatial filtering."
    },
    "E3": {
        "id": "E3",
        "name": "CLAHE",
        "category": "Histogram Equalization",
        "func": preprocess_e3_clahe,
        "description": "Contrast-Limited Adaptive Histogram Equalization applied directly."
    },
    "E4": {
        "id": "E4",
        "name": "Median filtering + normalization",
        "category": "Non-linear Denoising",
        "func": preprocess_e4_median_norm,
        "description": "3x3 Median filter suppressing impulse noise + min-max normalization."
    },
    "E5": {
        "id": "E5",
        "name": "Gaussian filtering + normalization",
        "category": "Linear Smoothing",
        "func": preprocess_e5_gaussian_norm,
        "description": "5x5 Gaussian blur (sigma=1.0) smoothing sensor mottle + normalization."
    },
    "E6": {
        "id": "E6",
        "name": "Bilateral filtering + normalization",
        "category": "Edge-Preserving Denoising",
        "func": preprocess_e6_bilateral_norm,
        "description": "Bilateral filter smoothing soft-tissue while preserving borders + normalization."
    },
    "E7": {
        "id": "E7",
        "name": "Proposed adaptive preprocessing",
        "category": "Proposed Adaptive Pipeline",
        "func": preprocess_e7_proposed_adaptive,
        "description": "Combined Adaptive HU Windowing + Bilateral Denoising + CLAHE + Normalization."
    }
}

# Re-export the 7 advanced & adaptive preprocessing techniques for unified pipeline access
from src.adaptive_preprocessing import (  # noqa: E402, F401
    HU_WINDOW_PRESETS,
    TECHNIQUE_INFO,
    apply_hu_windowing,
    apply_nlm_filtering,
    apply_bilateral_filtering,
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

