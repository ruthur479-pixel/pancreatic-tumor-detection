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
    return_intermediates: bool = False
) -> Union[np.ndarray, Dict[str, Any]]:
    """
    Executes the complete 3-step preprocessing pipeline.

    Args:
        image: Input raw 2D CT slice.
        is_hu: Whether raw image is in Hounsfield Units.
        target_size: Dimensions (width, height) for final output.
        return_intermediates: If True, returns dict with each step for visualization.

    Returns:
        If return_intermediates is False:
            np.ndarray: Final normalized float32 array (224, 224).
        If return_intermediates is True:
            dict containing:
                'raw': Original image
                'step1_windowed': Output after Step 1 (HU windowing)
                'step2_denoised': Output after Step 2 (Edge-preserving denoising)
                'step3_clahe': Output after Step 3 (CLAHE visual uint8)
                'final_normalized': Output ready for models (float32 [0, 1])
    """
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
