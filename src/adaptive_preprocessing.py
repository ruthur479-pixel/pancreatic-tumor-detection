"""
Module: adaptive_preprocessing.py
Description: Advanced & Adaptive CT Image Preprocessing Framework for Pancreatic CT Analysis.

Implements 7 medically grounded preprocessing techniques supporting both 2D slices and 3D volumes:
  1. Hounsfield Unit (HU) Windowing (preserves original CT intensity metadata & range)
  2. Non-Local Means (NLM) Filtering (OpenCV / scikit-image patch denoising)
  3. Bilateral Filtering (OpenCV 2D / SimpleITK 3D edge-preserving filtering)
  4. Wavelet-Based Denoising (PyWavelets 2D/3D soft BayesShrink/VisuShrink thresholding)
  5. 3D Isotropic Resampling (SimpleITK / MONAI physical voxel spacing standardization)
  6. Region of Interest (ROI) Extraction (Mask-guided, Foreground Body-Crop, or Manual Box;
     never assumes tumour coordinates without annotation/segmentation)
  7. Z-Score Normalization (MONAI / NumPy foreground-aware intensity standardization)

Also provides:
  - analyze_ct_characteristics(): Quantitative inspection of CT noise, SNR, contrast,
    entropy, edge density, background ratio, and voxel anisotropy.
  - recommend_adaptive_pipeline(): Intelligent selection of suitable preprocessing
    techniques based on CT image characteristics (avoiding blind over-filtering).
  - run_preprocessing_pipeline(): Executes any user-selected or adaptive sequence of techniques,
    recording before-and-after visual snapshots and IQA metrics for every step without
    mutating or overwriting original CT data.
  - prepare_for_existing_models(): Adapter preserving compatibility with the existing
    trained 2D SVM and 2D CNN models (224x224 [0, 1] float32).
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import cv2
from scipy import ndimage

from src.ct_io import validate_ct_array
from src.image_quality import evaluate_image_quality, compute_snr, compute_contrast, compute_entropy

try:
    import pywt
    PYWT_AVAILABLE = True
except (ImportError, OSError):
    PYWT_AVAILABLE = False

try:
    import SimpleITK as sitk
    SITK_AVAILABLE = True
except (ImportError, OSError):
    SITK_AVAILABLE = False

try:
    from skimage.restoration import denoise_nl_means, estimate_sigma
    SKIMAGE_REST_AVAILABLE = True
except (ImportError, OSError):
    SKIMAGE_REST_AVAILABLE = False

# MONAI is lazy-loaded inside apply_3d_isotropic_resampling when use_monai=True
# to avoid ~20s startup delay on module import.
MONAI_AVAILABLE = True


# Clinical HU window presets for pancreatic CT imaging
HU_WINDOW_PRESETS: Dict[str, Tuple[float, float]] = {
    "Pancreas Parenchyma (WL=40, WW=350)": (40.0, 350.0),
    "Portal Venous Soft Tissue (WL=50, WW=400)": (50.0, 400.0),
    "Narrow Pancreatic Detail (WL=45, WW=250)": (45.0, 250.0),
    "Abdominal General (WL=60, WW=360)": (60.0, 360.0),
}


TECHNIQUE_INFO: Dict[str, Dict[str, str]] = {
    "hu_windowing": {
        "id": "hu_windowing",
        "label": "1. Hounsfield Unit (HU) Windowing",
        "short": "HU Windowing",
        "purpose": "Isolates pancreatic soft-tissue contrast while preserving original HU range metadata.",
    },
    "nlm_filtering": {
        "id": "nlm_filtering",
        "label": "2. Non-Local Means (NLM) Filtering",
        "short": "NLM Filtering",
        "purpose": "Reduces CT quantum mottle using non-local patch similarity while keeping lesion borders crisp.",
    },
    "bilateral_filtering": {
        "id": "bilateral_filtering",
        "label": "3. Bilateral Filtering",
        "short": "Bilateral Filtering",
        "purpose": "Smooths homogeneous parenchyma while strictly preserving organ and vascular edges.",
    },
    "wavelet_denoising": {
        "id": "wavelet_denoising",
        "label": "4. Wavelet-Based Denoising",
        "short": "Wavelet Denoising",
        "purpose": "Multi-resolution wavelet shrinkage suppressing high-frequency noise without ringing artifacts.",
    },
    "isotropic_resampling": {
        "id": "isotropic_resampling",
        "label": "5. 3D Isotropic Resampling",
        "short": "Isotropic Resampling",
        "purpose": "Standardizes voxel spacing (e.g. 1.0x1.0x1.0 mm) across CT volumes for 3D AI processing.",
    },
    "roi_extraction": {
        "id": "roi_extraction",
        "label": "6. Region of Interest (ROI) Extraction",
        "short": "ROI Extraction",
        "purpose": "Focuses on the pancreas/abdominal region (mask-guided, foreground crop, or manual box) without assuming tumour location.",
    },
    "zscore_normalization": {
        "id": "zscore_normalization",
        "label": "7. Z-Score Normalization",
        "short": "Z-Score Normalization",
        "purpose": "Standardizes tissue intensity distribution (zero mean, unit variance) before AI inference.",
    },
}


# =========================================================================
# HELPER UTILITIES (NON-DESTRUCTIVE INTENSITY & DISPLAY SCALING)
# =========================================================================

def to_display_uint8(arr: np.ndarray, robust_zscore: bool = False) -> np.ndarray:
    """
    Converts a 2D slice (any float/HU/Z-score range) to uint8 [0, 255] purely for display.
    Never modifies the input array.
    """
    arr_f = np.asarray(arr, dtype=np.float32)
    if arr_f.ndim == 3:
        arr_f = arr_f[arr_f.shape[0] // 2]
    if not np.all(np.isfinite(arr_f)):
        arr_f = np.nan_to_num(arr_f, nan=0.0, posinf=0.0, neginf=0.0)

    if robust_zscore or (np.min(arr_f) < -0.5 and np.max(arr_f) <= 15.0 and np.std(arr_f) <= 3.0):
        # Likely Z-score normalized: display within [-3.0, +3.0] SDs
        lo, hi = -3.0, 3.0
        clipped = np.clip(arr_f, lo, hi)
        return np.clip(((clipped - lo) / (hi - lo)) * 255.0, 0, 255).astype(np.uint8)

    vmin, vmax = float(np.min(arr_f)), float(np.max(arr_f))
    if vmax - vmin < 1e-6:
        return np.zeros(arr_f.shape, dtype=np.uint8)
    scaled = (arr_f - vmin) / (vmax - vmin) * 255.0
    return np.clip(scaled, 0, 255).astype(np.uint8)


def _scale_to_unit_and_remember(arr: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Safely maps an array copy to [0, 1] float32 while returning original (vmin, vmax)."""
    arr_f = np.array(arr, dtype=np.float32, copy=True)
    vmin = float(np.min(arr_f))
    vmax = float(np.max(arr_f))
    if vmax - vmin < 1e-6:
        return np.zeros_like(arr_f, dtype=np.float32), vmin, vmax
    return (arr_f - vmin) / (vmax - vmin), vmin, vmax


def _restore_intensity_range(arr_unit: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Restores a [0, 1] array back to its original [vmin, vmax] intensity range."""
    if vmax - vmin < 1e-6:
        return np.full_like(arr_unit, vmin, dtype=np.float32)
    return (arr_unit * (vmax - vmin) + vmin).astype(np.float32)


def _get_middle_slice(arr: np.ndarray, slice_idx: Optional[int] = None) -> np.ndarray:
    """Returns a copy of a 2D slice from either a 2D or 3D array."""
    if arr.ndim == 2:
        return np.array(arr, copy=True)
    idx = arr.shape[0] // 2 if slice_idx is None else int(np.clip(slice_idx, 0, arr.shape[0] - 1))
    return np.array(arr[idx, :, :], copy=True)


# =========================================================================
# 1. HOUNSFIELD UNIT (HU) WINDOWING
# =========================================================================

def apply_hu_windowing(
    image: np.ndarray,
    window_center: float = 40.0,
    window_width: float = 350.0,
    is_hu: Optional[bool] = None,
    preserve_hu_scale: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Technique 1: Hounsfield Unit (HU) Windowing for Pancreatic Soft-Tissue Analysis.

    - When `is_hu` is True (or inferred from raw HU values < -150), clips intensities to
      [WL - WW/2, WL + WW/2] (e.g., [-135, +215] HU for WL=40, WW=350).
      If `preserve_hu_scale=True`, retains the clipped HU values in float32 (preserving
      original CT intensity information within the soft-tissue window); otherwise scales to [0, 1].
    - When `is_hu` is False (8-bit/16-bit non-calibrated images), performs soft-tissue
      window mapping without destroying tissue ordering.
    - Supports both 2D slices and 3D volumes. Never mutates input.
    """
    arr = validate_ct_array(image)
    if window_width <= 0:
        raise ValueError(f"Window width must be positive, got {window_width}.")

    if is_hu is None:
        is_hu = (float(np.min(arr)) <= -150.0) and (float(np.max(arr)) >= 150.0)

    orig_min, orig_max = float(np.min(arr)), float(np.max(arr))

    if is_hu:
        min_hu = float(window_center - (window_width / 2.0))
        max_hu = float(window_center + (window_width / 2.0))
        windowed_hu = np.clip(arr, min_hu, max_hu).astype(np.float32)
        out_arr = windowed_hu if preserve_hu_scale else ((windowed_hu - min_hu) / (max_hu - min_hu)).astype(np.float32)
        mode_used = "Calibrated HU Windowing"
    else:
        # Map pancreatic window parameters cleanly onto non-HU dynamic range
        # Default WL=40, WW=350 maps comfortably to soft-tissue 2%-98% range
        center_shift = (window_center - 40.0) / 350.0
        width_ratio = np.clip(window_width / 350.0, 0.3, 2.0)

        p_low_base, p_high_base = np.percentile(arr, (2.0, 98.0))
        span = max(float(p_high_base - p_low_base), 1e-5)
        mid = float(p_low_base + p_high_base) * 0.5 + center_shift * span
        half_span = (span * 0.5) * width_ratio

        w_low = max(orig_min, mid - half_span)
        w_high = min(orig_max, mid + half_span)
        if w_high <= w_low:
            w_low, w_high = orig_min, orig_max

        clipped = np.clip(arr, w_low, w_high).astype(np.float32)
        if preserve_hu_scale:
            out_arr = clipped
        else:
            out_arr = ((clipped - w_low) / max(w_high - w_low, 1e-6)).astype(np.float32)
        min_hu, max_hu = float(w_low), float(w_high)
        mode_used = "Adaptive Soft-Tissue Windowing (Non-HU)"

    info = {
        "technique": "hu_windowing",
        "mode": mode_used,
        "is_hu": bool(is_hu),
        "window_center": float(window_center),
        "window_width": float(window_width),
        "window_min": float(min_hu),
        "window_max": float(max_hu),
        "original_intensity_range": (orig_min, orig_max),
        "preserve_hu_scale": bool(preserve_hu_scale),
    }
    return out_arr, info


# =========================================================================
# 2. NON-LOCAL MEANS (NLM) FILTERING
# =========================================================================

def apply_nlm_filtering(
    image: np.ndarray,
    h: Optional[float] = None,
    patch_size: int = 5,
    patch_distance: int = 6,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Technique 2: Non-Local Means (NLM) Filtering.
    Removes CT quantum noise using self-similar patches across 2D slices or 3D volumes
    while preserving anatomical structures and tumour boundaries.
    """
    arr = validate_ct_array(image)
    if patch_size < 3 or patch_size % 2 == 0:
        raise ValueError(f"patch_size must be an odd integer >= 3, got {patch_size}.")
    if patch_distance < 1:
        raise ValueError(f"patch_distance must be >= 1, got {patch_distance}.")

    unit_arr, vmin, vmax = _scale_to_unit_and_remember(arr)

    # Estimate noise sigma robustly if h is not provided
    if SKIMAGE_REST_AVAILABLE:
        try:
            sigma_est = float(estimate_sigma(unit_arr, channel_axis=None))
        except Exception:
            sigma_est = 0.02
    else:
        sigma_est = 0.02

    # Clamp automatic h carefully so we don't smear subtle hypoattenuating lesions
    if h is None or h <= 0:
        h_val = float(np.clip(0.85 * sigma_est, 0.012, 0.06))
    else:
        # Support both [0, 1] h (e.g. 0.03) and uint8-scale h (e.g. 7.0)
        h_val = float(h / 255.0) if h > 1.0 else float(h)
        h_val = float(np.clip(h_val, 0.005, 0.15))

    if arr.ndim == 2:
        if SKIMAGE_REST_AVAILABLE:
            denoised_unit = denoise_nl_means(
                unit_arr,
                h=h_val,
                sigma=sigma_est,
                fast_mode=True,
                patch_size=patch_size,
                patch_distance=patch_distance,
                channel_axis=None,
            ).astype(np.float32)
            backend = "scikit-image 2D NLM (float32)"
        else:
            u8 = np.clip(unit_arr * 255.0, 0, 255).astype(np.uint8)
            den_u8 = cv2.fastNlMeansDenoising(
                u8, None, h=h_val * 255.0,
                templateWindowSize=patch_size,
                searchWindowSize=patch_distance * 2 + 1,
            )
            denoised_unit = den_u8.astype(np.float32) / 255.0
            backend = "OpenCV 2D fastNlMeansDenoising"
    else:
        # 3D Volume NLM
        if SKIMAGE_REST_AVAILABLE:
            denoised_unit = denoise_nl_means(
                unit_arr,
                h=h_val,
                sigma=sigma_est,
                fast_mode=True,
                patch_size=min(patch_size, 3),
                patch_distance=min(patch_distance, 4),
                channel_axis=None,
            ).astype(np.float32)
            backend = "scikit-image 3D NLM (float32)"
        else:
            denoised_unit = np.empty_like(unit_arr, dtype=np.float32)
            for z in range(unit_arr.shape[0]):
                u8 = np.clip(unit_arr[z] * 255.0, 0, 255).astype(np.uint8)
                den_u8 = cv2.fastNlMeansDenoising(u8, None, h=h_val * 255.0, templateWindowSize=patch_size, searchWindowSize=11)
                denoised_unit[z] = den_u8.astype(np.float32) / 255.0
            backend = "OpenCV Slice-wise 3D NLM"

    out_arr = _restore_intensity_range(np.clip(denoised_unit, 0.0, 1.0), vmin, vmax)
    info = {
        "technique": "nlm_filtering",
        "backend": backend,
        "estimated_sigma": float(sigma_est),
        "h_used_unit": float(h_val),
        "patch_size": int(patch_size),
        "patch_distance": int(patch_distance),
    }
    return out_arr, info


# =========================================================================
# 3. BILATERAL FILTERING
# =========================================================================

def apply_bilateral_filtering(
    image: np.ndarray,
    diameter: int = 5,
    sigma_color: float = 0.12,
    sigma_space: float = 2.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Technique 3: Edge-Preserving Bilateral Filtering.
    Smooths homogeneous soft-tissue regions while maintaining sharp pancreatic and lesion borders.
    Supports 2D (OpenCV float32) and 3D (SimpleITK Bilateral or slice-wise fallback).
    """
    arr = validate_ct_array(image)
    if diameter < 3:
        raise ValueError(f"Bilateral filter diameter must be >= 3, got {diameter}.")
    if sigma_color <= 0 or sigma_space <= 0:
        raise ValueError("sigma_color and sigma_space must be positive.")

    unit_arr, vmin, vmax = _scale_to_unit_and_remember(arr)
    # Normalize sigma_color if passed in 0-255 scale (e.g., 50.0)
    sc_unit = float(sigma_color / 255.0) if sigma_color > 1.0 else float(sigma_color)
    sc_unit = float(np.clip(sc_unit, 0.01, 0.5))

    if arr.ndim == 2:
        denoised_unit = cv2.bilateralFilter(
            unit_arr.astype(np.float32),
            d=int(diameter),
            sigmaColor=sc_unit,
            sigmaSpace=float(sigma_space),
        ).astype(np.float32)
        backend = "OpenCV 2D Bilateral (float32)"
    else:
        if SITK_AVAILABLE and arr.size <= 512 * 512 * 160:
            sitk_img = sitk.GetImageFromArray(unit_arr.astype(np.float32))
            sitk_filt = sitk.Bilateral(
                sitk_img,
                domainSigma=float(sigma_space),
                rangeSigma=sc_unit,
            )
            denoised_unit = sitk.GetArrayFromImage(sitk_filt).astype(np.float32)
            backend = "SimpleITK 3D Bilateral"
        else:
            denoised_unit = np.empty_like(unit_arr, dtype=np.float32)
            for z in range(unit_arr.shape[0]):
                denoised_unit[z] = cv2.bilateralFilter(
                    unit_arr[z].astype(np.float32),
                    d=int(diameter),
                    sigmaColor=sc_unit,
                    sigmaSpace=float(sigma_space),
                )
            backend = "OpenCV Axial-Slice 3D Bilateral"

    out_arr = _restore_intensity_range(np.clip(denoised_unit, 0.0, 1.0), vmin, vmax)
    info = {
        "technique": "bilateral_filtering",
        "backend": backend,
        "diameter": int(diameter),
        "sigma_color_unit": float(sc_unit),
        "sigma_space": float(sigma_space),
    }
    return out_arr, info


def apply_anisotropic_diffusion(
    image: np.ndarray,
    n_iter: int = 10,
    kappa: float = 0.08,
    gamma: float = 0.10,
    option: int = 2,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Perona-Malik Edge-Preserving Anisotropic Diffusion Filtering (2D & 3D).

    Uses 4-neighbor (2D) or 6-neighbor (3D) explicit finite differences on [0, 1] scaled
    intensities with strict CFL stability clamping (`gamma <= 0.25` in 2D, `<= 0.125` in 3D)
    to prevent numerical blow-up or oscillation while preserving organ/tumour boundaries.
    """
    arr = validate_ct_array(image)
    if n_iter < 1 or n_iter > 100:
        raise ValueError(f"n_iter must be in [1, 100], got {n_iter}.")
    if kappa <= 0:
        raise ValueError(f"kappa must be positive, got {kappa}.")
    if option not in (1, 2):
        raise ValueError(f"Perona-Malik conduction option must be 1 or 2, got {option}.")

    unit_arr, vmin, vmax = _scale_to_unit_and_remember(arr)
    # Normalize kappa if user passed [0, 255]-scale gradient threshold (e.g. 15.0 or 20.0)
    kappa_unit = float(kappa / 255.0) if kappa > 1.0 else float(kappa)
    kappa_unit = float(np.clip(kappa_unit, 0.01, 0.50))

    max_stable_gamma = 0.125 if arr.ndim == 3 else 0.20
    safe_gamma = float(np.clip(gamma, 0.005, max_stable_gamma))

    img = unit_arr.astype(np.float64, copy=True)

    def _conductance(grad: np.ndarray) -> np.ndarray:
        ratio_sq = (grad / kappa_unit) ** 2
        if option == 1:
            return np.exp(-np.clip(ratio_sq, 0.0, 50.0))
        return 1.0 / (1.0 + ratio_sq)

    for _ in range(int(n_iter)):
        if img.ndim == 2:
            padded = np.pad(img, 1, mode="edge")
            d_n = padded[:-2, 1:-1] - img
            d_s = padded[2:, 1:-1] - img
            d_w = padded[1:-1, :-2] - img
            d_e = padded[1:-1, 2:] - img

            update = (
                _conductance(d_n) * d_n
                + _conductance(d_s) * d_s
                + _conductance(d_w) * d_w
                + _conductance(d_e) * d_e
            )
            img = np.clip(img + safe_gamma * update, 0.0, 1.0)
        else:
            padded = np.pad(img, 1, mode="edge")
            d_up = padded[:-2, 1:-1, 1:-1] - img
            d_dn = padded[2:, 1:-1, 1:-1] - img
            d_n = padded[1:-1, :-2, 1:-1] - img
            d_s = padded[1:-1, 2:, 1:-1] - img
            d_w = padded[1:-1, 1:-1, :-2] - img
            d_e = padded[1:-1, 1:-1, 2:] - img

            update = (
                _conductance(d_up) * d_up
                + _conductance(d_dn) * d_dn
                + _conductance(d_n) * d_n
                + _conductance(d_s) * d_s
                + _conductance(d_w) * d_w
                + _conductance(d_e) * d_e
            )
            img = np.clip(img + safe_gamma * update, 0.0, 1.0)

    out_arr = _restore_intensity_range(img.astype(np.float32), vmin, vmax)
    info = {
        "technique": "anisotropic_diffusion",
        "backend": f"Perona-Malik {arr.ndim}D Stable PDE",
        "n_iter": int(n_iter),
        "kappa_unit": float(kappa_unit),
        "gamma_used": float(safe_gamma),
        "option": int(option),
    }
    return out_arr, info


# =========================================================================
# 4. WAVELET-BASED DENOISING
# =========================================================================

# Standard orthonormal wavelet decomposition low-pass filter coefficients
_WAVELET_LO_D: Dict[str, np.ndarray] = {
    "haar": np.array([0.7071067811865476, 0.7071067811865476], dtype=np.float64),
    "db2": np.array([-0.12940952255092145, 0.22414386804185735, 0.836516303737469, 0.48296291314469025], dtype=np.float64),
    "coif1": np.array([-0.015655728135791993, -0.07273261951252645, 0.3848648468648578, 0.8525720202116003, 0.3378976624574818, -0.07273261951252645], dtype=np.float64),
    "sym4": np.array([-0.07576571478927333, -0.02963552764599851, 0.49761866763201545, 0.8037387518059161, 0.29785779560527736, -0.09921954357684722, -0.012603967262037833, 0.0322231006040427], dtype=np.float64),
}


def _dwt1d_axis(x: np.ndarray, h_lo: np.ndarray, axis: int) -> Tuple[np.ndarray, np.ndarray, int]:
    """Exact orthonormal 1D periodic DWT along `axis`."""
    orig_len = x.shape[axis]
    if orig_len % 2 != 0:
        pad_width = [(0, 0)] * x.ndim
        pad_width[axis] = (0, 1)
        x = np.pad(x, pad_width, mode="edge")
    flt = h_lo if x.shape[axis] >= len(h_lo) else _WAVELET_LO_D["haar"]
    L = len(flt)
    h_hi = np.array([((-1) ** k) * flt[L - 1 - k] for k in range(L)], dtype=np.float64)

    lo_full = np.zeros_like(x, dtype=np.float64)
    hi_full = np.zeros_like(x, dtype=np.float64)
    for k in range(L):
        shifted = np.roll(x, -k, axis=axis)
        lo_full += flt[k] * shifted
        hi_full += h_hi[k] * shifted

    sl_even = [slice(None)] * x.ndim
    sl_even[axis] = slice(0, None, 2)
    return lo_full[tuple(sl_even)], hi_full[tuple(sl_even)], orig_len


def _idwt1d_axis(lo: np.ndarray, hi: np.ndarray, h_lo: np.ndarray, axis: int, orig_len: int) -> np.ndarray:
    """Exact orthonormal 1D periodic inverse DWT along `axis`."""
    up_shape = list(lo.shape)
    up_shape[axis] *= 2
    flt = h_lo if up_shape[axis] >= len(h_lo) else _WAVELET_LO_D["haar"]
    L = len(flt)
    h_hi = np.array([((-1) ** k) * flt[L - 1 - k] for k in range(L)], dtype=np.float64)

    lo_up = np.zeros(up_shape, dtype=np.float64)
    hi_up = np.zeros(up_shape, dtype=np.float64)
    sl_even = [slice(None)] * lo.ndim
    sl_even[axis] = slice(0, None, 2)
    lo_up[tuple(sl_even)] = lo
    hi_up[tuple(sl_even)] = hi

    rec = np.zeros(up_shape, dtype=np.float64)
    for k in range(L):
        rec += flt[k] * np.roll(lo_up, k, axis=axis) + h_hi[k] * np.roll(hi_up, k, axis=axis)

    sl_crop = [slice(None)] * lo.ndim
    sl_crop[axis] = slice(0, orig_len)
    return rec[tuple(sl_crop)]


def _soft_or_hard_threshold(arr: np.ndarray, thresh: float, mode: str) -> np.ndarray:
    if mode == "hard":
        return np.where(np.abs(arr) >= thresh, arr, 0.0)
    return np.sign(arr) * np.maximum(np.abs(arr) - thresh, 0.0)


def _numpy_wavelet_denoise_nd(
    unit_arr: np.ndarray,
    wavelet: str = "db2",
    level: int = 2,
    mode: str = "soft",
    threshold_scale: float = 0.85,
) -> Tuple[np.ndarray, float, float, int]:
    """
    Pure-NumPy separable orthonormal 2D/3D DWT denoising with MAD noise estimation.
    Used when PyWavelets binary extension is unavailable or blocked by OS policy.
    """
    if wavelet not in _WAVELET_LO_D:
        raise ValueError(f"Unsupported wavelet '{wavelet}'. Choose from {list(_WAVELET_LO_D.keys())}.")

    h_lo = _WAVELET_LO_D[wavelet]
    max_lvl = max(1, int(np.floor(np.log2(max(min(unit_arr.shape), 2)))))
    safe_level = max(1, min(int(level), max_lvl))

    def _decomp_step(arr_in: np.ndarray):
        orig_shapes = []
        subbands: Dict[Tuple[int, ...], np.ndarray] = {(): arr_in.astype(np.float64)}
        for ax in range(arr_in.ndim):
            next_sub: Dict[Tuple[int, ...], np.ndarray] = {}
            ax_orig = None
            for key, sub in subbands.items():
                lo, hi, ax_orig = _dwt1d_axis(sub, h_lo, axis=ax)
                next_sub[key + (0,)] = lo
                next_sub[key + (1,)] = hi
            orig_shapes.append(ax_orig)
            subbands = next_sub
        approx_key = (0,) * arr_in.ndim
        approx = subbands.pop(approx_key)
        return approx, subbands, orig_shapes

    def _recomp_step(approx: np.ndarray, details: Dict[Tuple[int, ...], np.ndarray], orig_shapes: List[int]) -> np.ndarray:
        ndim = approx.ndim
        subbands = dict(details)
        subbands[(0,) * ndim] = approx
        for ax in reversed(range(ndim)):
            next_sub: Dict[Tuple[int, ...], np.ndarray] = {}
            # Group keys differing only in position `ax`
            prefix_keys = sorted({k[:ax] for k in subbands.keys()})
            for pk in prefix_keys:
                lo = subbands[pk + (0,)]
                hi = subbands[pk + (1,)]
                next_sub[pk] = _idwt1d_axis(lo, hi, h_lo, axis=ax, orig_len=orig_shapes[ax])
            subbands = next_sub
        return subbands[()]

    pyramid = []
    cur = unit_arr.astype(np.float64)
    for _ in range(safe_level):
        approx, details, orig_shapes = _decomp_step(cur)
        pyramid.append((details, orig_shapes))
        cur = approx

    # Estimate sigma from finest diagonal detail band (all-high key (1, 1) or (1, 1, 1))
    finest_details = pyramid[0][0]
    diag_key = (1,) * unit_arr.ndim
    finest_band = finest_details[diag_key]
    sigma = float(np.median(np.abs(finest_band)) / 0.6745) if finest_band.size > 0 else 0.01
    thresh = float(threshold_scale * sigma * np.sqrt(2.0 * np.log(max(unit_arr.size, 2))))
    thresh = float(np.clip(thresh, 0.0, 0.20))

    # Reconstruct coarse-to-fine with thresholded detail bands
    rec = cur
    for details, orig_shapes in reversed(pyramid):
        thresh_details = {k: _soft_or_hard_threshold(v, thresh, mode) for k, v in details.items()}
        rec = _recomp_step(rec, thresh_details, orig_shapes)

    return rec.astype(np.float32), sigma, thresh, safe_level


def apply_wavelet_denoising(
    image: np.ndarray,
    wavelet: str = "db2",
    level: int = 2,
    mode: str = "soft",
    threshold_scale: float = 0.85,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Technique 4: Wavelet-Based Denoising using PyWavelets (or pure-NumPy DWT fallback).
    Uses Donoho-Johnstone MAD noise estimation on finest detail coefficients and soft
    thresholding ONLY on detail subbands, avoiding artificial ringing or loss of structure.
    """
    arr = validate_ct_array(image)
    if mode not in ("soft", "hard"):
        raise ValueError(f"Wavelet thresholding mode must be 'soft' or 'hard', got '{mode}'.")
    if level < 1:
        raise ValueError(f"Wavelet decomposition level must be >= 1, got {level}.")

    unit_arr, vmin, vmax = _scale_to_unit_and_remember(arr)

    if PYWT_AVAILABLE:
        if wavelet not in pywt.wavelist(kind="discrete"):
            raise ValueError(f"Unsupported wavelet '{wavelet}'. Choose e.g. 'db2', 'sym4', 'coif1', 'haar'.")

        max_lvl = pywt.dwt_max_level(min(unit_arr.shape), pywt.Wavelet(wavelet).dec_len)
        safe_level = max(1, min(int(level), max_lvl))

        if unit_arr.ndim == 2:
            coeffs = pywt.wavedec2(unit_arr, wavelet=wavelet, level=safe_level, mode="symmetric")
            detail_finest = coeffs[-1][-1]
            sigma = float(np.median(np.abs(detail_finest)) / 0.6745) if detail_finest.size > 0 else 0.01
            thresh = float(threshold_scale * sigma * np.sqrt(2.0 * np.log(max(unit_arr.size, 2))))
            thresh = float(np.clip(thresh, 0.0, 0.20))

            new_coeffs = [coeffs[0]]
            for detail_tuple in coeffs[1:]:
                if thresh > 1e-8:
                    new_coeffs.append(tuple(_soft_or_hard_threshold(d, thresh, mode) for d in detail_tuple))
                else:
                    new_coeffs.append(detail_tuple)

            rec = pywt.waverec2(new_coeffs, wavelet=wavelet, mode="symmetric")
            denoised_unit = rec[: unit_arr.shape[0], : unit_arr.shape[1]].astype(np.float32)
            backend = "PyWavelets 2D DWT"
        else:
            coeffs = pywt.wavedecn(unit_arr, wavelet=wavelet, level=safe_level, mode="symmetric")
            finest_dict = coeffs[-1]
            finest_key = sorted(finest_dict.keys())[-1]
            detail_finest = finest_dict[finest_key]
            sigma = float(np.median(np.abs(detail_finest)) / 0.6745) if detail_finest.size > 0 else 0.01
            thresh = float(threshold_scale * sigma * np.sqrt(2.0 * np.log(max(unit_arr.size, 2))))
            thresh = float(np.clip(thresh, 0.0, 0.20))

            new_coeffs = [coeffs[0]]
            for detail_dict in coeffs[1:]:
                if thresh > 1e-8:
                    new_coeffs.append({k: _soft_or_hard_threshold(v, thresh, mode) for k, v in detail_dict.items()})
                else:
                    new_coeffs.append(detail_dict)

            rec = pywt.waverecn(new_coeffs, wavelet=wavelet, mode="symmetric")
            denoised_unit = rec[: unit_arr.shape[0], : unit_arr.shape[1], : unit_arr.shape[2]].astype(np.float32)
            backend = "PyWavelets 3D DWT"
    else:
        denoised_unit, sigma, thresh, safe_level = _numpy_wavelet_denoise_nd(
            unit_arr, wavelet=wavelet, level=level, mode=mode, threshold_scale=threshold_scale
        )
        backend = f"NumPy Separable {'3D' if unit_arr.ndim == 3 else '2D'} DWT"

    out_arr = _restore_intensity_range(np.clip(denoised_unit, 0.0, 1.0), vmin, vmax)
    info = {
        "technique": "wavelet_denoising",
        "backend": backend,
        "wavelet": wavelet,
        "level": int(safe_level),
        "mode": mode,
        "estimated_noise_sigma": float(sigma),
        "threshold_applied": float(thresh),
    }
    return out_arr, info


# =========================================================================
# 5. 3D ISOTROPIC RESAMPLING
# =========================================================================

def apply_3d_isotropic_resampling(
    image: np.ndarray,
    spacing: Optional[Tuple[float, ...]] = None,
    target_spacing: Union[float, Tuple[float, ...]] = (1.0, 1.0, 1.0),
    interpolator: str = "linear",
    use_monai: bool = False,
) -> Tuple[np.ndarray, Optional[Tuple[float, ...]], Dict[str, Any]]:
    """
    Technique 5: 3D Isotropic Resampling.
    Standardizes voxel spacing across 3D CT volumes (e.g. 1.0 x 1.0 x 1.0 mm) using
    SimpleITK or MONAI while preserving physical spatial information.
    Also handles 2D slices if physical PixelSpacing metadata is available.
    """
    arr = validate_ct_array(image)

    if isinstance(target_spacing, (int, float)):
        t_sp = (float(target_spacing),) * arr.ndim
    else:
        t_sp = tuple(float(s) for s in target_spacing)

    if any(s <= 0 for s in t_sp):
        raise ValueError(f"Target spacing must be strictly positive, got {t_sp}.")

    if arr.ndim == 2:
        if spacing is None or len(spacing) < 2:
            return np.array(arr, copy=True), None, {
                "technique": "isotropic_resampling",
                "applied": False,
                "reason": "2D image lacks physical PixelSpacing metadata; pixel grid preserved without distortion.",
                "original_shape": arr.shape,
                "resampled_shape": arr.shape,
            }
        sp2d = (float(spacing[0]), float(spacing[1]))
        t2d = (t_sp[-2], t_sp[-1])
        new_h = max(8, int(round(arr.shape[0] * (sp2d[0] / t2d[0]))))
        new_w = max(8, int(round(arr.shape[1] * (sp2d[1] / t2d[1]))))
        interp_flag = cv2.INTER_CUBIC if interpolator == "bspline" else cv2.INTER_LINEAR
        res_2d = cv2.resize(arr, (new_w, new_h), interpolation=interp_flag).astype(np.float32)
        return res_2d, t2d, {
            "technique": "isotropic_resampling",
            "applied": True,
            "backend": "OpenCV 2D Physical Spacing Resample",
            "original_spacing_mm": sp2d,
            "target_spacing_mm": t2d,
            "original_shape": arr.shape,
            "resampled_shape": res_2d.shape,
        }

    # 3D CT Volume Resampling
    if spacing is None or len(spacing) != 3:
        # Default assumption if uncalibrated 3D numpy volume
        orig_sp = (1.0, 1.0, 1.0)
        spacing_assumed = True
    else:
        orig_sp = (float(spacing[0]), float(spacing[1]), float(spacing[2]))
        spacing_assumed = False

    if len(t_sp) != 3:
        t_sp = (t_sp[0], t_sp[0], t_sp[0])

    if use_monai:
        try:
            from monai.transforms import Spacing as MonaiSpacing
            sp_transform = MonaiSpacing(
                pixdim=(t_sp[0], t_sp[1], t_sp[2]),
                mode="bilinear" if interpolator == "linear" else "nearest",
            )
            tensor_in = arr[np.newaxis, ...]
            res_tensor = sp_transform(tensor_in)
            res_3d = np.asarray(res_tensor[0], dtype=np.float32)
            backend = "MONAI Spacing"
        except Exception:
            use_monai = False

    if not use_monai:
        if SITK_AVAILABLE:
            sitk_img = sitk.GetImageFromArray(arr.astype(np.float32))
            # SimpleITK expects (sx, sy, sz) while numpy is (sz, sy, sx)
            sitk_img.SetSpacing((orig_sp[2], orig_sp[1], orig_sp[0]))
            orig_size = sitk_img.GetSize()  # (X, Y, Z)
            new_size = [
                max(8, int(round(orig_size[0] * (orig_sp[2] / t_sp[2])))),
                max(8, int(round(orig_size[1] * (orig_sp[1] / t_sp[1])))),
                max(8, int(round(orig_size[2] * (orig_sp[0] / t_sp[0])))),
            ]
            resampler = sitk.ResampleImageFilter()
            resampler.SetOutputSpacing((t_sp[2], t_sp[1], t_sp[0]))
            resampler.SetSize(new_size)
            resampler.SetOutputDirection(sitk_img.GetDirection())
            resampler.SetOutputOrigin(sitk_img.GetOrigin())
            resampler.SetTransform(sitk.Transform())
            resampler.SetDefaultPixelValue(float(np.min(arr)))
            resampler.SetInterpolator(sitk.sitkBSpline if interpolator == "bspline" else sitk.sitkLinear)
            res_sitk = resampler.Execute(sitk_img)
            res_3d = sitk.GetArrayFromImage(res_sitk).astype(np.float32)
            backend = "SimpleITK 3D ResampleImageFilter"
        else:
            zoom_factors = (orig_sp[0] / t_sp[0], orig_sp[1] / t_sp[1], orig_sp[2] / t_sp[2])
            order = 3 if interpolator == "bspline" else 1
            res_3d = ndimage.zoom(arr, zoom_factors, order=order, mode="nearest").astype(np.float32)
            backend = "SciPy ndimage.zoom 3D"

    info = {
        "technique": "isotropic_resampling",
        "applied": True,
        "backend": backend,
        "original_spacing_mm": orig_sp,
        "target_spacing_mm": t_sp,
        "spacing_assumed": spacing_assumed,
        "original_shape": arr.shape,
        "resampled_shape": res_3d.shape,
    }
    return res_3d, t_sp, info


# =========================================================================
# 6. REGION OF INTEREST (ROI) EXTRACTION
# =========================================================================

def apply_roi_extraction(
    image: np.ndarray,
    mode: str = "foreground",
    mask: Optional[np.ndarray] = None,
    manual_box: Optional[Tuple[float, float, float, float]] = None,
    padding: int = 12,
    is_hu: Optional[bool] = None,
    keep_shape: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Technique 6: Region of Interest (ROI) Extraction.
    Focuses on the pancreas / abdominal body region and removes irrelevant scanner air/table.

    CRITICAL CLINICAL CONSTRAINT:
      Does NOT assume tumour locations without an appropriate segmentation mask or annotation.

    Supported modes:
      - 'mask_guided': Crops tightly around a supplied pancreas segmentation mask/annotation.
      - 'foreground': Automatically segments patient abdominal body foreground (HU > -450 or Otsu)
        using largest connected component to exclude background air & CT table without assuming tumour site.
      - 'manual_box': Uses explicit user-specified normalized percentages (y_min, y_max, x_min, x_max) in [0, 1].
    """
    arr = validate_ct_array(image)
    if mode not in ("foreground", "mask_guided", "manual_box"):
        raise ValueError(f"Unsupported ROI mode '{mode}'. Use 'foreground', 'mask_guided', or 'manual_box'.")

    if is_hu is None:
        is_hu = (float(np.min(arr)) <= -150.0) and (float(np.max(arr)) >= 150.0)

    is_3d = (arr.ndim == 3)
    h, w = arr.shape[-2], arr.shape[-1]

    if mode == "mask_guided":
        if mask is None:
            raise ValueError("Mask-guided ROI extraction requires a segmentation mask / annotation array.")
        m_arr = np.asarray(mask) > 0
        if m_arr.shape != arr.shape:
            raise ValueError(f"Mask shape {m_arr.shape} must match CT image shape {arr.shape}.")
        if not np.any(m_arr):
            raise ValueError("Provided segmentation mask is empty (contains no foreground pixels).")
        coords = np.argwhere(m_arr)
        if is_3d:
            z0, y0, x0 = np.maximum(0, coords.min(axis=0) - padding)
            z1, y1, x1 = np.minimum(arr.shape, coords.max(axis=0) + padding + 1)
            bbox = (int(z0), int(z1), int(y0), int(y1), int(x0), int(x1))
        else:
            y0, x0 = np.maximum(0, coords.min(axis=0) - padding)
            y1, x1 = np.minimum(arr.shape, coords.max(axis=0) + padding + 1)
            bbox = (int(y0), int(y1), int(x0), int(x1))

    elif mode == "manual_box":
        if manual_box is None or len(manual_box) != 4:
            # Neutral central abdominal cavity default (never biased to tumour site)
            manual_box = (0.15, 0.85, 0.15, 0.85)
        ymn, ymx, xmn, xmx = [float(v) for v in manual_box]
        if not (0.0 <= ymn < ymx <= 1.0 and 0.0 <= xmn < xmx <= 1.0):
            raise ValueError(f"manual_box values must satisfy 0 <= min < max <= 1, got {manual_box}.")
        y0, y1 = int(round(ymn * h)), int(round(ymx * h))
        x0, x1 = int(round(xmn * w)), int(round(xmx * w))
        y1 = max(y0 + 8, y1)
        x1 = max(x0 + 8, x1)
        bbox = (0, arr.shape[0], y0, y1, x0, x1) if is_3d else (y0, y1, x0, x1)

    else:
        # 'foreground': Segment abdominal body foreground without assuming tumour position
        ref_2d = _get_middle_slice(arr) if is_3d else arr
        if is_hu:
            body_mask = ref_2d > -450.0
        else:
            u8 = to_display_uint8(ref_2d)
            _, otsu_mask = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            body_mask = otsu_mask > 0

        # Morphological cleanup & largest connected component (removes CT scanner bed/noise)
        kernel = np.ones((5, 5), dtype=np.uint8)
        clean_mask = cv2.morphologyEx(body_mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, kernel)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clean_mask, connectivity=8)
        if num_labels > 1:
            # Ignore label 0 (background), pick largest body component
            largest_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            x0 = max(0, int(stats[largest_lbl, cv2.CC_STAT_LEFT]) - padding)
            y0 = max(0, int(stats[largest_lbl, cv2.CC_STAT_TOP]) - padding)
            x1 = min(w, int(stats[largest_lbl, cv2.CC_STAT_LEFT] + stats[largest_lbl, cv2.CC_STAT_WIDTH]) + padding)
            y1 = min(h, int(stats[largest_lbl, cv2.CC_STAT_TOP] + stats[largest_lbl, cv2.CC_STAT_HEIGHT]) + padding)
        else:
            y0, y1, x0, x1 = 0, h, 0, w

        if (y1 - y0) < 16 or (x1 - x0) < 16:
            y0, y1, x0, x1 = 0, h, 0, w

        bbox = (0, arr.shape[0], y0, y1, x0, x1) if is_3d else (y0, y1, x0, x1)

    # Extract ROI or zero-mask exterior while preserving shape
    if is_3d:
        z0, z1, y0, y1, x0, x1 = bbox
        if keep_shape:
            out_arr = np.full_like(arr, float(np.min(arr)))
            out_arr[z0:z1, y0:y1, x0:x1] = arr[z0:z1, y0:y1, x0:x1]
        else:
            out_arr = np.array(arr[z0:z1, y0:y1, x0:x1], copy=True)
        orig_voxels = arr.size
        roi_voxels = (z1 - z0) * (y1 - y0) * (x1 - x0)
    else:
        y0, y1, x0, x1 = bbox
        if keep_shape:
            out_arr = np.full_like(arr, float(np.min(arr)))
            out_arr[y0:y1, x0:x1] = arr[y0:y1, x0:x1]
        else:
            out_arr = np.array(arr[y0:y1, x0:x1], copy=True)
        orig_voxels = arr.size
        roi_voxels = (y1 - y0) * (x1 - x0)

    bg_removed_pct = max(0.0, (1.0 - (roi_voxels / max(orig_voxels, 1))) * 100.0)
    info = {
        "technique": "roi_extraction",
        "mode": mode,
        "bbox": bbox,
        "original_shape": arr.shape,
        "roi_shape": out_arr.shape,
        "background_reduction_pct": float(bg_removed_pct),
        "assumes_tumor_location": False,
    }
    return out_arr.astype(np.float32), info


# =========================================================================
# 7. Z-SCORE NORMALIZATION
# =========================================================================

def apply_zscore_normalization(
    image: np.ndarray,
    foreground_only: bool = True,
    clip_range: Optional[Tuple[float, float]] = (-5.0, 5.0),
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Technique 7: Z-Score Normalization (zero mean, unit standard deviation).
    Standardizes intensity values before feeding into AI models.
    Supports MONAI NormalizeIntensity or foreground-masked NumPy standardization.
    """
    arr = validate_ct_array(image)

    if foreground_only:
        bg_val = float(np.min(arr))
        fg_mask = arr > (bg_val + 1e-4)
        if np.sum(fg_mask) > 16:
            vals = arr[fg_mask]
        else:
            vals = arr.ravel()
    else:
        fg_mask = None
        vals = arr.ravel()

    mean_val = float(np.mean(vals))
    std_val = float(np.std(vals))

    if std_val < 1e-6:
        z_arr = np.zeros_like(arr, dtype=np.float32)
    else:
        z_arr = ((arr - mean_val) / std_val).astype(np.float32)
        if fg_mask is not None and np.sum(fg_mask) > 16:
            # Keep background consistently at clipped floor so empty space stays neutral
            z_arr[~fg_mask] = float(clip_range[0]) if clip_range is not None else float(np.min(z_arr[fg_mask]))

    if clip_range is not None:
        z_arr = np.clip(z_arr, float(clip_range[0]), float(clip_range[1])).astype(np.float32)

    info = {
        "technique": "zscore_normalization",
        "foreground_only": bool(foreground_only),
        "mean_used": mean_val,
        "std_used": std_val,
        "output_min": float(np.min(z_arr)),
        "output_max": float(np.max(z_arr)),
        "output_mean": float(np.mean(z_arr)),
        "output_std": float(np.std(z_arr)),
    }
    return z_arr, info


# =========================================================================
# ADAPTIVE PREPROCESSING ANALYZER & WORKFLOW ENGINE
# =========================================================================

def analyze_ct_characteristics(
    image: np.ndarray,
    is_hu: Optional[bool] = None,
    spacing: Optional[Tuple[float, ...]] = None,
) -> Dict[str, Any]:
    """
    Analyzes raw CT image/volume characteristics objectively without modifying data:
      - Calibration & dynamic range (HU vs 8-bit)
      - Noise floor & SNR (dB) via Wavelet MAD & Gaussian residual
      - RMS contrast & Shannon entropy
      - Edge density (Sobel gradient strength)
      - Background air/table fraction
      - Spatial voxel anisotropy (for 3D volumes or DICOM spacing)
    """
    arr = validate_ct_array(image)
    is_3d = (arr.ndim == 3)
    if is_hu is None:
        is_hu = (float(np.min(arr)) <= -150.0) and (float(np.max(arr)) >= 150.0)

    rep_2d = _get_middle_slice(arr)
    disp_u8 = to_display_uint8(rep_2d)

    contrast_metrics = compute_contrast(disp_u8)
    snr_metrics = compute_snr(disp_u8)
    entropy_val = compute_entropy(disp_u8)

    # Wavelet MAD noise estimate on [0, 1] slice
    unit_2d, _, _ = _scale_to_unit_and_remember(rep_2d)
    if PYWT_AVAILABLE:
        _, (_, _, cD) = pywt.dwt2(unit_2d, "db2")
        mad_sigma = float(np.median(np.abs(cD)) / 0.6745) if cD.size > 0 else 0.01
    else:
        # Pure-NumPy 1-level diagonal wavelet subband MAD estimator
        _, hi_y, _ = _dwt1d_axis(unit_2d, _WAVELET_LO_D["db2"], axis=0)
        _, cD, _ = _dwt1d_axis(hi_y, _WAVELET_LO_D["db2"], axis=1)
        mad_sigma = float(np.median(np.abs(cD)) / 0.6745) if cD.size > 0 else 0.01

    # Edge density via Sobel magnitude
    gx = cv2.Sobel(unit_2d, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(unit_2d, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.sqrt(gx ** 2 + gy ** 2)
    edge_density = float(np.mean(edge_mag))

    # Background fraction estimate
    if is_hu:
        bg_fraction = float(np.mean(rep_2d <= -450.0))
    else:
        _, otsu = cv2.threshold(disp_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bg_fraction = float(np.mean(otsu == 0))

    # Anisotropy check
    anisotropy_ratio = 1.0
    if spacing is not None and len(spacing) >= 2:
        sp_pos = [float(s) for s in spacing if s > 0]
        if sp_pos:
            anisotropy_ratio = float(max(sp_pos) / min(sp_pos))

    return {
        "is_3d": is_3d,
        "is_hu": bool(is_hu),
        "shape": arr.shape,
        "intensity_min": float(np.min(arr)),
        "intensity_max": float(np.max(arr)),
        "dynamic_range": float(np.max(arr) - np.min(arr)),
        "rms_contrast": float(contrast_metrics["rms_contrast"]),
        "snr_db": float(snr_metrics["snr_db"]),
        "noise_sigma_mad": float(mad_sigma),
        "entropy_bits": float(entropy_val),
        "edge_density": float(edge_density),
        "background_fraction": float(bg_fraction),
        "spacing": spacing,
        "anisotropy_ratio": float(anisotropy_ratio),
    }


def recommend_adaptive_pipeline(
    characteristics: Dict[str, Any],
    has_mask: bool = False,
) -> Dict[str, Any]:
    """
    Adaptive Preprocessing Decision Engine.
    Selects only the preprocessing techniques warranted by measured CT characteristics
    instead of blindly applying every filter.
    """
    selected: List[str] = []
    reasons: Dict[str, str] = {}
    skipped: Dict[str, str] = {}
    suggested_params: Dict[str, Dict[str, Any]] = {}

    is_hu = characteristics["is_hu"]
    is_3d = characteristics["is_3d"]
    dyn_range = characteristics["dynamic_range"]
    rms_contrast = characteristics["rms_contrast"]
    snr_db = characteristics["snr_db"]
    noise_sigma = characteristics["noise_sigma_mad"]
    edge_density = characteristics["edge_density"]
    bg_frac = characteristics["background_fraction"]
    aniso = characteristics["anisotropy_ratio"]
    spacing = characteristics["spacing"]

    # Step A: 3D Isotropic Resampling (spatial standardization first if anisotropic volume)
    if is_3d and spacing is not None and aniso > 1.15:
        selected.append("isotropic_resampling")
        reasons["isotropic_resampling"] = (
            f"3D volume has anisotropic voxel spacing {tuple(round(s, 2) for s in spacing)} mm "
            f"(ratio {aniso:.2f}x > 1.15); resampling to 1.0x1.0x1.0 mm standardizes 3D geometry."
        )
        suggested_params["isotropic_resampling"] = {"target_spacing": (1.0, 1.0, 1.0), "interpolator": "linear"}
    elif not is_3d and spacing is not None and aniso > 1.15:
        selected.append("isotropic_resampling")
        reasons["isotropic_resampling"] = (
            f"2D DICOM slice has anisotropic pixel spacing {spacing} mm; standardizing to isotropic pixels."
        )
        suggested_params["isotropic_resampling"] = {"target_spacing": (1.0, 1.0), "interpolator": "linear"}
    else:
        skipped["isotropic_resampling"] = (
            "Voxel spacing is already isotropic or 2D slice lacks physical spacing metadata."
        )

    # Step B: HU Windowing
    if is_hu or dyn_range > 260.0 or rms_contrast < 0.22:
        selected.append("hu_windowing")
        reasons["hu_windowing"] = (
            f"{'Raw HU dynamic range detected' if is_hu else 'Low soft-tissue RMS contrast'} "
            f"(range={dyn_range:.1f}, RMS={rms_contrast:.3f}); Pancreatic soft-tissue window (WL=40, WW=350) isolates parenchyma."
        )
        suggested_params["hu_windowing"] = {"window_center": 40.0, "window_width": 350.0}
    else:
        skipped["hu_windowing"] = (
            f"Image already exhibits balanced soft-tissue contrast (RMS={rms_contrast:.3f}, non-HU range)."
        )

    # Step C: ROI Extraction
    if has_mask:
        selected.append("roi_extraction")
        reasons["roi_extraction"] = (
            "Pancreas segmentation mask provided; mask-guided ROI extraction removes irrelevant background."
        )
        suggested_params["roi_extraction"] = {"mode": "mask_guided", "padding": 12}
    elif bg_frac > 0.25:
        selected.append("roi_extraction")
        reasons["roi_extraction"] = (
            f"Background air/table occupies {bg_frac*100:.1f}% (>25%) of the FOV; foreground abdominal crop removes empty margins without assuming tumour location."
        )
        suggested_params["roi_extraction"] = {"mode": "foreground", "padding": 12}
    else:
        skipped["roi_extraction"] = (
            f"Background fraction is low ({bg_frac*100:.1f}% <= 25%) and no pancreas mask was supplied."
        )

    # Step D: Adaptive Denoising Selection (choose the single best suited denoiser, don't blindly stack all)
    if snr_db < 18.0 or noise_sigma >= 0.035:
        selected.append("nlm_filtering")
        reasons["nlm_filtering"] = (
            f"High CT quantum noise detected (SNR={snr_db:.1f} dB, sigma={noise_sigma:.4f}); "
            "Non-Local Means suppresses heavy mottle while preserving lesion margins."
        )
        suggested_params["nlm_filtering"] = {"h": None, "patch_size": 5, "patch_distance": 6}
        skipped["bilateral_filtering"] = "NLM already selected for high-noise reduction; avoiding double smoothing."
        skipped["wavelet_denoising"] = "NLM already selected for high-noise reduction; avoiding redundant filtering."
    elif snr_db < 26.0 or noise_sigma >= 0.015:
        if edge_density >= 0.08:
            selected.append("bilateral_filtering")
            reasons["bilateral_filtering"] = (
                f"Moderate noise (SNR={snr_db:.1f} dB) with strong anatomical edges (density={edge_density:.3f}); "
                "Bilateral filtering preserves organ & tumour boundaries."
            )
            suggested_params["bilateral_filtering"] = {"diameter": 5, "sigma_color": 0.12, "sigma_space": 2.0}
            skipped["nlm_filtering"] = "Moderate noise does not require heavier NLM."
            skipped["wavelet_denoising"] = "Bilateral selected to protect strong spatial edges."
        else:
            selected.append("wavelet_denoising")
            reasons["wavelet_denoising"] = (
                f"Moderate noise (SNR={snr_db:.1f} dB) with subtle texture gradients (edge density={edge_density:.3f}); "
                "Wavelet soft-thresholding removes multi-scale noise cleanly."
            )
            suggested_params["wavelet_denoising"] = {"wavelet": "db2", "level": 2, "mode": "soft"}
            skipped["nlm_filtering"] = "Moderate noise handled cleanly by Wavelet denoising."
            skipped["bilateral_filtering"] = "Wavelet selected for subtle multi-scale tissue textures."
    else:
        skipped["nlm_filtering"] = f"Scan has high SNR ({snr_db:.1f} dB >= 26 dB); denoising skipped to preserve fine detail."
        skipped["bilateral_filtering"] = f"Scan has high SNR ({snr_db:.1f} dB >= 26 dB); denoising skipped to avoid unnecessary smoothing."
        skipped["wavelet_denoising"] = f"Scan has high SNR ({snr_db:.1f} dB >= 26 dB); denoising skipped."

    # Step E: Z-Score Normalization (recommended if intensities are not already zero-mean/unit-std)
    mean_raw = float(np.mean([characteristics["intensity_min"], characteristics["intensity_max"]]))
    if abs(mean_raw) > 0.5 or characteristics["dynamic_range"] > 10.0 or not (-1.0 <= characteristics["intensity_min"] <= 0.0 and characteristics["intensity_max"] <= 1.0):
        selected.append("zscore_normalization")
        reasons["zscore_normalization"] = (
            "Intensity values are unstandardized; Z-Score normalization aligns distribution (mean=0, std=1) for AI input."
        )
        suggested_params["zscore_normalization"] = {"foreground_only": True}
    else:
        skipped["zscore_normalization"] = "Intensity distribution is already normalized."

    return {
        "selected_steps": selected,
        "reasons": reasons,
        "skipped": skipped,
        "suggested_params": suggested_params,
        "characteristics": characteristics,
    }


def run_preprocessing_pipeline(
    image: np.ndarray,
    steps: List[str],
    params: Optional[Dict[str, Dict[str, Any]]] = None,
    is_hu: Optional[bool] = None,
    spacing: Optional[Tuple[float, ...]] = None,
    mask: Optional[np.ndarray] = None,
    slice_idx: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Runs any ordered combination of the 7 preprocessing techniques on a 2D image or 3D volume.
    Preserves the original array untouched and records step-by-step before/after snapshots
    and IQA metrics for side-by-side visual inspection.
    """
    orig = validate_ct_array(image)
    current = np.array(orig, copy=True)
    current_spacing = spacing
    if is_hu is None:
        is_hu = (float(np.min(orig)) <= -150.0) and (float(np.max(orig)) >= 150.0)
    current_is_hu = bool(is_hu)

    params = params or {}
    history: List[Dict[str, Any]] = []

    ref_2d = _get_middle_slice(orig, slice_idx=slice_idx)
    ref_u8 = to_display_uint8(ref_2d)

    for step_key in steps:
        if step_key not in TECHNIQUE_INFO:
            raise ValueError(f"Unknown preprocessing technique '{step_key}'.")

        step_params = params.get(step_key, {})
        before_arr = np.array(current, copy=True)
        before_2d = _get_middle_slice(before_arr, slice_idx=slice_idx)
        before_u8 = to_display_uint8(before_2d, robust_zscore=(step_key == "zscore_normalization"))

        if step_key == "hu_windowing":
            current, step_info = apply_hu_windowing(
                current,
                window_center=float(step_params.get("window_center", 40.0)),
                window_width=float(step_params.get("window_width", 350.0)),
                is_hu=current_is_hu,
                preserve_hu_scale=bool(step_params.get("preserve_hu_scale", True)),
            )
        elif step_key == "nlm_filtering":
            current, step_info = apply_nlm_filtering(
                current,
                h=step_params.get("h", None),
                patch_size=int(step_params.get("patch_size", 5)),
                patch_distance=int(step_params.get("patch_distance", 6)),
            )
        elif step_key == "bilateral_filtering":
            current, step_info = apply_bilateral_filtering(
                current,
                diameter=int(step_params.get("diameter", 5)),
                sigma_color=float(step_params.get("sigma_color", 0.12)),
                sigma_space=float(step_params.get("sigma_space", 2.0)),
            )
        elif step_key == "wavelet_denoising":
            current, step_info = apply_wavelet_denoising(
                current,
                wavelet=str(step_params.get("wavelet", "db2")),
                level=int(step_params.get("level", 2)),
                mode=str(step_params.get("mode", "soft")),
                threshold_scale=float(step_params.get("threshold_scale", 0.85)),
            )
        elif step_key == "isotropic_resampling":
            current, current_spacing, step_info = apply_3d_isotropic_resampling(
                current,
                spacing=current_spacing,
                target_spacing=step_params.get("target_spacing", (1.0, 1.0, 1.0) if current.ndim == 3 else (1.0, 1.0)),
                interpolator=str(step_params.get("interpolator", "linear")),
                use_monai=bool(step_params.get("use_monai", False)),
            )
        elif step_key == "roi_extraction":
            current, step_info = apply_roi_extraction(
                current,
                mode=str(step_params.get("mode", "foreground")),
                mask=mask,
                manual_box=step_params.get("manual_box", None),
                padding=int(step_params.get("padding", 12)),
                is_hu=current_is_hu,
                keep_shape=bool(step_params.get("keep_shape", False)),
            )
            # If cropped in 3D, reset mask reference for subsequent steps
            mask = None
        elif step_key == "zscore_normalization":
            current, step_info = apply_zscore_normalization(
                current,
                foreground_only=bool(step_params.get("foreground_only", True)),
                clip_range=step_params.get("clip_range", (-5.0, 5.0)),
            )
            current_is_hu = False

        after_2d = _get_middle_slice(current, slice_idx=slice_idx)
        after_u8 = to_display_uint8(after_2d, robust_zscore=(step_key == "zscore_normalization"))

        iqa_before = evaluate_image_quality(before_u8, ref_u8)
        iqa_after = evaluate_image_quality(after_u8, ref_u8)

        history.append({
            "step_key": step_key,
            "label": TECHNIQUE_INFO[step_key]["label"],
            "short": TECHNIQUE_INFO[step_key]["short"],
            "info": step_info,
            "before_2d": before_2d,
            "after_2d": after_2d,
            "before_u8": before_u8,
            "after_u8": after_u8,
            "iqa_before": iqa_before,
            "iqa_after": iqa_after,
        })

    final_2d = _get_middle_slice(current, slice_idx=slice_idx)
    final_u8 = to_display_uint8(final_2d, robust_zscore=("zscore_normalization" in steps))

    return {
        "original": orig,
        "processed": current,
        "final_spacing": current_spacing,
        "original_2d": ref_2d,
        "original_u8": ref_u8,
        "final_2d": final_2d,
        "final_u8": final_u8,
        "history": history,
        "iqa_original": evaluate_image_quality(ref_u8, ref_u8),
        "iqa_final": evaluate_image_quality(final_u8, ref_u8),
    }


def prepare_for_existing_models(
    processed_array: np.ndarray,
    slice_idx: Optional[int] = None,
    target_size: Tuple[int, int] = (224, 224),
    was_zscored: bool = False,
) -> np.ndarray:
    """
    Compatibility adapter that prepares any 2D or 3D preprocessed output for the
    existing trained 2D SVM (`svm_model.joblib`) and 2D CNN (`cnn_model.pt`), which
    expect a 2D float32 array of shape (224, 224) scaled to [0.0, 1.0].
    """
    arr_2d = _get_middle_slice(validate_ct_array(processed_array), slice_idx=slice_idx)
    u8 = to_display_uint8(arr_2d, robust_zscore=was_zscored)
    if (u8.shape[1], u8.shape[0]) != target_size:
        u8 = cv2.resize(u8, target_size, interpolation=cv2.INTER_AREA)
    return (u8.astype(np.float32) / 255.0)
