"""
Module: image_quality.py
Description: Quantitative Image Quality Assessment (IQA) metrics for medical CT scans.
Measures:
  1. Contrast (RMS Contrast & Michelson Contrast)
  2. Signal-to-Noise Ratio (SNR & SNR in dB)
  3. Information Entropy (Shannon Entropy in bits)
  4. Edge Preservation Index (EPI / Beta Metric)
"""

from typing import Dict, Any, Union
import numpy as np
import cv2
from scipy import ndimage


def compute_contrast(image: np.ndarray) -> Dict[str, float]:
    """
    Computes RMS contrast (standard deviation of pixel intensities)
    and Michelson contrast across the image.
    """
    img_float = image.astype(np.float64)
    if img_float.max() > 1.0:
        img_norm = img_float / 255.0
    else:
        img_norm = img_float

    rms_contrast = float(np.std(img_norm))
    i_min = float(np.min(img_norm))
    i_max = float(np.max(img_norm))

    if (i_max + i_min) > 1e-6:
        michelson = float((i_max - i_min) / (i_max + i_min))
    else:
        michelson = 0.0

    return {
        "rms_contrast": rms_contrast,
        "michelson_contrast": michelson
    }


def compute_snr(image: np.ndarray) -> Dict[str, float]:
    """
    Computes estimated Signal-to-Noise Ratio (SNR).
    Uses high-frequency residual subtraction to estimate sensor noise standard deviation.
    """
    img_float = image.astype(np.float64)
    if img_float.max() > 1.0:
        img_norm = img_float / 255.0
    else:
        img_norm = img_float

    # Low-pass baseline to separate structural signal from high-frequency noise
    smoothed = ndimage.gaussian_filter(img_norm, sigma=1.0)
    noise_residual = img_norm - smoothed

    signal_mean = float(np.mean(img_norm))
    noise_std = float(np.std(noise_residual))

    if noise_std > 1e-6:
        snr_linear = float(signal_mean / noise_std)
        snr_db = float(10.0 * np.log10((signal_mean ** 2) / (noise_std ** 2 + 1e-12)))
    else:
        snr_linear = 50.0
        snr_db = 34.0

    return {
        "snr_linear": snr_linear,
        "snr_db": snr_db
    }


def compute_entropy(image: np.ndarray) -> float:
    """
    Computes Shannon Information Entropy (bits) from the grayscale histogram.
    Quantifies the richness of tissue detail and contrast distribution.
    """
    if image.dtype != np.uint8:
        img_uint8 = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    else:
        img_uint8 = image

    hist, _ = np.histogram(img_uint8.ravel(), bins=256, range=(0, 256), density=True)
    # Remove zeros for log2
    p = hist[hist > 0]
    entropy_val = float(-np.sum(p * np.log2(p)))
    return entropy_val


def compute_edge_preservation_index(
    processed_image: np.ndarray,
    reference_image: np.ndarray
) -> float:
    """
    Computes Edge Preservation Index (EPI / Beta metric).
    Measures the correlation between high-pass filtered edges in reference and processed image.
    
    Formula:
        EPI = sum((dI_proc - mean(dI_proc)) * (dI_ref - mean(dI_ref))) /
              sqrt(sum((dI_proc - mean(dI_proc))^2) * sum((dI_ref - mean(dI_ref))^2))
    """
    def to_float(img):
        f = img.astype(np.float64)
        return f / 255.0 if f.max() > 1.0 else f

    proc_f = to_float(processed_image)
    ref_f = to_float(reference_image)

    # Resize reference if shapes differ
    if proc_f.shape != ref_f.shape:
        ref_f = cv2.resize(ref_f, (proc_f.shape[1], proc_f.shape[0]))

    # Standard 3x3 Laplacian high-pass kernel
    kernel = np.array([
        [0, -1, 0],
        [-1, 4, -1],
        [0, -1, 0]
    ], dtype=np.float64)

    delta_proc = ndimage.convolve(proc_f, kernel, mode="reflect")
    delta_ref = ndimage.convolve(ref_f, kernel, mode="reflect")

    d_proc_diff = delta_proc - np.mean(delta_proc)
    d_ref_diff = delta_ref - np.mean(delta_ref)

    numerator = np.sum(d_proc_diff * d_ref_diff)
    denominator = np.sqrt(np.sum(d_proc_diff ** 2) * np.sum(d_ref_diff ** 2))

    if denominator > 1e-8:
        epi = float(numerator / denominator)
        return float(np.clip(epi, 0.0, 1.0))
    else:
        return 1.0


def evaluate_image_quality(
    processed_image: np.ndarray,
    reference_image: np.ndarray
) -> Dict[str, float]:
    """
    Full Image Quality Assessment (IQA) suite for Objective 1.
    Evaluates:
      - Contrast (RMS Contrast & Michelson)
      - Signal-to-Noise Ratio (SNR dB)
      - Shannon Entropy (bits)
      - Edge Preservation Index (EPI)
    """
    contrast_res = compute_contrast(processed_image)
    snr_res = compute_snr(processed_image)
    entropy_val = compute_entropy(processed_image)
    epi_val = compute_edge_preservation_index(processed_image, reference_image)

    return {
        "contrast_rms": contrast_res["rms_contrast"],
        "contrast_michelson": contrast_res["michelson_contrast"],
        "snr_db": snr_res["snr_db"],
        "snr_linear": snr_res["snr_linear"],
        "entropy": entropy_val,
        "edge_preservation_index": epi_val
    }
