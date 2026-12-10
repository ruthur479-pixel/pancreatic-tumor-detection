"""
Module: feature_extraction.py
Description: Feature extraction for the Baseline Machine Learning (SVM) Classifier.
Extracts radiomic, statistical, and GLCM texture features from preprocessed CT slices.
"""

from typing import List, Tuple
import numpy as np
from scipy import stats
import cv2


def compute_glcm(image_uint8: np.ndarray, distance: int = 1, angle: float = 0.0, levels: int = 32) -> np.ndarray:
    """
    Computes Gray-Level Co-occurrence Matrix (GLCM) using NumPy.
    Quantizes image to 'levels' gray levels and calculates co-occurrence counts.
    """
    # Quantize uint8 [0, 255] down to [0, levels - 1] to reduce matrix size
    quantized = (image_uint8 // (256 // levels)).astype(np.int32)
    h, w = quantized.shape

    # Determine offset based on angle (radians)
    dy = int(round(distance * np.sin(angle)))
    dx = int(round(distance * np.cos(angle)))

    # Source and target slices
    y_start, y_end = max(0, -dy), min(h, h - dy)
    x_start, x_end = max(0, -dx), min(w, w - dx)

    src = quantized[y_start:y_end, x_start:x_end]
    tgt = quantized[y_start + dy:y_end + dy, x_start + dx:x_end + dx]

    glcm = np.zeros((levels, levels), dtype=np.float64)
    np.add.at(glcm, (src.ravel(), tgt.ravel()), 1)

    # Make symmetric and normalize
    glcm_sym = glcm + glcm.T
    total = np.sum(glcm_sym)
    if total > 0:
        glcm_sym /= total

    return glcm_sym


def extract_glcm_properties(glcm: np.ndarray) -> dict:
    """
    Calculates Haralick texture features from a normalized GLCM:
      - Contrast
      - Dissimilarity
      - Homogeneity
      - Energy
      - Correlation
      - ASM (Angular Second Moment)
    """
    levels = glcm.shape[0]
    i_indices, j_indices = np.indices((levels, levels))
    diff = np.abs(i_indices - j_indices)

    # 1. Contrast
    contrast = np.sum(glcm * (diff ** 2))

    # 2. Dissimilarity
    dissimilarity = np.sum(glcm * diff)

    # 3. Homogeneity
    homogeneity = np.sum(glcm / (1.0 + diff))

    # 4. Energy & ASM
    asm = np.sum(glcm ** 2)
    energy = np.sqrt(asm)

    # 5. Correlation
    mu_i = np.sum(i_indices * glcm)
    mu_j = np.sum(j_indices * glcm)
    sigma_i = np.sqrt(np.sum(((i_indices - mu_i) ** 2) * glcm))
    sigma_j = np.sqrt(np.sum(((j_indices - mu_j) ** 2) * glcm))

    if sigma_i > 1e-6 and sigma_j > 1e-6:
        correlation = np.sum((i_indices - mu_i) * (j_indices - mu_j) * glcm) / (sigma_i * sigma_j)
    else:
        correlation = 0.0

    return {
        "contrast": float(contrast),
        "dissimilarity": float(dissimilarity),
        "homogeneity": float(homogeneity),
        "energy": float(energy),
        "correlation": float(correlation),
        "asm": float(asm)
    }


def extract_statistical_features(image: np.ndarray) -> dict:
    """
    Extracts first-order intensity moments and distribution metrics.
    """
    flat = image.ravel().astype(np.float64)
    mean_val = float(np.mean(flat))
    std_val = float(np.std(flat))
    var_val = float(np.var(flat))

    # Skewness and Kurtosis
    skew_val = float(stats.skew(flat)) if len(flat) > 0 else 0.0
    kurt_val = float(stats.kurtosis(flat)) if len(flat) > 0 else 0.0

    # Percentiles
    p10, p25, p50, p75, p90 = np.percentile(flat, [10, 25, 50, 75, 90])

    return {
        "mean": mean_val,
        "std": std_val,
        "variance": var_val,
        "skewness": skew_val,
        "kurtosis": kurt_val,
        "p10": float(p10),
        "p25": float(p25),
        "p50": float(p50),
        "p75": float(p75),
        "p90": float(p90),
    }


def extract_edge_features(image_uint8: np.ndarray) -> dict:
    """
    Computes gradient edge statistics using Sobel operators.
    Tumor regions frequently alter local edge distributions.
    """
    sobelx = cv2.Sobel(image_uint8, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(image_uint8, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(sobelx**2 + sobely**2)

    return {
        "edge_mean": float(np.mean(magnitude)),
        "edge_std": float(np.std(magnitude)),
        "edge_max": float(np.max(magnitude))
    }


def extract_radiomic_features(image: np.ndarray) -> np.ndarray:
    """
    Extracts comprehensive feature vector from a preprocessed CT slice.
    
    Args:
        image: Preprocessed 2D slice (uint8 or float [0, 1]).

    Returns:
        np.ndarray: 1D feature vector of shape (N_features,).
    """
    if image.dtype != np.uint8:
        img_uint8 = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    else:
        img_uint8 = image

    # 1. Statistical Features
    stat_feats = extract_statistical_features(img_uint8)

    # 2. GLCM Texture Features at multiple angles (0, 45, 90, 135 degrees)
    angles = [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    glcm_feats = {
        "contrast": [], "dissimilarity": [], "homogeneity": [],
        "energy": [], "correlation": [], "asm": []
    }
    for angle in angles:
        g = compute_glcm(img_uint8, distance=1, angle=angle, levels=32)
        props = extract_glcm_properties(g)
        for k in glcm_feats:
            glcm_feats[k].append(props[k])

    avg_glcm = {k: float(np.mean(v)) for k, v in glcm_feats.items()}

    # 3. Edge Features
    edge_feats = extract_edge_features(img_uint8)

    # Assemble into standard numerical vector
    feature_list = [
        stat_feats["mean"],
        stat_feats["std"],
        stat_feats["variance"],
        stat_feats["skewness"],
        stat_feats["kurtosis"],
        stat_feats["p10"],
        stat_feats["p25"],
        stat_feats["p50"],
        stat_feats["p75"],
        stat_feats["p90"],
        avg_glcm["contrast"],
        avg_glcm["dissimilarity"],
        avg_glcm["homogeneity"],
        avg_glcm["energy"],
        avg_glcm["correlation"],
        avg_glcm["asm"],
        edge_feats["edge_mean"],
        edge_feats["edge_std"],
        edge_feats["edge_max"]
    ]

    return np.array(feature_list, dtype=np.float32)


FEATURE_NAMES = [
    "mean_intensity", "std_intensity", "variance", "skewness", "kurtosis",
    "percentile_10", "percentile_25", "percentile_50", "percentile_75", "percentile_90",
    "glcm_contrast", "glcm_dissimilarity", "glcm_homogeneity",
    "glcm_energy", "glcm_correlation", "glcm_asm",
    "edge_mean", "edge_std", "edge_max"
]
