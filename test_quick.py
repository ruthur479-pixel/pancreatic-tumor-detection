"""Quick verification script"""
import os
import sys
import time
import cv2
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

t0 = time.time()
from src.dataset import generate_ct_phantom
phantom = generate_ct_phantom(has_tumor=True, size=256, seed=42)
print(f"Phantom generated in {time.time()-t0:.3f}s, shape: {phantom.shape}")

t0 = time.time()
from src.preprocessing import preprocess_ct_pipeline
preprocessed = preprocess_ct_pipeline(phantom)
print(f"Preprocessed in {time.time()-t0:.3f}s, shape: {preprocessed.shape}")

t0 = time.time()
from src.feature_extraction import extract_radiomic_features
feats = extract_radiomic_features(preprocessed)
print(f"Features extracted in {time.time()-t0:.3f}s, num features: {len(feats)}")
