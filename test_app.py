"""
Test suite to verify that all components of app.py work without error.
"""

import os
import sys
import cv2
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from app import load_models, get_demo_slices
from src.preprocessing import (
    step1_hu_windowing, step2_denoising, step3_clahe_and_normalize
)

print("1. Testing model loaders...")
svm_model, cnn_model, model_errors = load_models()
assert not model_errors, f"Unexpected model errors: {model_errors}"
assert svm_model is not None, "SVM model should not be None"
assert cnn_model is not None, "CNN model should not be None"
print(" -> Models loaded successfully.")

print("2. Testing demo slices...")
demo_dict = get_demo_slices()
assert len(demo_dict) > 0, "Demo slices should exist"
print(f" -> Found {len(demo_dict)} demo slices: {list(demo_dict.keys())}")

sample_path = list(demo_dict.values())[0]
raw_slice = cv2.imread(sample_path, cv2.IMREAD_GRAYSCALE)
assert raw_slice is not None, "Could not load sample slice"

print("3. Testing 3-step preprocessing...")
s1 = step1_hu_windowing(raw_slice, 40.0, 350.0)
s2 = step2_denoising(s1, "bilateral")
s3, final = step3_clahe_and_normalize(s2, 2.5, (8, 8), (224, 224))
assert final.shape == (224, 224), f"Unexpected shape {final.shape}"
print(" -> 3-Step Preprocessing executed successfully.")

print("4. Testing SVM inference...")
svm_res = svm_model.predict_slice(final)
print(f" -> SVM Prediction: {svm_res['prediction']}, Tumor Prob: {svm_res['tumor_probability']*100:.1f}%")

print("5. Testing CNN inference & Grad-CAM...")
cnn_res = cnn_model.predict_slice(final, generate_cam=True)
print(f" -> CNN Prediction: {cnn_res['prediction']}, Tumor Prob: {cnn_res['tumor_probability']*100:.1f}%")
if cnn_res["gradcam"] is not None:
    print(f" -> Grad-CAM generated with shape: {cnn_res['gradcam'].shape}")

print("\nALL VERIFICATIONS PASSED!")
