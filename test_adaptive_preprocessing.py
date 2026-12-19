"""
Verification suite for the 7 Advanced & Adaptive CT Preprocessing Techniques,
3D NIfTI/DICOM I/O, Adaptive Decision Engine, and Existing Model Compatibility.
Does not modify source CT files or overwrite trained models.
"""

import os
import sys
import tempfile
import cv2
import numpy as np
import nibabel as nib

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from src.ct_io import load_ct_input
from src.preprocessing import (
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
    preprocess_ct_pipeline,
)
from src.svm_model import PancreaticSVMClassifier
from src.cnn_model import PancreaticCNNClassifier

print("1. Loading real existing 2D CT sample (read-only)...")
sample_path = os.path.join(PROJECT_DIR, "data", "sample_demo", "demo_tumor_1.png")
ct_2d = load_ct_input(sample_path)
orig_snapshot = ct_2d.get_original_copy()
assert not ct_2d.is_3d
assert ct_2d.array.shape == (256, 256)
print(f" -> Loaded 2D CT: shape={ct_2d.array.shape}, range=[{ct_2d.array.min():.1f}, {ct_2d.array.max():.1f}]")

print("2. Testing all 7 techniques individually on 2D CT...")
w_out, w_info = apply_hu_windowing(ct_2d.array, 40.0, 350.0, is_hu=False, preserve_hu_scale=True)
assert np.array_equal(ct_2d.array, orig_snapshot), "Original array was mutated!"
assert w_out.shape == ct_2d.array.shape

n_out, n_info = apply_nlm_filtering(ct_2d.array)
assert n_out.shape == ct_2d.array.shape

b_out, b_info = apply_bilateral_filtering(ct_2d.array)
assert b_out.shape == ct_2d.array.shape

wv_out, wv_info = apply_wavelet_denoising(ct_2d.array, wavelet="db2", level=2)
assert wv_out.shape == ct_2d.array.shape

iso2d_out, iso2d_sp, iso2d_info = apply_3d_isotropic_resampling(ct_2d.array, spacing=None)
assert not iso2d_info["applied"]

roi_fg, roi_fg_info = apply_roi_extraction(ct_2d.array, mode="foreground", padding=8)
assert roi_fg.ndim == 2 and roi_fg.shape[0] <= 256 and roi_fg.shape[1] <= 256

roi_man, roi_man_info = apply_roi_extraction(ct_2d.array, mode="manual_box", manual_box=(0.2, 0.8, 0.2, 0.8))
assert roi_man.shape[0] > 0

# Ensure mask_guided rejects missing mask (never assumes tumour location)
try:
    apply_roi_extraction(ct_2d.array, mode="mask_guided", mask=None)
    raise AssertionError("Expected ValueError when mask is None")
except ValueError:
    pass

# Test mask-guided ROI using a temporary explicit mask
dummy_mask = np.zeros_like(ct_2d.array, dtype=np.uint8)
dummy_mask[80:160, 90:170] = 1
roi_mask_out, roi_mask_info = apply_roi_extraction(ct_2d.array, mode="mask_guided", mask=dummy_mask, padding=5)
assert roi_mask_out.shape == (90, 90)

z_out, z_info = apply_zscore_normalization(ct_2d.array, foreground_only=True)
assert z_out.shape == ct_2d.array.shape
print(" -> All 7 techniques passed 2D verification.")

print("3. Testing 3D NIfTI volume I/O and all 7 techniques in 3D...")
# Construct temporary in-memory 3D HU volume with anisotropic spacing (3.0, 0.8, 0.8) mm
vol_hu = np.full((16, 64, 64), -1000.0, dtype=np.float32)
vol_hu[2:14, 12:52, 12:52] = 40.0  # abdominal soft-tissue in HU
vol_hu[4:12, 24:36, 20:44] = 45.0  # pancreas-range HU
vol_hu[4:12, 42:48, 28:36] = 350.0 # bone HU
rng = np.random.default_rng(123)
vol_hu = vol_hu + rng.normal(0.0, 25.0, vol_hu.shape).astype(np.float32)

with tempfile.TemporaryDirectory() as tmpdir:
    nii_path = os.path.join(tmpdir, "test_vol.nii.gz")
    affine = np.diag([0.8, 0.8, 3.0, 1.0])
    # NiBabel expects (X, Y, Z)
    nib_img = nib.Nifti1Image(np.transpose(vol_hu, (2, 1, 0)), affine)
    nib.save(nib_img, nii_path)

    ct_3d = load_ct_input(nii_path)
    assert ct_3d.is_3d
    assert ct_3d.is_hu
    assert len(ct_3d.spacing) == 3

    chars_3d = analyze_ct_characteristics(ct_3d.array, is_hu=ct_3d.is_hu, spacing=ct_3d.spacing)
    rec_3d = recommend_adaptive_pipeline(chars_3d)
    print(f" -> 3D Adaptive recommended steps: {rec_3d['selected_steps']}")
    assert "isotropic_resampling" in rec_3d["selected_steps"]
    assert "hu_windowing" in rec_3d["selected_steps"]
    assert "zscore_normalization" in rec_3d["selected_steps"]

    res_3d = run_preprocessing_pipeline(
        ct_3d.array,
        steps=["isotropic_resampling", "hu_windowing", "wavelet_denoising", "bilateral_filtering", "nlm_filtering", "roi_extraction", "zscore_normalization"],
        is_hu=ct_3d.is_hu,
        spacing=ct_3d.spacing,
    )
    assert res_3d["processed"].ndim == 3
    assert res_3d["final_spacing"] == (1.0, 1.0, 1.0)
    assert len(res_3d["history"]) == 7
    print(f" -> 3D Full 7-technique pipeline passed: {ct_3d.array.shape} -> {res_3d['processed'].shape}")

print("4. Testing error handling & input validation...")
for bad_inp in [None, np.array([]), np.zeros((4, 4), dtype=np.float32), np.zeros((2, 2, 2, 2), dtype=np.float32)]:
    try:
        apply_hu_windowing(bad_inp)
        raise AssertionError("Expected error for invalid input")
    except (ValueError, TypeError):
        pass
print(" -> Input validation passed.")

print("5. Testing compatibility with existing trained SVM and 2D CNN models...")
svm_path = os.path.join(PROJECT_DIR, "models", "svm_model.joblib")
cnn_path = os.path.join(PROJECT_DIR, "models", "cnn_model.pt")
svm = PancreaticSVMClassifier()
svm.load(svm_path)
cnn = PancreaticCNNClassifier(device="cpu")
cnn.load(cnn_path)

adaptive_ready = preprocess_ct_pipeline(ct_2d.array, is_hu=False, use_adaptive=True)
assert adaptive_ready.shape == (224, 224) and adaptive_ready.dtype == np.float32
assert 0.0 <= adaptive_ready.min() <= adaptive_ready.max() <= 1.0

svm_pred = svm.predict_slice(adaptive_ready)
cnn_pred = cnn.predict_slice(adaptive_ready, generate_cam=True)
print(f" -> Existing SVM on adaptive CT: {svm_pred['prediction']} ({svm_pred['tumor_probability']*100:.1f}%)")
print(f" -> Existing CNN on adaptive CT: {cnn_pred['prediction']} ({cnn_pred['tumor_probability']*100:.1f}%)")

print("\nALL ADAPTIVE & 7-TECHNIQUE VERIFICATIONS PASSED!")
