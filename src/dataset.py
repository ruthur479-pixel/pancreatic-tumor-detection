"""
Module: dataset.py
Description: Data loading, dataset generation, and medical CT phantom generation
for pancreatic tumor classification. Supports DICOM, NIfTI, PNG, and JPG.
"""

import os
from typing import Tuple, List, Dict, Optional
import numpy as np
import cv2
from sklearn.model_selection import train_test_split

from src.preprocessing import preprocess_ct_pipeline, EXPERIMENTS_REGISTRY, EXPERIMENTS_REGISTRY_10


def generate_ct_phantom(has_tumor: bool = False, size: int = 256, seed: Optional[int] = None) -> np.ndarray:
    """
    Generates a realistic synthetic 2D axial abdominal CT phantom simulating:
      - Abdominal outer contour and subcutaneous fat
      - Spine / vertebrae and posterior ribs (high bone attenuation)
      - Abdominal soft tissues (liver, kidneys, spleen)
      - Retroperitoneal pancreatic parenchyma
      - Quantum CT noise (Gaussian + Poisson mottle)
      - If has_tumor is True: an irregular hypoattenuating pancreatic lesion.

    Returns:
        np.ndarray: 2D uint8 CT image of shape (size, size).
    """
    if seed is not None:
        np.random.seed(seed)

    canvas = np.zeros((size, size), dtype=np.float32)

    # 1. Body contour (adipose tissue, ~50-80 base gray value)
    center_y, center_x = size // 2, size // 2
    axes = (int(size * 0.42), int(size * 0.35))
    cv2.ellipse(canvas, (center_x, center_y), axes, 0, 0, 360, 60.0, -1)

    # Abdominal cavity inner boundary
    inner_axes = (int(size * 0.38), int(size * 0.31))
    cv2.ellipse(canvas, (center_x, center_y), inner_axes, 0, 0, 360, 95.0, -1)

    # 2. Liver (right upper quadrant - left in CT view)
    liver_center = (int(size * 0.35), int(size * 0.45))
    cv2.ellipse(canvas, liver_center, (int(size * 0.16), int(size * 0.20)), 25, 0, 360, 115.0, -1)

    # 3. Spleen (left upper quadrant - right in CT view)
    spleen_center = (int(size * 0.68), int(size * 0.48))
    cv2.ellipse(canvas, spleen_center, (int(size * 0.08), int(size * 0.14)), -20, 0, 360, 110.0, -1)

    # 4. Spine / Vertebra (posterior midline - high bone attenuation ~220)
    spine_center = (int(size * 0.50), int(size * 0.70))
    cv2.circle(canvas, spine_center, int(size * 0.06), 220.0, -1)
    # Spinal canal (low attenuation interior)
    cv2.circle(canvas, spine_center, int(size * 0.02), 40.0, -1)

    # 5. Aorta / IVC vessels (anterior to spine)
    aorta_center = (int(size * 0.47), int(size * 0.60))
    ivc_center = (int(size * 0.53), int(size * 0.60))
    cv2.circle(canvas, aorta_center, int(size * 0.025), 140.0, -1)
    cv2.circle(canvas, ivc_center, int(size * 0.022), 125.0, -1)

    # 6. Pancreas Parenchyma (elongated retroperitoneal shape anterior to vessels)
    # Coordinates along the splenic vein course
    pancreas_pts = np.array([
        [int(size * 0.42), int(size * 0.52)],  # Head
        [int(size * 0.48), int(size * 0.49)],  # Neck
        [int(size * 0.55), int(size * 0.46)],  # Body
        [int(size * 0.63), int(size * 0.43)],  # Tail
    ], dtype=np.int32)
    # Draw curved pancreas band
    cv2.polylines(canvas, [pancreas_pts], isClosed=False, color=110.0, thickness=int(size * 0.05))
    # Fill pancreas head
    cv2.circle(canvas, (int(size * 0.42), int(size * 0.53)), int(size * 0.038), 112.0, -1)

    # 7. Tumor Pathology (if present)
    if has_tumor:
        # Most pancreatic tumors (70%) arise in the pancreatic head or body
        tumor_locations = [
            (int(size * 0.42), int(size * 0.53)),  # Head
            (int(size * 0.52), int(size * 0.48)),  # Body
        ]
        # Choose location
        loc_idx = np.random.choice(len(tumor_locations))
        t_center = tumor_locations[loc_idx]
        t_radius = int(size * np.random.uniform(0.022, 0.036))

        # Hypoattenuating mass (lower attenuation, typically 65-75 vs 110 background)
        tumor_color = float(np.random.uniform(62.0, 75.0))
        cv2.circle(canvas, t_center, t_radius, tumor_color, -1)

        # Micro-lobulated / irregular borders
        for _ in range(6):
            offset_x = int(np.random.randint(-t_radius // 2, t_radius // 2))
            offset_y = int(np.random.randint(-t_radius // 2, t_radius // 2))
            sub_r = int(t_radius * np.random.uniform(0.3, 0.6))
            cv2.circle(canvas, (t_center[0] + offset_x, t_center[1] + offset_y), sub_r, tumor_color, -1)

    # 8. Add CT Quantum Mottle (Poisson/Gaussian sensor noise)
    noise = np.random.normal(0, 4.5, canvas.shape).astype(np.float32)
    noisy_canvas = canvas + noise

    # Clip to uint8 dynamic range
    ct_slice = np.clip(noisy_canvas, 0, 255).astype(np.uint8)
    return ct_slice


def generate_synthetic_dataset(
    base_dir: str,
    n_samples_per_class: int = 50,
    seed: int = 42
) -> Tuple[int, int]:
    """
    Generates a benchmark dataset of realistic CT slices for both 'tumor' and 'normal' classes.
    """
    tumor_dir = os.path.join(base_dir, "raw", "tumor")
    normal_dir = os.path.join(base_dir, "raw", "normal")
    demo_dir = os.path.join(base_dir, "sample_demo")

    os.makedirs(tumor_dir, exist_ok=True)
    os.makedirs(normal_dir, exist_ok=True)
    os.makedirs(demo_dir, exist_ok=True)

    np.random.seed(seed)

    # Generate Tumor Slices
    for i in range(n_samples_per_class):
        slice_img = generate_ct_phantom(has_tumor=True, size=256, seed=seed + i)
        path = os.path.join(tumor_dir, f"pancreas_tumor_{i+1:03d}.png")
        cv2.imwrite(path, slice_img)
        # Save first 3 to demo dir
        if i < 3:
            demo_path = os.path.join(demo_dir, f"demo_tumor_{i+1}.png")
            cv2.imwrite(demo_path, slice_img)

    # Generate Normal Slices
    for i in range(n_samples_per_class):
        slice_img = generate_ct_phantom(has_tumor=False, size=256, seed=seed + 1000 + i)
        path = os.path.join(normal_dir, f"pancreas_normal_{i+1:03d}.png")
        cv2.imwrite(path, slice_img)
        # Save first 3 to demo dir
        if i < 3:
            demo_path = os.path.join(demo_dir, f"demo_normal_{i+1}.png")
            cv2.imwrite(demo_path, slice_img)

    return n_samples_per_class, n_samples_per_class


def load_dataset_from_directory(
    base_dir: str,
    target_size: Tuple[int, int] = (224, 224)
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Scans base_dir for 'tumor' and 'normal' subdirectories, loads images,
    and applies the 3-step preprocessing pipeline.

    Returns:
        images: Array of preprocessed images of shape (N, 224, 224).
        labels: Array of labels (1 for tumor, 0 for normal).
        filenames: List of file names.
    """
    tumor_dir = os.path.join(base_dir, "raw", "tumor")
    normal_dir = os.path.join(base_dir, "raw", "normal")

    img_list = []
    label_list = []
    filenames = []

    valid_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

    # Process Tumor slices (label = 1)
    if os.path.exists(tumor_dir):
        for f in sorted(os.listdir(tumor_dir)):
            ext = os.path.splitext(f)[1].lower()
            if ext in valid_exts:
                fpath = os.path.join(tumor_dir, f)
                raw = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
                if raw is not None:
                    preprocessed = preprocess_ct_pipeline(raw, target_size=target_size)
                    img_list.append(preprocessed)
                    label_list.append(1)
                    filenames.append(f)

    # Process Normal slices (label = 0)
    if os.path.exists(normal_dir):
        for f in sorted(os.listdir(normal_dir)):
            ext = os.path.splitext(f)[1].lower()
            if ext in valid_exts:
                fpath = os.path.join(normal_dir, f)
                raw = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
                if raw is not None:
                    preprocessed = preprocess_ct_pipeline(raw, target_size=target_size)
                    img_list.append(preprocessed)
                    label_list.append(0)
                    filenames.append(f)

    if len(img_list) == 0:
        raise FileNotFoundError(
            f"No valid CT images found in '{tumor_dir}' or '{normal_dir}'. "
            "Place 2D axial CT slices (PNG/JPG/TIFF) into 'data/raw/tumor/' and 'data/raw/normal/' "
            "from PANORAMA, TCIA Pancreas-CT, or MSD Task07 datasets, or run 'python run_pipeline.py'."
        )

    X = np.array(img_list, dtype=np.float32)
    y = np.array(label_list, dtype=np.int64)

    return X, y, filenames


def split_data(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.20,
    val_size: float = 0.15,
    random_state: int = 42
) -> Dict[str, np.ndarray]:
    """
    Stratified split into Train, Validation, and Test sets.
    """
    # First split off test set
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Next split train into train and val
    val_ratio_adj = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_ratio_adj, random_state=random_state, stratify=y_train_val
    )

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test
    }


def generate_conference_dataset(
    base_dir: str,
    n_train_per_class: int = 40,
    n_test_per_class: int = 15,
    seed: int = 42
) -> Dict[str, int]:
    """
    Generates the exact conference paper folder structure:
    pancreatic_ct/
    └── DATASET/
        ├── train/
        │   └── train/
        │       ├── normal/
        │       └── pancreatic_tumor/
        └── test/
            └── test/
                ├── normal/
                └── pancreatic_tumor/
    """
    ds_root = os.path.join(base_dir, "pancreatic_ct", "DATASET")
    train_normal_dir = os.path.join(ds_root, "train", "train", "normal")
    train_tumor_dir = os.path.join(ds_root, "train", "train", "pancreatic_tumor")
    test_normal_dir = os.path.join(ds_root, "test", "test", "normal")
    test_tumor_dir = os.path.join(ds_root, "test", "test", "pancreatic_tumor")

    for d in [train_normal_dir, train_tumor_dir, test_normal_dir, test_tumor_dir]:
        os.makedirs(d, exist_ok=True)

    np.random.seed(seed)

    # 1. Training Normal Slices
    for i in range(n_train_per_class):
        slice_img = generate_ct_phantom(has_tumor=False, size=256, seed=seed + 100 + i)
        cv2.imwrite(os.path.join(train_normal_dir, f"train_normal_{i+1:03d}.png"), slice_img)

    # 2. Training Tumor Slices
    for i in range(n_train_per_class):
        slice_img = generate_ct_phantom(has_tumor=True, size=256, seed=seed + 200 + i)
        cv2.imwrite(os.path.join(train_tumor_dir, f"train_tumor_{i+1:03d}.png"), slice_img)

    # 3. Test Normal Slices
    for i in range(n_test_per_class):
        slice_img = generate_ct_phantom(has_tumor=False, size=256, seed=seed + 300 + i)
        cv2.imwrite(os.path.join(test_normal_dir, f"test_normal_{i+1:03d}.png"), slice_img)

    # 4. Test Tumor Slices
    for i in range(n_test_per_class):
        slice_img = generate_ct_phantom(has_tumor=True, size=256, seed=seed + 400 + i)
        cv2.imwrite(os.path.join(test_tumor_dir, f"test_tumor_{i+1:03d}.png"), slice_img)

    return {
        "train_normal": n_train_per_class,
        "train_tumor": n_train_per_class,
        "test_normal": n_test_per_class,
        "test_tumor": n_test_per_class,
        "dataset_root": ds_root
    }


def load_conference_split(
    base_dir: str,
    split: str = "train",
    exp_key: str = "E7",
    target_size: Tuple[int, int] = (224, 224)
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Loads images from the conference DATASET structure:
      split: 'train' -> DATASET/train/train/{normal, pancreatic_tumor}
      split: 'test'  -> DATASET/test/test/{normal, pancreatic_tumor}
    Applies the image processing method corresponding to exp_key (E1 to E7).
    """
    ds_root = os.path.join(base_dir, "pancreatic_ct", "DATASET")
    if not os.path.exists(ds_root):
        # Fallback to local DATASET directly if located at top level
        ds_root = os.path.join(base_dir, "DATASET")

    split_dir = os.path.join(ds_root, split, split)
    tumor_dir = os.path.join(split_dir, "pancreatic_tumor")
    normal_dir = os.path.join(split_dir, "normal")

    if exp_key in EXPERIMENTS_REGISTRY_10:
        preprocess_fn = EXPERIMENTS_REGISTRY_10[exp_key]["func"]
    elif exp_key in EXPERIMENTS_REGISTRY:
        preprocess_fn = EXPERIMENTS_REGISTRY[exp_key]["func"]
    else:
        preprocess_fn = EXPERIMENTS_REGISTRY["E7"]["func"]

    img_list = []
    label_list = []
    filenames = []
    valid_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

    # Load Normal (label = 0)
    if os.path.exists(normal_dir):
        for f in sorted(os.listdir(normal_dir)):
            if os.path.splitext(f)[1].lower() in valid_exts:
                raw = cv2.imread(os.path.join(normal_dir, f), cv2.IMREAD_GRAYSCALE)
                if raw is not None:
                    _, norm_float = preprocess_fn(raw, target_size=target_size)
                    img_list.append(norm_float)
                    label_list.append(0)
                    filenames.append(f)

    # Load Tumor (label = 1)
    if os.path.exists(tumor_dir):
        for f in sorted(os.listdir(tumor_dir)):
            if os.path.splitext(f)[1].lower() in valid_exts:
                raw = cv2.imread(os.path.join(tumor_dir, f), cv2.IMREAD_GRAYSCALE)
                if raw is not None:
                    _, norm_float = preprocess_fn(raw, target_size=target_size)
                    img_list.append(norm_float)
                    label_list.append(1)
                    filenames.append(f)

    if len(img_list) == 0:
        raise FileNotFoundError(
            f"No valid CT images found in conference dataset directory: '{split_dir}'. "
            f"Expected subfolders: '{normal_dir}' and '{tumor_dir}'. "
            "Restore 'pancreatic_ct/DATASET/' from the repository or populate it with real CT slices."
        )

    X = np.array(img_list, dtype=np.float32)
    y = np.array(label_list, dtype=np.int64)
    return X, y, filenames

