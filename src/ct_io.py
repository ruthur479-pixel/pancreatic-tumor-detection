"""
Module: ct_io.py
Description: Read-only Medical CT Image & Volume Loader supporting 2D slices
(PNG, JPG, TIFF, BMP, single DICOM) and 3D volumes (NIfTI .nii/.nii.gz, DICOM series).

Design Guarantees:
  - Preserves source CT files (read-only; never overwrites or mutates source files).
  - Extracts true Hounsfield Units (HU) via DICOM RescaleSlope / RescaleIntercept when available.
  - Preserves spatial voxel/pixel spacing (mm) and affine metadata for 3D isotropic resampling.
  - Performs strict input validation and raises clear, descriptive errors.
"""

from dataclasses import dataclass, field
import os
import tempfile
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
import cv2

try:
    import pydicom
    PYDICOM_AVAILABLE = True
except ImportError:
    PYDICOM_AVAILABLE = False

try:
    import nibabel as nib
    NIBABEL_AVAILABLE = True
except ImportError:
    NIBABEL_AVAILABLE = False

try:
    import SimpleITK as sitk
    SITK_AVAILABLE = True
except (ImportError, OSError):
    SITK_AVAILABLE = False


SUPPORTED_2D_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
SUPPORTED_DICOM_EXTS = {".dcm", ".dicom"}
SUPPORTED_NIFTI_EXTS = {".nii", ".nii.gz"}


@dataclass
class CTData:
    """
    Immutable-style container for loaded 2D or 3D CT data and spatial metadata.
    """
    array: np.ndarray  # (H, W) for 2D or (D, H, W) for 3D float32
    is_3d: bool
    is_hu: bool
    spacing: Optional[Tuple[float, ...]]  # (sz, sy, sx) for 3D or (sy, sx) for 2D, in mm
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get_original_copy(self) -> np.ndarray:
        """Returns a fresh copy so the original CT data is never mutated."""
        return np.array(self.array, copy=True)

    def get_slice(self, index: Optional[int] = None, axis: int = 0) -> np.ndarray:
        """Extracts a 2D slice copy from 3D volume (or returns copy of 2D array)."""
        if not self.is_3d:
            return np.array(self.array, copy=True)
        if axis not in (0, 1, 2):
            raise ValueError(f"Invalid slice axis {axis}; expected 0, 1, or 2.")
        dim_size = self.array.shape[axis]
        idx = dim_size // 2 if index is None else int(np.clip(index, 0, dim_size - 1))
        if axis == 0:
            slc = self.array[idx, :, :]
        elif axis == 1:
            slc = self.array[:, idx, :]
        else:
            slc = self.array[:, :, idx]
        return np.array(slc, copy=True)


def _infer_is_hu(arr: np.ndarray) -> bool:
    """Heuristically determines if an array represents calibrated Hounsfield Units."""
    arr_min = float(np.min(arr))
    arr_max = float(np.max(arr))
    # Typical CT scans have air near -1000 HU and tissues/bone > +100 HU
    return (arr_min <= -150.0) and (arr_max >= 150.0)


def validate_ct_array(arr: Any) -> np.ndarray:
    """
    Validates that the input is a non-empty, finite 2D or 3D numeric CT array.
    """
    if arr is None:
        raise ValueError("CT input array cannot be None.")
    np_arr = np.asarray(arr)
    if np_arr.size == 0:
        raise ValueError("CT input array is empty.")
    if np_arr.ndim == 3 and np_arr.shape[2] in (3, 4) and np_arr.shape[0] > 16 and np_arr.shape[1] > 16:
        # Handle RGB/RGBA 2D image loaded as (H, W, 3/4)
        np_arr = cv2.cvtColor(np_arr.astype(np.uint8), cv2.COLOR_RGB2GRAY) if np_arr.shape[2] == 3 else cv2.cvtColor(np_arr.astype(np.uint8), cv2.COLOR_RGBA2GRAY)
    if np_arr.ndim not in (2, 3):
        raise ValueError(f"Expected a 2D slice or 3D volume, got shape {np_arr.shape} ({np_arr.ndim}D).")
    if min(np_arr.shape) < 8:
        raise ValueError(f"CT image/volume dimensions are too small: {np_arr.shape}.")
    np_float = np_arr.astype(np.float32, copy=True)
    if not np.all(np.isfinite(np_float)):
        np_float = np.nan_to_num(np_float, nan=0.0, posinf=float(np.nanmax(np_float[np.isfinite(np_float)])) if np.any(np.isfinite(np_float)) else 0.0, neginf=0.0)
    return np_float


def _detect_extension(filename: str) -> str:
    lower = filename.lower()
    if lower.endswith(".nii.gz"):
        return ".nii.gz"
    return os.path.splitext(lower)[1]


def load_2d_image(path_or_bytes: Union[str, bytes], filename: str = "image.png") -> CTData:
    """Loads a 2D PNG/JPG/TIFF/BMP image in read-only mode without modifying the file."""
    if isinstance(path_or_bytes, str):
        if not os.path.exists(path_or_bytes):
            raise FileNotFoundError(f"CT image file not found: {path_or_bytes}")
        raw = cv2.imread(path_or_bytes, cv2.IMREAD_UNCHANGED)
        fname = os.path.basename(path_or_bytes)
    else:
        buf = np.frombuffer(path_or_bytes, dtype=np.uint8)
        raw = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        fname = filename

    if raw is None:
        raise ValueError(f"Unable to decode CT image file '{fname}'. File may be corrupted or unsupported.")

    if raw.ndim == 3:
        if raw.shape[2] == 3:
            raw = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        elif raw.shape[2] == 4:
            raw = cv2.cvtColor(raw, cv2.COLOR_BGRA2GRAY)
        else:
            raw = raw[:, :, 0]

    arr = validate_ct_array(raw)
    is_hu = _infer_is_hu(arr)
    return CTData(
        array=arr,
        is_3d=False,
        is_hu=is_hu,
        spacing=None,
        metadata={
            "filename": fname,
            "format": _detect_extension(fname),
            "shape": arr.shape,
            "dtype": str(raw.dtype),
            "intensity_min": float(np.min(arr)),
            "intensity_max": float(np.max(arr)),
            "has_physical_spacing": False,
        },
    )


def load_dicom_file(path_or_bytes: Union[str, bytes], filename: str = "slice.dcm") -> CTData:
    """Loads a single DICOM CT file with true Hounsfield Unit rescaling and spacing."""
    if PYDICOM_AVAILABLE:
        if isinstance(path_or_bytes, str):
            if not os.path.exists(path_or_bytes):
                raise FileNotFoundError(f"DICOM file not found: {path_or_bytes}")
            ds = pydicom.dcmread(path_or_bytes)
            fname = os.path.basename(path_or_bytes)
        else:
            import io
            ds = pydicom.dcmread(io.BytesIO(path_or_bytes))
            fname = filename

        if not hasattr(ds, "pixel_array"):
            raise ValueError(f"DICOM file '{fname}' does not contain pixel data.")

        raw = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        hu_arr = raw * slope + intercept

        px_spacing = getattr(ds, "PixelSpacing", None)
        slice_thick = getattr(ds, "SliceThickness", None)

        if hu_arr.ndim == 3 and hu_arr.shape[0] > 1:
            is_3d = True
            sz = float(slice_thick) if slice_thick is not None else 1.0
            sy, sx = (float(px_spacing[0]), float(px_spacing[1])) if px_spacing is not None else (1.0, 1.0)
            spacing: Optional[Tuple[float, ...]] = (sz, sy, sx)
        else:
            if hu_arr.ndim == 3:
                hu_arr = hu_arr[0]
            is_3d = False
            spacing = (float(px_spacing[0]), float(px_spacing[1])) if px_spacing is not None else None

        arr = validate_ct_array(hu_arr)
        is_hu = _infer_is_hu(arr) or (intercept < 0 or slope != 1.0)

        return CTData(
            array=arr,
            is_3d=is_3d,
            is_hu=is_hu,
            spacing=spacing,
            metadata={
                "filename": fname,
                "format": "DICOM",
                "modality": str(getattr(ds, "Modality", "CT")),
                "shape": arr.shape,
                "rescale_slope": slope,
                "rescale_intercept": intercept,
                "intensity_min": float(np.min(arr)),
                "intensity_max": float(np.max(arr)),
                "has_physical_spacing": spacing is not None,
            },
        )

    if SITK_AVAILABLE:
        if isinstance(path_or_bytes, str):
            img = sitk.ReadImage(path_or_bytes)
            fname = os.path.basename(path_or_bytes)
        else:
            with tempfile.NamedTemporaryFile(suffix=".dcm", delete=False) as tmp:
                tmp.write(path_or_bytes)
                tmp_path = tmp.name
            try:
                img = sitk.ReadImage(tmp_path)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            fname = filename

        arr_raw = sitk.GetArrayFromImage(img).astype(np.float32)
        sitk_spacing = img.GetSpacing()  # (sx, sy, sz)
        if arr_raw.ndim == 3 and arr_raw.shape[0] == 1:
            arr_raw = arr_raw[0]
            is_3d = False
            spacing = (float(sitk_spacing[1]), float(sitk_spacing[0]))
        else:
            is_3d = arr_raw.ndim == 3
            spacing = (float(sitk_spacing[2]), float(sitk_spacing[1]), float(sitk_spacing[0])) if is_3d else (float(sitk_spacing[1]), float(sitk_spacing[0]))
        arr = validate_ct_array(arr_raw)
        return CTData(
            array=arr,
            is_3d=is_3d,
            is_hu=_infer_is_hu(arr),
            spacing=spacing,
            metadata={
                "filename": fname,
                "format": "DICOM (SimpleITK)",
                "shape": arr.shape,
                "intensity_min": float(np.min(arr)),
                "intensity_max": float(np.max(arr)),
                "has_physical_spacing": True,
            },
        )

    raise RuntimeError("Neither pydicom nor SimpleITK is installed to read DICOM files.")


def load_nifti_volume(path_or_bytes: Union[str, bytes], filename: str = "volume.nii.gz") -> CTData:
    """
    Loads a 3D (or 2D) NIfTI volume (.nii / .nii.gz) using NiBabel or SimpleITK.
    Standardizes array orientation to (Z, Y, X) for axial slicing and (sz, sy, sx) spacing.
    """
    ext = _detect_extension(filename if isinstance(path_or_bytes, bytes) else path_or_bytes)
    if ext not in SUPPORTED_NIFTI_EXTS:
        ext = ".nii.gz"

    if NIBABEL_AVAILABLE:
        if isinstance(path_or_bytes, str):
            if not os.path.exists(path_or_bytes):
                raise FileNotFoundError(f"NIfTI file not found: {path_or_bytes}")
            img = nib.load(path_or_bytes)
            fname = os.path.basename(path_or_bytes)
        else:
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                tmp.write(path_or_bytes)
                tmp_path = tmp.name
            try:
                img = nib.load(tmp_path)
                img = nib.as_closest_canonical(img)
                data_raw = np.asarray(img.get_fdata(dtype=np.float32))
                zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
                affine = np.array(img.affine, copy=True)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            fname = filename
        if isinstance(path_or_bytes, str):
            img = nib.as_closest_canonical(img)
            data_raw = np.asarray(img.get_fdata(dtype=np.float32))
            zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
            affine = np.array(img.affine, copy=True)

        if data_raw.ndim == 4:
            # Handle 4D volumes by taking the first volume cleanly
            data_raw = data_raw[:, :, :, 0]

        if data_raw.ndim == 3:
            # NiBabel canonical is (X, Y, Z) -> transpose to (Z, Y, X) for axial viewing
            arr_zyx = np.transpose(data_raw, (2, 1, 0))
            # Flip Y so anterior is up when rendered
            arr_zyx = np.flip(arr_zyx, axis=1)
            spacing = (
                zooms[2] if len(zooms) > 2 else 1.0,
                zooms[1] if len(zooms) > 1 else 1.0,
                zooms[0] if len(zooms) > 0 else 1.0,
            )
            is_3d = arr_zyx.shape[0] > 1
            if not is_3d:
                arr_out = arr_zyx[0]
                spacing_out: Optional[Tuple[float, ...]] = (spacing[1], spacing[2])
            else:
                arr_out = arr_zyx
                spacing_out = spacing
        elif data_raw.ndim == 2:
            arr_out = np.transpose(data_raw, (1, 0))
            is_3d = False
            spacing_out = (zooms[1], zooms[0]) if len(zooms) >= 2 else None
        else:
            raise ValueError(f"Unsupported NIfTI dimensionality: {data_raw.ndim}D.")

        arr = validate_ct_array(arr_out)
        return CTData(
            array=arr,
            is_3d=is_3d,
            is_hu=_infer_is_hu(arr),
            spacing=spacing_out,
            metadata={
                "filename": fname,
                "format": "NIfTI (NiBabel)",
                "shape": arr.shape,
                "affine": affine.tolist(),
                "intensity_min": float(np.min(arr)),
                "intensity_max": float(np.max(arr)),
                "has_physical_spacing": spacing_out is not None,
            },
        )

    if SITK_AVAILABLE:
        if isinstance(path_or_bytes, str):
            img = sitk.ReadImage(path_or_bytes)
            fname = os.path.basename(path_or_bytes)
        else:
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                tmp.write(path_or_bytes)
                tmp_path = tmp.name
            try:
                img = sitk.ReadImage(tmp_path)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            fname = filename

        arr_raw = sitk.GetArrayFromImage(img).astype(np.float32)  # (Z, Y, X)
        sp = img.GetSpacing()  # (sx, sy, sz)
        is_3d = arr_raw.ndim == 3 and arr_raw.shape[0] > 1
        if arr_raw.ndim == 3 and not is_3d:
            arr_raw = arr_raw[0]
            spacing_out = (float(sp[1]), float(sp[0]))
        elif is_3d:
            spacing_out = (float(sp[2]), float(sp[1]), float(sp[0]))
        else:
            spacing_out = (float(sp[1]), float(sp[0])) if len(sp) >= 2 else None

        arr = validate_ct_array(arr_raw)
        return CTData(
            array=arr,
            is_3d=is_3d,
            is_hu=_infer_is_hu(arr),
            spacing=spacing_out,
            metadata={
                "filename": fname,
                "format": "NIfTI (SimpleITK)",
                "shape": arr.shape,
                "intensity_min": float(np.min(arr)),
                "intensity_max": float(np.max(arr)),
                "has_physical_spacing": spacing_out is not None,
            },
        )

    raise RuntimeError("Neither nibabel nor SimpleITK is installed to read NIfTI files.")


def load_dicom_series_directory(directory: str) -> CTData:
    """Loads a 3D CT volume from a directory containing a DICOM series (via SimpleITK or pydicom fallback)."""
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"DICOM series directory not found: {directory}")

    if SITK_AVAILABLE:
        reader = sitk.ImageSeriesReader()
        series_ids = reader.GetGDCMSeriesIDs(directory)
        if not series_ids:
            raise ValueError(f"No valid DICOM series found in directory: {directory}")

        dicom_names = reader.GetGDCMSeriesFileNames(directory, series_ids[0])
        reader.SetFileNames(dicom_names)
        img = reader.Execute()

        arr_zyx = sitk.GetArrayFromImage(img).astype(np.float32)
        sp = img.GetSpacing()  # (sx, sy, sz)
        is_3d = arr_zyx.ndim == 3 and arr_zyx.shape[0] > 1
        if not is_3d and arr_zyx.ndim == 3:
            arr_zyx = arr_zyx[0]
            spacing: Tuple[float, ...] = (float(sp[1]), float(sp[0]))
        else:
            spacing = (float(sp[2]), float(sp[1]), float(sp[0]))

        arr = validate_ct_array(arr_zyx)
        return CTData(
            array=arr,
            is_3d=is_3d,
            is_hu=_infer_is_hu(arr),
            spacing=spacing,
            metadata={
                "filename": os.path.basename(os.path.normpath(directory)),
                "format": "DICOM Series (SimpleITK)",
                "num_slices": len(dicom_names),
                "shape": arr.shape,
                "intensity_min": float(np.min(arr)),
                "intensity_max": float(np.max(arr)),
                "has_physical_spacing": True,
            },
        )

    if PYDICOM_AVAILABLE:
        dcm_files = [
            os.path.join(directory, f)
            for f in sorted(os.listdir(directory))
            if os.path.splitext(f)[1].lower() in SUPPORTED_DICOM_EXTS or "." not in f
        ]
        slices = []
        for fp in dcm_files:
            if not os.path.isfile(fp):
                continue
            try:
                ds = pydicom.dcmread(fp)
                if hasattr(ds, "pixel_array"):
                    slices.append(ds)
            except Exception:
                continue
        if not slices:
            raise ValueError(f"No valid DICOM slices found in directory: {directory}")

        slices.sort(
            key=lambda s: float(s.ImagePositionPatient[2])
            if hasattr(s, "ImagePositionPatient")
            else float(getattr(s, "InstanceNumber", 0))
        )
        hu_slices = []
        for s in slices:
            slope = float(getattr(s, "RescaleSlope", 1.0))
            intercept = float(getattr(s, "RescaleIntercept", 0.0))
            hu_slices.append(s.pixel_array.astype(np.float32) * slope + intercept)

        arr_zyx = np.stack(hu_slices, axis=0) if len(hu_slices) > 1 else hu_slices[0]
        px_sp = getattr(slices[0], "PixelSpacing", [1.0, 1.0])
        if len(slices) > 1 and hasattr(slices[0], "ImagePositionPatient") and hasattr(slices[1], "ImagePositionPatient"):
            sz = abs(float(slices[1].ImagePositionPatient[2]) - float(slices[0].ImagePositionPatient[2]))
            if sz <= 0:
                sz = float(getattr(slices[0], "SliceThickness", 1.0))
        else:
            sz = float(getattr(slices[0], "SliceThickness", 1.0))

        is_3d = arr_zyx.ndim == 3 and arr_zyx.shape[0] > 1
        spacing_out: Tuple[float, ...] = (sz, float(px_sp[0]), float(px_sp[1])) if is_3d else (float(px_sp[0]), float(px_sp[1]))
        arr = validate_ct_array(arr_zyx)
        return CTData(
            array=arr,
            is_3d=is_3d,
            is_hu=_infer_is_hu(arr),
            spacing=spacing_out,
            metadata={
                "filename": os.path.basename(os.path.normpath(directory)),
                "format": "DICOM Series (pydicom)",
                "num_slices": len(slices),
                "shape": arr.shape,
                "intensity_min": float(np.min(arr)),
                "intensity_max": float(np.max(arr)),
                "has_physical_spacing": True,
            },
        )

    raise RuntimeError("SimpleITK or pydicom is required to load 3D DICOM series directories.")


def load_ct_input(source: Union[str, bytes, np.ndarray], filename: Optional[str] = None) -> CTData:
    """
    Unified entry point for loading 2D or 3D CT inputs safely without modifying source files.
    """
    if isinstance(source, np.ndarray):
        arr = validate_ct_array(source)
        return CTData(
            array=arr,
            is_3d=(arr.ndim == 3),
            is_hu=_infer_is_hu(arr),
            spacing=None,
            metadata={
                "filename": filename or "in_memory_array",
                "format": "numpy",
                "shape": arr.shape,
                "intensity_min": float(np.min(arr)),
                "intensity_max": float(np.max(arr)),
                "has_physical_spacing": False,
            },
        )

    if isinstance(source, str):
        if os.path.isdir(source):
            return load_dicom_series_directory(source)
        fname = filename or os.path.basename(source)
        ext = _detect_extension(source)
    elif isinstance(source, (bytes, bytearray)):
        if not filename:
            raise ValueError("Filename must be provided when loading CT data from raw bytes.")
        fname = filename
        ext = _detect_extension(filename)
        source = bytes(source)
    else:
        raise TypeError(f"Unsupported CT input source type: {type(source).__name__}")

    if ext in SUPPORTED_2D_EXTS:
        return load_2d_image(source, filename=fname)
    if ext in SUPPORTED_DICOM_EXTS:
        return load_dicom_file(source, filename=fname)
    if ext in SUPPORTED_NIFTI_EXTS:
        return load_nifti_volume(source, filename=fname)

    raise ValueError(
        f"Unsupported CT format '{ext}'. Supported formats: PNG, JPG, TIFF, BMP, DICOM (.dcm), NIfTI (.nii, .nii.gz)."
    )
