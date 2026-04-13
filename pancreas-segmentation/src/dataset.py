"""
Dataset loading, preprocessing, and patch extraction for NIH Pancreas-CT.

Dataset structure expected:
    /Pancreas-CT/Pancreas-CT/<PATIENT_ID>/**/*.dcm
    /TCIA_pancreas_labels-02-05-2017/TCIA_pancreas_labels-02-05-2017/label<NUM>.nii
"""

import os
import numpy as np
import nibabel as nib
import pydicom
from glob import glob
from tqdm import tqdm
from scipy.ndimage import zoom, rotate, shift


# ─── Paths ────────────────────────────────────────────────────────────────────

BASE_PATH         = '/kaggle/input/pancreas-ct'
PANCREAS_CT_PATH  = os.path.join(BASE_PATH, 'Pancreas-CT')
NESTED_PATH       = os.path.join(PANCREAS_CT_PATH, 'Pancreas-CT')
LABELS_PATH       = os.path.join(BASE_PATH, 'TCIA_pancreas_labels-02-05-2017')


# ─── Mapping ──────────────────────────────────────────────────────────────────

def get_patient_id_mapping(metadata):
    """
    Create a mapping between patient IDs and their NIfTI label files.

    Args:
        metadata : pandas DataFrame with a 'Data Description URI' column

    Returns:
        dict mapping patient_id -> label_file_path
    """
    patient_ids = metadata['Data Description URI'].tolist()
    label_files = sorted(glob(os.path.join(
        LABELS_PATH, "TCIA_pancreas_labels-02-05-2017", "*.nii"
    )))

    mapping = {}
    for patient_id in patient_ids:
        num = patient_id.split('_')[1]
        match = [f for f in label_files if f"label{num}.nii" in f]
        if match:
            mapping[patient_id] = match[0]

    print(f"Found mappings for {len(mapping)} patients out of {len(patient_ids)}")
    return mapping


# ─── Volume loading ───────────────────────────────────────────────────────────

def load_patient_volume(patient_id):
    """
    Load DICOM slices for a patient and stack them into a 3D volume.
    Converts pixel values to Hounsfield Units (HU).

    Args:
        patient_id : string, e.g. 'PANCREAS_0001'

    Returns:
        numpy array of shape (H, W, D) in HU
    """
    patient_dir = os.path.join(PANCREAS_CT_PATH, "Pancreas-CT", patient_id)

    dicom_files = []
    for root, _, files in os.walk(patient_dir):
        dicom_files.extend([
            os.path.join(root, f) for f in files if f.endswith('.dcm')
        ])

    # Sort by InstanceNumber to preserve anatomical order
    dicom_files = sorted(dicom_files, key=lambda x: pydicom.dcmread(x).InstanceNumber)
    slices = [pydicom.dcmread(f) for f in dicom_files]

    volume = np.stack([s.pixel_array for s in slices], axis=-1)

    # Convert to HU
    if hasattr(slices[0], 'RescaleIntercept') and hasattr(slices[0], 'RescaleSlope'):
        volume = volume * slices[0].RescaleSlope + slices[0].RescaleIntercept

    return volume


def load_label_volume(label_file):
    """
    Load a NIfTI label mask.

    Args:
        label_file : path to .nii file

    Returns:
        numpy array of shape (H, W, D)
    """
    return nib.load(label_file).get_fdata()


# ─── Preprocessing ────────────────────────────────────────────────────────────

def preprocess_volume(volume, window_min=-125, window_max=275):
    """
    Apply soft-tissue CT windowing and normalize to [0, 1].

    Args:
        volume     : 3D numpy array in HU
        window_min : lower HU bound (default -125, soft tissue)
        window_max : upper HU bound (default 275, soft tissue)

    Returns:
        Normalized 3D array in [0, 1]
    """
    volume = np.clip(volume, window_min, window_max)
    volume = (volume - window_min) / (window_max - window_min)
    return volume


# ─── Augmentation ─────────────────────────────────────────────────────────────

def augment_data_3d(image, mask, zoom_range=(0.8, 1.2), rotate_range=15, shift_range=20):
    """
    Apply random 3D augmentation: zoom, rotation (z-axis), translation.

    Args:
        image        : 3D numpy array
        mask         : 3D binary numpy array
        zoom_range   : (min, max) zoom factor
        rotate_range : max rotation angle in degrees
        shift_range  : max voxel shift

    Returns:
        (augmented_image, augmented_mask)
    """
    zoom_factor   = np.random.uniform(zoom_range[0], zoom_range[1], 3)
    rotate_angle  = np.random.uniform(-rotate_range, rotate_range)
    shift_factor  = np.random.uniform(-shift_range, shift_range, 3)

    aug_image = zoom(image, zoom_factor, order=1, mode='nearest')
    aug_mask  = zoom(mask,  zoom_factor, order=0, mode='nearest')

    aug_image = rotate(aug_image, rotate_angle, axes=(0, 1), reshape=False, order=1, mode='nearest')
    aug_mask  = rotate(aug_mask,  rotate_angle, axes=(0, 1), reshape=False, order=0, mode='nearest')

    aug_image = shift(aug_image, shift_factor, order=1, mode='nearest')
    aug_mask  = shift(aug_mask,  shift_factor, order=0, mode='nearest')

    aug_mask = (aug_mask > 0.5).astype(np.float32)
    return aug_image, aug_mask


# ─── Patch extraction ─────────────────────────────────────────────────────────

def create_patches(volume, mask, patch_size=(128, 128, 16),
                   overlap=0.5, min_pancreas_percent=0.05):
    """
    Extract overlapping 3D patches, keeping only those with sufficient pancreas.

    Args:
        volume               : 3D preprocessed volume
        mask                 : 3D binary mask
        patch_size           : (H, W, D) patch dimensions
        overlap              : fractional overlap between patches
        min_pancreas_percent : minimum fraction of pancreas voxels required

    Returns:
        patches       : array of shape (N, H, W, D)
        patch_masks   : array of shape (N, H, W, D)
        patch_locations : list of (y, x, z) top-left corners
    """
    h, w, d = volume.shape
    ph, pw, pd = patch_size
    sh = int(ph * (1 - overlap))
    sw = int(pw * (1 - overlap))
    sd = int(pd * (1 - overlap))

    patches, patch_masks, patch_locations = [], [], []

    for z in range(0, d - pd + 1, sd):
        for y in range(0, h - ph + 1, sh):
            for x in range(0, w - pw + 1, sw):
                patch      = volume[y:y+ph, x:x+pw, z:z+pd]
                patch_mask = mask[y:y+ph,   x:x+pw, z:z+pd]

                if np.sum(patch_mask > 0) / patch_mask.size >= min_pancreas_percent:
                    patches.append(patch)
                    patch_masks.append(patch_mask)
                    patch_locations.append((y, x, z))

    return np.array(patches), np.array(patch_masks), patch_locations


# ─── Full dataset loader ──────────────────────────────────────────────────────

def load_dataset(patient_mapping, num_patients=None, patch_size=(128, 128, 16),
                 augment=False, num_augmentations=3):
    """
    Load, preprocess, and patch the full dataset.

    Args:
        patient_mapping   : dict mapping patient_id -> label_file
        num_patients      : number of patients to load (None = all)
        patch_size        : 3D patch dimensions
        augment           : whether to apply data augmentation
        num_augmentations : number of augmented copies per volume

    Returns:
        X : array of shape (N, H, W, D, 1) — CT patches
        y : array of shape (N, H, W, D, 1) — mask patches
    """
    if num_patients is None:
        num_patients = len(patient_mapping)

    patient_ids  = list(patient_mapping.keys())[:num_patients]
    all_patches  = []
    all_masks    = []

    for patient_id in tqdm(patient_ids, desc="Loading patients"):
        try:
            volume = load_patient_volume(patient_id)
            label  = load_label_volume(patient_mapping[patient_id])

            volume = preprocess_volume(volume)
            label  = (label > 0).astype(np.float32)

            patches, masks, _ = create_patches(volume, label, patch_size=patch_size)
            all_patches.extend(patches)
            all_masks.extend(masks)

            if augment and len(patches) > 0:
                for _ in range(num_augmentations):
                    aug_vol, aug_mask = augment_data_3d(volume, label)
                    aug_p, aug_m, _   = create_patches(aug_vol, aug_mask, patch_size=patch_size)
                    all_patches.extend(aug_p)
                    all_masks.extend(aug_m)

        except Exception as e:
            print(f"Error processing {patient_id}: {e}")
            continue

    X = np.expand_dims(np.array(all_patches), axis=-1)
    y = np.expand_dims(np.array(all_masks),   axis=-1)

    print(f"Dataset ready: X={X.shape}, y={y.shape}")
    return X, y
