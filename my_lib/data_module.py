import json
import math
import os
import random
import shutil
from datetime import datetime

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


# =============================================================================
# Color Normalization (Macenko & Reinhard)
# =============================================================================


class MacenkoNormalizer:
    """
    Macenko stain normalization for H&E histopathology images.
    
    Reference: Macenko et al. "A method for normalizing histology slides for 
    quantitative analysis", 2009
    
    This method:
    1. Converts RGB to optical density (OD) space
    2. Separates H&E stains using SVD in OD space
    3. Normalizes stain concentrations to match a reference image
    4. Reconstructs RGB image from normalized stains
    """
    
    def __init__(self, target_concentrations=None, target_stains=None):
        """
        Args:
            target_concentrations: Target stain concentrations (HxW, 2)
            target_stains: Target stain vectors (2x3 matrix)
        """
        # Default target values (from a reference H&E image)
        if target_stains is None:
            self.target_stains = np.array([
                [0.5626, 0.2159, 0.7201],  # Hematoxylin
                [0.7201, 0.8012, 0.0895]   # Eosin
            ])
        else:
            self.target_stains = target_stains
            
        if target_concentrations is None:
            self.target_concentrations = np.array([[1.0, 1.0]])
        else:
            self.target_concentrations = target_concentrations
    
    def normalize(self, img, luminosity_threshold=0.8):
        """
        Normalize an H&E image using Macenko method.
        
        Args:
            img: RGB image (numpy array, uint8, HxWx3)
            luminosity_threshold: Threshold for tissue detection (default: 0.8)
            
        Returns:
            Normalized RGB image (uint8, HxWx3)
        """
        # Convert to float [0, 1]
        img = img.astype(np.float32) / 255.0
        
        # Reshape to pixels x channels
        h, w, c = img.shape
        img_flat = img.reshape(-1, 3)
        
        # Remove background (bright pixels)
        luminosity = np.sqrt(np.sum(img_flat ** 2, axis=1))
        tissue_mask = luminosity < luminosity_threshold
        img_tissue = img_flat[tissue_mask]
        
        if len(img_tissue) < 100:  # Not enough tissue pixels
            return (img * 255).astype(np.uint8)
        
        # Convert to optical density (OD)
        OD = -np.log(img_tissue + 1e-6)
        
        # Remove transparent pixels (low OD)
        OD_threshold = 0.15
        OD_mask = np.all(OD > OD_threshold, axis=1)
        OD_tissue = OD[OD_mask]
        
        if len(OD_tissue) < 100:
            return (img * 255).astype(np.uint8)
        
        # Compute eigenvectors (stain directions) using SVD
        try:
            U, s, Vt = np.linalg.svd(OD_tissue.T, full_matrices=False)
            # U contains the stain directions (3 x num_components)
            # We need the first 2 stain directions
            stain_directions = U[:, :2]  # Shape: (3, 2)
            
            # Project onto first 2 principal components
            proj = np.dot(OD_tissue, stain_directions)  # (n_pixels, 3) @ (3, 2) = (n_pixels, 2)
            
            # Find robust extremes (angle-based)
            angles = np.arctan2(proj[:, 1], proj[:, 0])
            min_angle_idx = np.percentile(angles, 1)
            max_angle_idx = np.percentile(angles, 99)
            
            min_vec = OD_tissue[np.argmin(np.abs(angles - min_angle_idx))]
            max_vec = OD_tissue[np.argmin(np.abs(angles - max_angle_idx))]
            
            # Normalize stain vectors
            stain_matrix = np.array([min_vec, max_vec])
            stain_matrix = stain_matrix / np.linalg.norm(stain_matrix, axis=1, keepdims=True)
            
            # Ensure H is first (more robust)
            if stain_matrix[0, 0] < stain_matrix[1, 0]:
                stain_matrix = stain_matrix[[1, 0], :]
            
        except np.linalg.LinAlgError:
            return (img * 255).astype(np.uint8)
        
        # Calculate concentrations
        concentrations = np.linalg.lstsq(stain_matrix.T, OD.T, rcond=None)[0].T
        
        # Normalize concentrations
        max_concentrations = np.percentile(concentrations, 99, axis=0)
        max_concentrations[max_concentrations == 0] = 1.0
        concentrations = concentrations / max_concentrations
        
        # Apply target stain matrix and concentrations
        OD_normalized = np.dot(concentrations, self.target_stains)
        
        # Convert back to RGB
        img_normalized = np.exp(-OD_normalized)
        img_normalized = np.clip(img_normalized, 0, 1)
        
        # Reconstruct full image
        result = np.ones((h * w, 3))
        result[tissue_mask] = img_normalized
        result = result.reshape(h, w, 3)
        
        return (result * 255).astype(np.uint8)


class ReinhardNormalizer:
    """
    Reinhard color normalization for histopathology images.
    
    Reference: Reinhard et al. "Color transfer between images", 2001
    
    This method:
    1. Converts RGB to LAB color space
    2. Normalizes mean and std of each channel to match reference
    3. Converts back to RGB
    """
    
    def __init__(self, target_means=None, target_stds=None):
        """
        Args:
            target_means: Target LAB means [L, A, B] (default: typical H&E)
            target_stds: Target LAB stds [L, A, B] (default: typical H&E)
        """
        # Default target statistics (from reference H&E images)
        if target_means is None:
            self.target_means = np.array([70.0, 0.0, 0.0])
        else:
            self.target_means = np.array(target_means)
            
        if target_stds is None:
            self.target_stds = np.array([10.0, 10.0, 10.0])
        else:
            self.target_stds = np.array(target_stds)
    
    def normalize(self, img):
        """
        Normalize an image using Reinhard method.
        
        Args:
            img: RGB image (numpy array, uint8, HxWx3)
            
        Returns:
            Normalized RGB image (uint8, HxWx3)
        """
        # Convert to LAB
        img_lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
        
        # Calculate statistics
        img_means = np.mean(img_lab, axis=(0, 1))
        img_stds = np.std(img_lab, axis=(0, 1))
        
        # Avoid division by zero
        img_stds[img_stds == 0] = 1.0
        
        # Normalize
        img_normalized = (img_lab - img_means) / img_stds
        img_normalized = img_normalized * self.target_stds + self.target_means
        
        # Clip to valid LAB range
        img_normalized = np.clip(img_normalized, 0, 255).astype(np.uint8)
        
        # Convert back to RGB
        img_rgb = cv2.cvtColor(img_normalized, cv2.COLOR_LAB2RGB)
        
        return img_rgb


class StainNormalizationTransform(A.ImageOnlyTransform):
    """
    Albumentations-compatible transform for stain normalization.
    
    Can use either Macenko or Reinhard method.
    """
    
    def __init__(self, method='macenko', always_apply=False, p=1.0):
        """
        Args:
            method: 'macenko' or 'reinhard'
            always_apply: Always apply transform
            p: Probability of applying transform
        """
        super(StainNormalizationTransform, self).__init__(always_apply, p)
        
        if method == 'macenko':
            self.normalizer = MacenkoNormalizer()
        elif method == 'reinhard':
            self.normalizer = ReinhardNormalizer()
        else:
            raise ValueError(f"Unknown method: {method}. Use 'macenko' or 'reinhard'")
        
        self.method = method
    
    def apply(self, img, **params):
        """Apply stain normalization to image."""
        return self.normalizer.normalize(img)


def split_export_and_grid_labeled(input_dir, output_root="data/final_dataset_split"):
    """
    Classifies images into three categories based on color analysis and exports them.
    
    This function:
    1. Analyzes each image in the input directory using HSV color thresholds
    2. Classifies images as "clean_imgs", "shreks" (problematic greenish/brown images), 
       or "blobs" (neon green artifacts)
    3. Copies classified images to separate output directories
    4. Generates visual grid overlays with image IDs for manual review
    5. Exports a JSON report with all classifications
    
    Color detection uses HSV ranges:
    - Neon blobs: Bright green (H: 35-90, S: 100-255, V: 100-255)
    - Swamp shrek: Muddy green (H: 25-100, S: 30-255, V: 20-255)
    - Sunset shrek: Orange-brown (H: 15-35, S: 50-255, V: 50-255)
    
    Args:
        input_dir: Path to folder containing images to classify
        output_root: Path where classified images and grids will be saved (default: "data/final_dataset_split")
    
    Returns:
        None (output saved to disk)
    """
    # 1. Setup Data Structures
    categories = {"clean_imgs": [], "shreks": [], "blobs": []}
    json_report = {"clean_imgs": [], "shreks": [], "blobs": []}

    for cat in categories:
        os.makedirs(os.path.join(output_root, cat), exist_ok=True)

    print(f"Scanning {input_dir}...")

    files = [
        f
        for f in os.listdir(input_dir)
        if f.lower().endswith((".jpg", ".png", ".jpeg"))
        and not f.lower().startswith("mask")
    ]

    for filename in files:
        filepath = os.path.join(input_dir, filename)
        img = cv2.imread(filepath)
        if img is None:
            continue

        h, w = img.shape[:2]
        total_pixels = h * w
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # --- MASKS ---
        # 1. Neon Blob
        lower_neon = np.array([35, 100, 100])
        upper_neon = np.array([90, 255, 255])
        mask_neon = cv2.inRange(hsv, lower_neon, upper_neon)

        # 2. Swamp Shrek
        lower_swamp = np.array([25, 30, 20])
        upper_swamp = np.array([100, 255, 255])
        mask_swamp = cv2.inRange(hsv, lower_swamp, upper_swamp)

        # 3. Sunset Shrek
        lower_sunset = np.array([15, 50, 50])
        upper_sunset = np.array([35, 255, 255])
        mask_sunset = cv2.inRange(hsv, lower_sunset, upper_sunset)

        # --- RATIOS ---
        neon_ratio = cv2.countNonZero(mask_neon) / total_pixels
        swamp_ratio = cv2.countNonZero(mask_swamp) / total_pixels
        sunset_ratio = cv2.countNonZero(mask_sunset) / total_pixels

        # --- CLASSIFICATION ---
        target_cat = "clean_imgs"

        if neon_ratio > 0.005:
            target_cat = "blobs"
        elif swamp_ratio > 0.01 or sunset_ratio > 0.01:
            target_cat = "shreks"

        categories[target_cat].append(filepath)
        json_report[target_cat].append(filename)
        shutil.copy2(filepath, os.path.join(output_root, target_cat, filename))

    # --- EXPORT JSON ---
    json_path = os.path.join(output_root, "classification_report.json")
    with open(json_path, "w") as f:
        json.dump(json_report, f, indent=4)
    print(f"\n[JSON] Exported file list to: {json_path}")

    # --- GENERATE LABELED GRIDS ---
    print("--- Generating Visual Grids with ID Labels ---")
    BATCH_SIZE = 25

    def save_grid_with_labels(paths, out_name):
        canvas = np.zeros((1500, 1500, 3), dtype=np.uint8)

        for i, p in enumerate(paths[:25]):
            im = cv2.imread(p)
            if im is None:
                continue
            im = cv2.resize(im, (300, 300))

            # --- EXTRACT ID FROM FILENAME ---
            filename = os.path.basename(p)
            # Removes extension (e.g. "image_123.jpg" -> "image_123")
            text_id = os.path.splitext(filename)[0]

            # --- DRAW TEXT ---
            # Font settings
            font = cv2.FONT_HERSHEY_SIMPLEX
            # Scale down if ID is very long
            scale = 0.7 if len(text_id) > 10 else 1.0
            thick = 2
            pos = (10, 40)

            # Black Outline
            cv2.putText(im, text_id, pos, font, scale, (0, 0, 0), thick + 2)
            # White Text
            cv2.putText(im, text_id, pos, font, scale, (255, 255, 255), thick)

            # Paste
            r, c = i // 5, i % 5
            canvas[r * 300 : (r + 1) * 300, c * 300 : (c + 1) * 300] = im

        cv2.imwrite(out_name, canvas)

    for cat, paths in categories.items():
        if not paths:
            continue
        num_grids = math.ceil(len(paths) / BATCH_SIZE)
        for i in range(num_grids):
            batch_paths = paths[i * BATCH_SIZE : (i + 1) * BATCH_SIZE]

            save_grid_with_labels(
                batch_paths, os.path.join(output_root, cat, f"grid_{i:03d}.jpg")
            )

    print(f"Done! All results in '{output_root}'")


def make_split(train_ds, val_pct):
    """
    Performs stratified train-validation split on a dataset.
    
    Uses StratifiedShuffleSplit to ensure that the class distribution is preserved
    in both train and validation sets. This is important for imbalanced datasets.
    
    Args:
        train_ds: PyTorch Dataset object with 'targets' or 'labels' attribute
        val_pct: Validation percentage (e.g., 0.2 for 20%)
    
    Returns:
        Tuple of (train_subset, val_subset) as PyTorch Subset objects
    
    Raises:
        AttributeError: If dataset doesn't have 'targets' or 'labels' attribute
    """
    # Extract targets/labels from the dataset
    if hasattr(train_ds, "targets"):
        targets = train_ds.targets
    elif hasattr(train_ds, "labels"):
        targets = train_ds.labels
    else:
        raise AttributeError(
            "Dataset must have 'targets' or 'labels' attribute for stratified split."
        )

    indices = list(range(len(train_ds)))
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_pct, random_state=42)
    train_idx, val_idx = next(sss.split(indices, targets))
    train_subset = torch.utils.data.Subset(train_ds, train_idx)
    val_subset = torch.utils.data.Subset(train_ds, val_idx)
    return train_subset, val_subset


def make_loader(ds, batch_size, shuffle, drop_last):
    """
    Creates an optimized PyTorch DataLoader with performance configurations.
    
    Automatically configures the number of worker processes based on CPU availability
    and enables GPU memory pinning for faster data transfer.
    
    Args:
        ds: PyTorch Dataset or Subset to load
        batch_size: Number of samples per batch
        shuffle: Whether to shuffle data (usually True for training)
        drop_last: Whether to drop incomplete final batch
    
    Returns:
        DataLoader object with optimized settings
    """
    
    # Determine optimal number of workers (0 for Windows, CPU count for Unix)
    import os
    num_workers = 0 if os.name == 'nt' else min(4, os.cpu_count() or 1)

    # Create DataLoader with performance optimizations
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=True,  # Faster GPU transfer
        prefetch_factor=4,  # Load 4 batches ahead
    )


# =============================================================================
# Custom Dataset with Albumentations
# =============================================================================


class FilteredImageDataset(Dataset):
    """
    Custom PyTorch Dataset for loading and preprocessing histopathology images.
    
    This dataset:
    1. Filters out problematic "shrek" images based on a JSON classification report
    2. Removes black borders/padding from images using contour detection
    3. Applies optional caccola overlay augmentation (Shrek cutout) for training
    4. Applies Albumentations transforms (resize, normalize, tensorize)
    5. Provides stratified splitting by returning targets for class preservation
    
    Usage:
        dataset = FilteredImageDataset(
            data_dir='data/train_data',
            labels_csv='data/train_labels.csv',
            classification_json='classification_report.json',
            transform=train_transform,
            exclude_shreks=True
        )
    """

    def __init__(
        self,
        data_dir: str,
        labels_csv: str,
        classification_json: str = None,
        transform=None,
        exclude_shreks: bool = True,
        exclude_caccolas: bool = False,
        caccola_overlay: "CaccolaOverlay" = None,
        blob_filenames: set = None,
        skip_crop_borders: bool = False,
    ):
        """
        Args:
            data_dir: Path to the folder containing images (e.g., 'data/train_data')
            labels_csv: Path to the labels CSV file (e.g., 'data/train_labels.csv')
            classification_json: Path to the JSON with shrek/blob/clean classification
            transform: Albumentations transform to apply
            exclude_shreks: Whether to exclude shrek images from the dataset
            exclude_caccolas: Whether to exclude caccola/blob images from the dataset
            caccola_overlay: CaccolaOverlay instance for augmentation (applied before transform)
            blob_filenames: Set of filenames to skip caccola augmentation
            skip_crop_borders: If True, skips border cropping (for preprocessed data)
        """
        self.data_dir = data_dir
        self.transform = transform
        self.caccola_overlay = caccola_overlay
        self.blob_filenames = blob_filenames or set()
        self.skip_crop_borders = skip_crop_borders

        # Load labels
        labels_df = pd.read_csv(labels_csv)

        # Create label encoding
        unique_labels = sorted(labels_df["label"].unique())
        self.label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
        self.idx_to_label = {idx: label for label, idx in self.label_to_idx.items()}
        self.num_classes = len(unique_labels)

        # Filter out shreks and/or caccolas if requested
        exclude_set = set()
        if classification_json and os.path.exists(classification_json):
            with open(classification_json, "r") as f:
                classification = json.load(f)
            
            if exclude_shreks:
                shreks = set(classification.get("shreks", []))
                exclude_set.update(shreks)
                print(f"Excluding {len(shreks)} shrek images from dataset")
            
            if exclude_caccolas:
                caccolas = set(classification.get("blobs", []))
                exclude_set.update(caccolas)
                print(f"Excluding {len(caccolas)} caccola/blob images from dataset")

        # Build filtered samples list
        self.samples = []
        for _, row in labels_df.iterrows():
            filename = row["sample_index"]
            if filename not in exclude_set:
                img_path = os.path.join(data_dir, filename)
                if os.path.exists(img_path):
                    label_idx = self.label_to_idx[row["label"]]
                    self.samples.append((img_path, label_idx))

        print(
            f"Dataset created with {len(self.samples)} samples ({self.num_classes} classes)"
        )
        print(f"Classes: {self.label_to_idx}")

    def __len__(self):
        """Returns the total number of samples in the dataset."""
        return len(self.samples)

    def __getitem__(self, idx):
        """
        Loads a single image and applies preprocessing pipeline.
        
        Pipeline:
        1. Load image from disk (BGR format)
        2. Remove black borders using contour detection
        3. Convert to RGB
        4. Apply caccola overlay if enabled (not for blob images)
        5. Apply albumentations transforms
        
        Args:
            idx: Index of sample to load
        
        Returns:
            Tuple of (image_tensor, label_index)
        """
        img_path, label = self.samples[idx]
        filename = os.path.basename(img_path)

        # Load image with OpenCV (BGR)
        image = cv2.imread(img_path)

        # Remove black borders (skip if data is preprocessed)
        if not self.skip_crop_borders:
            image = self._crop_black_borders(image, tol=10)

        # Convert to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Apply caccola overlay (skip for blob images)
        if self.caccola_overlay is not None and filename not in self.blob_filenames:
            image = self.caccola_overlay.apply(image)

        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed["image"]

        return image, label

    def _crop_black_borders(self, img, tol=10):
        """
        Removes black padding/gradients by finding the bounding box of non-black pixels.
        Returns the cropped image (in-memory, no file saving).
        """
        if img is None:
            return img

        # Convert to grayscale and threshold
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, tol, 255, cv2.THRESH_BINARY)

        # Find contours of the non-black content
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            # Find the largest contour
            c = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)

            # Sanity check: If crop is too small, return original
            if w > 50 and h > 50:
                return img[y : y + h, x : x + w]

        # Return original if no valid crop found
        return img

    @property
    def targets(self):
        """
        Returns list of all labels in the dataset for stratified splitting.
        
        Used by StratifiedShuffleSplit to ensure class distribution is preserved
        when splitting into train/validation sets.
        
        Returns:
            List of label indices for each sample
        """
        return [label for _, label in self.samples]


# =============================================================================
# Custom Caccola Overlay Transform
# =============================================================================


class CaccolaOverlay:
    """
    Data augmentation class that overlays Shrek cutout ("caccola") on images.
    
    This simulates the Shrek artifacts that appear in some histopathology images
    by randomly placing, rotating, and scaling the caccola.png image with alpha blending.
    
    This augmentation helps the model become robust to these artifacts by training
    on images that contain them deliberately.
    
    Key features:
    - Loads RGBA PNG image (caccola.png must have transparency)
    - Randomly scales (0.1x to 0.3x of image size by default)
    - Randomly rotates (0-360 degrees)
    - Randomly positions (ensuring partial visibility)
    - Uses alpha blending for natural appearance
    - Probability control to enable/disable per-sample
    
    Usage:
        overlay = CaccolaOverlay(caccola_path='caccola.png', p=0.5)
        augmented_image = overlay.apply(image_numpy)
    """

    def __init__(
        self,
        caccola_path: str = "caccola.png",
        scale_range: tuple = (0.1, 0.3),
        p: float = 0.5,
    ):
        """
        Args:
            caccola_path: Path to the caccola.png file (RGBA image)
            scale_range: (min, max) scale factor relative to image size
            p: Probability of applying the transform
        """
        self.caccola_path = caccola_path
        self.scale_range = scale_range
        self.p = p

        # Load caccola image with alpha channel
        self.caccola = None
        if os.path.exists(caccola_path):
            self.caccola = cv2.imread(caccola_path, cv2.IMREAD_UNCHANGED)
            if self.caccola is not None and self.caccola.shape[2] == 4:
                # Convert BGR to RGB, keep alpha
                self.caccola = cv2.cvtColor(self.caccola, cv2.COLOR_BGRA2RGBA)
            print(f"Loaded caccola overlay from {caccola_path}")
        else:
            print(f"Warning: caccola.png not found at {caccola_path}")

    def apply(self, img: np.ndarray) -> np.ndarray:
        """
        Apply the caccola overlay augmentation to a single image.
        
        Process:
        1. Randomly decide whether to apply based on probability p
        2. Resize caccola to random scale factor
        3. Rotate by random angle (0-360 degrees)
        4. Randomly position on image (partially off-canvas allowed)
        5. Alpha blend the rotated, positioned caccola with the original image
        
        Args:
            img: Input image as numpy array (RGB format, H x W x 3)
        
        Returns:
            Augmented image with overlaid caccola (same shape/dtype as input)
        """
        if self.caccola is None:
            return img

        if random.random() > self.p:
            return img

        img_h, img_w = img.shape[:2]
        caccola_h, caccola_w = self.caccola.shape[:2]

        # Random scale
        scale = random.uniform(*self.scale_range)
        target_size = int(min(img_h, img_w) * scale)

        # Maintain aspect ratio
        aspect = caccola_w / caccola_h
        if aspect > 1:
            new_w = target_size
            new_h = int(target_size / aspect)
        else:
            new_h = target_size
            new_w = int(target_size * aspect)

        # Ensure minimum size
        new_w = max(10, new_w)
        new_h = max(10, new_h)

        # Resize caccola
        caccola_resized = cv2.resize(
            self.caccola, (new_w, new_h), interpolation=cv2.INTER_AREA
        )

        # Random rotation
        angle = random.uniform(0, 360)
        center = (new_w // 2, new_h // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

        # Calculate new bounding box size after rotation
        cos = abs(rotation_matrix[0, 0])
        sin = abs(rotation_matrix[0, 1])
        new_w_rot = int(new_h * sin + new_w * cos)
        new_h_rot = int(new_h * cos + new_w * sin)

        # Adjust rotation matrix for new size
        rotation_matrix[0, 2] += (new_w_rot - new_w) / 2
        rotation_matrix[1, 2] += (new_h_rot - new_h) / 2

        # Rotate with transparent background
        caccola_rotated = cv2.warpAffine(
            caccola_resized,
            rotation_matrix,
            (new_w_rot, new_h_rot),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )

        rot_h, rot_w = caccola_rotated.shape[:2]

        # Random position (ensure it's at least partially visible)
        max_x = img_w - rot_w // 2
        max_y = img_h - rot_h // 2
        min_x = -rot_w // 2
        min_y = -rot_h // 2

        x = random.randint(min_x, max(min_x, max_x))
        y = random.randint(min_y, max(min_y, max_y))

        # Overlay with alpha blending
        img_result = img.copy()

        # Calculate overlap region
        x1_img = max(0, x)
        y1_img = max(0, y)
        x2_img = min(img_w, x + rot_w)
        y2_img = min(img_h, y + rot_h)

        x1_cac = max(0, -x)
        y1_cac = max(0, -y)
        x2_cac = x1_cac + (x2_img - x1_img)
        y2_cac = y1_cac + (y2_img - y1_img)

        if x2_img > x1_img and y2_img > y1_img:
            # Extract regions
            roi = img_result[y1_img:y2_img, x1_img:x2_img]
            caccola_region = caccola_rotated[y1_cac:y2_cac, x1_cac:x2_cac]

            # Alpha blending
            if caccola_region.shape[2] == 4:
                alpha = caccola_region[:, :, 3:4] / 255.0
                rgb = caccola_region[:, :, :3]

                blended = (1 - alpha) * roi + alpha * rgb
                img_result[y1_img:y2_img, x1_img:x2_img] = blended.astype(np.uint8)

        return img_result


# =============================================================================
# Transform Definitions
# =============================================================================


def get_train_transforms(
    img_size: int = 512,
    mean: list = None,
    std: list = None,
    stain_normalization: str = None,
    local: bool = False,
):
    """
    Create Albumentations transform pipeline for training data.
    
    OPTIMIZED: Reduced augmentations from 17+ to 6 essential transforms.
    Removed expensive operations: ElasticTransform, CLAHE, ISO noise, etc.
    
    Transform pipeline:
    1. Resize: Scale to img_size x img_size (enforces consistency)
    2. [Optional] Stain normalization (only if local=True)
    3. Essential augmentations (flips, rotation, color, noise)
    4. Normalize: Standardize using ImageNet or custom mean/std
    5. ToTensorV2: Convert to PyTorch tensor (CHW format, 0-1 range)
    
    Args:
        img_size: Target image size in pixels (creates square img_size x img_size)
        mean: RGB channel means for normalization (default: ImageNet [0.485, 0.456, 0.406])
        std: RGB channel stds for normalization (default: ImageNet [0.229, 0.224, 0.225])
        stain_normalization: Stain normalization method: 'macenko', 'reinhard', or None
        local: If True, applies stain normalization on-the-fly. If False, expects preprocessed data.
    
    Returns:
        A.Compose object with the transform pipeline
    """
    if mean is None:
        mean = [0.485, 0.456, 0.406]  # ImageNet defaults
    if std is None:
        std = [0.229, 0.224, 0.225]  # ImageNet defaults

    transforms_list = [
        # Resize to fixed dimensions (ensures consistent batch sizes)
        A.Resize(height=img_size, width=img_size, interpolation=cv2.INTER_LINEAR),
    ]
    
    # Add stain normalization ONLY if local=True (on-the-fly preprocessing)
    if local and stain_normalization in ['macenko', 'reinhard']:
        transforms_list.append(StainNormalizationTransform(method=stain_normalization, p=1.0))
    
    transforms_list.extend([
            # ========== OPTIMIZED AUGMENTATION SET ==========
            # Keep only essential augmentations for 2-3x speedup
            
            # Geometric invariance
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(limit=30, p=0.3),
            
            # Color/intensity
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.3),
            
            # Noise (keep only Gaussian)
            A.GaussNoise(p=0.2),
            
            # ========================================
            # Normalize and convert to tensor
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
    ])
    
    return A.Compose(transforms_list)


def get_val_transforms(img_size: int = 224, mean: list = None, std: list = None,
                      stain_normalization: str = None, local: bool = False):
    """
    Create Albumentations transform pipeline for validation/test data.
    
    Uses Resize to enforce consistent output dimensions:
    - Resizes all images to img_size x img_size
    - This ensures all batches have matching tensor dimensions
    - No augmentations for fair evaluation
    
    Transform pipeline:
    1. Resize: Scale to img_size x img_size (enforces consistency)
    2. [Optional] Stain normalization (Macenko or Reinhard)
    3. Normalize: Standardize using ImageNet or custom mean/std
    4. ToTensorV2: Convert to PyTorch tensor (CHW format, 0-1 range)
    
    Args:
        img_size: Target image size in pixels (creates square img_size x img_size)
        mean: RGB channel means for normalization (default: ImageNet [0.485, 0.456, 0.406])
        std: RGB channel stds for normalization (default: ImageNet [0.229, 0.224, 0.225])
        stain_normalization: Stain normalization method: 'macenko', 'reinhard', or None
    
    Returns:
        A.Compose object with the transform pipeline
    """
    if mean is None:
        mean = [0.485, 0.456, 0.406]  # ImageNet defaults
    if std is None:
        std = [0.229, 0.224, 0.225]  # ImageNet defaults

    transforms_list = [
        # Resize to fixed dimensions (ensures consistent batch sizes)
        A.Resize(height=img_size, width=img_size, interpolation=cv2.INTER_LINEAR),
    ]
    
    # Add stain normalization ONLY if local=True
    if local and stain_normalization in ['macenko', 'reinhard']:
        transforms_list.append(StainNormalizationTransform(method=stain_normalization, p=1.0))
    
    transforms_list.extend([
        # ========================================
        # Normalize and convert to tensor
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])
    
    return A.Compose(transforms_list)


# =============================================================================
# Normalization function
# =============================================================================


# =============================================================================
# Kaggle dataset utilities
# =============================================================================


def build_preprocessed_dataset_slug(
    stain_normalization: str = None,
    img_size: int = 384,
    exclude_shreks: bool = True,
    crop_borders: bool = True,
    base_slug: str = "an2dl-preprocessed",
    suffix: str = None,
):
    """Create a deterministic slug for Kaggle datasets based on preprocessing choices."""
    norm_tag = (stain_normalization or "raw").lower().replace(" ", "-")
    shrek_tag = "noshr" if exclude_shreks else "allimg"
    crop_tag = "crop" if crop_borders else "nocrop"
    slug_parts = [base_slug, norm_tag, f"img{img_size}", shrek_tag, crop_tag]
    if suffix:
        slug_parts.append(suffix)
    return "-".join(slug_parts)


def _safe_copytree(src: str, dst: str):
    """Copy directory, replacing destination if it exists."""
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def ensure_kaggle_preprocessed_dataset(
    data_dir: str = "data",
    output_root: str = "preprocessed_datasets",
    stain_normalization: str = "macenko",
    img_size: int = 384,
    exclude_shreks: bool = True,
    crop_borders: bool = True,
    classification_json: str = "manual_fix_classification_report.json",
    kaggle_username: str = None,
    dataset_slug: str = None,
    dataset_title: str = None,
    description: str = None,
):
    """
    Preprocess data and publish/reuse a private Kaggle dataset for faster training.

    - Builds a slug from preprocessing choices so runs can be reused.
    - Runs the offline preprocessing pipeline once (crop + stain normalization).
    - Packages the data into a Kaggle dataset (creates or versions it).

    Returns a dict with dataset reference and local paths.
    """
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("Install kaggle (`pip install kaggle`) to publish datasets") from exc

    from my_lib.preprocessing import run_full_preprocessing

    kaggle_username = kaggle_username or os.environ.get("KAGGLE_USERNAME")
    if not kaggle_username:
        raise ValueError("KAGGLE_USERNAME is required to push datasets")

    slug = dataset_slug or build_preprocessed_dataset_slug(
        stain_normalization=stain_normalization,
        img_size=img_size,
        exclude_shreks=exclude_shreks,
        crop_borders=crop_borders,
    )
    title = dataset_title or f"AN2DL preprocessed {stain_normalization or 'raw'} img{img_size}"
    desc = description or (
        "Preprocessed AN2DL train_data with border cropping and optional stain normalization. "
        "Generated automatically for faster training reuse."
    )

    output_base_dir = os.path.join(output_root, slug)
    os.makedirs(output_base_dir, exist_ok=True)

    train_data_src = os.path.join(output_base_dir, "train_data")
    labels_src = os.path.join(output_base_dir, "train_labels.csv")

    preprocessed_ready = (
        os.path.exists(train_data_src)
        and os.path.exists(labels_src)
        and len(os.listdir(train_data_src)) > 0
    )

    if preprocessed_ready:
        print(f"[DataModule] ✓ Reusing preprocessed data at {output_base_dir}")
    else:
        run_full_preprocessing(
            data_dir=data_dir,
            output_base_dir=output_base_dir,
            stain_normalization=stain_normalization,
            crop_borders=crop_borders,
            classification_json=classification_json,
        )

    if not os.path.exists(train_data_src) or not os.path.exists(labels_src):
        raise FileNotFoundError("Preprocessing output missing train_data or train_labels.csv")

    # Create Kaggle package folder with real files (avoid symlinks)
    package_dir = os.path.join(output_base_dir, "kaggle_package")
    train_data_dst = os.path.join(package_dir, "train_data")
    package_ready = (
        os.path.exists(train_data_dst)
        and os.path.exists(os.path.join(package_dir, "train_labels.csv"))
        and len(os.listdir(train_data_dst)) > 0
    )

    if package_ready:
        print(f"[DataModule] ✓ Reusing existing Kaggle package at {package_dir}")
    else:
        os.makedirs(package_dir, exist_ok=True)
        _safe_copytree(train_data_src, train_data_dst)
        shutil.copy2(labels_src, os.path.join(package_dir, "train_labels.csv"))

    metadata = {
        "title": title,
        "id": f"{kaggle_username}/{slug}",
        "licenses": [{"name": "CC0-1.0"}],
        "subtitle": f"Stain: {stain_normalization or 'raw'} | img: {img_size} | crop: {crop_borders}",
        "description": desc,
    }
    with open(os.path.join(package_dir, "dataset-metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    api = KaggleApi()
    api.authenticate()
    dataset_ref = metadata["id"]

    # Create or version dataset
    exists = False
    try:
        api.dataset_view(dataset_ref)
        exists = True
    except Exception:
        exists = False

    if exists:
        api.dataset_create_version(
            folder=package_dir,
            version_notes=f"Auto-update {datetime.utcnow().isoformat()}",
            convert_to_csv=False,
            dir_mode="zip",
        )
        print(f"[DataModule] Updated Kaggle dataset version: {dataset_ref}")
    else:
        api.dataset_create_new(
            folder=package_dir,
            public=False,
            convert_to_csv=False,
            dir_mode="zip",
        )
        print(f"[DataModule] Created Kaggle dataset: {dataset_ref}")

    return {
        "dataset_ref": dataset_ref,
        "local_preprocessed_dir": output_base_dir,
        "package_dir": package_dir,
        "slug": slug,
    }


def _calculate_dataset_stats(data_dir, classification_json, img_size, exclude_shreks):
    """
    Helper function that computes dataset normalization statistics (mean and std).
    
    This calculates per-channel mean and standard deviation on the full training dataset
    after applying geometric transformations (resize + pad), but before any color augmentations.
    
    Process:
    1. Create temporary dataset with geometry-only transforms
    2. Load all images through the preprocessing pipeline
    3. Accumulate sum and sum-of-squares across all pixels
    4. Compute mean and std using population statistics
    
    Results are cached to stats_<img_size>.json to avoid recalculation.
    
    Args:
        data_dir: Root data directory
        classification_json: Path to JSON with shrek/blob classifications
        img_size: Target image size for preprocessing
        exclude_shreks: Whether to exclude shrek images
    
    Returns:
        Tuple of (mean_list, std_list) where each is a 3-element list for RGB channels
    """
    print(
        f"\n[DataModule] ⚠️ No stats provided. Calculating on full dataset ({img_size}x{img_size})..."
    )

    # Define geometry-only transform (Resize + Pad) without normalization
    # We scale to 0-1 (div by 255) to compute float statistics
    stat_transform = A.Compose(
        [
            A.Resize(height=img_size, width=img_size, interpolation=cv2.INTER_LINEAR),
            A.Normalize(mean=(0, 0, 0), std=(1, 1, 1), max_pixel_value=255.0),
            ToTensorV2(),
        ]
    )

    # Temporary dataset for statistics (disable augmentations like caccola)
    temp_dataset = FilteredImageDataset(
        data_dir=os.path.join(data_dir, "train_data"),
        labels_csv=os.path.join(data_dir, "train_labels.csv"),
        classification_json=classification_json,
        transform=stat_transform,
        exclude_shreks=exclude_shreks,
        caccola_overlay=None,
    )

    # Use max available workers and large batch size for speed
    loader = DataLoader(
        temp_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=os.cpu_count() or 4,
        pin_memory=True,
    )

    pixel_sum = torch.zeros(3)
    pixel_sq_sum = torch.zeros(3)
    total_pixels = 0

    # Iterate over dataset
    for images, _ in tqdm(loader, desc="[DataModule] Scanning pixels"):
        # Sum over Batch, Height, Width -> Result is [3] (Channels)
        pixel_sum += images.sum(dim=[0, 2, 3])
        pixel_sq_sum += (images**2).sum(dim=[0, 2, 3])
        total_pixels += images.size(0) * images.size(2) * images.size(3)

    # Calculate final stats
    final_mean = pixel_sum / total_pixels
    final_var = (pixel_sq_sum / total_pixels) - (final_mean**2)
    final_std = torch.sqrt(final_var)

    return final_mean.tolist(), final_std.tolist()


# =============================================================================
# Main Pipeline Function
# =============================================================================


def prepare_dataloaders(
    data_dir: str = "data",
    classification_json: str = "manual_fix_classification_report.json",
    img_size: int = 512,
    batch_size: int = 16,
    val_split: float = 0.2,
    exclude_shreks: bool = True,
    mean: list = None,
    std: list = None,
    seed: int = 42,
    caccola_path: str = "caccola.png",
    caccola_prob: float = 0.5,
    stain_normalization: str = None,
    local: bool = False,
):
    """
    Complete data pipeline orchestrator that prepares train and validation dataloaders.
    
    This is the main entry point for data loading. It handles:
    1. Normalization statistics (loads from cache or computes)
    2. Filtering out problematic "shrek" images
    3. Loading image-label pairs from CSV
    4. Stratified train/validation split (preserves class distribution)
    5. Creating caccola overlay augmentation (trains model robustness)
    6. Applying appropriate transforms to each split
    7. Building optimized DataLoaders
    
    Pipeline flow:
    ┌─ Load stats from cache or compute
    ├─ Create full dataset (filtered)
    ├─ Stratified split based on class distribution
    ├─ Create train dataset with: caccola overlay + transforms
    ├─ Create val dataset with: transforms only
    └─ Return dataloaders + metadata
    
    Args:
        data_dir: Root data directory (default: "data")
        classification_json: Path to JSON with shrek/blob/clean classifications
        img_size: Target image size (default: 512)
        batch_size: DataLoader batch size (default: 16)
        val_split: Validation fraction (default: 0.2 = 20%)
        exclude_shreks: Whether to exclude shrek images (default: True)
        mean: RGB means for normalization (None = compute from data)
        std: RGB stds for normalization (None = compute from data)
        seed: Random seed for reproducibility (default: 42)
        caccola_path: Path to caccola.png overlay image (default: "caccola.png")
        caccola_prob: Probability of applying caccola per sample (default: 0.5)
        stain_normalization: Stain normalization method: 'macenko', 'reinhard', or None
        local: If False, expects preprocessed data (faster). If True, does preprocessing on-the-fly (slower but saves disk space)
    
    Returns:
        Tuple of (train_loader, val_loader, dataset_info) where:
        - train_loader: DataLoader for training
        - val_loader: DataLoader for validation
        - dataset_info: Dict with keys:
            - num_classes: Number of classification classes
            - label_to_idx: Dict mapping class names to indices
            - idx_to_label: Dict mapping indices to class names
            - train_size: Number of training samples
            - val_size: Number of validation samples
            - img_size: Image size used
    
    Example:
        train_loader, val_loader, info = prepare_dataloaders(
            data_dir='data',
            img_size=384,
            batch_size=32,
            exclude_shreks=True
        )
        print(f"Train: {info['train_size']}, Val: {info['val_size']}")
        for images, labels in train_loader:
            # images shape: [32, 3, 384, 384]
            # labels shape: [32]
            pass
    """

    # --- NORMALIZATION LOGIC START ---
    if mean is None or std is None:
        stats_file = os.path.join(data_dir, f"stats_{img_size}.json")

        # 1. Try loading from cache
        if os.path.exists(stats_file):
            print(f"[DataModule] Loading cached stats from: {stats_file}")
            with open(stats_file, "r") as f:
                stats = json.load(f)
                mean, std = stats["mean"], stats["std"]

        # 2. Calculate if no cache exists
        else:
            mean, std = _calculate_dataset_stats(
                data_dir=data_dir,
                classification_json=classification_json,
                img_size=img_size,
                exclude_shreks=exclude_shreks,
            )
            # Save to cache
            with open(stats_file, "w") as f:
                json.dump({"mean": mean, "std": std}, f)

    print(
        f"[DataModule] Using Mean: {[round(x, 3) for x in mean]}, Std: {[round(x, 3) for x in std]}"
    )
    # --- NORMALIZATION LOGIC END ---

    # --- AUTO-PREPROCESSING FOR local=False ---
    # If local=False and stain_normalization is specified, preprocess data once
    if not local and stain_normalization is not None:
        preprocessed_dir = f"{data_dir}_preprocessed"
        preprocessed_train_path = os.path.join(preprocessed_dir, "train_data")
        preprocessed_labels_path = os.path.join(preprocessed_dir, "train_labels.csv")
        
        # Check if preprocessing already exists (both train_data and labels must exist)
        preprocessing_exists = (
            os.path.exists(preprocessed_train_path) and 
            os.path.exists(preprocessed_labels_path) and
            len(os.listdir(preprocessed_train_path)) > 0  # Ensure it's not empty
        )
        
        if not preprocessing_exists:
            print("\n" + "=" * 60)
            print("AUTO-PREPROCESSING ENABLED (local=False)")
            print("=" * 60)
            print(f"Preprocessing data with {stain_normalization} normalization...")
            print("This will happen ONCE and save to disk for future speedup.\n")
            
            from my_lib.preprocessing import run_full_preprocessing
            run_full_preprocessing(
                data_dir=data_dir,
                output_base_dir=preprocessed_dir,
                stain_normalization=stain_normalization,
                crop_borders=True,
                classification_json=classification_json,
            )
            print("✓ Preprocessing complete! Future runs will be much faster.\n")
        else:
            print(f"[DataModule] ✓ Using existing preprocessed data from: {preprocessed_dir}")
            print(f"[DataModule]   (Found {len(os.listdir(preprocessed_train_path))} images)")
        
        # Update paths to use preprocessed data
        data_dir = preprocessed_dir
        stain_normalization = None  # Already normalized
    # --- AUTO-PREPROCESSING END ---

    # torch.manual_seed(seed)
    # np.random.seed(seed)

    train_data_path = os.path.join(data_dir, "train_data")
    labels_csv_path = os.path.join(data_dir, "train_labels.csv")

    # Load blob filenames to skip caccola augmentation
    blob_filenames = set()
    if classification_json and os.path.exists(classification_json):
        with open(classification_json, "r") as f:
            classification = json.load(f)
        blob_filenames = set(classification.get("blobs", []))

    # Determine if we should exclude caccola images from dataset
    # If caccola_prob is 0, we don't use them for training at all
    exclude_caccolas = (caccola_prob == 0.0)

    # Create caccola overlay for training augmentation
    caccola_overlay = None
    if caccola_prob > 0:
        caccola_overlay = CaccolaOverlay(
            caccola_path=caccola_path,
            scale_range=(0.1, 0.3),
            p=caccola_prob,
        )
        if blob_filenames:
            print(f"Skipping caccola overlay for {len(blob_filenames)} blob images")

    # Create full dataset (without transforms initially for splitting)
    full_dataset = FilteredImageDataset(
        data_dir=train_data_path,
        labels_csv=labels_csv_path,
        classification_json=classification_json,
        transform=None,  # No transform yet
        exclude_shreks=exclude_shreks,
        exclude_caccolas=exclude_caccolas,
    )

    # Stratified split
    targets = full_dataset.targets
    indices = list(range(len(full_dataset)))
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_split, random_state=seed)
    train_idx, val_idx = next(sss.split(indices, targets))

    # Get transforms
    # When local=False, stain_normalization will be skipped in transforms (expects preprocessed data)
    # When local=True, stain_normalization runs on-the-fly (slower but no disk usage)
    train_transform = get_train_transforms(
        img_size=img_size, 
        mean=mean, 
        std=std,
        stain_normalization=stain_normalization,
        local=local
    )
    val_transform = get_val_transforms(
        img_size=img_size, 
        mean=mean, 
        std=std,
        stain_normalization=stain_normalization,
        local=local
    )

    # Create separate datasets with appropriate transforms
    # Training dataset gets caccola overlay (blobs are skipped)
    # skip_crop_borders=True when local=False (preprocessed data)
    train_dataset = FilteredImageDataset(
        data_dir=train_data_path,
        labels_csv=labels_csv_path,
        classification_json=classification_json,
        transform=train_transform,
        exclude_shreks=exclude_shreks,
        exclude_caccolas=exclude_caccolas,
        caccola_overlay=caccola_overlay,
        blob_filenames=blob_filenames,
        skip_crop_borders=(not local),
    )
    train_subset = torch.utils.data.Subset(train_dataset, train_idx)

    val_dataset = FilteredImageDataset(
        data_dir=train_data_path,
        labels_csv=labels_csv_path,
        classification_json=classification_json,
        transform=val_transform,
        exclude_shreks=exclude_shreks,
        exclude_caccolas=exclude_caccolas,
        skip_crop_borders=(not local),
    )
    val_subset = torch.utils.data.Subset(val_dataset, val_idx)

    # Create DataLoaders
    train_loader = make_loader(
        train_subset, batch_size=batch_size, shuffle=True, drop_last=True
    )
    val_loader = make_loader(
        val_subset, batch_size=batch_size, shuffle=False, drop_last=False
    )

    # Dataset info
    dataset_info = {
        "num_classes": full_dataset.num_classes,
        "label_to_idx": full_dataset.label_to_idx,
        "idx_to_label": full_dataset.idx_to_label,
        "train_size": len(train_idx),
        "val_size": len(val_idx),
        "img_size": img_size,
    }

    print("\n=== DataLoaders Ready ===")
    print(f"Train: {len(train_idx)} samples, Val: {len(val_idx)} samples")
    print(f"Batch size: {batch_size}, Image size: {img_size}x{img_size}")

    return train_loader, val_loader, dataset_info
