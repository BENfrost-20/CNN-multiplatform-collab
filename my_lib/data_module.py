import json
import math
import os
import random
import shutil

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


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

    num_workers = 0 if os.name == "nt" else min(4, os.cpu_count() or 1)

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
        caccola_overlay: "CaccolaOverlay" = None,
        blob_filenames: set = None,
    ):
        """
        Args:
            data_dir: Path to the folder containing images (e.g., 'data/train_data')
            labels_csv: Path to the labels CSV file (e.g., 'data/train_labels.csv')
            classification_json: Path to the JSON with shrek/blob/clean classification
            transform: Albumentations transform to apply
            exclude_shreks: Whether to exclude shrek images from the dataset
            caccola_overlay: CaccolaOverlay instance for augmentation (applied before transform)
            blob_filenames: Set of filenames to skip caccola augmentation
        """
        self.data_dir = data_dir
        self.transform = transform
        self.caccola_overlay = caccola_overlay
        self.blob_filenames = blob_filenames or set()

        # Load labels
        labels_df = pd.read_csv(labels_csv)

        # Create label encoding
        unique_labels = sorted(labels_df["label"].unique())
        self.label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
        self.idx_to_label = {idx: label for label, idx in self.label_to_idx.items()}
        self.num_classes = len(unique_labels)

        # Filter out shreks if requested
        exclude_set = set()
        if (
            exclude_shreks
            and classification_json
            and os.path.exists(classification_json)
        ):
            with open(classification_json, "r") as f:
                classification = json.load(f)
            exclude_set = set(classification.get("shreks", []))
            print(f"Excluding {len(exclude_set)} shrek images from dataset")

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

        # Remove black borders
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
# Tiled Dataset for Phikon WSI Processing
# =============================================================================


class TiledImageDataset(Dataset):
    """
    Dataset that returns tiled images for WSI processing with Phikon-v2.

    Each sample returns (tiles, label) where tiles is (N_tiles, 3, 224, 224).
    Since N_tiles varies per image, use batch_size=1 or a custom collate_fn.
    """

    def __init__(
        self,
        data_dir: str,
        labels_csv: str,
        classification_json: str = None,
        exclude_shreks: bool = True,
        tile_size: int = 224,
        half_step: bool = False,
    ):
        """
        Args:
            data_dir: Path to the folder containing images
            labels_csv: Path to the labels CSV file
            classification_json: Path to the JSON with shrek/blob/clean classification
            exclude_shreks: Whether to exclude shrek images from the dataset
            tile_size: Size of each tile (default 224 for Phikon-v2)
            half_step: If True, use 50% overlap (stride=112)
        """
        self.data_dir = data_dir
        self.tile_size = tile_size
        self.half_step = half_step

        # Create tiling preprocessor
        self.tiling = PhikonTilingPreprocessing(img_size=tile_size, half_step=half_step)

        # Load labels
        labels_df = pd.read_csv(labels_csv)

        # Create label encoding
        unique_labels = sorted(labels_df["label"].unique())
        self.label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
        self.idx_to_label = {idx: label for label, idx in self.label_to_idx.items()}
        self.num_classes = len(unique_labels)

        # Filter out shreks if requested
        exclude_set = set()
        if (
            exclude_shreks
            and classification_json
            and os.path.exists(classification_json)
        ):
            with open(classification_json, "r") as f:
                classification = json.load(f)
            exclude_set = set(classification.get("shreks", []))
            print(f"Excluding {len(exclude_set)} shrek images from dataset")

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
            f"TiledDataset created with {len(self.samples)} samples "
            f"(tile_size={tile_size}, half_step={half_step})"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        # Load image with OpenCV (BGR)
        image = cv2.imread(img_path)

        # Remove black borders
        image = self._crop_black_borders(image, tol=10)

        # Convert to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Process image into tiles: (N_tiles, 3, 224, 224)
        tiles = self.tiling.process_image(image)

        return tiles, label

    def _crop_black_borders(self, img, tol=10):
        """Removes black padding/gradients by finding bounding box of non-black pixels."""
        if img is None:
            return img

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, tol, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            c = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)
            if w > 50 and h > 50:
                return img[y : y + h, x : x + w]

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

    def get_tile_info(self, idx: int) -> dict:
        """Get tiling information for a specific sample."""
        img_path, _ = self.samples[idx]
        image = cv2.imread(img_path)
        image = self._crop_black_borders(image, tol=10)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return self.tiling.get_tile_info(image)


def tiled_collate_fn(batch):
    """
    Custom collate function for TiledImageDataset.

    Since each sample has variable number of tiles, we can either:
    1. Return a list of tensors (for batch_size > 1)
    2. Stack if using batch_size=1

    Returns:
        tiles_list: List of (N_tiles, 3, 224, 224) tensors
        labels: Tensor of labels
    """
    tiles_list = [item[0] for item in batch]
    labels = torch.tensor([item[1] for item in batch])
    return tiles_list, labels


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
# Preprocessing Modules (Modular Design)
# =============================================================================


class PreprocessingModule:
    """Base class for preprocessing modules."""

    def __init__(self, img_size: int = 224):
        self.img_size = img_size

    def get_train_transform(self):
        """Return transform for training."""
        raise NotImplementedError

    def get_val_transform(self):
        """Return transform for validation/test."""
        raise NotImplementedError

    def get_stats_transform(self):
        """Return transform for computing dataset statistics (no normalization)."""
        raise NotImplementedError

    @property
    def name(self) -> str:
        """Return the name of the preprocessing module."""
        return self.__class__.__name__


class LetterboxPreprocessing(PreprocessingModule):
    """
    Letterbox preprocessing: Resize maintaining aspect ratio, then pad to square.

    This is the default preprocessing used for ResNet and similar models.
    """

    def __init__(
        self,
        img_size: int = 224,
        mean: list = None,
        std: list = None,
    ):
        super().__init__(img_size)
        self.mean = mean or [0.485, 0.456, 0.406]  # ImageNet defaults
        self.std = std or [0.229, 0.224, 0.225]  # ImageNet defaults

    return A.Compose(
        [
            # Letterbox: resize maintaining aspect ratio, then pad to square
            A.LongestMaxSize(max_size=img_size),
            A.PadIfNeeded(
                min_height=img_size,
                min_width=img_size,
                border_mode=cv2.BORDER_CONSTANT,
                fill=(0, 0, 0),  # Black padding
            ),
            # Normalize and convert to tensor
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )


cache = A.Compose(
    [
        # Resize to fixed dimensions (ensures consistent batch sizes)
        A.Resize(height=img_size, width=img_size, interpolation=cv2.INTER_LINEAR),
        # ========== GEOMETRIC TRANSFORMATIONS ==========
        # Random flips (tissue orientation invariance)
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        # Rotations (up to 45 degrees)
        A.Rotate(limit=45, p=0.5),
        # Random scaling/zoom
        A.RandomScale(scale_limit=0.15, p=0.4),
        # Elastic deformations
        A.ElasticTransform(alpha=30, sigma=5, p=0.2),
        # ========== COLOR/INTENSITY TRANSFORMATIONS ==========
        # Random brightness and contrast
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        # Random gamma
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),
        # CLAHE
        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.3),
        # ========== NOISE AUGMENTATIONS ==========
        # Gaussian noise
        A.GaussNoise(p=0.3),
        # ISO noise
        A.ISONoise(p=0.1),
        # Multiplicative noise
        A.MultiplicativeNoise(multiplier=[0.9, 1.1], p=0.2),
        # ========== COLOR SPACE TRANSFORMATIONS ==========
        # Random hue-saturation
        A.HueSaturationValue(
            hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.2
        ),
        # RGB shift
        A.RGBShift(r_shift_limit=20, g_shift_limit=20, b_shift_limit=20, p=0.15),
        # ========== TISSUE-SPECIFIC AUGMENTATIONS ==========
        # Coarse dropout (simulate tissue holes)
        A.CoarseDropout(p=0.2),
        # Channel dropout
        A.ChannelDropout(channel_drop_range=(1, 1), p=0.1),
        # ========================================
        # CRITICAL: Final Resize to guarantee 384x384 output
        # (RandomScale and Rotate change dimensions, so enforce it here)
        A.Resize(height=img_size, width=img_size, interpolation=cv2.INTER_LINEAR),
        # Normalize and convert to tensor
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ]
)


def get_val_transforms(img_size: int = 224, mean: list = None, std: list = None):
    """
    Get Albumentations transforms for validation/test set (letterbox method).

    Letterbox: Resize image to fit within img_size while maintaining aspect ratio,
    then pad the shorter side with black to reach target size.

    Args:
        img_size: Target image size (square)
        mean: RGB channel means for normalization (default: ImageNet values)
        std: RGB channel stds for normalization (default: ImageNet values)
    """
    if mean is None:
        mean = [0.485, 0.456, 0.406]  # ImageNet defaults
    if std is None:
        std = [0.229, 0.224, 0.225]  # ImageNet defaults

    return A.Compose(
        [
            # Letterbox: resize maintaining aspect ratio, then pad to square
            A.LongestMaxSize(max_size=img_size),
            A.PadIfNeeded(
                min_height=img_size,
                min_width=img_size,
                border_mode=cv2.BORDER_CONSTANT,
                fill=(0, 0, 0),  # Black padding
            ),
            # Normalize and convert to tensor
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )


class PhikonTilingPreprocessing(PreprocessingModule):
    """
    Tiling preprocessing for Phikon-v2 with WSI (Whole Slide Images).

    This module:
    1. Pads the image so dimensions are divisible by tile_size (224)
    2. Extracts non-overlapping tiles of 224x224 (or 50% overlap with half_step=True)
    3. Returns tensor of shape (N_tiles, 3, 224, 224)

    Args:
        img_size: Tile size (default 224 for Phikon-v2)
        half_step: If True, use 50% overlap (stride=112), otherwise no overlap (stride=224)
    """

    def __init__(self, img_size: int = 224, half_step: bool = False):
        super().__init__(img_size)
        self.tile_size = img_size
        self.half_step = half_step
        self.stride = img_size // 2 if half_step else img_size

        # Phikon-v2 uses standard ImageNet normalization
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]

    def _pad_to_divisible(self, image: np.ndarray) -> np.ndarray:
        """Pad image so dimensions are divisible by tile_size."""
        h, w = image.shape[:2]

        # Calculate padding needed
        pad_h = (self.tile_size - h % self.tile_size) % self.tile_size
        pad_w = (self.tile_size - w % self.tile_size) % self.tile_size

        if pad_h == 0 and pad_w == 0:
            return image

        # Pad with black (0, 0, 0)
        padded = cv2.copyMakeBorder(
            image,
            top=0,
            bottom=pad_h,
            left=0,
            right=pad_w,
            borderType=cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )
        return padded

    def _extract_tiles(self, image: np.ndarray) -> np.ndarray:
        """Extract tiles from padded image. Returns (N_tiles, H, W, C)."""
        h, w = image.shape[:2]
        tiles = []

        for y in range(0, h - self.tile_size + 1, self.stride):
            for x in range(0, w - self.tile_size + 1, self.stride):
                tile = image[y : y + self.tile_size, x : x + self.tile_size]
                tiles.append(tile)

        return np.stack(tiles, axis=0)  # (N_tiles, 224, 224, 3)

    def _normalize_tiles(self, tiles: np.ndarray) -> torch.Tensor:
        """Normalize tiles and convert to tensor. Input: (N, H, W, C), Output: (N, C, H, W)."""
        # Convert to float and scale to [0, 1]
        tiles = tiles.astype(np.float32) / 255.0

        # Normalize with ImageNet stats
        mean = np.array(self.mean, dtype=np.float32)
        std = np.array(self.std, dtype=np.float32)
        tiles = (tiles - mean) / std

        # Convert to tensor: (N, H, W, C) -> (N, C, H, W)
        tiles = torch.from_numpy(tiles).permute(0, 3, 1, 2)
        return tiles

    def process_image(self, image: np.ndarray) -> torch.Tensor:
        """
        Full pipeline: pad -> tile -> normalize.

        Args:
            image: RGB image as numpy array (H, W, 3)

        Returns:
            Tensor of shape (N_tiles, 3, 224, 224)
        """
        padded = self._pad_to_divisible(image)
        tiles = self._extract_tiles(padded)
        return self._normalize_tiles(tiles)

    def get_tile_info(self, image: np.ndarray) -> dict:
        """Get tiling information for an image."""
        h, w = image.shape[:2]
        pad_h = (self.tile_size - h % self.tile_size) % self.tile_size
        pad_w = (self.tile_size - w % self.tile_size) % self.tile_size
        padded_h, padded_w = h + pad_h, w + pad_w

        n_tiles_h = (padded_h - self.tile_size) // self.stride + 1
        n_tiles_w = (padded_w - self.tile_size) // self.stride + 1

        return {
            "original_size": (h, w),
            "padded_size": (padded_h, padded_w),
            "n_tiles": n_tiles_h * n_tiles_w,
            "grid_shape": (n_tiles_h, n_tiles_w),
            "stride": self.stride,
            "half_step": self.half_step,
        }

    def get_train_transform(self):
        """Not used for tiling - use process_image() directly."""
        raise NotImplementedError(
            "PhikonTilingPreprocessing doesn't use transforms. "
            "Use process_image() method directly."
        )

    def get_val_transform(self):
        """Not used for tiling - use process_image() directly."""
        raise NotImplementedError(
            "PhikonTilingPreprocessing doesn't use transforms. "
            "Use process_image() method directly."
        )

    def get_stats_transform(self):
        """Not used for tiling."""
        raise NotImplementedError(
            "PhikonTilingPreprocessing doesn't use transforms. "
            "Use process_image() method directly."
        )


# Registry of available preprocessing modules
PREPROCESSING_MODULES = {
    "letterbox": LetterboxPreprocessing,
    "phikon_tiling": PhikonTilingPreprocessing,
}


def get_preprocessing_module(
    name: str = "letterbox",
    img_size: int = 224,
    **kwargs,
) -> PreprocessingModule:
    """
    Factory function to get a preprocessing module by name.

    Args:
        name: Name of the preprocessing module ('letterbox', 'phikon')
        img_size: Target image size
        **kwargs: Additional arguments for the module (e.g., mean, std for letterbox)

    Returns:
        PreprocessingModule instance
    """
    if name not in PREPROCESSING_MODULES:
        raise ValueError(
            f"Unknown preprocessing module: {name}. "
            f"Available: {list(PREPROCESSING_MODULES.keys())}"
        )

    return PREPROCESSING_MODULES[name](img_size=img_size, **kwargs)


# =============================================================================
# Legacy functions (for backward compatibility)
# =============================================================================


def get_train_transforms(
    img_size: int = 512,
    mean: list = None,
    std: list = None,
):
    """
    Get Albumentations transforms for training set (letterbox method).

    DEPRECATED: Use get_preprocessing_module('letterbox').get_train_transform() instead.
    """
    module = LetterboxPreprocessing(img_size=img_size, mean=mean, std=std)
    return module.get_train_transform()


def get_val_transforms(img_size: int = 224, mean: list = None, std: list = None):
    """
    Get Albumentations transforms for validation/test set (letterbox method).

    DEPRECATED: Use get_preprocessing_module('letterbox').get_val_transform() instead.
    """
    module = LetterboxPreprocessing(img_size=img_size, mean=mean, std=std)
    return module.get_val_transform()


# =============================================================================
# Normalization function
# =============================================================================


def _calculate_dataset_stats(
    data_dir,
    classification_json,
    img_size,
    exclude_shreks,
    preprocessing_module: PreprocessingModule = None,
):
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

    # Use provided module or default to letterbox
    if preprocessing_module is None:
        preprocessing_module = LetterboxPreprocessing(img_size=img_size)

    stat_transform = preprocessing_module.get_stats_transform()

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
    preprocessing: str = "letterbox",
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

    # --- GET PREPROCESSING MODULE ---
    # For phikon, we use fixed normalization, so don't compute stats
    if preprocessing == "phikon":
        preproc_module = get_preprocessing_module(preprocessing, img_size=img_size)
        mean = preproc_module.mean
        std = preproc_module.std
        print(f"[DataModule] Using {preprocessing} preprocessing (fixed normalization)")
    else:
        # For letterbox, compute stats if not provided
        if mean is None or std is None:
            stats_file = os.path.join(
                data_dir, f"stats_{preprocessing}_{img_size}.json"
            )

            if os.path.exists(stats_file):
                print(f"[DataModule] Loading cached stats from: {stats_file}")
                with open(stats_file, "r") as f:
                    stats = json.load(f)
                    mean, std = stats["mean"], stats["std"]
            else:
                preproc_module = get_preprocessing_module(
                    preprocessing, img_size=img_size
                )
                mean, std = _calculate_dataset_stats(
                    data_dir=data_dir,
                    classification_json=classification_json,
                    img_size=img_size,
                    exclude_shreks=exclude_shreks,
                    preprocessing_module=preproc_module,
                )
                with open(stats_file, "w") as f:
                    json.dump({"mean": mean, "std": std}, f)

        preproc_module = get_preprocessing_module(
            preprocessing, img_size=img_size, mean=mean, std=std
        )

    print(
        f"[DataModule] Using Mean: {[round(x, 3) for x in mean]}, Std: {[round(x, 3) for x in std]}"
    )

    train_data_path = os.path.join(data_dir, "train_data")
    labels_csv_path = os.path.join(data_dir, "train_labels.csv")

    # Load blob filenames to skip caccola augmentation
    blob_filenames = set()
    if classification_json and os.path.exists(classification_json):
        with open(classification_json, "r") as f:
            classification = json.load(f)
        blob_filenames = set(classification.get("blobs", []))

    # Create caccola overlay for training augmentation
    caccola_overlay = None
    if caccola_prob > 0:
        caccola_overlay = CaccolaOverlay(
            caccola_path=caccola_path,
            scale_range=(0.1, 0.3),
            p=caccola_prob,
        )
        if blob_filenames:
            print(f"Skipping caccola for {len(blob_filenames)} blob images")

    # Create full dataset (without transforms initially for splitting)
    full_dataset = FilteredImageDataset(
        data_dir=train_data_path,
        labels_csv=labels_csv_path,
        classification_json=classification_json,
        transform=None,
        exclude_shreks=exclude_shreks,
    )

    # Stratified split
    targets = full_dataset.targets
    indices = list(range(len(full_dataset)))
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_split, random_state=seed)
    train_idx, val_idx = next(sss.split(indices, targets))

    # Get transforms from preprocessing module
    train_transform = preproc_module.get_train_transform()
    val_transform = preproc_module.get_val_transform()

    # Create separate datasets with appropriate transforms
    train_dataset = FilteredImageDataset(
        data_dir=train_data_path,
        labels_csv=labels_csv_path,
        classification_json=classification_json,
        transform=train_transform,
        exclude_shreks=exclude_shreks,
        caccola_overlay=caccola_overlay,
        blob_filenames=blob_filenames,
    )
    train_subset = torch.utils.data.Subset(train_dataset, train_idx)

    val_dataset = FilteredImageDataset(
        data_dir=train_data_path,
        labels_csv=labels_csv_path,
        classification_json=classification_json,
        transform=val_transform,
        exclude_shreks=exclude_shreks,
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
        "preprocessing": preprocessing,
    }

    print("\n=== DataLoaders Ready ===")
    print(f"Train: {len(train_idx)} samples, Val: {len(val_idx)} samples")
    print(f"Batch size: {batch_size}, Image size: {img_size}x{img_size}")
    print(f"Preprocessing: {preprocessing}")

    return train_loader, val_loader, dataset_info


def prepare_tiled_dataloaders(
    data_dir: str = "data",
    classification_json: str = "manual_fix_classification_report.json",
    tile_size: int = 224,
    half_step: bool = False,
    batch_size: int = 1,
    val_split: float = 0.2,
    exclude_shreks: bool = True,
    seed: int = 42,
):
    """
    Create dataloaders for tiled WSI processing with Phikon-v2.

    Each sample returns (tiles, label) where tiles is (N_tiles, 3, 224, 224).
    Since N_tiles varies per image, batch_size=1 is recommended.

    Args:
        data_dir: Root data directory containing train_data/, train_labels.csv
        classification_json: Path to JSON with shrek/blob/clean classification
        tile_size: Size of each tile (default 224 for Phikon-v2)
        half_step: If True, use 50% overlap (stride=112), else no overlap (stride=224)
        batch_size: Batch size (default 1 since tile count varies)
        val_split: Fraction of data to use for validation
        exclude_shreks: Whether to exclude shrek images
        seed: Random seed for reproducibility

    Returns:
        train_loader, val_loader, dataset_info
    """
    train_data_path = os.path.join(data_dir, "train_data")
    labels_csv_path = os.path.join(data_dir, "train_labels.csv")

    # Create full dataset for splitting
    full_dataset = TiledImageDataset(
        data_dir=train_data_path,
        labels_csv=labels_csv_path,
        classification_json=classification_json,
        exclude_shreks=exclude_shreks,
        tile_size=tile_size,
        half_step=half_step,
    )

    # Stratified split
    targets = full_dataset.targets
    indices = list(range(len(full_dataset)))
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_split, random_state=seed)
    train_idx, val_idx = next(sss.split(indices, targets))

    # Create subsets
    train_subset = torch.utils.data.Subset(full_dataset, train_idx)
    val_subset = torch.utils.data.Subset(full_dataset, val_idx)

    # Create DataLoaders with custom collate function
    num_workers = max(2, min(4, os.cpu_count() or 2))

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=tiled_collate_fn,
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=tiled_collate_fn,
    )

    # Dataset info
    dataset_info = {
        "num_classes": full_dataset.num_classes,
        "label_to_idx": full_dataset.label_to_idx,
        "idx_to_label": full_dataset.idx_to_label,
        "train_size": len(train_idx),
        "val_size": len(val_idx),
        "tile_size": tile_size,
        "half_step": half_step,
        "preprocessing": "phikon_tiling",
    }

    print("\n=== Tiled DataLoaders Ready ===")
    print(f"Train: {len(train_idx)} samples, Val: {len(val_idx)} samples")
    print(f"Tile size: {tile_size}x{tile_size}, Half-step: {half_step}")
    print(f"Stride: {tile_size // 2 if half_step else tile_size}")

    return train_loader, val_loader, dataset_info
