import json
import math
import os
import random
import shutil
from tqdm import tqdm

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder


def extract_custom_caccola(input_path, output_path="caccola.png"):
    img = cv2.imread(input_path)

    # --- 1. THE GREEN BODY (Keep this standard) ---
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_green = np.array([35, 50, 50])  # Standard Shrek Green
    upper_green = np.array([90, 255, 255])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)

    # --- 2. THE SHINE (Your Custom Values) ---
    # PLUG YOUR SLIDER NUMBERS HERE!
    # Order: [Hue, Saturation, Value]

    # From "Low" sliders
    lower_shine = np.array([0, 16, 160])

    # From "High" sliders
    upper_shine = np.array([84, 255, 255])

    mask_shine = cv2.inRange(hsv, lower_shine, upper_shine)

    # --- 3. MERGE & CLEAN ---
    # We combine the Green Body AND your Custom Shine
    final_mask = cv2.bitwise_or(mask_green, mask_shine)

    # Clean up noise (morphological opening/closing)
    kernel = np.ones((5, 5), np.uint8)
    final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_OPEN, kernel)
    final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel)

    # --- 4. CROP TO CONTENT ---
    contours, _ = cv2.findContours(
        final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)

        # Add padding
        pad = 5
        x, y = max(0, x - pad), max(0, y - pad)
        w, h = w + 2 * pad, h + 2 * pad

        # Crop
        img_crop = img[y : y + h, x : x + w]
        mask_crop = final_mask[y : y + h, x : x + w]

        # Save as Transparent PNG
        b, g, r = cv2.split(img_crop)
        rgba = [b, g, r, mask_crop]
        cv2.imwrite(output_path, cv2.merge(rgba, 4))
        print(f"Saved with custom tuning to {output_path}")
    else:
        print("Nothing found. Check your values!")


def tuner(image_path):
    def nothing(x):
        pass

    # Load image
    img = cv2.imread(image_path)
    # Resize if too big so it fits on screen
    img = cv2.resize(img, (0, 0), fx=0.5, fy=0.5)

    cv2.namedWindow("Tuner")

    # Create Trackbars for Lower and Upper HSV
    # Initial values set to your current "Lax" settings
    cv2.createTrackbar("Low H", "Tuner", 0, 179, nothing)
    cv2.createTrackbar("High H", "Tuner", 180, 179, nothing)

    cv2.createTrackbar("Low S", "Tuner", 0, 255, nothing)
    cv2.createTrackbar("High S", "Tuner", 130, 255, nothing)  # Try moving this one!

    cv2.createTrackbar("Low V", "Tuner", 150, 255, nothing)
    cv2.createTrackbar("High V", "Tuner", 255, 255, nothing)

    while True:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # Get current positions of all trackbars
        l_h = cv2.getTrackbarPos("Low H", "Tuner")
        h_h = cv2.getTrackbarPos("High H", "Tuner")
        l_s = cv2.getTrackbarPos("Low S", "Tuner")
        h_s = cv2.getTrackbarPos("High S", "Tuner")
        l_v = cv2.getTrackbarPos("Low V", "Tuner")
        h_v = cv2.getTrackbarPos("High V", "Tuner")

        lower_bound = np.array([l_h, l_s, l_v])
        upper_bound = np.array([h_h, h_s, h_v])

        # Create Mask
        mask = cv2.inRange(hsv, lower_bound, upper_bound)

        # Show the result: original image overlaid with the mask
        result = cv2.bitwise_and(img, img, mask=mask)

        # Stack vertically for easy comparison
        stacked = np.hstack((img, result))
        cv2.imshow("Tuner", stacked)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # Press 'ESC' to exit
            break

    cv2.destroyAllWindows()

    print("Final Values to copy:")
    print(f"lower_white = np.array([{l_h}, {l_s}, {l_v}])")
    print(f"upper_white = np.array([{h_h}, {h_s}, {h_v}])")


def split_export_and_grid_labeled(input_dir, output_root="data/final_dataset_split"):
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


def make_torch_ds(path):
    """
    Given the path of the data this function returns a torch dataset of the set
    """
    dataset = ImageFolder(root=path)
    return dataset


def make_split(train_ds, val_pct):
    """
    Split data into train and val set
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
    # Determine optimal number of worker processes for data loading
    cpu_cores = os.cpu_count() or 2
    num_workers = max(2, min(4, cpu_cores))

    # Create DataLoader with performance optimizations
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=True,  # Faster GPU transfer
        pin_memory_device="cuda" if torch.cuda.is_available() else "",
        prefetch_factor=4,  # Load 4 batches ahead
    )


# =============================================================================
# Custom Dataset with Albumentations
# =============================================================================


class FilteredImageDataset(Dataset):
    """
    Custom PyTorch Dataset that:
    1. Filters out shrek images based on a JSON classification report
    2. Applies Albumentations transforms
    3. Returns (image, label) pairs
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
        return len(self.samples)

    def __getitem__(self, idx):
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
        """Return list of all labels for stratified splitting"""
        return [label for _, label in self.samples]


# =============================================================================
# Custom Caccola Overlay Transform
# =============================================================================


class CaccolaOverlay:
    """
    Overlay augmentation that places the caccola.png (Shrek cutout)
    randomly positioned and rotated on the image.

    This is used as a data augmentation to make the model robust against
    the Shrek artifacts that appear in some images.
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
        """Apply the caccola overlay to the image."""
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
):
    """
    Get Albumentations transforms for training set (letterbox method).

    Letterbox: Resize image to fit within img_size while maintaining aspect ratio,
    then pad the shorter side with black to reach target size.

    Note: Caccola overlay is applied separately in the dataset, not here.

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


# =============================================================================
# Normalization function 
# =============================================================================


def _calculate_dataset_stats(data_dir, classification_json, img_size, exclude_shreks):
    """
    Internal helper: Calculates Mean and Std on geometrically transformed images (Resize + Pad).
    """
    print(f"\n[DataModule] ⚠️ No stats provided. Calculating on full dataset ({img_size}x{img_size})...")
    
    # Define geometry-only transform (Resize + Pad) without normalization
    # We scale to 0-1 (div by 255) to compute float statistics
    stat_transform = A.Compose([
        A.LongestMaxSize(max_size=img_size),
        A.PadIfNeeded(
            min_height=img_size, 
            min_width=img_size, 
            border_mode=cv2.BORDER_CONSTANT, 
            value=(0, 0, 0) # Black padding
        ),
        A.Normalize(mean=(0,0,0), std=(1,1,1), max_pixel_value=255.0), 
        ToTensorV2()
    ])

    # Temporary dataset for statistics (disable augmentations like caccola)
    temp_dataset = FilteredImageDataset(
        data_dir=os.path.join(data_dir, "train_data"),
        labels_csv=os.path.join(data_dir, "train_labels.csv"),
        classification_json=classification_json,
        transform=stat_transform,
        exclude_shreks=exclude_shreks,
        caccola_overlay=None 
    )

    # Use max available workers and large batch size for speed
    loader = DataLoader(
        temp_dataset, 
        batch_size=64, 
        shuffle=False, 
        num_workers=os.cpu_count() or 4, 
        pin_memory=True
    )

    pixel_sum = torch.zeros(3)
    pixel_sq_sum = torch.zeros(3)
    total_pixels = 0

    # Iterate over dataset
    from tqdm import tqdm # Ensure import exists
    for images, _ in tqdm(loader, desc="[DataModule] Scanning pixels"):
        # Sum over Batch, Height, Width -> Result is [3] (Channels)
        pixel_sum += images.sum(dim=[0, 2, 3])
        pixel_sq_sum += (images ** 2).sum(dim=[0, 2, 3])
        total_pixels += images.size(0) * images.size(2) * images.size(3)

    # Calculate final stats
    final_mean = pixel_sum / total_pixels
    final_var = (pixel_sq_sum / total_pixels) - (final_mean ** 2)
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
):
    """
    Complete data pipeline that:
    1. Removes shreks from training set based on classification JSON
    2. Creates train/val split with stratification
    3. Applies appropriate transforms (caccola overlay augmentation for train, none for val)
    4. Skips caccola augmentation for blob images
    5. Returns DataLoaders ready for training

    Args:
        data_dir: Root data directory containing train_data/, train_labels.csv
        classification_json: Path to JSON with shrek/blob/clean classification
        img_size: Target image size for the model
        batch_size: Batch size for DataLoaders
        val_split: Fraction of data to use for validation
        exclude_shreks: Whether to exclude shrek images
        mean: RGB means for normalization (computed from your dataset)
        std: RGB stds for normalization (computed from your dataset)
        seed: Random seed for reproducibility
        caccola_path: Path to caccola.png for overlay augmentation
        caccola_prob: Probability of applying caccola overlay (0 to disable)

    Returns:
        train_loader, val_loader, dataset_info (dict with class mappings etc.)
    """

    # --- NORMALIZATION LOGIC START ---
    if mean is None or std is None:
        stats_file = os.path.join(data_dir, f"stats_{img_size}.json")
        
        # 1. Try loading from cache
        if os.path.exists(stats_file):
            print(f"[DataModule] Loading cached stats from: {stats_file}")
            with open(stats_file, 'r') as f:
                stats = json.load(f)
                mean, std = stats['mean'], stats['std']
        
        # 2. Calculate if no cache exists
        else:
            mean, std = _calculate_dataset_stats(
                data_dir=data_dir,
                classification_json=classification_json,
                img_size=img_size,
                exclude_shreks=exclude_shreks
            )
            # Save to cache
            with open(stats_file, 'w') as f:
                json.dump({'mean': mean, 'std': std}, f)
    
    print(f"[DataModule] Using Mean: {[round(x,3) for x in mean]}, Std: {[round(x,3) for x in std]}")
    # --- NORMALIZATION LOGIC END ---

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
        transform=None,  # No transform yet
        exclude_shreks=exclude_shreks,
    )

    # Stratified split
    targets = full_dataset.targets
    indices = list(range(len(full_dataset)))
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_split, random_state=seed)
    train_idx, val_idx = next(sss.split(indices, targets))

    # Get transforms
    train_transform = get_train_transforms(img_size=img_size, mean=mean, std=std)
    val_transform = get_val_transforms(img_size=img_size, mean=mean, std=std)

    # Create separate datasets with appropriate transforms
    # Training dataset gets caccola overlay (blobs are skipped)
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
    }

    print("\n=== DataLoaders Ready ===")
    print(f"Train: {len(train_idx)} samples, Val: {len(val_idx)} samples")
    print(f"Batch size: {batch_size}, Image size: {img_size}x{img_size}")

    return train_loader, val_loader, dataset_info
