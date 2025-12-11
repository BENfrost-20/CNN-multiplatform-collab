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
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm


# =============================================================================
# Utility Functions for Border Detection
# =============================================================================

def debug_edge_uniformity(image_tensor, sample_idx=None, edge_width=10, std_threshold=1e-3):
    """
    Detect residual uniform borders in a tensor image [C,H,W].
    Checks the four outer bands (top, bottom, left, right).
    """
    if os.getenv("DEBUG_BORDERS", "0") != "1":
        return
    
    if image_tensor.ndim != 3:
        return
    
    edges = {
        "top": image_tensor[:, :edge_width, :],
        "bottom": image_tensor[:, -edge_width:, :],
        "left": image_tensor[:, :, :edge_width],
        "right": image_tensor[:, :, -edge_width:],
    }
    
    for edge_name, edge_band in edges.items():
        edge_std = edge_band.std()
        if edge_std < std_threshold:
            idx_str = f" {sample_idx}" if sample_idx is not None else ""
            print(f"[DataModule] Warning: uniform {edge_name} edge detected in sample{idx_str} (std={edge_std:.6f})")


# =============================================================================
# Color Normalization (Macenko & Reinhard)
# =============================================================================

class MacenkoNormalizer:
    """
    Macenko stain normalization for H&E histopathology images.
    """
    def __init__(self, target_concentrations=None, target_stains=None):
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
        img = img.astype(np.float32) / 255.0
        h, w, c = img.shape
        img_flat = img.reshape(-1, 3)
        
        luminosity = np.sqrt(np.sum(img_flat ** 2, axis=1))
        tissue_mask = luminosity < luminosity_threshold
        img_tissue = img_flat[tissue_mask]
        
        if len(img_tissue) < 100:
            return (img * 255).astype(np.uint8)
        
        OD = -np.log(img_tissue + 1e-6)
        OD_threshold = 0.15
        OD_mask = np.all(OD > OD_threshold, axis=1)
        OD_tissue = OD[OD_mask]
        
        if len(OD_tissue) < 100:
            return (img * 255).astype(np.uint8)
        
        try:
            U, s, Vt = np.linalg.svd(OD_tissue.T, full_matrices=False)
            stain_directions = U[:, :2]
            proj = np.dot(OD_tissue, stain_directions)
            angles = np.arctan2(proj[:, 1], proj[:, 0])
            angle_sorted_indices = np.argsort(angles)
            
            min_idx_pos = int(len(angles) * 0.01)
            max_idx_pos = int(len(angles) * 0.99)
            min_vec = OD_tissue[angle_sorted_indices[min_idx_pos]]
            max_vec = OD_tissue[angle_sorted_indices[max_idx_pos]]
            
            stain_matrix = np.array([min_vec, max_vec])
            stain_matrix = stain_matrix / np.linalg.norm(stain_matrix, axis=1, keepdims=True)
            
            if stain_matrix[0, 0] < stain_matrix[1, 0]:
                stain_matrix = stain_matrix[[1, 0], :]
            
        except np.linalg.LinAlgError:
            return (img * 255).astype(np.uint8)
        
        concentrations = np.linalg.lstsq(stain_matrix.T, OD.T, rcond=None)[0].T
        max_concentrations = np.percentile(concentrations, 99, axis=0)
        max_concentrations[max_concentrations == 0] = 1.0
        concentrations = concentrations / max_concentrations
        
        OD_normalized = np.dot(concentrations, self.target_stains)
        img_normalized = np.exp(-OD_normalized)
        img_normalized = np.clip(img_normalized, 0, 1)
        
        result = np.ones((h * w, 3))
        result[tissue_mask] = img_normalized
        result = result.reshape(h, w, 3)
        
        return (result * 255).astype(np.uint8)


class ReinhardNormalizer:
    """
    Reinhard color normalization for histopathology images.
    """
    def __init__(self, target_means=None, target_stds=None):
        if target_means is None:
            self.target_means = np.array([70.0, 0.0, 0.0])
        else:
            self.target_means = np.array(target_means)
        if target_stds is None:
            self.target_stds = np.array([10.0, 10.0, 10.0])
        else:
            self.target_stds = np.array(target_stds)
    
    def normalize(self, img):
        img_lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
        img_means = np.mean(img_lab, axis=(0, 1))
        img_stds = np.std(img_lab, axis=(0, 1))
        img_stds[img_stds == 0] = 1.0
        img_normalized = (img_lab - img_means) / img_stds
        img_normalized = img_normalized * self.target_stds + self.target_means
        img_normalized = np.clip(img_normalized, 0, 255).astype(np.uint8)
        return cv2.cvtColor(img_normalized, cv2.COLOR_LAB2RGB)


class StainNormalizationTransform(A.ImageOnlyTransform):
    """
    Albumentations-compatible transform for stain normalization.
    """
    def __init__(self, method='macenko', always_apply=False, p=1.0):
        super(StainNormalizationTransform, self).__init__(always_apply, p)
        if method == 'macenko':
            self.normalizer = MacenkoNormalizer()
        elif method == 'reinhard':
            self.normalizer = ReinhardNormalizer()
        else:
            raise ValueError(f"Unknown method: {method}. Use 'macenko' or 'reinhard'")
        self.method = method
    
    def apply(self, img, **params):
        return self.normalizer.normalize(img)


# =============================================================================
# Transforms
# =============================================================================

def get_train_transforms(
    img_size: int = 512,
    mean: list = None,
    std: list = None,
    stain_normalization: str = None,
    local: bool = False,
    augment: bool = True,
):
    """
    Create Albumentations transform pipeline for training data.
    """
    if not augment:
        return get_val_transforms(
            img_size=img_size, mean=mean, std=std, 
            stain_normalization=stain_normalization, local=local
        )

    if mean is None:
        mean = [0.485, 0.456, 0.406]
    if std is None:
        std = [0.229, 0.224, 0.225]

    transforms_list = [
        A.RandomResizedCrop(size=(img_size, img_size), scale=(0.85, 1.0), ratio=(0.95, 1.05), interpolation=cv2.INTER_LINEAR),
    ]
    
    if local and stain_normalization in ['macenko', 'reinhard']:
        transforms_list.append(StainNormalizationTransform(method=stain_normalization, p=1.0))

    transforms_list.extend([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=20, p=0.5),
        A.RandomBrightnessContrast(p=0.5),
        A.HueSaturationValue(p=0.3),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        A.CoarseDropout(
            max_holes=1, max_height=int(0.1*img_size), max_width=int(0.1*img_size),
            min_holes=1, min_height=16, min_width=16, p=0.3
        ),
        A.GaussNoise(p=0.2),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])
    return A.Compose(transforms_list)


def get_val_transforms(img_size: int = 224, mean: list = None, std: list = None,
                      stain_normalization: str = None, local: bool = False):
    if mean is None:
        mean = [0.485, 0.456, 0.406]
    if std is None:
        std = [0.229, 0.224, 0.225]

    transforms_list = [
        A.Resize(height=img_size, width=img_size, interpolation=cv2.INTER_LINEAR),
    ]
    
    if local and stain_normalization in ['macenko', 'reinhard']:
        transforms_list.append(StainNormalizationTransform(method=stain_normalization, p=1.0))
    
    transforms_list.extend([
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])
    return A.Compose(transforms_list)


# =============================================================================
# Helper Utilities
# =============================================================================

def make_split(train_ds, val_pct):
    if hasattr(train_ds, "targets"):
        targets = train_ds.targets
    elif hasattr(train_ds, "labels"):
        targets = train_ds.labels
    else:
        raise AttributeError("Dataset must have 'targets' or 'labels' attribute for stratified split.")

    indices = list(range(len(train_ds)))
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_pct, random_state=42)
    train_idx, val_idx = next(sss.split(indices, targets))
    train_subset = torch.utils.data.Subset(train_ds, train_idx)
    val_subset = torch.utils.data.Subset(train_ds, val_idx)
    return train_subset, val_subset


def make_loader(ds, batch_size, shuffle, drop_last, sampler=None):
    import os
    num_workers = 0 if os.name == 'nt' else min(4, os.cpu_count() or 1)
    loader_kwargs = {
        "dataset": ds,
        "batch_size": batch_size,
        "sampler": sampler,
        "shuffle": (sampler is None) and shuffle,
        "drop_last": drop_last,
        "num_workers": num_workers,
        "pin_memory": True,
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 4
    return DataLoader(**loader_kwargs)


# =============================================================================
# Dataset Classes
# =============================================================================

class CaccolaOverlay:
    """Data augmentation class that overlays Shrek cutout."""
    def __init__(self, caccola_path: str = "caccola.png", scale_range: tuple = (0.1, 0.3), p: float = 0.5):
        self.caccola_path = caccola_path
        self.scale_range = scale_range
        self.p = p
        self.caccola = None
        if os.path.exists(caccola_path):
            self.caccola = cv2.imread(caccola_path, cv2.IMREAD_UNCHANGED)
            if self.caccola is not None and self.caccola.shape[2] == 4:
                self.caccola = cv2.cvtColor(self.caccola, cv2.COLOR_BGRA2RGBA)
            print(f"Loaded caccola overlay from {caccola_path}")
        else:
            print(f"Warning: caccola.png not found at {caccola_path}")

    def apply(self, img: np.ndarray) -> np.ndarray:
        if self.caccola is None or random.random() > self.p:
            return img

        img_h, img_w = img.shape[:2]
        caccola_h, caccola_w = self.caccola.shape[:2]
        scale = random.uniform(*self.scale_range)
        target_size = int(min(img_h, img_w) * scale)

        aspect = caccola_w / caccola_h
        if aspect > 1:
            new_w = target_size
            new_h = int(target_size / aspect)
        else:
            new_h = target_size
            new_w = int(target_size * aspect)
        new_w = max(10, new_w)
        new_h = max(10, new_h)

        caccola_resized = cv2.resize(self.caccola, (new_w, new_h), interpolation=cv2.INTER_AREA)
        angle = random.uniform(0, 360)
        center = (new_w // 2, new_h // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

        cos = abs(rotation_matrix[0, 0])
        sin = abs(rotation_matrix[0, 1])
        new_w_rot = int(new_h * sin + new_w * cos)
        new_h_rot = int(new_h * cos + new_w * sin)
        rotation_matrix[0, 2] += (new_w_rot - new_w) / 2
        rotation_matrix[1, 2] += (new_h_rot - new_h) / 2

        caccola_rotated = cv2.warpAffine(
            caccola_resized, rotation_matrix, (new_w_rot, new_h_rot),
            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)
        )

        rot_h, rot_w = caccola_rotated.shape[:2]
        max_x = img_w - rot_w // 2
        max_y = img_h - rot_h // 2
        min_x = -rot_w // 2
        min_y = -rot_h // 2
        x = random.randint(min_x, max(min_x, max_x))
        y = random.randint(min_y, max(min_y, max_y))

        img_result = img.copy()
        x1_img, y1_img = max(0, x), max(0, y)
        x2_img, y2_img = min(img_w, x + rot_w), min(img_h, y + rot_h)
        x1_cac, y1_cac = max(0, -x), max(0, -y)
        x2_cac = x1_cac + (x2_img - x1_img)
        y2_cac = y1_cac + (y2_img - y1_img)

        if x2_img > x1_img and y2_img > y1_img:
            try:
                roi = img_result[y1_img:y2_img, x1_img:x2_img]
                caccola_region = caccola_rotated[y1_cac:y2_cac, x1_cac:x2_cac]
                if roi.shape[:2] == caccola_region.shape[:2] and caccola_region.shape[2] == 4:
                    alpha = caccola_region[:, :, 3:4] / 255.0
                    rgb = caccola_region[:, :, :3]
                    blended = (1 - alpha) * roi + alpha * rgb
                    img_result[y1_img:y2_img, x1_img:x2_img] = blended.astype(np.uint8)
            except (IndexError, ValueError):
                pass
        return img_result


class FilteredImageDataset(Dataset):
    """Custom PyTorch Dataset for loading and preprocessing."""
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
        self.data_dir = data_dir
        self.transform = transform
        self.caccola_overlay = caccola_overlay
        self.blob_filenames = blob_filenames or set()
        self.skip_crop_borders = skip_crop_borders

        try:
            labels_df = pd.read_csv(labels_csv)
        except FileNotFoundError:
            raise FileNotFoundError(f"Labels CSV not found: {labels_csv}")
        except pd.errors.ParserError as e:
            raise ValueError(f"Failed to parse labels CSV {labels_csv}: {e}")

        unique_labels = sorted(labels_df["label"].unique())
        self.label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
        self.idx_to_label = {idx: label for label, idx in self.label_to_idx.items()}
        self.num_classes = len(unique_labels)

        exclude_set = set()
        if classification_json and os.path.exists(classification_json):
            with open(classification_json, "r") as f:
                classification = json.load(f)
            if exclude_shreks:
                exclude_set.update(set(classification.get("shreks", [])))
                print(f"Excluding {len(classification.get('shreks', []))} shrek images")
            if exclude_caccolas:
                exclude_set.update(set(classification.get("blobs", [])))
                print(f"Excluding {len(classification.get('blobs', []))} blob images")

        self.samples = []
        for _, row in labels_df.iterrows():
            filename = row["sample_index"]
            if filename not in exclude_set:
                img_path = os.path.join(data_dir, filename)
                if os.path.exists(img_path):
                    self.samples.append((img_path, self.label_to_idx[row["label"]]))

        print(f"Dataset created with {len(self.samples)} samples ({self.num_classes} classes)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        filename = os.path.basename(img_path)
        image = cv2.imread(img_path)
        if image is None:
            raise ValueError(f"Failed to read image: {img_path}")

        if not self.skip_crop_borders:
            image = self._crop_tissue_region(image, min_aspect_ratio=0.3)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.caccola_overlay is not None and filename not in self.blob_filenames:
            image = self.caccola_overlay.apply(image)

        if self.transform:
            transformed = self.transform(image=image)
            image = transformed["image"]
        
        if isinstance(image, torch.Tensor):
            debug_edge_uniformity(image, sample_idx=idx)

        return image, label

    def _crop_tissue_region(self, img, min_aspect_ratio=0.3):
        if img is None: return img
        h, w = img.shape[:2]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1]
        value = hsv[:, :, 2]
        
        try:
            _, sat_mask = cv2.threshold(saturation, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        except Exception:
            _, sat_mask = cv2.threshold(saturation, 30, 255, cv2.THRESH_BINARY)
        
        _, value_mask = cv2.threshold(value, 20, 255, cv2.THRESH_BINARY)
        foreground_mask = cv2.bitwise_and(sat_mask, value_mask)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        foreground_mask = cv2.morphologyEx(foreground_mask, cv2.MORPH_OPEN, kernel)
        foreground_mask = cv2.morphologyEx(foreground_mask, cv2.MORPH_CLOSE, kernel)
        
        num_labels, labels_map = cv2.connectedComponents(foreground_mask, connectivity=8)
        if num_labels <= 1: return img
        
        largest_label = 1
        largest_area = cv2.countNonZero((labels_map == 1).astype(np.uint8))
        for label_id in range(2, num_labels):
            area = cv2.countNonZero((labels_map == label_id).astype(np.uint8))
            if area > largest_area:
                largest_area = area
                largest_label = label_id
        
        tissue_mask = (labels_map == largest_label).astype(np.uint8) * 255
        contours, _ = cv2.findContours(tissue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours: return img
        
        c = max(contours, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(c)
        min_size = int(min_aspect_ratio * min(h, w))
        if bw >= min_size and bh >= min_size:
            return img[y : y + bh, x : x + bw]
        return img

    @property
    def targets(self):
        return [label for _, label in self.samples]


# =============================================================================
# Dataset Stats
# =============================================================================

def _calculate_dataset_stats(data_dir, classification_json, img_size, exclude_shreks):
    """
    Helper function that computes dataset normalization statistics.
    """
    print(f"\n[DataModule] ⚠️ No stats provided. Calculating on full dataset ({img_size}x{img_size})...")

    stat_transform = A.Compose([
        A.Resize(height=img_size, width=img_size, interpolation=cv2.INTER_LINEAR),
        A.Normalize(mean=(0, 0, 0), std=(1, 1, 1), max_pixel_value=255.0),
        ToTensorV2(),
    ])

    temp_dataset = FilteredImageDataset(
        data_dir=os.path.join(data_dir, "train_data"),
        labels_csv=os.path.join(data_dir, "train_labels.csv"),
        classification_json=classification_json,
        transform=stat_transform,
        exclude_shreks=exclude_shreks,
        caccola_overlay=None,
        skip_crop_borders=False 
    )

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

    for images, _ in tqdm(loader, desc="[DataModule] Scanning pixels"):
        pixel_sum += images.sum(dim=[0, 2, 3])
        pixel_sq_sum += (images**2).sum(dim=[0, 2, 3])
        total_pixels += images.size(0) * images.size(2) * images.size(3)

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
    use_weighted_sampler: bool = False,
    persist_preprocessed: bool = False,
    use_preprocessing: bool = True,
    use_augmentation: bool = True,
):
    """
    Complete data pipeline orchestrator.
    """
    from my_lib.preprocessing import run_full_preprocessing

    stain_applied_offline = False

    # --- 1. PREPROCESSING SWITCH LOGIC ---
    if not use_preprocessing:
        original_data_dir = data_dir
        if not data_dir.endswith("_preprocessed"):
            preprocessed_dir = f"{data_dir}_preprocessed"
        else:
            preprocessed_dir = data_dir

        if os.path.exists(preprocessed_dir):
            print(f"\n[DataModule] use_preprocessing=False: Switching data source to '{preprocessed_dir}'")
            data_dir = preprocessed_dir
            local = False 
            stain_normalization = None 
            stain_applied_offline = True
            
            src_json = os.path.join(original_data_dir, os.path.basename(classification_json))
            dst_json = os.path.join(preprocessed_dir, os.path.basename(classification_json))
            if os.path.exists(src_json) and not os.path.exists(dst_json):
                shutil.copy(src_json, dst_json)
                classification_json = dst_json
            elif os.path.exists(dst_json):
                classification_json = dst_json
        else:
            print(f"\n[DataModule] WARNING: use_preprocessing=False but '{preprocessed_dir}' not found.")
            print(f"Falling back to raw '{data_dir}' with NO preprocessing (raw images).")
            local = False
            stain_normalization = None
            
    else:
        local = True
        print(f"\n[DataModule] use_preprocessing=True: Using raw data from '{data_dir}' with on-the-fly processing.")

    # --- 2. STATS CALCULATION ---
    if mean is None or std is None:
        stats_file = os.path.join(data_dir, f"stats_{img_size}.json")
        if os.path.exists(stats_file):
            print(f"[DataModule] Loading cached stats from: {stats_file}")
            with open(stats_file, "r") as f:
                stats = json.load(f)
                mean, std = stats["mean"], stats["std"]
        else:
            mean, std = _calculate_dataset_stats(
                data_dir=data_dir,
                classification_json=classification_json,
                img_size=img_size,
                exclude_shreks=exclude_shreks,
            )
            with open(stats_file, "w") as f:
                json.dump({"mean": mean, "std": std}, f)

    print(f"[DataModule] Using Mean: {[round(x, 3) for x in mean]}, Std: {[round(x, 3) for x in std]}")

    train_data_path = os.path.join(data_dir, "train_data")
    labels_csv_path = os.path.join(data_dir, "train_labels.csv")

    blob_filenames = set()
    if classification_json and os.path.exists(classification_json):
        with open(classification_json, "r") as f:
            classification = json.load(f)
        blob_filenames = set(classification.get("blobs", []))

    effective_caccola_prob = caccola_prob if use_augmentation else 0.0
    exclude_caccolas = (effective_caccola_prob == 0.0)

    caccola_overlay = None
    if effective_caccola_prob > 0:
        caccola_overlay = CaccolaOverlay(
            caccola_path=caccola_path,
            scale_range=(0.1, 0.3),
            p=effective_caccola_prob,
        )
        if blob_filenames:
            print(f"Skipping caccola overlay for {len(blob_filenames)} blob images")

    full_dataset = FilteredImageDataset(
        data_dir=train_data_path,
        labels_csv=labels_csv_path,
        classification_json=classification_json,
        transform=None,
        exclude_shreks=exclude_shreks,
        exclude_caccolas=exclude_caccolas,
    )

    targets = full_dataset.targets
    indices = list(range(len(full_dataset)))
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_split, random_state=seed)
    train_idx, val_idx = next(sss.split(indices, targets))

    train_transform = get_train_transforms(
        img_size=img_size, 
        mean=mean, 
        std=std,
        stain_normalization=stain_normalization,
        local=local,
        augment=use_augmentation
    )
    val_transform = get_val_transforms(
        img_size=img_size, 
        mean=mean, 
        std=std,
        stain_normalization=stain_normalization,
        local=local
    )

    should_skip_borders = (not local)

    train_dataset = FilteredImageDataset(
        data_dir=train_data_path,
        labels_csv=labels_csv_path,
        classification_json=classification_json,
        transform=train_transform,
        exclude_shreks=exclude_shreks,
        exclude_caccolas=exclude_caccolas,
        caccola_overlay=caccola_overlay,
        blob_filenames=blob_filenames,
        skip_crop_borders=should_skip_borders, 
    )
    train_subset = torch.utils.data.Subset(train_dataset, train_idx)

    val_dataset = FilteredImageDataset(
        data_dir=train_data_path,
        labels_csv=labels_csv_path,
        classification_json=classification_json,
        transform=val_transform,
        exclude_shreks=exclude_shreks,
        exclude_caccolas=exclude_caccolas,
        skip_crop_borders=should_skip_borders,
    )
    val_subset = torch.utils.data.Subset(val_dataset, val_idx)

    sampler = None
    if use_weighted_sampler:
        train_labels = [targets[i] for i in train_idx]
        class_counts = np.bincount(train_labels, minlength=full_dataset.num_classes)
        class_weights = 1.0 / np.maximum(class_counts, 1)
        sample_weights = [class_weights[label] for label in train_labels]
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )
        print(f"[DataModule] Using WeightedRandomSampler with class weights: {class_weights.tolist()}")

    train_loader = make_loader(
        train_subset, batch_size=batch_size, shuffle=True, drop_last=True, sampler=sampler
    )
    val_loader = make_loader(
        val_subset, batch_size=batch_size, shuffle=False, drop_last=False
    )

    dataset_info = {
        "num_classes": full_dataset.num_classes,
        "label_to_idx": full_dataset.label_to_idx,
        "idx_to_label": full_dataset.idx_to_label,
        "train_size": len(train_idx),
        "val_size": len(val_idx),
        "img_size": img_size,
        "mean": mean,
        "std": std,
        "stain_applied_offline": stain_applied_offline,
        "local": local,
        "persist_preprocessed": persist_preprocessed,
        "use_augmentation": use_augmentation,
        "use_preprocessing": use_preprocessing,
        "data_dir_used": data_dir
    }

    print("\n=== DataLoaders Ready ===")
    print(f"Train: {len(train_idx)} samples, Val: {len(val_idx)} samples")
    print(f"Batch size: {batch_size}, Image size: {img_size}x{img_size}")
    print(f"Settings: Preprocessing={use_preprocessing} (Source: {data_dir}), Augmentation={use_augmentation}")

    return train_loader, val_loader, dataset_info

# =============================================================================
# Test Dataset
# =============================================================================

class TestDataset(torch.utils.data.Dataset):
    """
    PyTorch Dataset for loading test images without labels.
    """
    def __init__(self, test_dir: str, transform=None, crop_borders: bool = True):
        import cv2
        self.test_dir = test_dir
        self.transform = transform
        self.cv2 = cv2
        self.crop_borders = crop_borders

        self.image_files = sorted(
            [
                f
                for f in os.listdir(test_dir)
                if f.lower().endswith((".png", ".jpg", ".jpeg"))
                and not f.lower().startswith("mask")
            ]
        )
        print(f"Test dataset: {len(self.image_files)} images (Crop borders: {self.crop_borders})")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        filename = self.image_files[idx]
        img_path = os.path.join(self.test_dir, filename)
        image = self.cv2.imread(img_path)

        if self.crop_borders:
            image = self._crop_black_borders(image, tol=10)

        image = self.cv2.cvtColor(image, self.cv2.COLOR_BGR2RGB)

        if self.transform:
            transformed = self.transform(image=image)
            image = transformed["image"]

        return image, filename

    def _crop_black_borders(self, img, tol=10):
        if img is None: return img
        gray = self.cv2.cvtColor(img, self.cv2.COLOR_BGR2GRAY)
        _, mask = self.cv2.threshold(gray, tol, 255, self.cv2.THRESH_BINARY)
        contours, _ = self.cv2.findContours(mask, self.cv2.RETR_EXTERNAL, self.cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c = max(contours, key=self.cv2.contourArea)
            x, y, w, h = self.cv2.boundingRect(c)
            if w > 50 and h > 50:
                return img[y : y + h, x : x + w]
        return img