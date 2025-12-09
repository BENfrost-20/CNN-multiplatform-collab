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
    
    Checks the four outer bands (top, bottom, left, right) and computes their
    per-channel standard deviation. If any edge band has std < std_threshold,
    logs a warning.
    
    This is useful for debugging: call only when DEBUG_BORDERS=1 is set.
    
    Args:
        image_tensor: Tensor of shape [C, H, W], values in [0, 1] or [0, 255]
        sample_idx: Optional sample index for logging
        edge_width: Width of edge band to check (pixels)
        std_threshold: If std < this, consider edge uniform
    """
    if os.getenv("DEBUG_BORDERS", "0") != "1":
        return  # Skip if not debugging
    
    if image_tensor.ndim != 3:
        return
    
    c, h, w = image_tensor.shape
    
    # Check all four edges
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

# Check for XLA/TPU
try:
    import torch_xla
    import torch_xla.core.xla_model as xm
    XLA_AVAILABLE = True
except ImportError:
    XLA_AVAILABLE = False
    xm = None


def _is_xla_device(device) -> bool:
    """Check if device is TPU/XLA."""
    if device is None:
        return False
    device_str = str(device).lower()
    return 'xla' in device_str or 'tpu' in device_str


class MacenkoNormalizerGPU:
    """
    GPU-accelerated Macenko stain normalization using PyTorch.
    
    This version runs on GPU for faster batch preprocessing.
    Note: TPU/XLA is not supported for Macenko due to SVD/lstsq operations.
    For TPU, use CPU multiprocessing instead.
    """
    
    def __init__(self, device=None, target_stains=None):
        """
        Args:
            device: torch.device (cuda, mps, or cpu). TPU falls back to CPU.
            target_stains: Target stain vectors (2x3 matrix)
        """
        if device is None:
            if torch.cuda.is_available():
                device = torch.device("cuda")
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = torch.device("mps")
            else:
                device = torch.device("cpu")
        
        # Allow XLA/TPU devices to be used if provided. We'll try operations on
        # the given device and fall back to CPU per-image if an XLA-incompatible
        # operation raises an exception.
        
        self.device = device
        
        # Default target stain matrix (H&E reference)
        if target_stains is None:
            target_stains = np.array([
                [0.5626, 0.2159, 0.7201],  # Hematoxylin
                [0.7201, 0.8012, 0.0895]   # Eosin
            ])
        self.target_stains = torch.tensor(target_stains, dtype=torch.float32, device=self.device)
    
    def normalize_batch(self, images: torch.Tensor, luminosity_threshold=0.8) -> torch.Tensor:
        """
        Normalize a batch of H&E images using Macenko method on GPU.
        
        Args:
            images: Batch of RGB images (B, C, H, W) or (B, H, W, C), float32 [0, 1]
            luminosity_threshold: Threshold for tissue detection
            
        Returns:
            Normalized images in same format as input
        """
        # Ensure BCHW format
        if images.shape[-1] == 3:  # BHWC -> BCHW
            images = images.permute(0, 3, 1, 2)
        
        images = images.to(self.device)
        B, C, H, W = images.shape
        
        results = []
        for i in range(B):
            img = images[i]  # (C, H, W)
            normalized = self._normalize_single(img, luminosity_threshold)
            results.append(normalized)
        
        return torch.stack(results)
    
    def _normalize_single(self, img: torch.Tensor, luminosity_threshold=0.8) -> torch.Tensor:
        """Normalize a single image (C, H, W)."""
        C, H, W = img.shape
        
        # Reshape to (H*W, C)
        img_flat = img.permute(1, 2, 0).reshape(-1, 3)
        
        # Tissue mask (non-background pixels)
        luminosity = torch.sqrt(torch.sum(img_flat ** 2, dim=1))
        tissue_mask = luminosity < luminosity_threshold
        img_tissue = img_flat[tissue_mask]
        
        if img_tissue.shape[0] < 100:
            return img
        
        # Convert to optical density
        OD = -torch.log(img_tissue + 1e-6)
        
        # Remove transparent pixels
        OD_mask = torch.all(OD > 0.15, dim=1)
        OD_tissue = OD[OD_mask]
        
        if OD_tissue.shape[0] < 100:
            return img
        
        try:
            # SVD for stain separation
            U, S, Vh = torch.linalg.svd(OD_tissue.T, full_matrices=False)
            stain_directions = U[:, :2]
            
            # Project onto principal components
            proj = torch.matmul(OD_tissue, stain_directions)
            
            # Find angle extremes
            angles = torch.atan2(proj[:, 1], proj[:, 0])
            sorted_indices = torch.argsort(angles)
            
            n_pixels = angles.shape[0]
            min_idx = int(n_pixels * 0.01)
            max_idx = int(n_pixels * 0.99)
            
            min_vec = OD_tissue[sorted_indices[min_idx]]
            max_vec = OD_tissue[sorted_indices[max_idx]]
            
            # Build and normalize stain matrix
            stain_matrix = torch.stack([min_vec, max_vec])
            stain_matrix = stain_matrix / torch.norm(stain_matrix, dim=1, keepdim=True)
            
            # Ensure H is first
            if stain_matrix[0, 0] < stain_matrix[1, 0]:
                stain_matrix = stain_matrix[[1, 0], :]
            
            # Calculate concentrations via least squares
            concentrations = torch.linalg.lstsq(stain_matrix.T, OD.T).solution.T
            
            # Normalize concentrations - use kthvalue instead of quantile for better compatibility
            k = max(1, int(concentrations.shape[0] * 0.99))
            max_conc_0 = torch.kthvalue(concentrations[:, 0], k).values
            max_conc_1 = torch.kthvalue(concentrations[:, 1], k).values
            max_conc = torch.stack([max_conc_0, max_conc_1])
            max_conc = torch.where(max_conc == 0, torch.ones_like(max_conc), max_conc)
            concentrations = concentrations / max_conc
            
            # Apply target stains
            OD_normalized = torch.matmul(concentrations, self.target_stains)
            
            # Convert back to RGB
            img_normalized = torch.exp(-OD_normalized)
            img_normalized = torch.clamp(img_normalized, 0, 1)
            
            # Reconstruct full image
            result = torch.ones(H * W, 3, device=self.device)
            result[tissue_mask] = img_normalized
            result = result.reshape(H, W, 3).permute(2, 0, 1)
            
            return result
            
        except Exception:
            # If something fails on this device (e.g., XLA doesn't support
            # a particular linear algebra op), fall back to the robust
            # numpy CPU implementation for this single image and return
            # the converted tensor. This allows preprocessing to still run
            # in mixed environments where TPU may be available for other ops.
            try:
                # Convert tensor to uint8 HWC numpy
                img_np = (img.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
                cpu_norm = MacenkoNormalizer()
                out_np = cpu_norm.normalize(img_np)
                out_t = torch.tensor(out_np.astype(np.float32) / 255.0).permute(2, 0, 1).to(self.device)
                return out_t
            except Exception:
                return img
    
    def normalize(self, img: np.ndarray, luminosity_threshold=0.8) -> np.ndarray:
        """
        Normalize a single numpy image (for compatibility).
        
        Args:
            img: RGB image (H, W, 3), uint8
            
        Returns:
            Normalized image (H, W, 3), uint8
        """
        img_tensor = torch.tensor(img, dtype=torch.float32, device=self.device) / 255.0
        img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W)
        
        result = self.normalize_batch(img_tensor, luminosity_threshold)
        result = result[0].permute(1, 2, 0).cpu().numpy()  # (H, W, C)
        
        return (result * 255).astype(np.uint8)


class ReinhardNormalizerGPU:
    """
    GPU-accelerated Reinhard color normalization using PyTorch.
    
    This version runs on GPU for faster batch preprocessing.
    Note: TPU/XLA may have issues with matrix inverse - falls back to CPU if needed.
    """
    
    def __init__(self, device=None, target_means=None, target_stds=None):
        """
        Args:
            device: torch.device (cuda, mps, or cpu). TPU falls back to CPU.
            target_means: Target LAB means [L, A, B]
            target_stds: Target LAB stds [L, A, B]
        """
        if device is None:
            if torch.cuda.is_available():
                device = torch.device("cuda")
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = torch.device("mps")
            else:
                device = torch.device("cpu")
        
        # Allow XLA/TPU devices to be used if provided. We'll try operations on
        # the given device and fall back to CPU per-batch if an XLA-incompatible
        # operation raises an exception.
        
        self.device = device
        
        # Default target statistics
        if target_means is None:
            target_means = [70.0, 0.0, 0.0]
        if target_stds is None:
            target_stds = [10.0, 10.0, 10.0]
            
        self.target_means = torch.tensor(target_means, dtype=torch.float32, device=self.device)
        self.target_stds = torch.tensor(target_stds, dtype=torch.float32, device=self.device)
        
        # RGB to LAB conversion matrices (D65 illuminant)
        self.rgb_to_xyz = torch.tensor([
            [0.412453, 0.357580, 0.180423],
            [0.212671, 0.715160, 0.072169],
            [0.019334, 0.119193, 0.950227]
        ], dtype=torch.float32, device=self.device)
        
        self.xyz_ref = torch.tensor([0.95047, 1.0, 1.08883], dtype=torch.float32, device=self.device)
        
        # Pre-compute inverse matrix for efficiency
        self.xyz_to_rgb = torch.linalg.inv(self.rgb_to_xyz)
    
    def _rgb_to_lab(self, rgb: torch.Tensor) -> torch.Tensor:
        """Convert RGB (B, C, H, W) to LAB color space."""
        B, C, H, W = rgb.shape
        
        # Reshape for matrix multiplication: (B, H, W, C)
        rgb_hwc = rgb.permute(0, 2, 3, 1)
        
        # RGB to XYZ
        xyz = torch.matmul(rgb_hwc, self.rgb_to_xyz.T)
        
        # Normalize by reference white
        xyz = xyz / self.xyz_ref
        
        # XYZ to LAB
        epsilon = 0.008856
        kappa = 903.3
        
        mask = xyz > epsilon
        xyz_f = torch.where(mask, xyz ** (1/3), (kappa * xyz + 16) / 116)
        
        L = 116 * xyz_f[..., 1] - 16
        A = 500 * (xyz_f[..., 0] - xyz_f[..., 1])
        B_ch = 200 * (xyz_f[..., 1] - xyz_f[..., 2])
        
        lab = torch.stack([L, A, B_ch], dim=-1)  # (B, H, W, 3)
        return lab.permute(0, 3, 1, 2)  # (B, C, H, W)
    
    def _lab_to_rgb(self, lab: torch.Tensor) -> torch.Tensor:
        """Convert LAB (B, C, H, W) to RGB color space."""
        B, C, H, W = lab.shape
        
        # Reshape: (B, H, W, C)
        lab_hwc = lab.permute(0, 2, 3, 1)
        
        L, A, B_ch = lab_hwc[..., 0], lab_hwc[..., 1], lab_hwc[..., 2]
        
        # LAB to XYZ
        fy = (L + 16) / 116
        fx = A / 500 + fy
        fz = fy - B_ch / 200
        
        epsilon = 0.008856
        kappa = 903.3
        
        x = torch.where(fx ** 3 > epsilon, fx ** 3, (116 * fx - 16) / kappa)
        y = torch.where(L > kappa * epsilon, ((L + 16) / 116) ** 3, L / kappa)
        z = torch.where(fz ** 3 > epsilon, fz ** 3, (116 * fz - 16) / kappa)
        
        xyz = torch.stack([x, y, z], dim=-1) * self.xyz_ref
        
        # XYZ to RGB (use pre-computed inverse)
        rgb_hwc = torch.matmul(xyz, self.xyz_to_rgb.T)
        rgb_hwc = torch.clamp(rgb_hwc, 0, 1)
        
        return rgb_hwc.permute(0, 3, 1, 2)  # (B, C, H, W)
    
    def normalize_batch(self, images: torch.Tensor) -> torch.Tensor:
        """
        Normalize a batch of images using Reinhard method on GPU.
        
        Args:
            images: Batch of RGB images (B, C, H, W), float32 [0, 1]
            
        Returns:
            Normalized images (B, C, H, W)
        """
        images = images.to(self.device)

        try:
            # Convert to LAB
            lab = self._rgb_to_lab(images)

            # Calculate per-image statistics
            # Shape: (B, C, 1, 1)
            img_means = lab.mean(dim=(2, 3), keepdim=True)
            img_stds = lab.std(dim=(2, 3), keepdim=True)
            img_stds = torch.where(img_stds == 0, torch.ones_like(img_stds), img_stds)

            # Normalize to target statistics
            target_means = self.target_means.view(1, 3, 1, 1)
            target_stds = self.target_stds.view(1, 3, 1, 1)

            lab_normalized = (lab - img_means) / img_stds
            lab_normalized = lab_normalized * target_stds + target_means

            # Convert back to RGB
            rgb_normalized = self._lab_to_rgb(lab_normalized)

            return rgb_normalized
        except Exception:
            # Fall back to CPU numpy implementation for the whole batch
            try:
                imgs_np = (images.permute(0, 2, 3, 1).cpu().numpy() * 255.0).astype(np.uint8)
                cpu_norm = ReinhardNormalizer()
                out_list = [cpu_norm.normalize(img) for img in imgs_np]
                out_np = np.stack(out_list, axis=0).astype(np.float32) / 255.0
                out_t = torch.tensor(out_np).permute(0, 3, 1, 2).to(self.device)
                return out_t
            except Exception:
                return images
    
    def normalize(self, img: np.ndarray) -> np.ndarray:
        """
        Normalize a single numpy image (for compatibility).
        
        Args:
            img: RGB image (H, W, 3), uint8
            
        Returns:
            Normalized image (H, W, 3), uint8
        """
        img_tensor = torch.tensor(img, dtype=torch.float32, device=self.device) / 255.0
        img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W)
        
        result = self.normalize_batch(img_tensor)
        result = result[0].permute(1, 2, 0).cpu().numpy()  # (H, W, C)
        
        return (result * 255).astype(np.uint8)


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
            angle_sorted_indices = np.argsort(angles)
            
            # Get pixels at 1st and 99th percentile by index
            min_idx_pos = int(len(angles) * 0.01)
            max_idx_pos = int(len(angles) * 0.99)
            min_vec = OD_tissue[angle_sorted_indices[min_idx_pos]]
            max_vec = OD_tissue[angle_sorted_indices[max_idx_pos]]
            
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
    
    Can use either Macenko or Reinhard method, with optional GPU acceleration.
    """
    
    def __init__(self, method='macenko', use_gpu=False, device=None, always_apply=False, p=1.0):
        """
        Args:
            method: 'macenko' or 'reinhard'
            use_gpu: If True, use GPU-accelerated normalizer
            device: torch.device for GPU normalizer (auto-detected if None)
            always_apply: Always apply transform
            p: Probability of applying transform
        """
        super(StainNormalizationTransform, self).__init__(always_apply, p)
        
        if use_gpu:
            if method == 'macenko':
                self.normalizer = MacenkoNormalizerGPU(device=device)
            elif method == 'reinhard':
                self.normalizer = ReinhardNormalizerGPU(device=device)
            else:
                raise ValueError(f"Unknown method: {method}. Use 'macenko' or 'reinhard'")
        else:
            if method == 'macenko':
                self.normalizer = MacenkoNormalizer()
            elif method == 'reinhard':
                self.normalizer = ReinhardNormalizer()
            else:
                raise ValueError(f"Unknown method: {method}. Use 'macenko' or 'reinhard'")
        
        self.method = method
        self.use_gpu = use_gpu
    
    def apply(self, img, **params):
        """Apply stain normalization to image."""
        return self.normalizer.normalize(img)


def preprocess_dataset_gpu(
    input_dir: str,
    output_dir: str,
    method: str = 'macenko',
    batch_size: int = 32,
    img_size: int = 352,
    device=None,
    num_workers: int = 4,
):
    """
    GPU-accelerated batch preprocessing of the entire dataset.
    
    This function processes images in batches on GPU, which is much faster
    than CPU-based per-image normalization.
    
    Note: TPU/XLA is NOT supported for stain normalization due to unsupported
    operations (SVD, lstsq, linalg.inv). If TPU is detected, the normalizer
    will automatically fall back to CPU for the normalization operations.
    For TPU environments, consider using CPU multiprocessing instead.
    
    Args:
        input_dir: Directory containing input images
        output_dir: Directory to save normalized images
        method: 'macenko' or 'reinhard'
        batch_size: Number of images per batch (adjust based on GPU memory)
        img_size: Target image size for resizing
        device: torch.device (auto-detected if None). TPU falls back to CPU.
        num_workers: Number of workers for data loading
    
    Example:
        preprocess_dataset_gpu(
            input_dir='data/train_data',
            output_dir='data_preprocessed/train_data',
            method='macenko',
            batch_size=64,
            device=torch.device('cuda')
        )
    """
    import os
    from PIL import Image
    
    # Auto-detect device
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    
    # Warn if TPU is detected
    if _is_xla_device(device):
        print("[GPU Preprocessing] WARNING: TPU/XLA detected. Stain normalization will use CPU.")
        print("[GPU Preprocessing] For better performance on TPU, use CPU multiprocessing instead.")
    
    print(f"[GPU Preprocessing] Using device: {device}")
    print(f"[GPU Preprocessing] Method: {method}, Batch size: {batch_size}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize GPU normalizer
    if method == 'macenko':
        normalizer = MacenkoNormalizerGPU(device=device)
    elif method == 'reinhard':
        normalizer = ReinhardNormalizerGPU(device=device)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Get list of images (skip masks)
    image_files = [
        f for f in os.listdir(input_dir)
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff', '.bmp'))
        and not f.lower().startswith('mask')
        and '_mask' not in f.lower()
    ]
    total_images = len(image_files)
    skipped_masks = len([
        f for f in os.listdir(input_dir)
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff', '.bmp'))
        and (f.lower().startswith('mask') or '_mask' in f.lower())
    ])
    
    print(f"[GPU Preprocessing] Found {total_images} images to process ({skipped_masks} masks skipped)")
    
    # Process in batches
    processed = 0
    for batch_start in tqdm(range(0, total_images, batch_size), desc="Processing batches"):
        batch_end = min(batch_start + batch_size, total_images)
        batch_files = image_files[batch_start:batch_end]
        
        # Load batch
        batch_images = []
        valid_files = []
        for fname in batch_files:
            try:
                img_path = os.path.join(input_dir, fname)
                img = cv2.imread(img_path)
                if img is None:
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                # Resize if needed
                if img.shape[0] != img_size or img.shape[1] != img_size:
                    img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
                
                batch_images.append(img)
                valid_files.append(fname)
            except Exception as e:
                print(f"Warning: Could not load {fname}: {e}")
                continue
        
        if len(batch_images) == 0:
            continue
        
        # Convert to tensor batch
        batch_tensor = torch.stack([
            torch.tensor(img, dtype=torch.float32) / 255.0 
            for img in batch_images
        ])
        batch_tensor = batch_tensor.permute(0, 3, 1, 2)  # (B, H, W, C) -> (B, C, H, W)
        
        # Normalize on GPU
        try:
            with torch.no_grad():
                if method == 'reinhard':
                    normalized_batch = normalizer.normalize_batch(batch_tensor)
                else:
                    normalized_batch = normalizer.normalize_batch(batch_tensor)
            
            # Save results
            normalized_batch = normalized_batch.permute(0, 2, 3, 1).cpu().numpy()  # (B, H, W, C)
            
            for i, fname in enumerate(valid_files):
                out_path = os.path.join(output_dir, fname)
                img_out = (normalized_batch[i] * 255).astype(np.uint8)
                img_out = cv2.cvtColor(img_out, cv2.COLOR_RGB2BGR)
                cv2.imwrite(out_path, img_out)
            
            processed += len(valid_files)
            
        except Exception as e:
            print(f"Warning: Batch processing failed, falling back to CPU for this batch: {e}")
            # Fallback to CPU for this batch
            cpu_normalizer = MacenkoNormalizer() if method == 'macenko' else ReinhardNormalizer()
            for i, (img, fname) in enumerate(zip(batch_images, valid_files)):
                try:
                    img_normalized = cpu_normalizer.normalize(img)
                    out_path = os.path.join(output_dir, fname)
                    img_out = cv2.cvtColor(img_normalized, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(out_path, img_out)
                    processed += 1
                except Exception as e2:
                    print(f"Warning: Could not process {fname}: {e2}")
    
    print(f"[GPU Preprocessing] ✓ Processed {processed}/{total_images} images ({skipped_masks} masks skipped)")
    print(f"[GPU Preprocessing] Output saved to: {output_dir}")
    
    return processed


def _process_single_image_worker(args):
    """
    Worker function for multiprocessing-based image preprocessing.
    
    Must be defined at module level to be picklable by multiprocessing.Pool.
    
    Args:
        args: Tuple of (fname, input_dir, output_dir, img_size, method)
        
    Returns:
        Tuple of (fname, success_or_skip, error_message)
        where success_or_skip is True (success), False (error), or 'skipped' (mask file)
    """
    fname, input_dir, output_dir, img_size, method = args
    
    # Skip mask images
    fname_lower = fname.lower()
    if fname_lower.startswith('mask') or '_mask' in fname_lower:
        return (fname, 'skipped', None)
    
    try:
        # Create normalizer in worker process
        if method == 'macenko':
            normalizer = MacenkoNormalizer()
        else:
            normalizer = ReinhardNormalizer()
        
        img_path = os.path.join(input_dir, fname)
        img = cv2.imread(img_path)
        if img is None:
            return (fname, False, "Could not read image")
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Resize if needed
        if img.shape[0] != img_size or img.shape[1] != img_size:
            img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
        
        # Normalize
        img_normalized = normalizer.normalize(img)
        
        # Save
        out_path = os.path.join(output_dir, fname)
        img_out = cv2.cvtColor(img_normalized, cv2.COLOR_RGB2BGR)
        cv2.imwrite(out_path, img_out)
        
        return (fname, True, None)
    except Exception as e:
        return (fname, False, str(e))


def preprocess_dataset_multiprocessing(
    input_dir: str,
    output_dir: str,
    method: str = 'macenko',
    img_size: int = 352,
    num_workers: int = None,
):
    """
    CPU multiprocessing-based batch preprocessing of the entire dataset.
    
    This is the recommended approach for TPU environments since TPU doesn't
    support the linear algebra operations required for stain normalization.
    Uses all available CPU cores for parallel processing.
    
    Args:
        input_dir: Directory containing input images
        output_dir: Directory to save normalized images
        method: 'macenko' or 'reinhard'
        img_size: Target image size for resizing
        num_workers: Number of parallel workers (default: all CPU cores)
    
    Example:
        preprocess_dataset_multiprocessing(
            input_dir='data/train_data',
            output_dir='data_preprocessed/train_data',
            method='macenko',
            num_workers=8
        )
    """
    import os
    from multiprocessing import Pool, cpu_count
    
    if num_workers is None:
        num_workers = cpu_count()
    
    print(f"[CPU Preprocessing] Using {num_workers} workers")
    print(f"[CPU Preprocessing] Method: {method}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Get list of images (skip masks)
    image_files = [
        f for f in os.listdir(input_dir)
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff', '.bmp'))
        and not f.lower().startswith('mask')
        and '_mask' not in f.lower()
    ]
    total_images = len(image_files)
    skipped_masks = len([
        f for f in os.listdir(input_dir)
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff', '.bmp'))
        and (f.lower().startswith('mask') or '_mask' in f.lower())
    ])
    
    print(f"[CPU Preprocessing] Found {total_images} images to process ({skipped_masks} masks skipped)")
    
    # Validate method
    if method not in ('macenko', 'reinhard'):
        raise ValueError(f"Unknown method: {method}. Use 'macenko' or 'reinhard'.")
    
    # Create argument tuples for the worker function
    # Each tuple contains: (fname, input_dir, output_dir, img_size, method)
    worker_args = [
        (fname, input_dir, output_dir, img_size, method)
        for fname in image_files
    ]
    
    # Process in parallel using module-level worker function
    processed = 0
    failed = 0
    skipped_masks = 0
    with Pool(num_workers) as pool:
        results = list(tqdm(
            pool.imap(_process_single_image_worker, worker_args),
            total=total_images,
            desc="Processing images"
        ))
    
    for fname, status, error in results:
        if status == 'skipped':
            skipped_masks += 1
        elif status is True:
            processed += 1
        else:
            failed += 1
            if error:
                print(f"Warning: Failed to process {fname}: {error}")
    
    print(f"[CPU Preprocessing] ✓ Processed {processed}/{total_images - skipped_masks} images ({skipped_masks} masks skipped, {failed} failed)")
    print(f"[CPU Preprocessing] Output saved to: {output_dir}")
    
    return processed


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

    skipped_count = 0
    for filename in files:
        filepath = os.path.join(input_dir, filename)
        img = cv2.imread(filepath)
        if img is None:
            print(f"Warning: Could not read image {filepath}, skipping.")
            skipped_count += 1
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
    if skipped_count > 0:
        print(f"Note: {skipped_count} images were skipped due to read errors.")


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


def make_loader(ds, batch_size, shuffle, drop_last, sampler=None):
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

    # Build kwargs conditionally to avoid prefetch_factor error when num_workers=0
    # shuffle must be False when a sampler is provided to avoid PyTorch errors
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
        loader_kwargs["prefetch_factor"] = 4  # Load 4 batches ahead

    return DataLoader(**loader_kwargs)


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

        # Load labels with error handling for missing or corrupt CSV files
        try:
            labels_df = pd.read_csv(labels_csv)
        except FileNotFoundError:
            raise FileNotFoundError(f"Labels CSV not found: {labels_csv}")
        except pd.errors.ParserError as e:
            raise ValueError(f"Failed to parse labels CSV {labels_csv}: {e}")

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
        skipped_masks = 0
        for _, row in labels_df.iterrows():
            filename = row["sample_index"]
            filename_lower = filename.lower()
            if "_mask" in filename_lower or filename_lower.startswith("mask"):
                skipped_masks += 1
                continue
            if filename not in exclude_set:
                img_path = os.path.join(data_dir, filename)
                if os.path.exists(img_path):
                    label_idx = self.label_to_idx[row["label"]]
                    self.samples.append((img_path, label_idx))

        print(
            f"Dataset created with {len(self.samples)} samples ({self.num_classes} classes)"
        )
        print(f"Classes: {self.label_to_idx}")
        if skipped_masks:
            print(f"Skipped {skipped_masks} mask files (not used for training)")

    def __len__(self):
        """Returns the total number of samples in the dataset."""
        return len(self.samples)

    def __getitem__(self, idx):
        """
        Loads a single image and applies preprocessing pipeline.
        
        Pipeline:
        1. Load image from disk (BGR format)
        2. Crop tissue region (remove padding/background) if not using preprocessed data
        3. Convert to RGB
        4. Apply caccola overlay if enabled (not for blob images)
        5. Apply albumentations transforms
        6. (Optional) Debug check for residual uniform borders
        
        Args:
            idx: Index of sample to load
        
        Returns:
            Tuple of (image_tensor, label_index)
        """
        img_path, label = self.samples[idx]
        filename = os.path.basename(img_path)

        # Load image with OpenCV (BGR)
        image = cv2.imread(img_path)

        # Gracefully handle missing/corrupt files to avoid crashing mid-epoch
        if image is None:
            raise ValueError(f"Failed to read image: {img_path}")

        # Robustly crop tissue region (skip if data is preprocessed)
        if not self.skip_crop_borders:
            image = self._crop_tissue_region(image, min_aspect_ratio=0.3)

        # Convert to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Apply caccola overlay (skip for blob images)
        if self.caccola_overlay is not None and filename not in self.blob_filenames:
            image = self.caccola_overlay.apply(image)

        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed["image"]
        
        # Debug: check for residual uniform borders (only if DEBUG_BORDERS=1)
        if isinstance(image, torch.Tensor):
            debug_edge_uniformity(image, sample_idx=idx)

        return image, label

    def _crop_tissue_region(self, img, min_aspect_ratio=0.3):
        """
        Robustly removes scanner padding and background by detecting tissue region.
        
        This function identifies the foreground (tissue) vs background (padding) by:
        1. Converting BGR to HSV and analyzing color saturation/value
        2. Using Otsu's threshold on the saturation channel to detect background
        3. Applying morphological operations to clean up the mask
        4. Finding the largest connected component (tissue region)
        5. Computing a tight bounding box around the tissue
        6. Cropping to this bounding box if large enough
        
        The approach is robust to:
        - Black borders (pure black = low saturation, low value)
        - White/grey padding (low saturation, high value)
        - Near-uniform colored frames (any color with low saturation)
        - Slightly worn edges (morphological operations remove small noise)
        
        Args:
            img: BGR image (numpy array, HxWx3, uint8)
            min_aspect_ratio: Minimum acceptable crop size relative to original.
                             If crop < min_aspect_ratio * min(H,W), return original.
        
        Returns:
            Cropped BGR image, or original if no valid tissue region found
        """
        if img is None:
            return img
        
        h, w = img.shape[:2]
        
        # Convert BGR to HSV for better background/foreground separation
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1]  # Saturation channel
        value = hsv[:, :, 2]        # Value channel
        
        # Background typically has very low saturation (nearly grey/white/black).
        # Tissue has higher saturation due to H&E stains.
        # Use Otsu's threshold on saturation to find foreground (tissue) mask.
        try:
            sat_thresh, sat_mask = cv2.threshold(
                saturation, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
        except Exception:
            # Fallback if Otsu fails (e.g., all uniform image)
            sat_mask = cv2.threshold(saturation, 30, 255, cv2.THRESH_BINARY)[1]
        
        # Also apply a threshold on value: remove nearly black pixels (value < 20)
        # to filter out pure black padding
        value_mask = cv2.threshold(value, 20, 255, cv2.THRESH_BINARY)[1]
        
        # Combine: foreground = high saturation AND not too dark
        foreground_mask = cv2.bitwise_and(sat_mask, value_mask)
        
        # Morphological operations to clean up small noise and fill small holes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        foreground_mask = cv2.morphologyEx(foreground_mask, cv2.MORPH_OPEN, kernel)  # Remove noise
        foreground_mask = cv2.morphologyEx(foreground_mask, cv2.MORPH_CLOSE, kernel)  # Fill holes
        
        # Find connected components and extract the largest one (tissue)
        num_labels, labels_map = cv2.connectedComponents(foreground_mask, connectivity=8)
        
        if num_labels <= 1:
            # No tissue region found; return original image
            return img
        
        # Find the largest connected component (excluding background label=0)
        largest_label = 1
        largest_area = cv2.countNonZero((labels_map == 1).astype(np.uint8))
        for label_id in range(2, num_labels):
            area = cv2.countNonZero((labels_map == label_id).astype(np.uint8))
            if area > largest_area:
                largest_area = area
                largest_label = label_id
        
        # Extract the tissue region mask
        tissue_mask = (labels_map == largest_label).astype(np.uint8) * 255
        
        # Find bounding box of the tissue region
        contours, _ = cv2.findContours(tissue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return img
        
        # Use the largest contour's bounding box
        c = max(contours, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(c)
        
        # Sanity check: only crop if the bounding box is reasonably large
        # (avoid cropping away most of the image due to noise)
        min_size = int(min_aspect_ratio * min(h, w))
        if bw >= min_size and bh >= min_size:
            return img[y : y + bh, x : x + bw]
        
        # If crop is too small, return original image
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
            # Validate indices are within bounds
            try:
                # Extract regions with additional bounds validation
                roi = img_result[y1_img:y2_img, x1_img:x2_img]
                caccola_region = caccola_rotated[y1_cac:y2_cac, x1_cac:x2_cac]
                
                # Check that shapes match for blending
                if roi.shape[:2] != caccola_region.shape[:2]:
                    return img_result  # Silently skip if shapes don't match

                # Alpha blending
                if caccola_region.shape[2] == 4:
                    alpha = caccola_region[:, :, 3:4] / 255.0
                    rgb = caccola_region[:, :, :3]

                    blended = (1 - alpha) * roi + alpha * rgb
                    img_result[y1_img:y2_img, x1_img:x2_img] = blended.astype(np.uint8)
            except (IndexError, ValueError) as e:
                # If any indexing error occurs, silently skip the augmentation
                pass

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
    
    NOTE: Tissue region cropping (removal of scanner padding/background) is applied
    BEFORE these transforms, in FilteredImageDataset.__getitem__ via _crop_tissue_region.
    This ensures the network only sees tissue content, not artificial frames.
    
    Transform pipeline:
    1. RandomResizedCrop: Crops 80-100% and resizes to img_size x img_size
       (provides spatial jitter on already-cropped tissue images)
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
        # RandomResizedCrop: Crops a random portion and resizes to target size.
        # This avoids padding and provides natural spatial augmentation.
        # scale=(0.8, 1.0): Crops 80-100% of image, ensuring visible content
        # ratio=(0.95, 1.05): Maintains near-square aspect ratio
        A.RandomResizedCrop(size=(img_size, img_size), scale=(0.8, 1.0), ratio=(0.95, 1.05), interpolation=cv2.INTER_LINEAR),
    ]
    
    # Add stain normalization ONLY if local=True (on-the-fly preprocessing)
    # NOTE: Macenko/Reinhard work on the full image content (no padding issues)
    #       RandomResizedCrop avoids padding entirely by cropping/resizing
    if local and stain_normalization in ['macenko', 'reinhard']:
        transforms_list.append(StainNormalizationTransform(method=stain_normalization, p=1.0))

    transforms_list.extend([
        # ========== AUGMENTATION SET (balanced for histo) ==========
        # Geometric invariance
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=20, p=0.4),

        # Color/intensity
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),
        A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=12, val_shift_limit=8, p=0.3),

        # Texture/blur + occlusion
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        A.CoarseDropout(
            max_holes=1,
            max_height=int(0.15 * img_size),
            max_width=int(0.15 * img_size),
            min_holes=1,
            min_height=int(0.05 * img_size),
            min_width=int(0.05 * img_size),
            p=0.3,
        ),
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
    - Resizes all images to img_size x img_size (no padding)
    - This ensures all batches have matching tensor dimensions
    - No augmentations for fair evaluation
    
    NOTE: Tissue region cropping (removal of scanner padding/background) is applied
    BEFORE these transforms, in FilteredImageDataset.__getitem__ via _crop_tissue_region.
    This ensures the network only sees tissue content, not artificial frames.
    
    Transform pipeline:
    1. Resize: Scale to img_size x img_size (enforces consistency, no padding)
    2. [Optional] Stain normalization (only if local=True)
    3. Normalize: Standardize using ImageNet or custom mean/std
    4. ToTensorV2: Convert to PyTorch tensor (CHW format, 0-1 range)
    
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
    use_weighted_sampler: bool = False,
    persist_preprocessed: bool = False,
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
        use_weighted_sampler: If True, use WeightedRandomSampler on the training subset for class balance
    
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

    stain_applied_offline = False

    # --- AUTO-PREPROCESSING (offline) ---
    # 1) With stain normalization: preprocess + normalize + filter
    # 2) Without stain normalization (None): just filter and copy clean images
    should_persist = (
        (not local)  # Always persist when local=False
        or (local and persist_preprocessed)  # Or when explicitly requested
    )

    if should_persist:
        preprocessed_dir = f"{data_dir}_preprocessed"
        preprocessed_train_path = os.path.join(preprocessed_dir, "train_data")
        preprocessed_labels_path = os.path.join(preprocessed_dir, "train_labels.csv")

        # Check if data is ALREADY preprocessed (either from explicit preprocessing cell or run_full_preprocessing)
        # We check: train_data/ exists, labels.csv exists, and has sufficient images
        image_count = 0
        if os.path.exists(preprocessed_train_path):
            image_count = len([f for f in os.listdir(preprocessed_train_path) 
                             if f.lower().endswith(('.jpg', '.png', '.jpeg', '.tiff', '.bmp'))])
        
        preprocessing_exists = (
            os.path.exists(preprocessed_train_path)
            and os.path.exists(preprocessed_labels_path)
            and image_count > 0
        )

        if not preprocessing_exists:
            print("\n" + "=" * 60)
            print("AUTO-PREPROCESSING ENABLED (persisted to disk)")
            print("=" * 60)
            if stain_normalization is not None:
                print(f"Preprocessing data with {stain_normalization} normalization...")
            else:
                print("Filtering and copying clean images (no stain normalization)...")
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
            print(f"[DataModule]   (Found {image_count} images in train_data/)")

        # Update paths to use preprocessed data; disable on-the-fly stain normalization
        data_dir = preprocessed_dir
        stain_normalization = None
        # Once data is on disk, treat as local=False for transforms/cropping logic
        local = False
        stain_applied_offline = True
    # --- AUTO-PREPROCESSING END ---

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

    # Optional class-balanced sampling for training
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

    # Create DataLoaders
    train_loader = make_loader(
        train_subset, batch_size=batch_size, shuffle=True, drop_last=True, sampler=sampler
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
        # Persist normalization stats so inference can mirror training distribution
        "mean": mean,
        "std": std,
        "stain_applied_offline": stain_applied_offline,
        "local": local,
        "persist_preprocessed": persist_preprocessed,
    }

    print("\n=== DataLoaders Ready ===")
    print(f"Train: {len(train_idx)} samples, Val: {len(val_idx)} samples")
    print(f"Batch size: {batch_size}, Image size: {img_size}x{img_size}")

    return train_loader, val_loader, dataset_info
