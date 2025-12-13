import json
import math
import os
import random
import shutil

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.transforms.v2 as transforms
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


# =============================================================================
# Image Preprocessing Utilities
# =============================================================================


def crop_black_borders(
    img: np.ndarray, tol: int = 10, mask: np.ndarray = None
) -> tuple:
    """
    Removes black padding/gradients by finding bounding box of non-black pixels.
    Optionally crops a corresponding mask using the same boundaries.

    Args:
        img: Input image (BGR or RGB format)
        tol: Tolerance threshold for what counts as black
        mask: Optional mask to crop using the same boundaries as the image

    Returns:
        If mask is None: cropped image
        If mask is provided: tuple of (cropped_image, cropped_mask)
    """
    if img is None:
        return (img, mask) if mask is not None else img

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    _, thresh_mask = cv2.threshold(gray, tol, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(
        thresh_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        if w > 50 and h > 50:
            cropped_img = img[y : y + h, x : x + w]
            if mask is not None:
                cropped_mask = mask[y : y + h, x : x + w]
                return cropped_img, cropped_mask
            return cropped_img

    return (img, mask) if mask is not None else img


def remove_background(
    img: np.ndarray, blur_ksize: int = 5, remove_specs: bool = True
) -> np.ndarray:
    """
    Remove background from H&E histopathology images using HSV saturation channel.

    This method is more robust than grayscale thresholding for Core Needle Biopsies
    because it can detect faint pink tissue (stroma) that appears almost white in
    grayscale but has high saturation in color space.

    Pipeline:
    1. Convert BGR to HSV color space
    2. Extract Saturation channel (S) - tissue has high saturation, background low
    3. Apply Gaussian blur to reduce noise
    4. Use Otsu's thresholding to automatically find tissue/background boundary
    5. Apply morphological operations to clean mask (remove specs, fill holes)
    6. Replace background pixels with black

    Args:
        img: Input image (BGR format from cv2.imread)
        blur_ksize: Kernel size for Gaussian blur (must be odd, default 5)
        remove_specs: Whether to remove small isolated specs/noise (default True)

    Returns:
        Image with background removed (replaced with black)
    """
    if img is None:
        return img

    # Step 1: Convert BGR to HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Step 2: Extract Saturation channel
    # Background (white/gray) has low saturation (~0)
    # Tissue (pink/purple) has high saturation even if pale
    saturation = hsv[:, :, 1]

    # Step 3: Apply Gaussian blur to smooth out noise
    blurred = cv2.GaussianBlur(saturation, (blur_ksize, blur_ksize), 0)

    # Old (Otsu) - The computer decides, usually picks ~25-40, which is too high
    # _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # New (Manual) - You decide.
    # Saturation ranges from 0 to 255. Background is usually 0-5.
    # Setting this to 10 captures even the faintest pink whisper of tissue.
    _, mask = cv2.threshold(blurred, 10, 255, cv2.THRESH_BINARY)
    # Step 5: Morphological operations to clean mask
    if remove_specs:
        # Remove small isolated specs/noise with opening (erosion + dilation)
        # This removes small white dots that are disconnected from main tissue
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small, iterations=2)

    # Fill small holes in tissue with closing (dilation + erosion)
    # This makes tissue regions solid and removes small gaps
    kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_large)

    if remove_specs:
        # Additional area filtering: remove very small connected components
        # Find all connected components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )

        # Calculate minimum area threshold (e.g., 0.01% of image area)
        min_area = int(0.001 * mask.shape[0] * mask.shape[1])

        # Create new mask keeping only large components
        filtered_mask = np.zeros_like(mask)
        for i in range(1, num_labels):  # Skip background (label 0)
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= min_area:
                filtered_mask[labels == i] = 255

        mask = filtered_mask

    # Step 6: Apply mask to original image (background becomes white)
    result = img.copy()
    result[mask == 0] = 255

    return result


def pad_to_divisible(image: np.ndarray, tile_size: int) -> np.ndarray:
    """
    Pad image so dimensions are divisible by tile_size.

    Args:
        image: Input image (H, W, C)
        tile_size: Size of tiles that will be extracted

    Returns:
        Padded image with dimensions divisible by tile_size
    """
    h, w = image.shape[:2]

    # Calculate padding needed
    pad_h = (tile_size - h % tile_size) % tile_size
    pad_w = (tile_size - w % tile_size) % tile_size

    if pad_h == 0 and pad_w == 0:
        return image

    # Pad with white (255, 255, 255) to match background color after background removal
    padded = cv2.copyMakeBorder(
        image,
        top=0,
        bottom=pad_h,
        left=0,
        right=pad_w,
        borderType=cv2.BORDER_CONSTANT,
        value=(255, 255, 255),
    )
    return padded


def _create_before_after_viz(
    original_bgr: np.ndarray, preprocessed_bgr: np.ndarray
) -> np.ndarray:
    """
    Create side-by-side visualization of original and preprocessed images.

    Args:
        original_bgr: Original image in BGR format
        preprocessed_bgr: Preprocessed image in BGR format (after cropping and background removal)

    Returns:
        Side-by-side comparison image in BGR format
    """
    # Resize both to same height for comparison (max 1000px)
    max_height = 1000

    h_orig, w_orig = original_bgr.shape[:2]
    h_prep, w_prep = preprocessed_bgr.shape[:2]

    # Scale to same height
    target_height = min(max_height, max(h_orig, h_prep))

    scale_orig = target_height / h_orig
    scale_prep = target_height / h_prep

    orig_resized = cv2.resize(
        original_bgr,
        (int(w_orig * scale_orig), target_height),
        interpolation=cv2.INTER_AREA,
    )

    prep_resized = cv2.resize(
        preprocessed_bgr,
        (int(w_prep * scale_prep), target_height),
        interpolation=cv2.INTER_AREA,
    )

    # Add labels
    orig_labeled = orig_resized.copy()
    prep_labeled = prep_resized.copy()

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(orig_labeled, "Original", (10, 30), font, 1, (0, 255, 0), 2)
    cv2.putText(prep_labeled, "Preprocessed", (10, 30), font, 1, (0, 255, 0), 2)

    # Concatenate horizontally with a small gap
    gap = np.ones((target_height, 10, 3), dtype=np.uint8) * 255
    result = np.hstack([orig_labeled, gap, prep_labeled])

    return result


def _create_tile_acceptance_map(
    image_rgb: np.ndarray, acceptance_map: list, tile_size: int, stride: int
) -> np.ndarray:
    """
    Create visualization showing which tiles were accepted/rejected.

    Args:
        image_rgb: Preprocessed image in RGB format
        acceptance_map: 2D list where 1=accepted, 0=rejected
        tile_size: Size of tiles
        stride: Stride between tiles

    Returns:
        Visualization image in BGR format with colored overlays
    """
    # Convert RGB to BGR for OpenCV
    viz = cv2.cvtColor(image_rgb.copy(), cv2.COLOR_RGB2BGR)

    # Create overlay
    overlay = viz.copy()

    h, w = viz.shape[:2]

    # Draw rectangles for each tile
    for i, row in enumerate(acceptance_map):
        for j, accepted in enumerate(row):
            y = i * stride
            x = j * stride

            # Color: Green for accepted, Red for rejected
            color = (0, 255, 0) if accepted else (0, 0, 255)

            # Draw filled rectangle on overlay
            cv2.rectangle(
                overlay,
                (x, y),
                (min(x + tile_size, w), min(y + tile_size, h)),
                color,
                -1,  # Filled
            )

    # Blend overlay with original
    viz = cv2.addWeighted(overlay, 0.4, viz, 0.6, 0)

    # Draw grid lines
    for i in range(len(acceptance_map)):
        y = i * stride
        cv2.line(viz, (0, y), (w, y), (128, 128, 128), 1)

    for j in range(len(acceptance_map[0]) if acceptance_map else 0):
        x = j * stride
        cv2.line(viz, (x, 0), (x, h), (128, 128, 128), 1)

    # Add legend
    legend_height = 60
    legend = np.ones((legend_height, w, 3), dtype=np.uint8) * 255

    cv2.rectangle(legend, (10, 10), (30, 30), (0, 255, 0), -1)
    cv2.putText(
        legend, "Accepted (kept)", (40, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1
    )

    cv2.rectangle(legend, (250, 10), (270, 30), (0, 0, 255), -1)
    cv2.putText(
        legend,
        "Rejected (pruned)",
        (280, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 0),
        1,
    )

    # Combine visualization with legend
    result = np.vstack([viz, legend])

    return result


def _create_grid_panel(
    images: list, grid_size: int = 5, cell_size: int = 300
) -> np.ndarray:
    """
    Create a grid panel of preprocessed images with labels.

    Args:
        images: List of tuples (image_bgr, filename)
        grid_size: Number of images per row/column (default 5 for 5x5 grid)
        cell_size: Size of each cell in pixels (default 300)

    Returns:
        Grid panel image in BGR format
    """
    canvas = (
        np.ones((grid_size * cell_size, grid_size * cell_size, 3), dtype=np.uint8) * 255
    )

    for i, (img_bgr, filename) in enumerate(images[: grid_size * grid_size]):
        # Resize image to fit cell
        img_resized = cv2.resize(
            img_bgr, (cell_size, cell_size), interpolation=cv2.INTER_AREA
        )

        # Extract ID from filename
        text_id = os.path.splitext(filename)[0]

        # Draw text on image
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.6 if len(text_id) > 15 else 0.8
        thick = 2
        pos = (10, 30)

        # Black outline
        cv2.putText(img_resized, text_id, pos, font, scale, (0, 0, 0), thick + 2)
        # White text
        cv2.putText(img_resized, text_id, pos, font, scale, (255, 255, 255), thick)

        # Place in grid
        r, c = i // grid_size, i % grid_size
        canvas[
            r * cell_size : (r + 1) * cell_size, c * cell_size : (c + 1) * cell_size
        ] = img_resized

    return canvas


def _create_chimera_samples(
    output_dir: str,
    labels_df: pd.DataFrame,
    exclude_set: set,
    chimera_config: dict = None,
    verbose: bool = False
) -> list:
    """
    Create chimera samples by combining tiles from different classes.
    
    A chimera sample is constructed by gluing together tiles from different classes.
    The label is a fractional representation [0.5, 0.5, 0, 0] indicating the proportion
    of tiles from each class.
    
    Args:
        output_dir: Directory where preprocessed .pt files are stored
        labels_df: DataFrame with sample_index and label columns
        exclude_set: Set of excluded sample filenames
        chimera_config: Configuration dictionary with:
            - num_chimeras: Number of chimera samples (default 10)
            - num_classes_to_mix: How many classes to mix (2 or 3, default 2)
            - fractions: List of fraction distributions, e.g., [[0.5, 0.5], [0.7, 0.3]]
            - min_tiles_per_class: Minimum tiles from each class (default 10)
            - target_classes: Preferential class names to mix (default: None = all)
        verbose: Print detailed information
    
    Returns:
        List of dictionaries with 'sample_index' and 'label' keys for chimera samples
    """
    # Extract config with defaults
    if chimera_config is None:
        chimera_config = {}
    
    num_chimeras = chimera_config.get('num_chimeras', 10)
    num_classes_to_mix = chimera_config.get('num_classes_to_mix', 2)
    fractions = chimera_config.get('fractions', None)
    min_tiles_per_class = chimera_config.get('min_tiles_per_class', 10)
    target_classes = chimera_config.get('target_classes', None)
    
    # Validate num_classes_to_mix
    if num_classes_to_mix not in [2, 3]:
        print(f"Warning: num_classes_to_mix must be 2 or 3, got {num_classes_to_mix}. Using 2.")
        num_classes_to_mix = 2
    
    # Build default fractions if not provided
    if fractions is None:
        if num_classes_to_mix == 2:
            fractions = [[0.5, 0.5], [0.6, 0.4], [0.7, 0.3]]
        else:  # 3 classes
            fractions = [[0.33, 0.33, 0.34], [0.5, 0.3, 0.2]]
    
    # Get unique classes
    unique_classes = sorted(labels_df['label'].unique())
    num_total_classes = len(unique_classes)
    
    if verbose:
        print(f"Creating {num_chimeras} chimera samples")
        print(f"Mixing {num_classes_to_mix} classes per chimera")
        print(f"Available classes: {unique_classes}")
        print(f"Fraction distributions: {fractions}")
    
    # Group samples by class (excluding the excluded ones)
    class_to_samples = {cls: [] for cls in unique_classes}
    for _, row in labels_df.iterrows():
        filename = row['sample_index']
        if filename not in exclude_set:
            base_name = os.path.splitext(filename)[0]
            pt_path = os.path.join(output_dir, f"{base_name}.pt")
            if os.path.exists(pt_path):
                class_to_samples[row['label']].append(pt_path)
    
    # Filter out classes with no samples
    class_to_samples = {k: v for k, v in class_to_samples.items() if len(v) > 0}
    
    if verbose:
        for cls, samples in class_to_samples.items():
            print(f"  {cls}: {len(samples)} samples")
    
    chimera_labels = []
    
    for chimera_idx in range(num_chimeras):
        # Select classes to mix
        if target_classes and all(tc in class_to_samples for tc in target_classes):
            # Use target classes if specified and available
            available_targets = [tc for tc in target_classes if tc in class_to_samples]
            selected_classes = random.sample(available_targets, min(num_classes_to_mix, len(available_targets)))
            if len(selected_classes) < num_classes_to_mix:
                # Fill remaining with random classes
                remaining = [c for c in class_to_samples.keys() if c not in selected_classes]
                selected_classes.extend(random.sample(remaining, num_classes_to_mix - len(selected_classes)))
        else:
            # Random selection
            selected_classes = random.sample(list(class_to_samples.keys()), num_classes_to_mix)
        
        # Select a fraction distribution
        fraction_dist = random.choice(fractions)
        
        # Ensure fraction distribution matches number of classes
        if len(fraction_dist) != num_classes_to_mix:
            # Use uniform distribution
            fraction_dist = [1.0 / num_classes_to_mix] * num_classes_to_mix
        
        # Normalize fractions to ensure they sum to 1.0
        total_fraction = sum(fraction_dist)
        fraction_dist = [f / total_fraction for f in fraction_dist]
        
        # Load tiles from selected classes
        class_tiles = {}
        for cls in selected_classes:
            # Randomly select a sample from this class
            sample_path = random.choice(class_to_samples[cls])
            data = torch.load(sample_path, weights_only=False)
            
            if isinstance(data, dict):
                tiles = data['tiles']
            else:
                tiles = data
            
            class_tiles[cls] = tiles
        
        # Calculate total number of tiles needed
        # Find minimum number of available tiles across classes
        min_available_tiles = min(len(tiles) for tiles in class_tiles.values())
        
        # Set a reasonable total number of tiles for the chimera
        # Use the average number of tiles from source samples, but cap it
        avg_tiles = int(np.mean([len(tiles) for tiles in class_tiles.values()]))
        total_tiles = min(avg_tiles, min_available_tiles * num_classes_to_mix)
        total_tiles = max(total_tiles, min_tiles_per_class * num_classes_to_mix)
        
        if verbose:
            print(f"\nChimera {chimera_idx}: classes={selected_classes}, fractions={fraction_dist}, total_tiles={total_tiles}")
        
        # Sample tiles from each class according to fractions
        chimera_tiles = []
        chimera_roi_densities = []
        
        for cls, fraction in zip(selected_classes, fraction_dist):
            tiles = class_tiles[cls]
            num_tiles_from_class = int(total_tiles * fraction)
            
            # Ensure we don't exceed available tiles
            num_tiles_from_class = min(num_tiles_from_class, len(tiles))
            
            # Randomly sample tiles
            indices = random.sample(range(len(tiles)), num_tiles_from_class)
            sampled_tiles = tiles[indices]
            
            chimera_tiles.append(sampled_tiles)
            chimera_roi_densities.extend([0.0] * num_tiles_from_class)  # Default ROI density
            
            if verbose:
                print(f"  {cls}: sampled {num_tiles_from_class} tiles (fraction={fraction:.2f})")
        
        # Concatenate all tiles
        chimera_tiles_tensor = torch.cat(chimera_tiles, dim=0)
        
        # Shuffle the tiles to mix them
        shuffle_indices = torch.randperm(chimera_tiles_tensor.shape[0])
        chimera_tiles_tensor = chimera_tiles_tensor[shuffle_indices]
        chimera_roi_densities = [chimera_roi_densities[i] for i in shuffle_indices.tolist()]
        
        # Create label as fraction vector
        label_vector = [0.0] * num_total_classes
        for cls, fraction in zip(selected_classes, fraction_dist):
            cls_idx = unique_classes.index(cls)
            label_vector[cls_idx] = fraction
        
        # Format label as string (JSON-like)
        label_str = json.dumps(label_vector)
        
        # Save chimera sample
        chimera_filename = f"chimera_{chimera_idx:04d}.pt"
        chimera_path = os.path.join(output_dir, chimera_filename)
        
        chimera_data = {
            'tiles': chimera_tiles_tensor,
            'roi_densities': chimera_roi_densities,
            'roi_mask': None,  # No ROI mask for chimeras
            'orig_h': 0,  # Placeholder
            'orig_w': 0,  # Placeholder
        }
        
        torch.save(chimera_data, chimera_path)
        
        # Add to labels list
        chimera_labels.append({
            'sample_index': chimera_filename.replace('.pt', '.png'),  # Use .png extension for consistency
            'label': label_str
        })
        
        if verbose:
            print(f"  Saved {chimera_filename} with {len(chimera_tiles_tensor)} tiles")
            print(f"  Label vector: {label_vector}")
    
    return chimera_labels


def preprocess_images(
    input_dir: str,
    output_dir: str,
    labels_csv: str = None,
    preprocessing_params: dict = None,
    classification_json: str = None,
    exclude_list_json: str = None,
    exclude_shreks: bool = True,
    exclude_blobs: bool = False,
    save_visualizations: bool = False,
    viz_dir: str = None,
    is_test_set: bool = False,
    verbose: bool = False,
    create_chimeras: bool = False,
    chimera_config: dict = None
):
    """
    Preprocess all images: crop, remove background, extract tiles, normalize, save as .pt files.
    Run this once before training to prepare all tiles.

    This function:
    1. Loads the labels CSV to get list of images (or scans input_dir if is_test_set=True)
    2. Optionally filters out shreks/blobs based on classification JSON (train only)
    3. Optionally filters out manually excluded samples from exclude_list_json
    4. For each image:
       - Crops black borders
       - Removes background (HSV saturation-based tissue detection)
       - Removes random specs/noise (optional)
       - Pads to be divisible by tile_size
       - Converts to RGB
       - Extracts tiles
       - Filters out background-only tiles (keeps only tiles with sufficient tissue)
       - Normalizes tiles
       - Saves as .pt file (torch tensor)
    5. Copies/creates the labels CSV to output directory

    Args:
        input_dir: Directory containing raw images
        output_dir: Directory where preprocessed tiles will be saved
        labels_csv: Path to labels CSV file (required for train, optional for test)
        preprocessing_params: Dictionary with preprocessing parameters:
            - tile_size: Tile size (default 224)
            - stride: Stride for tile extraction (default: tile_size, i.e., no overlap)
            - blur_ksize: Kernel size for Gaussian blur (default 5, must be odd)
            - remove_specs: Whether to remove small isolated specs/noise (default True)
            - mask_only_mode: If True, skip background removal and apply ROI mask (default False)
            - tissue_threshold: Min fraction of non-background pixels to keep tile (default 0.025)
            - use_roi_masks: Whether to use ROI masks to filter tiles (default False)
            - roi_threshold: Min fraction of ROI pixels in tile to keep it (default 0.01)
            - mean: RGB means for normalization (default ImageNet)
            - std: RGB stds for normalization (default ImageNet)
        classification_json: Path to JSON with shrek/blob classification (train only)
        exclude_list_json: Path to JSON with manually excluded sample IDs
        exclude_shreks: Whether to exclude shrek images (train only)
        exclude_blobs: Whether to exclude blob images (train only)
        save_visualizations: Whether to save visualization images (default False)
        viz_dir: Directory to save visualizations (default: output_dir/../preprocessing_viz)
        is_test_set: If True, creates dummy labels CSV and skips filtering (default False)
        verbose: Print detailed progress information
        create_chimeras: Whether to create chimera samples (default False)
        chimera_config: Dictionary with chimera creation parameters:
            - num_chimeras: Number of chimera samples to create (default 10)
            - num_classes_to_mix: Number of classes to mix per chimera (2 or 3, default 2)
            - fractions: List of fraction distributions, e.g., [[0.5, 0.5], [0.7, 0.3]] (default uniform)
            - min_tiles_per_class: Minimum tiles to sample from each class (default 10)
            - target_classes: List of class names to preferentially mix (default: all classes)

    Returns:
        Dictionary with preprocessing statistics
    """
    os.makedirs(output_dir, exist_ok=True)

    # Extract preprocessing parameters with defaults
    if preprocessing_params is None:
        preprocessing_params = {}
    
    tile_size = preprocessing_params.get('tile_size', 224)
    stride = preprocessing_params.get('stride', tile_size)
    blur_ksize = preprocessing_params.get('blur_ksize', 5)
    remove_specs = preprocessing_params.get('remove_specs', True)
    mask_only_mode = preprocessing_params.get('mask_only_mode', False)
    tissue_threshold = preprocessing_params.get('tissue_threshold', 0.025)
    use_roi_masks = preprocessing_params.get('use_roi_masks', False)
    roi_threshold = preprocessing_params.get('roi_threshold', 0.01)
    mean = preprocessing_params.get('mean', [0.485, 0.456, 0.406])
    std = preprocessing_params.get('std', [0.229, 0.224, 0.225])
    remove_bg = not mask_only_mode  # Infer from mask_only_mode

    # Setup visualization directory
    if save_visualizations:
        if viz_dir is None:
            viz_dir = os.path.join(os.path.dirname(output_dir), "preprocessing_viz")
        os.makedirs(viz_dir, exist_ok=True)
        os.makedirs(os.path.join(viz_dir, "before_after"), exist_ok=True)
        os.makedirs(os.path.join(viz_dir, "tile_maps"), exist_ok=True)
        os.makedirs(os.path.join(viz_dir, "grid_panels"), exist_ok=True)
        print(f"Visualizations will be saved to: {viz_dir}")

        # Collect preprocessed images for grid panels
        preprocessed_images_collection = []

    # Get files to process
    if is_test_set:
        # For test set, scan directory directly - no CSV needed
        print(f"Test set mode: scanning {input_dir} for images...")
        files_to_process = sorted([
            f for f in os.listdir(input_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
            and not f.lower().startswith('mask')
        ])
        print(f"Found {len(files_to_process)} test images")
        labels_df = None  # No labels for test set
    else:
        # For train set, load existing labels
        if labels_csv is None:
            raise ValueError("labels_csv is required when is_test_set=False")
        labels_df = pd.read_csv(labels_csv)
        files_to_process = labels_df['sample_index'].tolist()
        print(f"Loaded {len(labels_df)} training samples from {labels_csv}")

    # Filter out problematic images (only for training set)
    exclude_set = set()

    if not is_test_set:
        # Add shreks/blobs from classification JSON
        if classification_json and os.path.exists(classification_json):
            with open(classification_json, "r") as f:
                classification = json.load(f)
            if exclude_shreks:
                exclude_set.update(classification.get("shreks", []))
            if exclude_blobs:
                exclude_set.update(classification.get("blobs", []))
            print(f"Excluding {len(exclude_set)} images from classification (shreks/blobs)")

        # Add manually excluded samples
        if exclude_list_json and os.path.exists(exclude_list_json):
            with open(exclude_list_json, "r") as f:
                exclude_data = json.load(f)
            manual_exclude = set(exclude_data.get("excluded_samples", []))
            exclude_set.update(manual_exclude)
            print(
                f"Excluding {len(manual_exclude)} manually flagged samples from {exclude_list_json}"
            )
            if len(manual_exclude) > 0:
                print(f"Manual exclusion examples: {list(manual_exclude)[:5]}")
        elif exclude_list_json:
            print(
                f"Warning: exclude_list_json specified but file not found: {exclude_list_json}"
            )

        print(f"Total samples to exclude: {len(exclude_set)}")
        if len(exclude_set) > 0:
            print(f"Exclusion set examples: {list(exclude_set)[:5]}")
    else:
        print("Test set mode: skipping exclusion filtering")

    mean = np.array(mean, dtype=np.float32)
    std = np.array(std, dtype=np.float32)
    print(f"Using provided normalization - Mean: {mean}, Std: {std}")

    # Process images
    stats = {
        "total_files": 0,
        "processed": 0,
        "excluded": 0,
        "failed": 0,
        "total_tiles": 0,
        "pruned_tiles": 0,
    }

    if verbose:
        print(f"\nPreprocessing images from {input_dir}...")
        print(f"Output directory: {output_dir}")
        print(f"Tile size: {tile_size}x{tile_size}, Stride: {stride}")
        print(f"Background removal: {'enabled' if remove_bg else 'disabled'}")
        print(f"Spec removal: {'enabled' if remove_specs else 'disabled'}")
        print(
            f"Tissue threshold: {tissue_threshold * 100:.1f}% (tiles with less tissue will be pruned)"
        )
        print(f"ROI mask filtering: {'enabled' if use_roi_masks else 'disabled'}")
        if use_roi_masks:
            print(
                f"ROI threshold: {roi_threshold * 100:.1f}% (tiles with less ROI will be pruned)"
            )
        print(f"Normalization: mean={mean.tolist()}, std={std.tolist()}")

    for filename in tqdm(files_to_process, desc="Processing"):
        stats["total_files"] += 1

        if filename in exclude_set:
            stats["excluded"] += 1
            continue

        input_path = os.path.join(input_dir, filename)
        # Change extension to .pt for torch tensor
        base_name = os.path.splitext(filename)[0]
        output_path = os.path.join(output_dir, f"{base_name}.pt")

        if not os.path.exists(input_path):
            stats["failed"] += 1
            continue

        # Load ROI mask if enabled
        roi_mask = None
        if use_roi_masks:
            mask_filename = f"mask_{base_name.split('_')[-1]}.png"
            mask_path = os.path.join(input_dir, mask_filename)
            if os.path.exists(mask_path):
                roi_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if roi_mask is not None:
                    # Binarize mask (255 -> 1, 0 -> 0)
                    roi_mask = (roi_mask > 127).astype(np.uint8)
            else:
                if verbose:
                    print(f"\nWarning: ROI mask not found for {filename}: {mask_path}")

        try:
            # Load image
            image = cv2.imread(input_path)
            if image is None:
                stats["failed"] += 1
                continue

            # Store original for visualization
            original_image = image.copy() if save_visualizations else None

            # Crop black borders (crop both image and mask together if mask exists)
            if roi_mask is not None:
                image, roi_mask = crop_black_borders(image, tol=10, mask=roi_mask)
            else:
                image = crop_black_borders(image, tol=10)

            # Apply mask pixel-by-pixel OR remove background
            if mask_only_mode and roi_mask is not None:
                # Mask-only mode: set non-ROI pixels to white
                image[roi_mask == 0] = 255
            elif remove_bg:
                # Traditional mode: remove background using HSV
                image = remove_background(
                    image, blur_ksize=blur_ksize, remove_specs=remove_specs
                )

            # Store preprocessed image for visualization (before padding)
            preprocessed_image = image.copy() if save_visualizations else None

            # Store original dimensions before padding
            orig_h, orig_w = image.shape[:2]

            # Pad to be divisible by tile_size
            image = pad_to_divisible(image, tile_size)

            # Pad ROI mask to match if it exists
            if roi_mask is not None:
                # Pad mask with zeros (no ROI in padded regions)
                h, w = image.shape[:2]
                pad_h = h - roi_mask.shape[0]
                pad_w = w - roi_mask.shape[1]
                if pad_h > 0 or pad_w > 0:
                    roi_mask = cv2.copyMakeBorder(
                        roi_mask,
                        top=0,
                        bottom=pad_h,
                        left=0,
                        right=pad_w,
                        borderType=cv2.BORDER_CONSTANT,
                        value=0,
                    )

            # Convert BGR to RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Extract tiles and filter out background-only tiles
            h, w = image.shape[:2]
            tiles = []
            roi_densities = []  # Track ROI density (fraction of ROI pixels) for each tile
            tile_acceptance_map = [] if save_visualizations else None

            for y in range(0, h - tile_size + 1, stride):
                row_tiles = []
                for x in range(0, w - tile_size + 1, stride):
                    tile = image[y : y + tile_size, x : x + tile_size]

                    # Calculate overlap with original (non-padded) region
                    # Only count pixels that fall within the original image bounds
                    y_end = min(y + tile_size, orig_h)
                    x_end = min(x + tile_size, orig_w)

                    # If tile extends beyond original image, only check the valid region
                    valid_h = max(0, y_end - y)
                    valid_w = max(0, x_end - x)

                    if valid_h == 0 or valid_w == 0:
                        # Tile is completely in padded region, skip it
                        stats["total_tiles"] += 1
                        stats["pruned_tiles"] += 1
                        if save_visualizations:
                            row_tiles.append(0)  # Rejected
                        continue

                    # Only check tissue content in the valid (non-padded) region
                    valid_tile = tile[:valid_h, :valid_w]

                    # Check tissue content (white background is 255, 255, 255)
                    # Compute fraction of non-white pixels in the valid region
                    white_mask = np.all(valid_tile >= 250, axis=-1)
                    tissue_fraction = 1.0 - (np.sum(white_mask) / (valid_h * valid_w))

                    # Binary mask for tissue acceptance
                    tissue_accepted = tissue_fraction >= tissue_threshold

                    # Binary mask for ROI acceptance (if enabled)
                    roi_accepted = True
                    roi_fraction = 0.0  # Default: no ROI
                    if use_roi_masks and roi_mask is not None:
                        # Extract corresponding region from ROI mask
                        roi_tile = roi_mask[y : y + tile_size, x : x + tile_size]
                        valid_roi_tile = roi_tile[:valid_h, :valid_w]

                        # Calculate fraction of ROI pixels in valid region
                        roi_fraction = np.sum(valid_roi_tile) / (valid_h * valid_w)
                        roi_accepted = roi_fraction >= roi_threshold

                    stats["total_tiles"] += 1

                    # Keep tile only if it passes BOTH tissue and ROI checks
                    if tissue_accepted and roi_accepted:
                        tiles.append(tile)
                        roi_densities.append(
                            float(roi_fraction)
                        )  # Store ROI density for this tile
                        if save_visualizations:
                            row_tiles.append(1)  # Accepted
                    else:
                        stats["pruned_tiles"] += 1
                        if save_visualizations:
                            row_tiles.append(0)  # Rejected

                        # Warning if tile has ROI but was pruned (likely due to tissue threshold)
                        if use_roi_masks and roi_mask is not None:
                            if roi_fraction > 0 and not tissue_accepted and verbose:
                                print(
                                    f"\nWarning: Tile with {roi_fraction * 100:.2f}% ROI pruned in {filename} at (y={y}, x={x}) - failed tissue threshold ({tissue_fraction * 100:.2f}% < {tissue_threshold * 100:.1f}%)"
                                )

                if save_visualizations:
                    tile_acceptance_map.append(row_tiles)

            if len(tiles) == 0:
                print(f"\nWarning: No tissue tiles found in {filename} (all pruned)")
                stats["failed"] += 1
                continue

            tiles = np.stack(tiles, axis=0)  # (N_tiles, tile_size, tile_size, 3)

            # Normalize tiles
            tiles = tiles.astype(np.float32) / 255.0
            tiles = (tiles - mean) / std

            # Convert to tensor: (N, H, W, C) -> (N, C, H, W)
            tiles_tensor = torch.from_numpy(tiles).permute(0, 3, 1, 2)

            # Save as dictionary with tiles and ROI density metadata
            data_dict = {
                "tiles": tiles_tensor,
                "roi_densities": roi_densities,  # List of floats, one per tile
                "roi_mask": roi_mask
                if roi_mask is not None
                else None,  # Preprocessed mask (H, W) or None
                "orig_h": orig_h,  # Original height before padding
                "orig_w": orig_w,  # Original width before padding
            }
            torch.save(data_dict, output_path)
            stats["processed"] += 1

            # Generate visualizations
            if save_visualizations:
                try:
                    # 1. Before/After comparison
                    viz_before_after = _create_before_after_viz(
                        original_image, preprocessed_image
                    )
                    before_after_path = os.path.join(
                        viz_dir, "before_after", f"{base_name}.jpg"
                    )
                    cv2.imwrite(before_after_path, viz_before_after)

                    # 2. Tile acceptance map
                    viz_tile_map = _create_tile_acceptance_map(
                        image, tile_acceptance_map, tile_size, stride
                    )
                    tile_map_path = os.path.join(
                        viz_dir, "tile_maps", f"{base_name}.jpg"
                    )
                    cv2.imwrite(tile_map_path, viz_tile_map)

                    # 3. Add to grid panel collection (store filename and preprocessed image)
                    preprocessed_images_collection.append(
                        (base_name, preprocessed_image)
                    )

                except Exception as viz_error:
                    if verbose:
                        print(
                            f"\nWarning: Failed to save visualizations for {filename}: {viz_error}"
                        )

        except Exception as e:
            if verbose:
                print(f"\nError processing {filename}: {e}")
            stats["failed"] += 1

    # Create chimera samples if requested (only for training set)
    chimera_labels = []
    if create_chimeras and not is_test_set and stats["processed"] > 0:
        print("\n=== Creating Chimera Samples ===")
        chimera_labels = _create_chimera_samples(
            output_dir=output_dir,
            labels_df=labels_df,
            exclude_set=exclude_set,
            chimera_config=chimera_config,
            verbose=verbose
        )
        print(f"Created {len(chimera_labels)} chimera samples")

    # Copy/create labels CSV to output directory (only for processed images)
    if stats["processed"] > 0:
        if is_test_set:
            # For test set, create labels CSV with 'Unknown' labels
            processed_files = sorted([
                f for f in os.listdir(output_dir)
                if f.endswith(".pt")
            ])
            # Convert .pt back to original extension
            original_files = [
                os.path.splitext(f)[0] + '.png'  # Assuming .png, adjust if needed
                for f in processed_files
            ]
            output_df = pd.DataFrame({
                'sample_index': original_files,
                'label': ['Unknown'] * len(original_files)
            })
            output_labels_path = os.path.join(
                os.path.dirname(output_dir), "test_labels_clean.csv"
            )
            output_df.to_csv(output_labels_path, index=False)
            print(f"\nCreated test labels file: {output_labels_path}")
        else:
            # For train set, filter labels to only include processed images
            processed_files = {
                os.path.splitext(f)[0] + os.path.splitext(labels_df.iloc[0]["sample_index"])[1]
                for f in os.listdir(output_dir)
                if f.endswith(".pt")
            }
            filtered_df = labels_df[labels_df["sample_index"].isin(processed_files)]
            
            # Add chimera samples to the labels
            if len(chimera_labels) > 0:
                chimera_df = pd.DataFrame(chimera_labels)
                filtered_df = pd.concat([filtered_df, chimera_df], ignore_index=True)
                print(f"Added {len(chimera_labels)} chimera samples to labels")
            
            output_labels_path = os.path.join(
                os.path.dirname(output_dir), "train_labels_clean.csv"
            )
            filtered_df.to_csv(output_labels_path, index=False)
            print(f"\nSaved filtered labels to: {output_labels_path}")

    print("\n=== Preprocessing Complete ===")
    print(f"Total files: {stats['total_files']}")
    print(f"Processed: {stats['processed']}")
    print(f"Excluded: {stats['excluded']}")
    print(f"Failed: {stats['failed']}")
    print("\nTile Statistics:")
    print(f"Total tiles extracted: {stats['total_tiles']}")
    print(
        f"Background tiles pruned: {stats['pruned_tiles']} ({stats['pruned_tiles'] / max(stats['total_tiles'], 1) * 100:.1f}%)"
    )
    print(f"Tissue tiles kept: {stats['total_tiles'] - stats['pruned_tiles']}")
    print(f"\nNormalization used - Mean: {mean.tolist()}, Std: {std.tolist()}")

    # Generate 5x5 grid panels if visualizations are enabled
    if save_visualizations and len(preprocessed_images_collection) > 0:
        print("\n=== Generating 5x5 Grid Panels ===")
        grid_size = 25  # 5x5 grid
        num_grids = (len(preprocessed_images_collection) + grid_size - 1) // grid_size

        for grid_idx in range(num_grids):
            start_idx = grid_idx * grid_size
            end_idx = min(start_idx + grid_size, len(preprocessed_images_collection))
            batch = preprocessed_images_collection[start_idx:end_idx]

            # Extract images and names in correct order (img, name) for _create_grid_panel
            batch_images = [(img, name) for name, img in batch]

            # Create grid panel
            grid_panel = _create_grid_panel(batch_images, grid_size=5, cell_size=300)

            # Save grid panel
            grid_path = os.path.join(viz_dir, "grid_panels", f"grid_{grid_idx:03d}.jpg")
            cv2.imwrite(grid_path, grid_panel)

        print(
            f"Created {num_grids} grid panel(s) with {len(preprocessed_images_collection)} images"
        )
        print(f"Grid panels saved to: {os.path.join(viz_dir, 'grid_panels')}")

    return stats


# =============================================================================
# Tiled Dataset (Simplified)
# =============================================================================

class TiledImageDataset(Dataset):
    """
    Simple dataset that loads pre-computed tiles from .pt files.

    Assumes tiles have already been:
    - Extracted from preprocessed images
    - Normalized
    - Saved as .pt tensor files

    Each sample returns (tiles, label) where tiles is (N_tiles, 3, tile_size, tile_size).
    """

    def __init__(
        self,
        data_dir: str,
        labels_csv: str,
        training: bool = True,
        enable_augmentation: bool = True,
        preload_in_memory: bool = False,
    ):
        """
        Args:
            data_dir: Path to directory with preprocessed .pt files
            labels_csv: Path to labels CSV file
            training: If True, apply aggressive augmentation during __getitem__
            enable_augmentation: If False, disable all augmentation even if training=True (default True)
            preload_in_memory: If True, load all data into RAM at initialization (faster but memory intensive)
        """
        self.data_dir = data_dir
        self.training = training
        self.enable_augmentation = enable_augmentation
        self.preload_in_memory = preload_in_memory

        # Load labels
        labels_df = pd.read_csv(labels_csv)

        # Create label encoding
        # Filter out chimera labels (those that start with '[')
        regular_labels = labels_df[~labels_df["label"].astype(str).str.startswith('[')]["label"]
        unique_labels = sorted(regular_labels.unique())
        self.label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
        self.idx_to_label = {idx: label for label, idx in self.label_to_idx.items()}
        self.num_classes = len(unique_labels)

        # Setup aggressive augmentation for training (only if enabled)
        if self.training and self.enable_augmentation:
            self.augmentation = transforms.Compose(
                [
                    # Automatic augmentation
                    transforms.TrivialAugmentWide(),
                    # Geometric transforms
                    transforms.RandomHorizontalFlip(p=0.2),
                    transforms.RandomVerticalFlip(p=0.2),
                ]
            )
        else:
            self.augmentation = None

        # Build samples list (only files that exist)
        self.samples = []
        self.preloaded_data = []  # Will store (tiles, roi_densities, roi_mask) tuples if preloading

        for _, row in labels_df.iterrows():
            filename = row["sample_index"]
            label_str = str(row["label"])
            
            # Convert to .pt filename
            base_name = os.path.splitext(filename)[0]
            pt_path = os.path.join(data_dir, f"{base_name}.pt")
            if os.path.exists(pt_path):
                # Check if this is a chimera sample (label is a JSON array)
                if label_str.startswith('['):
                    # Parse JSON array to tensor
                    label_vector = json.loads(label_str)
                    label_idx = torch.tensor(label_vector, dtype=torch.float32)
                else:
                    # Regular label - convert to index
                    label_idx = self.label_to_idx[label_str]
                
                self.samples.append((pt_path, label_idx))

        # Preload all data into memory if requested
        if self.preload_in_memory:
            print(f"Preloading {len(self.samples)} samples into memory...")
            for i, (pt_path, _) in enumerate(self.samples):
                data = torch.load(pt_path, weights_only=False)

                # Handle both old format (tensor) and new format (dict with ROI metadata)
                if isinstance(data, dict):
                    tiles = data["tiles"]
                    roi_densities = data.get("roi_densities", [0.0] * tiles.shape[0])
                    roi_mask = data.get("roi_mask", None)
                else:
                    tiles = data
                    roi_densities = [0.0] * tiles.shape[0]
                    roi_mask = None

                self.preloaded_data.append((tiles, roi_densities, roi_mask))

                if (i + 1) % 100 == 0:
                    print(f"  Loaded {i + 1}/{len(self.samples)} samples")

            print(f"✓ All {len(self.samples)} samples preloaded into memory")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        _, label = self.samples[idx]

        # Load tiles, ROI densities, and ROI mask (from memory or disk)
        if self.preload_in_memory:
            # Data already in memory - just retrieve it
            tiles, roi_densities, roi_mask = self.preloaded_data[idx]
            # Clone to avoid modifying cached data during augmentation
            tiles = tiles.clone()
        else:
            # Load from disk
            pt_path = self.samples[idx][0]
            data = torch.load(pt_path, weights_only=False)

            # Handle both old format (tensor) and new format (dict with ROI metadata)
            if isinstance(data, dict):
                tiles = data["tiles"]  # Shape: (N_tiles, 3, H, W)
                roi_densities = data.get(
                    "roi_densities", [0.0] * tiles.shape[0]
                )  # Default to 0.0 if missing
                roi_mask = data.get(
                    "roi_mask", None
                )  # Preprocessed mask (H, W) or None
            else:
                # Backward compatibility: old format is just the tensor
                tiles = data
                roi_densities = [0.0] * tiles.shape[0]  # No ROI info in old format
                roi_mask = None

        # Apply aggressive augmentation during training
        if (
            self.training
            and self.augmentation is not None
        ):
            # Apply same augmentation to all tiles from this image
            augmented_tiles = []
            for tile in tiles:
                # Apply transforms to individual tile
                augmented_tile = self.augmentation(tile)
                augmented_tiles.append(augmented_tile)
            tiles = torch.stack(augmented_tiles, dim=0)

        # Return tiles, label, ROI densities, and ROI mask
        return tiles, label, roi_densities, roi_mask

    @property
    def targets(self):
        """Returns list of all labels for stratified splitting."""
        return [label for _, label in self.samples]

    def get_tile_info(self, idx: int) -> dict:
        """Get tiling information for a specific sample."""
        pt_path, _ = self.samples[idx]
        data = torch.load(pt_path, weights_only=False)

        # Handle both old format (tensor) and new format (dict)
        if isinstance(data, dict):
            tiles = data["tiles"]
        else:
            tiles = data

        n_tiles = tiles.shape[0]
        tile_size = tiles.shape[2]  # Assuming square tiles

        return {
            "n_tiles": n_tiles,
            "tile_size": tile_size,
            "tile_shape": (tiles.shape[1], tiles.shape[2], tiles.shape[3]),  # (C, H, W)
        }


def tiled_collate_fn(batch):
    """
    Custom collate function for TiledImageDataset.

    Since each sample has variable number of tiles, we can either:
    1. Return a list of tensors (for batch_size > 1)
    2. Stack if using batch_size=1

    Returns:
        tiles_list: List of (N_tiles, 3, 224, 224) tensors
        labels: Tensor of labels
        roi_densities_list: List of ROI density lists (one list per sample)
        roi_masks_list: List of ROI masks (H, W) numpy arrays or None
    """
    tiles_list = [item[0] for item in batch]
    labels = torch.tensor([item[1] for item in batch])
    roi_densities_list = [item[2] for item in batch]
    roi_masks_list = [item[3] for item in batch]
    return tiles_list, labels, roi_densities_list, roi_masks_list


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
# Utility Functions
# =============================================================================


def compute_class_weights(labels_csv: str, method: str = "inverse_frequency") -> torch.Tensor:
    """
    Compute class weights for handling class imbalance.

    Args:
        labels_csv: Path to labels CSV file
        method: Method for computing weights:
            - "inverse_frequency": weight = total_samples / (num_classes * class_count)
            - "balanced": weight = 1 / class_count (normalized)

    Returns:
        Tensor of class weights ordered by class index
    """
    import pandas as pd
    
    # Load labels
    df = pd.read_csv(labels_csv)
    
    # Get class counts
    class_counts = df['label'].value_counts()
    total_samples = len(df)
    num_classes = len(class_counts)
    
    # Create label encoding (same order as TiledImageDataset)
    unique_labels = sorted(df['label'].unique())
    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    
    # Compute weights based on method
    if method == "inverse_frequency":
        # Weight inversely proportional to class frequency
        weights = torch.zeros(num_classes)
        for label, idx in label_to_idx.items():
            count = class_counts[label]
            weights[idx] = total_samples / (num_classes * count)
    elif method == "balanced":
        # Simply 1/count normalized
        weights = torch.zeros(num_classes)
        for label, idx in label_to_idx.items():
            count = class_counts[label]
            weights[idx] = 1.0 / count
        # Normalize to sum to num_classes
        weights = weights / weights.sum() * num_classes
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return weights


# =============================================================================
# Main Pipeline Function
# =============================================================================


def prepare_tiled_dataloaders(
    data_dir: str = "data",
    labels_csv: str = None,
    batch_size: int = 1,
    val_split: float = 0.2,
    enable_augmentation: bool = True,
    preload_in_memory: bool = False,
    seed: int = 42,
):
    """
    Create dataloaders for tiled MIL processing.

    NOTE: Assumes tiles in data_dir have been pre-computed using preprocess_images().

    Each sample returns (tiles, label) where tiles is (N_tiles, 3, tile_size, tile_size).
    Since N_tiles varies per image, batch_size=1 is recommended.

    Args:
        data_dir: Directory containing preprocessed .pt files
        labels_csv: Path to labels CSV (default: data_dir/../train_labels_clean.csv)
        batch_size: Batch size (default 1 since tile count varies)
        val_split: Fraction of data to use for validation
        enable_augmentation: If False, disable all augmentation even for training (default True)
        preload_in_memory: If True, load all data into RAM at initialization (faster, requires 16GB+ GPU)
        seed: Random seed for reproducibility

    Returns:
        train_loader, val_loader, dataset_info
    """
    # Default labels_csv pathew
    if labels_csv is None:
        labels_csv = os.path.join(os.path.dirname(data_dir), "train_labels_clean.csv")

    # Create datasets - train with augmentation (if enabled), val without
    train_dataset = TiledImageDataset(
        data_dir=data_dir,
        labels_csv=labels_csv,
        training=True,
        enable_augmentation=enable_augmentation,
        preload_in_memory=preload_in_memory,
    )

    val_dataset = TiledImageDataset(
        data_dir=data_dir,
        labels_csv=labels_csv,
        training=False,  # No augmentation for validation
        enable_augmentation=False,
        preload_in_memory=preload_in_memory,
    )

    # Stratified split using indices from train_dataset
    targets = train_dataset.targets
    indices = list(range(len(train_dataset)))
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_split, random_state=seed)
    train_idx, val_idx = next(sss.split(indices, targets))

    # Create subsets
    train_subset = torch.utils.data.Subset(train_dataset, train_idx)
    val_subset = torch.utils.data.Subset(val_dataset, val_idx)

    # Create DataLoaders with custom collate function
    # Note: num_workers should be 0 when preloading in memory to avoid multiprocessing overhead
    num_workers = 0 if preload_in_memory else max(2, min(8, os.cpu_count() or 2))

    # Avoid passing prefetch_factor/persistent_workers when num_workers==0 (PyTorch raises)
    base_loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": True,
        "collate_fn": tiled_collate_fn,
    }
    if num_workers > 0:
        base_loader_kwargs.update(
            persistent_workers=True,  # keep workers alive across epochs
            prefetch_factor=64,  # batches queued per worker
        )

    train_loader = DataLoader(train_subset, shuffle=True, **base_loader_kwargs)

    val_loader = DataLoader(val_subset, shuffle=False, **base_loader_kwargs)

    # Compute class weights for handling imbalance
    class_weights = compute_class_weights(labels_csv, method="inverse_frequency")
    
    # Dataset info
    dataset_info = {
        "num_classes": train_dataset.num_classes,
        "label_to_idx": train_dataset.label_to_idx,
        "idx_to_label": train_dataset.idx_to_label,
        "train_size": len(train_idx),
        "val_size": len(val_idx),
        "augmentation": "enabled"
        if (enable_augmentation)
        else "disabled",
        "preloaded": preload_in_memory,
        "class_weights": class_weights,
    }

    return train_loader, val_loader, dataset_info
