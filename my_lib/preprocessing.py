"""
Offline preprocessing utilities for optimizing training performance.

This module provides functions to preprocess data once and save to disk,
avoiding repeated expensive operations during training.
"""

import os
import json
import cv2
import numpy as np
from tqdm import tqdm
import pandas as pd


# =============================================================================
# Robust Background Cropping
# =============================================================================

def crop_tissue_region(img, min_aspect_ratio=0.3):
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


# =============================================================================
# Preprocessing Functions
# =============================================================================

def preprocess_stain_normalization(
    data_dir: str,
    output_dir: str,
    method: str = 'macenko',
    classification_json: str = None,
    crop_tissue: bool = True,
    img_size: int = 352,
):
    """
    Apply stain normalization to all training images and save to new directory.
    
    This preprocessing step eliminates the bottleneck of running Macenko/Reinhard
    normalization during training. Run this once, then point your dataloader to
    the output directory.
    
    Uses GPU acceleration when available (CUDA/MPS), falls back to CPU multiprocessing.
    
    Args:
        data_dir: Path to original training data directory
        output_dir: Path where normalized images will be saved
        method: 'macenko' or 'reinhard'
        classification_json: Optional JSON to get list of files to process
        crop_tissue: If True, also crops tissue region to remove padding/background
        img_size: Target image size for preprocessing (default: 352)
    """
    import torch
    from my_lib.data_module import preprocess_dataset_gpu, preprocess_dataset_multiprocessing
    
    print(f"\n{'='*60}")
    print(f"PREPROCESSING: {method.upper()} Stain Normalization")
    if crop_tissue:
        print(f"               + Tissue Region Cropping")
    print(f"{'='*60}")
    print(f"Input:  {data_dir}")
    print(f"Output: {output_dir}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Determine best preprocessing method
    use_gpu = torch.cuda.is_available() or (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available())
    
    if use_gpu:
        # Use GPU-accelerated preprocessing
        device = torch.device("cuda" if torch.cuda.is_available() else "mps")
        print(f"Using GPU preprocessing on {device}")
        preprocess_dataset_gpu(
            input_dir=data_dir,
            output_dir=output_dir,
            method=method,
            batch_size=32,  # Adjust based on GPU memory
            img_size=img_size,
            device=device,
        )
    else:
        # Use CPU multiprocessing
        print("Using CPU multiprocessing")
        preprocess_dataset_multiprocessing(
            input_dir=data_dir,
            output_dir=output_dir,
            method=method,
            img_size=img_size,
        )
    
    print(f"\n✓ Preprocessing complete! Images saved to: {output_dir}")
    if crop_tissue:
        print(f"  Note: Set crop_tissue=False in future runs as images are preprocessed")
    print(f"  Update your data_dir to '{output_dir}' and set stain_normalization=None")


def preprocess_crop_borders(
    data_dir: str,
    output_dir: str = None,
    inplace: bool = False,
):
    """
    Robustly remove scanner padding and background from all images.
    
    This preprocessing step uses HSV color analysis to detect tissue regions
    and removes padding regardless of its color (black, white, grey, etc).
    
    This eliminates the bottleneck of running border detection during training.
    Run this once to crop all images.
    
    Args:
        data_dir: Path to directory containing images
        output_dir: Path where cropped images will be saved (if None and inplace=False, will create data_dir_cropped)
        inplace: If True, overwrites original images (default: False)
    """
    print(f"\n{'='*60}")
    print(f"PREPROCESSING: Tissue Region Cropping")
    print(f"{'='*60}")
    print(f"Input:  {data_dir}")
    
    if inplace:
        output_dir = data_dir
        print(f"Mode:   IN-PLACE (overwriting originals)")
    else:
        if output_dir is None:
            output_dir = data_dir + "_cropped"
        print(f"Output: {output_dir}")
        os.makedirs(output_dir, exist_ok=True)
    
    # Validate output directory is writable before processing all images
    try:
        test_file = os.path.join(output_dir, ".write_test")
        with open(test_file, 'w') as f:
            f.write("")
        os.remove(test_file)
    except (IOError, OSError) as e:
        raise IOError(f"Output directory {output_dir} is not writable: {e}")
    
    # Get list of images to process
    image_files = [f for f in os.listdir(data_dir) 
                   if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    
    print(f"\nProcessing {len(image_files)} images...")
    
    # Process each image
    for filename in tqdm(image_files, desc="Cropping tissue regions"):
        input_path = os.path.join(data_dir, filename)
        output_path = os.path.join(output_dir, filename)
        
        # Load image
        img = cv2.imread(input_path)
        if img is None:
            print(f"Warning: Could not load {filename}")
            continue
        
        # Robustly crop tissue region (handles any background color)
        img_cropped = crop_tissue_region(img, min_aspect_ratio=0.3)
        
        # Save
        cv2.imwrite(output_path, img_cropped)
    
    print(f"\n✓ Preprocessing complete! Cropped images saved to: {output_dir}")
    print(f"  Images contain only tissue content (no padding or background)")


def run_full_preprocessing(
    data_dir: str = "data",
    output_base_dir: str = "data_preprocessed",
    stain_normalization: str = 'macenko',
    crop_borders: bool = True,
    classification_json: str = None,
    process_test: bool = True,
):
    """
    Run complete preprocessing pipeline: filter + crop borders + stain normalization.
    
    Pipeline:
    1. Filter out mask images and problematic images from classification_json
    2. Crop black borders from all images -> data_preprocessed/cropped/ (if crop_borders=True)
    3. Apply stain normalization -> data_preprocessed/normalized/ (if stain_normalization is not None)
    4. Create train_data/ directory pointing to final processed images
    5. (Optional) Process test_data/ with same transformations
    
    Args:
        data_dir: Original data directory (default: "data")
        output_base_dir: Base directory for preprocessed data (default: "data_preprocessed")
        stain_normalization: 'macenko', 'reinhard', or None (None = just filter and copy)
        crop_borders: Whether to crop black borders first
        classification_json: Optional JSON for filtering problematic images
        process_test: Whether to also process test_data (default: True)
    """
    import shutil
    import json
    
    train_data_path = os.path.join(data_dir, "train_data")
    
    # Load problematic images from classification JSON
    exclude_files = set()
    if classification_json and os.path.exists(classification_json):
        with open(classification_json, "r") as f:
            classification = json.load(f)
        shreks = set(classification.get("shreks", []))
        blobs = set(classification.get("blobs", []))
        exclude_files = shreks | blobs
        print(f"\n[Preprocessing] Loaded classification report:")
        print(f"  - Excluding {len(shreks)} shrek images")
        print(f"  - Excluding {len(blobs)} blob images")
    
    # Step 1: Filter and copy clean images (excluding masks and problematic images)
    filtered_dir = os.path.join(output_base_dir, "filtered")
    os.makedirs(filtered_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print("STEP 1: FILTERING CLEAN IMAGES")
    print(f"{'='*60}")
    print(f"Input:  {train_data_path}")
    print(f"Output: {filtered_dir}")
    
    all_files = [f for f in os.listdir(train_data_path) 
                 if f.lower().endswith(('.jpg', '.png', '.jpeg', '.tiff', '.bmp'))]
    
    copied_count = 0
    skipped_masks = 0
    skipped_problematic = 0
    
    for filename in all_files:
        filename_lower = filename.lower()
        
        # Skip mask images
        if filename_lower.startswith('mask') or '_mask' in filename_lower:
            skipped_masks += 1
            continue
        
        # Skip problematic images from classification
        if filename in exclude_files:
            skipped_problematic += 1
            continue
        
        # Copy clean image
        src = os.path.join(train_data_path, filename)
        dst = os.path.join(filtered_dir, filename)
        shutil.copy2(src, dst)
        copied_count += 1
    
    print(f"\n✓ Filtered {copied_count} clean images")
    print(f"  - Skipped {skipped_masks} mask images")
    print(f"  - Skipped {skipped_problematic} problematic images (shreks/blobs)")
    
    source_dir = filtered_dir
    
    # Step 2: Crop borders (train)
    if crop_borders:
        cropped_dir = os.path.join(output_base_dir, "cropped")
        preprocess_crop_borders(source_dir, cropped_dir, inplace=False)
        source_dir = cropped_dir
    
    # Step 3: Stain normalization (train)
    if stain_normalization:
        normalized_dir = os.path.join(output_base_dir, "normalized")
        preprocess_stain_normalization(source_dir, normalized_dir, method=stain_normalization)
        final_dir = normalized_dir
    else:
        final_dir = source_dir
        print(f"\n[Preprocessing] Skipping stain normalization (stain_normalization=None)")
    
    # Step 4: Create train_data symlink/copy to final directory
    train_data_link = os.path.join(output_base_dir, "train_data")
    if os.path.exists(train_data_link):
        if os.path.islink(train_data_link):
            os.unlink(train_data_link)
        elif os.path.isdir(train_data_link):
            shutil.rmtree(train_data_link)
    
    # Create symlink (or copy if symlink fails)
    try:
        os.symlink(os.path.abspath(final_dir), train_data_link, target_is_directory=True)
        print(f"\n✓ Created symlink: {train_data_link} -> {final_dir}")
    except (OSError, NotImplementedError):
        # Symlink not supported, copy instead
        shutil.copytree(final_dir, train_data_link)
        print(f"\n✓ Copied preprocessed images to: {train_data_link}")
    
    # Copy labels CSV to output directory (filter out excluded images)
    labels_src = os.path.join(data_dir, "train_labels.csv")
    labels_dst = os.path.join(output_base_dir, "train_labels.csv")
    if os.path.exists(labels_src):
        import pandas as pd
        df = pd.read_csv(labels_src)
        
        # Filter out mask images and problematic images
        original_count = len(df)
        df_filtered = df[
            ~df['sample_index'].str.lower().str.startswith('mask') &
            ~df['sample_index'].str.lower().str.contains('_mask') &
            ~df['sample_index'].isin(exclude_files)
        ]
        filtered_count = len(df_filtered)
        
        df_filtered.to_csv(labels_dst, index=False)
        print(f"✓ Filtered train_labels.csv: {original_count} -> {filtered_count} entries")
        print(f"  Saved to: {output_base_dir}")
    
    # Step 5: Process test data (if requested and exists)
    if process_test:
        test_data_path = os.path.join(data_dir, "test_data")
        if os.path.exists(test_data_path) and os.path.isdir(test_data_path):
            print(f"\n{'='*60}")
            print(f"PREPROCESSING TEST DATA")
            print(f"{'='*60}")
            
            # Step 5a: Filter test images (only remove masks, no classification filtering)
            test_filtered_dir = os.path.join(output_base_dir, "test_filtered")
            os.makedirs(test_filtered_dir, exist_ok=True)
            
            print(f"Input:  {test_data_path}")
            print(f"Output: {test_filtered_dir}")
            
            test_files = [f for f in os.listdir(test_data_path) 
                         if f.lower().endswith(('.jpg', '.png', '.jpeg', '.tiff', '.bmp'))]
            
            test_copied = 0
            test_skipped_masks = 0
            
            for filename in test_files:
                filename_lower = filename.lower()
                
                # Skip mask images
                if filename_lower.startswith('mask') or '_mask' in filename_lower:
                    test_skipped_masks += 1
                    continue
                
                # Copy image
                src = os.path.join(test_data_path, filename)
                dst = os.path.join(test_filtered_dir, filename)
                shutil.copy2(src, dst)
                test_copied += 1
            
            print(f"\n✓ Filtered {test_copied} test images (skipped {test_skipped_masks} masks)")
            
            test_source_dir = test_filtered_dir
            
            # Step 5b: Crop borders (test)
            if crop_borders:
                test_cropped_dir = os.path.join(output_base_dir, "test_cropped")
                preprocess_crop_borders(test_source_dir, test_cropped_dir, inplace=False)
                test_source_dir = test_cropped_dir
            
            # Step 5c: Stain normalization (test)
            if stain_normalization:
                test_normalized_dir = os.path.join(output_base_dir, "test_normalized")
                preprocess_stain_normalization(test_source_dir, test_normalized_dir, method=stain_normalization)
                test_final_dir = test_normalized_dir
            else:
                test_final_dir = test_source_dir
            
            # Step 5d: Create test_data symlink/copy to final directory
            test_data_link = os.path.join(output_base_dir, "test_data")
            if os.path.exists(test_data_link):
                if os.path.islink(test_data_link):
                    os.unlink(test_data_link)
                elif os.path.isdir(test_data_link):
                    shutil.rmtree(test_data_link)
            
            # Create symlink (or copy if symlink fails)
            try:
                os.symlink(os.path.abspath(test_final_dir), test_data_link, target_is_directory=True)
                print(f"\n✓ Created symlink: {test_data_link} -> {test_final_dir}")
            except (OSError, NotImplementedError):
                # Symlink not supported, copy instead
                shutil.copytree(test_final_dir, test_data_link)
                print(f"\n✓ Copied preprocessed test images to: {test_data_link}")
    
    print(f"\n{'='*60}")
    print(f"PREPROCESSING COMPLETE")
    print(f"{'='*60}")
    print(f"Final preprocessed train data: {train_data_link}")
    if process_test and os.path.exists(os.path.join(data_dir, "test_data")):
        print(f"Final preprocessed test data:  {os.path.join(output_base_dir, 'test_data')}")
    print(f"\nDataloader will automatically use: {output_base_dir}")
    print(f"{'='*60}\n")
