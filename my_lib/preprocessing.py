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


def preprocess_stain_normalization(
    data_dir: str,
    output_dir: str,
    method: str = 'macenko',
    classification_json: str = None,
):
    """
    Apply stain normalization to all training images and save to new directory.
    
    This preprocessing step eliminates the bottleneck of running Macenko/Reinhard
    normalization during training. Run this once, then point your dataloader to
    the output directory.
    
    Args:
        data_dir: Path to original training data directory
        output_dir: Path where normalized images will be saved
        method: 'macenko' or 'reinhard'
        classification_json: Optional JSON to get list of files to process
    """
    from my_lib.data_module import MacenkoNormalizer, ReinhardNormalizer
    
    # Select normalizer
    if method == 'macenko':
        normalizer = MacenkoNormalizer()
    elif method == 'reinhard':
        normalizer = ReinhardNormalizer()
    else:
        raise ValueError(f"Unknown method: {method}")
    
    print(f"\n{'='*60}")
    print(f"PREPROCESSING: {method.upper()} Stain Normalization")
    print(f"{'='*60}")
    print(f"Input:  {data_dir}")
    print(f"Output: {output_dir}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Get list of images to process
    image_files = [f for f in os.listdir(data_dir) 
                   if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    
    print(f"\nProcessing {len(image_files)} images...")
    
    # Process each image
    for filename in tqdm(image_files, desc="Normalizing"):
        input_path = os.path.join(data_dir, filename)
        output_path = os.path.join(output_dir, filename)
        
        # Load image
        img = cv2.imread(input_path)
        if img is None:
            print(f"Warning: Could not load {filename}")
            continue
        
        # Convert BGR to RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Apply normalization
        img_normalized = normalizer.normalize(img_rgb)
        
        # Convert back to BGR for saving
        img_bgr = cv2.cvtColor(img_normalized, cv2.COLOR_RGB2BGR)
        
        # Save
        cv2.imwrite(output_path, img_bgr)
    
    print(f"\n✓ Preprocessing complete! Normalized images saved to: {output_dir}")
    print(f"  Update your data_dir to '{output_dir}' and set stain_normalization=None")


def preprocess_crop_borders(
    data_dir: str,
    output_dir: str = None,
    tol: int = 10,
    inplace: bool = False,
):
    """
    Remove black borders from all images and save (or overwrite).
    
    This preprocessing step eliminates the bottleneck of running contour detection
    during training. Run this once to crop all images.
    
    Args:
        data_dir: Path to directory containing images
        output_dir: Path where cropped images will be saved (if None and inplace=False, will create data_dir_cropped)
        tol: Tolerance for black pixel detection (default: 10)
        inplace: If True, overwrites original images (default: False)
    """
    print(f"\n{'='*60}")
    print(f"PREPROCESSING: Black Border Removal")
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
    for filename in tqdm(image_files, desc="Cropping"):
        input_path = os.path.join(data_dir, filename)
        output_path = os.path.join(output_dir, filename)
        
        # Load image
        img = cv2.imread(input_path)
        if img is None:
            print(f"Warning: Could not load {filename}")
            continue
        
        # Crop black borders
        img_cropped = _crop_black_borders(img, tol=tol)
        
        # Save
        cv2.imwrite(output_path, img_cropped)
    
    print(f"\n✓ Preprocessing complete! Cropped images saved to: {output_dir}")


def _crop_black_borders(img, tol=10):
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


def run_full_preprocessing(
    data_dir: str = "data",
    output_base_dir: str = "data_preprocessed",
    stain_normalization: str = 'macenko',
    crop_borders: bool = True,
    classification_json: str = None,
    process_test: bool = True,
):
    """
    Run complete preprocessing pipeline: crop borders + stain normalization.
    
    Pipeline:
    1. Crop black borders from all images -> data_preprocessed/cropped/
    2. Apply stain normalization -> data_preprocessed/normalized/
    3. Create train_data/ directory pointing to final processed images
    4. (Optional) Process test_data/ with same transformations
    
    Args:
        data_dir: Original data directory (default: "data")
        output_base_dir: Base directory for preprocessed data (default: "data_preprocessed")
        stain_normalization: 'macenko', 'reinhard', or None
        crop_borders: Whether to crop black borders first
        classification_json: Optional JSON for filtering
        process_test: Whether to also process test_data (default: True)
    """
    import shutil
    
    train_data_path = os.path.join(data_dir, "train_data")
    
    # Step 1: Crop borders (train)
    if crop_borders:
        cropped_dir = os.path.join(output_base_dir, "cropped")
        preprocess_crop_borders(train_data_path, cropped_dir, inplace=False)
        source_dir = cropped_dir
    else:
        source_dir = train_data_path
    
    # Step 2: Stain normalization (train)
    if stain_normalization:
        normalized_dir = os.path.join(output_base_dir, "normalized")
        preprocess_stain_normalization(source_dir, normalized_dir, method=stain_normalization)
        final_dir = normalized_dir
    else:
        final_dir = source_dir
    
    # Step 3: Create train_data symlink/copy to final directory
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
    
    # Copy labels CSV to output directory
    labels_src = os.path.join(data_dir, "train_labels.csv")
    labels_dst = os.path.join(output_base_dir, "train_labels.csv")
    if os.path.exists(labels_src):
        shutil.copy2(labels_src, labels_dst)
        print(f"✓ Copied train_labels.csv to {output_base_dir}")
    
    # Step 4: Process test data (if requested and exists)
    if process_test:
        test_data_path = os.path.join(data_dir, "test_data")
        if os.path.exists(test_data_path) and os.path.isdir(test_data_path):
            print(f"\n{'='*60}")
            print(f"PREPROCESSING TEST DATA")
            print(f"{'='*60}")
            
            # Step 4a: Crop borders (test)
            if crop_borders:
                test_cropped_dir = os.path.join(output_base_dir, "test_cropped")
                preprocess_crop_borders(test_data_path, test_cropped_dir, inplace=False)
                test_source_dir = test_cropped_dir
            else:
                test_source_dir = test_data_path
            
            # Step 4b: Stain normalization (test)
            if stain_normalization:
                test_normalized_dir = os.path.join(output_base_dir, "test_normalized")
                preprocess_stain_normalization(test_source_dir, test_normalized_dir, method=stain_normalization)
                test_final_dir = test_normalized_dir
            else:
                test_final_dir = test_source_dir
            
            # Step 4c: Create test_data symlink/copy to final directory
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
