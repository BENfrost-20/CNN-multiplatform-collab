import json
import math
import os
import shutil
from glob import glob

import cv2
import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder


def smart_crop_black_borders(image_path, output_path, tol=10):
    """
    Removes black padding/gradients by finding the bounding box of non-black pixels.
    tol: Tolerance for 'black' (0 is pure black, 10 allows for dark noise/gradients).
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error reading {image_path}")
        return

    # Convert to grayscale and threshold
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Create a mask where pixels > tol are white, others are black
    _, mask = cv2.threshold(gray, tol, 255, cv2.THRESH_BINARY)

    # Find contours of the non-black content
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        # Find the largest contour (assuming the object is the main thing)
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)

        # Sanity check: If crop is too small (e.g., just a speck of dust), ignore it
        if w > 50 and h > 50:
            crop = img[y : y + h, x : x + w]
            cv2.imwrite(output_path, crop)
        else:
            print(f"Skipping {image_path}: Content too small (likely empty/noise).")
    else:
        print(f"Skipping {image_path}: Image is purely black.")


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


def catalog_affected_images(input_dir, output_base="data/caccole", min_area=500):
    """
    Scans input_dir for images containing green blobs.
    Saves affected images to data/caccole/imgs.
    Saves a JSON dict to data/caccole/affected_log.json.

    min_area: Minimum size (in pixels) of the blob to count as a detection.
    """

    # 1. Setup Directories
    imgs_output_dir = os.path.join(output_base, "imgs")
    os.makedirs(imgs_output_dir, exist_ok=True)

    # Supported extensions
    exts = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]
    files = []
    for ext in exts:
        files.extend(glob(os.path.join(input_dir, ext)))

    affected_dict = {}

    print(f"Scanning {len(files)} images...")

    for filepath in files:
        filename = os.path.basename(filepath)
        img = cv2.imread(filepath)

        if img is None:
            continue

        # 2. "Modified Extract" Logic (Detection)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # Standard Shrek Green Range
        lower_green = np.array([35, 50, 50])
        upper_green = np.array([90, 255, 255])
        mask = cv2.inRange(hsv, lower_green, upper_green)

        # Clean noise
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # 3. Check for Blob Presence
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        is_affected = False
        max_area = 0

        for c in contours:
            area = cv2.contourArea(c)
            if area > min_area:
                is_affected = True
                max_area = max(max_area, area)

        # 4. Action if Affected
        if is_affected:
            # Copy original image to the separate folder
            dst_path = os.path.join(imgs_output_dir, filename)
            shutil.copy2(filepath, dst_path)

            # Add to dictionary (storing the size of the blob is useful for sorting later)
            affected_dict[filename] = {
                "status": "affected",
                "blob_area": max_area,
                "original_path": filepath,
            }
            print(f"[FOUND] {filename} (Blob size: {max_area})")

    # 5. Save Dictionary to JSON
    json_path = os.path.join(output_base, "affected_imgs.json")
    with open(json_path, "w") as f:
        json.dump(affected_dict, f, indent=4)

    print("\n--- Process Complete ---")
    print(f"Total Affected Images: {len(affected_dict)}")
    print(f"Images copied to: {imgs_output_dir}")
    print(f"Log saved to: {json_path}")


def save_image_grid(image_paths, output_path, grid_size=5, thumb_size=300):
    """
    Takes a list of image paths, reads them, resizes them,
    and stitches them into a single grid_size x grid_size image.
    """
    # Create a black canvas
    canvas_w = grid_size * thumb_size
    canvas_h = grid_size * thumb_size
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    for i, img_path in enumerate(image_paths):
        # Stop if we exceed the grid slots
        if i >= grid_size * grid_size:
            break

        try:
            img = cv2.imread(img_path)
            if img is None:
                continue

            # Resize to square thumbnail
            img = cv2.resize(img, (thumb_size, thumb_size))

            # Calculate position
            row = i // grid_size
            col = i % grid_size

            y_start = row * thumb_size
            x_start = col * thumb_size

            # Paste into canvas
            canvas[y_start : y_start + thumb_size, x_start : x_start + thumb_size] = img
        except Exception as e:
            print(f"Error processing {img_path}: {e}")

    cv2.imwrite(output_path, canvas)
    print(f"Saved grid: {output_path}")


def split_and_grid_visualize(input_dir, output_root="data/splitted_imgs"):
    # 1. Setup Lists to hold paths
    categories = {"clean_imgs": [], "shreks": [], "blobs": []}

    # Setup output directories
    for cat in categories:
        os.makedirs(os.path.join(output_root, cat), exist_ok=True)

    print(f"Scanning {input_dir}...")

    # 2. SCAN & CLASSIFY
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

        # --- DETECTION LOGIC ---
        # Mask 1: Neon (Caccole)
        lower_neon = np.array([35, 100, 100])
        upper_neon = np.array([90, 255, 255])
        mask_neon = cv2.inRange(hsv, lower_neon, upper_neon)

        # Mask 2: Swamp (Shreks)
        lower_swamp = np.array([25, 30, 20])
        upper_swamp = np.array([100, 255, 255])
        mask_swamp = cv2.inRange(hsv, lower_swamp, upper_swamp)

        neon_ratio = cv2.countNonZero(mask_neon) / total_pixels
        swamp_ratio = cv2.countNonZero(mask_swamp) / total_pixels

        # --- SORTING ---
        target_cat = "clean_imgs"

        if neon_ratio > 0.005:
            target_cat = "blobs"
        elif swamp_ratio > 0.01:  # > 10% coverage
            target_cat = "shreks"

        # Add to list
        categories[target_cat].append(filepath)

        # Copy the actual file (so you keep the dataset structure)
        shutil.copy2(filepath, os.path.join(output_root, target_cat, filename))

    # 3. GENERATE GRIDS
    print("\n--- Generating Visualization Grids ---")
    BATCH_SIZE = 25  # 5x5

    for cat, paths in categories.items():
        if not paths:
            continue

        print(f"Processing {cat} ({len(paths)} images)...")

        # Calculate how many grids we need
        num_grids = math.ceil(len(paths) / BATCH_SIZE)

        for i in range(num_grids):
            # Get the batch of 25 paths
            batch = paths[i * BATCH_SIZE : (i + 1) * BATCH_SIZE]

            # Define output filename (e.g., data/splitted/shreks/grid_0.jpg)
            grid_filename = f"grid_view_{i:03d}.jpg"
            save_path = os.path.join(output_root, cat, grid_filename)

            # Create the big image
            save_image_grid(batch, save_path, grid_size=5, thumb_size=300)

    print(
        f"\nDone! Check the folders in '{output_root}' for 'grid_view_XXX.jpg' files."
    )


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
