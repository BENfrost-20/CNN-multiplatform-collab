import json
import math
import os
import shutil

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


def split_export_and_grid(input_dir, output_root="data/final_dataset_split"):
    # 1. Setup Data Structures
    # We store just filenames for the JSON, and full paths for processing
    categories = {"clean_imgs": [], "shreks": [], "blobs": []}

    # This dict will hold just the filenames for the JSON export
    json_report = {"clean_imgs": [], "shreks": [], "blobs": []}

    # Create directories
    for cat in categories:
        os.makedirs(os.path.join(output_root, cat), exist_ok=True)

    print(f"Scanning {input_dir}...")

    # Ignore binary masks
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

        # --- MASKS (THE PROVEN FORMULA) ---

        # 1. Neon Blob (Strict)
        lower_neon = np.array([35, 100, 100])
        upper_neon = np.array([90, 255, 255])
        mask_neon = cv2.inRange(hsv, lower_neon, upper_neon)

        # 2. Swamp Shrek (Green)
        lower_swamp = np.array([25, 30, 20])
        upper_swamp = np.array([100, 255, 255])
        mask_swamp = cv2.inRange(hsv, lower_swamp, upper_swamp)

        # 3. Sunset Shrek (Mustard/Orange)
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
        elif swamp_ratio > 0.01:
            target_cat = "shreks"
        elif sunset_ratio > 0.01:
            target_cat = "shreks"

        # Add to processing list and JSON list
        categories[target_cat].append(filepath)
        json_report[target_cat].append(filename)

        # Copy file
        shutil.copy2(filepath, os.path.join(output_root, target_cat, filename))

    # --- EXPORT JSON ---
    json_path = os.path.join(output_root, "classification_report.json")
    with open(json_path, "w") as f:
        json.dump(json_report, f, indent=4)
    print(f"\n[JSON] Exported file list to: {json_path}")

    # --- GENERATE GRIDS ---
    print("--- Generating Visualization Grids ---")
    BATCH_SIZE = 25

    def save_grid(paths, out_name):
        canvas = np.zeros((1500, 1500, 3), dtype=np.uint8)
        for i, p in enumerate(paths[:25]):
            im = cv2.imread(p)
            if im is None:
                continue
            im = cv2.resize(im, (300, 300))
            r, c = i // 5, i % 5
            canvas[r * 300 : (r + 1) * 300, c * 300 : (c + 1) * 300] = im
        cv2.imwrite(out_name, canvas)

    for cat, paths in categories.items():
        if not paths:
            continue
        num_grids = math.ceil(len(paths) / BATCH_SIZE)
        for i in range(num_grids):
            save_grid(
                paths[i * BATCH_SIZE : (i + 1) * BATCH_SIZE],
                os.path.join(output_root, cat, f"grid_{i:03d}.jpg"),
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
