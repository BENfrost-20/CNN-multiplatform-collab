import os

import cv2
import torch

# For stratified split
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
