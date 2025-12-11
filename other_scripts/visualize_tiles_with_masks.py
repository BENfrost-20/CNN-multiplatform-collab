#!/usr/bin/env python3
"""
Script to visualize tiles with their corresponding ROI masks overlaid.

This script:
1. Loads preprocessed .pt files from the dataset
2. Extracts tiles and their ROI masks
3. Creates visualizations showing:
   - Original tiles
   - Tiles with ROI mask overlay
   - Full image ROI mask with tile boundaries
4. Saves visualizations to output directory
"""

import argparse
import os

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.gridspec import GridSpec


def denormalize_tile(tile_tensor):
    """
    Denormalize a tile tensor for visualization.

    Assumes ImageNet normalization:
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    Args:
        tile_tensor: Tensor of shape (3, H, W) with normalized values

    Returns:
        numpy array of shape (H, W, 3) with values in [0, 1]
    """
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    # Convert to numpy and transpose to (H, W, 3)
    tile = tile_tensor.cpu().numpy().transpose(1, 2, 0)

    # Denormalize
    tile = tile * std + mean

    # Clip to [0, 1]
    tile = np.clip(tile, 0, 1)

    return tile


def overlay_mask_on_tile(tile_img, mask_patch, alpha=0.3, color=(0, 1, 0)):
    """
    Overlay a binary mask on a tile image.

    Args:
        tile_img: RGB image array (H, W, 3) in [0, 1]
        mask_patch: Binary mask patch (H, W) with 0s and 1s
        alpha: Transparency of the overlay
        color: RGB color tuple for the mask

    Returns:
        RGB image with mask overlay (H, W, 3)
    """
    overlay = tile_img.copy()

    # Create color mask
    mask_colored = np.zeros_like(tile_img)
    for i in range(3):
        mask_colored[:, :, i] = mask_patch * color[i]

    # Blend
    mask_bool = mask_patch > 0
    overlay[mask_bool] = (1 - alpha) * tile_img[mask_bool] + alpha * mask_colored[
        mask_bool
    ]

    return overlay


def extract_tile_from_mask(roi_mask, tile_coords, tile_size=224):
    """
    Extract a tile patch from the full ROI mask.

    Args:
        roi_mask: Full image ROI mask (H, W)
        tile_coords: Tuple of (y_start, x_start) for the tile
        tile_size: Size of the tile (default 224)

    Returns:
        Binary mask patch (tile_size, tile_size)
    """
    y_start, x_start = tile_coords
    y_end = min(y_start + tile_size, roi_mask.shape[0])
    x_end = min(x_start + tile_size, roi_mask.shape[1])

    mask_patch = roi_mask[y_start:y_end, x_start:x_end]

    # Pad if needed
    if mask_patch.shape[0] < tile_size or mask_patch.shape[1] < tile_size:
        padded = np.zeros((tile_size, tile_size), dtype=mask_patch.dtype)
        padded[: mask_patch.shape[0], : mask_patch.shape[1]] = mask_patch
        return padded

    return mask_patch


def compute_tile_positions(
    img_height, img_width, orig_height, orig_width, roi_mask, tile_size=224, overlap=0.5
):
    """
    Compute tile positions for the full image (matching tiling strategy from data_module.py).

    This MUST match the exact logic used in data_module.py preprocessing, including:
    1. Iterate over all potential positions
    2. Filter out tiles in padded regions (beyond orig_height/orig_width)
    3. Match based on ROI density calculation

    Args:
        img_height: Height of the padded image (roi_mask height)
        img_width: Width of the padded image (roi_mask width)
        orig_height: Original height before padding
        orig_width: Original width before padding
        roi_mask: ROI mask array (padded)
        tile_size: Size of each tile
        overlap: Overlap ratio between tiles

    Returns:
        List of (y_start, x_start, roi_density) tuples for valid tiles
    """
    stride = int(tile_size * (1 - overlap))
    positions = []

    # Use the EXACT same logic as in data_module.py
    for y in range(0, img_height - tile_size + 1, stride):
        for x in range(0, img_width - tile_size + 1, stride):
            # Check if tile overlaps with original (non-padded) region
            y_end = min(y + tile_size, orig_height)
            x_end = min(x + tile_size, orig_width)

            valid_h = max(0, y_end - y)
            valid_w = max(0, x_end - x)

            if valid_h == 0 or valid_w == 0:
                # Tile is completely in padded region, skip it
                continue

            # Calculate ROI density in valid region (same as data_module.py)
            roi_tile = roi_mask[y : y + tile_size, x : x + tile_size]
            valid_roi_tile = roi_tile[:valid_h, :valid_w]
            roi_density = np.sum(valid_roi_tile) / (valid_h * valid_w)

            positions.append((y, x, roi_density))

    return positions


def match_tile_positions(positions_with_density, stored_densities):
    """
    Match computed tile positions to actual stored tiles based on ROI density.

    Args:
        positions_with_density: List of (y, x, roi_density) tuples
        stored_densities: List of ROI densities from the stored tiles

    Returns:
        List of (y, x) tuples corresponding to stored tiles
    """
    matched_positions = []
    used_indices = set()

    for stored_density in stored_densities:
        best_idx = None
        best_diff = float("inf")

        for idx, (y, x, calc_density) in enumerate(positions_with_density):
            if idx in used_indices:
                continue
            diff = abs(calc_density - stored_density)
            if diff < best_diff:
                best_diff = diff
                best_idx = idx

        if (
            best_idx is not None and best_diff < 0.01
        ):  # Tolerance for floating point differences
            y, x, _ = positions_with_density[best_idx]
            matched_positions.append((y, x))
            used_indices.add(best_idx)
        else:
            # If no good match found, append None
            matched_positions.append(None)

    return matched_positions


def visualize_sample_with_masks(data, sample_name, output_dir, max_tiles=12):
    """
    Create visualization for a single sample showing tiles with mask overlays.

    Args:
        data: Dictionary containing 'tiles', 'roi_densities', and 'roi_mask'
        sample_name: Name of the sample (e.g., 'img_0000')
        output_dir: Directory to save visualizations
        max_tiles: Maximum number of tiles to visualize
    """
    tiles = data["tiles"]
    roi_densities = data.get("roi_densities", [0.0] * tiles.shape[0])
    roi_mask = data.get("roi_mask", None)

    n_tiles = tiles.shape[0]
    tile_size = tiles.shape[2]

    # Limit number of tiles to visualize
    n_display = min(n_tiles, max_tiles)

    # Sort tiles by ROI density (descending) to show most relevant tiles
    sorted_indices = sorted(
        range(len(roi_densities)), key=lambda i: roi_densities[i], reverse=True
    )
    display_indices = sorted_indices[:n_display]

    # Compute tile positions with original dimensions
    if roi_mask is not None:
        orig_h = data.get("orig_h", roi_mask.shape[0])
        orig_w = data.get("orig_w", roi_mask.shape[1])

        tile_positions_with_density = compute_tile_positions(
            roi_mask.shape[0], roi_mask.shape[1], orig_h, orig_w, roi_mask, tile_size
        )
        # Match positions to actual tiles based on ROI density
        tile_positions = match_tile_positions(
            tile_positions_with_density, roi_densities
        )
    else:
        tile_positions = None

    # Create figure with grid layout
    n_cols = 4
    n_rows = (n_display + n_cols - 1) // n_cols

    fig = plt.figure(figsize=(20, 5 * n_rows))
    gs = GridSpec(n_rows, n_cols, figure=fig, hspace=0.3, wspace=0.3)

    for idx, tile_idx in enumerate(display_indices):
        row = idx // n_cols
        col = idx % n_cols
        ax = fig.add_subplot(gs[row, col])

        # Get tile and denormalize
        tile = tiles[tile_idx]
        tile_img = denormalize_tile(tile)

        # Extract corresponding mask patch if available
        if (
            roi_mask is not None
            and tile_positions is not None
            and tile_idx < len(tile_positions)
            and tile_positions[tile_idx] is not None
        ):
            tile_coords = tile_positions[tile_idx]
            mask_patch = extract_tile_from_mask(roi_mask, tile_coords, tile_size)

            # Overlay mask on tile
            overlay_img = overlay_mask_on_tile(tile_img, mask_patch, alpha=0.3)
            ax.imshow(overlay_img)
        else:
            ax.imshow(tile_img)

        # Title with tile info
        roi_density = roi_densities[tile_idx] if tile_idx < len(roi_densities) else 0.0
        ax.set_title(f"Tile {tile_idx}\nROI Density: {roi_density:.3f}", fontsize=10)
        ax.axis("off")

    plt.suptitle(
        f"{sample_name} - Tiles with ROI Mask Overlay\n({n_tiles} total tiles, showing top {n_display} by ROI density)",
        fontsize=16,
        y=0.995,
    )

    # Save figure
    output_path = os.path.join(output_dir, f"{sample_name}_tiles_overlay.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output_path}")


def visualize_full_mask_with_tiles(data, sample_name, output_dir):
    """
    Visualize the full ROI mask with tile boundaries overlaid.

    Args:
        data: Dictionary containing 'tiles', 'roi_densities', and 'roi_mask'
        sample_name: Name of the sample
        output_dir: Directory to save visualizations
    """
    roi_mask = data.get("roi_mask", None)
    tiles = data["tiles"]
    roi_densities = data.get("roi_densities", [0.0] * tiles.shape[0])

    if roi_mask is None:
        print(f"  No ROI mask available for {sample_name}")
        return

    tile_size = tiles.shape[2]

    # Get original dimensions (before padding)
    orig_h = data.get("orig_h", roi_mask.shape[0])
    orig_w = data.get("orig_w", roi_mask.shape[1])

    tile_positions_with_density = compute_tile_positions(
        roi_mask.shape[0], roi_mask.shape[1], orig_h, orig_w, roi_mask, tile_size
    )
    # Match positions to actual tiles based on ROI density
    tile_positions = match_tile_positions(tile_positions_with_density, roi_densities)

    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(15, 12))

    # Display ROI mask
    ax.imshow(roi_mask, cmap="gray", alpha=0.7)

    # Draw tile boundaries
    for idx, tile_pos in enumerate(tile_positions):
        if idx >= len(roi_densities):
            break

        # Skip if position couldn't be matched
        if tile_pos is None:
            continue

        y_start, x_start = tile_pos
        roi_density = roi_densities[idx]

        # Color code by ROI density
        if roi_density > 0.5:
            color = "green"
            linewidth = 2.5
        elif roi_density > 0.2:
            color = "yellow"
            linewidth = 2.0
        else:
            color = "red"
            linewidth = 1.5

        rect = patches.Rectangle(
            (x_start, y_start),
            tile_size,
            tile_size,
            linewidth=linewidth,
            edgecolor=color,
            facecolor="none",
            alpha=0.8,
        )
        ax.add_patch(rect)

        # Add tile index
        ax.text(
            x_start + 5,
            y_start + 20,
            str(idx),
            color="white",
            fontsize=8,
            weight="bold",
            bbox=dict(boxstyle="round", facecolor=color, alpha=0.7),
        )

    ax.set_title(
        f"{sample_name} - Full ROI Mask with Tile Boundaries\n"
        f"Green: High ROI (>0.5) | Yellow: Medium ROI (>0.2) | Red: Low ROI",
        fontsize=14,
    )
    ax.axis("off")

    # Save figure
    output_path = os.path.join(output_dir, f"{sample_name}_full_mask_tiles.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output_path}")


def visualize_dataset(
    data_dir, labels_csv, output_dir, num_samples=5, max_tiles_per_sample=12
):
    """
    Visualize multiple samples from the dataset.

    Args:
        data_dir: Directory containing .pt files
        labels_csv: Path to labels CSV file
        output_dir: Directory to save visualizations
        num_samples: Number of samples to visualize
        max_tiles_per_sample: Maximum tiles to show per sample
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Load labels
    if labels_csv and os.path.exists(labels_csv):
        labels_df = pd.read_csv(labels_csv)
        print(f"Loaded labels from {labels_csv}")
        print(f"Total samples in CSV: {len(labels_df)}")
    else:
        print("No labels CSV provided, processing all .pt files")
        labels_df = None

    # Get list of .pt files
    pt_files = sorted([f for f in os.listdir(data_dir) if f.endswith(".pt")])

    if num_samples is not None:
        pt_files = pt_files[:num_samples]

    print(f"\nProcessing {len(pt_files)} samples...")
    print("=" * 80)

    for pt_file in pt_files:
        sample_name = os.path.splitext(pt_file)[0]
        pt_path = os.path.join(data_dir, pt_file)

        print(f"\nProcessing: {sample_name}")

        # Load data
        data = torch.load(pt_path, weights_only=False)

        # Handle both dict and tensor formats
        if isinstance(data, dict):
            tiles = data["tiles"]
            roi_densities = data.get("roi_densities", [0.0] * tiles.shape[0])
            roi_mask = data.get("roi_mask", None)
        else:
            tiles = data
            roi_densities = [0.0] * tiles.shape[0]
            roi_mask = None
            data = {
                "tiles": tiles,
                "roi_densities": roi_densities,
                "roi_mask": roi_mask,
            }

        print(
            f"  Tiles: {tiles.shape[0]} tiles of size {tiles.shape[2]}x{tiles.shape[3]}"
        )
        if roi_mask is not None:
            print(f"  ROI Mask: {roi_mask.shape}")
            print(
                f"  ROI Densities: min={min(roi_densities):.3f}, max={max(roi_densities):.3f}, mean={np.mean(roi_densities):.3f}"
            )

        # Get label if available
        if labels_df is not None:
            label_row = labels_df[labels_df["sample_index"] == pt_file]
            if not label_row.empty:
                label = label_row.iloc[0]["label"]
                print(f"  Label: {label}")

        # Create visualizations
        visualize_sample_with_masks(
            data, sample_name, output_dir, max_tiles=max_tiles_per_sample
        )
        visualize_full_mask_with_tiles(data, sample_name, output_dir)

    print("\n" + "=" * 80)
    print(f"All visualizations saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Visualize dataset tiles with ROI mask overlays",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Visualize first 5 samples from training data
  python visualize_tiles_with_masks.py
  
  # Visualize 10 samples with custom parameters
  python visualize_tiles_with_masks.py --num-samples 10 --max-tiles 16
  
  # Visualize all samples (warning: may be slow!)
  python visualize_tiles_with_masks.py --num-samples -1
  
  # Use custom data directory
  python visualize_tiles_with_masks.py --data-dir data/custom --labels data/custom_labels.csv
        """,
    )

    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/train_data_clean_roi",
        help="Directory containing .pt files (default: data/train_data_clean_roi)",
    )

    parser.add_argument(
        "--labels",
        type=str,
        default="data/train_labels_clean.csv",
        help="Path to labels CSV file (default: data/train_labels_clean.csv)",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="visualizations/tiles_with_masks",
        help="Directory to save visualizations (default: visualizations/tiles_with_masks)",
    )

    parser.add_argument(
        "--num-samples",
        type=int,
        default=5,
        help="Number of samples to visualize (use -1 for all, default: 5)",
    )

    parser.add_argument(
        "--max-tiles",
        type=int,
        default=12,
        help="Maximum tiles to visualize per sample (default: 12)",
    )

    args = parser.parse_args()

    # Convert -1 to None for processing all samples
    num_samples = None if args.num_samples == -1 else args.num_samples

    # Run visualization
    visualize_dataset(
        data_dir=args.data_dir,
        labels_csv=args.labels,
        output_dir=args.output_dir,
        num_samples=num_samples,
        max_tiles_per_sample=args.max_tiles,
    )


if __name__ == "__main__":
    main()
