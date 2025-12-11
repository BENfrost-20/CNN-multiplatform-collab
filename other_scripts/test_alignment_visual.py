import os
import random

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

# Import preprocessing functions
from my_lib.data_module import crop_black_borders, pad_to_divisible


def visualize_alignment(sample_names=None, num_samples=3):
    """
    Create comprehensive visualization showing:
    1. Original image with mask overlay
    2. Preprocessed (cropped/padded) image with mask overlay
    3. All tiles with their corresponding mask regions overlaid

    Args:
        sample_names: List of sample names to test (e.g., ['img_0000.png'])
        num_samples: Number of random samples to test if sample_names not provided
    """
    data_dir = "data/train_data"
    output_dir = "data/train_data_clean_roi"

    # Get sample list
    if sample_names is None:
        # Find available samples
        pt_files = [f for f in os.listdir(output_dir) if f.endswith(".pt")]
        available = [f[:-3] + ".png" for f in pt_files]
        sample_names = random.sample(available, min(num_samples, len(available)))

    print("=" * 80)
    print("VISUAL ALIGNMENT TEST")
    print("=" * 80)
    print(f"\nTesting {len(sample_names)} samples\n")

    for sample_idx, sample_name in enumerate(sample_names):
        print(f"\n{'=' * 80}")
        print(f"Sample {sample_idx + 1}/{len(sample_names)}: {sample_name}")
        print("=" * 80)

        # Paths
        img_path = os.path.join(data_dir, sample_name)
        mask_path = os.path.join(data_dir, f"mask_{sample_name.split('_')[-1]}")
        pt_path = os.path.join(output_dir, f"{sample_name[:-4]}.pt")

        # Check files exist
        if not os.path.exists(img_path):
            print(f"✗ Image not found: {img_path}")
            continue
        if not os.path.exists(mask_path):
            print(f"✗ Mask not found: {mask_path}")
            continue
        if not os.path.exists(pt_path):
            print(f"✗ Preprocessed data not found: {pt_path}")
            continue

        # Load original image and mask
        original_img = cv2.imread(img_path)
        original_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        original_mask_binary = (original_mask > 127).astype(np.uint8)

        print(f"Original image shape: {original_img.shape}")
        print(f"Original mask shape: {original_mask.shape}")

        # Apply preprocessing (same as in preprocessing pipeline)
        cropped_img, cropped_mask = crop_black_borders(
            original_img.copy(), tol=10, mask=original_mask_binary.copy()
        )
        print(
            f"After cropping - Image: {cropped_img.shape}, Mask: {cropped_mask.shape}"
        )

        # Store original dimensions before padding
        orig_h, orig_w = cropped_img.shape[:2]

        # Pad to be divisible by tile_size
        tile_size = 224
        padded_img = pad_to_divisible(cropped_img, tile_size)

        # Pad mask to match
        h, w = padded_img.shape[:2]
        pad_h = h - cropped_mask.shape[0]
        pad_w = w - cropped_mask.shape[1]
        if pad_h > 0 or pad_w > 0:
            padded_mask = cv2.copyMakeBorder(
                cropped_mask,
                top=0,
                bottom=pad_h,
                left=0,
                right=pad_w,
                borderType=cv2.BORDER_CONSTANT,
                value=0,
            )
        else:
            padded_mask = cropped_mask

        print(f"After padding - Image: {padded_img.shape}, Mask: {padded_mask.shape}")

        # Load preprocessed tiles
        data = torch.load(pt_path, weights_only=False)
        tiles = data["tiles"]
        roi_densities = data["roi_densities"]
        stored_mask = data["roi_mask"]

        print(f"Tiles shape: {tiles.shape}")
        print(f"Stored mask shape: {stored_mask.shape}")
        print(f"Number of tiles: {len(tiles)}")

        # Verify mask alignment
        if np.array_equal(padded_mask, stored_mask):
            print("✓ Stored mask matches preprocessed mask")
        else:
            print("✗ WARNING: Mask mismatch!")

        # Create visualization
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

        # Row 1: Original image with mask overlay
        ax1 = fig.add_subplot(gs[0, :])
        original_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
        ax1.imshow(original_rgb)

        # Overlay original mask (green for ROI)
        mask_overlay = np.zeros((*original_mask_binary.shape, 4))
        mask_overlay[original_mask_binary > 0] = [0, 1, 0, 0.3]
        ax1.imshow(mask_overlay)
        roi_pct = original_mask_binary.sum() / original_mask_binary.size * 100
        ax1.set_title(
            f"1. Original Image + Mask Overlay\nROI Coverage: {roi_pct:.2f}%",
            fontsize=12,
            fontweight="bold",
        )
        ax1.axis("off")

        # Row 2: Preprocessed (cropped + padded) image with mask overlay
        ax2 = fig.add_subplot(gs[1, :])
        padded_rgb = cv2.cvtColor(padded_img, cv2.COLOR_BGR2RGB)
        ax2.imshow(padded_rgb)

        # Overlay preprocessed mask
        preprocessed_mask_overlay = np.zeros((*padded_mask.shape, 4))
        preprocessed_mask_overlay[padded_mask > 0] = [0, 1, 0, 0.3]
        ax2.imshow(preprocessed_mask_overlay)
        roi_pct_prep = padded_mask.sum() / padded_mask.size * 100
        ax2.set_title(
            f"2. Preprocessed (Cropped + Padded) + Mask Overlay\n"
            f"Shape: {padded_img.shape[:2]}, ROI Coverage: {roi_pct_prep:.2f}%",
            fontsize=12,
            fontweight="bold",
        )
        ax2.axis("off")

        # Row 3: Tiled visualization - show first 3 tiles with mask overlays
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        stride = 112

        # Calculate tile positions using stored densities to match
        padded_h, padded_w = stored_mask.shape
        all_positions = []
        all_densities = []

        for y in range(0, padded_h - tile_size + 1, stride):
            for x in range(0, padded_w - tile_size + 1, stride):
                # Check if in valid region
                y_end = min(y + tile_size, orig_h)
                x_end = min(x + tile_size, orig_w)
                valid_h = max(0, y_end - y)
                valid_w = max(0, x_end - x)

                if valid_h == 0 or valid_w == 0:
                    continue

                # Calculate ROI density
                mask_tile = stored_mask[y : y + tile_size, x : x + tile_size]
                valid_mask = mask_tile[:valid_h, :valid_w]
                roi_density = np.sum(valid_mask) / (valid_h * valid_w)

                all_positions.append((y, x))
                all_densities.append(roi_density)

        # Match positions with stored densities
        tile_positions = []
        matched_indices = set()

        for stored_density in roi_densities:
            best_idx = None
            best_diff = float("inf")

            for idx, calc_density in enumerate(all_densities):
                if idx in matched_indices:
                    continue
                diff = abs(calc_density - stored_density)
                if diff < best_diff:
                    best_diff = diff
                    best_idx = idx

            if best_idx is not None and best_diff < 0.01:
                tile_positions.append(all_positions[best_idx])
                matched_indices.add(best_idx)

        print(f"Matched {len(tile_positions)} tile positions")

        # Show first 3 tiles
        num_tiles_show = min(3, len(tile_positions), len(tiles))

        for i in range(num_tiles_show):
            ax = fig.add_subplot(gs[2, i])

            # Denormalize tile
            tile = tiles[i].numpy().transpose(1, 2, 0)
            tile = tile * std + mean
            tile = np.clip(tile, 0, 1)

            ax.imshow(tile)

            # Get corresponding mask region
            if i < len(tile_positions):
                y_pos, x_pos = tile_positions[i]
                mask_region = stored_mask[
                    y_pos : y_pos + tile_size, x_pos : x_pos + tile_size
                ]

                # Overlay mask
                tile_mask_overlay = np.zeros((*mask_region.shape, 4))
                tile_mask_overlay[mask_region > 0] = [0, 1, 0, 0.35]
                ax.imshow(tile_mask_overlay)

                roi_pct_tile = roi_densities[i] * 100
                ax.set_title(
                    f"Tile {i + 1}\nPos: ({y_pos},{x_pos})\nROI: {roi_pct_tile:.1f}%",
                    fontsize=9,
                )
            else:
                ax.set_title(f"Tile {i + 1}\n(position unknown)", fontsize=9)

            ax.axis("off")

        # Overall title
        fig.suptitle(
            f"Alignment Test: {sample_name}", fontsize=16, fontweight="bold", y=0.98
        )

        # Save
        output_path = f"alignment_test_{sample_name[:-4]}.png"
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"✓ Saved visualization: {output_path}")
        plt.close()

        print(f"\nSummary for {sample_name}:")
        print(f"  - Original mask ROI: {roi_pct:.2f}%")
        print(f"  - Preprocessed mask ROI: {roi_pct_prep:.2f}%")
        print(f"  - Tiles matched: {len(tile_positions)}/{len(tiles)}")
        print(
            f"  - First 3 tile ROI densities: {[f'{d * 100:.1f}%' for d in roi_densities[:3]]}"
        )


if __name__ == "__main__":
    import sys

    # Can specify samples or use random
    if len(sys.argv) > 1:
        samples = sys.argv[1:]
    else:
        samples = None

    random.seed(42)
    visualize_alignment(sample_names=samples, num_samples=3)

    print("\n" + "=" * 80)
    print("ALIGNMENT TEST COMPLETE")
    print("=" * 80)
    print("\nCheck the generated PNG files to verify alignment:")
    print("  - Row 1: Original image + mask (should show ROI in green)")
    print("  - Row 2: Preprocessed image + mask (after crop/pad)")
    print("  - Row 3: Individual tiles + masks (should align with row 2)")
    print("\nIf tiles don't align, the issue is in tile extraction logic.")
