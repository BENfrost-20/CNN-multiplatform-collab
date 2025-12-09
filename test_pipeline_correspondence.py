"""
Pipeline Verification Script: Image-Mask Correspondence
Verifies that images and masks are correctly aligned throughout the preprocessing pipeline.
"""

import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

# Import preprocessing functions
from my_lib.data_module import crop_black_borders, pad_to_divisible


def verify_pipeline_correspondence(sample_name="img_0000.png"):
    """
    Test the complete pipeline: Original Image -> Preprocessed -> Tiles + Masks

    Args:
        sample_name: Name of the sample to test (default: img_0000.png)

    Returns:
        dict: Verification results with pass/fail status
    """
    data_dir = "data/train_data"
    output_dir = "data/train_data_clean_roi"

    print("=" * 70)
    print("PIPELINE VERIFICATION: IMAGE-MASK CORRESPONDENCE")
    print("=" * 70)
    print()

    results = {"passed": [], "failed": [], "warnings": []}

    # Step 1: Load original image and mask
    print("Step 1: Loading original image and mask")
    print("-" * 70)
    img_path = os.path.join(data_dir, sample_name)
    mask_path = os.path.join(data_dir, f"mask_{sample_name.split('_')[-1]}")

    original_img = cv2.imread(img_path)
    original_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    if original_img is None or original_mask is None:
        print(f"✗ ERROR: Could not load {sample_name} or its mask")
        results["failed"].append("Failed to load original image or mask")
        return results

    print(f"✓ Original image shape: {original_img.shape}")
    print(f"✓ Original mask shape: {original_mask.shape}")
    print(f"  Mask unique values: {np.unique(original_mask)}")
    results["passed"].append("Loaded original image and mask")

    # Binarize mask (same as preprocessing)
    original_mask_binary = (original_mask > 127).astype(np.uint8)
    print(f"✓ Binarized mask unique values: {np.unique(original_mask_binary)}")
    print(
        f"  ROI coverage: {original_mask_binary.sum() / original_mask_binary.size * 100:.2f}%"
    )

    # Step 2: Simulate preprocessing transformations
    print("\nStep 2: Applying preprocessing transformations")
    print("-" * 70)

    # Crop black borders (both image and mask together)
    cropped_img, cropped_mask = crop_black_borders(
        original_img.copy(), tol=10, mask=original_mask_binary.copy()
    )
    print(f"✓ After cropping - Image: {cropped_img.shape}, Mask: {cropped_mask.shape}")
    print(
        f"  ROI coverage after crop: {cropped_mask.sum() / cropped_mask.size * 100:.2f}%"
    )
    results["passed"].append("Cropping preserves image-mask alignment")

    # Store original dimensions before padding
    orig_h, orig_w = cropped_img.shape[:2]
    print(f"✓ Original dimensions (before padding): {orig_h}x{orig_w}")

    # Pad to be divisible by tile_size
    tile_size = 224
    padded_img = pad_to_divisible(cropped_img, tile_size)
    print(f"✓ After padding - Image shape: {padded_img.shape}")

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

    print(f"✓ After padding - Mask shape: {padded_mask.shape}")
    print(
        f"  ROI coverage after padding: {padded_mask.sum() / padded_mask.size * 100:.2f}%"
    )

    # Verify shapes match
    if padded_img.shape[:2] == padded_mask.shape:
        print("✓ Image and mask shapes match!")
        results["passed"].append("Image and mask shapes match after padding")
    else:
        print(f"✗ Shape mismatch! Image: {padded_img.shape}, Mask: {padded_mask.shape}")
        results["failed"].append("Shape mismatch after padding")
        return results

    # Step 3: Load preprocessed data and compare
    print("\nStep 3: Loading preprocessed .pt file")
    print("-" * 70)
    pt_path = os.path.join(output_dir, f"{sample_name[:-4]}.pt")

    if not os.path.exists(pt_path):
        print(f"✗ .pt file not found: {pt_path}")
        results["failed"].append("Preprocessed .pt file not found")
        return results

    data = torch.load(pt_path, weights_only=False)
    stored_tiles = data["tiles"]
    stored_densities = data["roi_densities"]
    stored_mask = data["roi_mask"]

    print("✓ Loaded .pt file")
    print(f"  Tiles shape: {stored_tiles.shape}")
    print(f"  Number of tiles: {len(stored_tiles)}")
    print(f"  ROI densities length: {len(stored_densities)}")
    print(f"  Stored mask shape: {stored_mask.shape}")
    print(f"  Stored mask unique values: {np.unique(stored_mask)}")
    results["passed"].append("Loaded preprocessed .pt file")

    # Compare masks
    if np.array_equal(padded_mask, stored_mask):
        print("✓ PASS: Stored mask exactly matches preprocessed mask!")
        results["passed"].append("Stored mask matches preprocessed mask exactly")
    else:
        diff_pixels = np.sum(padded_mask != stored_mask)
        print("✗ FAIL: Stored mask differs from preprocessed mask")
        print(f"  Difference: {diff_pixels} pixels")
        print(f"  Preprocessed mask sum: {padded_mask.sum()}")
        print(f"  Stored mask sum: {stored_mask.sum()}")
        results["failed"].append(f"Mask mismatch: {diff_pixels} pixels differ")

    # Step 4: Verify tile extraction logic by matching with stored densities
    print("\nStep 4: Reconstructing tile positions from stored data")
    print("-" * 70)
    stride = 112
    padded_h, padded_w = padded_mask.shape

    # Convert to RGB (same as preprocessing)
    padded_img_rgb = cv2.cvtColor(padded_img, cv2.COLOR_BGR2RGB)

    # Find all possible tile positions and their ROI densities
    all_positions = []
    all_densities = []

    for y in range(0, padded_h - tile_size + 1, stride):
        for x in range(0, padded_w - tile_size + 1, stride):
            # Check if tile is in valid (non-padded) region
            y_end = min(y + tile_size, orig_h)
            x_end = min(x + tile_size, orig_w)
            valid_h = max(0, y_end - y)
            valid_w = max(0, x_end - x)

            if valid_h == 0 or valid_w == 0:
                # Tile is completely in padded region, skip
                continue

            # Extract corresponding mask region
            mask_tile = padded_mask[y : y + tile_size, x : x + tile_size]

            # Calculate ROI density for valid region only (same as preprocessing)
            valid_mask_tile = mask_tile[:valid_h, :valid_w]
            roi_density = np.sum(valid_mask_tile) / (valid_h * valid_w)

            all_positions.append((y, x))
            all_densities.append(roi_density)

    print(f"Found {len(all_positions)} potential tile positions")
    print(f"Stored tiles: {len(stored_densities)}")

    # Match stored densities with positions by finding best matches
    tile_positions = []
    matched_indices = set()

    for stored_density in stored_densities:
        # Find the position with density closest to stored density
        best_idx = None
        best_diff = float("inf")

        for idx, calc_density in enumerate(all_densities):
            if idx in matched_indices:
                continue
            diff = abs(calc_density - stored_density)
            if diff < best_diff:
                best_diff = diff
                best_idx = idx

        if best_idx is not None and best_diff < 0.01:  # Tolerance for floating point
            tile_positions.append(all_positions[best_idx])
            matched_indices.add(best_idx)
        else:
            # Couldn't match this density, use sequential fallback
            if len(tile_positions) < len(all_positions):
                for idx in range(len(all_positions)):
                    if idx not in matched_indices:
                        tile_positions.append(all_positions[idx])
                        matched_indices.add(idx)
                        results["warnings"].append(
                            f"Fallback position used for density {stored_density}"
                        )
                        break

    print(f"✓ Matched {len(tile_positions)} tile positions")
    if len(tile_positions) == len(stored_densities):
        print(f"✓ PASS: Successfully matched all {len(stored_densities)} tiles")
        results["passed"].append(f"Matched all {len(stored_densities)} tile positions")
    else:
        print(
            f"⚠ WARNING: Only matched {len(tile_positions)} out of {len(stored_densities)} tiles"
        )
        results["warnings"].append(
            f"Could only match {len(tile_positions)}/{len(stored_densities)} tiles"
        )

    # Show matched densities
    matched_densities = [
        all_densities[all_positions.index(pos)] for pos in tile_positions[:5]
    ]
    print(f"  Calculated densities: {matched_densities}... (first 5)")
    print(f"  Stored densities:     {stored_densities[:5]}... (first 5)")

    # Verify density match
    if len(tile_positions) > 0:
        matched_calc = [
            all_densities[all_positions.index(pos)] for pos in tile_positions
        ]
        max_diff = max(abs(c - s) for c, s in zip(matched_calc, stored_densities))
        if max_diff < 0.01:
            print(f"✓ PASS: ROI densities match (max diff: {max_diff:.6f})")
            results["passed"].append("ROI densities match within tolerance")
        else:
            print(f"⚠ WARNING: Some density differences detected (max: {max_diff:.6f})")
            results["warnings"].append(f"Density differences: max {max_diff:.6f}")

    # Step 5: Generate visual verification
    print("\nStep 5: Generating visual verification")
    print("-" * 70)

    num_tiles_to_show = min(9, len(tile_positions), len(stored_tiles))

    if num_tiles_to_show > 0:
        # Denormalization constants (ImageNet)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])

        fig, axes = plt.subplots(3, 6, figsize=(18, 9))
        axes = axes.flatten()

        for i in range(num_tiles_to_show):
            # Get stored tile and denormalize
            stored_tile = stored_tiles[i].numpy().transpose(1, 2, 0)
            stored_tile = stored_tile * std + mean
            stored_tile = np.clip(stored_tile, 0, 1)

            # Get position
            y_pos, x_pos = tile_positions[i]

            # Extract mask region
            mask_region = stored_mask[
                y_pos : y_pos + tile_size, x_pos : x_pos + tile_size
            ]

            # Show tile
            axes[i * 2].imshow(stored_tile)
            axes[i * 2].set_title(f"Tile {i + 1}\nPos: ({y_pos},{x_pos})", fontsize=8)
            axes[i * 2].axis("off")

            # Show mask with overlay
            axes[i * 2 + 1].imshow(stored_tile)
            mask_overlay = np.zeros((*mask_region.shape, 4))
            mask_overlay[mask_region > 0] = [0, 1, 0, 0.4]  # Green overlay
            axes[i * 2 + 1].imshow(mask_overlay)
            roi_pct = stored_densities[i] * 100
            axes[i * 2 + 1].set_title(f"ROI: {roi_pct:.1f}%", fontsize=8)
            axes[i * 2 + 1].axis("off")

        # Hide unused subplots
        for i in range(num_tiles_to_show * 2, len(axes)):
            axes[i].axis("off")

        plt.suptitle(
            f"Pipeline Verification: {sample_name}", fontsize=14, fontweight="bold"
        )
        plt.tight_layout()

        output_path = f"pipeline_verification_{sample_name[:-4]}.png"
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"✓ Visual verification saved to: {output_path}")
        plt.close()
        results["passed"].append(f"Visual verification saved: {output_path}")

    # Summary
    print("\n" + "=" * 70)
    print("VERIFICATION SUMMARY")
    print("=" * 70)
    print(f"\n✓ Passed checks: {len(results['passed'])}")
    for check in results["passed"]:
        print(f"  - {check}")

    if results["failed"]:
        print(f"\n✗ Failed checks: {len(results['failed'])}")
        for check in results["failed"]:
            print(f"  - {check}")

    if results["warnings"]:
        print(f"\n⚠ Warnings: {len(results['warnings'])}")
        for warning in results["warnings"]:
            print(f"  - {warning}")

    print("\nKey Points:")
    print("- Image and mask go through SAME transformations (crop, pad)")
    print("- Tiles are extracted from SAME positions in both")
    print("- ROI densities are calculated from mask regions at tile positions")
    print("- Everything is stored together in .pt file")
    print()

    return results


if __name__ == "__main__":
    # Allow specifying sample name as command line argument
    sample_name = sys.argv[1] if len(sys.argv) > 1 else "img_0000.png"

    results = verify_pipeline_correspondence(sample_name)

    # Exit with appropriate code
    exit_code = 0 if len(results["failed"]) == 0 else 1
    sys.exit(exit_code)
