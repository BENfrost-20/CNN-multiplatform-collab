"""
Test script for Phikon tiling preprocessing pipeline.
Tests on real data only.
"""

import os

import cv2
import matplotlib

matplotlib.use("Agg")  # Non-interactive backend - no windows
import matplotlib.pyplot as plt
import numpy as np

from my_lib.data_module import (
    PhikonTilingPreprocessing,
    TiledImageDataset,
)

# Output folder for visualizations
OUTPUT_DIR = "phikon_test_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_and_preprocess_image(img_path: str, crop_black: bool = True):
    """Load image and apply the same preprocessing as the dataset."""
    image = cv2.imread(img_path)

    if crop_black:
        # Same black border cropping as in the dataset
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)
            if w > 50 and h > 50:
                image = image[y : y + h, x : x + w]

    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def visualize_tiling_grid(
    image: np.ndarray,
    tiling: PhikonTilingPreprocessing,
    title: str = "",
    save_name: str = "tiling_grid",
):
    """Visualize how the image will be tiled with a grid overlay."""
    tile_info = tiling.get_tile_info(image)

    h, w = image.shape[:2]
    padded_h, padded_w = tile_info["padded_size"]
    stride = tile_info["stride"]

    # Create padded version for visualization
    padded = np.zeros((padded_h, padded_w, 3), dtype=np.uint8)
    padded[:h, :w] = image

    # Draw grid
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    # Original image
    axes[0].imshow(image)
    axes[0].set_title(f"Original: {h}x{w}")
    axes[0].axis("off")

    # Padded image with tile grid
    padded_viz = padded.copy()
    grid_h, grid_w = tile_info["grid_shape"]

    # Draw tile boundaries
    for i in range(grid_h + 1):
        y = i * stride
        if y <= padded_h:
            cv2.line(padded_viz, (0, y), (padded_w, y), (255, 0, 0), 2)
    for j in range(grid_w + 1):
        x = j * stride
        if x <= padded_w:
            cv2.line(padded_viz, (x, 0), (x, padded_h), (255, 0, 0), 2)

    # Mark padding region
    if h < padded_h or w < padded_w:
        cv2.rectangle(padded_viz, (w, 0), (padded_w, padded_h), (128, 128, 128), -1)
        cv2.rectangle(padded_viz, (0, h), (w, padded_h), (128, 128, 128), -1)

    axes[1].imshow(padded_viz)
    axes[1].set_title(
        f"Padded: {padded_h}x{padded_w} | Grid: {grid_h}x{grid_w} = {tile_info['n_tiles']} tiles\n"
        f"Stride: {stride} | Half-step: {tile_info['half_step']}"
    )
    axes[1].axis("off")

    plt.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()

    save_path = os.path.join(OUTPUT_DIR, f"{save_name}.png")
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {save_path}")

    return tile_info


def visualize_extracted_tiles(tiles, grid_shape, save_name="extracted_tiles"):
    """Visualize all extracted tiles in their grid positions."""
    grid_h, grid_w = grid_shape
    n_tiles = tiles.shape[0]

    # Denormalize for visualization
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    fig, axes = plt.subplots(grid_h, grid_w, figsize=(3 * grid_w, 3 * grid_h))

    # Handle single row/column case
    if grid_h == 1 and grid_w == 1:
        axes = np.array([[axes]])
    elif grid_h == 1:
        axes = axes.reshape(1, -1)
    elif grid_w == 1:
        axes = axes.reshape(-1, 1)

    for idx in range(n_tiles):
        i, j = idx // grid_w, idx % grid_w

        tile = tiles[idx].permute(1, 2, 0).numpy()  # (C, H, W) -> (H, W, C)
        tile = tile * std + mean  # Denormalize
        tile = np.clip(tile, 0, 1)

        axes[i, j].imshow(tile)
        axes[i, j].set_title(f"Tile {idx}", fontsize=10)
        axes[i, j].axis("off")

    plt.suptitle(f"Extracted Tiles: {grid_h}x{grid_w} = {n_tiles} tiles", fontsize=14)
    plt.tight_layout()

    save_path = os.path.join(OUTPUT_DIR, f"{save_name}.png")
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {save_path}")


def test_single_image(img_path: str, half_step: bool = False, prefix: str = ""):
    """Test tiling on a single real image."""
    print("=" * 60)
    print(f"Testing: {os.path.basename(img_path)}")
    print(f"Half-step: {half_step}")
    print("=" * 60)

    # Load and preprocess
    image = load_and_preprocess_image(img_path)
    print(f"Image shape after preprocessing: {image.shape}")

    # Create tiling module
    tiling = PhikonTilingPreprocessing(img_size=224, half_step=half_step)

    # Show tiling grid
    step_str = "halfstep" if half_step else "fullstep"
    save_name = f"{prefix}grid_{step_str}" if prefix else f"grid_{step_str}"

    tile_info = visualize_tiling_grid(
        image, tiling, title=os.path.basename(img_path), save_name=save_name
    )
    print("\nTile info:")
    for k, v in tile_info.items():
        print(f"  {k}: {v}")

    # Extract tiles
    tiles = tiling.process_image(image)
    print(f"\nExtracted tiles shape: {tiles.shape}")
    print(f"Expected shape: ({tile_info['n_tiles']}, 3, 224, 224)")

    # Verify dimensions
    assert tiles.shape == (tile_info["n_tiles"], 3, 224, 224), "Dimension mismatch!"
    print("✓ Dimensions correct!")

    # Visualize extracted tiles
    tiles_save_name = f"{prefix}tiles_{step_str}" if prefix else f"tiles_{step_str}"
    visualize_extracted_tiles(tiles, tile_info["grid_shape"], save_name=tiles_save_name)

    return image, tiles, tile_info


def test_dataset_samples(n_samples: int = 3, half_step: bool = False):
    """Test tiling on multiple samples from the dataset."""
    print("\n" + "=" * 60)
    print(f"Testing {n_samples} samples from dataset")
    print("=" * 60)

    dataset = TiledImageDataset(
        data_dir="data/train_data",
        labels_csv="data/train_labels.csv",
        classification_json="manual_fix_classification_report.json",
        exclude_shreks=True,
        tile_size=224,
        half_step=half_step,
    )

    print(f"Dataset size: {len(dataset)}")
    print(f"Classes: {dataset.label_to_idx}")

    for i in range(min(n_samples, len(dataset))):
        img_path = dataset.samples[i][0]
        label_idx = dataset.samples[i][1]
        label_name = dataset.idx_to_label[label_idx]

        print(f"\n--- Sample {i}: {os.path.basename(img_path)} ({label_name}) ---")

        # Get tiles from dataset
        tiles, label = dataset[i]
        tile_info = dataset.get_tile_info(i)

        print(f"Tiles shape: {tiles.shape}")
        print(f"Tile info: {tile_info}")

        # Verify dimensions
        assert tiles.shape[0] == tile_info["n_tiles"], "Tile count mismatch!"
        assert tiles.shape[1:] == (3, 224, 224), "Tile size mismatch!"
        print("✓ Dimensions correct!")

        # Visualize this sample
        image = load_and_preprocess_image(img_path)
        tiling = PhikonTilingPreprocessing(img_size=224, half_step=half_step)

        visualize_tiling_grid(
            image,
            tiling,
            title=f"{os.path.basename(img_path)} - {label_name}",
            save_name=f"sample_{i}_grid",
        )
        visualize_extracted_tiles(
            tiles, tile_info["grid_shape"], save_name=f"sample_{i}_tiles"
        )


if __name__ == "__main__":
    print("Testing Phikon Tiling Pipeline on Real Data")
    print(f"Output folder: {OUTPUT_DIR}/\n")

    # Find first available image
    data_dir = "data/train_data"
    images = [f for f in os.listdir(data_dir) if f.endswith((".jpg", ".png", ".jpeg"))]

    if images:
        first_img = os.path.join(data_dir, images[0])

        # Test without half-step
        print("\n" + "=" * 60)
        print("WITHOUT HALF-STEP (stride=224)")
        print("=" * 60)
        test_single_image(first_img, half_step=False, prefix="first_")

        # Test with half-step
        print("\n" + "=" * 60)
        print("WITH HALF-STEP (stride=112)")
        print("=" * 60)
        test_single_image(first_img, half_step=True, prefix="first_")

        # Test multiple samples from dataset
        test_dataset_samples(n_samples=3, half_step=False)

        print("\n" + "=" * 60)
        print(f"All tests completed! Check {OUTPUT_DIR}/ for visualizations.")
        print("=" * 60)
    else:
        print(f"No images found in {data_dir}")
