"""
Example script showing the new 2-step pipeline for data preprocessing and loading.

STEP 1: Preprocess images once (crops borders, pads for tiling)
STEP 2: Load preprocessed images during training

This is much more efficient than processing on-the-fly every epoch!
"""

from my_lib.data_module import prepare_tiled_dataloaders, preprocess_images

# =============================================================================
# STEP 1: Preprocess images (RUN ONCE BEFORE TRAINING)
# =============================================================================


def step1_preprocess():
    """
    Run this once to clean all images.
    This will:
    - Crop black borders
    - Remove background (HSV saturation-based tissue detection)
    - Remove random specs and isolated noise
    - Pad images to be divisible by tile_size
    - Filter out shreks/blobs
    - Filter out manually excluded samples
    - Save cleaned images to output directory
    """
    print("=" * 60)
    print("STEP 1: Preprocessing images")
    print("=" * 60)

    stats = preprocess_images(
        input_dir="data/train_data",  # Raw images
        output_dir="data/train_data_clean",  # Cleaned images
        labels_csv="data/train_labels.csv",  # Original labels
        classification_json="manual_fix_classification_report.json",  # Shrek/blob classification
        exclude_list_json="exclude_samples.json",  # Manually excluded samples
        tile_size=224,  # Tile size (224 for ResNet, etc.)
        exclude_shreks=True,  # Remove shrek images
        exclude_blobs=False,  # Keep blob images
        remove_bg=True,  # Enable background removal
        blur_ksize=5,  # Gaussian blur kernel size (must be odd)
        remove_specs=True,  # Remove random specs/noise
    )

    print(f"\nPreprocessed {stats['processed']} images")
    print("Cleaned images saved to: data/train_data_clean/")
    print("Filtered labels saved to: data/train_labels_clean.csv")


# =============================================================================
# STEP 2: Create dataloaders (USE DURING TRAINING)
# =============================================================================


def step2_create_dataloaders():
    """
    Create dataloaders from preprocessed images.
    This is fast because images are already cleaned!
    """
    print("\n" + "=" * 60)
    print("STEP 2: Creating dataloaders")
    print("=" * 60)

    train_loader, val_loader, info = prepare_tiled_dataloaders(
        data_dir="data/train_data_clean",  # Preprocessed images
        labels_csv="data/train_labels_clean.csv",  # Filtered labels
        tile_size=224,  # Same as preprocessing
        half_step=False,  # No overlap (stride=224)
        batch_size=1,  # MIL requires batch_size=1
        val_split=0.2,  # 20% validation
        mean=[0.485, 0.456, 0.406],  # ImageNet means
        std=[0.229, 0.224, 0.225],  # ImageNet stds
        seed=42,
    )

    print("\nDataset info:")
    print(f"  Classes: {info['num_classes']}")
    print(f"  Train samples: {info['train_size']}")
    print(f"  Val samples: {info['val_size']}")
    print(f"  Tile size: {info['tile_size']}x{info['tile_size']}")
    print(f"  Stride: {info['stride']}")

    return train_loader, val_loader, info


# =============================================================================
# Full pipeline example
# =============================================================================

if __name__ == "__main__":
    # STEP 1: Preprocess images (run once)
    # Uncomment this if you haven't preprocessed yet:
    # step1_preprocess()

    # STEP 2: Create dataloaders (use during training)
    train_loader, val_loader, info = step2_create_dataloaders()

    # Test loading one batch
    print("\n" + "=" * 60)
    print("Testing data loading")
    print("=" * 60)

    tiles_list, labels = next(iter(train_loader))
    tiles = tiles_list[0]  # First sample in batch
    label = labels[0]

    print("\nLoaded batch:")
    print(f"  Tiles shape: {tiles.shape}")  # (N_tiles, 3, 224, 224)
    print(f"  Label: {label.item()}")
    print(f"  Number of tiles: {tiles.shape[0]}")

    print("\n✓ Data pipeline working correctly!")
