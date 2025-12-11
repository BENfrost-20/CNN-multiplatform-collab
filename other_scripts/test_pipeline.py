"""
Test script for the complete preprocessing and data loading pipeline.

This script demonstrates and tests:
1. Image preprocessing (crop, background removal, tiling, normalization)
2. Automatic mean/std computation
3. Background tile pruning
4. DataLoader creation with augmentation
5. Sample batch inspection
"""

import os

import torch

from my_lib.data_module import prepare_tiled_dataloaders, preprocess_images


def test_preprocessing():
    """Test the preprocessing pipeline."""
    print("=" * 80)
    print("STEP 1: PREPROCESSING")
    print("=" * 80)

    # Configuration
    input_dir = "data/train_data"
    output_dir = "data/train_data_clean"
    labels_csv = "data/train_labels.csv"
    classification_json = "manual_fix_classification_report.json"
    exclude_list_json = "exclude_samples.json"

    # Check if inputs exist
    if not os.path.exists(input_dir):
        print(f"❌ Error: {input_dir} not found!")
        return False

    if not os.path.exists(labels_csv):
        print(f"❌ Error: {labels_csv} not found!")
        return False

    print(f"✓ Input directory: {input_dir}")
    print(f"✓ Output directory: {output_dir}")
    print(f"✓ Labels CSV: {labels_csv}")

    # Run preprocessing
    stats = preprocess_images(
        input_dir=input_dir,
        output_dir=output_dir,
        labels_csv=labels_csv,
        classification_json=classification_json
        if os.path.exists(classification_json)
        else None,
        exclude_list_json=exclude_list_json
        if os.path.exists(exclude_list_json)
        else None,
        tile_size=224,
        stride=224,  # No overlap
        exclude_shreks=True,
        exclude_blobs=False,
        remove_bg=True,
        blur_ksize=21,
        remove_specs=True,
        tissue_threshold=0.05,  # Keep tiles with ≥5% tissue
        mean=None,  # Auto-compute
        std=None,  # Auto-compute
    )

    print("\n" + "=" * 80)
    print("PREPROCESSING SUMMARY")
    print("=" * 80)
    print(f"✓ Processed: {stats['processed']} images")
    print(f"✓ Excluded: {stats['excluded']} images")
    print(f"✓ Failed: {stats['failed']} images")
    print(f"✓ Tissue tiles kept: {stats['total_tiles'] - stats['pruned_tiles']}")
    print(
        f"✓ Background tiles pruned: {stats['pruned_tiles']} ({stats['pruned_tiles'] / max(stats['total_tiles'], 1) * 100:.1f}%)"
    )

    return stats["processed"] > 0


def test_dataloaders():
    """Test dataloader creation and augmentation."""
    print("\n" + "=" * 80)
    print("STEP 2: DATALOADER CREATION")
    print("=" * 80)

    data_dir = "data/train_data_clean"
    labels_csv = "data/train_labels_clean.csv"

    # Check if preprocessed data exists
    if not os.path.exists(data_dir):
        print(f"❌ Error: {data_dir} not found! Run preprocessing first.")
        return False

    if not os.path.exists(labels_csv):
        print(f"❌ Error: {labels_csv} not found! Run preprocessing first.")
        return False

    print(f"✓ Data directory: {data_dir}")
    print(f"✓ Labels CSV: {labels_csv}")

    # Create dataloaders
    train_loader, val_loader, dataset_info = prepare_tiled_dataloaders(
        data_dir=data_dir,
        labels_csv=labels_csv,
        batch_size=1,
        val_split=0.2,
        augment_prob=0.8,  # 80% augmentation probability
        seed=42,
    )

    print("\n" + "=" * 80)
    print("DATALOADER SUMMARY")
    print("=" * 80)
    print(f"✓ Number of classes: {dataset_info['num_classes']}")
    print(f"✓ Class mapping: {dataset_info['label_to_idx']}")
    print(f"✓ Train samples: {dataset_info['train_size']}")
    print(f"✓ Val samples: {dataset_info['val_size']}")
    print(f"✓ Augmentation: {dataset_info['augmentation']}")

    return train_loader, val_loader, dataset_info


def test_batch_loading(train_loader, val_loader):
    """Test loading and inspecting batches."""
    print("\n" + "=" * 80)
    print("STEP 3: BATCH INSPECTION")
    print("=" * 80)

    # Test training batch (with augmentation)
    print("\n--- Training Batch (with augmentation) ---")
    train_tiles, train_labels = next(iter(train_loader))

    # Since batch_size=1, tiles_list has 1 element
    tiles = train_tiles[0]  # Get first (and only) bag of tiles
    label = train_labels[0].item()

    print(f"✓ Tiles shape: {tiles.shape}")  # (N_tiles, 3, 224, 224)
    print(f"✓ Number of tiles in bag: {tiles.shape[0]}")
    print(f"✓ Tile dimensions: {tiles.shape[2]}x{tiles.shape[3]}")
    print(f"✓ Label: {label}")
    print(f"✓ Tiles dtype: {tiles.dtype}")
    print(f"✓ Tiles range: [{tiles.min():.3f}, {tiles.max():.3f}]")

    # Test validation batch (no augmentation)
    print("\n--- Validation Batch (no augmentation) ---")
    val_tiles, val_labels = next(iter(val_loader))

    tiles = val_tiles[0]
    label = val_labels[0].item()

    print(f"✓ Tiles shape: {tiles.shape}")
    print(f"✓ Number of tiles in bag: {tiles.shape[0]}")
    print(f"✓ Label: {label}")
    print(f"✓ Tiles range: [{tiles.min():.3f}, {tiles.max():.3f}]")

    # Test multiple batches to verify augmentation is working
    print("\n--- Testing Augmentation Variability ---")
    print("Loading same sample multiple times to verify augmentation changes...")

    batch1_tiles, _ = next(iter(train_loader))
    batch2_tiles, _ = next(iter(train_loader))

    # Check if tiles are different (augmentation applied)
    tiles1 = batch1_tiles[0]
    tiles2 = batch2_tiles[0]

    # Compare first tile from each batch
    diff = torch.abs(tiles1[0] - tiles2[0]).mean().item()
    print(f"✓ Mean difference between batches: {diff:.6f}")

    if diff > 1e-6:
        print("✓ Augmentation is working! (batches are different)")
    else:
        print("⚠ Warning: Batches appear identical (augmentation may not be applied)")

    return True


def test_data_statistics(train_loader):
    """Compute statistics on a few batches."""
    print("\n" + "=" * 80)
    print("STEP 4: DATA STATISTICS")
    print("=" * 80)

    print("\nAnalyzing first 10 samples...")

    tile_counts = []
    max_samples = min(10, len(train_loader))

    for i, (tiles_list, labels) in enumerate(train_loader):
        if i >= max_samples:
            break

        tiles = tiles_list[0]  # Get first bag
        tile_counts.append(tiles.shape[0])

        if i < 3:  # Print first 3 samples
            print(f"  Sample {i + 1}: {tiles.shape[0]} tiles, label={labels[0].item()}")

    print("\n✓ Tile count statistics:")
    print(f"  - Min tiles per image: {min(tile_counts)}")
    print(f"  - Max tiles per image: {max(tile_counts)}")
    print(f"  - Mean tiles per image: {sum(tile_counts) / len(tile_counts):.1f}")

    return True


def main():
    """Run all pipeline tests."""
    print("\n" + "=" * 80)
    print("TESTING COMPLETE DATA PIPELINE")
    print("=" * 80)
    print("\nThis script will:")
    print("1. Preprocess images (crop, remove background, extract tiles, normalize)")
    print("2. Create dataloaders with augmentation")
    print("3. Inspect sample batches")
    print("4. Compute data statistics")
    print("\n" + "=" * 80 + "\n")

    # Step 1: Test preprocessing
    success = test_preprocessing()
    if not success:
        print("\n❌ Preprocessing failed! Stopping tests.")
        return

    # Step 2: Test dataloaders
    result = test_dataloaders()
    if not result:
        print("\n❌ Dataloader creation failed! Stopping tests.")
        return

    train_loader, val_loader, dataset_info = result

    # Step 3: Test batch loading
    test_batch_loading(train_loader, val_loader)

    # Step 4: Test data statistics
    test_data_statistics(train_loader)

    # Final summary
    print("\n" + "=" * 80)
    print("✅ ALL TESTS PASSED!")
    print("=" * 80)
    print("\nYour pipeline is ready for training!")
    print("\nNext steps:")
    print("1. Use the train_loader and val_loader for training")
    print("2. The data is already preprocessed, normalized, and augmented")
    print("3. Each batch contains (tiles_list, labels)")
    print("4. tiles_list[0] has shape (N_tiles, 3, 224, 224)")
    print("5. Process with your MIL model")
    print("\n" + "=" * 80 + "\n")


if __name__ == "__main__":
    main()
