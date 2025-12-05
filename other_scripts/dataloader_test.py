"""
Test script to verify the data loader pipeline is working correctly.
"""

import os

import matplotlib.pyplot as plt
import torch

from my_lib.data_module import prepare_dataloaders


def denormalize(tensor, mean, std):
    """Denormalize a tensor for visualization."""
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)
    return tensor * std + mean


def test_dataloader():
    print("=" * 60)
    print("DATALOADER TEST")
    print("=" * 60)

    # 1. Create dataloaders
    print("\n[1] Creating dataloaders...")
    train_loader, val_loader, info = prepare_dataloaders(
        data_dir="data",
        classification_json="manual_fix_classification_report.json",
        img_size=224,
        batch_size=8,
        val_split=0.2,
        exclude_shreks=True,
        caccola_prob=1,
    )

    print("\n[2] Dataset info:")
    print(f"    - Number of classes: {info['num_classes']}")
    print(f"    - Class mapping: {info['label_to_idx']}")
    print(f"    - Train size: {info['train_size']}")
    print(f"    - Val size: {info['val_size']}")
    print(f"    - Image size: {info['img_size']}x{info['img_size']}")

    # 2. Test fetching a batch
    print("\n[3] Fetching a batch from train_loader...")
    images, labels = next(iter(train_loader))

    print(f"    - Batch images shape: {images.shape}")
    print(f"    - Batch labels shape: {labels.shape}")
    print(f"    - Image dtype: {images.dtype}")
    print(f"    - Labels in batch: {labels.tolist()}")
    print(f"    - Label names: {[info['idx_to_label'][l.item()] for l in labels]}")

    # 3. Check image statistics
    print("\n[4] Image statistics:")
    print(f"    - Min value: {images.min().item():.4f}")
    print(f"    - Max value: {images.max().item():.4f}")
    print(f"    - Mean value: {images.mean().item():.4f}")
    print(f"    - Std value: {images.std().item():.4f}")

    # 4. Test iteration
    print("\n[5] Testing full epoch iteration...")
    num_batches = 0
    total_samples = 0
    for batch_images, batch_labels in train_loader:
        num_batches += 1
        total_samples += batch_images.shape[0]
    print(f"    - Total batches: {num_batches}")
    print(f"    - Total samples: {total_samples}")

    # 5. Visualize some samples
    print("\n[6] Saving sample visualization...")
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    # ImageNet defaults (used in transforms)
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    for i in range(min(8, len(images))):
        img = denormalize(images[i], mean, std)
        img = img.permute(1, 2, 0).numpy()
        img = img.clip(0, 1)

        label_idx = labels[i].item()
        label_name = info["idx_to_label"][label_idx]

        axes[i].imshow(img)
        axes[i].set_title(f"Label: {label_name} ({label_idx})")
        axes[i].axis("off")

    plt.tight_layout()
    plt.savefig("dataloader_test_samples.png", dpi=150)
    print("    - Saved to: dataloader_test_samples.png")

    # 6. Test validation loader
    print("\n[7] Testing validation loader...")
    val_images, val_labels = next(iter(val_loader))
    print(f"    - Val batch shape: {val_images.shape}")

    # 7. Visualize 25 samples in 5x5 grid
    print("\n[8] Saving 5x5 grid visualization...")
    fig, axes = plt.subplots(5, 5, figsize=(15, 15))
    axes = axes.flatten()

    # Collect 25 samples from train_loader
    all_images = []
    all_labels = []
    for batch_images, batch_labels in train_loader:
        all_images.append(batch_images)
        all_labels.append(batch_labels)
        if sum(img.shape[0] for img in all_images) >= 25:
            break

    all_images = torch.cat(all_images, dim=0)[:25]
    all_labels = torch.cat(all_labels, dim=0)[:25]

    for i in range(25):
        img = denormalize(all_images[i], mean, std)
        img = img.permute(1, 2, 0).numpy()
        img = img.clip(0, 1)

        label_idx = all_labels[i].item()
        label_name = info["idx_to_label"][label_idx]

        axes[i].imshow(img)
        axes[i].set_title(f"{label_name}", fontsize=10)
        axes[i].axis("off")

    plt.tight_layout()
    plt.savefig("dataloader_test_grid_5x5.png", dpi=150)
    print("    - Saved to: dataloader_test_grid_5x5.png")

    # 8. Save ALL dataset samples in 5x5 grids to a folder
    print("\n[9] Saving all dataset samples in 5x5 grids...")
    output_folder = "dataset_grids"
    os.makedirs(output_folder, exist_ok=True)

    # Collect all samples from train_loader
    all_images = []
    all_labels = []
    for batch_images, batch_labels in train_loader:
        all_images.append(batch_images)
        all_labels.append(batch_labels)

    all_images = torch.cat(all_images, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    total_samples = len(all_images)
    samples_per_grid = 25
    num_grids = (total_samples + samples_per_grid - 1) // samples_per_grid

    print(f"    - Total samples: {total_samples}")
    print(f"    - Number of grids: {num_grids}")

    for grid_idx in range(num_grids):
        start_idx = grid_idx * samples_per_grid
        end_idx = min(start_idx + samples_per_grid, total_samples)

        fig, axes = plt.subplots(5, 5, figsize=(15, 15))
        axes = axes.flatten()

        for i in range(25):
            sample_idx = start_idx + i
            if sample_idx < total_samples:
                img = denormalize(all_images[sample_idx], mean, std)
                img = img.permute(1, 2, 0).numpy()
                img = img.clip(0, 1)

                label_idx = all_labels[sample_idx].item()
                label_name = info["idx_to_label"][label_idx]

                axes[i].imshow(img)
                axes[i].set_title(f"{label_name}", fontsize=10)
            axes[i].axis("off")

        plt.tight_layout()
        grid_path = os.path.join(output_folder, f"grid_{grid_idx + 1:03d}.png")
        plt.savefig(grid_path, dpi=150)
        plt.close(fig)

    print(f"    - Saved {num_grids} grids to: {output_folder}/")

    print("\n" + "=" * 60)
    print("✅ ALL TESTS PASSED!")
    print("=" * 60)


if __name__ == "__main__":
    test_dataloader()
