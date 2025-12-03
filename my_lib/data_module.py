import os

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

# Transformation to apply to the train and val/test set


# TODO: Automate this computation

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

data_transforms = {
    "train": transforms.Compose(
        [
            # RandomResizedCrop is generally better than Resize for training
            # as it changes scale and aspect ratio, forcing the model to learn robustness.
            transforms.RandomResizedCrop(),
            transforms.RandomHorizontalFlip(),
            # Add ColorJitter if lighting conditions vary in your data
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
            ),
            transforms.ToTensor(),  # Converts HWC (PIL) [0,255] -> CHW (Float) [0.0, 1.0]
            # Normalize MUST happen after ToTensor
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    ),
    "val": transforms.Compose(
        [
            transforms.Resize(),
            transforms.CenterCrop(),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    ),
}


def make_torch_ds():
    """
    Given the path of the data this function returns a torch dataset of the set
    """
    pass


def make_split():
    """
    Split data into train and val set
    """
    pass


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
