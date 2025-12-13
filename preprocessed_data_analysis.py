"""
Test script to analyze class distribution after creating train/val splits.
"""

import pandas as pd
from collections import Counter
from my_lib.data_module import prepare_tiled_dataloaders


def print_class_distribution(dataset, split_name, label_mapping):
    """
    Print the class distribution for a dataset split.
    
    Args:
        dataset: The dataset (subset) to analyze
        split_name: Name of the split (e.g., 'Training' or 'Validation')
        label_mapping: Dictionary mapping class indices to class names
    """
    # Extract labels from the subset
    if hasattr(dataset, 'indices'):
        # It's a Subset
        base_dataset = dataset.dataset
        indices = dataset.indices
        labels = [base_dataset.targets[i] for i in indices]
    else:
        # It's a regular dataset
        labels = dataset.targets
    
    # Count labels
    label_counts = Counter(labels)
    total = len(labels)
    
    print(f"\n{'='*60}")
    print(f"{split_name} Set Distribution")
    print(f"{'='*60}")
    print(f"Total samples: {total}\n")
    
    print(f"{'Class':<20} {'Count':<10} {'Relative Frequency':<20} {'Percentage'}")
    print(f"{'-'*60}")
    
    for class_idx in sorted(label_counts.keys()):
        count = label_counts[class_idx]
        rel_freq = count / total
        percentage = rel_freq * 100
        class_name = label_mapping.get(class_idx, f"Class {class_idx}")
        print(f"{class_name:<20} {count:<10} {rel_freq:<20.4f} {percentage:.2f}%")
    
    print(f"{'='*60}\n")


def test_split_distribution():
    """
    Test function to create splits and analyze class distribution.
    """
    print("Loading data and creating train/validation splits...")
    print("This may take a moment...\n")
    
    # Create dataloaders with stratified split
    train_loader, val_loader, dataset_info = prepare_tiled_dataloaders(
        data_dir="data/train_data_clean_roi",
        labels_csv="data/train_labels_clean.csv",
        batch_size=1,
        val_split=0.2,
        enable_augmentation=False,  # Disable for this test
        preload_in_memory=False,    # Don't preload to save memory
        seed=42
    )
    
    # Get the datasets from the loaders
    train_dataset = train_loader.dataset
    val_dataset = val_loader.dataset
    
    # Get label mapping
    idx_to_label = dataset_info['idx_to_label']
    
    # Print dataset info
    print(f"Number of classes: {dataset_info['num_classes']}")
    print(f"Training set size: {dataset_info['train_size']}")
    print(f"Validation set size: {dataset_info['val_size']}")
    print(f"Validation split ratio: {dataset_info['val_size'] / (dataset_info['train_size'] + dataset_info['val_size']):.2%}")
    
    # Print class distributions
    print_class_distribution(train_dataset, "Training", idx_to_label)
    print_class_distribution(val_dataset, "Validation", idx_to_label)
    
    # Also load and show the original full dataset distribution for comparison
    print("\n" + "="*60)
    print("Original Full Dataset Distribution (for comparison)")
    print("="*60)
    df = pd.read_csv("data/train_labels_clean.csv")
    label_counts = df['label'].value_counts()
    total = len(df)
    
    print(f"Total samples: {total}\n")
    print(f"{'Class':<20} {'Count':<10} {'Relative Frequency':<20} {'Percentage'}")
    print(f"{'-'*60}")
    
    for label, count in label_counts.items():
        rel_freq = count / total
        percentage = rel_freq * 100
        print(f"{label:<20} {count:<10} {rel_freq:<20.4f} {percentage:.2f}%")
    
    print(f"{'='*60}\n")
    
    # Verify stratification worked correctly
    print("\nVerification: Checking if stratification preserved class proportions...")
    print("(Train and validation distributions should be similar to the original)")


if __name__ == "__main__":
    test_split_distribution()
