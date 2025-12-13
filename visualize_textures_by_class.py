"""
Script to visualize textures from preprocessed images grouped by class.

This script:
1. Loads preprocessed images from data/train_data_clean
2. Splits them based on their class (from data/train_labels.csv - NOT train_labels_clean.csv)
3. Creates plots showing the texture contained in the images (after mask application)
"""

import os
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm


def load_preprocessed_data(data_dir: str, labels_csv: str):
    """
    Load preprocessed .pt files and organize by class.
    
    Args:
        data_dir: Directory containing .pt files
        labels_csv: Path to labels CSV with actual class labels
    
    Returns:
        Dictionary mapping class names to lists of (tiles, filename) tuples
    """
    # Load labels
    labels_df = pd.read_csv(labels_csv)
    print(f"Loaded {len(labels_df)} labels from {labels_csv}")
    print(f"Classes: {labels_df['label'].value_counts().to_dict()}")
    
    # Create mapping from filename to label
    filename_to_label = {}
    for _, row in labels_df.iterrows():
        # Convert img_0000.png to img_0000.pt
        pt_filename = row['sample_index'].replace('.png', '.pt').replace('.jpg', '.pt')
        filename_to_label[pt_filename] = row['label']
    
    # Load .pt files and organize by class
    class_data = defaultdict(list)
    pt_files = sorted([f for f in os.listdir(data_dir) if f.endswith('.pt')])
    
    print(f"\nLoading {len(pt_files)} preprocessed files...")
    
    for pt_file in tqdm(pt_files):
        pt_path = os.path.join(data_dir, pt_file)
        
        # Get label for this file
        label = filename_to_label.get(pt_file, 'Unknown')
        
        try:
            # Load the preprocessed data
            data = torch.load(pt_path, weights_only=False)
            
            # Extract tiles tensor (N, 3, 224, 224)
            tiles = data['tiles']
            roi_mask = data.get('roi_mask', None)
            
            class_data[label].append({
                'tiles': tiles,
                'filename': pt_file,
                'roi_mask': roi_mask,
                'num_tiles': tiles.shape[0]
            })
            
        except Exception as e:
            print(f"Error loading {pt_file}: {e}")
    
    return class_data


def visualize_texture_grid(class_data: dict, output_dir: str = "texture_visualizations", 
                          samples_per_class: int = 5, tiles_per_sample: int = 4):
    """
    Create texture visualization grids for each class.
    
    Args:
        class_data: Dictionary mapping class names to sample data
        output_dir: Directory to save visualizations
        samples_per_class: Number of samples to show per class
        tiles_per_sample: Number of tiles to show per sample
    """
    os.makedirs(output_dir, exist_ok=True)
    
    for class_name, samples in class_data.items():
        print(f"\nVisualizing class: {class_name} ({len(samples)} samples)")
        
        # Skip if no samples
        if len(samples) == 0:
            continue
        
        # Limit to requested number of samples
        samples_to_show = samples[:samples_per_class]
        
        # Create figure
        n_rows = len(samples_to_show)
        n_cols = tiles_per_sample
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 4*n_rows))
        
        # Handle single row case
        if n_rows == 1:
            axes = axes.reshape(1, -1)
        
        fig.suptitle(f'Class: {class_name} - Texture Visualization', fontsize=16, y=0.995)
        
        for row_idx, sample in enumerate(samples_to_show):
            tiles = sample['tiles']  # (N, 3, 224, 224)
            filename = sample['filename']
            num_tiles = sample['num_tiles']
            
            # Select tiles to show (evenly spaced)
            tile_indices = np.linspace(0, num_tiles-1, min(tiles_per_sample, num_tiles), dtype=int)
            
            for col_idx, tile_idx in enumerate(tile_indices):
                ax = axes[row_idx, col_idx]
                
                # Get tile and convert from tensor to numpy
                tile = tiles[tile_idx].numpy()  # (3, 224, 224)
                
                # Denormalize using ImageNet stats
                mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
                std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
                tile = tile * std + mean
                tile = np.clip(tile, 0, 1)
                
                # Convert from (C, H, W) to (H, W, C) for display
                tile = tile.transpose(1, 2, 0)
                
                # Display
                ax.imshow(tile)
                ax.axis('off')
                
                # Add title with sample info on first column
                if col_idx == 0:
                    ax.set_title(f'{filename}\n{num_tiles} tiles', 
                               fontsize=8, loc='left')
            
            # Hide unused axes
            for col_idx in range(len(tile_indices), n_cols):
                axes[row_idx, col_idx].axis('off')
        
        plt.tight_layout()
        
        # Save figure
        output_path = os.path.join(output_dir, f'{class_name}_textures.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_path}")
        plt.close()


def create_class_comparison_plot(class_data: dict, output_dir: str = "texture_visualizations"):
    """
    Create a single plot comparing one sample from each class side-by-side.
    
    Args:
        class_data: Dictionary mapping class names to sample data
        output_dir: Directory to save visualizations
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Get one sample from each class
    class_names = sorted([k for k in class_data.keys() if len(class_data[k]) > 0])
    
    if len(class_names) == 0:
        print("No data to visualize")
        return
    
    n_cols = 4  # Tiles per class
    n_rows = len(class_names)
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 4*n_rows))
    
    # Handle single class case
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    fig.suptitle('Texture Comparison Across Classes', fontsize=16, y=0.995)
    
    for row_idx, class_name in enumerate(class_names):
        # Get first sample from this class
        sample = class_data[class_name][0]
        tiles = sample['tiles']
        filename = sample['filename']
        num_tiles = sample['num_tiles']
        
        # Select tiles to show
        tile_indices = np.linspace(0, num_tiles-1, min(n_cols, num_tiles), dtype=int)
        
        for col_idx, tile_idx in enumerate(tile_indices):
            ax = axes[row_idx, col_idx]
            
            # Get tile and denormalize
            tile = tiles[tile_idx].numpy()
            mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
            std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
            tile = tile * std + mean
            tile = np.clip(tile, 0, 1)
            tile = tile.transpose(1, 2, 0)
            
            # Display
            ax.imshow(tile)
            ax.axis('off')
            
            # Add class label on first column
            if col_idx == 0:
                ax.set_ylabel(f'{class_name}\n({len(class_data[class_name])} samples)', 
                            fontsize=10, rotation=0, labelpad=80, va='center')
    
    plt.tight_layout()
    
    # Save figure
    output_path = os.path.join(output_dir, 'class_comparison.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved class comparison: {output_path}")
    plt.close()


def print_statistics(class_data: dict):
    """Print statistics about the dataset."""
    print("\n" + "="*60)
    print("DATASET STATISTICS")
    print("="*60)
    
    for class_name in sorted(class_data.keys()):
        samples = class_data[class_name]
        if len(samples) == 0:
            continue
        
        total_tiles = sum(s['num_tiles'] for s in samples)
        avg_tiles = total_tiles / len(samples) if len(samples) > 0 else 0
        
        print(f"\nClass: {class_name}")
        print(f"  Samples: {len(samples)}")
        print(f"  Total tiles: {total_tiles}")
        print(f"  Avg tiles/sample: {avg_tiles:.1f}")
        print(f"  Min tiles: {min(s['num_tiles'] for s in samples)}")
        print(f"  Max tiles: {max(s['num_tiles'] for s in samples)}")


def main():
    """Main execution function."""
    print("="*60)
    print("TEXTURE VISUALIZATION BY CLASS")
    print("="*60)
    
    # Configuration
    data_dir = "data/train_data_clean"
    labels_csv = "data/train_labels.csv"  # Use ORIGINAL labels, not train_labels_clean.csv
    output_dir = "texture_visualizations"
    
    # Check if files exist
    if not os.path.exists(data_dir):
        print(f"Error: Data directory not found: {data_dir}")
        return
    
    if not os.path.exists(labels_csv):
        print(f"Error: Labels file not found: {labels_csv}")
        return
    
    # Load data
    class_data = load_preprocessed_data(data_dir, labels_csv)
    
    # Print statistics
    print_statistics(class_data)
    
    # Create visualizations
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    # Individual class grids
    visualize_texture_grid(
        class_data, 
        output_dir=output_dir,
        samples_per_class=5,
        tiles_per_sample=4
    )
    
    # Class comparison plot
    create_class_comparison_plot(class_data, output_dir=output_dir)
    
    print("\n" + "="*60)
    print(f"All visualizations saved to: {output_dir}/")
    print("="*60)


if __name__ == "__main__":
    main()
