"""
Example script demonstrating how to create chimera samples during preprocessing.

Chimera samples are synthetic samples created by combining tiles from different classes.
The label is a fractional vector representing the proportion of tiles from each class.
"""

from my_lib.data_module import preprocess_images

# Example 1: Basic chimera creation with default settings
# Creates 10 chimera samples mixing 2 classes with default fractions
def example_basic_chimeras():
    preprocessing_params = {
        'tile_size': 224,
        'stride': 224,
        'tissue_threshold': 0.025,
        'use_roi_masks': True,
        'roi_threshold': 0.01,
    }
    
    stats = preprocess_images(
        input_dir='data/train_data',
        output_dir='data/train_data_clean',
        labels_csv='data/train_labels.csv',
        preprocessing_params=preprocessing_params,
        classification_json='data/classification_report.json',
        exclude_shreks=True,
        exclude_blobs=False,
        is_test_set=False,
        verbose=True,
        create_chimeras=True,  # Enable chimera creation
        chimera_config=None,   # Use default config
    )
    print(f"Preprocessing stats: {stats}")


# Example 2: Advanced chimera creation with custom configuration
def example_custom_chimeras():
    preprocessing_params = {
        'tile_size': 224,
        'stride': 224,
        'tissue_threshold': 0.025,
        'use_roi_masks': True,
        'roi_threshold': 0.01,
    }
    
    chimera_config = {
        'num_chimeras': 15,  # Create 15 chimera samples
        'num_classes_to_mix': 2,  # Mix 2 classes per chimera
        'fractions': [
            [0.5, 0.5],   # 50-50 split
            [0.6, 0.4],   # 60-40 split
            [0.7, 0.3],   # 70-30 split
        ],
        'min_tiles_per_class': 10,  # At least 10 tiles from each class
        'target_classes': ['Triple negative', 'HER2(+)'],  # Prefer mixing minority classes
    }
    
    stats = preprocess_images(
        input_dir='data/train_data',
        output_dir='data/train_data_clean',
        labels_csv='data/train_labels.csv',
        preprocessing_params=preprocessing_params,
        classification_json='data/classification_report.json',
        exclude_shreks=True,
        exclude_blobs=False,
        is_test_set=False,
        verbose=True,
        create_chimeras=True,
        chimera_config=chimera_config,
    )
    print(f"Preprocessing stats: {stats}")


# Example 3: Creating 3-class chimeras for more diversity
def example_three_class_chimeras():
    preprocessing_params = {
        'tile_size': 224,
        'stride': 224,
        'tissue_threshold': 0.025,
        'use_roi_masks': True,
        'roi_threshold': 0.01,
    }
    
    chimera_config = {
        'num_chimeras': 20,
        'num_classes_to_mix': 3,  # Mix 3 classes
        'fractions': [
            [0.33, 0.33, 0.34],  # Roughly equal
            [0.5, 0.3, 0.2],     # Dominant class
            [0.6, 0.25, 0.15],   # Very dominant
        ],
        'min_tiles_per_class': 8,
    }
    
    stats = preprocess_images(
        input_dir='data/train_data',
        output_dir='data/train_data_clean',
        labels_csv='data/train_labels.csv',
        preprocessing_params=preprocessing_params,
        classification_json='data/classification_report.json',
        exclude_shreks=True,
        exclude_blobs=False,
        is_test_set=False,
        verbose=True,
        create_chimeras=True,
        chimera_config=chimera_config,
    )
    print(f"Preprocessing stats: {stats}")


if __name__ == '__main__':
    # Uncomment the example you want to run
    
    # Example 1: Basic chimera creation
    # example_basic_chimeras()
    
    # Example 2: Custom chimera configuration
    # example_custom_chimeras()
    
    # Example 3: Three-class chimeras
    # example_three_class_chimeras()
    
    print("Example script - uncomment one of the examples above to run")
