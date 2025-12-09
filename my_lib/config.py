"""
Centralized configuration for the project.
Optimized for Colab/Kaggle platforms with TPU and GPU support.
"""

# Default hyperparameters
DEFAULT_CONFIG = {
    # Data
    "data_dir": "data",
    "img_size": 352,
    "batch_size": 32,  # Auto-adjusted for TPU (multiplied by 8)
    "val_split": 0.2,
    "seed": 42,
    
    # Preprocessing
    "stain_normalization": "macenko",  # 'macenko', 'reinhard', or None
    "use_weighted_sampler": True,
    
    # Model
    "model_name": "efficientnet_b0",  # or 'resnet18'
    "num_classes": 4,
    "pretrained": True,
    "dropout": 0.2,
    
    # Training
    "epochs": 50,
    "lr": 1e-4,
    "weight_decay": 1e-4,
    "patience": 10,
    "use_focal_loss": True,
    "focal_gamma": 2.0,
    
    # Device ('auto', 'tpu', 'cuda', 'mps', or 'cpu')
    "device": "auto",
    
    # Platform optimization
    "num_workers": 4,  # Dataloader workers (auto-set for Colab/Kaggle)
    "pin_memory": True,  # For CUDA devices
    "persistent_workers": True,  # Keep workers alive between epochs
}

# Platform-specific optimizations
PLATFORM_CONFIGS = {
    "colab": {
        "num_workers": 2,  # Colab has limited CPU
        "batch_size_multiplier": 1.0,
    },
    "kaggle": {
        "num_workers": 4,  # Kaggle has more CPU
        "batch_size_multiplier": 1.2,
    },
    "tpu": {
        "num_workers": 8,  # TPU benefits from more workers
        "batch_size_multiplier": 8,  # TPU has 8 cores
    },
}

# Class names mapping
CLASS_NAMES = {
    0: "HER2+",
    1: "Luminal A",
    2: "Luminal B",
    3: "Triple Negative"
}

# Data normalization statistics (ImageNet)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
