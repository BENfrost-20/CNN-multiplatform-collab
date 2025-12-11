# my_lib - Histopathology Image Classification Library

A comprehensive PyTorch library for training deep learning models on histopathology images, specifically designed for breast cancer subtype classification (HER2+, Luminal A, Luminal B, Triple negative).

## 📁 Module Overview

| Module | Purpose |
|--------|---------|
| [`model.py`](#modelpy) | CNN architectures (ResNet18, EfficientNet) with checkpoint save/load |
| [`training_engine.py`](#training_enginepy) | Complete training pipeline with two-phase training, early stopping, EMA |
| [`data_module.py`](#data_modulepy) | Dataset, DataLoader, transforms, stain normalization |
| [`preprocessing.py`](#preprocessingpy) | Offline preprocessing utilities (Macenko, border cropping) |
| [`evaluation_viz.py`](#evaluation_vizpy) | Visualization tools: CAM heatmaps, duplicate detection, overlays |
| [`utils.py`](#utilspy) | Seed setting, TensorBoard logging, HSV color tuning |
| [`xgboost_utils.py`](#xgboost_utilspy) | Hybrid CNN + XGBoost training |

---

## 🚀 Quick Start

### Basic Training
```python
from my_lib import run_experiment

# Run a complete training experiment
model, history, dataset_info = run_experiment(
    hyperparams_dict={
        "experiment_name": "efficientnet_baseline",
        "data_dir": "data",
        "img_size": 352,
        "batch_size": 24,
        "epochs": 60,
        "lr": 3e-4,
        "patience": 10,
    },
    model_params_dict={
        "model_name": "efficientnet",  # or "resnet18"
        "model_variant": "efficientnet-b0",
        "pretrained": True,
        "dropout": 0.2,
    }
)
```

### Inference
```python
from my_lib import run_inference

predictions = run_inference(
    model_path="models/my_model_checkpoint.pt",
    test_dir="data/test_data",
    img_size=352,
    batch_size=32,
)
```

---

## 📦 Modules in Detail

### `model.py`

Provides CNN model architectures with a common interface for training and checkpointing.

#### Classes

**`AbstractCNN(nn.Module, ABC)`**
- Base class for all models
- Provides: `save_checkpoint()`, `load_from_checkpoint()`, `export_logits()`
- Expects: `forward()` implementation returning raw logits (no softmax)

**`ResNet18(AbstractCNN)`**
```python
config = {
    "num_classes": 4,           # Number of output classes
    "pretrained": True,          # Use ImageNet pretrained weights
    "freeze_backbone": False,    # Freeze backbone layers
    "dropout": 0.0,              # Dropout before final FC
}
model = ResNet18(config)
```

**`EfficientNetBN(AbstractCNN)`**
```python
config = {
    "num_classes": 4,
    "model_variant": "efficientnet-b0",  # Options: b0 to b7
    "pretrained": True,
    "freeze_backbone": False,
    "dropout": 0.2,
    "spatial_dims": 2,           # 2D images
}
model = EfficientNetBN(config)  # Requires MONAI installation
```

#### Checkpoint API
```python
# Save with training metadata
model.save_checkpoint("models/model.pt", extra_stats={
    "history": history,
    "best_val_f1": 0.85,
    "idx_to_label": {0: "HER2(+)", 1: "Luminal A", ...}
})

# Load checkpoint
model, stats = ResNet18.load_from_checkpoint("models/model.pt")
```

---

### `training_engine.py`

Complete training pipeline with modern techniques.

#### Main Functions

**`run_experiment(hyperparams_dict, model_params_dict)`**

Runs a complete training experiment with two-phase fine-tuning.

```python
hyperparams_dict = {
    # === Experiment ===
    "experiment_name": "my_experiment",
    "seed": 42,
    "verbose": 1,                    # Print every N epochs
    
    # === Data ===
    "data_dir": "data",
    "classification_json": "manual_fix_classification_report.json",
    "img_size": 352,
    "batch_size": 24,
    "val_split": 0.2,
    
    # === Preprocessing ===
    "stain_normalization": None,     # "macenko", "reinhard", or None
    "local": True,                   # On-the-fly preprocessing (slower, less disk)
    "persist_preprocessed": False,   # Save preprocessed data to disk
    
    # === Training ===
    "epochs": 60,
    "warmup_epochs": 5,
    "head_epochs": 5,                # Phase 1: head-only training epochs
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "patience": 10,                  # Early stopping patience
    "evaluation_metric": "val_f1",
    
    # === Regularization ===
    "l1_lambda": 0.0,
    "l2_lambda": 0.0,
    "label_smoothing": 0.05,
    "grad_clip": 1.0,
    
    # === Augmentation ===
    "caccola_prob": 0.2,             # Shrek overlay probability
    "mixup_alpha": 0.2,              # MixUp augmentation
    "cutmix_alpha": 0.0,             # CutMix augmentation
    
    # === Advanced ===
    "use_ema": True,                 # Exponential moving average
    "ema_decay": 0.999,
    "use_weighted_sampler": False,   # Class-balanced sampling
    "grad_accumulation_steps": 1,
    
    # === Scheduler ===
    "scheduler": "cosine",           # "cosine" or "cosine_restart"
    "scheduler_t0": 10,              # For cosine_restart
    "scheduler_t_mult": 2,
    "scheduler_eta_min": 1e-6,
}
```

**`train_two_phase(hyperparams_dict, model_params_dict)`**

Two-phase fine-tuning strategy:
1. **Phase 1**: Freeze backbone, train only classifier head
2. **Phase 2**: Unfreeze all layers, full fine-tuning with lower LR

**`run_inference(model_path, test_dir, img_size, batch_size, ...)`**

Run inference on test data and generate predictions or submission files.

#### Training Functions

**`train_one_epoch()`** - Single training epoch with:
- MixUp / CutMix augmentation
- L1/L2 regularization
- Gradient clipping
- EMA updates
- Mixed precision (AMP)
- Gradient accumulation

**`validate_one_epoch()`** - Validation with mixed precision

**`fit()`** - Full training loop with:
- Early stopping
- Best model checkpointing
- TensorBoard logging
- LR scheduling (warmup + cosine annealing)

---

### `data_module.py`

Data loading, preprocessing, and augmentation pipeline.

#### Key Classes

**`FilteredImageDataset(Dataset)`**
```python
dataset = FilteredImageDataset(
    data_dir="data/train_data",
    labels_csv="data/train_labels.csv",
    classification_json="classification_report.json",
    transform=train_transform,
    exclude_shreks=True,              # Filter out problematic images
    exclude_caccolas=False,
    caccola_overlay=overlay_instance, # Augmentation
    skip_crop_borders=False,          # False = crop tissue region
)
```

Features:
- Automatic tissue region cropping (removes scanner padding)
- Shrek/blob image filtering via JSON classification
- Stratified splitting via `targets` property

**`CaccolaOverlay`** - Data augmentation with Shrek cutout overlay
```python
overlay = CaccolaOverlay(
    caccola_path="caccola.png",       # RGBA PNG with transparency
    scale_range=(0.1, 0.3),           # Random scale factor
    p=0.5,                            # Application probability
)
augmented_img = overlay.apply(image_numpy)
```

#### Stain Normalization

**`MacenkoNormalizer`** - Macenko stain normalization for H&E images
```python
normalizer = MacenkoNormalizer()
normalized = normalizer.normalize(rgb_image)  # uint8 HxWx3
```

**`ReinhardNormalizer`** - Reinhard color normalization
```python
normalizer = ReinhardNormalizer(
    target_means=[70.0, 0.0, 0.0],    # LAB means
    target_stds=[10.0, 10.0, 10.0],
)
```

**`StainNormalizationTransform`** - Albumentations-compatible transform
```python
transform = StainNormalizationTransform(method='macenko', p=1.0)
```

#### Transform Pipelines

**`get_train_transforms(img_size, mean, std, stain_normalization, local)`**

Training augmentations:
- RandomResizedCrop (80-100% crop)
- HorizontalFlip, VerticalFlip
- ShiftScaleRotate
- RandomBrightnessContrast
- HueSaturationValue
- GaussianBlur, CoarseDropout, GaussNoise
- Normalize (ImageNet or custom stats)
- ToTensorV2

**`get_val_transforms(img_size, mean, std, stain_normalization, local)`**

Validation transforms (no augmentation):
- Resize to target size
- Optional stain normalization
- Normalize
- ToTensorV2

#### DataLoader Factory

**`prepare_dataloaders()`**
```python
train_loader, val_loader, dataset_info = prepare_dataloaders(
    data_dir="data",
    classification_json="classification_report.json",
    img_size=352,
    batch_size=24,
    val_split=0.2,
    exclude_shreks=True,
    seed=42,
    caccola_prob=0.2,
    stain_normalization="macenko",
    local=True,                       # On-the-fly preprocessing
    use_weighted_sampler=False,       # Class-balanced sampling
)
# dataset_info contains: num_classes, label_to_idx, idx_to_label, mean, std
```

#### Utility Functions

- `make_split(train_ds, val_pct)` - Stratified train/val split
- `make_loader(ds, batch_size, shuffle, drop_last)` - Optimized DataLoader creation
- `split_export_and_grid_labeled()` - Classify images into clean/shrek/blob categories

---

### `preprocessing.py`

Offline preprocessing to speed up training.

**`preprocess_stain_normalization()`**
```python
preprocess_stain_normalization(
    data_dir="data/train_data",
    output_dir="data_preprocessed/normalized",
    method="macenko",                 # or "reinhard"
    crop_tissue=True,                 # Also crop tissue regions
)
```

**`preprocess_crop_borders()`**
```python
preprocess_crop_borders(
    data_dir="data/train_data",
    output_dir="data_cropped",
    inplace=False,                    # Overwrite original files
)
```

**`crop_tissue_region(img, min_aspect_ratio=0.3)`**

Robust tissue region detection using:
1. HSV color analysis (saturation/value channels)
2. Otsu thresholding for foreground detection
3. Morphological cleanup
4. Largest connected component extraction
5. Bounding box cropping

Handles: black borders, white/grey padding, scanner artifacts

---

### `evaluation_viz.py`

Visualization and data quality tools.

**`visualize_decision_heatmap()`**
```python
visualize_decision_heatmap(
    model=trained_model,
    images_tensor=batch_tensor,       # (B, C, H, W) normalized
    original_images=original_batch,   # (B, H, W, 3) RGB uint8
    idx_to_label={0: 'HER2(+)', ...},
    target_class=None,                # None = use predicted class
    device='cuda',
    num_images=5,
)
```
Creates Class Activation Map (CAM) overlays showing which regions the model focuses on.

**`find_mirrored_images()`**

Detect geometric duplicates (flips, rotations) using fingerprinting:
- Generates 8 D4 group transformations per image
- Stores matches in JSON format
- Useful for dataset cleaning

**`copy_mirrored_pairs_to_folder()`** - Organize detected duplicates for manual review

**`overlap_images_with_mask()`** - Blend images with their masks for visualization

**`display_random_images()`** - Quick dataset exploration

---

### `utils.py`

General utilities.

**`set_global_seed(seed)`**

Sets seeds for full reproducibility:
- Python random
- NumPy
- PyTorch CPU/CUDA
- PYTHONHASHSEED
- cuDNN deterministic mode

```python
set_global_seed(42)
```

**`log_metrics_to_tensorboard()`** - Log training metrics and gradients

**`tuner(image_path)`** - Interactive HSV trackbar tuner (OpenCV window)

**`extract_custom_caccola(input_path, output_path)`** - Extract Shrek cutout as transparent PNG

**`encode(secret_value, pin)`** - Encrypt secrets with Fernet

---

### `xgboost_utils.py`

Hybrid CNN + XGBoost training.

**`train_xgboost_head(model, train_loader, val_loader, dataset_info, device, hyperparams_dict, history)`**

Trains XGBoost classifier on CNN feature embeddings:
1. Removes final FC layer from trained CNN
2. Extracts feature embeddings for all samples
3. Trains XGBoost on embeddings
4. Compares with pure CNN performance

Enable with:
```python
hyperparams_dict["use_xgboost_head"] = True
```

---

## 📂 Expected Data Structure

```
data/
├── train_data/
│   ├── img_001.png
│   ├── img_002.png
│   └── ...
├── test_data/
│   └── ...
├── train_labels.csv          # Columns: sample_index, label
└── classification_report.json # Optional: shrek/blob classification

data_preprocessed/             # If using offline preprocessing
├── data_clean/
├── data_masked/
└── ...

models/                        # Saved checkpoints
├── experiment_best.pt
└── experiment_checkpoint.pt
```

### `train_labels.csv` Format
```csv
sample_index,label
img_001.png,HER2(+)
img_002.png,Luminal A
...
```

### `classification_report.json` Format
```json
{
    "clean_imgs": ["img_001.png", "img_003.png", ...],
    "shreks": ["img_005.png", ...],
    "blobs": ["img_010.png", ...]
}
```

---

## 🔧 Configuration Reference

### Hyperparameter Defaults

| Parameter | Default | Description |
|-----------|---------|-------------|
| `experiment_name` | "resnet18_baseline" | Experiment identifier |
| `img_size` | 352 | Input image size |
| `batch_size` | 24 | Training batch size |
| `val_split` | 0.2 | Validation set fraction |
| `epochs` | 60 | Maximum training epochs |
| `warmup_epochs` | 5 | LR warmup epochs |
| `head_epochs` | 5 | Phase 1 (head-only) epochs |
| `lr` | 3e-4 | Learning rate |
| `weight_decay` | 1e-4 | AdamW weight decay |
| `patience` | 10 | Early stopping patience |
| `label_smoothing` | 0.05 | Label smoothing factor |
| `mixup_alpha` | 0.2 | MixUp alpha (0 = disabled) |
| `cutmix_alpha` | 0.0 | CutMix alpha |
| `grad_clip` | 1.0 | Gradient clipping norm |
| `use_ema` | True | Exponential moving average |
| `ema_decay` | 0.999 | EMA decay rate |
| `caccola_prob` | 0.2 | Caccola augmentation prob |

### Model Defaults

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model_name` | "resnet18" | Architecture: "resnet18" or "efficientnet" |
| `num_classes` | 4 | Output classes |
| `pretrained` | True | Use ImageNet weights |
| `freeze_backbone` | False | Freeze feature extractor |
| `dropout` | 0.0 | FC layer dropout |
| `model_variant` | "efficientnet-b0" | EfficientNet variant (b0-b7) |

---

## 📋 Dependencies

```
torch >= 2.0
torchvision
monai              # For EfficientNetBN
albumentations
opencv-python
scikit-learn
pandas
numpy
matplotlib
tqdm
xgboost            # Optional: for hybrid training
tensorboard        # Optional: for logging
cryptography       # Optional: for encode utility
```

---

## 🎯 Class Labels

| Index | Label | Description |
|-------|-------|-------------|
| 0 | HER2(+) | HER2 positive breast cancer |
| 1 | Luminal A | Luminal A subtype |
| 2 | Luminal B | Luminal B subtype |
| 3 | Triple negative | Triple negative breast cancer |

---

## 💡 Tips for AI Assistants

1. **Training**: Use `run_experiment()` as the main entry point
2. **Model selection**: Choose `"resnet18"` (faster) or `"efficientnet"` (better accuracy)
3. **Preprocessing**: Enable `stain_normalization="macenko"` for H&E images
4. **Data cleaning**: Use `split_export_and_grid_labeled()` to identify problematic images
5. **Debugging**: Use `visualize_decision_heatmap()` to understand model decisions
6. **Checkpoints**: Models save with full config for reproducibility via `load_from_checkpoint()`
7. **Two-phase training**: Default pipeline freezes backbone first, then fine-tunes all layers
