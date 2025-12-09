# AN2DL Challenge 2 - Project Overview

## Project Goal
Multi-class image classification of breast cancer histopathology images into 4 classes:
- HER2(+)
- Luminal A
- Luminal B
- Triple negative

This is a Kaggle competition for the Artificial Neural Networks and Deep Learning course (AN2DL 2025/26).

---

## Repository Structure

### Core Files
- **`the_one_notebook.ipynb`**: Main notebook for training and inference. Contains:
  - Environment setup (git cloning, package installation, dataset download)
  - Hyperparameter configuration
  - Training execution
  - Evaluation (confusion matrix, CAM visualization)
  - Kaggle submission generation

- **`pyproject.toml`**: Project dependencies and configuration (managed with `uv`)

### Data Directory (`data/`)
- `train_data/`: Training images organized by class
- `test_data/`: Test images for Kaggle submission
- `train_labels.csv`: Ground truth labels for training
- `overlapped_data/`: Images with problematic overlaps/artifacts
- `outliers/`: Detected outlier images
- `stats_320.json`: Dataset statistics (mean, std for normalization)

### Library (`my_lib/`)
Modular Python package containing all core functionality:

**`data_module.py`**
- Dataset class with stain normalization support (Macenko, Reinhard)
- Data loading and preprocessing pipeline
- Train/validation split logic
- Handles both local (on-the-fly) and preprocessed data

**`model.py`**
- Model constructors: ResNet18, EfficientNet (b0-b7 variants)
- Supports frozen backbone for transfer learning
- Configurable dropout and architecture variants

**`training_engine.py`**
- Complete training loop with validation
- Loss functions: Cross Entropy and Focal Loss
- Class weighting for imbalance handling
- EMA (Exponential Moving Average) for model weights
- Learning rate schedulers (Cosine, CosineWarmRestart)
- Gradient accumulation and clipping
- Self-cleaning logic for noisy labels
- Inference pipeline for test set predictions

**`preprocessing.py`**
- Stain normalization algorithms (Macenko, Reinhard)
- Smart black border cropping
- Image quality utilities
- Artifact detection and handling

**`evaluation_viz.py`**
- Confusion matrix generation
- Class Activation Maps (CAM) visualization
- Performance metrics computation

**`utils.py`**
- TensorBoard logging
- Metric tracking utilities
- Helper functions

**`config.py`**
- Global configuration constants
- Default hyperparameters

### Other Directories
- **`models/`**: Saved model checkpoints (.pt, .pth files)
- **`submissions/`**: Generated Kaggle submission CSV files
- **`logits_folder/`**: Saved model predictions for self-cleaning
- **`runs/`**: TensorBoard logs

### Auxiliary Files
- **`experiment_log.csv`**: Training history and metrics
- **`log_choices.md`**: Design decisions and documentation (this file)
- **`data_exploration.ipynb`**: Data analysis and EDA
- **`data_utils_test.ipynb`**: Testing data utilities

---

## Workflow

### 1. Setup Phase
```
User configures settings → Notebook clones repo → Downloads dataset → Installs dependencies
```

### 2. Training Phase
```
Configure hyperparameters → Load data with preprocessing → Build model → Train with validation → Save best checkpoint
```

### 3. Evaluation Phase
```
Load best model → Generate confusion matrix → Visualize CAM → Analyze per-class performance
```

### 4. Submission Phase
```
Run inference on test set → Generate submission CSV → Submit to Kaggle
```

---

## Key Features

### Stain Normalization
- **Macenko**: Color deconvolution method for H&E stains
- **Reinhard**: Statistical color normalization
- Reduces color variation between images from different scanners/batches

### Class Imbalance Handling
- Inverse-frequency class weighting
- Focal Loss for focusing on hard examples
- Optional weighted sampling

### Regularization Techniques
- Dropout in classifier head
- Label smoothing
- L1/L2 weight regularization
- Gradient clipping
- EMA for stable predictions

### Data Quality
- Artifact detection and removal (black padding, gradients, "caccole")
- Outlier identification
- Self-cleaning with ensemble predictions

### Model Architectures
- **ResNet18**: Lightweight baseline (11M params)
- **EfficientNet-B0 to B7**: Efficient architectures with compound scaling
  - B0: 5.3M params (fastest)
  - B2: 9.2M params (balance)
  - B7: 66M params (most accurate)

---

## User Configuration

Each user has personalized settings for:
- Git credentials (token, email, username)
- Kaggle API credentials
- Working branch
- Local vs cloud execution mode

This enables collaborative development with personal branches and credentials.

---

# Seed logic

We need to choice what to do with the seed of random number generators

- Unitialized seed

- Hybrid approach: Fixed seed for the inital search and variable seed when fine tuning


# Train / Test / Val split
I think it's best to not create a test set. Use all data on train and val without wasting data on test

# Static augmentation vs Dynamic augmentation
For now we ve implemented only static augmentation. We just augment data when we create the dataset and not each time we fetch a batch




# Data preprocessing


There are a series of problems in the imgs of the dataset:
- There are "filtered shreks" -> best solution is to remove them
- There are "caccole" -> Possible solution:
    Randomly add other caccole
    Try and obfuscate where they are
- There are some imgs with added black padding
- There are some imgs with a black gradient on the border
- There are some imgs with "white substance" on them
- There are some imgs that have copy of them self in the same img
- Imgs have colored filaments or spots on them


Artifact,Risk Level,Recommended Action
Filtered Shreks,High (OOD),Delete. Do not attempt to use.
Caccole / Spots,Critical (Bias),Augment. Do not obfuscate. Synthetically add similar noise to all classes to force the model to ignore it.
Black Padding,Medium (Resolution),Crop. Write a script to crop to the non-black content before training.
Self-Copies,High (Confusion),Crop/Delete. The model cannot handle multi-scale duplicates effectively.
Gradients,Medium (Bias),Augment. Use heavy brightness/contrast and histogram equalization augmentations.
Overlapped images with masks. Masks have same size as images but they also contain caccole.

# TODO:

## (Probably) Manual fixes
- [ ] Find the mirrored imgs and but them in a list

# Automated fixes:
- [x] Black padding / gradients -> FIXED with smart_crop_black_borders
- [x] Extract green blob from an img
- [ ] Automaticly add green blobs
- [ ] Find the shrek and scrape them from the dataset


CHOICE: 




# Things to try

## Class activation maps
They seems really usefull we should implement it

---

# Loss Function Implementation

## Overview
The training pipeline supports two loss functions:
1. **Cross Entropy Loss** (default)
2. **Focal Loss** (for handling class imbalance)

Both support optional class weighting based on inverse-frequency.

## Components

### 1. FocalLoss Class

**Purpose**: Address class imbalance by focusing on hard-to-classify examples and down-weighting easy examples.

**Formula**: `FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)`

**Key Parameters**:
- `alpha`: Optional per-class weights (tensor of shape [num_classes])
- `gamma`: Focusing parameter (default: 2.0). Higher values increase focus on hard examples
- `reduction`: How to aggregate losses ("mean", "sum", or "none")

**Why Each Component**:
- **Validation checks**: Ensures input shapes are correct (logits: [N, C], targets: [N])
- **Log-softmax computation**: Numerically stable way to compute probabilities
- **Focal modulation `(1 - p_t)^gamma`**: 
  - For easy examples (p_t ≈ 1): factor ≈ 0 → loss ≈ 0
  - For hard examples (p_t ≈ 0): factor ≈ 1 → full loss contribution
- **Alpha weighting**: Optional per-class importance weights for additional imbalance handling

**Use Case**: When dataset has severe class imbalance and you want the model to focus more on minority/difficult classes.

---

### 2. make_class_weights_from_counts Function

**Purpose**: Compute inverse-frequency weights to balance class representation in the loss.

**Formula**: `weight[i] = n_total / (n_classes * count[i])`

**Normalization**: Weights are normalized so their mean = 1.0

**Why**:
- Rare classes get higher weights → model pays more attention to them
- Common classes get lower weights → prevents dominance in the loss
- Normalization ensures stability and compatibility with both loss functions

**Example**:
```
Classes:    [A,    B,    C,    D   ]
Counts:     [1000, 500,  300,  200 ]
Weights:    [0.67, 1.33, 2.22, 3.33]
```
Class D (rarest) has 5x more weight than Class A (most common).

---

### 3. build_criterion Function

**Purpose**: Factory function to instantiate the appropriate loss function with correct configuration.

**Key Logic**:
```python
if loss_type == "focal":
    # Use alpha parameter for FocalLoss
    alpha = make_class_weights_from_counts(class_counts) if use_class_weights else None
    return FocalLoss(alpha=alpha, gamma=focal_gamma)
else:
    # Use weight parameter for CrossEntropyLoss
    weight = make_class_weights_from_counts(class_counts) if use_class_weights else None
    return nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)
```

**Why Separate Variables**:
- FocalLoss uses `alpha` parameter
- CrossEntropyLoss uses `weight` parameter
- Keeps code explicit and avoids confusion

**Hyperparameters**:
- `loss_type`: "cross_entropy" or "focal"
- `use_class_weights`: Enable/disable class weighting
- `focal_gamma`: Focusing strength (only for focal loss)
- `label_smoothing`: Regularization (only for cross entropy)

---

## Decision Guide

**Use Cross Entropy Loss when**:
- Classes are relatively balanced
- You want a standard, interpretable baseline
- Label smoothing regularization is desired

**Use Focal Loss when**:
- Severe class imbalance exists (e.g., 1:10 ratio or worse)
- Many examples are easy to classify (high accuracy but poor minority class performance)
- Standard cross entropy with class weights is insufficient

**Use Class Weights when**:
- Any class imbalance exists
- You want to ensure all classes contribute equally to learning
- Compatible with both loss functions

---

## Configuration Example

```python
hyperparams = {
    "loss_type": "focal",           # or "cross_entropy"
    "use_class_weights": True,      # Enable inverse-frequency weighting
    "focal_gamma": 2.0,             # Standard focusing parameter
    "label_smoothing": 0.1,         # Only used with cross_entropy
}
```