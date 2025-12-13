# Chimera Sample Creation Guide

## Overview

Chimera samples are synthetic training samples created by combining tiles from different classes. They can help improve model robustness and handle class imbalance.

## What is a Chimera Sample?

A chimera sample is constructed by:
1. Selecting tiles from multiple source samples of different classes
2. Combining them into a single "bag" of tiles
3. Assigning a fractional label representing the proportion of each class

Example label: `[0.5, 0.5, 0, 0]` means:
- 50% of tiles are from class 0 (e.g., HER2+)
- 50% of tiles are from class 1 (e.g., Luminal A)
- 0% from classes 2 and 3

## Recommendations

### How Many Chimeras to Create?

Based on your dataset (69 Triple negative, 150 HER2+, 158 Luminal A, 204 Luminal B):

- **Start with 10-15 chimera samples** (conservative approach)
- This is about 10-20% of your smallest class
- Can increase to 20-30 if you see positive results
- Monitor training to ensure chimeras don't dominate

### How Many Classes to Mix?

**Recommended: 2 classes per chimera**

Pros:
- Easier to interpret model behavior
- Clear signal about class combinations
- More realistic (slides rarely have 3+ cancer types mixed)

Optional: 3 classes for additional diversity
- Use sparingly (5-10 samples)
- Helps model learn complex boundaries

Avoid: 4-class mixtures (too diluted, confusing signal)

### Which Classes to Mix?

**Strategy 1: Focus on minority classes**
```python
chimera_config = {
    'target_classes': ['Triple negative', 'HER2(+)'],
}
```
This helps balance your dataset.

**Strategy 2: Mix confusing pairs**
If you notice the model confuses certain class pairs, create chimeras of those classes to help it learn the boundary.

**Strategy 3: Random mixing**
Set `target_classes: None` for random combinations across all classes.

### Fraction Distributions

**Recommended distributions for 2-class chimeras:**
```python
fractions = [
    [0.5, 0.5],   # Equal mix - most common
    [0.6, 0.4],   # Slight dominance
    [0.7, 0.3],   # Strong dominance
]
```

**For 3-class chimeras:**
```python
fractions = [
    [0.33, 0.33, 0.34],  # Equal mix
    [0.5, 0.3, 0.2],     # One dominant class
]
```

## Usage Example

### Basic Usage
```python
from my_lib.data_module import preprocess_images

stats = preprocess_images(
    input_dir='data/train_data',
    output_dir='data/train_data_clean',
    labels_csv='data/train_labels.csv',
    preprocessing_params={
        'tile_size': 224,
        'use_roi_masks': True,
    },
    create_chimeras=True,  # Enable chimera creation
    chimera_config={
        'num_chimeras': 10,
        'num_classes_to_mix': 2,
    }
)
```

### Advanced Configuration
```python
chimera_config = {
    # Number of chimera samples to create
    'num_chimeras': 15,
    
    # How many classes to mix (2 or 3)
    'num_classes_to_mix': 2,
    
    # Fraction distributions to use
    'fractions': [
        [0.5, 0.5],
        [0.6, 0.4],
        [0.7, 0.3],
    ],
    
    # Minimum tiles to sample from each class
    'min_tiles_per_class': 10,
    
    # Preferentially mix these classes (None = random)
    'target_classes': ['Triple negative', 'HER2(+)'],
}

stats = preprocess_images(
    input_dir='data/train_data',
    output_dir='data/train_data_clean',
    labels_csv='data/train_labels.csv',
    preprocessing_params={'tile_size': 224},
    create_chimeras=True,
    chimera_config=chimera_config,
)
```

## Model Training Considerations

### Loss Function
For chimera samples, you'll need to handle fractional labels. Options:

1. **Soft Cross-Entropy Loss** (Recommended)
   - Treats fractional labels as soft targets
   - `loss = -sum(y_true * log(y_pred))`
   
2. **KL Divergence**
   - Measures divergence between label distribution and predictions

3. **Mixed Approach**
   - Use standard cross-entropy for regular samples
   - Use soft cross-entropy for chimera samples

### Example Loss Modification
```python
def compute_loss(logits, labels):
    """
    Handle both integer labels (regular) and fractional labels (chimera)
    """
    if labels.dim() == 1:
        # Regular labels - use standard cross-entropy
        return F.cross_entropy(logits, labels)
    else:
        # Fractional labels - use soft cross-entropy
        log_probs = F.log_softmax(logits, dim=1)
        return -(labels * log_probs).sum(dim=1).mean()
```

### Dataset Integration
The `TiledImageDataset` class automatically handles chimera samples:
- Regular labels: returned as integer indices
- Chimera labels: returned as float tensors with shape (num_classes,)

## Benefits of Chimera Samples

1. **Improved Robustness**: Model learns to handle mixed class signals
2. **Better Calibration**: Fractional predictions become more meaningful
3. **Data Augmentation**: Increases effective training set size
4. **Class Balance**: Can help balance minority classes
5. **Uncertainty Modeling**: Helps model learn when to be uncertain

## Monitoring

After adding chimeras, monitor:
- Training loss on regular vs chimera samples
- Validation accuracy (should use regular samples only)
- Prediction distributions on chimeras (should match label fractions)
- Whether model becomes over-confident or under-confident

## File Naming

Chimera samples are saved as:
- Files: `chimera_0000.pt`, `chimera_0001.pt`, etc.
- Labels CSV: `chimera_0000.png` (for consistency with regular naming)
- Label format: JSON array, e.g., `"[0.5, 0.5, 0.0, 0.0]"`

## Complete Example

See `example_chimera_creation.py` for complete working examples.

## Starting Recommendation

For your dataset, I recommend starting with:

```python
chimera_config = {
    'num_chimeras': 10,                           # Conservative start
    'num_classes_to_mix': 2,                      # Keep it simple
    'fractions': [[0.5, 0.5], [0.6, 0.4]],       # Balanced and slightly skewed
    'min_tiles_per_class': 10,                    # Ensure enough tiles
    'target_classes': ['Triple negative', 'HER2(+)'],  # Focus on minority classes
}
```

Then evaluate performance and adjust based on results.
