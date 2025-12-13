# Chimera Sample Feature - Implementation Summary

## What Was Added

I've implemented a chimera sample creation feature for your preprocessing pipeline. Chimera samples are synthetic training samples created by combining tiles from different classes, with fractional labels indicating the proportion of each class.

## Files Created/Modified

### Modified Files:
1. **`my_lib/data_module.py`**
   - Added `create_chimeras` and `chimera_config` parameters to `preprocess_images()`
   - Added `_create_chimera_samples()` helper function
   - Updated `TiledImageDataset` to handle fractional labels

### New Files:
1. **`CHIMERA_GUIDE.md`** - Comprehensive guide with recommendations
2. **`example_chimera_creation.py`** - Usage examples
3. **`chimera_loss_functions.py`** - Loss function implementations
4. **`test_chimera_feature.py`** - Test and verification script

## My Recommendations

Based on your dataset:
- **Classes:** 4 classes (HER2+: 150, Luminal A: 158, Luminal B: 204, Triple negative: 69)
- **Imbalance:** Triple negative is underrepresented

### Recommended Configuration:

```python
chimera_config = {
    'num_chimeras': 10,                           # Start conservative
    'num_classes_to_mix': 2,                      # Keep it simple
    'fractions': [[0.5, 0.5], [0.6, 0.4]],       # Balanced and slightly skewed
    'min_tiles_per_class': 10,                    # Ensure enough tiles per class
    'target_classes': ['Triple negative', 'HER2(+)'],  # Focus on minority classes
}
```

### Why These Settings?

1. **10 chimeras:** 
   - About 15% of your smallest class (Triple negative: 69)
   - Conservative to avoid overwhelming real samples
   - Can increase to 15-20 if results are positive

2. **2 classes per chimera:**
   - Easier to interpret
   - More realistic (slides rarely have 3+ mixed cancer types)
   - Clear signal for model learning

3. **[0.5, 0.5] and [0.6, 0.4] fractions:**
   - Balanced mixtures and slight dominance
   - Helps model learn gradual boundaries
   - Can add [0.7, 0.3] for more variety

4. **Focus on minority classes:**
   - Helps address class imbalance
   - Triple negative + HER2(+) are your smallest classes
   - Model gets more exposure to underrepresented patterns

## Quick Start

### Option 1: Basic Usage (Default Settings)

```python
from my_lib.data_module import preprocess_images

stats = preprocess_images(
    input_dir='data/train_data',
    output_dir='data/train_data_clean',
    labels_csv='data/train_labels.csv',
    preprocessing_params={'tile_size': 224, 'use_roi_masks': True},
    create_chimeras=True,  # Enable chimeras
)
```

### Option 2: Custom Configuration (Recommended)

```python
chimera_config = {
    'num_chimeras': 10,
    'num_classes_to_mix': 2,
    'fractions': [[0.5, 0.5], [0.6, 0.4]],
    'target_classes': ['Triple negative', 'HER2(+)'],
}

stats = preprocess_images(
    input_dir='data/train_data',
    output_dir='data/train_data_clean',
    labels_csv='data/train_labels.csv',
    preprocessing_params={'tile_size': 224, 'use_roi_masks': True},
    create_chimeras=True,
    chimera_config=chimera_config,
)
```

## Training Integration

You'll need to update your loss function to handle fractional labels:

```python
from chimera_loss_functions import ChimeraCrossEntropyLoss

# Replace your current loss function
criterion = ChimeraCrossEntropyLoss()

# No other changes needed - it automatically detects label type
# Regular samples: uses standard cross-entropy
# Chimera samples: uses soft cross-entropy
```

## How It Works

1. **During Preprocessing:**
   - Creates chimera samples after processing regular images
   - Randomly selects tiles from different classes
   - Combines them according to specified fractions
   - Saves as `.pt` files: `chimera_0000.pt`, `chimera_0001.pt`, etc.

2. **Label Format:**
   - Regular: `"Luminal A"` → converted to integer index
   - Chimera: `"[0.5, 0.5, 0.0, 0.0]"` → parsed as float vector

3. **During Training:**
   - TiledImageDataset automatically handles both types
   - Regular sample → returns `(tiles, label_idx)` where label_idx is int
   - Chimera sample → returns `(tiles, label_vector)` where label_vector is tensor

4. **Loss Calculation:**
   - Check label dimensionality
   - 1D (regular) → standard cross-entropy
   - 2D (chimera) → soft cross-entropy

## Next Steps

1. **Test the feature:**
   ```bash
   python test_chimera_feature.py
   ```

2. **Try basic preprocessing:**
   ```bash
   # Edit example_chimera_creation.py and uncomment example_custom_chimeras()
   python example_chimera_creation.py
   ```

3. **Update your training script:**
   - Import `ChimeraCrossEntropyLoss` from `chimera_loss_functions.py`
   - Replace your loss function
   - Train and monitor results

4. **Monitor performance:**
   - Compare validation accuracy with/without chimeras
   - Check if minority class performance improves
   - Verify model calibration (predicted probabilities match true fractions)

## Configuration Parameters

### `chimera_config` Options:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `num_chimeras` | int | 10 | Number of chimera samples to create |
| `num_classes_to_mix` | int | 2 | Classes per chimera (2 or 3) |
| `fractions` | list | [[0.5, 0.5]] | Fraction distributions |
| `min_tiles_per_class` | int | 10 | Min tiles from each class |
| `target_classes` | list/None | None | Preferential classes to mix |

## Benefits

✓ **Robustness:** Model learns to handle mixed signals  
✓ **Calibration:** Better probability estimates  
✓ **Balance:** Helps with class imbalance  
✓ **Augmentation:** Increases effective dataset size  
✓ **Uncertainty:** Model learns when to be uncertain  

## Potential Concerns

⚠️ **Over-reliance:** Too many chimeras might confuse the model  
⚠️ **Validation:** Use only real samples for validation  
⚠️ **Realism:** Chimeras may not reflect real-world patterns  

**Solution:** Start small (10 samples), monitor carefully, adjust based on results

## Example Output

After preprocessing with chimeras:

```
=== Creating Chimera Samples ===
Creating 10 chimera samples
Mixing 2 classes per chimera
Available classes: ['HER2(+)', 'Luminal A', 'Luminal B', 'Triple negative']
Fraction distributions: [[0.5, 0.5], [0.6, 0.4]]

Chimera 0: classes=['Triple negative', 'HER2(+)'], fractions=[0.5, 0.5], total_tiles=45
  Triple negative: sampled 23 tiles (fraction=0.51)
  HER2(+): sampled 22 tiles (fraction=0.49)
  Saved chimera_0000.pt with 45 tiles
  Label vector: [0.5, 0.0, 0.0, 0.5]

...

Created 10 chimera samples
Added 10 chimera samples to labels
```

## Questions?

- **Not sure about the number?** Start with 10, it's safe
- **2 or 3 classes?** Use 2 for simplicity
- **Which classes?** Focus on minority classes initially
- **What fractions?** [0.5, 0.5] is a good starting point

See `CHIMERA_GUIDE.md` for detailed explanations and `example_chimera_creation.py` for code examples.
