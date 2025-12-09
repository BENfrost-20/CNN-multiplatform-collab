# CAM Visualization for ResNet50-ABMIL

## Overview

This implementation provides **Class Activation Mapping (CAM)** visualization specifically designed for your **Attention-Based Multiple Instance Learning (ABMIL)** architecture.

## Architecture Compatibility

✅ **Fully compatible** with ResNet50-ABMIL architecture:
- Hooks into ResNet50's last convolutional layer (`layer4[-1].conv3`)
- Generates Grad-CAM heatmaps for individual tiles
- Combines tile importance using learned attention weights
- Works with variable number of tiles per WSI

## What It Shows

The CAM visualization reveals:

1. **Which tiles** the model focuses on (via attention weights)
2. **Which regions within each tile** are important (via Grad-CAM heatmaps)
3. **Why** the model made a specific prediction

## Usage

### Option 1: Single Sample Analysis (Deep Dive)

```python
from my_lib.cam_visualization import analyze_sample_with_cam

pred_class, attention_weights = analyze_sample_with_cam(
    model=model,
    tiles=tiles,  # (N_tiles, 3, 224, 224)
    true_class=true_class,
    idx_to_label=idx_to_label,
    sample_name="sample_001",
    save_dir="cam_visualizations",
    n_tiles_to_show=16,  # Show top 16 tiles
    use_cam=True  # Full Grad-CAM
)
```

**Output:**
- Visualization showing top N tiles ranked by attention
- Grad-CAM heatmap overlay on each tile
- Attention weight displayed for each tile
- Prediction vs ground truth comparison

---

### Option 2: Batch Analysis

```python
from my_lib.cam_visualization import batch_cam_analysis

results = batch_cam_analysis(
    model=model,
    dataloader=val_loader,
    idx_to_label=idx_to_label,
    save_dir="cam_visualizations/validation",
    max_samples=20,
    n_tiles_to_show=16,
    use_cam=True,
    analyze_errors_only=False  # Analyze all samples
)
```

**Output:**
- Multiple visualizations saved to `save_dir/`
- Summary statistics (accuracy, correct/incorrect)
- List of analyzed samples with predictions

---

### Option 3: Error Analysis (Most Useful for Debugging)

```python
error_results = batch_cam_analysis(
    model=model,
    dataloader=val_loader,
    idx_to_label=idx_to_label,
    save_dir="cam_visualizations/errors",
    max_samples=50,
    n_tiles_to_show=16,
    use_cam=False,  # Faster attention-only mode
    analyze_errors_only=True  # Only misclassified samples
)
```

**Output:**
- Visualizations only for **misclassified samples**
- Helps identify systematic errors
- Faster execution (skips correct predictions)

---

## Visualization Modes

### 1. **Grad-CAM Mode** (`use_cam=True`)

- **What it does:** Generates full Grad-CAM heatmaps showing important regions
- **Speed:** Slower (requires backward passes for each tile)
- **Use when:** You need detailed understanding of tile-level features
- **Best for:** Deep analysis, publication figures, debugging specific errors

**Visualization shows:**
- Heatmap overlay on each tile (red = high activation, blue = low)
- Attention weight for each tile
- Clear indication of what regions drive the prediction

---

### 2. **Attention-Only Mode** (`use_cam=False`)

- **What it does:** Shows tiles ranked by attention weights (no heatmaps)
- **Speed:** Fast (no backward passes needed)
- **Use when:** You want quick insights into tile selection
- **Best for:** Quick validation checks, batch analysis, exploring many samples

**Visualization shows:**
- Top N tiles ranked by attention
- Colored borders indicating attention strength
- Faster iteration for hypothesis testing

---

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `use_cam` | `True` | Full Grad-CAM (True) vs attention-only (False) |
| `n_tiles_to_show` | `16` | Number of top-attention tiles to display |
| `analyze_errors_only` | `False` | Only process misclassified samples |
| `max_samples` | `20` | Maximum samples to analyze in batch mode |
| `save_dir` | `None` | Directory to save visualizations |

---

## Interpretation Guide

### Reading the Visualizations

1. **Tile Ranking:** Tiles are sorted by attention weight (highest first)
2. **Heatmap Colors:**
   - 🔴 Red: High activation (important for prediction)
   - 🟡 Yellow: Medium activation
   - 🔵 Blue: Low activation (less relevant)
3. **Attention Weights:** Higher = more important for final prediction
4. **Checkmark/Cross:** ✓ = correct prediction, ✗ = misclassification

### What to Look For

**Correct Predictions:**
- High attention on tiles with relevant pathology
- Heatmaps highlight discriminative features
- Attention distribution matches domain knowledge

**Incorrect Predictions:**
- Attention on irrelevant/background tiles
- Missing important pathological regions
- Confusing similar-looking tissue types

---

## Technical Details

### How It Works for ABMIL

1. **Feature Extraction:**
   - Each tile passes through frozen ResNet50
   - Extracts 2048-dim feature vector per tile

2. **Grad-CAM Generation:**
   - Hooks into `layer4[-1].conv3` (last conv layer)
   - Computes gradients w.r.t. target class
   - Generates spatial heatmap (7×7) per tile
   - Upsamples to tile size (224×224)

3. **Attention Integration:**
   - Attention mechanism assigns importance to each tile
   - Higher attention = more contribution to final prediction
   - Visualization prioritizes high-attention tiles

4. **Bag-Level Decision:**
   - Combines tile features using attention weights
   - Classifier makes final WSI-level prediction

### Memory Considerations

- **Grad-CAM mode:** Requires backward pass per tile (memory intensive)
- **Attention-only mode:** Forward pass only (memory efficient)
- **Recommendation:** Use attention-only for batch analysis, Grad-CAM for specific samples

---

## Example Workflow

```python
# 1. After training, analyze validation set errors
error_results = batch_cam_analysis(
    model=model,
    dataloader=val_loader,
    idx_to_label=idx_to_label,
    save_dir="cam_visualizations/errors",
    max_samples=50,
    use_cam=False,  # Quick pass
    analyze_errors_only=True
)

# 2. Deep dive into specific misclassified samples
for sample_name, pred, true, _ in error_results[:5]:
    # Re-analyze with full Grad-CAM
    # Load the specific sample and run analyze_sample_with_cam
    print(f"Investigating {sample_name}: {idx_to_label[pred]} vs {idx_to_label[true]}")
    # ... detailed analysis with use_cam=True
```

---

## File Structure

```
cam_visualizations/
├── validation/
│   ├── sample_0001_cam.png
│   ├── sample_0002_cam.png
│   └── ...
└── errors/
    ├── sample_0015_attention.png
    ├── sample_0042_attention.png
    └── ...
```

---

## Troubleshooting

**Issue:** Out of memory during Grad-CAM
- **Solution:** Use `use_cam=False` or reduce `n_tiles_to_show`

**Issue:** Heatmaps look random/noisy
- **Solution:** Model might not be well-trained, or batch norm stats need updating

**Issue:** No errors found in error analysis
- **Solution:** Model is performing well! Use regular batch analysis instead

---

## Next Steps

1. ✅ Run error analysis to identify systematic failures
2. ✅ Use Grad-CAM to understand what features the model learned
3. ✅ Compare attention patterns across different classes
4. ✅ Validate that model focuses on pathologically relevant regions
5. ✅ Use insights to improve data preprocessing or architecture

---

## Citation

If you use this CAM visualization in your work:

```bibtex
@article{selvaraju2017gradcam,
  title={Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization},
  author={Selvaraju, Ramprasaath R. and Cogswell, Michael and Das, Abhishek and Vedantam, Ramakrishna and Parikh, Devi and Batra, Dhruv},
  journal={ICCV},
  year={2017}
}
```

Adapted for Attention-Based Multiple Instance Learning with ResNet50 backbone.
