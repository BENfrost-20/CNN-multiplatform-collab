# AN2DL-I-Fantastici-4-Part-2

## Project Overview

This is a comprehensive machine learning pipeline for histopathology image classification. The project leverages deep learning (ResNet18, EfficientNet) with advanced training techniques including stain normalization, mixed precision training, and ensemble methods.

**Target**: Multi-class classification of breast cancer subtypes (HER2(+), Luminal A, Luminal B, Triple Negative)

## Quick Start

### Prerequisites

- Python 3.9+
- GPU recommended (CUDA, MPS, or Apple Silicon)
- UV package manager for dependency management

### Installation

```bash
# Clone the repository
git clone https://github.com/Andrik146/AN2DL-I-Fantastici-4-Part-2.git
cd AN2DL-I-Fantastici-4-Part-2

# Install dependencies using UV
uv pip install -e .

# Optional: For TPU support on Google Cloud
uv pip install -e ".[tpu]"
```

### Running the Main Notebook

1. Open `the_one_notebook.ipynb` in VS Code
2. Configure settings in the first cell (user, local mode)
3. Follow the cells sequentially for full training pipeline

## Project Structure

```
├── my_lib/                          # Core library modules
│   ├── __init__.py                 # Package initialization
│   ├── config.py                   # Configuration management
│   ├── data_module.py              # Data loading and preprocessing
│   ├── evaluation_viz.py            # Visualization and evaluation utilities
│   ├── model.py                    # Model architecture definitions
│   ├── preprocessing.py             # Image preprocessing utilities
│   ├── training_engine.py           # Training loop and inference
│   └── utils.py                    # Miscellaneous utilities
├── the_one_notebook.ipynb          # Main training notebook
├── data_exploration.ipynb          # Data analysis notebook
├── data_utils_test.ipynb           # Utility testing notebook
├── models/                         # Trained model weights
├── logits_folder/                  # Ensemble logits storage
├── submissions/                    # Kaggle submission files
├── data/                           # Raw dataset (auto-downloaded)
└── data_preprocessed/              # Preprocessed data cache
```

## Setup Instructions for Different Platforms

### GitHub Token (for private repository access)

1. Go to GitHub Settings → Developer settings → Personal access tokens → Tokens (classic)
2. Click "Generate new token (classic)"
3. Set name and 90-day expiration
4. Enable `repo` scope (full repository access)
5. Copy token immediately
6. Encode in notebook using first cell (encode function in utils)

### Kaggle API Key (for competition data)

1. Go to Kaggle account settings
2. Scroll to API section and click "Create Legacy API Token"
3. Copy the downloaded `kaggle.json` file
4. Encode in notebook using first cell

### Running on Different Platforms

#### Google Colab

1. Install official Google Colab extension in VS Code
2. In notebook: click kernel selector (top-right) → "Connect to Google Colab"
3. Login to Google and return to VS Code
4. Select Colab runtime (CPU/GPU/TPU)

**Daily usage:**
- Open notebook → Select Colab kernel

#### Kaggle Notebooks

1. Import notebook to Kaggle
2. Start Kaggle Jupyter Server in notebook toolbar
3. Find "Manually connect an existing notebook" → copy "VSCode Compatible URL"
4. In VS Code: Select "Existing Jupyter Server" → paste URL

**IMPORTANT**: Keep the browser tab open during computation

#### Local Jupyter

1. Ensure `uv sync` has been run
2. Select local kernel in VS Code
3. Set `settings["local"] = True` for CPU preprocessing

## Feature Highlights

### Advanced Training Techniques

- **Stain Normalization**: Macenko and Reinhard algorithms for H&E normalization
- **Mixed Precision Training**: Faster training with AMP
- **Label Smoothing**: Regularization via soft targets
- **Mixup & Cutmix**: Advanced data augmentation
- **Exponential Moving Average (EMA)**: Teacher-student model averaging
- **Weighted Sampling**: Class-balanced training data
- **Focal Loss**: Handles class imbalance and hard examples
- **Gradient Accumulation**: Effective batch size adjustment
- **Cosine Annealing**: Learning rate scheduling

### Device Support

The library automatically prioritizes available hardware:

1. **TPU** (Google Cloud) via torch_xla
2. **CUDA GPU** (NVIDIA)
3. **MPS GPU** (Apple Silicon M1/M2/M3)
4. **CPU** (fallback)

### Multi-Device Training

- Automatic device detection in `get_device()`
- XLA/TPU optimization support
- Mixed precision with appropriate dtype handling
- Device synchronization utilities

## Key Modules

### `data_module.py`

- Stain normalization (Macenko, Reinhard, LAB)
- Batch preprocessing with GPU acceleration
- Custom transforms integration with Albumentations
- Memory-efficient data loading

### `training_engine.py`

- Focal Loss implementation with class weighting
- Two-phase training (frozen backbone + full fine-tuning)
- Ensemble inference and logit aggregation
- Checkpoint management and model export

### `model.py`

- ResNet18 with custom head
- EfficientNet (B0-B7) with MONAI
- Flexible dropout and activation configuration
- Checkpoint save/load with statistics

### `evaluation_viz.py`

- Class Activation Maps (CAM) visualization
- Confusion matrix and detailed metrics
- Random sample inspection
- Mirror image detection for data quality

### `utils.py`

- Device detection and synchronization
- Global seed management for reproducibility
- TensorBoard logging utilities
- Secret encoding/decoding for secure credential storage

## Model Training

### Hyperparameters Configuration

Edit `hyperparams_dict` in the notebook:

```python
hyperparams_dict = {
    "experiment_name": "efficientnet_b2_focal_loss_weighted_sampler",
    "stain_normalization": None,  # "macenko", "reinhard", or None
    "batch_size": 32,
    "img_size": 352,
    "epochs": 80,
    "lr": 1e-4,
    "scheduler": "cosine",
    # ... additional parameters
}
```

### Training Output

Trained models are saved in `models/`:

- `{experiment_name}_best.pt` - Best validation F1 checkpoint
- `{experiment_name}_checkpoint.pt` - Final epoch weights
- `{experiment_name}_phase2_best.pt` - Phase 2 best (if two-phase training)

## Inference & Submission

1. Run cell: **Kaggle Submission** (triggers inference on test set)
2. Type `submit` when prompted
3. Check `submissions/` for output CSV
4. Results automatically submitted to Kaggle competition

## Troubleshooting

### GPU Memory Issues

- Reduce `batch_size` in hyperparameters
- Enable `grad_accumulation_steps`
- Use smaller `img_size`
- Clear cache: `torch.cuda.empty_cache()`

### Data Loading Errors

- Ensure dataset is downloaded: `data/train_data/` and `data/test_data/`
- Check Kaggle credentials in secrets cell
- Verify file permissions

### Model Training Issues

- Check device availability: Run cell "Interpreter flags"
- Verify GPU memory: `nvidia-smi` (NVIDIA) or Activity Monitor (Mac)
- Enable determinism: `set_global_seed(seed_value)`

### Stain Normalization Problems

- Use `data_utils_test.ipynb` to debug preprocessing
- Run `tuner()` function to adjust HSV ranges
- Check input image quality

## Citation

If you use this project in research, please cite:

```bibtex
@misc{AN2DLFantastici4Part2,
  title={Advanced Machine Learning for Histopathology Image Analysis},
  author={Fantastici-4},
  year={2024},
  url={https://github.com/Andrik146/AN2DL-I-Fantastici-4-Part-2}
}
```

## License

This project is part of the AN2DL course at Politecnico di Milano.

## Contributors

- Leonardo Pelorosso
- Andrea Anastasi
- Fabio Ghattas
- Domenico Degiorgio
