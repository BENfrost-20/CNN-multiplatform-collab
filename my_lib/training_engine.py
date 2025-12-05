import os

import numpy as np
import torch
from sklearn.metrics import f1_score

try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_AVAILABLE = True
except (ImportError, AttributeError):
    TENSORBOARD_AVAILABLE = False
    SummaryWriter = None

from my_lib.data_module import prepare_dataloaders
from my_lib.model import ResNet18
from my_lib.utils import log_metrics_to_tensorboard


def train_one_epoch(
    model, train_loader, criterion, optimizer, scaler, device, l1_lambda=0, l2_lambda=0
):
    """
    Perform one complete training epoch through the entire training dataset.

    Args:
        model (nn.Module): The neural network model to train
        train_loader (DataLoader): PyTorch DataLoader containing training data batches
        criterion (nn.Module): Loss function (e.g., CrossEntropyLoss, MSELoss)
        optimizer (torch.optim): Optimization algorithm (e.g., Adam, SGD)
        scaler (GradScaler): PyTorch's gradient scaler for mixed precision training
        device (torch.device): Computing device ('cuda' for GPU, 'cpu' for CPU)
        l1_lambda (float): Lambda for L1 regularization
        l2_lambda (float): Lambda for L2 regularization

    Returns:
        tuple: (average_loss, f1 score) - Training loss and f1 score for this epoch
    """
    model.train()  # Set model to training mode

    running_loss = 0.0
    all_predictions = []
    all_targets = []
    n_samples = 0

    # Iterate through training batches
    for batch_idx, (inputs, targets) in enumerate(train_loader):
        # Handle both tensor inputs and list of tensors (MIL)
        if isinstance(inputs, list):
            # MIL mode: list of variable-sized tensors
            inputs = [x.to(device) for x in inputs]
            batch_size = len(inputs)
        else:
            # Standard mode: batched tensor
            inputs = inputs.to(device)
            batch_size = inputs.size(0)

        targets = targets.to(device)

        # Clear gradients from previous step
        optimizer.zero_grad(set_to_none=True)

        # Forward pass with mixed precision (if CUDA available)
        with torch.amp.autocast(
            device_type=device.type, enabled=(device.type == "cuda")
        ):
            logits = model(inputs)
            loss = criterion(logits, targets)

            # Add L1 and L2 regularization (only on trainable params)
            if l1_lambda > 0 or l2_lambda > 0:
                l1_norm = sum(
                    p.abs().sum() for p in model.parameters() if p.requires_grad
                )
                l2_norm = sum(
                    p.pow(2).sum() for p in model.parameters() if p.requires_grad
                )
                loss = loss + l1_lambda * l1_norm + l2_lambda * l2_norm

        # Backward pass with gradient scaling
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # Accumulate metrics
        running_loss += loss.item() * batch_size
        n_samples += batch_size
        predictions = logits.argmax(dim=1)
        all_predictions.append(predictions.cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    # Calculate epoch metrics
    epoch_loss = running_loss / n_samples
    epoch_f1 = f1_score(
        np.concatenate(all_targets), np.concatenate(all_predictions), average="weighted"
    )

    return epoch_loss, epoch_f1


def validate_one_epoch(model, val_loader, criterion, device):
    """
    Perform one complete validation epoch through the entire validation dataset.

    Args:
        model (nn.Module): The neural network model to evaluate (must be in eval mode)
        val_loader (DataLoader): PyTorch DataLoader containing validation data batches
        criterion (nn.Module): Loss function used to calculate validation loss
        device (torch.device): Computing device ('cuda' for GPU, 'cpu' for CPU)

    Returns:
        tuple: (average_loss, accuracy) - Validation loss and accuracy for this epoch

    Note:
        This function automatically sets the model to evaluation mode and disables
        gradient computation for efficiency during validation.
    """
    model.eval()  # Set model to evaluation mode

    running_loss = 0.0
    all_predictions = []
    all_targets = []
    n_samples = 0

    # Disable gradient computation for validation
    with torch.no_grad():
        for inputs, targets in val_loader:
            # Handle both tensor inputs and list of tensors (MIL)
            if isinstance(inputs, list):
                inputs = [x.to(device) for x in inputs]
                batch_size = len(inputs)
            else:
                inputs = inputs.to(device)
                batch_size = inputs.size(0)

            targets = targets.to(device)

            # Forward pass with mixed precision (if CUDA available)
            with torch.amp.autocast(
                device_type=device.type, enabled=(device.type == "cuda")
            ):
                logits = model(inputs)
                loss = criterion(logits, targets)

            # Accumulate metrics
            running_loss += loss.item() * batch_size
            n_samples += batch_size
            predictions = logits.argmax(dim=1)
            all_predictions.append(predictions.cpu().numpy())
            all_targets.append(targets.cpu().numpy())

    # Calculate epoch metrics
    epoch_loss = running_loss / n_samples
    epoch_accuracy = f1_score(
        np.concatenate(all_targets), np.concatenate(all_predictions), average="weighted"
    )

    return epoch_loss, epoch_accuracy


def fit(
    model,
    train_loader,
    val_loader,
    epochs,
    criterion,
    optimizer,
    scaler,
    device,
    l1_lambda=0,
    l2_lambda=0,
    patience=0,
    evaluation_metric="val_f1",
    mode="max",
    restore_best_weights=True,
    writer=None,
    verbose=10,
    experiment_name="",
):
    """
    Train the neural network model on the training data and validate on the validation data.

    Args:
        model (nn.Module): The neural network model to train
        train_loader (DataLoader): PyTorch DataLoader containing training data batches
        val_loader (DataLoader): PyTorch DataLoader containing validation data batches
        epochs (int): Number of training epochs
        criterion (nn.Module): Loss function (e.g., CrossEntropyLoss, MSELoss)
        optimizer (torch.optim): Optimization algorithm (e.g., Adam, SGD)
        scaler (GradScaler): PyTorch's gradient scaler for mixed precision training
        device (torch.device): Computing device ('cuda' for GPU, 'cpu' for CPU)
        l1_lambda (float): L1 regularization coefficient (default: 0)
        l2_lambda (float): L2 regularization coefficient (default: 0)
        patience (int): Number of epochs to wait for improvement before early stopping (default: 0)
        evaluation_metric (str): Metric to monitor for early stopping (default: "val_f1")
        mode (str): 'max' for maximizing the metric, 'min' for minimizing (default: 'max')
        restore_best_weights (bool): Whether to restore model weights from best epoch (default: True)
        writer (SummaryWriter, optional): TensorBoard SummaryWriter object for logging (default: None)
        verbose (int, optional): Frequency of printing training progress (default: 10)
        experiment_name (str, optional): Experiment name for saving models (default: "")

    Returns:
        tuple: (model, training_history) - Trained model and metrics history
    """

    # Initialize metrics tracking
    training_history = {"train_loss": [], "val_loss": [], "train_f1": [], "val_f1": []}

    # Configure early stopping if patience is set
    if patience > 0:
        patience_counter = 0
        best_metric = float("-inf") if mode == "max" else float("inf")
        best_epoch = 0

    print(f"Training {epochs} epochs...")

    # Main training loop: iterate through epochs
    for epoch in range(1, epochs + 1):
        # Forward pass through training data, compute gradients, update weights
        train_loss, train_f1 = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            l1_lambda,
            l2_lambda,
        )

        # Evaluate model on validation data without updating weights
        val_loss, val_f1 = validate_one_epoch(model, val_loader, criterion, device)

        # Store metrics for plotting and analysis
        training_history["train_loss"].append(train_loss)
        training_history["val_loss"].append(val_loss)
        training_history["train_f1"].append(train_f1)
        training_history["val_f1"].append(val_f1)

        # Write metrics to TensorBoard for visualization
        if writer is not None:
            log_metrics_to_tensorboard(
                writer, epoch, train_loss, train_f1, val_loss, val_f1, model
            )

        # Print progress every N epochs or on first epoch
        if verbose > 0:
            if epoch % verbose == 0 or epoch == 1:
                print(
                    f"Epoch {epoch:3d}/{epochs} | "
                    f"Train: Loss={train_loss:.4f}, F1 Score={train_f1:.4f} | "
                    f"Val: Loss={val_loss:.4f}, F1 Score={val_f1:.4f}"
                )

        # Early stopping logic: monitor metric and save best model
        if patience > 0:
            current_metric = training_history[evaluation_metric][-1]
            is_improvement = (
                (current_metric > best_metric)
                if mode == "max"
                else (current_metric < best_metric)
            )

            if is_improvement:
                best_metric = current_metric
                best_epoch = epoch
                # Save state dict for quick restore during training
                torch.save(model.state_dict(), "models/" + experiment_name + "_best.pt")
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping triggered after {epoch} epochs.")
                    break

    # Restore best model weights if early stopping was used
    if restore_best_weights and patience > 0:
        model.load_state_dict(
            torch.load("models/" + experiment_name + "_best.pt", weights_only=True)
        )
        print(
            f"Best model restored from epoch {best_epoch} with {evaluation_metric} {best_metric:.4f}"
        )

    # Close TensorBoard writer
    if writer is not None:
        writer.close()

    return model, training_history


def run_experiment(
    hyperparams_dict: dict = None,
    model_params_dict: dict = None,
):
    """
    Complete training pipeline for ResNet18: load data, train model, log metrics, save best model.

    Args:
        hyperparams_dict: Dictionary containing training hyperparameters:
            - experiment_name (str): Name for the experiment (default: "resnet18_baseline")
            - data_dir (str): Root data directory (default: "data")
            - classification_json (str): Path to JSON with shrek/blob classification
            - img_size (int): Input image size (default: 224)
            - batch_size (int): Training batch size (default: 32)
            - val_split (float): Fraction for validation set (default: 0.2)
            - caccola_prob (float): Probability of caccola overlay augmentation (default: 0.0)
            - epochs (int): Maximum training epochs (default: 5)
            - lr (float): Learning rate (default: 1e-4)
            - weight_decay (float): AdamW weight decay (default: 1e-4)
            - l1_lambda (float): L1 regularization coefficient (default: 0.0)
            - l2_lambda (float): L2 regularization coefficient (default: 0.0)
            - patience (int): Early stopping patience, 0 to disable (default: 10)
            - evaluation_metric (str): Metric to monitor for early stopping (default: "val_f1")
            - seed (int): Random seed (default: 42)
            - verbose (int): Print frequency, 1 = every epoch (default: 1)

        model_params_dict: Dictionary containing model constructor parameters:
            - num_classes (int): Number of output classes (default: 4)
            - pretrained (bool): Use ImageNet pretrained weights (default: True)
            - freeze_backbone (bool): Freeze ResNet backbone (default: False)
            - dropout (float): Dropout rate before classifier (default: 0.0)

    Returns:
        tuple: (trained_model, training_history, dataset_info)
    """
    # Set defaults for hyperparams_dict
    default_hyperparams = {
        "experiment_name": "resnet18_baseline",
        "data_dir": "data",
        "classification_json": "manual_fix_classification_report.json",
        "img_size": 224,
        "batch_size": 32,
        "val_split": 0.2,
        "caccola_prob": 0.0,
        "epochs": 5,
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "l1_lambda": 0.0,
        "l2_lambda": 0.0,
        "patience": 10,
        "evaluation_metric": "val_f1",
        "seed": 42,
        "verbose": 1,
    }
    if hyperparams_dict is None:
        hyperparams_dict = {}
    hyperparams = {**default_hyperparams, **hyperparams_dict}

    # Set defaults for model_params_dict
    default_model_params = {
        "num_classes": 4,
        "pretrained": True,
        "freeze_backbone": False,
        "dropout": 0.0,
    }
    if model_params_dict is None:
        model_params_dict = {}
    model_params = {**default_model_params, **model_params_dict}

    # Extract hyperparameters for convenience
    experiment_name = hyperparams["experiment_name"]
    data_dir = hyperparams["data_dir"]
    classification_json = hyperparams["classification_json"]
    img_size = hyperparams["img_size"]
    batch_size = hyperparams["batch_size"]
    val_split = hyperparams["val_split"]
    caccola_prob = hyperparams["caccola_prob"]
    epochs = hyperparams["epochs"]
    lr = hyperparams["lr"]
    weight_decay = hyperparams["weight_decay"]
    l1_lambda = hyperparams["l1_lambda"]
    l2_lambda = hyperparams["l2_lambda"]
    patience = hyperparams["patience"]
    evaluation_metric = hyperparams["evaluation_metric"]
    seed = hyperparams["seed"]
    verbose = hyperparams["verbose"]

    # Set seeds for reproducibility
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Device setup
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("MPS (GPU Apple Silicon) è disponibile. I tensori useranno la GPU.")
    else:
        device = torch.device("cpu")
        print("Nessuna GPU disponibile. I tensori useranno la CPU.")
        # Create models directory
        os.makedirs("models", exist_ok=True)

    # =========================================================================
    # 1. Load Data
    # =========================================================================
    print("\n" + "=" * 60)
    print("LOADING DATA")
    print("=" * 60)

    train_loader, val_loader, dataset_info = prepare_dataloaders(
        data_dir=data_dir,
        classification_json=classification_json,
        img_size=img_size,
        batch_size=batch_size,
        val_split=val_split,
        exclude_shreks=True,
        seed=seed,
        caccola_prob=caccola_prob,
    )

    # =========================================================================
    # 2. Create Model
    # =========================================================================
    print("\n" + "=" * 60)
    print("CREATING MODEL")
    print("=" * 60)

    # Build model config from model_params, adding experiment_name
    model_config = {
        "model_name": experiment_name,
        **model_params,
    }

    model = ResNet18(model_config)
    model = model.to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Model: ResNet18")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # =========================================================================
    # 3. Setup Training Components
    # =========================================================================
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    # TensorBoard writer
    use_tensorboard = hyperparams.get("use_tensorboard", True) and TENSORBOARD_AVAILABLE
    if use_tensorboard:
        writer = SummaryWriter(f"runs/{experiment_name}")
    else:
        writer = None
        if not TENSORBOARD_AVAILABLE:
            print("[Warning] TensorBoard not available, skipping TensorBoard logging")
        else:
            print("[Info] TensorBoard disabled in hyperparameters")

    # =========================================================================
    # 4. Train Model
    # =========================================================================
    print("\n" + "=" * 60)
    print("TRAINING")
    print("=" * 60)

    model, history = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        criterion=criterion,
        optimizer=optimizer,
        scaler=scaler,
        device=device,
        l1_lambda=l1_lambda,
        l2_lambda=l2_lambda,
        patience=patience,
        evaluation_metric=evaluation_metric,
        mode="max",
        restore_best_weights=True,
        writer=writer,
        verbose=verbose,
        experiment_name=experiment_name,
    )

    # =========================================================================
    # 5. Final Summary
    # =========================================================================
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)

    best_val_f1 = max(history["val_f1"])
    best_epoch = history["val_f1"].index(best_val_f1) + 1
    print(f"Best Val F1: {best_val_f1:.4f} (epoch {best_epoch})")

    # Save the model using the AbstractCNN method (includes config for loading)
    checkpoint_path = f"models/{experiment_name}_checkpoint.pt"
    model.save_checkpoint(
        checkpoint_path,
        extra_stats={
            "history": history,
            "best_val_f1": best_val_f1,
            "best_epoch": best_epoch,
            "idx_to_label": dataset_info["idx_to_label"],
            "label_to_idx": dataset_info["label_to_idx"],
        },
    )
    print(f"TensorBoard logs: runs/{experiment_name}")

    # =========================================================================
    # 6. Log to CSV
    # =========================================================================
    _log_experiment_to_csv(
        hyperparams=hyperparams,
        model_params=model_params,
        best_val_f1=best_val_f1,
        best_epoch=best_epoch,
        csv_path="experiment_log.csv",
    )

    return model, history, dataset_info


def _log_experiment_to_csv(
    hyperparams: dict,
    model_params: dict,
    best_val_f1: float,
    best_epoch: int,
    csv_path: str = "experiment_log.csv",
):
    """
    Log experiment hyperparameters, model parameters, and results to a CSV file.

    This function maintains an experiment log where each row represents one training run.
    It automatically handles:
    1. Creating new CSV with headers if it doesn't exist
    2. Appending new experiments to existing logs
    3. Adding new hyperparameter/model columns if they appear for the first time
    4. Preserving all existing data when new columns are added

    Args:
        hyperparams: Dictionary of training hyperparameters
        model_params: Dictionary of model configuration parameters
        best_val_f1: Best validation F1 score achieved
        best_epoch: Epoch number where best F1 was achieved
        csv_path: Path to save/append experiment log (default: "experiment_log.csv")

    Returns:
        None (output saved to CSV file)
    """
    import csv
    from datetime import datetime

    # Combine all data into a single row
    row_data = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "best_val_f1": best_val_f1,
        "best_epoch": best_epoch,
    }

    # Add hyperparameters with 'hp_' prefix
    for key, value in hyperparams.items():
        row_data[f"hp_{key}"] = value

    # Add model parameters with 'mp_' prefix
    for key, value in model_params.items():
        row_data[f"mp_{key}"] = value

    # Check if file exists to determine if we need headers
    file_exists = os.path.exists(csv_path)

    # Read existing headers if file exists
    existing_headers = []
    if file_exists:
        with open(csv_path, "r", newline="") as f:
            reader = csv.reader(f)
            existing_headers = next(reader, [])

    # Merge headers (keep existing + add new columns)
    all_headers = list(existing_headers)
    for key in row_data.keys():
        if key not in all_headers:
            all_headers.append(key)

    # If new columns were added, we need to rewrite the file
    if set(all_headers) != set(existing_headers) and file_exists:
        # Read existing data
        with open(csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            existing_data = list(reader)

        # Rewrite with new headers
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_headers)
            writer.writeheader()
            for row in existing_data:
                writer.writerow(row)

    # Append new row
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_headers)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_data)

    print(f"Experiment logged to: {csv_path}")


# =============================================================================
# Test Datasets for Inference
# =============================================================================


class TestDataset(torch.utils.data.Dataset):
    """
    PyTorch Dataset for loading test images without labels.

    Designed for inference on unlabeled test sets. Applies the same preprocessing
    pipeline as validation data:
    1. Loads image from disk
    2. Removes black borders using contour detection
    3. Converts BGR to RGB
    4. Applies validation transforms (resize, normalize, tensorize)

    Returns tuples of (image_tensor, filename) for easy prediction logging.
    """

    def __init__(self, test_dir: str, transform=None):
        """
        Args:
            test_dir: Path to the folder containing test images
            transform: Albumentations transform to apply
        """
        import cv2

        self.test_dir = test_dir
        self.transform = transform
        self.cv2 = cv2

        # Get all image files (exclude masks)
        self.image_files = sorted(
            [
                f
                for f in os.listdir(test_dir)
                if f.lower().endswith((".png", ".jpg", ".jpeg"))
                and not f.lower().startswith("mask")
            ]
        )

        print(f"Test dataset created with {len(self.image_files)} images")

    def __len__(self):
        """Returns the total number of test images in the dataset."""
        return len(self.image_files)

    def __getitem__(self, idx):
        """
        Load and preprocess a single test image.

        Args:
            idx: Index of image to load

        Returns:
            Tuple of (image_tensor, filename) for logging predictions
        """
        filename = self.image_files[idx]
        img_path = os.path.join(self.test_dir, filename)

        # Load image with OpenCV (BGR)
        image = self.cv2.imread(img_path)

        # Remove black borders (same as training)
        image = self._crop_black_borders(image, tol=10)

        # Convert to RGB
        image = self.cv2.cvtColor(image, self.cv2.COLOR_BGR2RGB)

        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed["image"]

        return image, filename

    def _crop_black_borders(self, img, tol=10):
        """
        Remove black padding/borders from image using contour detection.

        Finds the bounding box of non-black pixels and crops the image.
        Used to clean up images that have black padding from preprocessing.

        Args:
            img: Input image (BGR format)
            tol: Tolerance threshold for black color (0-255)

        Returns:
            Cropped image or original if no valid crop found
        """
        if img is None:
            return img

        gray = self.cv2.cvtColor(img, self.cv2.COLOR_BGR2GRAY)
        _, mask = self.cv2.threshold(gray, tol, 255, self.cv2.THRESH_BINARY)
        contours, _ = self.cv2.findContours(
            mask, self.cv2.RETR_EXTERNAL, self.cv2.CHAIN_APPROX_SIMPLE
        )

        if contours:
            c = max(contours, key=self.cv2.contourArea)
            x, y, w, h = self.cv2.boundingRect(c)
            if w > 50 and h > 50:
                return img[y : y + h, x : x + w]

        return img


class TiledTestDataset(torch.utils.data.Dataset):
    """
    Test dataset for MIL models (PhikonABMIL).
    Returns tiled images for WSI processing.
    """

    def __init__(self, test_dir: str, tile_size: int = 224, half_step: bool = False):
        """
        Args:
            test_dir: Path to the folder containing test images
            tile_size: Size of each tile (default 224 for Phikon-v2)
            half_step: If True, use 50% overlap (stride=112)
        """
        import cv2

        from my_lib.data_module import PhikonTilingPreprocessing

        self.test_dir = test_dir
        self.cv2 = cv2
        self.tiling = PhikonTilingPreprocessing(img_size=tile_size, half_step=half_step)

        # Get all image files (exclude masks)
        self.image_files = sorted(
            [
                f
                for f in os.listdir(test_dir)
                if f.lower().endswith((".png", ".jpg", ".jpeg"))
                and not f.lower().startswith("mask")
            ]
        )

        print(
            f"Tiled test dataset created with {len(self.image_files)} images "
            f"(tile_size={tile_size}, half_step={half_step})"
        )

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        filename = self.image_files[idx]
        img_path = os.path.join(self.test_dir, filename)

        # Load image with OpenCV (BGR)
        image = self.cv2.imread(img_path)

        # Remove black borders
        image = self._crop_black_borders(image, tol=10)

        # Convert to RGB
        image = self.cv2.cvtColor(image, self.cv2.COLOR_BGR2RGB)

        # Process image into tiles: (N_tiles, 3, 224, 224)
        tiles = self.tiling.process_image(image)

        return tiles, filename

    def _crop_black_borders(self, img, tol=10):
        """Removes black padding by finding the bounding box of non-black pixels."""
        if img is None:
            return img

        gray = self.cv2.cvtColor(img, self.cv2.COLOR_BGR2GRAY)
        _, mask = self.cv2.threshold(gray, tol, 255, self.cv2.THRESH_BINARY)
        contours, _ = self.cv2.findContours(
            mask, self.cv2.RETR_EXTERNAL, self.cv2.CHAIN_APPROX_SIMPLE
        )

        if contours:
            c = max(contours, key=self.cv2.contourArea)
            x, y, w, h = self.cv2.boundingRect(c)
            if w > 50 and h > 50:
                return img[y : y + h, x : x + w]

        return img


# =============================================================================
# Inference Function (supports both CNN and MIL models)
# =============================================================================


def run_inference(
    checkpoint_path: str,
    test_dir: str = "data/test_data",
    output_csv: str = "predictions.csv",
    img_size: int = 224,
    batch_size: int = 32,
    tile_size: int = 224,
    half_step: bool = False,
    device: str = None,
):
    """
    Load a trained model and run inference on the test set.
    Auto-detects model type (CNN vs MIL) from checkpoint.

    This function:
    1. Loads the model from a checkpoint (auto-detects type)
    2. Creates appropriate test dataloader
    3. Runs inference on all test images
    4. Saves predictions to a CSV file

    Args:
        checkpoint_path: Path to the saved model checkpoint (.pt file)
        test_dir: Path to the test images directory
        output_csv: Path to save the predictions CSV
        img_size: Image size for CNN models (default: 224)
        batch_size: Batch size for CNN inference (ignored for MIL)
        tile_size: Tile size for MIL models (default: 224)
        half_step: Use overlapping tiles for MIL (default: False)
        device: Device to use ('cuda' or 'cpu', auto-detected if None)

    Returns:
        pandas DataFrame with predictions
    """
    import pandas as pd

    from my_lib.data_module import get_val_transforms

    print("=" * 60)
    print("INFERENCE")
    print("=" * 60)

    # =========================================================================
    # 1. Setup Device
    # =========================================================================
    # Controlla se MPS è disponibile (per Apple Silicon M1/M2/M3)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("MPS (GPU Apple Silicon) è disponibile. I tensori useranno la GPU.")
    # Alternativa per GPU CUDA/AMD su Intel Mac più vecchi
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("CUDA è disponibile. I tensori useranno la GPU.")
        torch.cuda.empty_cache()
        gc.collect()
        print(f"GPU memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB allocated")
    else:
        device = torch.device("cpu")
        print("Nessuna GPU disponibile. I tensori useranno la CPU.")

    # =========================================================================
    # 2. Load Checkpoint and Detect Model Type
    # =========================================================================
    print(f"\nLoading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Detect model type based on checkpoint keys
    is_mil_model = "attention_state_dict" in checkpoint

    if is_mil_model:
        print("Detected MIL model (PhikonABMIL)")
        from my_lib.model import PhikonABMIL

        model = PhikonABMIL(checkpoint["config"])
        model.attention.load_state_dict(checkpoint["attention_state_dict"])
        model.classifier.load_state_dict(checkpoint["classifier_state_dict"])
    else:
        print("Detected CNN model (ResNet18)")
        model = ResNet18(checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])

    stats = checkpoint.get("stats", {})
    model.to(device)
    model.eval()

    # Get class mapping from stats
    idx_to_label = stats.get("idx_to_label", None)
    if idx_to_label is None:
        # Default mapping if not saved
        idx_to_label = {
            0: "HER2(+)",
            1: "Luminal A",
            2: "Luminal B",
            3: "Triple negative",
        }
    # Convert string keys to int if needed
    if isinstance(list(idx_to_label.keys())[0], str):
        idx_to_label = {int(k): v for k, v in idx_to_label.items()}

    print("Model loaded successfully")
    print(f"Class mapping: {idx_to_label}")

    # =========================================================================
    # 3. Create Test DataLoader (depends on model type)
    # =========================================================================
    print(f"\nLoading test data from: {test_dir}")

    if is_mil_model:
        # MIL model: use TiledTestDataset with batch_size=1
        test_dataset = TiledTestDataset(
            test_dir=test_dir, tile_size=tile_size, half_step=half_step
        )
        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=1,  # Must be 1 for variable tile counts
            shuffle=False,
            num_workers=4,
            pin_memory=True,
        )
    else:
        # CNN model: use TestDataset with batching
        transform = get_val_transforms(img_size=img_size)
        test_dataset = TestDataset(test_dir=test_dir, transform=transform)
        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
        )

    # =========================================================================
    # 4. Run Inference
    # =========================================================================
    print(f"\nRunning inference on {len(test_dataset)} images...")

    all_filenames = []
    all_predictions = []

    with torch.no_grad():
        for batch_data in test_loader:
            if is_mil_model:
                # MIL: tiles is (1, N_tiles, 3, 224, 224), squeeze batch dim
                tiles, filenames = batch_data
                tiles = tiles.squeeze(0).to(device)  # (N_tiles, 3, 224, 224)

                # Forward pass (single bag)
                with torch.amp.autocast(
                    device_type=device.type, enabled=(device.type == "cuda")
                ):
                    logits, _ = model.forward_single(tiles)

                pred = logits.argmax(dim=1).cpu().item()
                all_filenames.append(filenames[0])
                all_predictions.append(pred)
            else:
                # CNN: standard batched inference
                images, filenames = batch_data
                images = images.to(device)

                with torch.amp.autocast(
                    device_type=device.type, enabled=(device.type == "cuda")
                ):
                    logits = model(images)

                predictions = logits.argmax(dim=1).cpu().numpy()
                all_filenames.extend(filenames)
                all_predictions.extend(predictions)

    # =========================================================================
    # 5. Create and Save CSV
    # =========================================================================
    # Convert predictions to labels
    predicted_labels = [idx_to_label[pred] for pred in all_predictions]

    # Create DataFrame
    df = pd.DataFrame({"sample_index": all_filenames, "label": predicted_labels})

    # Sort by sample_index to ensure consistent ordering
    df = df.sort_values("sample_index").reset_index(drop=True)

    # Save to CSV
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    df.to_csv(output_csv, index=False)

    print(f"\n{'=' * 60}")
    print("INFERENCE COMPLETE")
    print(f"{'=' * 60}")
    print(f"Predictions saved to: {output_csv}")
    print(f"Total samples: {len(df)}")
    print("\nLabel distribution:")
    print(df["label"].value_counts())

    return df


def run_experiment_abmil(
    hyperparams_dict: dict = None,
    model_params_dict: dict = None,
):
    """
    Complete training pipeline for PhikonABMIL.

    Uses the generic fit() function - no code duplication needed since
    train_one_epoch/validate_one_epoch now handle list inputs (MIL mode).

    Args:
        hyperparams_dict: Dictionary containing training hyperparameters:
            - experiment_name (str): Name for the experiment (default: "phikon_abmil")
            - data_dir (str): Root data directory (default: "data")
            - classification_json (str): Path to JSON with shrek/blob classification
            - tile_size (int): Tile size for Phikon (default: 224)
            - half_step (bool): Use overlapping tiles (default: False)
            - batch_size (int): Training batch size (default: 1)
            - val_split (float): Fraction for validation set (default: 0.2)
            - epochs (int): Maximum training epochs (default: 50)
            - lr (float): Learning rate (default: 1e-4)
            - weight_decay (float): AdamW weight decay (default: 1e-4)
            - l1_lambda (float): L1 regularization coefficient (default: 0.0)
            - l2_lambda (float): L2 regularization coefficient (default: 0.0)
            - patience (int): Early stopping patience (default: 10)
            - evaluation_metric (str): Metric to monitor (default: "val_f1")
            - seed (int): Random seed (default: 42)
            - verbose (int): Print frequency (default: 1)

        model_params_dict: Dictionary containing model parameters:
            - num_classes (int): Number of output classes (default: 4)
            - attention_hidden_dim (int): Attention hidden dimension (default: 256)
            - classifier_hidden_dim (int): Classifier hidden dimension (default: 256)
            - dropout (float): Dropout rate (default: 0.25)
            - freeze_backbone (bool): Freeze Phikon backbone (default: True)

    Returns:
        tuple: (trained_model, training_history, dataset_info)
    """
    from my_lib.data_module import prepare_tiled_dataloaders
    from my_lib.model import PhikonABMIL

    # Default hyperparameters
    default_hyperparams = {
        "experiment_name": "phikon_abmil",
        "data_dir": "data",
        "classification_json": "manual_fix_classification_report.json",
        "tile_size": 224,
        "half_step": False,
        "batch_size": 1,
        "val_split": 0.2,
        "epochs": 50,
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "l1_lambda": 0.0,
        "l2_lambda": 0.0,
        "patience": 10,
        "evaluation_metric": "val_f1",
        "seed": 42,
        "verbose": 1,
    }
    if hyperparams_dict is None:
        hyperparams_dict = {}
    hyperparams = {**default_hyperparams, **hyperparams_dict}

    # Default model parameters
    default_model_params = {
        "num_classes": 4,
        "attention_hidden_dim": 256,
        "classifier_hidden_dim": 256,
        "dropout": 0.25,
        "freeze_backbone": True,
    }
    if model_params_dict is None:
        model_params_dict = {}
    model_params = {**default_model_params, **model_params_dict}

    # Extract hyperparameters
    experiment_name = hyperparams["experiment_name"]
    data_dir = hyperparams["data_dir"]
    classification_json = hyperparams["classification_json"]
    tile_size = hyperparams["tile_size"]
    half_step = hyperparams["half_step"]
    batch_size = hyperparams["batch_size"]
    val_split = hyperparams["val_split"]
    epochs = hyperparams["epochs"]
    lr = hyperparams["lr"]
    weight_decay = hyperparams["weight_decay"]
    l1_lambda = hyperparams["l1_lambda"]
    l2_lambda = hyperparams["l2_lambda"]
    patience = hyperparams["patience"]
    evaluation_metric = hyperparams["evaluation_metric"]
    seed = hyperparams["seed"]
    verbose = hyperparams["verbose"]

    # Set seeds
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs("models", exist_ok=True)

    # =========================================================================
    # 1. Load Tiled Data
    # =========================================================================
    print("\n" + "=" * 60)
    print("LOADING TILED DATA")
    print("=" * 60)

    train_loader, val_loader, dataset_info = prepare_tiled_dataloaders(
        data_dir=data_dir,
        classification_json=classification_json,
        tile_size=tile_size,
        half_step=half_step,
        batch_size=batch_size,
        val_split=val_split,
        exclude_shreks=True,
        seed=seed,
    )

    # =========================================================================
    # 2. Create ABMIL Model
    # =========================================================================
    print("\n" + "=" * 60)
    print("CREATING PHIKON-ABMIL MODEL")
    print("=" * 60)

    model_config = {
        "model_name": experiment_name,
        **model_params,
    }

    model = PhikonABMIL(model_config)
    model = model.to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Frozen parameters: {total_params - trainable_params:,}")

    # =========================================================================
    # 3. Setup Training
    # =========================================================================
    print("\n" + "=" * 60)
    print("SETTING UP TRAINING")
    print("=" * 60)

    # Only optimize trainable parameters
    trainable_params_list = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params_list, lr=lr, weight_decay=weight_decay
    )

    # Class weights for imbalanced data
    class_counts = np.bincount(
        [train_loader.dataset.dataset.targets[i] for i in train_loader.dataset.indices]
    )
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum() * len(class_weights)
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
    print(f"Class weights: {class_weights.cpu().numpy()}")

    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    # TensorBoard
    writer = SummaryWriter(f"runs/{experiment_name}")

    print(f"Experiment: {experiment_name}")
    print(f"Learning rate: {lr}")
    print(f"Epochs: {epochs}, Patience: {patience}")

    # =========================================================================
    # 4. Train Model (using generic fit function)
    # =========================================================================
    print("\n" + "=" * 60)
    print("TRAINING")
    print("=" * 60)

    model, history = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        criterion=criterion,
        optimizer=optimizer,
        scaler=scaler,
        device=device,
        l1_lambda=l1_lambda,
        l2_lambda=l2_lambda,
        patience=patience,
        evaluation_metric=evaluation_metric,
        mode="max",
        restore_best_weights=True,
        writer=writer,
        verbose=verbose,
        experiment_name=experiment_name,
    )

    # =========================================================================
    # 5. Save Final Model
    # =========================================================================
    print("\n" + "=" * 60)
    print("SAVING MODEL")
    print("=" * 60)

    checkpoint_path = f"models/{experiment_name}_checkpoint.pt"
    model.save_checkpoint(
        checkpoint_path,
        extra_stats={
            "final_train_loss": history["train_loss"][-1],
            "final_val_loss": history["val_loss"][-1],
            "final_train_f1": history["train_f1"][-1],
            "final_val_f1": history["val_f1"][-1],
            "best_val_f1": max(history["val_f1"]),
            "hyperparams": hyperparams,
            "idx_to_label": dataset_info["idx_to_label"],
        },
    )

    print("\nTraining complete!")
    print(f"Best Val F1: {max(history['val_f1']):.4f}")

    return model, history, dataset_info
