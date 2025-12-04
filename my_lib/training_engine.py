import os

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.tensorboard import SummaryWriter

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

    # Iterate through training batches
    for batch_idx, (inputs, targets) in enumerate(train_loader):
        # Move data to device (GPU/CPU)
        inputs, targets = inputs.to(device), targets.to(device)

        # Clear gradients from previous step
        optimizer.zero_grad(set_to_none=True)

        # Forward pass with mixed precision (if CUDA available)
        with torch.amp.autocast(
            device_type=device.type, enabled=(device.type == "cuda")
        ):
            logits = model(inputs)
            loss = criterion(logits, targets)

            # Add L1 and L2 regularization
            l1_norm = sum(p.abs().sum() for p in model.parameters())
            l2_norm = sum(p.pow(2).sum() for p in model.parameters())
            loss = loss + l1_lambda * l1_norm + l2_lambda * l2_norm

        # Backward pass with gradient scaling
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # Accumulate metrics
        running_loss += loss.item() * inputs.size(0)
        predictions = logits.argmax(dim=1)
        all_predictions.append(predictions.cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    # Calculate epoch metrics
    epoch_loss = running_loss / len(train_loader.dataset)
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

    # Disable gradient computation for validation
    with torch.no_grad():
        for inputs, targets in val_loader:
            # Move data to device
            inputs, targets = inputs.to(device), targets.to(device)

            # Forward pass with mixed precision (if CUDA available)
            with torch.amp.autocast(
                device_type=device.type, enabled=(device.type == "cuda")
            ):
                logits = model(inputs)
                loss = criterion(logits, targets)

            # Accumulate metrics
            running_loss += loss.item() * inputs.size(0)
            predictions = logits.argmax(dim=1)
            all_predictions.append(predictions.cpu().numpy())
            all_targets.append(targets.cpu().numpy())

    # Calculate epoch metrics
    epoch_loss = running_loss / len(val_loader.dataset)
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
                torch.save(
                    model.state_dict(), "models/" + experiment_name + "_model.pt"
                )
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping triggered after {epoch} epochs.")
                    break

    # Restore best model weights if early stopping was used
    if restore_best_weights and patience > 0:
        model.load_state_dict(torch.load("models/" + experiment_name + "_model.pt"))
        print(
            f"Best model restored from epoch {best_epoch} with {evaluation_metric} {best_metric:.4f}"
        )

    # Save final model if no early stopping
    if patience == 0:
        torch.save(model.state_dict(), "models/" + experiment_name + "_model.pt")

    # Close TensorBoard writer
    if writer is not None:
        writer.close()

    return model, training_history


def run_experiment(
    experiment_name: str = "resnet18_baseline",
    # Data parameters
    data_dir: str = "data",
    classification_json: str = "manual_fix_classification_report.json",
    img_size: int = 224,
    batch_size: int = 32,
    val_split: float = 0.2,
    caccola_prob: float = 0.0,
    # Model parameters
    num_classes: int = 4,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    dropout: float = 0.0,
    # Training parameters
    epochs: int = 10,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    l1_lambda: float = 0.0,
    l2_lambda: float = 0.0,
    # Early stopping
    patience: int = 10,
    evaluation_metric: str = "val_f1",
    # Misc
    seed: int = 42,
    verbose: int = 1,
):
    """
    Complete training pipeline for ResNet18: load data, train model, log metrics, save best model.

    Args:
        experiment_name: Name for the experiment (used for saving models and logs)
        data_dir: Root data directory
        classification_json: Path to JSON with shrek/blob classification
        img_size: Input image size (square)
        batch_size: Training batch size
        val_split: Fraction for validation set
        caccola_prob: Probability of caccola overlay augmentation (0 to disable)
        num_classes: Number of output classes
        pretrained: Use ImageNet pretrained weights
        freeze_backbone: Freeze ResNet backbone (train only classifier)
        dropout: Dropout rate before classifier
        epochs: Maximum training epochs
        lr: Learning rate
        weight_decay: AdamW weight decay
        l1_lambda: L1 regularization coefficient
        l2_lambda: L2 regularization coefficient
        patience: Early stopping patience (0 to disable)
        evaluation_metric: Metric to monitor for early stopping
        seed: Random seed
        verbose: Print frequency (1 = every epoch)

    Returns:
        tuple: (trained_model, training_history, dataset_info)
    """
    # Set seeds for reproducibility
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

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

    model_config = {
        "model_name": experiment_name,
        "num_classes": num_classes,
        "pretrained": pretrained,
        "freeze_backbone": freeze_backbone,
        "dropout": dropout,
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
    writer = SummaryWriter(f"runs/{experiment_name}")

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
    print(f"Model saved to: models/{experiment_name}_model.pt")
    print(f"TensorBoard logs: runs/{experiment_name}")

    return model, history, dataset_info
