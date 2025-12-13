import gc
import logging
import os
from datetime import datetime

import numpy as np
import torch
from lion_pytorch import Lion
from sklearn.metrics import f1_score

try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_AVAILABLE = True
except (ImportError, AttributeError):
    TENSORBOARD_AVAILABLE = False
    SummaryWriter = None

from my_lib.data_module import prepare_tiled_dataloaders
from my_lib.model import ResNet50ABMIL
from my_lib.utils import log_metrics_to_tensorboard

# Import chimera loss function
try:
    import sys
    import os
    # Add parent directory to path to import chimera_loss_functions
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from chimera_loss_functions import ChimeraCrossEntropyLoss
    CHIMERA_LOSS_AVAILABLE = True
except ImportError:
    CHIMERA_LOSS_AVAILABLE = False
    ChimeraCrossEntropyLoss = None


def setup_logger(experiment_name: str, log_dir: str = "logs"):
    """Setup logger with both file and console handlers."""
    os.makedirs(log_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"{experiment_name}_{timestamp}.log")

    # Create logger
    logger = logging.getLogger(experiment_name)
    logger.setLevel(logging.INFO)
    logger.handlers = []  # Clear existing handlers

    # File handler - detailed logs
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler.setFormatter(file_formatter)

    # Console handler - essential logs only
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter("%(message)s")
    console_handler.setFormatter(console_formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger, log_file


def train_one_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    scaler,
    device,
    l1_lambda=0,
    l2_lambda=0,
    accumulation_steps=1,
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
        accumulation_steps (int): Number of batches to accumulate gradients before optimizer step (default: 1)

    Returns:
        tuple: (average_loss, f1 score) - Training loss and f1 score for this epoch
    """
    model.train()  # Set model to training mode

    running_loss = 0.0
    all_predictions = []
    all_targets = []
    n_samples = 0

    # Zero gradients at the start of epoch
    optimizer.zero_grad(set_to_none=True)

    # Iterate through training batches
    for batch_idx, batch_data in enumerate(train_loader):
        # Unpack batch - handle 2-tuple, 3-tuple, or 4-tuple formats
        if len(batch_data) == 4:
            inputs, targets, roi_densities, roi_masks = batch_data
        elif len(batch_data) == 3:
            inputs, targets, roi_densities = batch_data
            roi_masks = None
        else:
            inputs, targets = batch_data
            roi_densities = None
            roi_masks = None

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

        # Forward pass - DISABLE mixed precision to prevent FP16 NaN issues
        # with torch.amp.autocast(
        #     device_type=device.type, enabled=(device.type == "cuda")
        # ):
        logits = model(inputs)
        loss = criterion(logits, targets)

        # Add L1 and L2 regularization (only on trainable params)
        if l1_lambda > 0 or l2_lambda > 0:
            l1_norm = sum(p.abs().sum() for p in model.parameters() if p.requires_grad)
            l2_norm = sum(p.pow(2).sum() for p in model.parameters() if p.requires_grad)
            loss = loss + l1_lambda * l1_norm + l2_lambda * l2_norm

        # Scale loss by accumulation steps (average loss across accumulated batches)
        loss = loss / accumulation_steps

        # Backward pass - no gradient scaling needed without mixed precision
        loss.backward()

        # Only update weights every accumulation_steps batches
        if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(
            train_loader
        ):
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            # scaler.update()  # Not needed without mixed precision

        # Check for NaN loss (multiply by accumulation_steps to get true loss)
        loss_value = loss.item() * accumulation_steps
        if np.isnan(loss_value) or np.isinf(loss_value):
            print(f"Warning: NaN/Inf loss detected at batch {batch_idx}")
            continue

        # Accumulate metrics
        running_loss += loss_value * batch_size
        n_samples += batch_size
        predictions = logits.argmax(dim=1)
        all_predictions.append(predictions.cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    # Calculate epoch metrics
    if n_samples == 0:
        print(
            "Warning: All training batches had NaN/Inf loss - returning fallback values"
        )
        return float("inf"), 0.0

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
        for batch_idx, batch_data in enumerate(val_loader):
            # Unpack batch - handle 2-tuple, 3-tuple, or 4-tuple formats
            if len(batch_data) == 4:
                inputs, targets, roi_densities, roi_masks = batch_data
            elif len(batch_data) == 3:
                inputs, targets, roi_densities = batch_data
                roi_masks = None
            else:
                inputs, targets = batch_data
                roi_densities = None
                roi_masks = None

            # Handle both tensor inputs and list of tensors (MIL)
            if isinstance(inputs, list):
                inputs = [x.to(device) for x in inputs]
                batch_size = len(inputs)
            else:
                inputs = inputs.to(device)
                batch_size = inputs.size(0)

            targets = targets.to(device)

            # Forward pass
            logits = model(inputs)
            loss = criterion(logits, targets)

            # Check for NaN loss
            loss_value = loss.item()
            if np.isnan(loss_value) or np.isinf(loss_value):
                continue

            # Accumulate metrics
            running_loss += loss_value * batch_size
            n_samples += batch_size
            predictions = logits.argmax(dim=1)
            all_predictions.append(predictions.cpu().numpy())
            all_targets.append(targets.cpu().numpy())

    # Calculate epoch metrics
    if n_samples == 0:
        return float("inf"), 0.0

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
    accumulation_steps=1,
    logger=None,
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
        accumulation_steps (int, optional): Number of batches to accumulate gradients before optimizer step (default: 1)
        logger (logging.Logger, optional): Logger instance for file and console output (default: None)

    Returns:
        tuple: (model, training_history) - Trained model and metrics history
    """

    def log(msg, level="info"):
        """Helper to log to both logger and print."""
        if logger:
            getattr(logger, level)(msg)
        else:
            print(msg)

    # Initialize metrics tracking
    training_history = {"train_loss": [], "val_loss": [], "train_f1": [], "val_f1": []}

    # Configure early stopping if patience is set
    if patience > 0:
        patience_counter = 0
        best_metric = float("-inf") if mode == "max" else float("inf")
        best_epoch = 0

    log(f"\nTraining for {epochs} epochs (patience={patience})...")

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
            accumulation_steps,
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
                log(
                    f"Epoch {epoch:3d}/{epochs} | "
                    f"Train Loss: {train_loss:.4f}, F1: {train_f1:.4f} | "
                    f"Val Loss: {val_loss:.4f}, F1: {val_f1:.4f}"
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
                log(f"  ✓ New best {evaluation_metric}: {best_metric:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    log(
                        f"\nEarly stopping at epoch {epoch} (no improvement for {patience} epochs)"
                    )
                    break

    # Restore best model weights if early stopping was used
    if restore_best_weights and patience > 0:
        model.load_state_dict(
            torch.load("models/" + experiment_name + "_best.pt", weights_only=True)
        )
        log(
            f"Restored best model from epoch {best_epoch} ({evaluation_metric}={best_metric:.4f})"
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
    Complete training pipeline for ResNet50ABMIL: load tiled data, train model, log metrics, save best model.

    NOTE: Data must be preprocessed first using preprocess_images() to generate .pt files.

    Args:
        hyperparams_dict: Dictionary containing training hyperparameters:
            - experiment_name (str): Name for the experiment (default: "resnet50_abmil")
            - data_dir (str): Directory with preprocessed .pt files (default: "data")
            - batch_size (int): Training batch size (default: 1, recommended for MIL)
            - val_split (float): Fraction for validation set (default: 0.2)
            - epochs (int): Maximum training epochs (default: 5)
            - lr (float): Learning rate (default: 1e-4)
            - weight_decay (float): Lion weight decay (default: 1e-4)
            - l1_lambda (float): L1 regularization coefficient (default: 0.0)
            - l2_lambda (float): L2 regularization coefficient (default: 0.0)
            - label_smoothing (float): Label smoothing factor for CrossEntropyLoss (default: 0.0)
            - patience (int): Early stopping patience, 0 to disable (default: 10)
            - evaluation_metric (str): Metric to monitor for early stopping (default: "val_f1")
            - seed (int): Random seed (default: 42)
            - verbose (int): Print frequency, 1 = every epoch (default: 1)
            - accumulation_steps (int): Gradient accumulation steps for simulating larger batches (default: 1)
            - use_chimera_loss (bool): Use chimera-aware loss function for fractional labels (default: False)

        model_params_dict: Dictionary containing ResNet50ABMIL constructor parameters:
            - num_classes (int): Number of output classes (default: 4)
            - attention_hidden_dim (int): Hidden dimension for attention (default: 256)
            - classifier_hidden_dim (int): Hidden dimension for classifier (default: 256)
            - dropout (float): Dropout rate (default: 0.25)
            - freeze_backbone (bool): Freeze ResNet50 backbone (default: True)
            - pretrained (bool): Use ImageNet pretrained weights (default: True)

    Returns:
        tuple: (trained_model, training_history, dataset_info)
    """
    # Set defaults for hyperparams_dict
    default_hyperparams = {
        "experiment_name": "resnet50_abmil",
        "data_dir": "data/train_data_clean",
        "batch_size": 1,  # MIL typically uses batch_size=1
        "val_split": 0.2,
        "epochs": 5,
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "l1_lambda": 0.0,
        "l2_lambda": 0.0,
        "label_smoothing": 0.0,
        "patience": 10,
        "evaluation_metric": "val_f1",
        "seed": 42,
        "verbose": 1,
        "accumulation_steps": 1,
    }
    if hyperparams_dict is None:
        hyperparams_dict = {}
    hyperparams = {**default_hyperparams, **hyperparams_dict}

    # Set defaults for model_params_dict (ResNet50ABMIL params)
    default_model_params = {
        "num_classes": 4,
        "attention_hidden_dim": 256,
        "classifier_hidden_dim": 256,
        "dropout": 0.25,
        "freeze_backbone": True,
        "pretrained": True,
    }
    if model_params_dict is None:
        model_params_dict = {}
    model_params = {**default_model_params, **model_params_dict}

    # Extract hyperparameters for convenience
    experiment_name = hyperparams["experiment_name"]
    data_dir = hyperparams["data_dir"]
    batch_size = hyperparams["batch_size"]
    val_split = hyperparams["val_split"]
    epochs = hyperparams["epochs"]
    lr = hyperparams["lr"]
    weight_decay = hyperparams["weight_decay"]
    l1_lambda = hyperparams["l1_lambda"]
    l2_lambda = hyperparams["l2_lambda"]
    label_smoothing = hyperparams["label_smoothing"]
    patience = hyperparams["patience"]
    evaluation_metric = hyperparams["evaluation_metric"]
    seed = hyperparams["seed"]
    verbose = hyperparams["verbose"]
    accumulation_steps = hyperparams["accumulation_steps"]
    use_class_weights = hyperparams.get("use_class_weights", False)
    use_chimera_loss = hyperparams.get("use_chimera_loss", False)

    # Set seeds for reproducibility
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Setup logger
    logger, log_file = setup_logger(experiment_name)
    logger.info("=" * 60)
    logger.info(f"EXPERIMENT: {experiment_name}")
    logger.info("=" * 60)
    logger.info(f"Log file: {log_file}")

    # Device setup
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info("Device: CUDA GPU")
        torch.cuda.empty_cache()
        gc.collect()
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("Device: Apple Silicon GPU (MPS)")
    else:
        device = torch.device("cpu")
        logger.info("Device: CPU")

    # Create models directory
    os.makedirs("models", exist_ok=True)

    # =========================================================================
    # 1. Load Tiled Data
    # =========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("DATA LOADING")
    logger.info("=" * 60)

    # Get augmentation setting from hyperparams (default: enabled)
    enable_augmentation = hyperparams.get("enable_augmentation", True)
    preload_in_memory = hyperparams.get("preload_in_memory", False)

    train_loader, val_loader, dataset_info = prepare_tiled_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        val_split=val_split,
        enable_augmentation=enable_augmentation,
        seed=seed,
        preload_in_memory=preload_in_memory,
    )

    logger.info(f"Train samples: {len(train_loader.dataset)}")
    logger.info(f"Val samples: {len(val_loader.dataset)}")
    logger.info(f"Augmentation: {dataset_info['augmentation']}")
    
    # Log class distribution and weights
    if "class_weights" in dataset_info:
        logger.info("\nClass weights (inverse frequency):")
        for idx, label in dataset_info['idx_to_label'].items():
            weight = dataset_info['class_weights'][idx].item()
            logger.info(f"  {label} (class {idx}): {weight:.4f}")

    # =========================================================================
    # 2. Create ResNet50ABMIL Model
    # =========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("MODEL INITIALIZATION")
    logger.info("=" * 60)

    # Build model config from model_params, adding experiment_name
    model_config = {
        "model_name": experiment_name,
        **model_params,
    }

    model = ResNet50ABMIL(model_config)
    model = model.to(device)

    # Count parameters (only trainable ones matter since backbone is frozen)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Architecture: ResNet50-ABMIL")
    logger.info(f"Total params: {total_params:,}")
    logger.info(f"Trainable params: {trainable_params:,}")
    logger.info(
        f"Backbone: {'Frozen' if model_params['freeze_backbone'] else 'Trainable'}"
    )

    # =========================================================================
    # 3. Setup Training Components
    # =========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("LOSS CRITERION")
    logger.info("=" * 60)
    
    # Setup loss criterion with optional class weights and chimera support
    class_weights_tensor = None
    
    if use_chimera_loss:
        # Use chimera-aware loss function (handles both regular and fractional labels)
        if not CHIMERA_LOSS_AVAILABLE:
            logger.warning("ChimeraCrossEntropyLoss not available - falling back to standard loss")
            logger.warning("Make sure chimera_loss_functions.py is in the project root")
            use_chimera_loss = False
        else:
            if use_class_weights and "class_weights" in dataset_info:
                class_weights_tensor = dataset_info["class_weights"].to(device)
                criterion = ChimeraCrossEntropyLoss(
                    weight=class_weights_tensor,
                    reduction='mean'
                )
                logger.info("Using ChimeraCrossEntropyLoss (with class weights)")
                logger.info(f"Class weights: {class_weights_tensor.cpu().numpy()}")
                logger.info("Note: Label smoothing not supported with chimera loss")
            else:
                criterion = ChimeraCrossEntropyLoss(reduction='mean')
                logger.info("Using ChimeraCrossEntropyLoss (no class weights)")
            logger.info("✓ Chimera loss enabled - supports fractional labels")
    
    if not use_chimera_loss:
        # Use standard loss function
        if use_class_weights and "class_weights" in dataset_info:
            class_weights_tensor = dataset_info["class_weights"].to(device)
            criterion = torch.nn.CrossEntropyLoss(
                weight=class_weights_tensor,
                label_smoothing=label_smoothing
            )
            logger.info("Using weighted CrossEntropyLoss")
            logger.info(f"Class weights: {class_weights_tensor.cpu().numpy()}")
            logger.info(f"Label smoothing: {label_smoothing}")
        else:
            criterion = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)
            logger.info("Using standard CrossEntropyLoss (no class weights)")
            logger.info(f"Label smoothing: {label_smoothing}")

    # Only optimize trainable parameters (attention + classifier)
    trainable_params_list = [p for p in model.parameters() if p.requires_grad]
    optimizer = Lion(
        trainable_params_list,
        lr=lr,
        weight_decay=weight_decay,
    )
    logger.info(f"Using Lion optimizer with lr={lr}, weight_decay={weight_decay}")
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    # TensorBoard writer
    use_tensorboard = hyperparams.get("use_tensorboard", True) and TENSORBOARD_AVAILABLE
    if use_tensorboard:
        writer = SummaryWriter(f"runs/{experiment_name}")
        logger.info(f"TensorBoard: runs/{experiment_name}")
    else:
        writer = None

    # =========================================================================
    # 4. Train Model
    # =========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING")
    logger.info("=" * 60)
    logger.info(f"Learning rate: {lr}")
    logger.info(f"Batch size: {batch_size} (grad accumulation: {accumulation_steps}x)")
    logger.info(f"Weight decay: {weight_decay}")
    logger.info(f"Label smoothing: {label_smoothing}")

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
        accumulation_steps=accumulation_steps,
        logger=logger,
    )

    # =========================================================================
    # 5. Final Summary
    # =========================================================================
    logger.info("\\n" + "=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 60)

    best_val_f1 = max(history["val_f1"])
    best_epoch = history["val_f1"].index(best_val_f1) + 1
    logger.info(f"Best Val F1: {best_val_f1:.4f} (epoch {best_epoch})")

    # Save the model using ResNet50ABMIL's save_checkpoint method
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
    logger.info(f"Model saved: {checkpoint_path}")
    logger.info(f"Log file: {log_file}")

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

    logger.info("=" * 60 + "\\n")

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
# Test Dataset for Inference
# =============================================================================


class TiledTestDataset(torch.utils.data.Dataset):
    """
    Test dataset for ResNet50ABMIL models.
    Returns tiled images for WSI processing.
    """

    def __init__(self, test_dir: str, tile_size: int = 224, half_step: bool = False):
        """
        Args:
            test_dir: Path to the folder containing test images
            tile_size: Size of each tile (default 224 for ResNet50)
            half_step: If True, use 50% overlap (stride=112)
        """
        import cv2

        self.test_dir = test_dir
        self.cv2 = cv2
        self.tile_size = tile_size
        self.stride = tile_size // 2 if half_step else tile_size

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
        tiles = self._extract_tiles(image)

        return tiles, filename

    def _extract_tiles(self, image):
        """Extract tiles from image and normalize."""
        h, w = image.shape[:2]

        # Pad image to be divisible by tile_size
        pad_h = (self.tile_size - h % self.tile_size) % self.tile_size
        pad_w = (self.tile_size - w % self.tile_size) % self.tile_size

        if pad_h > 0 or pad_w > 0:
            image = np.pad(
                image,
                ((0, pad_h), (0, pad_w), (0, 0)),
                mode="constant",
                constant_values=255,  # White padding
            )

        h, w = image.shape[:2]
        tiles = []

        for y in range(0, h - self.tile_size + 1, self.stride):
            for x in range(0, w - self.tile_size + 1, self.stride):
                tile = image[y : y + self.tile_size, x : x + self.tile_size]

                # Normalize to [0, 1]
                tile = tile.astype(np.float32) / 255.0

                # Convert to tensor (C, H, W)
                tile = torch.from_numpy(tile).permute(2, 0, 1)
                tiles.append(tile)

        # Stack into (N_tiles, 3, H, W)
        return (
            torch.stack(tiles)
            if tiles
            else torch.zeros(1, 3, self.tile_size, self.tile_size)
        )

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
# Inference Function for ResNet50ABMIL
# =============================================================================


def run_inference(
    checkpoint_path: str,
    test_dir: str = "data/test_data_preprocessed",
    output_csv: str = "predictions.csv",
    use_preprocessed: bool = True,
    tile_size: int = 224,
    half_step: bool = False,
    device: str = None,
):
    """
    Load a trained ResNet50ABMIL model and run inference on the test set.

    This function:
    1. Loads the ResNet50ABMIL model from a checkpoint
    2. Loads preprocessed .pt files (recommended) OR processes raw images on-the-fly
    3. Runs inference on all test images
    4. Saves predictions to a CSV file

    Args:
        checkpoint_path: Path to the saved model checkpoint (.pt file)
        test_dir: Path to preprocessed .pt files OR raw test images directory
        output_csv: Path to save the predictions CSV
        use_preprocessed: If True, load from .pt files; if False, process raw images (default: True)
        tile_size: Tile size for ResNet50 (default: 224, only used if use_preprocessed=False)
        half_step: Use overlapping tiles (default: False, only used if use_preprocessed=False)
        device: Device to use ('cuda', 'mps', or 'cpu', auto-detected if None)

    Returns:
        pandas DataFrame with predictions
    """
    import pandas as pd

    print("=" * 60)
    print("INFERENCE")
    print("=" * 60)

    # =========================================================================
    # 1. Setup Device
    # =========================================================================
    if device is None:
        # Auto-detect device
        if torch.backends.mps.is_available():
            device = torch.device("mps")
            print("MPS (GPU Apple Silicon) è disponibile. I tensori useranno la GPU.")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
            print("CUDA è disponibile. I tensori useranno la GPU.")
            torch.cuda.empty_cache()
            gc.collect()
            print(f"GPU memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB allocated")
        else:
            device = torch.device("cpu")
            print("Nessuna GPU disponibile. I tensori useranno la CPU.")
    else:
        # Use provided device
        device = torch.device(device)
        print(f"Using specified device: {device}")

    # =========================================================================
    # 2. Load Checkpoint
    # =========================================================================
    print(f"\nLoading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    print("Loading ResNet50ABMIL model...")
    model = ResNet50ABMIL(checkpoint["config"])
    model.attention.load_state_dict(checkpoint["attention_state_dict"])
    model.classifier.load_state_dict(checkpoint["classifier_state_dict"])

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
    # 3. Load Preprocessed Test Data
    # =========================================================================
    print(f"\nLoading preprocessed test data from: {test_dir}")
    
    # Get all .pt files
    pt_files = sorted([f for f in os.listdir(test_dir) if f.endswith('.pt')])
    
    if len(pt_files) == 0:
        raise FileNotFoundError(
            f"No .pt files found in {test_dir}. "
            "Please run test data preprocessing first using preprocess_images()"
        )
    
    print(f"Found {len(pt_files)} preprocessed test samples")
    
    # =========================================================================
    # 4. Run Inference
    # =========================================================================
    all_filenames = []
    all_predictions = []
    
    # Process each .pt file
    with torch.no_grad():
        from tqdm import tqdm
        for pt_file in tqdm(pt_files, desc="Running inference"):
            # Load preprocessed tiles
            pt_path = os.path.join(test_dir, pt_file)
            data = torch.load(pt_path, weights_only=False)
            
            # Handle both old format (tensor) and new format (dict)
            if isinstance(data, dict):
                tiles = data["tiles"]  # (N_tiles, 3, 224, 224)
            else:
                tiles = data
            
            tiles = tiles.to(device)
            
            # Forward pass (single bag)
            logits, _ = model.forward_single(tiles)
            pred = logits.argmax(dim=-1).cpu().item()
            
            # Extract original filename (remove .pt, add back original extension)
            base_name = os.path.splitext(pt_file)[0]
            # Assume original was .png (match what's expected in submission)
            original_filename = f"{base_name}.png"
            
            all_filenames.append(original_filename)
            all_predictions.append(pred)

    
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
