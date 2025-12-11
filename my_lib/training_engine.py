import os
import gc
import copy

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
from my_lib.model import ResNet18, EfficientNetBN
from my_lib.utils import log_metrics_to_tensorboard


def _compute_class_weights(train_loader, device):
    """Compute class-balanced weights from the training subset."""
    from collections import Counter

    subset = train_loader.dataset
    underlying_dataset = subset.dataset
    train_indices = subset.indices

    if hasattr(underlying_dataset, "targets"):
        train_targets = [underlying_dataset.targets[i] for i in train_indices]
    elif hasattr(underlying_dataset, "labels"):
        train_targets = [underlying_dataset.labels[i] for i in train_indices]
    else:
        raise AttributeError("Dataset must have 'targets' or 'labels' attribute")

    class_counts = Counter(train_targets)
    num_classes = len(class_counts)
    total_samples = sum(class_counts.values())
    weights = [total_samples / (num_classes * class_counts[i]) for i in range(num_classes)]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def _mixup_batch(inputs, targets, alpha):
    """Apply MixUp augmentation to a batch.

    Returns mixed inputs and paired targets (y_a, y_b, lam) to compute
    lam * CE(logits, y_a) + (1 - lam) * CE(logits, y_b).
    """
    if alpha <= 0:
        return inputs, targets, targets, 1.0

    lam = np.random.beta(alpha, alpha)
    batch_size = inputs.size(0)
    index = torch.randperm(batch_size, device=inputs.device)
    mixed_inputs = lam * inputs + (1 - lam) * inputs[index]
    targets_a, targets_b = targets, targets[index]
    return mixed_inputs, targets_a, targets_b, lam


def _cutmix_batch(inputs, targets, alpha):
    """Apply CutMix augmentation to a batch.
    
    Returns mixed inputs and paired targets (y_a, y_b, lam) similar to MixUp.
    """
    if alpha <= 0:
        return inputs, targets, targets, 1.0
    
    lam = np.random.beta(alpha, alpha)
    batch_size = inputs.size(0)
    index = torch.randperm(batch_size, device=inputs.device)
    
    # Generate random box
    _, _, H, W = inputs.size()
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    
    # Uniform random center
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    
    # Apply cutmix
    mixed_inputs = inputs.clone()
    mixed_inputs[:, :, bby1:bby2, bbx1:bbx2] = inputs[index, :, bby1:bby2, bbx1:bbx2]
    
    # Adjust lambda to exactly match pixel ratio
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
    
    targets_a, targets_b = targets, targets[index]
    return mixed_inputs, targets_a, targets_b, lam


def train_one_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    scaler,
    device,
    l1_lambda=0,
    l2_lambda=0,
    mixup_alpha=0.0,
    cutmix_alpha=0.0,
    grad_clip=None,
    ema_model=None,
    ema_decay=0.999,
    grad_accumulation_steps=1,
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
        original_targets = targets  # keep for metrics

        # Apply MixUp or CutMix randomly (if enabled)
        if mixup_alpha > 0 and cutmix_alpha > 0:
            # Randomly choose between mixup and cutmix
            if np.random.rand() > 0.5:
                inputs, targets_a, targets_b, lam = _mixup_batch(inputs, targets, mixup_alpha)
            else:
                inputs, targets_a, targets_b, lam = _cutmix_batch(inputs, targets, cutmix_alpha)
        elif mixup_alpha > 0:
            inputs, targets_a, targets_b, lam = _mixup_batch(inputs, targets, mixup_alpha)
        elif cutmix_alpha > 0:
            inputs, targets_a, targets_b, lam = _cutmix_batch(inputs, targets, cutmix_alpha)
        else:
            targets_a, targets_b, lam = targets, targets, 1.0

        # Clear gradients from previous step (only at start of accumulation)
        if batch_idx % grad_accumulation_steps == 0:
            optimizer.zero_grad(set_to_none=True)

        # Forward pass with mixed precision (if CUDA available)
        with torch.amp.autocast(
            device_type=device.type, enabled=(device.type == "cuda")
        ):
            logits = model(inputs)
            if mixup_alpha > 0 or cutmix_alpha > 0:
                base_loss_tensor = lam * criterion(logits, targets_a) + (1 - lam) * criterion(logits, targets_b)
            else:
                base_loss_tensor = criterion(logits, targets)
            
            # Store base loss for metrics (without regularization) BEFORE scaling
            base_loss = base_loss_tensor.item()
            
            # Compute regularization BEFORE loss scaling
            reg_loss = 0.0
            if l1_lambda > 0 or l2_lambda > 0:
                l1_norm = sum(p.abs().sum() for p in model.parameters())
                l2_norm = sum(p.pow(2).sum() for p in model.parameters())
                reg_loss = (l1_lambda * l1_norm + l2_lambda * l2_norm)
            
            # Combine and scale for gradient accumulation
            total_loss = base_loss_tensor + reg_loss
            loss = total_loss / grad_accumulation_steps

        # Backward pass with gradient scaling
        scaler.scale(loss).backward()

        # Only step optimizer after accumulating gradients
        if (batch_idx + 1) % grad_accumulation_steps == 0 or (batch_idx + 1) == len(train_loader):
            # Optional gradient clipping (unscaled to avoid amp issues)
            if grad_clip is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            scaler.step(optimizer)
            scaler.update()

        # EMA update (keeps a shadow model for smoother eval)
        if ema_model is not None:
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.data.mul_(ema_decay).add_(p.detach().data, alpha=1 - ema_decay)
                for b_ema, b in zip(ema_model.buffers(), model.buffers()):
                    b_ema.copy_(b)

        # Accumulate metrics (using base loss without regularization for fair comparison)
        running_loss += base_loss * inputs.size(0)
        predictions = logits.argmax(dim=1)
        all_predictions.append(predictions.cpu().numpy())
        all_targets.append(original_targets.cpu().numpy())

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
    epoch_f1 = f1_score(
        np.concatenate(all_targets), np.concatenate(all_predictions), average="weighted"
    )

    return epoch_loss, epoch_f1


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
    scheduler=None,
    mixup_alpha=0.0,
    cutmix_alpha=0.0,
    grad_clip=None,
    use_ema=False,
    ema_decay=0.999,
    grad_accumulation_steps=1,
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

    # Ensure model directory exists before any save
    os.makedirs("models", exist_ok=True)

    # Configure early stopping if patience is set
    if patience > 0:
        patience_counter = 0
        best_metric = float("-inf") if mode == "max" else float("inf")
        best_epoch = 0

    print(f"Training {epochs} epochs...")

    # Optional EMA model for smoother evaluation
    ema_model = copy.deepcopy(model) if use_ema else None
    if ema_model is not None:
        for p in ema_model.parameters():
            p.requires_grad_(False)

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
            mixup_alpha,
            cutmix_alpha,
            grad_clip,
            ema_model,
            ema_decay,
            grad_accumulation_steps,
        )

        # Evaluate model on validation data without updating weights
        model_for_eval = ema_model if ema_model is not None else model
        val_loss, val_f1 = validate_one_epoch(model_for_eval, val_loader, criterion, device)

        # Scheduler step (epoch-level)
        if scheduler is not None:
            scheduler.step()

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
                # Save state dict for quick restore during training (use EMA weights if enabled)
                model_to_save = ema_model if ema_model is not None else model
                torch.save(model_to_save.state_dict(), "models/" + experiment_name + "_best.pt")
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping triggered after {epoch} epochs.")
                    break

    # Restore best model weights if early stopping was used
    if restore_best_weights and patience > 0:
        best_model_path = "models/" + experiment_name + "_best.pt"
        if os.path.exists(best_model_path):
            model.load_state_dict(
                torch.load(best_model_path, weights_only=True)
            )
            print(
                f"Best model restored from epoch {best_epoch} with {evaluation_metric} {best_metric:.4f}"
            )
        else:
            print(f"Warning: Best model file not found at {best_model_path}. Using final model.")

    # If EMA was used, ensure returned model carries EMA weights
    if use_ema and ema_model is not None:
        model.load_state_dict(ema_model.state_dict())

    # Close TensorBoard writer
    if writer is not None:
        writer.close()

    return model, training_history


def train_two_phase(hyperparams_dict, model_params_dict):
    """
    Two-phase fine-tuning: (1) train head, (2) full fine-tuning.
    """
    import copy
    # --- 1. Data Configuration ---
    default_hyperparams = {
        "experiment_name": "resnet18_baseline",
        "data_dir": "data",
        "classification_json": "manual_fix_classification_report.json",
        "img_size": 352,
        "batch_size": 24,
        "val_split": 0.2,
        "caccola_prob": 0.2,
        "epochs": 60,
        "warmup_epochs": 5,
        "lr": 3e-4,
        "weight_decay": 2e-4,
        "l1_lambda": 0.0,
        "l2_lambda": 0.0,
        "patience": 10,
        "evaluation_metric": "val_f1",
        "seed": 42,
        "verbose": 1,
        "stain_normalization": None,
        # New Flags with defaults
        "use_preprocessing": True, 
        "use_augmentation": True,
        "local": True,
        # ... other defaults
        "label_smoothing": 0.02,
        "mixup_alpha": 0.0,
        "cutmix_alpha": 0.0,
        "grad_clip": 1.0,
        "use_ema": False,
        "ema_decay": 0.999,
        "use_weighted_sampler": False,
        "persist_preprocessed": False,
        "grad_accumulation_steps": 1,
        "scheduler": "cosine",
        "scheduler_t0": 10,
        "scheduler_t_mult": 2,
        "scheduler_eta_min": 1e-6,
        "head_epochs": 5, 
    }
    if hyperparams_dict is None:
        hyperparams_dict = {}
    hyperparams = {**default_hyperparams, **hyperparams_dict}

    # ... [Keep model_params logic the same] ...
    default_model_params = {
        "model_name": "resnet18",
        "num_classes": 4,
        "pretrained": True,
        "freeze_backbone": False,
        "dropout": 0.0,
        "model_variant": "efficientnet-b0",
        "spatial_dims": 2,
    }
    if model_params_dict is None:
        model_params_dict = {}
    model_params = {**default_model_params, **model_params_dict}

    # Extract params
    experiment_name = hyperparams["experiment_name"]
    data_dir = hyperparams["data_dir"]
    classification_json = hyperparams["classification_json"]
    img_size = hyperparams["img_size"]
    batch_size = hyperparams["batch_size"]
    val_split = hyperparams["val_split"]
    caccola_prob = hyperparams["caccola_prob"]
    seed = hyperparams["seed"]
    stain_normalization = hyperparams["stain_normalization"]
    
    # Extract new flags
    use_preprocessing = hyperparams["use_preprocessing"]
    use_augmentation = hyperparams["use_augmentation"]
    
    use_weighted_sampler = hyperparams["use_weighted_sampler"]
    lr = hyperparams["lr"]
    weight_decay = hyperparams["weight_decay"]
    label_smoothing = hyperparams.get("label_smoothing", 0.0)
    warmup_epochs = hyperparams.get("warmup_epochs", 0)
    mixup_alpha = hyperparams.get("mixup_alpha", 0.0)
    cutmix_alpha = hyperparams.get("cutmix_alpha", 0.0)
    grad_clip = hyperparams.get("grad_clip", None)
    use_ema = hyperparams.get("use_ema", False)
    ema_decay = hyperparams.get("ema_decay", 0.999)
    grad_accumulation_steps = hyperparams.get("grad_accumulation_steps", 1)
    scheduler_type = hyperparams.get("scheduler", "cosine")
    scheduler_t0 = hyperparams.get("scheduler_t0", 10)
    scheduler_t_mult = hyperparams.get("scheduler_t_mult", 2)
    scheduler_eta_min = hyperparams.get("scheduler_eta_min", 1e-6)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    # Pass the flags to prepare_dataloaders
    train_loader, val_loader, dataset_info = prepare_dataloaders(
        data_dir=data_dir,
        classification_json=classification_json,
        img_size=img_size,
        batch_size=batch_size,
        val_split=val_split,
        exclude_shreks=True,
        seed=seed,
        caccola_prob=caccola_prob,
        stain_normalization=stain_normalization,
        use_weighted_sampler=use_weighted_sampler,
        persist_preprocessed=hyperparams.get("persist_preprocessed", False),
        # New flags
        use_preprocessing=use_preprocessing,
        use_augmentation=use_augmentation
    )

    # --- 2. Model (Rest of the function remains identical) ---
    model_config = {"model_name": experiment_name, **model_params}
    model_name = model_params.get("model_name", "resnet18").lower()
    if model_name == "resnet18":
        model = ResNet18(model_config)
    elif model_name == "efficientnet":
        model = EfficientNetBN(model_config)
    else:
        raise ValueError(f"Unknown model_name: {model_name}")
    model = model.to(device)

    # --- 3. Phase 1: Train head only ---
    for param in getattr(model, "backbone").parameters():
        param.requires_grad = False
    
    if hasattr(model.backbone, "fc"):
        for param in model.backbone.fc.parameters():
            param.requires_grad = True
    elif hasattr(model.backbone, "_fc"):
        for param in model.backbone._fc.parameters():
            param.requires_grad = True

    optimizer1 = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    scaler1 = torch.amp.GradScaler(enabled=(device.type == "cuda"))
    criterion1 = torch.nn.CrossEntropyLoss(
        label_smoothing=label_smoothing,
        weight=_compute_class_weights(train_loader, device),
    )
    
    patience1 = 3 if hyperparams.get("patience", 5) > 3 else hyperparams.get("patience", 5)
    epochs1 = int(hyperparams.get("head_epochs", 5))
    epochs1 = max(1, epochs1)
    
    print("\nPHASE 1: Training classifier head only...")
    model1, history1 = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs1,
        criterion=criterion1,
        optimizer=optimizer1,
        scaler=scaler1,
        device=device,
        patience=patience1,
        evaluation_metric="val_f1",
        mode="max",
        restore_best_weights=True,
        verbose=hyperparams.get("verbose", 1),
        experiment_name=experiment_name+"_phase1",
        scheduler=None,
        mixup_alpha=mixup_alpha,
        cutmix_alpha=cutmix_alpha,
        grad_clip=grad_clip,
        use_ema=use_ema,
        ema_decay=ema_decay,
        grad_accumulation_steps=grad_accumulation_steps,
    )
    
    best_state_dict = copy.deepcopy(model1.state_dict())
    
    # --- 4. Phase 2: Full fine-tuning ---
    for param in getattr(model, "backbone").parameters():
        param.requires_grad = True
        
    optimizer2 = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    scaler2 = torch.amp.GradScaler(enabled=(device.type == "cuda"))
    criterion2 = torch.nn.CrossEntropyLoss(
        label_smoothing=label_smoothing,
        weight=_compute_class_weights(train_loader, device),
    )

    total_epochs = hyperparams.get("epochs", 60)
    remaining_epochs = max(1, total_epochs - epochs1)

    # Scheduler setup
    if scheduler_type == "cosine_restart":
        if warmup_epochs > 0:
            warmup_sched = torch.optim.lr_scheduler.LinearLR(
                optimizer2, start_factor=1e-3, total_iters=warmup_epochs
            )
            cosine_restart_sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer2, T_0=scheduler_t0, T_mult=scheduler_t_mult, eta_min=scheduler_eta_min
            )
            scheduler2 = torch.optim.lr_scheduler.SequentialLR(
                optimizer2, schedulers=[warmup_sched, cosine_restart_sched], milestones=[warmup_epochs]
            )
        else:
            scheduler2 = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer2, T_0=scheduler_t0, T_mult=scheduler_t_mult, eta_min=scheduler_eta_min
            )
    else:
        cosine_epochs = max(1, remaining_epochs - max(0, warmup_epochs))
        if warmup_epochs > 0:
            warmup_sched = torch.optim.lr_scheduler.LinearLR(
                optimizer2, start_factor=1e-3, total_iters=warmup_epochs
            )
            cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer2, T_max=cosine_epochs, eta_min=scheduler_eta_min
            )
            scheduler2 = torch.optim.lr_scheduler.SequentialLR(
                optimizer2, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_epochs]
            )
        else:
            scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer2, T_max=cosine_epochs, eta_min=scheduler_eta_min
            )
            
    model.load_state_dict(best_state_dict)
    print("\nPHASE 2: Full fine-tuning...")
    model2, history2 = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=remaining_epochs,
        criterion=criterion2,
        optimizer=optimizer2,
        scaler=scaler2,
        device=device,
        patience=hyperparams.get("patience", 10),
        evaluation_metric="val_f1",
        mode="max",
        restore_best_weights=True,
        verbose=hyperparams.get("verbose", 1),
        experiment_name=experiment_name+"_phase2",
        scheduler=scheduler2,
        mixup_alpha=mixup_alpha,
        cutmix_alpha=cutmix_alpha,
        grad_clip=grad_clip,
        use_ema=use_ema,
        ema_decay=ema_decay,
        grad_accumulation_steps=grad_accumulation_steps,
    )
    
    history = {k: history1[k] + history2[k] for k in history1}
    best_val_f1 = max(history["val_f1"])
    best_epoch = history["val_f1"].index(best_val_f1) + 1
    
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
    print(f"Final best model saved to: {checkpoint_path}")
    return model, history, dataset_info

def run_experiment(
    hyperparams_dict: dict = None,
    model_params_dict: dict = None,
):
    """
    Complete training pipeline for ResNet18: load data, train model, log metrics, save best model.
    """
    # Set defaults for hyperparams_dict
    default_hyperparams = {
        "experiment_name": "resnet18_baseline",
        "data_dir": "data",
        "classification_json": "manual_fix_classification_report.json",
        "img_size": 352,
        "batch_size": 24,
        "val_split": 0.2,
        "caccola_prob": 0.2,
        "epochs": 60,
        "warmup_epochs": 5,
        "lr": 3e-4,
        "weight_decay": 1e-4,
        "l1_lambda": 0.0,
        "l2_lambda": 0.0,
        "patience": 10,
        "evaluation_metric": "val_f1",
        "seed": 42,
        "verbose": 1,
        "stain_normalization": None,
        "local": True,
        # New Flags Defaults
        "use_preprocessing": True,
        "use_augmentation": True,
        # ...
        "use_self_cleaning": False,
        "self_cleaning_models": 3,
        "self_cleaning_folder": "self_cleaning_predictions",
        "label_smoothing": 0.05,
        "mixup_alpha": 0.2,
        "grad_clip": 1.0,
        "use_ema": True,
        "ema_decay": 0.999,
        "use_weighted_sampler": False,
        "persist_preprocessed": False,
    }
    if hyperparams_dict is None:
        hyperparams_dict = {}
    hyperparams = {**default_hyperparams, **hyperparams_dict}

    # Set defaults for model_params_dict
    default_model_params = {
        "model_name": "resnet18",
        "num_classes": 4,
        "pretrained": True,
        "freeze_backbone": False,
        "dropout": 0.0,
        "model_variant": "efficientnet-b0",
        "spatial_dims": 2,
    }
    if model_params_dict is None:
        model_params_dict = {}
    model_params = {**default_model_params, **model_params_dict}

    # Extract hyperparameters
    experiment_name = hyperparams["experiment_name"]
    data_dir = hyperparams["data_dir"]
    classification_json = hyperparams["classification_json"]
    img_size = hyperparams["img_size"]
    batch_size = hyperparams["batch_size"]
    val_split = hyperparams["val_split"]
    caccola_prob = hyperparams["caccola_prob"]
    epochs = hyperparams["epochs"]
    warmup_epochs = hyperparams.get("warmup_epochs", 0)
    lr = hyperparams["lr"]
    weight_decay = hyperparams["weight_decay"]
    l1_lambda = hyperparams["l1_lambda"]
    l2_lambda = hyperparams["l2_lambda"]
    patience = hyperparams["patience"]
    evaluation_metric = hyperparams["evaluation_metric"]
    seed = hyperparams["seed"]
    verbose = hyperparams["verbose"]
    stain_normalization = hyperparams["stain_normalization"]
    
    # Extract flags
    use_preprocessing = hyperparams["use_preprocessing"]
    use_augmentation = hyperparams["use_augmentation"]
    # For compatibility: if local is in dict, it might be used by internal logic if not overridden by use_preprocessing
    local = hyperparams.get("local", True)

    label_smoothing = hyperparams.get("label_smoothing", 0.0)
    mixup_alpha = hyperparams.get("mixup_alpha", 0.0)
    grad_clip = hyperparams.get("grad_clip", None)
    use_ema = hyperparams.get("use_ema", False)
    ema_decay = hyperparams.get("ema_decay", 0.999)
    use_weighted_sampler = hyperparams.get("use_weighted_sampler", False)

    # Set seeds
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("MPS (GPU Apple Silicon) è disponibile. I tensori useranno la GPU.")
    else:
        device = torch.device("cpu")
        print("Nessuna GPU disponibile. I tensori useranno la CPU.")
        os.makedirs("models", exist_ok=True)

    # =========================================================================
    # 1. Load Data
    # =========================================================================
    print("\n" + "=" * 60)
    print("LOADING DATA")
    print("=" * 60)
    
    if stain_normalization:
        if use_preprocessing:
            print(f"[Preprocessing] Using {stain_normalization.upper()} stain normalization (on-the-fly, CPU)")
        else:
            print(f"[Preprocessing] Expected preprocessed data in _preprocessed folder (stain norm disabled on-the-fly)")

    train_loader, val_loader, dataset_info = prepare_dataloaders(
        data_dir=data_dir,
        classification_json=classification_json,
        img_size=img_size,
        batch_size=batch_size,
        val_split=val_split,
        exclude_shreks=True,
        seed=seed,
        caccola_prob=caccola_prob,
        stain_normalization=stain_normalization,
        use_weighted_sampler=use_weighted_sampler,
        persist_preprocessed=hyperparams.get("persist_preprocessed", False),
        # New flags
        use_preprocessing=use_preprocessing,
        use_augmentation=use_augmentation
    )

    # =========================================================================
    # 2. Create Model
    # =========================================================================
    print("\n" + "=" * 60)
    print("CREATING MODEL")
    print("=" * 60)

    model_config = {
        "model_name": experiment_name,
        **model_params,
    }

    model_name = model_params.get("model_name", "resnet18").lower()
    if model_name == "resnet18":
        model = ResNet18(model_config)
        model_display_name = "ResNet18"
    elif model_name == "efficientnet":
        model = EfficientNetBN(model_config)
        variant = model_params.get("model_variant", "efficientnet-b0")
        model_display_name = f"EfficientNet ({variant})"
    else:
        raise ValueError(f"Unknown model_name: {model_name}. Choose 'resnet18' or 'efficientnet'")
    
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {model_display_name}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # =========================================================================
    # 3. Setup Training Components
    # =========================================================================
    from collections import Counter
    subset = train_loader.dataset
    underlying_dataset = subset.dataset
    train_indices = subset.indices
    
    if hasattr(underlying_dataset, 'targets'):
        train_targets = [underlying_dataset.targets[i] for i in train_indices]
    elif hasattr(underlying_dataset, 'labels'):
        train_targets = [underlying_dataset.labels[i] for i in train_indices]
    else:
        raise AttributeError("Dataset must have 'targets' or 'labels' attribute")
    
    class_counts = Counter(train_targets)
    num_classes = len(class_counts)
    total_samples = sum(class_counts.values())
    class_weights = torch.tensor([total_samples / (num_classes * class_counts[i]) for i in range(num_classes)], dtype=torch.float32).to(device)
    
    print(f"Class weights (for balancing): {class_weights.tolist()}")
    criterion = torch.nn.CrossEntropyLoss(
        weight=class_weights, label_smoothing=label_smoothing
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    scheduler_type = hyperparams.get("scheduler", "cosine")
    
    if scheduler_type == "cosine_restart":
        T_0 = hyperparams.get("scheduler_t0", 10)
        T_mult = hyperparams.get("scheduler_t_mult", 2)
        eta_min = hyperparams.get("scheduler_eta_min", 1e-6)
        
        if warmup_epochs > 0:
            warmup_sched = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=1e-3, total_iters=warmup_epochs
            )
            cosine_restart_sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, T_0=T_0, T_mult=T_mult, eta_min=eta_min
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[warmup_sched, cosine_restart_sched], milestones=[warmup_epochs]
            )
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, T_0=T_0, T_mult=T_mult, eta_min=eta_min
            )
    else:
        cosine_epochs = max(1, epochs - warmup_epochs)
        if warmup_epochs > 0:
            warmup_sched = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=1e-3, total_iters=warmup_epochs
            )
            cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=cosine_epochs, eta_min=0.0
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_epochs]
            )
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=cosine_epochs, eta_min=0.0
            )

    use_tensorboard = hyperparams.get("use_tensorboard", True) and TENSORBOARD_AVAILABLE
    if use_tensorboard:
        writer = SummaryWriter(f"runs/{experiment_name}")
    else:
        writer = None

    # =========================================================================
    # 4. Train Model or Run Self-Cleaning
    # =========================================================================
    use_self_cleaning = hyperparams.get("use_self_cleaning", False)
    self_cleaning_models = hyperparams.get("self_cleaning_models", 3)
    self_cleaning_folder = hyperparams.get("self_cleaning_folder", "self_cleaning_predictions")

    if use_self_cleaning:
        print("\n" + "=" * 60)
        print("SEMI-SUPERVISED SELF-CLEANING MODE")
        print("=" * 60)
        
        def model_factory():
            if model_name == "resnet18":
                return ResNet18(model_config)
            elif model_name == "efficientnet":
                return EfficientNetBN(model_config)
            else:
                raise ValueError(f"Unknown model_name: {model_name}")
        
        model, history = semi_supervised_self_cleaning(
            model_factory,
            train_loader,
            val_loader,
            device,
            num_models=self_cleaning_models,
            output_folder=self_cleaning_folder,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            l1_lambda=l1_lambda,
            l2_lambda=l2_lambda,
        )
        
        print("\n" + "=" * 60)
        print("SELF-CLEANING TRAINING COMPLETE")
        print("=" * 60)

        best_val_f1 = max(history["val_f1"])
        best_epoch = history["val_f1"].index(best_val_f1) + 1
        print(f"Best Overall Val F1: {best_val_f1:.4f} (epoch {best_epoch})")

        model.save_checkpoint(f"models/{experiment_name}_best_overall.pth")
        print(f"Best overall model saved to: models/{experiment_name}_best_overall.pth")
        print("=" * 60)
        
        return model, history, dataset_info
    else:
        print("\n" + "=" * 60)
        print("TWO-PHASE TRAINING")
        print("=" * 60)
        model, history, dataset_info = train_two_phase(hyperparams, model_params)

    # =========================================================================
    # 5. Final Summary
    # =========================================================================
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)

    best_val_f1 = max(history["val_f1"])
    best_epoch = history["val_f1"].index(best_val_f1) + 1

    preproc_meta = {
        "stain_normalization": hyperparams.get("stain_normalization"),
        # We capture the final decision made by prepare_dataloaders
        "use_preprocessing": use_preprocessing,
        "local": dataset_info.get("local", local), 
        "img_size": img_size,
        "mean": dataset_info.get("mean"),
        "std": dataset_info.get("std"),
        "stain_applied_offline": dataset_info.get("stain_applied_offline", False),
        "persist_preprocessed": hyperparams.get("persist_preprocessed", False),
    }
    print(f"Best Val F1: {best_val_f1:.4f} (epoch {best_epoch})")

    checkpoint_path = f"models/{experiment_name}_checkpoint.pt"
    model.save_checkpoint(
        checkpoint_path,
        extra_stats={
            "history": history,
            "best_val_f1": best_val_f1,
            "best_epoch": best_epoch,
            "idx_to_label": dataset_info["idx_to_label"],
            "label_to_idx": dataset_info["label_to_idx"],
            "preproc": preproc_meta,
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


def _save_top20_test_logits(
    model,
    test_dir: str,
    experiment_name: str,
    val_f1: float,
    img_size: int,
    batch_size: int,
    device,
    top_k: int = 20,
    output_folder: str = "best_20_logits",
    preproc_meta: dict | None = None,
):
    """
    Save test set logits if the model is among the top-K best models.
    
    Keeps only the top-K models based on validation F1 score, automatically
    removing worse-performing models to maintain the limit.
    
    Args:
        model: Trained model to generate predictions
        test_dir: Directory containing test images
        experiment_name: Name of the experiment/model architecture
        val_f1: Validation F1 score achieved by this model
        img_size: Image size for preprocessing
        batch_size: Batch size for inference
        device: torch.device for computation
        top_k: Maximum number of best models to keep (default: 20)
        output_folder: Folder to save logits (default: "best_20_logits")
    
    Returns:
        None (logits saved to disk if model qualifies)
    """
    import glob
    import re
    
    os.makedirs(output_folder, exist_ok=True)
    
    # Generate filename for this model
    filename = f"{experiment_name}_f1_{val_f1:.4f}.npy"
    filepath = os.path.join(output_folder, filename)
    
    # Get all existing logit files in the folder
    existing_files = glob.glob(os.path.join(output_folder, "*.npy"))
    
    # Extract F1 scores from filenames
    file_scores = []
    for file in existing_files:
        basename = os.path.basename(file)
        # Match pattern: anything_f1_0.1234.npy
        match = re.search(r'_f1_(\d+\.\d+)\.npy$', basename)
        if match:
            score = float(match.group(1))
            file_scores.append((file, score))
    
    # Sort by F1 score (descending)
    file_scores.sort(key=lambda x: x[1], reverse=True)
    
    # Check if current model should be saved
    should_save = False
    if len(file_scores) < top_k:
        # Not yet at capacity, always save
        should_save = True
    elif val_f1 > file_scores[-1][1]:
        # Better than the worst model in top-K
        should_save = True
        # Remove the worst model
        worst_file = file_scores[-1][0]
        os.remove(worst_file)
        print(f"[Top-{top_k}] Removed worse model: {os.path.basename(worst_file)} (F1: {file_scores[-1][1]:.4f})")
    
    if should_save:
        print(f"[Top-{top_k}] Generating test logits for ensemble learning...")
        
        # Load test data
        from my_lib.data_module import get_val_transforms
        from torch.utils.data import Dataset, DataLoader
        from PIL import Image
        
        class TestDataset(Dataset):
            def __init__(self, test_dir, transform=None):
                self.test_dir = test_dir
                self.transform = transform
                self.image_files = sorted([
                    f for f in os.listdir(test_dir)
                    if f.lower().endswith(('.png', '.jpg', '.jpeg'))
                ])
            
            def __len__(self):
                return len(self.image_files)
            
            def __getitem__(self, idx):
                img_path = os.path.join(self.test_dir, self.image_files[idx])
                image = np.array(Image.open(img_path).convert('RGB'))
                if self.transform:
                    transformed = self.transform(image=image)
                    image = transformed['image']
                return image
        
        # Create test dataloader
        # Try to match training preprocessing if available in checkpoint stats
        preproc = preproc_meta or {}

        effective_mean = preproc.get("mean")
        effective_std = preproc.get("std")
        effective_stain = preproc.get("stain_normalization")
        apply_local = preproc.get("local", False)

        # If data was normalized offline during training, avoid double stain normalization
        if preproc.get("stain_applied_offline", False):
            effective_stain = None
            apply_local = False

        test_transform = get_val_transforms(
            img_size=img_size,
            mean=effective_mean,
            std=effective_std,
            stain_normalization=effective_stain,
            local=apply_local,
        )
        test_dataset = TestDataset(test_dir, transform=test_transform)
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True
        )
        
        # Generate logits
        model.eval()
        model.to(device)
        all_logits = []
        
        with torch.no_grad():
            for inputs in test_loader:
                inputs = inputs.to(device)
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    logits = model(inputs)
                all_logits.append(logits.cpu().numpy())
        
        # Save logits
        logits_array = np.concatenate(all_logits, axis=0)
        np.save(filepath, logits_array)
        
        print(f"[Top-{top_k}] Saved test logits: {filename} (shape: {logits_array.shape})")
        print(f"[Top-{top_k}] Current rank: {len([f for f, s in file_scores if s >= val_f1]) + 1}/{len(file_scores) + 1}")
    else:
        print(f"[Top-{top_k}] Model (F1: {val_f1:.4f}) did not qualify for top-{top_k} (threshold: {file_scores[-1][1]:.4f})")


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


# =============================================================================
# Inference Function
# =============================================================================

def run_inference(
    checkpoint_path: str,
    test_dir: str = "data/test_data",
    output_csv: str = "predictions.csv",
    img_size: int = 224,
    batch_size: int = 32,
    device: str = None,
    stain_normalization: str = None,
    local: bool = False,
    use_xgboost: bool = False,
    xgboost_model_path: str = None,
    use_preprocessing: bool = True,
):
    """
    Load a trained model and run inference on the test set.
    Automatically switches to preprocessed data directory if use_preprocessing is False.
    """
    import pandas as pd
    import os
    from my_lib.data_module import get_val_transforms, TestDataset

    print("=" * 60)
    print("INFERENCE")
    print("=" * 60)
    print(f"Mode: {'Hybrid (CNN + XGBoost)' if use_xgboost else 'Standard (CNN Only)'}")

    # --- 0. INTELLIGENT DIRECTORY SWITCHING ---
    # Se il preprocessing è disattivato, cerchiamo di usare i dati già processati su disco.
    if not use_preprocessing:
        # Percorso originale (es. "data/test_data")
        original_test_dir = test_dir
        
        # Costruiamo i possibili percorsi processati
        # 1. Standard generato da data_module ("data_preprocessed")
        path_opt1 = test_dir.replace("data", "data_preprocessed", 1)
        # 2. Alternativa comune ("preprocessed_data")
        path_opt2 = test_dir.replace("data", "preprocessed_data", 1)
        
        if os.path.exists(path_opt1):
            test_dir = path_opt1
            print(f"[Inference] use_preprocessing=False -> Auto-switched to: '{test_dir}'")
            # Disattiva operazioni on-the-fly poiché i dati sono già pronti
            local = False
            stain_normalization = None 
        elif os.path.exists(path_opt2):
            test_dir = path_opt2
            print(f"[Inference] use_preprocessing=False -> Auto-switched to: '{test_dir}'")
            local = False
            stain_normalization = None
        else:
            print(f"[Inference] WARNING: use_preprocessing=False but no preprocessed folder found.")
            print(f"             Checked: '{path_opt1}' and '{path_opt2}'")
            print(f"             Falling back to raw '{original_test_dir}' (Results might be suboptimal without cropping).")
    else:
        print(f"[Inference] use_preprocessing=True -> Using raw data: '{test_dir}' with on-the-fly processing.")

    # 1. Device Setup
    if device is None:
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    print(f"Using device: {device}")

    # 2. Load PyTorch Model
    print(f"\nLoading CNN backbone from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_config = checkpoint.get("config", {})
    stats = checkpoint.get("stats", {})
    preproc = stats.get("preproc", {})
    
    # Istanziazione Modello
    model_name = model_config.get("model_name", "resnet18").lower()
    from my_lib.model import ResNet18, EfficientNetBN
    
    if model_name == "efficientnet" or "efficientnet" in model_config.get("model_variant", ""):
        model_class = EfficientNetBN
    else:
        model_class = ResNet18
    
    model = model_class(model_config)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    idx_to_label = stats.get("idx_to_label", {0: '0', 1: '1', 2: '2', 3: '3'})
    if isinstance(list(idx_to_label.keys())[0], str):
        idx_to_label = {int(k): v for k, v in idx_to_label.items()}

    # 3. Setup Transforms
    effective_img_size = preproc.get("img_size", img_size)
    effective_mean = preproc.get("mean", None)
    effective_std = preproc.get("std", None)
    
    # Se use_preprocessing=True, usiamo la stain normalization specificata o quella del training
    effective_stain = stain_normalization if use_preprocessing else None
    if effective_stain is None and use_preprocessing:
         effective_stain = preproc.get("stain_normalization")

    # Local preprocessing attivo solo se use_preprocessing=True
    effective_local = local or (use_preprocessing and preproc.get("local", False))

    print(f"Transforms: Size={effective_img_size}, Stain={effective_stain}, On-the-fly={effective_local}, Crop={use_preprocessing}")

    transform = get_val_transforms(
        img_size=effective_img_size,
        mean=effective_mean,
        std=effective_std,
        stain_normalization=effective_stain,
        local=effective_local,
    )
    
    # Passiamo crop_borders=use_preprocessing al Dataset
    # Se False, il dataset assume che i bordi siano già stati rimossi (o non richiesti)
    test_dataset = TestDataset(
        test_dir=test_dir, 
        transform=transform, 
        crop_borders=use_preprocessing
    )

    import platform
    num_workers = 0 if platform.system() == "Darwin" else 4
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )

    # 4. Prediction Loop
    all_filenames = []
    all_predictions = []
    
    if use_xgboost:
        if xgboost_model_path is None:
            # Fallback path inference
            base_name = os.path.basename(checkpoint_path).replace("_checkpoint.pt", "").replace("_best.pt", "")
            xgboost_model_path = f"models/{base_name}_xgboost.json"
            
        print(f"Using XGBoost model: {xgboost_model_path}")
        
        from my_lib.xgboost_utils import get_xgboost_predictions
        
        # Recupera filenames
        for _, filename in test_loader:
            all_filenames.extend(filename)
            
        # Inferenza XGBoost
        predictions = get_xgboost_predictions(model, test_loader, device, xgboost_model_path)
        all_predictions = predictions.tolist()
        
    else:
        # Standard CNN Inference
        print(f"Running CNN inference on {len(test_dataset)} images...")
        with torch.no_grad():
            for batch_idx, (images, filenames) in enumerate(test_loader):
                images = images.to(device)
                
                if device.type == "cuda":
                    with torch.amp.autocast(device_type="cuda"):
                        logits = model(images)
                else:
                    logits = model(images)

                predictions = logits.argmax(dim=1).cpu().numpy()
                
                all_filenames.extend(filenames)
                all_predictions.extend(predictions)

    # 5. Save Results
    predicted_labels = [idx_to_label[pred] for pred in all_predictions]
    df = pd.DataFrame({"sample_index": all_filenames, "label": predicted_labels})
    df = df.sort_values("sample_index").reset_index(drop=True)
    df.to_csv(output_csv, index=False)

    print(f"\nPredictions saved to: {output_csv}")
    return df

################################################################################
# Semi-Supervised Self-Cleaning Function
################################################################################
def semi_supervised_self_cleaning(
    model_class,
    train_loader,
    val_loader,
    device,
    num_models=3,
    output_folder="self_cleaning_predictions",
    epochs=5,
    lr=1e-4,
    weight_decay=1e-4,
    l1_lambda=0.0,
    l2_lambda=0.0,
):
    """
    Train multiple models and save their predictions (logits and labels) for self-cleaning.
    
    Returns the best overall model (highest validation F1) among all trained models.
    
    Args:
        model_class: Model class to instantiate (e.g., ResNet18)
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        device: torch.device
        num_models: Number of models to train
        output_folder: Folder to save logits and labels
        epochs: Training epochs per model
        lr: Learning rate
        weight_decay: Weight decay
        l1_lambda: L1 regularization
        l2_lambda: L2 regularization
    
    Returns:
        tuple: (best_model, best_history) - The model with the highest validation F1
               across all training runs and its corresponding training history
    """
    import torch
    import numpy as np
    import os
    import copy

    os.makedirs(output_folder, exist_ok=True)

    # Track the best overall model across all training runs
    best_overall_metric = float("-inf")
    best_overall_model = None
    best_overall_history = None
    best_overall_model_idx = 0

    for i in range(num_models):
        print(f"\n[Self-Cleaning] Training model {i+1}/{num_models}")
        model = model_class()
        model = model.to(device)
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

        # Mirror fit() history structure so notebooks can plot the same keys
        history = {"train_loss": [], "val_loss": [], "train_f1": [], "val_f1": []}
        best_metric = float("-inf")
        best_state = None
        best_epoch = 0

        # Simple training loop
        for epoch in range(epochs):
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
            val_loss, val_f1 = validate_one_epoch(model, val_loader, criterion, device)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_f1"].append(train_f1)
            history["val_f1"].append(val_f1)

            # Select best based on validation F1 to match main training behavior
            if val_f1 > best_metric:
                best_metric = val_f1
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch + 1

            # Mirror standard training prints
            print(
                f"Model {i+1}/{num_models} | Epoch {epoch+1:3d}/{epochs} | "
                f"Train: Loss={train_loss:.4f}, F1 Score={train_f1:.4f} | "
                f"Val: Loss={val_loss:.4f}, F1 Score={val_f1:.4f}"
            )

        # Restore best epoch weights before saving logits
        if best_state is not None:
            model.load_state_dict(best_state)
            print(
                f"[Self-Cleaning] Model {i+1} restored to best epoch {best_epoch} "
                f"(Val F1={best_metric:.4f})"
            )

        # Track best overall model across all models
        if best_metric > best_overall_metric:
            best_overall_metric = best_metric
            best_overall_model = copy.deepcopy(model)
            best_overall_history = copy.deepcopy(history)
            best_overall_model_idx = i + 1
            print(f"[Self-Cleaning] New best overall model: Model {i+1} (Val F1={best_metric:.4f})")

        # Save predictions (logits and labels) on validation set
        model.eval()
        all_logits = []
        all_labels = []
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(device)
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    logits = model(inputs)
                all_logits.append(logits.cpu().numpy())
                all_labels.append(targets.cpu().numpy())
        if all_logits and all_labels:
            logits_arr = np.concatenate(all_logits)
            labels_arr = np.concatenate(all_labels)
            np.save(os.path.join(output_folder, f"model_{i+1}_logits.npy"), logits_arr)
            np.save(os.path.join(output_folder, f"model_{i+1}_labels.npy"), labels_arr)
            print(f"Saved logits and labels for model {i+1} in {output_folder}")
        else:
            print("[Self-Cleaning] Validation loader empty. No logits/labels saved.")

    print(f"\nSelf-cleaning predictions saved for {num_models} models in '{output_folder}'")
    print(f"[Self-Cleaning] Best overall model: Model {best_overall_model_idx} (Val F1={best_overall_metric:.4f})")
    
    return best_overall_model, best_overall_history
