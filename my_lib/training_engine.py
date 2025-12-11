import os
import gc
import copy
import csv
import re
from datetime import datetime
import platform

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except (ImportError, AttributeError):
    TENSORBOARD_AVAILABLE = False
    SummaryWriter = None

# Import data and model utilities
from my_lib.data_module import prepare_dataloaders, get_val_transforms, TestDataset as InferenceTestDataset
from my_lib.model import ResNet18, EfficientNetBN
from my_lib.utils import log_metrics_to_tensorboard
# Import XGBoost utilities for hybrid model inference
from my_lib.xgboost_utils import get_xgboost_predictions 
from PIL import Image # Needed for _save_top20_test_logits internal function

# --- Helper Functions (Compute weights, MixUp, CutMix, Training Loop) ---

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
    """Apply MixUp augmentation to a batch."""
    if alpha <= 0:
        return inputs, targets, targets, 1.0

    lam = np.random.beta(alpha, alpha)
    batch_size = inputs.size(0)
    index = torch.randperm(batch_size, device=inputs.device)
    mixed_inputs = lam * inputs + (1 - lam) * inputs[index]
    targets_a, targets_b = targets, targets[index]
    return mixed_inputs, targets_a, targets_b, lam


def _cutmix_batch(inputs, targets, alpha):
    """Apply CutMix augmentation to a batch."""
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
                # Assuming save_checkpoint is available or using torch.save
                try:
                    model_to_save.save_checkpoint("models/" + experiment_name + "_best.pt", extra_stats={})
                except AttributeError:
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
                torch.load(best_model_path, map_location=device)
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
        # === NEW PARAMETER for WSI split ===
        "train_patches_metadata_csv": "data/train_patches_metadata.csv",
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
    
    # === EXTRACT NEW WSI PARAMETER ===
    train_patches_metadata_csv = hyperparams.get("train_patches_metadata_csv")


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
        use_augmentation=use_augmentation,
        # === PASS NEW WSI PARAMETER ===
        train_patches_metadata_csv=train_patches_metadata_csv,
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
    
    try:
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
    except AttributeError:
        print(f"Warning: Model class does not have 'save_checkpoint' method. Saving state dict to {checkpoint_path}")
        torch.save(model.state_dict(), checkpoint_path)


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
        # === NEW PARAMETER for WSI split ===
        "train_patches_metadata_csv": "data/train_patches_metadata.csv",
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
        "grad_accumulation_steps": 1,
        "scheduler": "cosine",
        "scheduler_t0": 10,
        "scheduler_t_mult": 2,
        "scheduler_eta_min": 1e-6,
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
    local = hyperparams.get("local", True)

    label_smoothing = hyperparams.get("label_smoothing", 0.0)
    mixup_alpha = hyperparams.get("mixup_alpha", 0.0)
    grad_clip = hyperparams.get("grad_clip", None)
    use_ema = hyperparams.get("use_ema", False)
    ema_decay = hyperparams.get("ema_decay", 0.999)
    use_weighted_sampler = hyperparams.get("use_weighted_sampler", False)
    
    # === EXTRACT NEW WSI PARAMETER ===
    train_patches_metadata_csv = hyperparams.get("train_patches_metadata_csv")


    # Set seeds
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("MPS (GPU Apple Silicon) is available. Tensors will use GPU.")
    else:
        device = torch.device("cpu")
        print("No GPU available. Tensors will use CPU.")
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
        use_augmentation=use_augmentation,
        # === PASS NEW WSI PARAMETER ===
        train_patches_metadata_csv=train_patches_metadata_csv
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

    if use_self_cleaning:
        raise NotImplementedError("Self-Cleaning mode is not fully implemented or relies on external code/functions not provided.")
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
    
    try:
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
        print(f"Final model saved to: {checkpoint_path}")
    except AttributeError:
        print(f"Warning: Model class does not have 'save_checkpoint' method. Saving state dict to {checkpoint_path}")
        torch.save(model.state_dict(), checkpoint_path)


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
    """
    import glob
    from torch.utils.data import Dataset, DataLoader
    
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
        
        class SimpleTestDataset(Dataset):
            """Simplified dataset for feature extraction."""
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
        preproc = preproc_meta or {}

        effective_mean = preproc.get("mean")
        effective_std = preproc.get("std")
        effective_stain = preproc.get("stain_normalization")
        apply_local = preproc.get("local", False)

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
        test_dataset = SimpleTestDataset(test_dir, transform=test_transform)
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
    """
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
# Inference Function (MODIFIED)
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
    # === NEW PARAMETER for Voting ===
    return_df_only: bool = False, 
):
    """
    Load a trained model and run tile-level inference.
    Returns a DataFrame with tile predictions.
    """
    print("=" * 60)
    print("INFERENCE (TILE-LEVEL)")
    print("=" * 60)
    print(f"Mode: {'Hybrid (CNN + XGBoost)' if use_xgboost else 'Standard (CNN Only)'}")

    # --- 0. INTELLIGENT DIRECTORY SWITCHING ---
    if not use_preprocessing:
        original_test_dir = test_dir
        path_opt1 = test_dir.replace("data", "data_preprocessed", 1)
        path_opt2 = test_dir.replace("data", "preprocessed_data", 1)
        
        if os.path.exists(path_opt1):
            test_dir = path_opt1
            print(f"[Inference] use_preprocessing=False -> Auto-switched to: '{test_dir}'")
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
    device = torch.device(device) # Ensure it's a torch.device object
    print(f"Using device: {device}")

    # 2. Load PyTorch Model
    print(f"\nLoading CNN backbone from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_config = checkpoint.get("config", {})
    stats = checkpoint.get("stats", {})
    preproc = stats.get("preproc", {})
    
    # Model Instantiation
    model_name = model_config.get("model_name", "resnet18").lower()
    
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
    
    effective_stain = stain_normalization if use_preprocessing else None
    if effective_stain is None and use_preprocessing:
         effective_stain = preproc.get("stain_normalization")

    effective_local = local or (use_preprocessing and preproc.get("local", False))

    print(f"Transforms: Size={effective_img_size}, Stain={effective_stain}, On-the-fly={effective_local}, Crop={use_preprocessing}")

    transform = get_val_transforms(
        img_size=effective_img_size,
        mean=effective_mean,
        std=effective_std,
        stain_normalization=effective_stain,
        local=effective_local,
    )
    
    # Use the TestDataset from data_module.py which handles border cropping
    test_dataset = InferenceTestDataset(
        test_dir=test_dir, 
        transform=transform, 
        crop_borders=use_preprocessing 
    )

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
        
        # XGBoost Inference (requires get_xgboost_predictions from my_lib.xgboost_utils)
        # We need to get filenames separately because the XGBoost function returns only predictions
        for _, filename in test_loader.dataset:
             all_filenames.append(filename) # Collect all filenames from the dataset
        
        # Reset loader iterator before passing it to get_xgboost_predictions
        test_loader = torch.utils.data.DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
        )

        predictions = get_xgboost_predictions(model, test_loader, device, xgboost_model_path)
        all_predictions = predictions.tolist()
        
    else:
        # Standard CNN Inference
        print(f"Running CNN inference on {len(test_dataset)} images...")
        with torch.no_grad():
            for batch_idx, (images, filenames) in enumerate(test_loader):
                images = images.to(device)
                
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    logits = model(images)

                predictions = logits.argmax(dim=1).cpu().numpy()
                
                all_filenames.extend(filenames)
                all_predictions.extend(predictions)

    # 5. Save Results (Returns the DF)
    predicted_labels = [idx_to_label[pred] for pred in all_predictions]
    df = pd.DataFrame({"sample_index": all_filenames, "label": predicted_labels})
    df = df.sort_values("sample_index").reset_index(drop=True)
    
    if not return_df_only:
        df.to_csv(output_csv, index=False)
        print(f"\nPredictions saved to: {output_csv}")

    return df # Always return the tile predictions DataFrame


# =============================================================================
# MAJORITY VOTING FUNCTIONS (NEW)
# =============================================================================

def apply_majority_voting(
    tile_predictions_df: pd.DataFrame, 
    test_metadata_csv: str, 
    output_csv: str = "wsi_predictions_majority_voting.csv"
) -> pd.DataFrame:
    """
    Applies majority voting on tile-level predictions to get Whole Slide Image (WSI) predictions.
    """
    from collections import Counter
    
    print("\n" + "=" * 60)
    print("APPLYING MAJORITY VOTING (TILE -> WSI)")
    print("=" * 60)
    
    if not os.path.exists(test_metadata_csv):
        raise FileNotFoundError(f"Test metadata CSV not found: {test_metadata_csv}")

    metadata_df = pd.read_csv(test_metadata_csv)
    
    # Rename patch_rel_path to match prediction dataframe column for merge
    metadata_df = metadata_df.rename(columns={'patch_rel_path': 'sample_index'})
    
    # Merge predictions with WSI metadata
    merged_df = pd.merge(
        tile_predictions_df, 
        metadata_df[['sample_index', 'orig_filename']], 
        on='sample_index', 
        how='inner' # Use inner to discard untracked tiles
    )
    
    # Majority voting function
    def majority_vote(labels):
        if labels.empty:
            return None 
        # Count occurrences of each label
        counts = Counter(labels)
        # Return the most common label
        return counts.most_common(1)[0][0]

    # Group by original filename and apply voting
    wsi_predictions = merged_df.groupby('orig_filename')['label'].agg(majority_vote).reset_index()
    wsi_predictions.columns = ['sample_index', 'label'] # Final WSI format
    
    num_wsi = len(wsi_predictions)
    num_tiles_voted = len(merged_df)
    print(f"Majority voting applied to {num_tiles_voted} tiles, resulting in {num_wsi} WSI predictions.")
    
    wsi_predictions.to_csv(output_csv, index=False)
    print(f"WSI predictions saved to: {output_csv}")
    
    return wsi_predictions


def run_majority_voting_experiment(
    checkpoint_path: str,
    test_dir: str = "data/test_data",
    # === PARAMETER for test set metadata ===
    test_patches_metadata_csv: str = "data/test_patches_metadata.csv", 
    output_csv: str = "wsi_predictions_majority_voting.csv",
    # Arguments for run_inference
    img_size: int = 224,
    batch_size: int = 32,
    device: str = None,
    stain_normalization: str = None,
    local: bool = False,
    use_preprocessing: bool = True,
    use_xgboost: bool = False, # Pass optional flags for inference
    xgboost_model_path: str = None,
):
    """
    Runs tile-level inference on a checkpoint and applies majority voting 
    to generate Whole Slide Image (WSI) predictions.
    """
    
    # Step 1: Run tile-level inference and get the DataFrame
    tile_predictions_df = run_inference(
        checkpoint_path=checkpoint_path,
        test_dir=test_dir,
        output_csv=None, 
        img_size=img_size,
        batch_size=batch_size,
        device=device,
        stain_normalization=stain_normalization,
        local=local,
        use_xgboost=use_xgboost, 
        xgboost_model_path=xgboost_model_path,
        use_preprocessing=use_preprocessing,
        return_df_only=True, # Ensure only DF is returned
    )
    
    # Step 2: Apply majority voting and save the WSI result
    wsi_predictions_df = apply_majority_voting(
        tile_predictions_df=tile_predictions_df,
        test_metadata_csv=test_patches_metadata_csv,
        output_csv=output_csv,
    )
    
    return wsi_predictions_df

# Missing semi_supervised_self_cleaning function added for completeness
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
    """
    import torch
    import numpy as np
    import os
    import copy
    from my_lib.model import ResNet18 # Assuming ResNet18 is the default model class for factory

    os.makedirs(output_folder, exist_ok=True)

    # Track the best overall model across all training runs
    best_overall_metric = float("-inf")
    best_overall_model = None
    best_overall_history = None
    best_overall_model_idx = 0

    for i in range(num_models):
        print(f"\n[Self-Cleaning] Training model {i+1}/{num_models}")
        # Default to ResNet18 if model_class is not a callable factory
        try:
             model = model_class()
        except TypeError:
             model = ResNet18({}) # Fallback to ResNet18 with default config
             
        model = model.to(device)
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

        # Mirror fit() history structure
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

            # Select best based on validation F1
            if val_f1 > best_metric:
                best_metric = val_f1
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch + 1

            # Print progress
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