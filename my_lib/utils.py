# File dedicated to sparious utils functions


import base64
import hashlib
import os
import random

import numpy as np
import torch
from cryptography.fernet import Fernet


def set_global_seed(seed: int):
    """
    Sets the seed for reproducibility across multiple libraries.
    """
    # Set seed for Python's built-in random module
    random.seed(seed)
    # Set seed for NumPy
    np.random.seed(seed)
    # Set seed for PyTorch on CPU
    torch.manual_seed(seed)
    # Set seed for PyTorch on GPU if available
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Set seed for Python hash collisions (for hash-based operations)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # Ensure determinism for CUDA operations
    # NOTE: This costs in term of performance / We might want to not do this (5% / 30% speed cost)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Global seed set to {seed}")


def log_metrics_to_tensorboard(
    writer, epoch, train_loss, train_f1, val_loss, val_f1, model
):
    """
    Log training metrics and model parameters to TensorBoard for visualization.

    Args:
        writer (SummaryWriter): TensorBoard SummaryWriter object for logging
        epoch (int): Current epoch number (used as x-axis in TensorBoard plots)
        train_loss (float): Training loss for this epoch
        train_f1 (float): Training f1 score for this epoch
        val_loss (float): Validation loss for this epoch
        val_f1 (float): Validation f1 score for this epoch
        model (nn.Module): The neural network model (for logging weights/gradients)

    Note:
        This function logs scalar metrics (loss/f1 score) and histograms of model
        parameters and gradients, which helps monitor training progress and detect
        issues like vanishing/exploding gradients.
    """
    # Log scalar metrics
    writer.add_scalar("Loss/Training", train_loss, epoch)
    writer.add_scalar("Loss/Validation", val_loss, epoch)
    writer.add_scalar("F1/Training", train_f1, epoch)
    writer.add_scalar("F1/Validation", val_f1, epoch)

    # Log model parameters and gradients
    for name, param in model.named_parameters():
        if param.requires_grad:
            # Check if the tensor is not empty before adding a histogram
            if param.numel() > 0:
                writer.add_histogram(f"{name}/weights", param.data, epoch)
            if param.grad is not None:
                # Check if the gradient tensor is not empty before adding a histogram
                if param.grad.numel() > 0:
                    if param.grad is not None and torch.isfinite(param.grad).all():
                        writer.add_histogram(
                            f"{name}/gradients", param.grad.data, epoch
                        )


def encode(secret_value, pin):
    # derive key from PIN
    key = base64.urlsafe_b64encode(hashlib.sha256(pin.encode()).digest())
    f = Fernet(key)

    ciphertext = f.encrypt(secret_value.encode())
    print(ciphertext.decode())
