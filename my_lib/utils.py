# File dedicated to sparious utils functions


import base64
import hashlib
import os
import random

import cv2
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


def extract_custom_caccola(input_path, output_path="caccola.png"):
    img = cv2.imread(input_path)

    # --- 1. THE GREEN BODY (Keep this standard) ---
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_green = np.array([35, 50, 50])  # Standard Shrek Green
    upper_green = np.array([90, 255, 255])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)

    # --- 2. THE SHINE (Your Custom Values) ---
    # PLUG YOUR SLIDER NUMBERS HERE!
    # Order: [Hue, Saturation, Value]

    # From "Low" sliders
    lower_shine = np.array([0, 16, 160])

    # From "High" sliders
    upper_shine = np.array([84, 255, 255])

    mask_shine = cv2.inRange(hsv, lower_shine, upper_shine)

    # --- 3. MERGE & CLEAN ---
    # We combine the Green Body AND your Custom Shine
    final_mask = cv2.bitwise_or(mask_green, mask_shine)

    # Clean up noise (morphological opening/closing)
    kernel = np.ones((5, 5), np.uint8)
    final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_OPEN, kernel)
    final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel)

    # --- 4. CROP TO CONTENT ---
    contours, _ = cv2.findContours(
        final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)

        # Add padding
        pad = 5
        x, y = max(0, x - pad), max(0, y - pad)
        w, h = w + 2 * pad, h + 2 * pad

        # Crop
        img_crop = img[y : y + h, x : x + w]
        mask_crop = final_mask[y : y + h, x : x + w]

        # Save as Transparent PNG
        b, g, r = cv2.split(img_crop)
        rgba = [b, g, r, mask_crop]
        cv2.imwrite(output_path, cv2.merge(rgba, 4))
        print(f"Saved with custom tuning to {output_path}")
    else:
        print("Nothing found. Check your values!")


def tuner(image_path):
    def nothing(x):
        pass

    # Load image
    img = cv2.imread(image_path)
    # Resize if too big so it fits on screen
    img = cv2.resize(img, (0, 0), fx=0.5, fy=0.5)

    cv2.namedWindow("Tuner")

    # Create Trackbars for Lower and Upper HSV
    # Initial values set to your current "Lax" settings
    cv2.createTrackbar("Low H", "Tuner", 0, 179, nothing)
    cv2.createTrackbar("High H", "Tuner", 180, 179, nothing)

    cv2.createTrackbar("Low S", "Tuner", 0, 255, nothing)
    cv2.createTrackbar("High S", "Tuner", 130, 255, nothing)  # Try moving this one!

    cv2.createTrackbar("Low V", "Tuner", 150, 255, nothing)
    cv2.createTrackbar("High V", "Tuner", 255, 255, nothing)

    while True:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # Get current positions of all trackbars
        l_h = cv2.getTrackbarPos("Low H", "Tuner")
        h_h = cv2.getTrackbarPos("High H", "Tuner")
        l_s = cv2.getTrackbarPos("Low S", "Tuner")
        h_s = cv2.getTrackbarPos("High S", "Tuner")
        l_v = cv2.getTrackbarPos("Low V", "Tuner")
        h_v = cv2.getTrackbarPos("High V", "Tuner")

        lower_bound = np.array([l_h, l_s, l_v])
        upper_bound = np.array([h_h, h_s, h_v])

        # Create Mask
        mask = cv2.inRange(hsv, lower_bound, upper_bound)

        # Show the result: original image overlaid with the mask
        result = cv2.bitwise_and(img, img, mask=mask)

        # Stack vertically for easy comparison
        stacked = np.hstack((img, result))
        cv2.imshow("Tuner", stacked)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # Press 'ESC' to exit
            break

    cv2.destroyAllWindows()

    print("Final Values to copy:")
    print(f"lower_white = np.array([{l_h}, {l_s}, {l_v}])")
    print(f"upper_white = np.array([{h_h}, {h_s}, {h_v}])")
