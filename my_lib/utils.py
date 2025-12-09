# File dedicated to sparious utils functions


import base64
import gc
import hashlib
import os
import random

import cv2
import numpy as np
import torch
from cryptography.fernet import Fernet


# =============================================================================
# TPU Detection and XLA Support
# =============================================================================

# Try to import torch_xla for TPU support
try:
    import torch_xla
    import torch_xla.core.xla_model as xm
    XLA_AVAILABLE = True
except ImportError:
    XLA_AVAILABLE = False
    xm = None


def is_tpu_available() -> bool:
    """
    Check if TPU is available via torch_xla.
    
    Returns:
        bool: True if TPU/XLA is available and functional, False otherwise.
    """
    if not XLA_AVAILABLE:
        return False
    try:
        # Try to get an XLA device - this will fail if no TPU is present
        device = xm.xla_device()
        return device is not None
    except Exception:
        return False


def get_device(verbose: bool = True) -> torch.device:
    """
    Automatically detect and return the best available compute device.
    
    Priority order:
    1. TPU (via torch_xla) - Google Cloud TPUs
    2. CUDA GPU - NVIDIA GPUs
    3. MPS - Apple Silicon GPUs (M1/M2/M3)
    4. CPU - Fallback
    
    Args:
        verbose: If True, print information about the selected device.
    
    Returns:
        torch.device: The best available device for computation.
    
    Example:
        device = get_device()
        model = model.to(device)
        tensor = tensor.to(device)
    """
    # 1. Check for TPU (Google Cloud TPU via torch_xla)
    if is_tpu_available():
        device = xm.xla_device()
        if verbose:
            print(f"TPU is available. Using XLA device: {device}")
        return device
    
    # 2. Check for CUDA (NVIDIA GPU)
    if torch.cuda.is_available():
        device = torch.device("cuda")
        if verbose:
            torch.cuda.empty_cache()
            gc.collect()
            print(f"CUDA is available. Using GPU: {torch.cuda.get_device_name(0)}")
            print(f"GPU memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB allocated")
        return device
    
    # 3. Check for MPS (Apple Silicon GPU)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        if verbose:
            print("MPS (Apple Silicon GPU) is available. Using GPU.")
        return device
    
    # 4. Fallback to CPU
    device = torch.device("cpu")
    if verbose:
        print("No GPU available. Using CPU.")
    return device


def get_device_type(device: torch.device) -> str:
    """
    Get the device type string for use with torch.amp.autocast and GradScaler.
    
    TPU/XLA uses 'xla', CUDA uses 'cuda', others use 'cpu'.
    
    Args:
        device: The torch device object.
    
    Returns:
        str: Device type string ('xla', 'cuda', 'mps', or 'cpu').
    """
    if hasattr(device, 'type'):
        device_type = device.type
    else:
        # XLA devices may not have .type attribute in the same way
        device_str = str(device).lower()
        if 'xla' in device_str or 'tpu' in device_str:
            return 'xla'
        return 'cpu'
    
    return device_type


def is_xla_device(device: torch.device) -> bool:
    """
    Check if the given device is an XLA/TPU device.
    
    Args:
        device: The torch device to check.
    
    Returns:
        bool: True if device is XLA/TPU, False otherwise.
    """
    device_str = str(device).lower()
    return 'xla' in device_str or 'tpu' in device_str


def supports_mixed_precision(device: torch.device) -> bool:
    """
    Check if the device supports mixed precision training (AMP).
    
    Args:
        device: The torch device to check.
    
    Returns:
        bool: True if device supports AMP, False otherwise.
    """
    device_type = get_device_type(device)
    # Mixed precision is well-supported on CUDA
    # TPU has its own bfloat16 support via XLA
    # MPS has limited AMP support
    return device_type == "cuda"


def sync_device(device: torch.device):
    """
    Synchronize the device to ensure all operations are complete.
    
    For TPU, this calls xm.mark_step(). For CUDA, this calls cuda.synchronize().
    For CPU/MPS, this is a no-op.
    
    Args:
        device: The torch device to synchronize.
    """
    if is_xla_device(device) and XLA_AVAILABLE:
        xm.mark_step()
    elif torch.cuda.is_available() and get_device_type(device) == "cuda":
        torch.cuda.synchronize()


def set_global_seed(seed: int):
    """
    Sets the random seed across all libraries to ensure reproducible results.
    
    This function initializes seeds for:
    - Python's built-in random module
    - NumPy's random number generator
    - PyTorch CPU operations
    - PyTorch GPU operations (CUDA)
    - PyTorch TPU operations (XLA)
    - Python's hash function
    - CUDA backend determinism
    
    This is crucial for:
    - Reproducible research (same results on same hardware)
    - Debugging (consistent behavior across runs)
    - Fair comparisons between model variants
    
    Note: Setting deterministic=True and benchmark=False has a 5-30% performance cost
    but ensures strict reproducibility. Consider disabling for production inference.
    
    Args:
        seed: Random seed integer (typically 0-2^32-1)
    
    Returns:
        None (prints confirmation message)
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
    # Set seed for TPU/XLA if available
    if XLA_AVAILABLE:
        try:
            xm.set_rng_state(seed)
        except Exception:
            pass  # XLA seed setting may not always work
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
                    if not torch.isfinite(param.grad).all():
                        print(f"Warning: Non-finite gradients detected in {name} at epoch {epoch}")
                    else:
                        writer.add_histogram(
                            f"{name}/gradients", param.grad.data, epoch
                        )


def log_metrics_to_tensorboard(writer, metrics, step, tag='train', model=None):
    """
    Log metrics to TensorBoard. Optionally log model gradients if model is provided.
    """
    for key, value in metrics.items():
        writer.add_scalar(f'{tag}/{key}', value, step)
    
    # Log model gradients if model is provided
    if model is not None:
        try:
            total_norm = 0.0
            for param in model.parameters():
                if param.grad is not None and torch.isfinite(param.grad).all():
                    total_norm += param.grad.data.norm(2).item() ** 2
            if total_norm > 0:
                total_norm = total_norm ** 0.5
                writer.add_scalar(f'{tag}/grad_norm', total_norm, step)
        except Exception as e:
            print(f"Warning: Could not log gradients: {e}")


def encode(secret_value, pin):
    """
    Encrypt a secret value using a PIN-derived encryption key.
    
    Uses Fernet (symmetric encryption from the cryptography library) to safely
    encrypt secrets. The encryption key is derived from a PIN using SHA256 hashing.
    
    This is used to store sensitive credentials (API keys, tokens) in the notebook
    in an encrypted form. Decryption requires the correct PIN.
    
    Args:
        secret_value: String to encrypt (e.g., API token, password)
        pin: PIN string used to derive the encryption key
    
    Returns:
        None (prints encrypted ciphertext that can be copied to notebook)
    
    Usage:
        encode("my_secret_api_key", "1234")
        # Output: gAAAAABpJKTeHfbJbj7wGR5ca... (copy this to notebook)
    """
    # Derive encryption key from PIN using SHA256 hash
    key = base64.urlsafe_b64encode(hashlib.sha256(pin.encode()).digest())
    f = Fernet(key)

    # Encrypt the secret value
    ciphertext = f.encrypt(secret_value.encode())
    print(ciphertext.decode())


def extract_custom_caccola(input_path, output_path="caccola.png"):
    """
    Extract a custom Shrek cutout (caccola) from an image with refined HSV tuning.
    
    This function:
    1. Loads an image containing a Shrek artifact/cutout
    2. Applies dual HSV color detection:
       - Standard green body detection (Shrek green color range)
       - Custom shine/highlight detection (tunable via this function)
    3. Cleans up the mask using morphological operations
    4. Crops to the content with padding
    5. Saves as a transparent PNG (RGBA with alpha channel)
    
    The resulting PNG can be used with CaccolaOverlay for data augmentation.
    
    Args:
        input_path: Path to input image containing Shrek cutout
        output_path: Path to save the extracted transparent PNG (default: "caccola.png")
    
    Returns:
        None (saves transparent PNG to disk)
    
    Output:
        RGBA PNG with:
        - RGB channels: The Shrek image
        - Alpha channel: Transparency mask (detected pixels = opaque, background = transparent)
    """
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
    """
    Interactive HSV color range tuner for fine-tuning color detection masks.
    
    This function launches an interactive OpenCV window with trackbars to adjust
    HSV thresholds in real-time. Useful for:
    - Fine-tuning color detection for Shrek artifacts
    - Understanding HSV ranges for specific colors
    - Finding optimal thresholds for your images
    
    Workflow:
    1. Adjust trackbars (H/S/V ranges) to isolate desired colors
    2. See real-time preview: original image on left, masked result on right
    3. Press ESC to exit
    4. Copy printed values to use in extract_custom_caccola()
    
    Args:
        image_path: Path to the image to tune color detection on
    
    Returns:
        None (prints final HSV threshold values to copy into code)
    
    Controls:
        - Left/Right: Adjust each trackbar
        - ESC: Exit tuner and print final values
    
    Note:
        HSV ranges:
        - H (Hue): 0-179 (color: red=0, yellow=30, green=60, cyan=90, blue=120, magenta=150)
        - S (Saturation): 0-255 (colorfulness: 0=gray, 255=pure color)
        - V (Value): 0-255 (brightness: 0=black, 255=bright)
    """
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
