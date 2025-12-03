# File dedicated to sparious utils functions


import os
import random

import numpy as np
import torch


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
