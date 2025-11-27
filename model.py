# Set seed for reproducibility
SEED = 42

# Import necessary libraries
import os

# Set environment variables before importing modules
os.environ['PYTHONHASHSEED'] = str(SEED)
os.environ['MPLCONFIGDIR'] = os.getcwd() + '/configs/'

# Suppress warnings
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=Warning)

# Import necessary modules
import logging
import random
import numpy as np

# Set seeds for random number generators in NumPy and Python
np.random.seed(SEED)
random.seed(SEED)

# Import PyTorch
import torch
torch.manual_seed(SEED)
from torch import nn
from torch.utils.tensorboard import SummaryWriter
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import TensorDataset, DataLoader

if torch.cuda.is_available():
    device = torch.device("cuda")
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True
else:
    device = torch.device("cpu")

print(f"PyTorch version: {torch.__version__}")
print(f"Device: {device}")


#PARAMETERS
# Number of training epochs
LEARNING_RATE = 1e-3
EPOCHS = 1000
PATIENCE = 50

# Regularisation
DROPOUT_RATE = 0.2         # Dropout probability
L1_LAMBDA = 0            # L1 penalty
L2_LAMBDA = 0            # L2 penalty

# Set up loss function and optimizer
criterion = nn.CrossEntropyLoss()

# CNN Architecture parameters
# Number of convolutional blocks
NUM_BLOCKS = 2

# Number of conv layers per block
CONVS_PER_BLOCK = 1

# Use strided convolutions instead of pooling
USE_STRIDE = False

# Stride value when USE_STRIDE is True
STRIDE_VALUE = 2



# Pooling size when USE_STRIDE is False
POOL_SIZE = 2

# Number of channels in first block
INITIAL_CHANNELS = 32

# Channel multiplication factor between blocks
CHANNEL_MULTIPLIER = 2

KERNEL_SIZE = 3

# Padding size
PADDING_SIZE = (KERNEL_SIZE - 1) / 2

class DropBlock2D(nn.Module):
    """
    DropBlock: a structured form of dropout that drops contiguous regions.
    A simple implementation suitable for CIFAR-sized feature maps.
    """
    def __init__(self, drop_prob=DROPOUT_RATE, block_size=KERNEL_SIZE):
        super().__init__()
        self.drop_prob = drop_prob
        self.block_size = block_size

    def forward(self, x):
        if not self.training or self.drop_prob == 0.0:
            return x

        gamma = (
            self.drop_prob
            * x.numel()
            / (x.shape[0] * x.shape[1] * x.shape[2] * x.shape[3])
        )

        # sample mask
        mask = (torch.rand(x.shape[0], 1, x.shape[2], x.shape[3], device=x.device) < gamma).float()

        # compute block mask
        block_mask = nn.functional.max_pool2d(
            mask,
            kernel_size=self.block_size,
            stride=1,
            padding=self.block_size // 2,
        )

        # apply block mask
        out = x * (1 - block_mask)
        out = out * (block_mask.numel() / block_mask.sum().clamp(min=1.0))
        return out
    

class ResidualBlock(nn.Module):
    """
    Pre-activation residual block:
    - BN → ReLU → Conv
    - BN → ReLU → Conv
    - Optional stride for downsampling
    - DropBlock applied after the 1st conv
    """
    def __init__(self, in_ch, out_ch, stride=1, drop_prob=DROPOUT_RATE, block_size=KERNEL_SIZE):
        super().__init__()

        self.kernel_size = KERNEL_SIZE
        self.padding = PADDING_SIZE

        self.bn1 = nn.BatchNorm2d(in_ch)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=self.kernel_size, stride=stride, padding=self.padding, bias=False)

        self.dropblock = DropBlock2D(drop_prob=drop_prob, block_size=block_size)

        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=self.kernel_size, stride=1, padding=self.padding, bias=False)

        # Shortcut projection if needed
        self.shortcut = None
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False)

    def forward(self, x):
        identity = x

        out = self.bn1(x)
        out = self.relu1(out)
        out = self.conv1(out)

        out = self.dropblock(out)

        out = self.bn2(out)
        out = self.relu2(out)
        out = self.conv2(out)

        if self.shortcut is not None:
            identity = self.shortcut(x)

        return out + identity

class CNN(nn.Module):
    def __init__(
        self,
        input_shape=(3, 32, 32),
        num_classes=10,
        base_channels=32,
        num_blocks=3,
        blocks_per_stage=2,
        drop_prob=0.1,
        block_size=3,
    ):
        super().__init__()

        # Stem
        self.stem = nn.Conv2d(input_shape[0], base_channels, kernel_size=3, padding=1, bias=False)

        # Build stages
        in_ch = base_channels
        stages = []
        for stage in range(num_blocks):
            out_ch = in_ch * 2 if stage > 0 else in_ch
            stride = 2 if stage > 0 else 1  # downsampling for later stages

            # First block in stage (may downsample)
            stages.append(
                ResidualBlock(
                    in_ch,
                    out_ch,
                    stride=stride,
                    drop_prob=drop_prob,
                    block_size=block_size,
                )
            )

            # Remaining blocks
            for _ in range(blocks_per_stage - 1):
                stages.append(
                    ResidualBlock(
                        out_ch,
                        out_ch,
                        stride=1,
                        drop_prob=drop_prob,
                        block_size=block_size,
                    )
                )

            in_ch = out_ch

        self.features = nn.Sequential(*stages)

        # Classifier: GAP → Linear
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_ch, num_classes),
        )

        self.apply(self._init_weights)

    # --------------------------
    # Kaiming Initialization
    # --------------------------
    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        elif isinstance(m, nn.Linear):
            nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.features(x)
        x = self.classifier(x)
        return x
