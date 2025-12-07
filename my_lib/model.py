import os
from abc import ABC, abstractmethod

import torch
import torch.nn as nn
from torchvision import models

try:
    from monai.networks.nets import EfficientNetBN as MONAIEfficientNetBN
    MONAI_AVAILABLE = True
except ImportError:
    MONAI_AVAILABLE = False


class AbstractCNN(nn.Module, ABC):
    def __init__(self, config: dict):
        """
        Args:
            config (dict): A dictionary containing all hyperparameters
                           (e.g., {'lr': 0.001, 'conv_layers': [32, 64], 'dropout': 0.5})
        """
        super().__init__()
        self.config = config
        self.model_name = config.get("model_name", "model")

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass must be implemented by the child class.
        Should return raw logits (no Softmax/Sigmoid).
        """
        pass

    def save_checkpoint(self, path: str, extra_stats: dict = None):
        """
        Saves the model weights and the configuration used to create it.
        """
        if not os.path.exists(os.path.dirname(path)):
            os.makedirs(os.path.dirname(path), exist_ok=True)

        checkpoint = {
            "config": self.config,
            "state_dict": self.state_dict(),
            "stats": extra_stats or {},
        }
        torch.save(checkpoint, path)
        print(f"-> Model saved to {path}")

    @classmethod
    def load_from_checkpoint(cls, path: str, map_location=None):
        """
        Static method to re-instantiate a model exactly as it was saved.
        """
        checkpoint = torch.load(path, map_location=map_location)

        # Initialize the child class with the saved config
        model = cls(checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])

        return model, checkpoint.get("stats", {})

    def export_logits(self, dataloader, output_path: str, device="cpu"):
        """
        Generates predictions and saves them to a file.
        Strictly for inference/submission generation, not training.
        """
        self.eval()
        self.to(device)
        all_logits = []

        print("Generating logits...")
        with torch.no_grad():
            for batch in dataloader:
                # Assuming batch is (images, labels) or just (images)
                imgs = batch[0] if isinstance(batch, list) else batch
                imgs = imgs.to(device)

                logits = self(imgs)
                all_logits.append(logits.cpu())

        # Concatenate and save
        full_logits = torch.cat(all_logits, dim=0)
        torch.save(full_logits, output_path)
        print(f"-> Logits saved to {output_path} with shape {full_logits.shape}")


class ResNet18(AbstractCNN):
    """
    ResNet18 baseline model for image classification.
    Uses pretrained ImageNet weights by default.

    Config options:
        - num_classes (int): Number of output classes (default: 4)
        - pretrained (bool): Use ImageNet pretrained weights (default: True)
        - freeze_backbone (bool): Freeze all layers except final FC (default: False)
        - dropout (float): Dropout before final FC layer (default: 0.0)
    """

    def __init__(self, config: dict):
        super().__init__(config)

        num_classes = config.get("num_classes", 4)
        pretrained = config.get("pretrained", True)
        freeze_backbone = config.get("freeze_backbone", False)
        dropout = config.get("dropout", 0.0)

        # Load pretrained ResNet18
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet18(weights=weights)

        # Optionally freeze backbone layers
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # Replace final FC layer with custom head
        in_features = self.backbone.fc.in_features

        if dropout > 0:
            self.backbone.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes),
            )
        else:
            self.backbone.fc = nn.Linear(in_features, num_classes)

        # Always keep the head trainable
        for param in self.backbone.fc.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning raw logits."""
        return self.backbone(x)


class EfficientNetBN(AbstractCNN):
    """
    EfficientNet from MONAI for image classification.
    Supports multiple variants (b0-b7) with pretrained ImageNet weights.

    Config options:
        - num_classes (int): Number of output classes (default: 4)
        - model_variant (str): EfficientNet variant (default: "efficientnet-b0")
                              Options: "efficientnet-b0" to "efficientnet-b7"
        - pretrained (bool): Use ImageNet pretrained weights (default: True)
        - freeze_backbone (bool): Freeze all layers except final FC (default: False)
        - dropout (float): Dropout before final FC layer (default: 0.2)
        - spatial_dims (int): Number of spatial dimensions (2 for 2D images, default: 2)
    """

    def __init__(self, config: dict):
        super().__init__(config)

        if not MONAI_AVAILABLE:
            raise ImportError(
                "MONAI is not installed. Install it with: pip install monai"
            )

        num_classes = config.get("num_classes", 4)
        model_variant = config.get("model_variant", "efficientnet-b0")
        pretrained = config.get("pretrained", True)
        freeze_backbone = config.get("freeze_backbone", False)
        dropout = config.get("dropout", 0.2)
        spatial_dims = config.get("spatial_dims", 2)

        # Create MONAI EfficientNet
        # MONAI uses spatial_dims to distinguish 2D/3D
        # Note: MONAI's EfficientNetBN uses 'dropout_rate' instead of 'dropout'
        self.backbone = MONAIEfficientNetBN(
            model_name=model_variant,
            pretrained=pretrained,
            spatial_dims=spatial_dims,
            in_channels=3,
            num_classes=num_classes,
            dropout_rate=dropout,
        )

        # Optionally freeze backbone layers (all except final classifier)
        if freeze_backbone:
            # Freeze all parameters first
            for param in self.backbone.parameters():
                param.requires_grad = False
            
            # Unfreeze the final classifier layer
            # MONAI's EfficientNet has _fc as the final layer
            if hasattr(self.backbone, '_fc'):
                for param in self.backbone._fc.parameters():
                    param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning raw logits."""
        return self.backbone(x)
