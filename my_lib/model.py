import os
from abc import ABC, abstractmethod

import torch
import torch.nn as nn
import torch.nn.functional as F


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


class GatedAttention(nn.Module):
    """
    Gated Attention mechanism for MIL.

    Computes attention weights for each instance (tile) in a bag (WSI).
    Uses both tanh and sigmoid gates for better expressiveness.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 256, dropout: float = 0.25):
        super().__init__()

        self.attention_V = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
        )

        self.attention_U = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Sigmoid(),
        )

        self.attention_weights = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (N_tiles, D) - tile embeddings

        Returns:
            weighted_sum: (D,) - attention-weighted bag representation
            attention: (N_tiles,) - attention weights (sum to 1)
        """
        # Gated attention
        A_V = self.attention_V(x)  # (N_tiles, hidden_dim)
        A_U = self.attention_U(x)  # (N_tiles, hidden_dim)
        A = self.attention_weights(self.dropout(A_V * A_U))  # (N_tiles, 1)

        # Softmax over tiles
        attention = F.softmax(A, dim=0)  # (N_tiles, 1)

        # Weighted sum of tile embeddings
        weighted_sum = torch.mm(attention.T, x)  # (1, D)
        weighted_sum = weighted_sum.squeeze(0)  # (D,)

        return weighted_sum, attention.squeeze(-1)


class ResNet50ABMIL(nn.Module):
    """
    Attention-Based Multiple Instance Learning (ABMIL) with ResNet50 backbone.

    This model:
    1. Uses ResNet50 as a feature extractor for tiles
    2. Applies gated attention to aggregate tile features into a bag representation
    3. Classifies the bag (WSI) using a simple MLP head

    Designed to work with TiledImageDataset which returns (N_tiles, 3, 224, 224) tensors.

    Config options:
        - num_classes (int): Number of output classes (default: 4)
        - attention_hidden_dim (int): Hidden dimension for attention (default: 256)
        - classifier_hidden_dim (int): Hidden dimension for classifier (default: 256)
        - dropout (float): Dropout rate (default: 0.25)
        - freeze_backbone (bool): Freeze ResNet50 weights (default: True)
        - pretrained (bool): Use ImageNet pretrained weights (default: True)
    """

    def __init__(self, config: dict):
        super().__init__()
        self.config = config

        num_classes = config.get("num_classes", 4)
        attention_hidden_dim = config.get("attention_hidden_dim", 256)
        classifier_hidden_dim = config.get("classifier_hidden_dim", 256)
        dropout = config.get("dropout", 0.25)
        freeze_backbone = config.get("freeze_backbone", True)
        pretrained = config.get("pretrained", True)

        # ResNet50 embedding dimension
        self.embedding_dim = 2048  # ResNet50 output dimension

        # Load ResNet50 backbone
        self._load_resnet_backbone(pretrained, freeze_backbone)

        # Gated Attention mechanism
        self.attention = GatedAttention(
            input_dim=self.embedding_dim,
            hidden_dim=attention_hidden_dim,
            dropout=dropout,
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(self.embedding_dim, classifier_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden_dim, num_classes),
        )

    def _load_resnet_backbone(self, pretrained: bool = True, freeze: bool = True):
        """Load ResNet50 model from torchvision."""
        from torchvision.models import ResNet50_Weights, resnet50

        if pretrained:
            weights = ResNet50_Weights.IMAGENET1K_V2
            self.backbone = resnet50(weights=weights)
            print("[ResNet50ABMIL] ResNet50 backbone loaded with ImageNet weights")
        else:
            self.backbone = resnet50(weights=None)
            print("[ResNet50ABMIL] ResNet50 backbone loaded without pretrained weights")

        # Remove the final classification layer (fc)
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])

        if freeze:
            for param in self.backbone.parameters():
                param.requires_grad = False
            print("[ResNet50ABMIL] ResNet50 backbone frozen")
        else:
            print("[ResNet50ABMIL] ResNet50 backbone trainable")

    def extract_features(self, tiles: torch.Tensor) -> torch.Tensor:
        """
        Extract features from tiles using ResNet50.

        Args:
            tiles: (N_tiles, 3, 224, 224) - batch of tiles

        Returns:
            features: (N_tiles, 2048) - tile embeddings
        """
        with torch.no_grad() if not self.backbone.training else torch.enable_grad():
            features = self.backbone(tiles)  # (N_tiles, 2048, 1, 1)
            features = features.squeeze(-1).squeeze(-1)  # (N_tiles, 2048)

        return features

    def forward_single(self, tiles: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for a single bag (WSI).

        Args:
            tiles: (N_tiles, 3, 224, 224) - tiles from a single WSI

        Returns:
            logits: (num_classes,) - class logits
            attention_weights: (N_tiles,) - attention weights for each tile
        """
        # Extract tile features
        features = self.extract_features(tiles)  # (N_tiles, 2048)

        # Apply attention to get bag representation
        bag_repr, attention_weights = self.attention(features)  # (2048,), (N_tiles,)

        # Classify bag
        logits = self.classifier(bag_repr)  # (num_classes,)

        return logits, attention_weights

    def forward(self, tiles_list: list[torch.Tensor]) -> torch.Tensor:
        """
        Forward pass for a batch of bags - compatible with generic training loop.

        Args:
            tiles_list: List of (N_tiles_i, 3, 224, 224) tensors from tiled_collate_fn

        Returns:
            logits: (batch_size, num_classes) - class logits for each bag
        """
        batch_logits = []

        for tiles in tiles_list:
            logits, _ = self.forward_single(tiles)
            batch_logits.append(logits)

        return torch.stack(batch_logits, dim=0)

    def forward_with_attention(
        self, tiles_list: list[torch.Tensor]
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Forward pass that also returns attention weights (for visualization).

        Args:
            tiles_list: List of (N_tiles_i, 3, 224, 224) tensors

        Returns:
            logits: (batch_size, num_classes) - class logits for each bag
            attention_list: List of attention weights for each bag
        """
        batch_logits = []
        batch_attention = []

        for tiles in tiles_list:
            logits, attention = self.forward_single(tiles)
            batch_logits.append(logits)
            batch_attention.append(attention)

        return torch.stack(batch_logits, dim=0), batch_attention

    def save_checkpoint(self, path: str, extra_stats: dict = None):
        """Save model checkpoint (excluding backbone weights to save space)."""
        if not os.path.exists(os.path.dirname(path)):
            os.makedirs(os.path.dirname(path), exist_ok=True)

        # Save only attention and classifier weights (backbone is frozen and loaded from torchvision)
        checkpoint = {
            "config": self.config,
            "attention_state_dict": self.attention.state_dict(),
            "classifier_state_dict": self.classifier.state_dict(),
            "stats": extra_stats or {},
        }
        torch.save(checkpoint, path)
        print(f"-> ResNet50ABMIL saved to {path}")

    @classmethod
    def load_from_checkpoint(cls, path: str, map_location=None):
        """Load model from checkpoint."""
        checkpoint = torch.load(path, map_location=map_location)

        model = cls(checkpoint["config"])
        model.attention.load_state_dict(checkpoint["attention_state_dict"])
        model.classifier.load_state_dict(checkpoint["classifier_state_dict"])

        return model, checkpoint.get("stats", {})
