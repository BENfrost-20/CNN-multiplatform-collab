import os
from abc import ABC, abstractmethod

import torch
import torch.nn as nn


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
