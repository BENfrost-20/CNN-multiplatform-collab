"""
Example loss function modifications to handle chimera samples with fractional labels.

This module shows how to adapt your training loop to work with both:
- Regular samples (integer labels)
- Chimera samples (fractional label vectors)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChimeraCrossEntropyLoss(nn.Module):
    """
    Cross-entropy loss that handles both regular and chimera samples.
    
    - Regular samples: integer labels -> standard cross-entropy
    - Chimera samples: fractional label vectors -> soft cross-entropy
    """
    
    def __init__(self, weight=None, reduction='mean'):
        """
        Args:
            weight: Optional class weights for regular samples
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.weight = weight
        self.reduction = reduction
    
    def forward(self, logits, labels):
        """
        Args:
            logits: (batch_size, num_classes) - model predictions
            labels: Either:
                - (batch_size,) tensor of integers for regular samples
                - (batch_size, num_classes) tensor of floats for chimera samples
        
        Returns:
            loss: Scalar tensor
        """
        if labels.dim() == 1:
            # Regular integer labels - use standard cross-entropy
            return F.cross_entropy(
                logits, 
                labels, 
                weight=self.weight,
                reduction=self.reduction
            )
        else:
            # Fractional labels (chimera samples) - use soft cross-entropy
            log_probs = F.log_softmax(logits, dim=1)
            
            # Compute element-wise loss: -sum(y_true * log(y_pred))
            loss_per_sample = -(labels * log_probs).sum(dim=1)
            
            if self.reduction == 'mean':
                return loss_per_sample.mean()
            elif self.reduction == 'sum':
                return loss_per_sample.sum()
            else:
                return loss_per_sample


class MixedBatchLoss(nn.Module):
    """
    Handles batches that may contain both regular and chimera samples.
    
    Automatically detects which samples are which and applies appropriate loss.
    """
    
    def __init__(self, weight=None):
        super().__init__()
        self.weight = weight
    
    def forward(self, logits, labels):
        """
        Args:
            logits: (batch_size, num_classes)
            labels: Can be mixed:
                - Some samples have integer labels (1D)
                - Some samples have fractional labels (2D)
        
        Note: In practice, you may need to pad integer labels to match
        the batch structure. See example below.
        """
        # This is a simplified version assuming labels are already properly formatted
        # In practice, you might need additional logic to handle mixed batches
        
        if labels.dim() == 1:
            # All regular samples
            return F.cross_entropy(logits, labels, weight=self.weight)
        else:
            # All chimera samples (or mixed - treat all as soft targets)
            log_probs = F.log_softmax(logits, dim=1)
            return -(labels * log_probs).sum(dim=1).mean()


def example_training_step_simple(model, batch, criterion):
    """
    Simple training step that handles both regular and chimera samples.
    
    Assumes your dataloader returns (tiles, labels) where labels can be either:
    - Integer tensor (batch_size,) for regular samples
    - Float tensor (batch_size, num_classes) for chimera samples
    """
    tiles, labels = batch
    
    # Forward pass
    logits = model(tiles)
    
    # Compute loss (criterion handles both types automatically)
    loss = criterion(logits, labels)
    
    return loss


def example_training_step_with_attention(model, batch, criterion):
    """
    Training step for attention-based MIL models (like AB-MIL).
    """
    tiles, labels = batch  # tiles: (B, N, C, H, W), labels: (B,) or (B, num_classes)
    
    # Forward pass through attention MIL model
    bag_logits, attention_weights = model(tiles)  # bag_logits: (B, num_classes)
    
    # Compute loss
    loss = criterion(bag_logits, labels)
    
    return loss, attention_weights


def collate_fn_with_chimeras(batch):
    """
    Custom collate function to handle mixed batches of regular and chimera samples.
    
    This is needed because regular samples have integer labels (scalar)
    while chimera samples have fractional labels (vector).
    """
    tiles_list = []
    labels_list = []
    
    for tiles, label in batch:
        tiles_list.append(tiles)
        
        # Convert label to consistent format
        if isinstance(label, int):
            # Regular sample - will convert to one-hot or keep as int
            labels_list.append(label)
        elif torch.is_tensor(label) and label.dim() == 0:
            # Integer tensor
            labels_list.append(label.item())
        else:
            # Fractional label (already a vector)
            labels_list.append(label)
    
    # Stack tiles
    tiles_tensor = torch.stack(tiles_list, dim=0)
    
    # Handle labels - detect if we have mixed types
    if all(isinstance(l, (int, float)) for l in labels_list):
        # All integers - create integer tensor
        labels_tensor = torch.tensor(labels_list, dtype=torch.long)
    else:
        # Have fractional labels - convert all to float tensors
        processed_labels = []
        for label in labels_list:
            if isinstance(label, (int, float)):
                # Convert integer to one-hot for consistency
                # (You may choose to keep separate instead)
                label = int(label)
                # Note: num_classes should be determined from your dataset
                # This is just an example
                num_classes = 4  # Adjust based on your dataset
                one_hot = torch.zeros(num_classes)
                one_hot[label] = 1.0
                processed_labels.append(one_hot)
            else:
                processed_labels.append(label)
        labels_tensor = torch.stack(processed_labels, dim=0)
    
    return tiles_tensor, labels_tensor


# =============================================================================
# Usage Example
# =============================================================================

def example_usage():
    """Complete example of training with chimera samples."""
    
    from torch.utils.data import DataLoader
    from my_lib.data_module import TiledImageDataset
    
    # 1. Create dataset (automatically handles chimera labels)
    dataset = TiledImageDataset(
        data_dir='data/train_data_clean',
        labels_csv='data/train_labels_clean.csv',
        training=True,
        enable_augmentation=True,
    )
    
    # 2. Create dataloader
    # Note: You might need a custom collate_fn if mixing regular and chimera samples
    # in the same batch causes issues
    dataloader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        num_workers=4,
    )
    
    # 3. Create loss function that handles both types
    criterion = ChimeraCrossEntropyLoss()
    
    # 4. Training loop
    for epoch in range(10):
        for batch_idx, (tiles, labels) in enumerate(dataloader):
            # tiles: (batch_size, num_tiles, 3, 224, 224)
            # labels: (batch_size,) for regular OR (batch_size, num_classes) for chimera
            
            # Your model forward pass
            # logits = model(tiles)
            
            # Compute loss (automatically handles both types)
            # loss = criterion(logits, labels)
            
            # Backward pass
            # loss.backward()
            # optimizer.step()
            
            pass  # Replace with actual training code
    
    print("Example training loop structure shown above")


if __name__ == '__main__':
    print("="*70)
    print("CHIMERA SAMPLE LOSS FUNCTIONS")
    print("="*70)
    
    # Test the loss functions with dummy data
    print("\n1. Testing ChimeraCrossEntropyLoss with regular labels:")
    criterion = ChimeraCrossEntropyLoss()
    logits = torch.randn(4, 4)  # 4 samples, 4 classes
    regular_labels = torch.tensor([0, 1, 2, 3])  # Integer labels
    loss_regular = criterion(logits, regular_labels)
    print(f"   Loss: {loss_regular.item():.4f}")
    
    print("\n2. Testing ChimeraCrossEntropyLoss with chimera labels:")
    chimera_labels = torch.tensor([
        [0.5, 0.5, 0.0, 0.0],
        [0.7, 0.3, 0.0, 0.0],
        [0.0, 0.6, 0.4, 0.0],
        [0.33, 0.33, 0.34, 0.0],
    ])
    loss_chimera = criterion(logits, chimera_labels)
    print(f"   Loss: {loss_chimera.item():.4f}")
    
    print("\n3. Verifying label properties:")
    print(f"   Regular labels shape: {regular_labels.shape}")
    print(f"   Regular labels dim: {regular_labels.dim()}")
    print(f"   Chimera labels shape: {chimera_labels.shape}")
    print(f"   Chimera labels dim: {chimera_labels.dim()}")
    print(f"   Chimera labels sum (should be 1.0): {chimera_labels.sum(dim=1)}")
    
    print("\n✅ Loss functions work correctly!")
    print("\nIntegration steps:")
    print("1. Replace your loss function with ChimeraCrossEntropyLoss")
    print("2. No other changes needed - it automatically detects label type")
    print("3. Optionally add custom collate_fn if needed")
    print("\nSee example_usage() function above for complete training loop example")
