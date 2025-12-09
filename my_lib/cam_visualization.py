"""
Class Activation Mapping (CAM) visualization for ResNet50-ABMIL architecture.

This module provides Grad-CAM visualization specifically designed for
Attention-Based Multiple Instance Learning (ABMIL) models. It generates
heatmaps showing which tiles and regions the model focuses on for predictions.
"""

import os
from typing import Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


class ABMIL_GradCAM:
    """
    Grad-CAM for Attention-Based Multiple Instance Learning models.

    Generates activation maps for individual tiles and combines them using
    attention weights to show which tiles contribute most to the prediction.
    """

    def __init__(self, model, target_layer=None):
        """
        Args:
            model: ResNet50ABMIL model
            target_layer: Layer to hook for gradients (default: last conv layer of ResNet50)
        """
        self.model = model
        self.model.eval()

        # Target the last convolutional layer of ResNet50 backbone
        if target_layer is None:
            # The backbone is Sequential(*list(resnet50.children())[:-1])
            # We need to access the layers inside the Sequential
            # ResNet50 structure: conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4, avgpool
            # layer4 is the 7th element (index 7), and its last block's conv3 is what we want
            resnet_layers = list(model.backbone.children())
            layer4 = resnet_layers[7]  # layer4 is at index 7
            self.target_layer = layer4[-1].conv3  # Last block's conv3
        else:
            self.target_layer = target_layer

        self.gradients = None
        self.activations = None

        # Register hooks
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        """Hook to save forward pass activations."""
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        """Hook to save backward pass gradients."""
        self.gradients = grad_output[0].detach()

    def generate_cam(
        self, tiles: torch.Tensor, target_class: int = None
    ) -> Tuple[np.ndarray, torch.Tensor, int]:
        """
        Generate Class Activation Maps for tiles.

        Args:
            tiles: (N_tiles, 3, 224, 224) - tiles from a single WSI
            target_class: Class to generate CAM for (default: predicted class)

        Returns:
            tile_cams: (N_tiles, 224, 224) - CAM for each tile
            attention_weights: (N_tiles,) - attention weights
            predicted_class: Predicted class index
        """
        self.model.zero_grad()

        # Forward pass to get prediction and attention
        logits, attention_weights = self.model.forward_single(tiles)
        predicted_class = logits.argmax().item()

        if target_class is None:
            target_class = predicted_class

        # Backward pass for target class
        class_score = logits[target_class]
        class_score.backward()

        # Generate CAM for each tile
        tile_cams = []

        for i in range(tiles.shape[0]):
            # Get gradients and activations for this tile
            # Note: activations and gradients are accumulated across all tiles
            # We need to extract features tile by tile to get individual CAMs
            pass

        # Alternative approach: Process tiles one by one
        tile_cams = self._generate_tile_cams(tiles, target_class)

        return tile_cams, attention_weights, predicted_class

    def _generate_tile_cams(self, tiles: torch.Tensor, target_class: int) -> np.ndarray:
        """Generate CAM for each tile individually."""
        tile_cams = []

        # CRITICAL: Temporarily enable gradients for frozen backbone
        # Store original requires_grad state
        original_requires_grad = {}
        for name, param in self.model.backbone.named_parameters():
            original_requires_grad[name] = param.requires_grad
            param.requires_grad = True

        for i in range(tiles.shape[0]):
            self.model.zero_grad()
            tile = tiles[i : i + 1]  # (1, 3, 224, 224)

            # Forward through backbone with gradients enabled
            features = self.model.backbone(tile)
            features = features.squeeze(-1).squeeze(-1)  # (1, 2048)

            # Continue through attention and classifier
            bag_repr, _ = self.model.attention(features)
            logits = self.model.classifier(bag_repr)

            # Backward for target class
            class_score = logits[target_class]
            class_score.backward(retain_graph=False)

            # Generate CAM from gradients and activations
            if self.gradients is not None and self.activations is not None:
                # Global average pooling of gradients
                weights = self.gradients.mean(dim=[2, 3], keepdim=True)  # (1, C, 1, 1)

                # Weighted combination of activation maps
                cam = (weights * self.activations).sum(
                    dim=1, keepdim=True
                )  # (1, 1, H, W)
                cam = F.relu(cam)  # Apply ReLU

                # Resize to tile size (224x224)
                cam = F.interpolate(
                    cam, size=(224, 224), mode="bilinear", align_corners=False
                )
                cam = cam.squeeze().cpu().numpy()

                # Normalize to [0, 1]
                cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
            else:
                cam = np.zeros((224, 224))

            tile_cams.append(cam)

        # Restore original requires_grad state for backbone
        for name, param in self.model.backbone.named_parameters():
            param.requires_grad = original_requires_grad[name]

        return np.array(tile_cams)


def visualize_cam_on_tiles(
    tiles: torch.Tensor,
    tile_cams: np.ndarray,
    attention_weights: torch.Tensor,
    predicted_class: int,
    true_class: int,
    idx_to_label: dict,
    n_tiles_to_show: int = 16,
    save_path: Optional[str] = None,
    show_comparison: bool = True,
    roi_mask: Optional[np.ndarray] = None,
    roi_densities: Optional[list] = None,
    orig_h: Optional[int] = None,
    orig_w: Optional[int] = None,
    tile_size: int = 224,
    stride: int = 112,
):
    """
    Visualize CAM heatmaps overlaid on tiles.

    Args:
        tiles: (N_tiles, 3, 224, 224) - original tiles
        tile_cams: (N_tiles, 224, 224) - CAM for each tile
        attention_weights: (N_tiles,) - attention weights
        predicted_class: Predicted class index
        true_class: True class index
        idx_to_label: Mapping from class index to label name
        n_tiles_to_show: Number of top-attention tiles to display
        save_path: Path to save the visualization (optional)
        show_comparison: Show original + overlay side-by-side (default: True)
    """
    # Sort tiles by attention weight (descending)
    top_indices = (
        torch.argsort(attention_weights, descending=True)[:n_tiles_to_show]
        .cpu()
        .numpy()
    )

    # Create figure - if comparison, use 2 columns per tile
    if show_comparison:
        n_cols = 8  # 4 tiles × 2 (original + overlay)
        n_rows = (n_tiles_to_show + 3) // 4  # 4 tiles per row
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 5 * n_rows))
        axes = axes.flatten()
    else:
        n_cols = 4
        n_rows = (n_tiles_to_show + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
        axes = axes.flatten() if n_tiles_to_show > 1 else [axes]

    for idx, tile_idx in enumerate(top_indices):
        if show_comparison:
            ax_original = axes[idx * 2]
            ax_overlay = axes[idx * 2 + 1]
        else:
            if idx >= len(axes):
                break
            ax_overlay = axes[idx]

        # Get tile and CAM
        tile = tiles[tile_idx].cpu().numpy().transpose(1, 2, 0)  # (224, 224, 3)
        cam = tile_cams[tile_idx]
        attention_weight = attention_weights[tile_idx].item()

        # Denormalize tile (ImageNet normalization)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        tile = tile * std + mean
        tile = np.clip(tile, 0, 1)

        # Enhance contrast for better visibility
        tile_enhanced = np.power(tile, 0.8)  # Gamma correction
        tile_enhanced = np.clip(tile_enhanced, 0, 1)

        # Add ROI mask overlay if provided
        if roi_mask is not None:
            # Calculate tile position in original image using CORRECT tiling logic
            # This must match the exact logic from data_module.py preprocessing
            padded_h, padded_w = roi_mask.shape[0], roi_mask.shape[1]

            # Use original dimensions if provided, otherwise estimate from mask
            if orig_h is None or orig_w is None:
                # Estimate from ROI mask (find last non-zero row/col)
                rows = np.any(roi_mask, axis=1)
                cols = np.any(roi_mask, axis=0)
                if np.any(rows) and np.any(cols):
                    orig_h_est = np.where(rows)[0][-1] + 1 if orig_h is None else orig_h
                    orig_w_est = np.where(cols)[0][-1] + 1 if orig_w is None else orig_w
                else:
                    orig_h_est = padded_h if orig_h is None else orig_h
                    orig_w_est = padded_w if orig_w is None else orig_w
            else:
                orig_h_est = orig_h
                orig_w_est = orig_w

            # Generate all valid tile positions WITH filtering (matching data_module.py)
            tile_positions_with_density = []
            for y in range(0, padded_h - tile_size + 1, stride):
                for x in range(0, padded_w - tile_size + 1, stride):
                    # Check if tile overlaps with original (non-padded) region
                    y_end_check = min(y + tile_size, orig_h_est)
                    x_end_check = min(x + tile_size, orig_w_est)
                    valid_h = max(0, y_end_check - y)
                    valid_w = max(0, x_end_check - x)

                    if valid_h == 0 or valid_w == 0:
                        continue  # Skip tiles in padded region

                    # Calculate ROI density
                    roi_tile = roi_mask[y : y + tile_size, x : x + tile_size]
                    valid_roi_tile = roi_tile[:valid_h, :valid_w]
                    roi_density_calc = np.sum(valid_roi_tile) / (valid_h * valid_w)

                    tile_positions_with_density.append((y, x, roi_density_calc))

            # Match tile_idx to position based on ROI density if available
            if roi_densities is not None and tile_idx < len(roi_densities):
                target_density = roi_densities[tile_idx]
                # Find best matching position
                best_idx = None
                best_diff = float("inf")
                for idx, (y, x, calc_density) in enumerate(tile_positions_with_density):
                    diff = abs(calc_density - target_density)
                    if diff < best_diff:
                        best_diff = diff
                        best_idx = idx

                if best_idx is not None and best_diff < 0.01:
                    y_start, x_start, _ = tile_positions_with_density[best_idx]
                    y_end = min(y_start + tile_size, padded_h)
                    x_end = min(x_start + tile_size, padded_w)
                else:
                    # Couldn't match, skip ROI overlay for this tile
                    tile_mask = None
                    y_start, x_start, y_end, x_end = None, None, None, None
            elif tile_idx < len(tile_positions_with_density):
                # No ROI densities, use direct indexing (less accurate)
                y_start, x_start, _ = tile_positions_with_density[tile_idx]
                y_end = min(y_start + tile_size, padded_h)
                x_end = min(x_start + tile_size, padded_w)
            else:
                # Tile index out of range
                tile_mask = None
                y_start, x_start, y_end, x_end = None, None, None, None

            # Extract corresponding mask region if we have valid coordinates
            if (
                y_start is not None
                and x_start is not None
                and y_end is not None
                and x_end is not None
                and y_end <= padded_h
                and x_end <= padded_w
            ):
                tile_mask = roi_mask[y_start:y_end, x_start:x_end]

                # Resize mask to match tile if needed
                if tile_mask.shape != (tile_size, tile_size):
                    tile_mask = cv2.resize(
                        tile_mask,
                        (tile_size, tile_size),
                        interpolation=cv2.INTER_NEAREST,
                    )

                # Create green overlay where mask is positive (cancerous regions)
                # Note: roi_mask is binarized to 0 or 1 during preprocessing
                mask_overlay = np.zeros_like(tile_enhanced)
                mask_normalized = (tile_mask > 0).astype(np.float32)
                mask_overlay[:, :, 1] = mask_normalized * 0.5  # Green channel
                tile_enhanced = np.clip(tile_enhanced + mask_overlay, 0, 1)
            else:
                # No valid mask region for this tile
                tile_mask = None

        # Create heatmap
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0

        # Overlay heatmap on enhanced tile
        overlay = 0.5 * tile_enhanced + 0.5 * heatmap
        overlay = np.clip(overlay, 0, 1)

        # Plot comparison
        if show_comparison:
            # Original tile
            ax_original.imshow(tile_enhanced)
            ax_original.set_title(f"Tile {tile_idx + 1}\n(Original)", fontsize=9)
            ax_original.axis("off")

            # Overlay
            ax_overlay.imshow(overlay)
            ax_overlay.set_title(
                f"Attn: {attention_weight:.4f}",
                fontsize=9,
                color="red" if attention_weight > 0.1 else "black",
                fontweight="bold",
            )
            ax_overlay.axis("off")
        else:
            # Just overlay
            ax_overlay.imshow(overlay)
            ax_overlay.set_title(
                f"Tile {tile_idx + 1}\nAttention: {attention_weight:.4f}", fontsize=10
            )
            ax_overlay.axis("off")

    # Hide unused subplots
    if show_comparison:
        start_idx = len(top_indices) * 2
    else:
        start_idx = len(top_indices)

    for idx in range(start_idx, len(axes)):
        axes[idx].axis("off")

    # Add overall title
    pred_label = idx_to_label[predicted_class]
    true_label = idx_to_label[true_class]
    correctness = "✓" if predicted_class == true_class else "✗"

    title_text = (
        f"{correctness} Predicted: {pred_label} | True: {true_label}\n"
        f"Grad-CAM Heatmaps - Top {n_tiles_to_show} Tiles by Attention"
    )
    if show_comparison:
        title_text += " (Left: Original | Right: Heatmap Overlay)"

    fig.suptitle(
        title_text,
        fontsize=14,
        fontweight="bold",
    )

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved CAM visualization to {save_path}")

    plt.show()


def visualize_attention_only(
    tiles: torch.Tensor,
    attention_weights: torch.Tensor,
    predicted_class: int,
    true_class: int,
    idx_to_label: dict,
    n_tiles_to_show: int = 16,
    save_path: Optional[str] = None,
):
    """
    Visualize tiles ranked by attention weights (no CAM heatmap).

    Simpler alternative when you just want to see which tiles got high attention.

    Args:
        tiles: (N_tiles, 3, 224, 224) - original tiles
        attention_weights: (N_tiles,) - attention weights
        predicted_class: Predicted class index
        true_class: True class index
        idx_to_label: Mapping from class index to label name
        n_tiles_to_show: Number of top-attention tiles to display
        save_path: Path to save the visualization (optional)
    """
    # Sort tiles by attention weight (descending)
    top_indices = (
        torch.argsort(attention_weights, descending=True)[:n_tiles_to_show]
        .cpu()
        .numpy()
    )

    # Create figure
    n_cols = 4
    n_rows = (n_tiles_to_show + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
    axes = axes.flatten() if n_tiles_to_show > 1 else [axes]

    for idx, tile_idx in enumerate(top_indices):
        if idx >= len(axes):
            break

        # Get tile
        tile = tiles[tile_idx].cpu().numpy().transpose(1, 2, 0)  # (224, 224, 3)
        attention_weight = attention_weights[tile_idx].item()

        # Denormalize tile (ImageNet normalization)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        tile = tile * std + mean
        tile = np.clip(tile, 0, 1)

        # Enhance contrast for better visibility
        tile = np.power(tile, 0.8)  # Gamma correction to brighten
        tile = np.clip(tile, 0, 1)

        # Plot with attention weight as colored border
        axes[idx].imshow(tile)

        # Color border by attention weight (green = high, red = low)
        border_color = plt.cm.RdYlGn(attention_weight)
        for spine in axes[idx].spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(4)

        axes[idx].set_title(
            f"Tile {tile_idx + 1}\nAttn: {attention_weight:.4f}", fontsize=10
        )
        axes[idx].axis("off")

    # Hide unused subplots
    for idx in range(len(top_indices), len(axes)):
        axes[idx].axis("off")

    # Add overall title
    pred_label = idx_to_label[predicted_class]
    true_label = idx_to_label[true_class]
    correctness = "✓" if predicted_class == true_class else "✗"

    fig.suptitle(
        f"{correctness} Predicted: {pred_label} | True: {true_label}\n"
        f"Top {n_tiles_to_show} Tiles by Attention Weight",
        fontsize=14,
        fontweight="bold",
    )

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved attention visualization to {save_path}")

    plt.show()


def analyze_sample_with_cam(
    model,
    tiles: torch.Tensor,
    true_class: int,
    idx_to_label: dict,
    sample_name: str = "sample",
    save_dir: Optional[str] = None,
    n_tiles_to_show: int = 16,
    use_cam: bool = True,
    roi_mask: Optional[np.ndarray] = None,
    roi_densities: Optional[list] = None,
    orig_h: Optional[int] = None,
    orig_w: Optional[int] = None,
    tile_size: int = 224,
    stride: int = 112,
):
    """
    Complete CAM analysis for a single sample.

    Args:
        model: ResNet50ABMIL model
        tiles: (N_tiles, 3, 224, 224) - tiles from a single WSI
        true_class: True class index
        idx_to_label: Mapping from class index to label name
        sample_name: Name for saving files
        save_dir: Directory to save visualizations
        n_tiles_to_show: Number of top tiles to display
        use_cam: Whether to use Grad-CAM (True) or just attention (False)
        roi_mask: Optional ROI mask array (H, W) to overlay on tiles
        tile_size: Size of each tile (default 224)
        stride: Stride used for tile extraction (default 112)

    Returns:
        predicted_class: Predicted class index
        attention_weights: Attention weights for all tiles
    """
    device = next(model.parameters()).device
    tiles = tiles.to(device)

    model.eval()

    if use_cam:
        # Generate Grad-CAM
        grad_cam = ABMIL_GradCAM(model)
        tile_cams, attention_weights, predicted_class = grad_cam.generate_cam(tiles)

        # Visualize
        save_path = (
            os.path.join(save_dir, f"{sample_name}_cam.png") if save_dir else None
        )
        visualize_cam_on_tiles(
            tiles=tiles,
            tile_cams=tile_cams,
            attention_weights=attention_weights,
            predicted_class=predicted_class,
            true_class=true_class,
            idx_to_label=idx_to_label,
            n_tiles_to_show=n_tiles_to_show,
            save_path=save_path,
            roi_mask=roi_mask,
            roi_densities=roi_densities,
            orig_h=orig_h,
            orig_w=orig_w,
            tile_size=tile_size,
            stride=stride,
        )
    else:
        # Just use attention weights
        with torch.no_grad():
            logits, attention_weights = model.forward_single(tiles)
            predicted_class = logits.argmax().item()

        # Visualize
        save_path = (
            os.path.join(save_dir, f"{sample_name}_attention.png") if save_dir else None
        )
        visualize_attention_only(
            tiles=tiles,
            attention_weights=attention_weights,
            predicted_class=predicted_class,
            true_class=true_class,
            idx_to_label=idx_to_label,
            n_tiles_to_show=n_tiles_to_show,
            save_path=save_path,
        )

    return predicted_class, attention_weights


def batch_cam_analysis(
    model,
    dataloader,
    idx_to_label: dict,
    save_dir: str = "cam_visualizations",
    max_samples: int = 20,
    n_tiles_to_show: int = 16,
    use_cam: bool = True,
    analyze_errors_only: bool = False,
):
    """
    Perform CAM analysis on multiple samples from a dataloader.

    Args:
        model: ResNet50ABMIL model
        dataloader: DataLoader providing (tiles_list, targets) batches
        idx_to_label: Mapping from class index to label name
        save_dir: Directory to save visualizations
        max_samples: Maximum number of samples to analyze
        n_tiles_to_show: Number of top tiles to display per sample
        use_cam: Whether to use Grad-CAM (True) or just attention (False)
        analyze_errors_only: Only analyze misclassified samples

    Returns:
        results: List of (sample_idx, predicted, true, correct) tuples
    """
    os.makedirs(save_dir, exist_ok=True)

    device = next(model.parameters()).device
    model.eval()

    results = []
    samples_analyzed = 0

    print(f"Starting CAM analysis (max {max_samples} samples)...")
    print(f"Mode: {'Grad-CAM' if use_cam else 'Attention-only'}")
    print(f"Filter: {'Errors only' if analyze_errors_only else 'All samples'}")
    print("=" * 60)

    for batch_idx, batch_data in enumerate(dataloader):
        if samples_analyzed >= max_samples:
            break

        # Unpack batch
        if len(batch_data) == 4:
            tiles_list, targets, _, roi_masks_list = batch_data
        elif len(batch_data) == 3:
            tiles_list, targets, _ = batch_data
            roi_masks_list = [None] * len(tiles_list)
        else:
            tiles_list, targets = batch_data
            roi_masks_list = [None] * len(tiles_list)

        # Process each sample in batch
        for i, (tiles, target, roi_mask) in enumerate(
            zip(tiles_list, targets, roi_masks_list)
        ):
            if samples_analyzed >= max_samples:
                break

            tiles = tiles.to(device)
            true_class = target.item()

            # Quick prediction to check if we should analyze
            if analyze_errors_only:
                with torch.no_grad():
                    logits, _ = model.forward_single(tiles)
                    pred_class = logits.argmax().item()
                    if pred_class == true_class:
                        continue  # Skip correct predictions

            # Perform CAM analysis
            sample_name = f"sample_{batch_idx * dataloader.batch_size + i:04d}"

            predicted_class, attention_weights = analyze_sample_with_cam(
                model=model,
                tiles=tiles,
                true_class=true_class,
                idx_to_label=idx_to_label,
                sample_name=sample_name,
                save_dir=save_dir,
                n_tiles_to_show=n_tiles_to_show,
                use_cam=use_cam,
                roi_mask=roi_mask,
            )

            is_correct = predicted_class == true_class
            results.append((sample_name, predicted_class, true_class, is_correct))
            samples_analyzed += 1

            status = "✓" if is_correct else "✗"
            print(
                f"{status} {sample_name}: Pred={idx_to_label[predicted_class]}, "
                f"True={idx_to_label[true_class]}"
            )

    print("=" * 60)
    print(f"Analyzed {samples_analyzed} samples. Visualizations saved to {save_dir}/")

    # Summary statistics
    correct = sum(1 for _, _, _, c in results if c)
    accuracy = correct / len(results) if results else 0
    print(f"Accuracy: {accuracy:.2%} ({correct}/{len(results)})")

    return results
