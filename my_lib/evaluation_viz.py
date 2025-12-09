import cv2
import os
import random
import json
import shutil
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def display_random_images(path="./data/training"):
    """
    Display random sample images from each class folder in a grid layout.
    
    This utility function is useful for quick dataset exploration and visualization.
    Displays 3 random images from each class in a grid for visual inspection.
    
    Args:
        path: Root path containing class subfolders (default: "./data/training")
              Expected structure: path/class_name_1/, path/class_name_2/, etc.
    
    Returns:
        None (displays matplotlib figures)
    
    Example:
        display_random_images("./data/train_data")
        # Shows 3 random images from each class
    """
    folder = os.listdir(path)

    for f in folder:
        class_dir = os.path.join(path, f)
        files = os.listdir(class_dir)
        images = random.sample(files, 3)  # prendi 3 immagini a caso

        plt.figure(figsize=(10, 10))
        print(f)
        for i, filename in enumerate(images):
            img = Image.open(os.path.join(class_dir, filename))
            plt.subplot(3, 3, i + 1)
            plt.imshow(img)
            plt.title(filename)
            plt.axis("off")
        plt.show()

def overlap_images_with_mask(source_dir="./data/train_data", overlapped_dir="./data/overlapped_data"):
    """
    Overlay binary masks onto images with a colored tint for visualization.
    
    This function loads image-mask pairs and creates a blended visualization where
    masked regions are highlighted with a cyan color overlay. Useful for:
    - Visualizing tissue region annotations
    - Quality checking mask accuracy
    - Creating diagnostic overlays for manual review
    
    Process:
    1. Finds matching image and mask pairs (img_*.png and mask_*.png)
    2. Creates colored overlay in masked regions
    3. Blends overlay with original image
    4. Saves result to output directory
    
    Args:
        source_dir: Directory containing image and mask files (default: "./data/train_data")
                   Expected: img_001.png, mask_001.png, img_002.png, mask_002.png, etc.
        overlapped_dir: Output directory for blended images (default: "./data/overlapped_data")
    
    Returns:
        None (saves blended images to disk)
    
    Note:
        - Color: Cyan (0, 255, 255) in BGR format
        - Alpha: 0.5 (50% overlay transparency)
        - Skips image-mask pairs with mismatched dimensions
    """
    os.makedirs(overlapped_dir, exist_ok=True)
    files = sorted([f for f in os.listdir(source_dir) if f.startswith("img_") and f.endswith(".png")])
    
    processed_count = 0
    alpha = 0.5
    color = (255, 255, 0)  # Cyan (B, G, R)

    for filename in files:
        mask_filename = filename.replace("img_", "mask_")
        img_path = os.path.join(source_dir, filename)
        mask_path = os.path.join(source_dir, mask_filename)

        if not os.path.exists(mask_path):
            continue

        img = cv2.imread(img_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if img is None or mask is None:
            continue

        if img.shape[:2] != mask.shape[:2]:
            print(f"ERROR: Size mismatch for {filename}")
            continue

        # Create overlay
        colored_overlay = np.zeros_like(img)
        colored_overlay[:] = color
        mask_indices = mask > 0
        
        overlay_image = img.copy()
        overlay_image[mask_indices] = colored_overlay[mask_indices]
        
        # Blend and save
        final_output = cv2.addWeighted(overlay_image, alpha, img, 1 - alpha, 0)
        cv2.imwrite(os.path.join(overlapped_dir, filename), final_output)
        processed_count += 1
    
    print(f"Processed {processed_count} images.")

def find_mirrored_images(image_dir="./data/train_data", json_path="./manual_fix_classification_report.json"):
    """
    Detect geometric duplicate images (flips, rotations, resizes) in the dataset.
    
    This function identifies images that are geometric transformations of each other
    using image fingerprinting. It checks all 8 transformations from the dihedral group D4:
    - Identity (original)
    - Horizontal flip
    - Vertical flip
    - 180° rotation
    - 90° clockwise rotation
    - 90° counterclockwise rotation
    - Transpose (diagonal flip)
    - Anti-transpose (anti-diagonal flip)
    
    Why it matters:
    - Duplicate or near-duplicate images can artificially inflate validation metrics
    - Geometric duplicates might not be apparent from filenames
    - Dataset cleaning improves model generalization
    
    Algorithm:
    1. Normalize each image to 16x16 fingerprint (ignores scale/minor cropping)
    2. Generate all 8 geometric variants of each fingerprint
    3. Compare against previously seen images
    4. Record matches with transformation type
    5. Save results to JSON file
    
    Args:
        image_dir: Directory containing training images (default: "./data/train_data")
        json_path: Path to JSON file for storing results (default: "./manual_fix_classification_report.json")
    
    Returns:
        None (updates/creates JSON file with 'geometric_duplicates' key)
    
    Output format (JSON):
        {
            "geometric_duplicates": [
                ["img_current.png", "img_match.png", "flip_horizontal"],
                ["img_other.png", "img_ref.png", "rotate_90_cw"],
                ...
            ]
        }
    """
    # Load or initialize JSON
    if os.path.exists(json_path):
        with open(json_path, 'r') as f:
            data = json.load(f)
    else:
        data = {}

    seen_hashes = {}
    geometric_duplicates = []
    
    # Filter for valid images, ignoring masks
    files = sorted([f for f in os.listdir(image_dir) 
                    if f.lower().endswith(('.png', '.jpg', '.jpeg')) and "mask" not in f])
    
    print(f"Analyzing {len(files)} images for geometric duplicates...")

    for filename in files:
        img = cv2.imread(os.path.join(image_dir, filename), cv2.IMREAD_GRAYSCALE)
        if img is None: continue

        # Resize to 16x16 to normalize scale and ignore minor cropping
        try:
            fingerprint = cv2.resize(img, (16, 16))
        except Exception:
            continue

        # Generate 8 geometric variants (Dihedral Group D4)
        variants = {
            'duplicate_resized': fingerprint.tobytes(),
            'flip_horizontal': cv2.flip(fingerprint, 1).tobytes(),
            'flip_vertical': cv2.flip(fingerprint, 0).tobytes(),
            'rotate_180': cv2.rotate(fingerprint, cv2.ROTATE_180).tobytes(),
            'rotate_90_cw': cv2.rotate(fingerprint, cv2.ROTATE_90_CLOCKWISE).tobytes(),
            'rotate_90_ccw': cv2.rotate(fingerprint, cv2.ROTATE_90_COUNTERCLOCKWISE).tobytes(),
            'transpose_diag': cv2.transpose(fingerprint).tobytes(),
            'transpose_anti_diag': cv2.rotate(cv2.flip(fingerprint, 1), cv2.ROTATE_90_CLOCKWISE).tobytes()
        }

        found_match = False
        for relation, v_hash in variants.items():
            if v_hash in seen_hashes:
                match_name = seen_hashes[v_hash]
                if match_name != filename:
                    geometric_duplicates.append([filename, match_name, relation])
                    found_match = True
                    break 
        
        if not found_match:
            seen_hashes[variants['duplicate_resized']] = filename

    # Update JSON
    # Remove obsolete keys if present
    for k in ['mirrored_pairs', 'geometric_pairs']:
        data.pop(k, None)

    data['geometric_duplicates'] = geometric_duplicates

    with open(json_path, 'w') as f:
        json.dump(data, f, indent=4)
        
    print(f"Analysis complete. Found {len(geometric_duplicates)} duplicates. JSON updated.")

def copy_mirrored_pairs_to_folder(json_path="./manual_fix_classification_report.json", 
                                        source_dir="./data/train_data", 
                                        output_base_dir="./data/mirrored_pairs"):
    """
    Organize detected geometric duplicate pairs into separate folders for manual review.
    
    This function reads the 'geometric_duplicates' list from JSON (produced by find_mirrored_images)
    and creates organized subfolders, each containing one duplicate pair. Useful for:
    - Manual verification of detected duplicates
    - Deciding which image to keep/remove
    - Quality assurance on dataset cleaning
    
    Folder structure created:
        output_base_dir/
        ├── pair_000_flip_horizontal/
        │   ├── img_current.png
        │   └── img_match.png
        ├── pair_001_rotate_90_cw/
        │   ├── img_other.png
        │   └── img_ref.png
        └── pair_002_duplicate_resized/
            └── img_sample.png
    
    Args:
        json_path: Path to JSON with geometric_duplicates list 
                  (default: "./manual_fix_classification_report.json")
        source_dir: Source directory containing original images (default: "./data/train_data")
        output_base_dir: Base directory for organizing pairs (default: "./data/mirrored_pairs")
    
    Returns:
        None (creates folders and copies image pairs to disk)
    
    Note:
        - Skips pairs where source images don't exist
        - Folder names include the transformation type for easy identification
        - Gracefully handles errors and logs them
    """
    if not os.path.exists(json_path) or not os.path.exists(source_dir):
        print("Error: JSON or Source Directory not found.")
        return

    with open(json_path, 'r') as f:
        data = json.load(f)

    # Retrieve pairs (supporting legacy key names)
    pairs = data.get('geometric_duplicates', data.get('mirrored_pairs', []))
    
    if not pairs:
        print("No duplicates found in JSON.")
        return

    print(f"Organizing {len(pairs)} pairs into {output_base_dir}...")
    os.makedirs(output_base_dir, exist_ok=True)
    copied_count = 0

    for i, (img_current, img_match, relation_type) in enumerate(pairs):
        folder_name = f"pair_{i:03d}_{relation_type}"
        pair_dir = os.path.join(output_base_dir, folder_name)
        os.makedirs(pair_dir, exist_ok=True)

        src_current = os.path.join(source_dir, img_current)
        src_match = os.path.join(source_dir, img_match)

        try:
            if os.path.exists(src_current):
                shutil.copy2(src_current, os.path.join(pair_dir, img_current))
            
            if img_current != img_match and os.path.exists(src_match):
                shutil.copy2(src_match, os.path.join(pair_dir, img_match))
            
            copied_count += 1
        except Exception as e:
            print(f"Error copying pair {i}: {e}")

    print(f"Operation complete. Copied {copied_count} groups.")


def visualize_decision_heatmap(model, images_tensor, original_images, idx_to_label, 
                               target_class=None, img_size=384, device='cpu', num_images=5):
    """
    Visualize Class Activation Maps (CAM) - decision heatmaps showing which regions 
    the neural network focuses on for classification.
    
    This function creates visual explanations of model predictions by:
    1. Hooking into the last feature map layer during forward pass
    2. Computing weighted combinations of feature maps using final layer weights
    3. Overlaying the resulting activation maps on original images
    4. Displaying which regions the model considers important for each class
    
    CAM Interpretation:
    - Red/bright regions: High model activation (regions important for prediction)
    - Blue/dark regions: Low model activation (regions less important)
    - Allows understanding if the model focuses on meaningful tissue features
    
    Why CAM matters:
    - Model interpretability: Understand what the network learned
    - Sanity check: Verify model focuses on relevant tissue regions
    - Debugging: Identify when model makes predictions based on artifacts
    - Trust: Build confidence in model decisions for clinical use
    
    Algorithm:
    1. Register forward hook on last convolutional layer
    2. Forward pass through model to get activations
    3. Extract weights from final fully connected layer
    4. Compute CAM = sum(weights[class] * activation_maps)
    5. Normalize and overlay on original image with colormap
    
    Args:
        model: Trained PyTorch classifier model
               Expected structure: model.classifier or similar with final linear layer
        images_tensor: Preprocessed images tensor (batch_size, 3, H, W)
                      Should be normalized with ImageNet stats
        original_images: Original images for visualization (batch_size, H, W, 3)
                        In RGB format (0-255)
        idx_to_label: Dictionary mapping class indices to class names
                     (e.g., {0: 'HER2(+)', 1: 'Luminal A', ...})
        target_class: Optional specific class to visualize CAM for.
                     If None, uses predicted class for each image
        img_size: Size of processed images (default: 384)
        device: Device to run model on ('cpu', 'cuda', 'mps', or 'xla' for TPU)
        num_images: Number of images to visualize (default: 5)
    
    Returns:
        None (displays matplotlib figure with CAM overlays)
    
    Example:
        visualize_decision_heatmap(

            model=trained_model,
            images_tensor=preprocessed_batch,
            original_images=original_batch,
            idx_to_label={0: 'HER2(+)', 1: 'Luminal A', 2: 'Luminal B', 3: 'Triple negative'},
            device='cuda',  # or 'mps', 'xla', 'cpu'
            num_images=5
        )
    """
    import torch
    
    model.eval()
    
    # Determine the feature extraction layer based on model structure
    target_layer = None
    try:
        if hasattr(model, 'backbone'):
            backbone = model.backbone
            # ResNet18 backbone has attributes like layer4
            if hasattr(backbone, 'layer4'):
                # Get the last block of the last layer
                target_layer = backbone.layer4[-1].conv2
            # EfficientNet from MONAI has a different structure
            elif hasattr(backbone, '_conv_head'):
                # MONAI EfficientNet uses _conv_head as the final conv layer
                target_layer = backbone._conv_head
            elif hasattr(backbone, 'features'):
                # Generic fallback for models with features attribute
                target_layer = backbone.features[-1]
    except (AttributeError, IndexError) as e:
        print(f"Warning: Could not access target layer attributes: {e}. Skipping CAM visualization.")
        return
    
    if target_layer is None:
        print(f"Warning: Could not identify feature extraction layer in model {type(model).__name__}. Skipping CAM visualization.")
        return
    
    # Storage for activations captured from hook
    activations = []
    
    def hook_fn(module, input, output):
        """Capture feature maps during forward pass."""
        activations.append(output.detach())
    
    # Register forward hook to capture activations
    handle = target_layer.register_forward_hook(hook_fn)
    
    try:
        # Extract final layer weights for CAM computation
        fc_weights = None
        
        if hasattr(model, 'backbone'):
            backbone = model.backbone
            # ResNet18 has 'fc' attribute
            if hasattr(backbone, 'fc'):
                fc_layer = backbone.fc
                if isinstance(fc_layer, torch.nn.Sequential):
                    fc_weights = fc_layer[-1].weight.data.cpu().numpy()
                else:
                    fc_weights = fc_layer.weight.data.cpu().numpy()
            # EfficientNet from MONAI has '_fc' attribute
            elif hasattr(backbone, '_fc'):
                fc_layer = backbone._fc
                if isinstance(fc_layer, torch.nn.Sequential):
                    fc_weights = fc_layer[-1].weight.data.cpu().numpy()
                else:
                    fc_weights = fc_layer.weight.data.cpu().numpy()
        elif hasattr(model, 'classifier'):
            fc_layer = model.classifier
            if isinstance(fc_layer, torch.nn.Sequential):
                fc_weights = fc_layer[-1].weight.data.cpu().numpy()
            else:
                fc_weights = fc_layer.weight.data.cpu().numpy()
        elif hasattr(model, 'fc'):
            fc_weights = model.fc.weight.data.cpu().numpy()
        
        if fc_weights is None:
            print("Error: Could not find final classification layer")
            print(f"Model structure: {type(model)}")
            if hasattr(model, 'backbone'):
                print(f"Backbone attributes: {[attr for attr in dir(model.backbone) if not attr.startswith('__')][:30]}")
            return
        
        # Forward pass to generate predictions and capture activations
        with torch.no_grad():
            outputs = model(images_tensor.to(device))
            predictions = outputs.argmax(dim=1).cpu().numpy()
            # Keep outputs on device for later probability calculation
            outputs_device = outputs
        
        # Get captured feature maps
        if len(activations) == 0:
            print("Error: No activations captured. Check model architecture.")
            return
        
        feature_maps = activations[0].cpu().numpy()
        
        # Determine visualization grid size
        num_to_display = min(num_images, len(images_tensor))
        
        if num_to_display <= 5:
            fig_rows, fig_cols = 1, num_to_display
            figsize = (num_to_display * 4, 4)
        else:
            fig_rows = (num_to_display + 4) // 5  # Ceiling division
            fig_cols = 5
            figsize = (20, fig_rows * 4)
        
        fig, axes = plt.subplots(fig_rows, fig_cols, figsize=figsize)
        
        # Ensure axes is always 1D for consistent indexing
        if fig_rows * fig_cols == 1:
            axes = np.array([axes])
        else:
            axes = axes.flatten()
        
        title_suffix = f"Class: {idx_to_label[target_class]}" if target_class is not None else "Predicted Class"
        fig.suptitle(f'Neural Network Decision Heatmaps - {title_suffix}',
                    fontsize=16, fontweight='bold')
        
        # Visualize CAM for each image
        for i in range(num_to_display):
            ax = axes[i]
            
            # Determine which class to visualize CAM for
            class_idx = target_class if target_class is not None else predictions[i]
            
            # Compute weighted activation map (CAM)
            # CAM = sum over channels: (weight_channel * activation_channel)
            cam = np.zeros(feature_maps.shape[2:], dtype=np.float32)
            for channel_idx, weight in enumerate(fc_weights[class_idx]):
                cam += weight * feature_maps[i, channel_idx]
            
            # Apply ReLU to keep only positive activations
            cam = np.maximum(cam, 0)

            # Normalize to [0, 1]
            cam_max = cam.max()
            if cam_max > 0:
                cam = cam / cam_max

            # Prepare the true original image without resizing so overlay matches exactly
            orig_img = original_images[i]
            if isinstance(orig_img, torch.Tensor):
                orig_img = orig_img.detach().cpu().numpy()
            else:
                orig_img = np.asarray(orig_img)

            is_chw = orig_img.ndim == 3 and orig_img.shape[0] in [1, 3, 4]

            # Normalize and convert to uint8 for consistent display
            if orig_img.dtype != np.uint8:
                orig_max = float(orig_img.max()) if orig_img.size else 0.0
                clip_high = 1.0 if orig_max <= 1.0 else 255.0
                orig_img = np.clip(orig_img, 0, clip_high)
                if clip_high == 1.0:
                    orig_img = (orig_img * 255.0).astype(np.uint8)
                else:
                    orig_img = orig_img.astype(np.uint8)

            if is_chw:
                orig_img = np.transpose(orig_img, (1, 2, 0))
            if orig_img.ndim == 3 and orig_img.shape[2] == 1:
                orig_img = orig_img[:, :, 0]

            h, w = orig_img.shape[:2]
            cam = cv2.resize(cam, (w, h))
            
            # Normalize image to [0, 1] range for blending
            img_normalized = orig_img / 255.0 if orig_img.dtype == np.uint8 else orig_img
            if img_normalized.ndim == 2:
                # Convert grayscale to RGB by repeating
                img_normalized = np.stack([img_normalized] * 3, axis=2)
            
            # Apply turbo colormap to CAM to get RGB heatmap
            cmap = plt.cm.get_cmap('turbo')
            cam_colored = cmap(cam)[:, :, :3]  # RGB only, no alpha
            
            # Blend: original image with heatmap overlay
            # Use alpha blending: result = (1-alpha) * image + alpha * heatmap
            alpha = 0.6  # CAM contribution
            blended = (1 - alpha) * img_normalized + alpha * cam_colored
            blended = np.clip(blended, 0, 1)
            
            # Display the blended result
            ax.imshow(blended, interpolation='bilinear')
            
            # Add prediction info to title
            # Convert logits to probabilities using softmax
            probs = torch.softmax(outputs_device[i], dim=0)
            conf = probs[class_idx].cpu().numpy() * 100
            ax.set_title(f"{idx_to_label[class_idx]}\n({conf:.1f}%)", 
                        fontsize=12, fontweight='bold')
            ax.axis('off')
        
        # Hide any unused subplots
        for j in range(num_to_display, len(axes)):
            axes[j].axis('off')
        
        plt.tight_layout()
        plt.show()
        
    finally:
        # Always remove the hook to prevent memory leaks
        handle.remove()


