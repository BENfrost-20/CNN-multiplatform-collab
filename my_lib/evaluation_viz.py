import cv2
import os
import random
import json
import shutil
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def display_random_images(path="./data/training"):
    folder = os.listdir(path)

    for f in folder:
        files = os.listdir(os.path.join(path, f))
        images = random.sample(files, 3)  # prendi 3 immagini a caso

        plt.figure(figsize=(10, 10))
        print(f)
        for i, filename in enumerate(images):
            img = Image.open(os.path.join(folder_path, filename))
            plt.subplot(3, 3, i + 1)
            plt.imshow(img)
            plt.title(filename)
            plt.axis("off")
        plt.show()

def overlap_images_with_mask(source_dir="./data/train_data", overlapped_dir="./data/overlapped_data"):
    """Overlays masks onto images using a cyan tint and saves them."""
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
    Identifies images that are geometric transformations (rotations, flips, resizes) 
    of others and updates the JSON file.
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
    Reads 'geometric_duplicates' from JSON and copies pairs into organized subfolders.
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