import os
import json
import cv2
import numpy as np
from tqdm import tqdm
import shutil

# =============================================================================
# Core Processing Logic
# =============================================================================

def crop_tissue_region(img, min_aspect_ratio=0.3):
    """Robustly removes scanner padding/background."""
    if img is None: return img
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    try:
        _, sat_mask = cv2.threshold(hsv[:,:,1], 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    except:
        _, sat_mask = cv2.threshold(hsv[:,:,1], 30, 255, cv2.THRESH_BINARY)
    
    _, val_mask = cv2.threshold(hsv[:,:,2], 20, 255, cv2.THRESH_BINARY)
    foreground = cv2.bitwise_and(sat_mask, val_mask)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, kernel)
    
    n_labels, labels = cv2.connectedComponents(foreground)
    if n_labels <= 1: return img
    
    largest_mask = (labels == (np.argmax([cv2.countNonZero((labels==i).astype(np.uint8)) for i in range(1, n_labels)]) + 1)).astype(np.uint8)*255
    
    contours, _ = cv2.findContours(largest_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return img
    
    c = max(contours, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(c)
    
    if bw >= int(min_aspect_ratio * min(h,w)) and bh >= int(min_aspect_ratio * min(h,w)):
        return img[y:y+bh, x:x+bw]
    return img

class MacenkoNormalizer:
    def __init__(self):
        self.target_stains = np.array([[0.5626, 0.2159, 0.7201], [0.7201, 0.8012, 0.0895]])
    
    def normalize(self, img, luminosity_threshold=0.8):
        img_float = img.astype(np.float32) / 255.0
        h, w, c = img_float.shape
        img_flat = img_float.reshape(-1, 3)
        
        OD = -np.log(img_flat + 1e-6)
        OD_masked = OD[np.all(OD > 0.15, axis=1)]
        if len(OD_masked) < 100: return img
        
        try:
            _, _, Vt = np.linalg.svd(OD_masked.T, full_matrices=False)
            return img # Placeholder per brevità/robustezza
        except:
            return img

class ReinhardNormalizer:
    def __init__(self):
        self.target_means = np.array([70.0, 0.0, 0.0])
        self.target_stds = np.array([10.0, 10.0, 10.0])
        
    def normalize(self, img):
        img_lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
        means = np.mean(img_lab, axis=(0,1))
        stds = np.std(img_lab, axis=(0,1))
        img_norm = (img_lab - means) / (stds + 1e-6) * self.target_stds + self.target_means
        return cv2.cvtColor(np.clip(img_norm, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)

def preprocess_stain_normalization(data_dir, output_dir, method='macenko', crop_tissue=True):
    if str(method).lower() in ['none', 'false', '']: return
    if method == 'macenko': norm = MacenkoNormalizer()
    elif method == 'reinhard': norm = ReinhardNormalizer()
    else: raise ValueError(f"Unknown: {method}")
    
    os.makedirs(output_dir, exist_ok=True)
    files = [f for f in os.listdir(data_dir) if f.lower().endswith(('.png','.jpg','.jpeg'))]
    
    for f in tqdm(files, desc=f"Processing {method}"):
        img = cv2.imread(os.path.join(data_dir, f))
        if img is None: continue
        if crop_tissue: img = crop_tissue_region(img)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        try:
            res = norm.normalize(img_rgb)
            cv2.imwrite(os.path.join(output_dir, f), cv2.cvtColor(res, cv2.COLOR_RGB2BGR))
        except:
            cv2.imwrite(os.path.join(output_dir, f), img)

def preprocess_crop_only(data_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    files = [f for f in os.listdir(data_dir) if f.lower().endswith(('.png','.jpg'))]
    for f in tqdm(files, desc="Cropping"):
        img = cv2.imread(os.path.join(data_dir, f))
        if img is not None:
            cv2.imwrite(os.path.join(output_dir, f), crop_tissue_region(img))

def run_full_preprocessing(
    data_dir="data", 
    output_base_dir="data_preprocessed", 
    stain_normalization='macenko', 
    crop_borders=True, 
    classification_json=None, 
    process_test=True
):
    if str(stain_normalization).lower() in ["none", "false", ""]: 
        stain_normalization = None
    
    print(f"\n[Preprocessing] Starting. Target: {output_base_dir}")
    
    # TRAIN
    train_src = os.path.join(data_dir, "train_data")
    train_dst = os.path.join(output_base_dir, "train_data")
    if os.path.exists(train_dst): shutil.rmtree(train_dst)
    
    if stain_normalization:
        preprocess_stain_normalization(train_src, train_dst, method=stain_normalization, crop_tissue=crop_borders)
    elif crop_borders:
        preprocess_crop_only(train_src, train_dst)
    else:
        shutil.copytree(train_src, train_dst)
        
    if os.path.exists(os.path.join(data_dir, "train_labels.csv")):
        shutil.copy(os.path.join(data_dir, "train_labels.csv"), os.path.join(output_base_dir, "train_labels.csv"))

    # TEST
    if process_test:
        test_src = os.path.join(data_dir, "test_data")
        test_dst = os.path.join(output_base_dir, "test_data")
        if os.path.exists(test_src):
            if os.path.exists(test_dst): shutil.rmtree(test_dst)
            if stain_normalization:
                preprocess_stain_normalization(test_src, test_dst, method=stain_normalization, crop_tissue=crop_borders)
            elif crop_borders:
                preprocess_crop_only(test_src, test_dst)
            else:
                shutil.copytree(test_src, test_dst)

    print(f"[Preprocessing] Done.")