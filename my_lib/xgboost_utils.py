import copy
import numpy as np
import torch
import xgboost as xgb
from sklearn.metrics import classification_report, f1_score, accuracy_score
from tqdm import tqdm

def train_xgboost_head(model, train_loader, val_loader, dataset_info, device, hyperparams_dict, history):
    """
    Trains an XGBoost classifier on top of the features extracted by the CNN backbone.
    """
    
    # Check if XGBoost training is enabled in hyperparameters
    if not hyperparams_dict.get("use_xgboost_head", False):
        return

    print("\n" + "=" * 60)
    print("XGBOOST HYBRID TRAINING ACTIVATED")
    print("=" * 60)

    # ---------------------------------------------------------
    # 1. PREPARE CNN MODEL (FEATURE EXTRACTOR)
    # ---------------------------------------------------------
    # Create a copy of the trained model to avoid modifying the original one
    cnn_extractor = copy.deepcopy(model)
    cnn_extractor.eval()
    cnn_extractor.to(device)

    print("-> Configuring CNN as Feature Extractor...")

    # Remove the final classification layer to get raw features (embeddings)
    # Check architecture type (ResNet vs EfficientNet/MONAI)
    if hasattr(cnn_extractor, 'backbone'):
        if hasattr(cnn_extractor.backbone, 'fc'): # ResNet standard
            cnn_extractor.backbone.fc = torch.nn.Identity()
        elif hasattr(cnn_extractor.backbone, '_fc'): # EfficientNet (MONAI/timm)
            cnn_extractor.backbone._fc = torch.nn.Identity()
        elif hasattr(cnn_extractor.backbone, 'classifier'): # Other generic models
            cnn_extractor.backbone.classifier = torch.nn.Identity()
    
    print("-> CNN Feature Extractor ready.")

    # ---------------------------------------------------------
    # 2. FEATURE EXTRACTION FUNCTION
    # ---------------------------------------------------------
    def extract_features_from_loader(loader, model, device):
        features_list = []
        labels_list = []
        
        with torch.no_grad():
            pbar = tqdm(loader, desc="Extracting features")
            
            for inputs, targets in pbar:
                inputs = inputs.to(device)
                
                # Forward pass: getting features instead of logits
                outputs = model(inputs)
                
                # Move to CPU and convert to numpy
                features_list.append(outputs.cpu().numpy())
                labels_list.append(targets.numpy())
                
        return np.vstack(features_list), np.concatenate(labels_list)

    # ---------------------------------------------------------
    # 3. EXTRACT FEATURES
    # ---------------------------------------------------------
    # We use the existing loaders. Note: train_loader usually has shuffling enabled.
    # For XGBoost it doesn't matter, but ensure the mapping X -> y remains consistent (it does here).
    
    print("Extracting features from Training Set...")
    X_train, y_train = extract_features_from_loader(train_loader, cnn_extractor, device)
    
    print("Extracting features from Validation Set...")
    X_val, y_val = extract_features_from_loader(val_loader, cnn_extractor, device)
    
    print(f"Training Features Shape: {X_train.shape}")
    print(f"Validation Features Shape: {X_val.shape}")

    # ---------------------------------------------------------
    # 4. TRAIN XGBOOST
    # ---------------------------------------------------------
    print("\nTraining XGBoost...")
    
    # Detect if we can use GPU acceleration for XGBoost
    xgb_device = "cuda" if device.type == "cuda" else "cpu"
    # 'hist' is generally faster; use 'gpu_hist' if you explicitly have old xgboost version, 
    # but modern versions handle "device='cuda'" with tree_method='hist'.
    
    xgb_clf = xgb.XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=1,
        gamma=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective='multi:softmax',
        num_class=dataset_info['num_classes'],
        tree_method='hist', 
        device=xgb_device,
        random_state=hyperparams_dict['seed']
    )

    xgb_clf.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        early_stopping_rounds=20,
        verbose=True
    )

    # ---------------------------------------------------------
    # 5. EVALUATION
    # ---------------------------------------------------------
    print("\nEvaluating XGBoost...")
    y_pred = xgb_clf.predict(X_val)
    
    xgb_f1 = f1_score(y_val, y_pred, average='weighted')
    xgb_acc = accuracy_score(y_val, y_pred)
    
    print(f"XGBoost Validation Accuracy: {xgb_acc:.4f}")
    print(f"XGBoost Validation F1 Score: {xgb_f1:.4f}")
    
    print("\nClassification Report:")
    # Ensure target names list matches the indices order
    target_names = [dataset_info['idx_to_label'][i] for i in range(len(dataset_info['idx_to_label']))]
    print(classification_report(y_val, y_pred, target_names=target_names))
    
    # ---------------------------------------------------------
    # 6. COMPARISON & SAVING
    # ---------------------------------------------------------
    # Retrieve best CNN result from history
    cnn_best_f1 = max(history['val_f1'])
    print(f"\nComparison: Pure CNN ({cnn_best_f1:.4f}) vs Hybrid XGBoost ({xgb_f1:.4f})")
    
    if xgb_f1 > cnn_best_f1:
        print("🚀 The hybrid approach outperformed the pure CNN!")
        save_path = f"models/{hyperparams_dict['experiment_name']}_xgboost.json"
        xgb_clf.save_model(save_path)
        print(f"XGBoost model saved to: {save_path}")
    else:
        print("The pure CNN performed better. XGBoost model not saved.")