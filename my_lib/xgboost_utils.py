import copy
import numpy as np
import torch
import xgboost as xgb
from sklearn.metrics import classification_report, f1_score, accuracy_score
from tqdm import tqdm
import json
import os

# --- Helper Functions ---
def _prepare_feature_extractor(model, device):
    """Prepara il modello CNN rimuovendo l'ultimo layer per estrarre le feature."""
    cnn_extractor = copy.deepcopy(model)
    cnn_extractor.eval()
    cnn_extractor.to(device)

    # Rimuove il layer di classificazione finale
    if hasattr(cnn_extractor, 'backbone'):
        if hasattr(cnn_extractor.backbone, 'fc'): 
            cnn_extractor.backbone.fc = torch.nn.Identity()
        elif hasattr(cnn_extractor.backbone, '_fc'): 
            cnn_extractor.backbone._fc = torch.nn.Identity()
        elif hasattr(cnn_extractor.backbone, 'classifier'): 
            cnn_extractor.backbone.classifier = torch.nn.Identity()
    elif hasattr(cnn_extractor, 'fc'):
        cnn_extractor.fc = torch.nn.Identity()
    elif hasattr(cnn_extractor, 'classifier'):
        cnn_extractor.classifier = torch.nn.Identity()
        
    return cnn_extractor

def _extract_features_from_loader(loader, model, device):
    """Estrae feature e label dal dataloader di training/val (ritorna X, y)."""
    features_list = []
    labels_list = []
    
    with torch.no_grad():
        for inputs, targets in tqdm(loader, desc="Extracting features"):
            inputs = inputs.to(device)
            outputs = model(inputs)
            features_list.append(outputs.cpu().numpy())
            labels_list.append(targets.numpy())
            
    return np.vstack(features_list), np.concatenate(labels_list)

def get_xgboost_predictions(model, test_loader, device, xgb_model_path):
    """
    Esegue l'inferenza usando la CNN come estrattore di feature e l'XGBoost come classificatore.
    Usato per il Test Set (ritorna solo predizioni, niente label).
    """
    if not os.path.exists(xgb_model_path):
        raise FileNotFoundError(f"XGBoost model not found at {xgb_model_path}")

    # 1. Prepara Estrattore
    cnn_extractor = _prepare_feature_extractor(model, device)
    
    # 2. Estrai Feature dal Test Loader
    features_list = []
    print(f"Extracting features for XGBoost inference from {len(test_loader)} batches...")
    
    with torch.no_grad():
        for inputs, _ in tqdm(test_loader, desc="CNN Feature Extraction"):
            inputs = inputs.to(device)
            # Forward pass CNN
            features = cnn_extractor(inputs)
            features_list.append(features.cpu().numpy())
    
    X_test = np.vstack(features_list)
    
    # 3. Carica XGBoost e Predici
    print(f"Loading XGBoost model from {xgb_model_path}...")
    xgb_clf = xgb.XGBClassifier()
    xgb_clf.load_model(xgb_model_path)
    
    print("Running XGBoost inference...")
    # Predizioni dirette (classi 0, 1, 2, 3)
    predictions = xgb_clf.predict(X_test)
    
    # Se servono i logits (probabilità) per ensemble:
    # logits = xgb_clf.predict_proba(X_test)
    
    return predictions

# --- Training Standard (Invariato o aggiornato come preferisci) ---
def train_xgboost_head(model, train_loader, val_loader, dataset_info, device, hyperparams_dict, history):
    if not hyperparams_dict.get("use_xgboost_head", False):
        return

    print("\n" + "=" * 60)
    print("XGBOOST HYBRID TRAINING")
    print("=" * 60)

    cnn_extractor = _prepare_feature_extractor(model, device)
    
    print("Extracting features (Train)...")
    X_train, y_train = _extract_features_from_loader(train_loader, cnn_extractor, device)
    print("Extracting features (Val)...")
    X_val, y_val = _extract_features_from_loader(val_loader, cnn_extractor, device)
    
    xgb_device = "cuda" if device.type == "cuda" else "cpu"
    
    xgb_clf = xgb.XGBClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        objective='multi:softmax',
        num_class=dataset_info['num_classes'],
        tree_method='hist', 
        device=xgb_device,
        random_state=hyperparams_dict['seed'],
        early_stopping_rounds=50
    )

    print("Fitting XGBoost...")
    xgb_clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=100)

    y_pred = xgb_clf.predict(X_val)
    xgb_f1 = f1_score(y_val, y_pred, average='weighted')
    
    print(f"\nXGBoost Validation F1: {xgb_f1:.4f}")
    
    cnn_best_f1 = max(history['val_f1'])
    if xgb_f1 > cnn_best_f1:
        print(f"🚀 XGBoost ({xgb_f1:.4f}) outperforms CNN ({cnn_best_f1:.4f})!")
        os.makedirs("models", exist_ok=True)
        # Salviamo con un nome standard per trovarlo facilmente in inferenza
        save_path = f"models/{hyperparams_dict['experiment_name']}_xgboost.json"
        xgb_clf.get_booster().save_model(save_path)
        print(f"XGBoost model saved to: {save_path}")
    else:
        print(f"CNN ({cnn_best_f1:.4f}) is better. XGBoost model NOT saved as default.")
        # Salviamo comunque come _xgboost_candidate.json se volessi forzarlo
        xgb_clf.get_booster().save_model(f"models/{hyperparams_dict['experiment_name']}_xgboost_candidate.json")

# --- Tuning Optuna ---
def tune_xgboost_head(model, train_loader, val_loader, dataset_info, device, hyperparams_dict, n_trials=20):
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        print("Optuna not installed. Skipping tuning.")
        return None, 0.0

    print("\n" + "=" * 60)
    print(f"XGBOOST TUNING (Trials: {n_trials})")
    print("=" * 60)

    cnn_extractor = _prepare_feature_extractor(model, device)
    print("Extracting features for tuning...")
    X_train, y_train = _extract_features_from_loader(train_loader, cnn_extractor, device)
    X_val, y_val = _extract_features_from_loader(val_loader, cnn_extractor, device)
    
    xgb_device = "cuda" if device.type == "cuda" else "cpu"
    num_classes = dataset_info['num_classes']

    def objective(trial):
        param = {
            'objective': 'multi:softmax',
            'num_class': num_classes,
            'tree_method': 'hist',
            'device': xgb_device,
            'verbosity': 0,
            'n_estimators': trial.suggest_int('n_estimators', 200, 1000),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
        }

        clf = xgb.XGBClassifier(**param)
        clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], early_stopping_rounds=20, verbose=False)
        preds = clf.predict(X_val)
        return f1_score(y_val, preds, average='weighted')

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\nBest F1: {study.best_value:.4f}")
    print("Best params:", study.best_params)

    # Retrain
    print("Retraining final model...")
    best_params = study.best_params
    best_params.update({
        'objective': 'multi:softmax',
        'num_class': num_classes,
        'tree_method': 'hist',
        'device': xgb_device
    })
    
    final_clf = xgb.XGBClassifier(**best_params)
    final_clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], early_stopping_rounds=50, verbose=False)
    
    save_path = f"models/{hyperparams_dict['experiment_name']}_xgboost.json"
    final_clf.get_booster().save_model(save_path)
    print(f"Best XGBoost model saved to: {save_path}")
    
    return final_clf, study.best_value