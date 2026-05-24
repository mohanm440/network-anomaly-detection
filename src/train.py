import numpy as np
import torch
import pickle
import os
import sys

# Add src to path so we can import our modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from autoencoder import (
    Autoencoder, train_autoencoder,
    get_reconstruction_errors, find_threshold,
    predict as ae_predict, save_model as ae_save,
    evaluate as ae_evaluate
)
from classifier import (
    train_classifier, predict as clf_predict,
    evaluate as clf_evaluate, save_model as clf_save,
    show_feature_importance
)

# ─────────────────────────────────────────────
# HYBRID PREDICTION
# ─────────────────────────────────────────────
def hybrid_predict(ae_preds, clf_preds, mode='union'):
    """
    Combine autoencoder and XGBoost predictions.

    union  → flag as attack if EITHER model says attack (higher recall)
    intersect → flag as attack only if BOTH models agree (higher precision)
    """
    if mode == 'union':
        return np.maximum(ae_preds, clf_preds)
    elif mode == 'intersect':
        return np.minimum(ae_preds, clf_preds)
    else:
        raise ValueError("mode must be 'union' or 'intersect'")


def evaluate_hybrid(predictions, y_true, mode):
    from sklearn.metrics import classification_report, confusion_matrix
    print(f"\n--- Hybrid Model Evaluation ({mode}) ---")
    print(classification_report(y_true, predictions, target_names=['Normal', 'Attack']))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, predictions))
    accuracy = np.mean(predictions == y_true) * 100
    print(f"Accuracy: {accuracy:.2f}%")


# ─────────────────────────────────────────────
# SAVE HYBRID CONFIG
# ─────────────────────────────────────────────
def save_hybrid_config(threshold, mode='union', path='models/hybrid_config.pkl'):
    config = {'threshold': threshold, 'mode': mode}
    with open(path, 'wb') as f:
        pickle.dump(config, f)
    print(f"  Hybrid config saved to {path}")


# ─────────────────────────────────────────────
# MAIN TRAINING PIPELINE
# ─────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 50)
    print("  HYBRID ML FRAMEWORK - TRAINING PIPELINE")
    print("=" * 50)

    # ── Load Data ──
    print("\nLoading preprocessed data...")
    X_train = np.load('data/processed/X_train.npy')
    X_test  = np.load('data/processed/X_test.npy')
    y_train = np.load('data/processed/y_train_binary.npy')
    y_test  = np.load('data/processed/y_test_binary.npy')
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    # ── Train Autoencoder ──
    print("\n[1/2] Training Autoencoder (unsupervised)...")
    X_train_normal = X_train[y_train == 0]
    ae_model = train_autoencoder(X_train_normal, epochs=50)

    train_errors = get_reconstruction_errors(ae_model, X_train_normal)
    test_errors  = get_reconstruction_errors(ae_model, X_test)
    threshold    = find_threshold(train_errors, percentile=95)
    ae_preds     = ae_predict(test_errors, threshold)

    print("\nAutoencoder results:")
    ae_evaluate(ae_preds, y_test)
    ae_save(ae_model, threshold)

    # ── Train XGBoost ──
    print("\n[2/2] Training XGBoost Classifier (supervised)...")
    clf_model = train_classifier(X_train, y_train)
    clf_preds = clf_predict(clf_model, X_test)

    print("\nXGBoost results:")
    clf_evaluate(clf_model, X_test, y_test)
    clf_save(clf_model)
    show_feature_importance(clf_model)

    # ── Combine into Hybrid ──
    print("\n[Hybrid] Combining both models...")

    hybrid_union     = hybrid_predict(ae_preds, clf_preds, mode='union')
    hybrid_intersect = hybrid_predict(ae_preds, clf_preds, mode='intersect')

    evaluate_hybrid(hybrid_union,     y_test, mode='union')
    evaluate_hybrid(hybrid_intersect, y_test, mode='intersect')

    # Save hybrid config
    save_hybrid_config(threshold, mode='union')

    print("\n" + "=" * 50)
    print("  ✓ Step 4 complete! Hybrid model trained.")
    print("  Models saved to models/")
    print("=" * 50)