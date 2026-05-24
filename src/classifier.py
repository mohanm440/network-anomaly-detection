import numpy as np
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix
import pickle
import os

# ─────────────────────────────────────────────
# 1. TRAIN XGBOOST CLASSIFIER
# ─────────────────────────────────────────────
def train_classifier(X_train, y_train):
    """
    XGBoost is a powerful supervised model.
    It learns from labeled data (normal vs attack)
    and predicts the class of new traffic.
    """
    print("\n--- Training XGBoost Classifier ---")
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Features:         {X_train.shape[1]}")
    print(f"Classes:          {np.unique(y_train)}")

    # Compute class weight ratio for imbalanced datasets (e.g. CICIDS2017)
    n_neg = int(np.sum(y_train == 0))
    n_pos = int(np.sum(y_train == 1))
    spw   = n_neg / max(n_pos, 1)

    model = xgb.XGBClassifier(
        n_estimators=200,         # more trees for better accuracy
        max_depth=8,              # deeper trees for complex patterns
        learning_rate=0.05,       # slower learning rate, more accurate
        subsample=0.8,            # row subsampling to prevent overfiting
        colsample_bytree=0.8,     # feature subsampling per tree
        scale_pos_weight=spw,     # handle class imbalance automatically
        eval_metric='logloss',
        random_state=42,
        verbosity=0,
        n_jobs=-1                 # use all CPU cores
    )

    model.fit(X_train, y_train)
    print("XGBoost training complete!")
    return model


# ─────────────────────────────────────────────
# 2. PREDICT
# ─────────────────────────────────────────────
def predict(model, X):
    """Predict class labels for new data."""
    return model.predict(X)


def predict_proba(model, X):
    """Get probability scores — useful for confidence."""
    return model.predict_proba(X)


# ─────────────────────────────────────────────
# 3. EVALUATE
# ─────────────────────────────────────────────
def evaluate(model, X_test, y_test):
    """Print accuracy, precision, recall, F1 score."""
    print("\n--- XGBoost Classifier Evaluation ---")
    predictions = predict(model, X_test)

    print(classification_report(
        y_test, predictions,
        target_names=['Normal', 'Attack']
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    # Overall accuracy
    accuracy = np.mean(predictions == y_test) * 100
    print(f"\nAccuracy: {accuracy:.2f}%")
    return predictions


# ─────────────────────────────────────────────
# 4. FEATURE IMPORTANCE
# ─────────────────────────────────────────────
def show_feature_importance(model, top_n=10, feature_names=None):
    """Show which features matter most for detection."""
    print(f"\n--- Top {top_n} Important Features ---")
    scores  = model.feature_importances_
    indices = np.argsort(scores)[::-1][:top_n]
    for rank, idx in enumerate(indices):
        name = feature_names[idx] if feature_names and idx < len(feature_names) else f'Feature_{idx}'
        print(f"  {rank+1}. {name}  →  importance: {scores[idx]:.4f}")


# ─────────────────────────────────────────────
# 5. SAVE & LOAD
# ─────────────────────────────────────────────
def save_model(model, path='models/classifier.pkl'):
    os.makedirs('models', exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(model, f)
    print(f"  Classifier saved to {path}")


def load_model(path='models/classifier.pkl'):
    with open(path, 'rb') as f:
        model = pickle.load(f)
    print(f"  Classifier loaded from {path}")
    return model


# ─────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────
if __name__ == '__main__':
    print("Loading preprocessed data...")
    X_train = np.load('data/processed/X_train.npy')
    X_test  = np.load('data/processed/X_test.npy')
    y_train = np.load('data/processed/y_train_binary.npy')
    y_test  = np.load('data/processed/y_test_binary.npy')

    # Train
    model = train_classifier(X_train, y_train)

    # Evaluate
    evaluate(model, X_test, y_test)

    # Feature importance
    show_feature_importance(model, top_n=10)

    # Save
    save_model(model)

    print("\n✓ Step 3 complete! XGBoost classifier trained and saved.")