import numpy as np
import shap
import pickle
import matplotlib.pyplot as plt
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# ─────────────────────────────────────────────
# 1. LOAD CLASSIFIER
# ─────────────────────────────────────────────
def load_classifier(path='models/classifier.pkl'):
    with open(path, 'rb') as f:
        model = pickle.load(f)
    print(f"Classifier loaded from {path}")
    return model


# ─────────────────────────────────────────────
# 2. BUILD SHAP EXPLAINER
# ─────────────────────────────────────────────
def build_explainer(model, X_train):
    """
    SHAP explains each prediction by showing how much
    each feature contributed to the final decision.
    Positive SHAP = pushed toward attack
    Negative SHAP = pushed toward normal
    """
    print("\n--- Building SHAP Explainer ---")
    explainer = shap.TreeExplainer(model)
    print("SHAP explainer ready!")
    return explainer


# ─────────────────────────────────────────────
# 3. GET SHAP VALUES
# ─────────────────────────────────────────────
def get_shap_values(explainer, X):
    """Compute SHAP values for a set of samples."""
    print(f"Computing SHAP values for {X.shape[0]} samples...")
    shap_values = explainer.shap_values(X)
    print("SHAP values computed!")
    return shap_values


# ─────────────────────────────────────────────
# 4. EXPLAIN A SINGLE PREDICTION
# ─────────────────────────────────────────────
def explain_single(explainer, shap_values, X, sample_idx=0, feature_names=None):
    """
    Print a human-readable explanation for one prediction.
    Shows which features pushed the decision toward attack or normal.
    """
    print(f"\n--- Explanation for Sample #{sample_idx} ---")

    if feature_names is None:
        feature_names = [f'Feature_{i}' for i in range(X.shape[1])]

    sv = shap_values[sample_idx] if isinstance(shap_values, np.ndarray) else shap_values[1][sample_idx]
    sample = X[sample_idx]

    # Sort features by absolute SHAP value
    sorted_idx = np.argsort(np.abs(sv))[::-1]

    print(f"{'Feature':<15} {'Value':>10} {'SHAP Impact':>15} {'Direction':>12}")
    print("-" * 55)
    for i in sorted_idx[:10]:  # top 10 features
        direction = 'ATTACK' if sv[i] > 0 else 'normal'
        print(f"{feature_names[i]:<15} {sample[i]:>10.4f} {sv[i]:>15.4f} {direction:>12}")


# ─────────────────────────────────────────────
# 5. PLOT SHAP SUMMARY
# ─────────────────────────────────────────────
def plot_summary(shap_values, X, feature_names=None, save_path='shap_summary.png'):
    """Bar chart showing overall feature importance from SHAP."""
    print("\n--- Plotting SHAP Summary ---")

    if feature_names is None:
        feature_names = [f'Feature_{i}' for i in range(X.shape[1])]

    sv = shap_values if isinstance(shap_values, np.ndarray) else shap_values[1]

    # Mean absolute SHAP value per feature
    mean_shap = np.abs(sv).mean(axis=0)
    sorted_idx = np.argsort(mean_shap)[::-1][:10]

    plt.figure(figsize=(10, 6))
    plt.barh(
        [feature_names[i] for i in sorted_idx][::-1],
        mean_shap[sorted_idx][::-1],
        color='steelblue'
    )
    plt.xlabel('Mean |SHAP Value|')
    plt.title('Top 10 Features — SHAP Feature Importance')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"SHAP summary plot saved to {save_path}")


# ─────────────────────────────────────────────
# 6. EXPLAIN BATCH — for real-time use
# ─────────────────────────────────────────────
def explain_batch(explainer, X, feature_names=None, top_n=5):
    """
    Return a list of human-readable explanations for each sample.
    Used later in the dashboard and real-time pipeline.
    """
    if feature_names is None:
        feature_names = [f'Feature_{i}' for i in range(X.shape[1])]

    shap_values = explainer.shap_values(X)
    sv = shap_values if isinstance(shap_values, np.ndarray) else shap_values[1]

    explanations = []
    for i in range(len(X)):
        sorted_idx = np.argsort(np.abs(sv[i]))[::-1][:top_n]
        top_features = [
            {
                'feature': feature_names[j],
                'value':   float(X[i][j]),
                'shap':    float(sv[i][j]),
                'impact':  'attack' if sv[i][j] > 0 else 'normal'
            }
            for j in sorted_idx
        ]
        explanations.append(top_features)
    return explanations


# ─────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────
if __name__ == '__main__':
    print("Loading data and model...")
    X_train = np.load('data/processed/X_train.npy')
    X_test  = np.load('data/processed/X_test.npy')
    y_test  = np.load('data/processed/y_test_binary.npy')

    # Use small sample for speed
    X_sample = X_test[:100]

    # Load classifier
    model = load_classifier()

    # Build explainer
    explainer = build_explainer(model, X_train)

    # Get SHAP values
    shap_values = get_shap_values(explainer, X_sample)

    # Explain one sample
    explain_single(explainer, shap_values, X_sample, sample_idx=0)

    # Plot summary
    plot_summary(shap_values, X_sample, save_path='shap_summary.png')

    # Batch explanations
    explanations = explain_batch(explainer, X_sample[:5])
    print("\n--- Batch Explanations (first 5 samples) ---")
    for idx, exp in enumerate(explanations):
        print(f"\nSample {idx}:")
        for f in exp:
            print(f"  {f['feature']}: SHAP={f['shap']:.4f} ({f['impact']})")

    # Save explainer
    with open('models/explainer.pkl', 'wb') as f:
        pickle.dump(explainer, f)
    print("\nExplainer saved to models/explainer.pkl")
    print("\n✓ Step 5 complete! SHAP explainer ready.")