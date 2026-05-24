import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os

# ─────────────────────────────────────────────
# 1. AUTOENCODER MODEL
# ─────────────────────────────────────────────
class Autoencoder(nn.Module):
    """
    An Autoencoder learns to compress normal traffic
    and reconstruct it. When it sees an anomaly (attack),
    the reconstruction error will be HIGH — that's how
    we detect attacks without needing labels!
    """
    def __init__(self, input_dim):
        super(Autoencoder, self).__init__()

        # ENCODER — compresses input down to small representation
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU()
        )

        # DECODER — reconstructs input from compressed representation
        self.decoder = nn.Sequential(
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim),
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


# ─────────────────────────────────────────────
# 2. TRAIN THE AUTOENCODER
# ─────────────────────────────────────────────
def train_autoencoder(X_train, epochs=5, batch_size=64, lr=0.001):
    """
    Train the autoencoder only on NORMAL traffic.
    It learns what normal looks like.
    """
    print("\n--- Training Autoencoder ---")

    input_dim = X_train.shape[1]
    print(f"Input features: {input_dim}")

    # Convert numpy array to PyTorch tensor
    X_tensor = torch.FloatTensor(X_train)
    dataset  = TensorDataset(X_tensor, X_tensor)  # input = output (reconstruction)
    loader   = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Initialize model, loss function, optimizer
    model     = Autoencoder(input_dim)
    criterion = nn.MSELoss()           # Mean Squared Error — measures reconstruction quality
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Training loop
    for epoch in range(epochs):
        total_loss = 0
        for batch_X, _ in loader:
            optimizer.zero_grad()
            output = model(batch_X)
            loss   = criterion(output, batch_X)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)

        # Print progress every epoch
        if (epoch + 1) % 1 == 0:
            print(f"  Epoch [{epoch+1}/{epochs}]  Loss: {avg_loss:.6f}")

    print("Autoencoder training complete!")
    return model


# ─────────────────────────────────────────────
# 3. COMPUTE RECONSTRUCTION ERROR
# ─────────────────────────────────────────────
def get_reconstruction_errors(model, X):
    """
    For each sample, compute how badly the autoencoder
    reconstructed it. High error = likely an anomaly.
    """
    model.eval()
    with torch.no_grad():
        X_tensor  = torch.FloatTensor(X)
        X_reconstructed = model(X_tensor)
        errors = torch.mean((X_tensor - X_reconstructed) ** 2, dim=1)
    return errors.numpy()


# ─────────────────────────────────────────────
# 4. FIND THRESHOLD & PREDICT
# ─────────────────────────────────────────────
def find_threshold(errors, percentile=95):
    """
    Set threshold at 95th percentile of training errors.
    Anything above this is flagged as an anomaly.
    """
    threshold = np.percentile(errors, percentile)
    print(f"  Anomaly threshold (p{percentile}): {threshold:.6f}")
    return threshold


def predict(errors, threshold):
    """
    0 = Normal (error below threshold)
    1 = Anomaly (error above threshold)
    """
    return (errors > threshold).astype(int)


# ─────────────────────────────────────────────
# 5. SAVE & LOAD MODEL
# ─────────────────────────────────────────────
def save_model(model, threshold, path='models/autoencoder.pt'):
    os.makedirs('models', exist_ok=True)
    torch.save({
        'model_state': model.state_dict(),
        'input_dim':   next(iter(model.parameters())).shape[1],
        'threshold':   threshold
    }, path)
    print(f"  Autoencoder saved to {path}")


def load_model(path='models/autoencoder.pt'):
    # ✅ FIX: added weights_only=False to avoid PyTorch 2.6 error
    checkpoint = torch.load(path, weights_only=False)
    model = Autoencoder(checkpoint['input_dim'])
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    return model, checkpoint['threshold']


# ─────────────────────────────────────────────
# 6. EVALUATE
# ─────────────────────────────────────────────
def evaluate(predictions, y_true):
    """Print basic accuracy metrics."""
    from sklearn.metrics import classification_report, confusion_matrix
    print("\n--- Autoencoder Evaluation ---")
    print(classification_report(y_true, predictions, target_names=['Normal', 'Anomaly']))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, predictions))


# ─────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────
if __name__ == '__main__':
    print("Loading preprocessed data...")
    X_train = np.load('data/processed/X_train.npy')
    X_test  = np.load('data/processed/X_test.npy')
    y_test  = np.load('data/processed/y_test_binary.npy')

    # Train only on normal traffic (label = 0)
    y_train = np.load('data/processed/y_train_binary.npy')
    X_train_normal = X_train[y_train == 0]
    print(f"Training on {X_train_normal.shape[0]} normal samples only")

    # Train (Subsampled for speed)
    model = train_autoencoder(X_train_normal[:100000], epochs=5)

    # Get errors
    train_errors = get_reconstruction_errors(model, X_train_normal)
    test_errors  = get_reconstruction_errors(model, X_test)

    # Find threshold
    print("\n--- Setting Anomaly Threshold ---")
    threshold = find_threshold(train_errors, percentile=95)

    # Predict
    predictions = predict(test_errors, threshold)

    # Evaluate
    evaluate(predictions, y_test)

    # Save
    save_model(model, threshold)
    print("\n✓ Step 2 complete! Autoencoder trained and saved.")