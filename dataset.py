"""
dataset.py
----------
Converts the (N, 15) feature matrix into:
  1. Ternary direction labels y_t (Equation 3)
  2. Sliding-window input sequences X_t of shape (T, 15)
  3. Chronological train/test split (no shuffling -> no look-ahead bias)
  4. Z-score normalisation fit on train set only
  5. PyTorch Dataset / DataLoader objects
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


def create_labels(mid_price, k=10, epsilon=None):
    """
    Ternary label per Equation 3:
        y_t = +1 if m_{t+k} > m_t + epsilon   (price increase)
        y_t = -1 if m_{t+k} < m_t - epsilon   (price decrease)
        y_t =  0 otherwise                     (stationary)

    If epsilon is None, it is set automatically to 0.5 * std(price changes),
    which keeps roughly balanced classes regardless of the instrument's
    tick size or volatility.
    """
    mid_price = np.asarray(mid_price)
    future_price = np.roll(mid_price, -k)
    price_change = future_price - mid_price

    # last k values wrap around due to np.roll -- mark them invalid
    valid = np.ones(len(mid_price), dtype=bool)
    valid[-k:] = False

    if epsilon is None:
        epsilon = 0.5 * np.std(price_change[valid])

    labels = np.zeros(len(mid_price), dtype=np.int64)
    labels[price_change > epsilon] = 2   # we use {0,1,2} for {down,flat,up} -- easier for CrossEntropyLoss
    labels[price_change < -epsilon] = 0
    labels[(price_change >= -epsilon) & (price_change <= epsilon)] = 1

    return labels, valid, epsilon


def create_sequences(features, labels, valid_mask, seq_len=50):
    """
    Slide a window of length seq_len over the feature matrix to build
    input sequences X of shape (N_seq, seq_len, n_features) and
    corresponding labels y of shape (N_seq,).

    The label for a window ending at index t is labels[t] (i.e. the
    direction label already computed k ticks ahead of t).
    """
    features = np.asarray(features)
    n_events, n_features = features.shape

    X, y = [], []
    for t in range(seq_len - 1, n_events):
        if not valid_mask[t]:
            continue
        window = features[t - seq_len + 1: t + 1]
        X.append(window)
        y.append(labels[t])

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


def chronological_split(X, y, train_frac=0.8):
    """Split sequentially (no shuffling) to avoid look-ahead bias."""
    n = len(X)
    split_idx = int(n * train_frac)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    return X_train, X_test, y_train, y_test


def normalise_features(X_train, X_test):
    """
    Z-score normalise using ONLY training statistics, applied to both sets.
    X has shape (N, T, n_features) -- we normalise per-feature across all
    samples and timesteps in the training set.
    """
    train_mean = X_train.reshape(-1, X_train.shape[-1]).mean(axis=0)
    train_std = X_train.reshape(-1, X_train.shape[-1]).std(axis=0) + 1e-8

    X_train_norm = (X_train - train_mean) / train_std
    X_test_norm = (X_test - train_mean) / train_std

    return X_train_norm.astype(np.float32), X_test_norm.astype(np.float32), train_mean, train_std


class LOBDataset(Dataset):
    """PyTorch Dataset wrapping (X, y) arrays."""

    def __init__(self, X, y):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def build_dataloaders(features_df, mid_price, seq_len=50, horizon=10,
                       train_frac=0.8, batch_size=64):
    """
    Full pipeline: features + mid_price -> train/test DataLoaders.
    Returns loaders plus metadata useful for reporting in the paper.
    """
    labels, valid_mask, epsilon = create_labels(mid_price.values, k=horizon)
    X, y = create_sequences(features_df.values, labels, valid_mask, seq_len=seq_len)

    X_train, X_test, y_train, y_test = chronological_split(X, y, train_frac)
    X_train, X_test, mean, std = normalise_features(X_train, X_test)

    train_ds = LOBDataset(X_train, y_train)
    test_ds = LOBDataset(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)   # shuffling BATCHES is fine; sequences themselves are still causal
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    class_counts = np.bincount(y_train, minlength=3)
    class_weights = torch.tensor(len(y_train) / (3.0 * class_counts), dtype=torch.float32)

    meta = {
        "epsilon": epsilon,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "class_counts_train": class_counts.tolist(),
        "class_weights": class_weights,
        "feature_mean": mean,
        "feature_std": std,
    }
    return train_loader, test_loader, meta


if __name__ == "__main__":
    from data_loader import generate_synthetic_lob
    from features import build_feature_matrix

    print("Testing full dataset pipeline on synthetic data...")
    df = generate_synthetic_lob(n_events=5000)
    features, mid_price = build_feature_matrix(df)

    train_loader, test_loader, meta = build_dataloaders(features, mid_price, seq_len=50, horizon=10)

    print(f"Train sequences: {meta['n_train']}, Test sequences: {meta['n_test']}")
    print(f"Epsilon used for labelling: {meta['epsilon']:.6f}")
    print(f"Class distribution (train) [down, flat, up]: {meta['class_counts_train']}")
    print(f"Class weights: {meta['class_weights']}")

    xb, yb = next(iter(train_loader))
    print(f"\nBatch shapes -> X: {xb.shape}, y: {yb.shape}")
    print(f"X dtype: {xb.dtype}, y dtype: {yb.dtype}")
    assert xb.shape[1:] == (50, 15), "Sequence shape mismatch!"
    print("\nAll shape checks passed.")
