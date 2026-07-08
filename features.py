"""
features.py
------------
Computes the 15-dimensional feature vector from raw LOB snapshots:
  - Order Book Imbalance (OBI) at levels 1-5      -> 5 features  (Equation 1)
  - Mid-price                                      -> 1 feature  (Equation 2)
  - Best bid-ask spread                            -> 1 feature
  - Volume-weighted mid-price                       -> 1 feature
  - Normalised bid/ask volume at level 1           -> 2 features
  - Depth ratios at levels 2-5 vs level 1          -> 5 features
                                                  Total = 15 features
"""

import numpy as np
import pandas as pd


def compute_obi(df, n_levels=5):
    """
    Order Book Imbalance at each level (Equation 1):
        OBI_i = (V_bid_i - V_ask_i) / (V_bid_i + V_ask_i)
    Returns a DataFrame with columns obi_1 .. obi_n.
    """
    obi = pd.DataFrame(index=df.index)
    for level in range(1, n_levels + 1):
        bid_vol = df[f"bid_size_{level}"]
        ask_vol = df[f"ask_size_{level}"]
        obi[f"obi_{level}"] = (bid_vol - ask_vol) / (bid_vol + ask_vol + 1e-9)
    return obi


def compute_mid_price(df):
    """Mid-price (Equation 2): m_t = (best_bid + best_ask) / 2"""
    return (df["bid_price_1"] + df["ask_price_1"]) / 2.0


def compute_spread(df):
    """Best bid-ask spread."""
    return df["ask_price_1"] - df["bid_price_1"]


def compute_volume_weighted_mid(df):
    """
    Volume-weighted mid-price: weights the mid-price by relative
    volume at level 1, giving a microprice-like estimate.
    """
    bid_vol = df["bid_size_1"]
    ask_vol = df["ask_size_1"]
    total_vol = bid_vol + ask_vol + 1e-9
    return (df["bid_price_1"] * ask_vol + df["ask_price_1"] * bid_vol) / total_vol


def compute_depth_ratios(df, n_levels=5):
    """
    Ratio of volume at level i to volume at level 1 (both sides combined).
    Captures how 'deep' the book is beyond the best price.
    """
    ratios = pd.DataFrame(index=df.index)
    level1_vol = df["bid_size_1"] + df["ask_size_1"] + 1e-9
    for level in range(2, n_levels + 1):
        level_vol = df[f"bid_size_{level}"] + df[f"ask_size_{level}"]
        ratios[f"depth_ratio_{level}"] = level_vol / level1_vol
    return ratios


def compute_total_depth_imbalance(df, n_levels=5):
    """
    Aggregate imbalance across all levels combined (distinct from per-level
    OBI): total resting bid volume vs total resting ask volume across the
    full visible book depth.
    """
    bid_cols = [f"bid_size_{i}" for i in range(1, n_levels + 1)]
    ask_cols = [f"ask_size_{i}" for i in range(1, n_levels + 1)]
    total_bid = df[bid_cols].sum(axis=1)
    total_ask = df[ask_cols].sum(axis=1)
    return ((total_bid - total_ask) / (total_bid + total_ask + 1e-9)).rename("total_depth_imbalance")


def compute_relative_spread(df):
    """Spread normalised by mid-price -- makes the feature scale-invariant
    across instruments with very different price levels."""
    mid = compute_mid_price(df)
    spread = compute_spread(df)
    return (spread / mid).rename("relative_spread")


def build_feature_matrix(df, n_levels=5):
    """
    Combines all feature groups into the final (N, 15) feature matrix.

    Returns
    -------
    features : pd.DataFrame, shape (N, 15)
    mid_price : pd.Series, shape (N,)   -- needed separately for labelling
    """
    obi = compute_obi(df, n_levels)                          # 5 features
    mid_price = compute_mid_price(df)                        # used for labels, not a feature itself
    spread = compute_spread(df).rename("spread")             # 1 feature
    rel_spread = compute_relative_spread(df)                 # 1 feature
    vw_mid = compute_volume_weighted_mid(df)
    vw_mid_dev = (vw_mid - mid_price).rename("vw_mid_dev")    # 1 feature (deviation, stationary)
    bid_vol_norm = (df["bid_size_1"] / (df["bid_size_1"] + df["ask_size_1"] + 1e-9)).rename("bid_vol_norm")
    ask_vol_norm = (df["ask_size_1"] / (df["bid_size_1"] + df["ask_size_1"] + 1e-9)).rename("ask_vol_norm")
    depth_ratios = compute_depth_ratios(df, n_levels)         # 4 features (levels 2-5)
    total_depth_imb = compute_total_depth_imbalance(df, n_levels)  # 1 feature

    features = pd.concat(
        [obi, spread, rel_spread, vw_mid_dev, bid_vol_norm, ask_vol_norm,
         depth_ratios, total_depth_imb],
        axis=1
    )

    assert features.shape[1] == 15, f"Expected 15 features, got {features.shape[1]}: {list(features.columns)}"
    return features, mid_price


if __name__ == "__main__":
    from data_loader import generate_synthetic_lob

    print("Testing feature engineering on synthetic data...")
    df = generate_synthetic_lob(n_events=2000)
    features, mid_price = build_feature_matrix(df)

    print(f"Feature matrix shape: {features.shape}")
    print(f"Feature columns: {list(features.columns)}")
    print(f"\nFeature summary statistics:\n{features.describe().T[['mean', 'std', 'min', 'max']]}")
    print(f"\nNaN check: {features.isna().sum().sum()} NaN values found")
    print(f"Mid-price range: {mid_price.min():.4f} to {mid_price.max():.4f}")
