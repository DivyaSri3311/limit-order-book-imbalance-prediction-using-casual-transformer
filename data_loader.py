"""
data_loader.py
--------------
Loads limit order book (LOB) data from LOBSTER-format CSV files.
LOBSTER provides two files per stock per day:
  1. message file  -> order events (new order, cancel, execution, etc.)
  2. orderbook file -> LOB state (price/volume at each level) after each event

Also includes a synthetic data generator so you can test the entire
pipeline before downloading real data.
"""

import numpy as np
import pandas as pd


def load_lobster_orderbook(filepath, n_levels=5):
    """
    Load a LOBSTER orderbook CSV file.

    LOBSTER orderbook format (no header):
    ask_price_1, ask_size_1, bid_price_1, bid_size_1,
    ask_price_2, ask_size_2, bid_price_2, bid_size_2, ...

    Parameters
    ----------
    filepath : str
        Path to the LOBSTER orderbook CSV file.
    n_levels : int
        Number of LOB levels to keep (LOBSTER files may have more).

    Returns
    -------
    pd.DataFrame with columns:
        ask_price_1..n, ask_size_1..n, bid_price_1..n, bid_size_1..n
    """
    df = pd.read_csv(filepath, header=None)

    col_names = []
    for level in range(1, n_levels + 1):
        col_names += [f"ask_price_{level}", f"ask_size_{level}",
                      f"bid_price_{level}", f"bid_size_{level}"]

    # LOBSTER files may contain more levels than we want; keep only first n_levels*4 cols
    df = df.iloc[:, :n_levels * 4]
    df.columns = col_names

    # LOBSTER prices are often scaled by 10000 (to avoid decimals) -- rescale to real prices
    price_cols = [c for c in df.columns if "price" in c]
    df[price_cols] = df[price_cols] / 10000.0

    return df


def load_lobster_messages(filepath):
    """
    Load a LOBSTER message file (order event log).

    LOBSTER message format (no header):
    time, event_type, order_id, size, price, direction

    event_type: 1=new limit order, 2=partial cancel, 3=full cancel,
                4=execution (visible), 5=execution (hidden), 7=trading halt
    direction: 1=buy, -1=sell
    """
    df = pd.read_csv(filepath, header=None,
                      names=["time", "event_type", "order_id", "size", "price", "direction"])
    df["price"] = df["price"] / 10000.0
    return df


def generate_synthetic_lob(n_events=20000, n_levels=5, seed=42):
    """
    Generate synthetic LOB data with realistic statistical properties,
    for testing the full pipeline before real data is available.

    Simulates a mean-reverting mid-price with order book depth that
    correlates with future price direction (so the model has something
    learnable, just like a real OBI signal).
    """
    rng = np.random.default_rng(seed)

    mid_price = 100.0
    rows = []
    momentum = 0.0

    for t in range(n_events):
        # mean-reverting random walk for mid-price with slight momentum
        momentum = 0.9 * momentum + rng.normal(0, 0.002)
        mid_price += momentum + rng.normal(0, 0.001)
        spread = abs(rng.normal(0.01, 0.003)) + 0.005

        best_bid = mid_price - spread / 2
        best_ask = mid_price + spread / 2

        row = {}
        # imbalance signal: correlated with momentum direction (creates a learnable pattern)
        imbalance_bias = np.clip(momentum * 50, -0.6, 0.6)

        for level in range(1, n_levels + 1):
            level_offset = (level - 1) * spread * 0.5
            bid_price = best_bid - level_offset
            ask_price = best_ask + level_offset

            base_vol = rng.lognormal(mean=5.0, sigma=0.5)
            bid_vol = max(base_vol * (1 + imbalance_bias), 1)
            ask_vol = max(base_vol * (1 - imbalance_bias), 1)

            row[f"bid_price_{level}"] = bid_price
            row[f"bid_size_{level}"] = bid_vol
            row[f"ask_price_{level}"] = ask_price
            row[f"ask_size_{level}"] = ask_vol

        rows.append(row)

    df = pd.DataFrame(rows)
    return df


if __name__ == "__main__":
    # Quick self-test using synthetic data
    print("Generating synthetic LOB data for pipeline testing...")
    df = generate_synthetic_lob(n_events=2000)
    print(df.shape)
    print(df.head())
    df.to_csv("data/synthetic_lob.csv", index=False)
    print("Saved to data/synthetic_lob.csv")
