"""
pnl_simulation.py
------------------
Simulates a simple directional trading strategy from model predictions
and computes trading-relevant metrics: simulated PnL, Sharpe ratio,
maximum drawdown.

Strategy: predict +1 (up) -> go long; predict -1/class 0 (down) -> go short;
predict flat -> no position. PnL accrues over the realised mid-price change
at the prediction horizon k. Transaction costs are NOT modelled (see paper
limitations).
"""

import numpy as np


def simulate_pnl(y_pred, mid_price_test, horizon=10):
    """
    y_pred : array of predicted classes, where 0=down, 1=flat, 2=up
             (matches the label convention in dataset.py)
    mid_price_test : the mid-price series aligned with the test sequences
                      (must be the SAME length as y_pred, ordered the same way)
    horizon : the same k used for labelling

    Returns
    -------
    pnl_series : per-trade PnL array
    cumulative_pnl : cumulative sum over time
    """
    mid_price_test = np.asarray(mid_price_test)
    n = len(y_pred)

    # realised price change at horizon k for each prediction point
    future_price = np.roll(mid_price_test, -horizon)
    price_change = future_price - mid_price_test
    price_change = price_change[:n]  # align lengths

    position = np.zeros(n)
    position[y_pred == 2] = 1    # predicted up -> long
    position[y_pred == 0] = -1   # predicted down -> short
    # predicted flat (1) -> position stays 0

    pnl_series = position * price_change
    cumulative_pnl = np.cumsum(pnl_series)

    return pnl_series, cumulative_pnl


def compute_sharpe_ratio(pnl_series, periods_per_year=252 * 6.5 * 3600):
    """
    Annualised Sharpe ratio: mean(PnL) / std(PnL) * sqrt(annualisation_factor).

    periods_per_year should reflect your actual tick frequency. The default
    here is a rough placeholder assuming ~1 prediction per second during a
    6.5-hour trading day -- ADJUST this to match your real event frequency.
    """
    if np.std(pnl_series) == 0:
        return 0.0
    return np.mean(pnl_series) / np.std(pnl_series) * np.sqrt(periods_per_year)


def compute_max_drawdown(cumulative_pnl):
    """Largest peak-to-trough decline in cumulative PnL."""
    running_max = np.maximum.accumulate(cumulative_pnl)
    drawdown = cumulative_pnl - running_max
    return drawdown.min()


def evaluate_trading_performance(y_pred, mid_price_test, horizon=10):
    """Convenience wrapper returning all trading metrics in one dict."""
    pnl_series, cumulative_pnl = simulate_pnl(y_pred, mid_price_test, horizon)

    return {
        "total_pnl": float(cumulative_pnl[-1]),
        "sharpe_ratio": float(compute_sharpe_ratio(pnl_series)),
        "max_drawdown": float(compute_max_drawdown(cumulative_pnl)),
        "n_trades": int(np.sum(y_pred != 1)),  # excludes 'flat' predictions
        "pnl_series": pnl_series,
        "cumulative_pnl": cumulative_pnl,
    }


if __name__ == "__main__":
    from data_loader import generate_synthetic_lob
    from features import build_feature_matrix
    from dataset import build_dataloaders
    from model import CausalTransformer
    from evaluate import get_predictions
    import torch

    print("Testing PnL simulation pipeline...")

    df = generate_synthetic_lob(n_events=6000, seed=1)
    features, mid_price = build_feature_matrix(df)
    train_loader, test_loader, meta = build_dataloaders(features, mid_price, seq_len=50, horizon=10)

    device = torch.device("cpu")
    model = CausalTransformer().to(device)
    try:
        model.load_state_dict(torch.load("checkpoints/baseline.pt", map_location=device))
        print("Loaded trained baseline checkpoint.\n")
    except FileNotFoundError:
        print("No checkpoint found -- using untrained model for pipeline shape testing only.\n")

    y_true, y_pred, _ = get_predictions(model, test_loader, device)

    # Align mid_price to the test portion (matches chronological_split in dataset.py)
    n_total_sequences = len(y_true) + len(train_loader.dataset)
    test_mid_price = mid_price.values[-len(y_true) - 10:-10]  # rough alignment for demo purposes
    test_mid_price = test_mid_price[:len(y_pred)]

    metrics = evaluate_trading_performance(y_pred, test_mid_price, horizon=10)

    print(f"Total simulated PnL: {metrics['total_pnl']:.6f}")
    print(f"Sharpe ratio:        {metrics['sharpe_ratio']:.4f}")
    print(f"Max drawdown:        {metrics['max_drawdown']:.6f}")
    print(f"Number of trades:    {metrics['n_trades']} / {len(y_pred)}")
    print("\nPnL simulation pipeline test PASSED.")
    print("\nNOTE: For your real paper, carefully align mid_price_test with the")
    print("exact same chronological test split used in dataset.py -- this demo")
    print("uses an approximate alignment for testing purposes only.")
