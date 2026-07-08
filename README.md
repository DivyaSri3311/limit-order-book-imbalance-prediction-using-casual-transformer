# Latency-Aware Order Book Imbalance Prediction Using Causal Transformers

Research code accompanying the paper *"Latency-Aware Order Book Imbalance
Prediction Using Causal Transformers: A Cost-Sensitive Approach to
Mid-Price Forecasting"* by Divya Srivastava.

## What this is

A causal transformer that predicts short-term limit order book (LOB)
mid-price direction, trained with a novel **latency-penalised loss
function** that scales cross-entropy by a cost term proportional to the
model's own measured inference time. The baseline (`alpha=0`) recovers
standard cross-entropy exactly.

## Quick start (3 commands)

```bash
pip install -r requirements.txt
python data_loader.py      # generates synthetic LOB data for testing
python train.py            # trains baseline + latency-aware models, saves checkpoints
```

Every file can also be run standalone (`python features.py`, `python
model.py`, `python loss.py`, etc.) -- each has a self-test in its
`if __name__ == "__main__":` block that verifies it works correctly in
isolation.

## File structure

| File | Purpose |
|---|---|
| `data_loader.py` | Loads LOBSTER-format CSVs, or generates synthetic LOB data for testing |
| `features.py` | Computes the 15-dim feature vector: OBI (Eq. 1), spread, depth ratios |
| `dataset.py` | Labelling (Eq. 3), sliding-window sequencing, chronological split, normalisation |
| `model.py` | `CausalTransformer` -- the architecture, with verified causal masking (Eq. 4) |
| `loss.py` | `LatencyLoss` -- the original contribution (Eq. 6) |
| `train.py` | Trains baseline vs. latency-aware model under identical conditions |
| `evaluate.py` | Accuracy, macro F1, confusion matrix |
| `pnl_simulation.py` | Simulated PnL, Sharpe ratio, max drawdown |

## Using real data instead of synthetic data

1. Download the LOBSTER sample dataset from https://lobsterdata.com (free,
   AAPL, 10 trading days) or the FI-2010 benchmark from
   https://github.com/zcakhaa/DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books
2. Replace the call to `generate_synthetic_lob()` in any script with
   `load_lobster_orderbook("your_file.csv")`.
3. Everything downstream (features, labelling, training) works unchanged.

## Important notes before you trust your results

- **Tau calibration**: `tau` in `LatencyLoss` should be set to your actual
  measured inference latency scale, not an arbitrary number. Run
  `measure_inference_latency()` from `loss.py` on your trained model and
  hardware first.
- **Sharpe ratio annualisation**: the `periods_per_year` constant in
  `pnl_simulation.py` is a placeholder. Set it to match your actual event
  frequency (ticks per year) for a meaningful Sharpe ratio.
- **PnL/mid-price alignment**: when using real data, double check that the
  `mid_price` series you pass to `evaluate_trading_performance()` is
  aligned index-for-index with your test sequences from `dataset.py`.
- All synthetic-data results in this repo are for **pipeline verification
  only** and must not be reported as research findings. Replace with real
  LOBSTER/FI-2010 data before writing your Results section.

## Reproducing the paper's main experiment

```python
from data_loader import load_lobster_orderbook
from features import build_feature_matrix
from dataset import build_dataloaders
from train import run_full_comparison

df = load_lobster_orderbook("AAPL_2012-06-21_..._orderbook_10.csv")
features, mid_price = build_feature_matrix(df)
train_loader, test_loader, meta = build_dataloaders(features, mid_price)

model_baseline, model_latency, hist_b, hist_l = run_full_comparison(
    train_loader, test_loader, meta["class_weights"],
    epochs=50, alpha=0.5, tau=50.0  # set tau to your measured latency scale
)
```

## License
Academic / educational use.
