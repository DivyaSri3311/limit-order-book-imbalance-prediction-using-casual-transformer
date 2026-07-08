"""
train.py
--------
Trains two models for direct comparison:
  Model A (baseline):       CausalTransformer + standard cross-entropy
  Model B (latency-aware):  CausalTransformer + LatencyLoss (Equation 6)

Both models share identical architecture, data, and hyperparameters --
the ONLY difference is the loss function. This isolates the effect of
the proposed contribution.
"""

import json
import time
import torch
import torch.nn as nn
import numpy as np

from model import CausalTransformer
from loss import LatencyLoss, measure_inference_latency


def train_one_model(model, train_loader, test_loader, loss_fn, device,
                     epochs=20, lr=1e-3, model_name="model", use_latency=False, tau=50.0):
    """
    Generic training loop. If use_latency=True, measures the model's own
    current inference latency at each step and feeds it to the loss.
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()

            logits = model(xb)

            if use_latency:
                # Measure this model's CURRENT inference speed (it changes as
                # weights update) and feed it into the loss for this step.
                delta_t = measure_inference_latency(model, xb, device, n_repeats=3)
                loss = loss_fn(logits, yb, delta_t=delta_t)
            else:
                loss = loss_fn(logits, yb)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_train_loss = epoch_loss / n_batches

        val_loss, val_acc = evaluate_quick(model, test_loader, device, use_latency, loss_fn, tau)

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"[{model_name}] Epoch {epoch+1:2d}/{epochs} | "
              f"train_loss={avg_train_loss:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.4f}")

    return history


def evaluate_quick(model, loader, device, use_latency, loss_fn, tau):
    """Fast validation pass: average loss + accuracy."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    n_batches = 0

    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)

            if use_latency:
                loss = loss_fn(logits, yb, delta_t=tau)  # use characteristic tau for stable val loss
            else:
                loss = loss_fn(logits, yb)

            total_loss += loss.item()
            n_batches += 1

            preds = logits.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)

    return total_loss / n_batches, correct / total


def run_full_comparison(train_loader, test_loader, class_weights, epochs=20,
                         alpha=0.5, tau=50.0, device=None, seed=0):
    """
    Trains the baseline and the latency-aware model under identical
    conditions and returns both models + training histories.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    # ---- Model A: baseline ----
    torch.manual_seed(seed)
    model_baseline = CausalTransformer()
    ce_loss = nn.CrossEntropyLoss(weight=class_weights.to(device) if class_weights is not None else None)

    print("=" * 60)
    print("Training BASELINE model (standard cross-entropy)")
    print("=" * 60)
    history_baseline = train_one_model(
        model_baseline, train_loader, test_loader, ce_loss, device,
        epochs=epochs, model_name="baseline", use_latency=False
    )

    # ---- Model B: latency-aware ----
    torch.manual_seed(seed)  # SAME seed -> same initial weights, fair comparison
    model_latency = CausalTransformer()
    latency_loss = LatencyLoss(alpha=alpha, tau=tau,
                                class_weights=class_weights.to(device) if class_weights is not None else None)

    print("\n" + "=" * 60)
    print(f"Training LATENCY-AWARE model (alpha={alpha}, tau={tau})")
    print("=" * 60)
    history_latency = train_one_model(
        model_latency, train_loader, test_loader, latency_loss, device,
        epochs=epochs, model_name="latency_aware", use_latency=True, tau=tau
    )

    return model_baseline, model_latency, history_baseline, history_latency


if __name__ == "__main__":
    from data_loader import generate_synthetic_lob
    from features import build_feature_matrix
    from dataset import build_dataloaders

    print("Running end-to-end training test on synthetic data (small scale)...\n")

    df = generate_synthetic_lob(n_events=6000, seed=1)
    features, mid_price = build_feature_matrix(df)
    train_loader, test_loader, meta = build_dataloaders(features, mid_price, seq_len=50, horizon=10, batch_size=64)

    # tau set to median measured latency scale for this toy run (microseconds)
    model_b, model_l, hist_b, hist_l = run_full_comparison(
        train_loader, test_loader, meta["class_weights"],
        epochs=3,        # small for quick test -- use 50 for real experiments
        alpha=0.5, tau=20000.0,  # tau matched to CPU-scale latency measured earlier
        seed=42
    )

    print("\nSaving checkpoints and history...")
    torch.save(model_b.state_dict(), "checkpoints/baseline.pt")
    torch.save(model_l.state_dict(), "checkpoints/latency_aware.pt")

    with open("results/history_baseline.json", "w") as f:
        json.dump(hist_b, f, indent=2)
    with open("results/history_latency.json", "w") as f:
        json.dump(hist_l, f, indent=2)

    print("Done. Checkpoints saved to checkpoints/, histories saved to results/.")
    print("\nEnd-to-end training pipeline test PASSED.")
