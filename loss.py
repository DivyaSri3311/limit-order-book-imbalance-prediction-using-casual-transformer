"""
loss.py
-------
The original contribution of this paper: a latency-penalised
cross-entropy loss (Equation 6):

    L_lat = L_CE * (1 + alpha * (exp(delta_t / tau) - 1))

When alpha = 0, L_lat reduces exactly to standard cross-entropy --
this is the baseline used for comparison.
"""

import torch
import torch.nn as nn


class LatencyLoss(nn.Module):
    """
    Latency-penalised cross-entropy loss.

    Parameters
    ----------
    alpha : float
        Penalty strength. alpha=0 recovers standard cross-entropy exactly.
    tau : float
        Characteristic latency scale (microseconds). Typically set to the
        median inter-event time of the training data.
    class_weights : torch.Tensor or None
        Optional per-class weights to handle class imbalance.
    """

    def __init__(self, alpha=0.5, tau=50.0, class_weights=None):
        super().__init__()
        self.alpha = alpha
        self.tau = tau
        self.ce = nn.CrossEntropyLoss(weight=class_weights, reduction="none")

    def forward(self, logits, targets, delta_t):
        """
        logits   : (batch, n_classes)
        targets  : (batch,)
        delta_t  : (batch,) or scalar -- measured inference time in microseconds
        """
        ce_per_sample = self.ce(logits, targets)  # (batch,)

        if not torch.is_tensor(delta_t):
            delta_t = torch.full_like(ce_per_sample, float(delta_t))
        elif delta_t.dim() == 0:
            delta_t = delta_t.expand_as(ce_per_sample)

        penalty = torch.exp(delta_t / self.tau) - 1.0
        weighted_loss = ce_per_sample * (1.0 + self.alpha * penalty)
        return weighted_loss.mean()


def measure_inference_latency(model, x, device, n_repeats=10):
    """
    Profiles the model's forward-pass wall-clock time on a given batch,
    averaged over n_repeats runs to reduce noise. Returns microseconds.

    This is what produces the real delta_t used during training: we
    measure the model's OWN current inference speed at each training
    step, so the loss adapts as the model (and its speed) changes.
    """
    import time

    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize()

    timings = []
    with torch.no_grad():
        for _ in range(n_repeats):
            start = time.perf_counter()
            _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            end = time.perf_counter()
            timings.append(end - start)

    model.train()
    avg_seconds = sum(timings) / len(timings)
    avg_microseconds = avg_seconds * 1e6
    return avg_microseconds


if __name__ == "__main__":
    print("Testing LatencyLoss...")

    torch.manual_seed(0)
    logits = torch.randn(8, 3)
    targets = torch.randint(0, 3, (8,))

    # Test 1: alpha=0 must reduce EXACTLY to standard cross-entropy
    standard_ce = nn.CrossEntropyLoss()
    lat_loss_alpha0 = LatencyLoss(alpha=0.0, tau=50.0)

    expected = standard_ce(logits, targets)
    actual = lat_loss_alpha0(logits, targets, delta_t=999.0)  # delta_t shouldn't matter when alpha=0

    print(f"Standard CE loss:          {expected.item():.6f}")
    print(f"LatencyLoss (alpha=0):     {actual.item():.6f}")
    assert torch.allclose(expected, actual, atol=1e-6), "alpha=0 should exactly equal standard CE!"
    print("PASSED: alpha=0 reduces exactly to standard cross-entropy.\n")

    # Test 2: higher delta_t with alpha>0 must increase the loss
    lat_loss = LatencyLoss(alpha=0.5, tau=50.0)
    loss_fast = lat_loss(logits, targets, delta_t=1.0)     # very fast inference
    loss_slow = lat_loss(logits, targets, delta_t=500.0)   # slow inference

    print(f"Loss with delta_t=1us (fast):    {loss_fast.item():.6f}")
    print(f"Loss with delta_t=500us (slow):  {loss_slow.item():.6f}")
    assert loss_slow > loss_fast, "Slower inference should produce higher loss!"
    print("PASSED: slower inference is penalised with higher loss.\n")

    # Test 3: gradient flows correctly
    logits_grad = torch.randn(8, 3, requires_grad=True)
    loss = lat_loss(logits_grad, targets, delta_t=100.0)
    loss.backward()
    assert logits_grad.grad is not None, "Gradients should flow through the loss!"
    print("PASSED: gradients flow correctly through LatencyLoss.\n")

    # Test 4: measure real inference latency on the actual model
    from model import CausalTransformer
    import torch as t

    device = t.device("cpu")
    model = CausalTransformer().to(device)
    dummy_batch = t.randn(64, 50, 15).to(device)

    measured_latency = measure_inference_latency(model, dummy_batch, device)
    print(f"Measured real inference latency on this machine: {measured_latency:.1f} microseconds per batch")
    print("(This is the actual delta_t you would feed into LatencyLoss during training.)")

    print("\nAll loss function tests passed.")
