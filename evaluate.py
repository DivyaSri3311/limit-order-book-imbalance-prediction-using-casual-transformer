"""
evaluate.py
-----------
Computes classification metrics on the held-out test set:
accuracy, macro F1, per-class F1, confusion matrix.
"""

import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix


def get_predictions(model, loader, device):
    """Run model on the full loader, return (y_true, y_pred, logits_all)."""
    model.eval()
    y_true, y_pred, all_logits = [], [], []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb)
            preds = logits.argmax(dim=1).cpu().numpy()

            y_true.extend(yb.numpy())
            y_pred.extend(preds)
            all_logits.append(logits.cpu().numpy())

    return np.array(y_true), np.array(y_pred), np.concatenate(all_logits, axis=0)


def compute_classification_metrics(y_true, y_pred, class_names=("down", "flat", "up")):
    """Returns a dict with accuracy, macro F1, per-class F1, and confusion matrix."""
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    per_class_f1 = f1_score(y_true, y_pred, average=None)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class_f1": dict(zip(class_names, per_class_f1.tolist())),
        "confusion_matrix": cm.tolist(),
        "report": report,
    }


if __name__ == "__main__":
    from data_loader import generate_synthetic_lob
    from features import build_feature_matrix
    from dataset import build_dataloaders
    from model import CausalTransformer

    print("Testing evaluation pipeline...")

    df = generate_synthetic_lob(n_events=6000, seed=1)
    features, mid_price = build_feature_matrix(df)
    train_loader, test_loader, meta = build_dataloaders(features, mid_price, seq_len=50, horizon=10)

    device = torch.device("cpu")
    model = CausalTransformer().to(device)

    try:
        model.load_state_dict(torch.load("checkpoints/baseline.pt", map_location=device))
        print("Loaded trained baseline checkpoint.")
    except FileNotFoundError:
        print("No checkpoint found -- using untrained model for shape testing only.")

    y_true, y_pred, logits = get_predictions(model, test_loader, device)
    metrics = compute_classification_metrics(y_true, y_pred)

    print(f"\nAccuracy:  {metrics['accuracy']:.4f}")
    print(f"Macro F1:  {metrics['macro_f1']:.4f}")
    print(f"Per-class F1: {metrics['per_class_f1']}")
    print(f"\nConfusion matrix:\n{np.array(metrics['confusion_matrix'])}")
    print(f"\n{metrics['report']}")
    print("Evaluation pipeline test PASSED.")
