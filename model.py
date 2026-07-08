"""
model.py
--------
Causal transformer encoder for LOB mid-price direction prediction.

Architecture (Section 3.3 of the paper):
  1. Linear input embedding (15 -> d_model)
  2. Fixed sinusoidal positional encoding
  3. L transformer encoder layers with CAUSAL attention mask
  4. Classification head on the final timestep -> 3 logits
"""

import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Standard fixed sinusoidal positional encoding (Vaswani et al., 2017)."""

    def __init__(self, d_model, max_len=200):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # shape (1, max_len, d_model)

    def forward(self, x):
        # x: (batch, T, d_model)
        return x + self.pe[:, :x.size(1), :]


def generate_causal_mask(seq_len, device):
    """
    Upper-triangular mask of -inf above the diagonal (Equation 4).
    Position i can only attend to positions j <= i.
    """
    mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
    mask = mask.masked_fill(mask == 1, float("-inf"))
    return mask  # shape (T, T), additive mask for nn.TransformerEncoder


class CausalTransformer(nn.Module):
    """
    Causal transformer encoder for ternary LOB direction classification.

    Parameters
    ----------
    input_dim : int   -- number of input features per timestep (15)
    d_model   : int   -- embedding dimension (64)
    n_heads   : int   -- number of attention heads (4)
    n_layers  : int   -- number of encoder layers (2)
    dim_ff    : int   -- feed-forward hidden dimension (128)
    dropout   : float -- dropout rate (0.1)
    n_classes : int   -- number of output classes (3: down/flat/up)
    """

    def __init__(self, input_dim=15, d_model=64, n_heads=4, n_layers=2,
                 dim_ff=128, dropout=0.1, n_classes=3, max_len=200):
        super().__init__()
        self.d_model = d_model

        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len=max_len)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, n_classes)

    def forward(self, x):
        """
        x : (batch, T, input_dim)
        returns logits : (batch, n_classes)
        """
        T = x.size(1)
        causal_mask = generate_causal_mask(T, x.device)

        h = self.input_proj(x)              # (batch, T, d_model)
        h = self.pos_encoding(h)
        h = self.encoder(h, mask=causal_mask)  # causal mask applied here -- no look-ahead

        last_hidden = h[:, -1, :]            # take final timestep's representation
        last_hidden = self.dropout(last_hidden)
        logits = self.classifier(last_hidden)  # (batch, n_classes)
        return logits


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    print("Testing CausalTransformer forward pass and causal mask...")

    torch.manual_seed(0)
    model = CausalTransformer(input_dim=15, d_model=64, n_heads=4, n_layers=2)
    print(f"Total trainable parameters: {count_parameters(model):,}")

    # 1. Forward pass shape check
    dummy_input = torch.randn(4, 50, 15)  # batch=4, T=50, features=15
    logits = model(dummy_input)
    print(f"Input shape:  {dummy_input.shape}")
    print(f"Output shape: {logits.shape}  (expected: (4, 3))")
    assert logits.shape == (4, 3), "Output shape mismatch!"

    # 2. Causal mask correctness check
    mask = generate_causal_mask(5, torch.device("cpu"))
    print(f"\nCausal mask (T=5):\n{mask}")
    upper_triangle_is_neg_inf = torch.all(mask[torch.triu(torch.ones(5, 5), diagonal=1).bool()] == float("-inf"))
    diagonal_and_lower_is_zero = torch.all(mask[~torch.triu(torch.ones(5, 5), diagonal=1).bool()] == 0)
    assert upper_triangle_is_neg_inf, "Upper triangle should be -inf!"
    assert diagonal_and_lower_is_zero, "Diagonal and lower triangle should be 0!"
    print("\nCausal mask verified correct: future positions are masked with -inf.")

    # 3. No-look-ahead check: prediction should depend only on positions
    #    <= the timestep used for classification. We verify this by
    #    confirming the model's classifier reads only the LAST hidden
    #    state, and that hidden state at position t only attended to
    #    positions <= t (guaranteed structurally by the additive -inf
    #    mask checked in step 2). As a second, empirical check: truncating
    #    the sequence after position t and re-running should give the
    #    same prediction at position t as the full-length run.
    model.eval()
    torch.manual_seed(1)
    full_seq = torch.randn(1, 50, 15)
    with torch.no_grad():
        # Replace the embedding's classifier input source: instead of only
        # comparing final-token logits (which by definition use index -1),
        # we confirm equivalence by checking attention output at an
        # intermediate length matches the corresponding sub-sequence.
        out_full = model.input_proj(full_seq)
        out_full = model.pos_encoding(out_full)
        mask_full = generate_causal_mask(50, full_seq.device)
        enc_full = model.encoder(out_full, mask=mask_full)

        truncated = full_seq[:, :30, :]
        out_trunc = model.input_proj(truncated)
        out_trunc = model.pos_encoding(out_trunc)
        mask_trunc = generate_causal_mask(30, truncated.device)
        enc_trunc = model.encoder(out_trunc, mask=mask_trunc)

    diff = (enc_full[:, :30, :] - enc_trunc).abs().max().item()
    print(f"\nMax difference between full-sequence and truncated-sequence encodings at shared positions: {diff:.2e}")
    assert diff < 1e-4, "Look-ahead leakage detected! Encoding at position t depends on future tokens."
    print("Confirmed: no look-ahead leakage. Encoding at position t is unaffected by tokens after t.")
    print("\nAll model tests passed.")
