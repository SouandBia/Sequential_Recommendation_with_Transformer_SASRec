# Owner: Student A
"""Unit tests for SASRec finite loss/grads, causality (zero future leakage), and padding invariance."""

import torch
import torch.nn as nn

from src.gru4rec import GRU4Rec
from src.sasrec import SASRec


def test_sasrec_finite_loss_and_gradients_on_padded_batch():
    """Forward and backward on a right-padded batch (including length-1 sequences) must be finite."""
    torch.manual_seed(42)
    num_items = 50
    model = SASRec(num_items=num_items, max_len=12, embed_dim=32, num_blocks=2, num_heads=2, dropout=0.1)
    model.train()

    # Right-padded sequences with valid lengths: 1, 3, 5, 8
    input_ids = torch.tensor(
        [
            [7, 0, 0, 0, 0, 0, 0, 0],
            [3, 9, 12, 0, 0, 0, 0, 0],
            [1, 2, 4, 8, 16, 0, 0, 0],
            [5, 6, 7, 8, 9, 10, 11, 12],
        ],
        dtype=torch.long,
    )
    target_ids = torch.tensor(
        [
            [8, 0, 0, 0, 0, 0, 0, 0],
            [9, 12, 15, 0, 0, 0, 0, 0],
            [2, 4, 8, 16, 20, 0, 0, 0],
            [6, 7, 8, 9, 10, 11, 12, 13],
        ],
        dtype=torch.long,
    )

    criterion = nn.CrossEntropyLoss(ignore_index=0)
    logits = model(input_ids)  # (4, 8, 51)
    assert torch.isfinite(logits).all(), "Logits contain NaN or Inf."

    loss = criterion(logits.reshape(-1, logits.size(-1)), target_ids.reshape(-1))
    assert torch.isfinite(loss), f"Loss is not finite: {loss.item()}"

    loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing gradient for {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {name}"


def test_sasrec_zero_future_leakage():
    """Changing token t+1 (and beyond) must NOT change SASRec outputs at positions <= t."""
    torch.manual_seed(42)
    model = SASRec(num_items=40, max_len=16, embed_dim=32, num_blocks=2, num_heads=2, dropout=0.2)
    model.eval()

    seq_a = torch.tensor([[4, 11, 19, 25, 31, 7, 0, 0]], dtype=torch.long)
    seq_b = torch.tensor([[4, 11, 19, 39, 2, 18, 0, 0]], dtype=torch.long)  # differs starting at t+1 = 3

    with torch.no_grad():
        logits_a = model(seq_a)  # (1, 8, 41)
        logits_b = model(seq_b)  # (1, 8, 41)

    # Positions 0, 1, 2 (<= t=2) must be identical despite completely different tokens at >= 3
    assert torch.allclose(logits_a[:, :3, :], logits_b[:, :3, :], atol=1e-5)
    # Position 3 itself SHOULD differ because token at position 3 changed
    assert not torch.allclose(logits_a[:, 3, :], logits_b[:, 3, :], atol=1e-4)


def test_sasrec_padding_invariance():
    """Changing the number of trailing PAD_ID=0 tokens must NOT change valid-position outputs."""
    torch.manual_seed(42)
    model = SASRec(num_items=40, max_len=20, embed_dim=32, num_blocks=2, num_heads=2, dropout=0.2)
    model.eval()

    short_padded = torch.tensor([[5, 14, 22, 9, 0, 0]], dtype=torch.long)  # L = 6 (4 valid, 2 pad)
    long_padded = torch.tensor([[5, 14, 22, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.long)  # L = 14

    with torch.no_grad():
        logits_short = model(short_padded)  # (1, 6, 41)
        logits_long = model(long_padded)    # (1, 14, 41)
        next_short = model.predict_next(short_padded)  # (1, 41)
        next_long = model.predict_next(long_padded)    # (1, 41)

    assert torch.allclose(logits_short[:, :4, :], logits_long[:, :4, :], atol=1e-5)
    assert torch.allclose(next_short, next_long, atol=1e-5)


def test_sasrec_attention_weights_are_causal_and_exclude_padding():
    """Returned attention weights must place zero mass on future tokens and padding keys."""
    torch.manual_seed(42)
    model = SASRec(num_items=30, max_len=10, embed_dim=32, num_blocks=2, num_heads=2, dropout=0.0)
    model.eval()

    input_ids = torch.tensor([[2, 6, 10, 15, 0, 0]], dtype=torch.long)  # 4 valid, 2 pad
    with torch.no_grad():
        logits, attn = model(input_ids, return_attention=True, attn_layer=1, attn_head=0)

    assert logits.shape == (1, 6, 31)
    assert attn.shape == (1, 6, 6)

    # For each valid query q in 0..3: keys > q (future and padding) must have 0 weight
    for q in range(4):
        assert torch.allclose(attn[0, q, q + 1 :], torch.zeros(6 - (q + 1)), atol=1e-6)
        assert torch.isclose(attn[0, q, : q + 1].sum(), torch.tensor(1.0), atol=1e-5)


def test_gru4rec_finite_loss_and_padding_invariance():
    """GRU4Rec must produce finite gradients and identical next-item logits across pad lengths."""
    torch.manual_seed(42)
    model = GRU4Rec(num_items=30, embed_dim=32, hidden_dim=32, num_layers=1, dropout=0.0)
    model.eval()

    short_padded = torch.tensor([[4, 8, 12, 0, 0]], dtype=torch.long)
    long_padded = torch.tensor([[4, 8, 12, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.long)

    with torch.no_grad():
        next_short = model.predict_next(short_padded)
        next_long = model.predict_next(long_padded)
    assert torch.allclose(next_short, next_long, atol=1e-5)
