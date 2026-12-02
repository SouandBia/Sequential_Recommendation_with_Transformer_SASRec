# Owner: Student A
"""Simple pure PyTorch GRU4Rec next-item sequential recommendation model."""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.config import DROPOUT, EMBED_DIM, GRU_HIDDEN_DIM, GRU_NUM_LAYERS, PAD_ID


class GRU4Rec(nn.Module):
    """Session/sequential GRU recommender with right-padding support."""

    def __init__(
        self,
        num_items: int,
        embed_dim: int = EMBED_DIM,
        hidden_dim: int = GRU_HIDDEN_DIM,
        num_layers: int = GRU_NUM_LAYERS,
        dropout: float = DROPOUT,
        pad_id: int = PAD_ID,
    ) -> None:
        super().__init__()
        self.num_items = int(num_items)
        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.pad_id = int(pad_id)

        self.item_emb = nn.Embedding(self.num_items + 1, self.embed_dim, padding_idx=self.pad_id)
        self.emb_dropout = nn.Dropout(self.dropout)
        self.gru = nn.GRU(
            input_size=self.embed_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout if self.num_layers > 1 else 0.0,
        )
        self.out_dropout = nn.Dropout(self.dropout)
        self.output_layer = nn.Linear(self.hidden_dim, self.num_items + 1)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Compute full-catalog next-item logits at every position.

        Args:
            input_ids: Right-padded item IDs of shape (B, L), with >= 1 valid item per row.

        Returns:
            logits: Raw next-item scores of shape (B, L, num_items + 1).
        """
        seq_len = input_ids.size(1)
        lengths = (input_ids != self.pad_id).sum(dim=1).clamp(min=1)  # (B,)

        x = self.emb_dropout(self.item_emb(input_ids))  # (B, L, d)

        # Pack padded sequences so trailing PAD_ID=0 tokens never update the GRU hidden state
        packed = pack_padded_sequence(
            x,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.gru(packed)
        gru_out, _ = pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=seq_len,
        )  # (B, L, hidden_dim)

        logits = self.output_layer(self.out_dropout(gru_out))  # (B, L, num_items + 1)
        return logits

    def predict_next(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Predict next-item logits from the last valid (non-padding) position.

        Args:
            input_ids: Right-padded item IDs of shape (B, L).

        Returns:
            last_logits: Next-item scores of shape (B, num_items + 1).
        """
        logits = self.forward(input_ids)  # (B, L, num_items + 1)
        last_idx = (input_ids != self.pad_id).sum(dim=1).clamp(min=1) - 1  # (B,)
        batch_idx = torch.arange(input_ids.size(0), device=input_ids.device)
        return logits[batch_idx, last_idx]  # (B, num_items + 1)
