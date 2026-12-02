# Owner: Student A
"""Pure PyTorch SASRec model with right-padding, causal mask, and key-padding mask."""

import torch
import torch.nn as nn

from src.config import DROPOUT, EMBED_DIM, MAX_LEN, NUM_BLOCKS, NUM_HEADS, PAD_ID


class SASRecBlock(nn.Module):
    """Single Pre-LayerNorm causal Transformer block (Self-Attention + 2-layer FFN)."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
        )
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        causal_mask: torch.Tensor,
        pad_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        need_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run one causal self-attention + FFN block.

        Args:
            x: Hidden states of shape (B, L, d).
            causal_mask: Bool mask of shape (L, L), True where key > query (future blocked).
            pad_mask: Bool key-padding mask of shape (B, L), True at PAD_ID positions.
            valid_mask: Bool mask of shape (B, L, 1), True at valid non-padding positions.
            need_weights: Whether to return per-head attention weights (B, H, L, L).
        """
        # 1. Pre-LayerNorm Causal Self-Attention + Residual
        normed = self.norm1(x)  # (B, L, d)
        attn_out, attn_weights = self.attn(
            normed,
            normed,
            normed,
            attn_mask=causal_mask,
            key_padding_mask=pad_mask,
            need_weights=need_weights,
            average_attn_weights=False,
        )  # attn_out: (B, L, d), attn_weights: (B, H, L, L) or None
        x = x + self.dropout1(attn_out)
        x = x * valid_mask  # Zero out padding positions to keep sequence states clean

        # 2. Pre-LayerNorm 2-layer Feed-Forward Network + Residual
        normed = self.norm2(x)  # (B, L, d)
        x = x + self.dropout2(self.ffn(normed))
        x = x * valid_mask
        return x, attn_weights


class SASRec(nn.Module):
    """Self-Attentive Sequential Recommendation (Kang & McAuley, 2018) in pure PyTorch."""

    def __init__(
        self,
        num_items: int,
        max_len: int = MAX_LEN,
        embed_dim: int = EMBED_DIM,
        num_blocks: int = NUM_BLOCKS,
        num_heads: int = NUM_HEADS,
        dropout: float = DROPOUT,
        pad_id: int = PAD_ID,
    ) -> None:
        super().__init__()
        self.num_items = int(num_items)
        self.max_len = int(max_len)
        self.embed_dim = int(embed_dim)
        self.num_blocks = int(num_blocks)
        self.num_heads = int(num_heads)
        self.dropout = float(dropout)
        self.pad_id = int(pad_id)

        self.item_emb = nn.Embedding(self.num_items + 1, self.embed_dim, padding_idx=self.pad_id)
        self.pos_emb = nn.Embedding(self.max_len, self.embed_dim)
        self.emb_dropout = nn.Dropout(self.dropout)

        self.blocks = nn.ModuleList(
            [SASRecBlock(self.embed_dim, self.num_heads, self.dropout) for _ in range(self.num_blocks)]
        )
        self.final_norm = nn.LayerNorm(self.embed_dim)
        self.output_layer = nn.Linear(self.embed_dim, self.num_items + 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        return_attention: bool = False,
        attn_layer: int = -1,
        attn_head: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Compute full-catalog logits at every sequence position.

        Args:
            input_ids: Right-padded item IDs of shape (B, L), with >= 1 valid item per row.
            return_attention: When True, also return attention weights (B, L, L) for (attn_layer, attn_head).
            attn_layer: Transformer block index (supports negative indexing, default last block).
            attn_head: Attention head index in 0 .. num_heads - 1.

        Returns:
            logits of shape (B, L, num_items + 1), or (logits, attn_weights) if return_attention=True.
        """
        batch_size, seq_len = input_ids.shape
        if seq_len > self.max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds model max_len={self.max_len}.")

        device = input_ids.device

        # Right-padding mask: True at PAD_ID=0 positions -> blocked as keys in attention
        pad_mask = input_ids.eq(self.pad_id)  # (B, L)
        valid_mask = (~pad_mask).unsqueeze(-1)  # (B, L, 1)

        # Causal mask: True above main diagonal (key > query) -> blocks future leakage.
        # Because sequences are right-padded with >=1 valid item at index 0, every query row
        # can attend to at least key 0, preventing all-masked softmax NaNs.
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), device=device, dtype=torch.bool),
            diagonal=1,
        )  # (L, L)

        positions = torch.arange(seq_len, device=device).unsqueeze(0)  # (1, L)
        x = self.item_emb(input_ids) + self.pos_emb(positions)  # (B, L, d)
        x = self.emb_dropout(x)
        x = x * valid_mask

        target_layer = attn_layer if attn_layer >= 0 else self.num_blocks + attn_layer
        selected_attn: torch.Tensor | None = None

        for layer_idx, block in enumerate(self.blocks):
            want_weights = return_attention and (layer_idx == target_layer)
            x, attn_weights = block(
                x,
                causal_mask=causal_mask,
                pad_mask=pad_mask,
                valid_mask=valid_mask,
                need_weights=want_weights,
            )
            if want_weights and attn_weights is not None:
                selected_attn = attn_weights[:, attn_head, :, :]  # (B, L, L)

        hidden = self.final_norm(x)  # (B, L, d)
        logits = self.output_layer(hidden)  # (B, L, num_items + 1)

        if return_attention:
            assert selected_attn is not None, f"Invalid attn_layer={attn_layer} for {self.num_blocks} blocks."
            return logits, selected_attn
        return logits

    def predict_next(
        self,
        input_ids: torch.Tensor,
        return_attention: bool = False,
        attn_layer: int = -1,
        attn_head: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Predict next-item logits from the last valid (non-padding) position.

        Args:
            input_ids: Right-padded item IDs of shape (B, L).
            return_attention: When True, also return attention weights from the last valid
                position over all input positions, shape (B, L).
        """
        last_idx = (input_ids != self.pad_id).sum(dim=1).clamp(min=1) - 1  # (B,)
        batch_idx = torch.arange(input_ids.size(0), device=input_ids.device)

        if return_attention:
            logits, attn_matrix = self.forward(
                input_ids,
                return_attention=True,
                attn_layer=attn_layer,
                attn_head=attn_head,
            )  # logits: (B, L, N+1), attn_matrix: (B, L, L)
            last_logits = logits[batch_idx, last_idx]  # (B, N+1)
            last_attn = attn_matrix[batch_idx, last_idx, :]  # (B, L)
            return last_logits, last_attn

        logits = self.forward(input_ids)  # (B, L, N+1)
        return logits[batch_idx, last_idx]  # (B, N+1)
