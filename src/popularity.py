# Owner: Student B
"""Most-Popular baseline recommender counted strictly on the training split."""

from collections import Counter

import torch

from src.config import PAD_ID, TOP_K


class PopularityModel:
    """Ranks items by raw interaction frequency computed strictly on `train`."""

    def __init__(self, num_items: int = 0, pad_id: int = PAD_ID) -> None:
        self.num_items = int(num_items)
        self.pad_id = int(pad_id)
        self.item_scores = torch.zeros(self.num_items + 1, dtype=torch.float32)

    def fit(
        self,
        train_sequences: dict[int, list[int]] | list[list[int]],
        num_items: int | None = None,
    ) -> "PopularityModel":
        """Count item occurrences strictly from training sequences (never val/test)."""
        sequences = (
            list(train_sequences.values())
            if isinstance(train_sequences, dict)
            else list(train_sequences)
        )

        counts: Counter[int] = Counter()
        max_seen_item = 0
        for seq in sequences:
            for item_id in seq:
                if item_id == self.pad_id:
                    continue
                counts[int(item_id)] += 1
                if item_id > max_seen_item:
                    max_seen_item = int(item_id)

        self.num_items = int(num_items) if num_items is not None else max(self.num_items, max_seen_item)
        scores = torch.zeros(self.num_items + 1, dtype=torch.float32)
        for item_id, count in counts.items():
            if 1 <= item_id <= self.num_items:
                scores[item_id] = float(count)

        scores[self.pad_id] = 0.0
        self.item_scores = scores
        return self

    def score_batch(self, histories: list[list[int]]) -> torch.Tensor:
        """Return raw popularity scores of shape (B, num_items + 1) for a batch of users."""
        batch_size = len(histories)
        return self.item_scores.unsqueeze(0).expand(batch_size, -1).clone()  # (B, N + 1)

    def recommend(self, history: list[int], top_k: int = TOP_K) -> list[tuple[int, float]]:
        """Return top-K unseen (item_id, raw_train_count) pairs for one user history."""
        scores = self.item_scores.clone()
        scores[self.pad_id] = float("-inf")
        for item_id in history:
            if 0 <= item_id <= self.num_items:
                scores[item_id] = float("-inf")

        k = min(top_k, self.num_items)
        values, indices = torch.topk(scores, k=k)
        results: list[tuple[int, float]] = []
        for idx, val in zip(indices.tolist(), values.tolist()):
            if val == float("-inf"):
                continue
            results.append((int(idx), float(val)))
        return results
