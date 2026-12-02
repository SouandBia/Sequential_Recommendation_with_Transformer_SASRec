# Owner: Student B
"""Full-catalog ranking evaluator (HR@10, NDCG@10) with seen-item and padding masking."""

import math
from typing import Callable

import numpy as np
import torch

from src.config import EVAL_BATCH_SIZE, PAD_ID, TOP_K


def mask_scores(
    scores: torch.Tensor | np.ndarray,
    histories: list[list[int]],
    targets: list[int] | None = None,
    pad_id: int = PAD_ID,
) -> torch.Tensor:
    """Mask PAD_ID and seen history items to -inf while keeping the target item eligible.

    Args:
        scores: Raw model logits/scores of shape (B, num_items + 1).
        histories: Input watch history item IDs for each user in the batch.
        targets: Optional held-out target item IDs (kept unmasked even if seen).
        pad_id: Padding index (always masked out).

    Returns:
        Cloned float32 tensor of shape (B, num_items + 1) with disallowed items set to -inf.
    """
    if isinstance(scores, np.ndarray):
        masked = torch.as_tensor(scores, dtype=torch.float32).clone()
    else:
        masked = scores.detach().to(dtype=torch.float32).clone()

    if masked.ndim != 2:
        raise ValueError(f"Expected 2D scores tensor (B, num_items + 1), got shape {tuple(masked.shape)}.")

    num_cols = masked.shape[1]
    masked[:, pad_id] = float("-inf")

    for row_idx, history in enumerate(histories):
        target_id = targets[row_idx] if targets is not None else None
        for item_id in history:
            if item_id == pad_id or item_id == target_id:
                continue
            if 0 <= item_id < num_cols:
                masked[row_idx, item_id] = float("-inf")

    return masked


def compute_ranking_metrics(
    scores: torch.Tensor | np.ndarray,
    histories: list[list[int]],
    targets: list[int],
    top_k: int = TOP_K,
    pad_id: int = PAD_ID,
    return_per_user: bool = False,
) -> dict:
    """Compute exact full-catalog HR@K and NDCG@K for one batch of scores.

    Formulas:
      HR@K   = (1 / |U|) * sum I(rank_u <= K)
      NDCG@K = (1 / |U|) * sum [ I(rank_u <= K) / log2(rank_u + 1) ]
    """
    if len(histories) != len(targets):
        raise ValueError("histories and targets must have the same length.")
    if len(targets) == 0:
        result = {"hr": 0.0, "ndcg": 0.0, "num_users": 0}
        if return_per_user:
            result.update({"per_user_hr": [], "per_user_ndcg": [], "topk_items": []})
        return result

    masked = mask_scores(scores, histories, targets=targets, pad_id=pad_id)  # (B, N + 1)
    max_k = min(top_k, masked.shape[1] - 1)
    topk_values, topk_indices = torch.topk(masked, k=max_k, dim=-1)  # (B, K)
    topk_values_list = topk_values.cpu().tolist()
    topk_indices_list = topk_indices.cpu().tolist()

    per_user_hr: list[float] = []
    per_user_ndcg: list[float] = []
    filtered_topk: list[list[int]] = []

    for vals, idxs, target_id in zip(topk_values_list, topk_indices_list, targets):
        # Drop any -inf entries (masked PAD_ID or seen items in tiny catalogs)
        preds = [int(item_id) for item_id, score in zip(idxs, vals) if math.isfinite(score)]
        filtered_topk.append(preds)
        if target_id in preds:
            rank = preds.index(target_id) + 1  # 1-indexed rank in 1..K
            per_user_hr.append(1.0)
            per_user_ndcg.append(1.0 / math.log2(rank + 1))
        else:
            per_user_hr.append(0.0)
            per_user_ndcg.append(0.0)

    num_users = len(targets)
    result = {
        "hr": float(sum(per_user_hr) / num_users),
        "ndcg": float(sum(per_user_ndcg) / num_users),
        "num_users": num_users,
    }
    if return_per_user:
        result["per_user_hr"] = per_user_hr
        result["per_user_ndcg"] = per_user_ndcg
        result["topk_items"] = filtered_topk
    return result


def evaluate_ranking(
    score_fn: Callable[[list[list[int]]], torch.Tensor | np.ndarray],
    histories: list[list[int]],
    targets: list[int],
    top_k: int = TOP_K,
    batch_size: int = EVAL_BATCH_SIZE,
    pad_id: int = PAD_ID,
    return_per_user: bool = False,
) -> dict:
    """Evaluate any recommender over all users in batches using identical ranking rules.

    Args:
        score_fn: Callable taking a batch of user histories and returning (B, num_items + 1) scores.
        histories: Ordered list of user histories.
        targets: Ordered list of held-out target item IDs matching `histories`.
        top_k: Cutoff K (default 10).
        batch_size: Evaluation batch size.
        pad_id: Padding index to mask out.
        return_per_user: When True, also returns per-user HR, NDCG, and top-K predictions.
    """
    all_hr: list[float] = []
    all_ndcg: list[float] = []
    all_topk: list[list[int]] = []

    for start in range(0, len(histories), batch_size):
        batch_histories = histories[start : start + batch_size]
        batch_targets = targets[start : start + batch_size]
        batch_scores = score_fn(batch_histories)  # (B, N + 1)

        batch_res = compute_ranking_metrics(
            batch_scores,
            batch_histories,
            batch_targets,
            top_k=top_k,
            pad_id=pad_id,
            return_per_user=True,
        )
        all_hr.extend(batch_res["per_user_hr"])
        all_ndcg.extend(batch_res["per_user_ndcg"])
        if return_per_user:
            all_topk.extend(batch_res["topk_items"])

    num_users = len(all_hr)
    result = {
        "hr": float(sum(all_hr) / num_users) if num_users > 0 else 0.0,
        "ndcg": float(sum(all_ndcg) / num_users) if num_users > 0 else 0.0,
        "num_users": num_users,
    }
    if return_per_user:
        result["per_user_hr"] = all_hr
        result["per_user_ndcg"] = all_ndcg
        result["topk_items"] = all_topk
    return result
