# Owner: Student B
"""Unit tests for Leave-One-Out split leakage, seen-item masking, exact HR@10/NDCG@10, and Popularity."""

import math

import pytest
import torch

from src.dataset import leave_one_out_split
from src.metrics import compute_ranking_metrics, evaluate_ranking
from src.popularity import PopularityModel


def test_leave_one_out_split_no_leakage_and_min_interactions():
    """Verify chronological LOO split keeps >=5 users and prevents val/test leakage."""
    synthetic_users = {
        0: [1, 2, 3, 4],            # < 5 interactions -> must be dropped
        1: [10, 20, 30, 40, 50],    # n = 5 -> train=[10,20,30], val=40, test=50
        2: [5, 6, 7, 8, 9, 11],     # n = 6 -> train=[5,6,7,8], val=9, test=11
    }

    train, val, test = leave_one_out_split(synthetic_users, min_interactions=5)

    assert 0 not in train and 0 not in val and 0 not in test
    assert set(train.keys()) == {1, 2}
    assert set(val.keys()) == {1, 2}
    assert set(test.keys()) == {1, 2}

    # Exact chronological split
    assert train[1] == [10, 20, 30]
    assert val[1] == 40
    assert test[1] == 50

    assert train[2] == [5, 6, 7, 8]
    assert val[2] == 9
    assert test[2] == 11

    # No future item leakage: val and test targets must not appear in train (for unique sequences)
    for uid in train:
        assert val[uid] not in train[uid]
        assert test[uid] not in train[uid]
        assert test[uid] != val[uid]


def test_exact_hr10_and_ndcg10_hand_calculated():
    """Compare compute_ranking_metrics against hand-calculated HR@10 and NDCG@10."""
    num_items = 15
    # 3 users, scores shape = (3, 16) with index 0 = PAD_ID
    scores = torch.zeros((3, num_items + 1), dtype=torch.float32)

    # User 0: target = 7, ranked #1 (score 10.0 > all others) -> HR=1, NDCG=1/log2(2)=1.0
    scores[0] = torch.linspace(0.0, 1.0, num_items + 1)
    scores[0, 7] = 10.0

    # User 1: target = 4, ranked #3 (items 1 and 2 have higher scores) -> HR=1, NDCG=1/log2(4)=0.5
    scores[1] = torch.zeros(num_items + 1)
    scores[1, 1] = 9.0
    scores[1, 2] = 8.0
    scores[1, 4] = 7.0

    # User 2: target = 15, ranked #11 (items 1..10 have higher scores) -> HR=0, NDCG=0.0
    scores[2] = torch.zeros(num_items + 1)
    for item_id in range(1, 11):
        scores[2, item_id] = float(20 - item_id)
    scores[2, 15] = 1.0

    histories = [[14], [14], [14]]
    targets = [7, 4, 15]

    result = compute_ranking_metrics(scores, histories, targets, top_k=10)

    expected_hr = (1.0 + 1.0 + 0.0) / 3.0
    expected_ndcg = (1.0 / math.log2(2) + 1.0 / math.log2(4) + 0.0) / 3.0

    assert result["num_users"] == 3
    assert result["hr"] == pytest.approx(expected_hr, abs=1e-6)
    assert result["ndcg"] == pytest.approx(expected_ndcg, abs=1e-6)


def test_seen_item_and_pad_masking_keeps_target_eligible():
    """PAD_ID=0 and seen items must be excluded, while held-out target stays eligible."""
    num_items = 12
    scores = torch.zeros((2, num_items + 1), dtype=torch.float32)

    # User 0: PAD_ID (0) and seen items (1, 2, 3) have huge scores; target=5 has score 2.0
    scores[0, 0] = 999.0
    scores[0, 1] = 500.0
    scores[0, 2] = 400.0
    scores[0, 3] = 300.0
    scores[0, 5] = 2.0

    # User 1: Edge case where target=6 also appears in history -> target must remain eligible!
    scores[1, 0] = 999.0
    scores[1, 1] = 500.0
    scores[1, 6] = 10.0
    scores[1, 7] = 5.0

    histories = [[1, 2, 3], [1, 6]]
    targets = [5, 6]

    res = compute_ranking_metrics(scores, histories, targets, top_k=10, return_per_user=True)

    # For User 0, PAD_ID and seen items {1, 2, 3} are masked -> target 5 is rank #1
    assert 0 not in res["topk_items"][0]
    assert 1 not in res["topk_items"][0]
    assert 2 not in res["topk_items"][0]
    assert 3 not in res["topk_items"][0]
    assert res["topk_items"][0][0] == 5

    # For User 1, target 6 remains eligible -> rank #1
    assert res["topk_items"][1][0] == 6
    assert res["hr"] == pytest.approx(1.0, abs=1e-6)
    assert res["ndcg"] == pytest.approx(1.0, abs=1e-6)


def test_ties_do_not_artificially_inflate_hr():
    """Identical scores across a 30-item catalog should not produce HR@10 == 1.0 for every item."""
    num_items = 30
    scores = torch.zeros((num_items, num_items + 1), dtype=torch.float32)
    histories = [[] for _ in range(num_items)]
    targets = list(range(1, num_items + 1))

    res = compute_ranking_metrics(scores, histories, targets, top_k=10)
    # Exactly 10 out of 30 items can sit in the top-10 positions
    assert res["hr"] == pytest.approx(10.0 / 30.0, abs=1e-6)


def test_popularity_baseline_train_only_and_evaluate_ranking():
    """PopularityModel must count strictly on train and exclude seen items."""
    train = {
        0: [1, 2, 2, 3],
        1: [2, 3, 4],
        2: [2, 5],
    }
    # Counts on train: item 2 -> 4, item 3 -> 2, items 1,4,5 -> 1, item 6 -> 0
    model = PopularityModel().fit(train, num_items=6)

    assert model.item_scores[0].item() == 0.0
    assert model.item_scores[2].item() == 4.0
    assert model.item_scores[3].item() == 2.0
    assert model.item_scores[6].item() == 0.0

    # If user already saw item 2, top recommendation must be item 3 (score 2.0)
    recs = model.recommend(history=[2], top_k=3)
    assert recs[0] == (3, 2.0)
    assert all(item_id != 2 and item_id != 0 for item_id, _ in recs)

    # Integration check with evaluate_ranking
    histories = [[1], [4]]
    targets = [2, 2]
    metrics = evaluate_ranking(model.score_batch, histories, targets, top_k=1, batch_size=1)
    assert metrics["hr"] == pytest.approx(1.0, abs=1e-6)
    assert metrics["ndcg"] == pytest.approx(1.0, abs=1e-6)
