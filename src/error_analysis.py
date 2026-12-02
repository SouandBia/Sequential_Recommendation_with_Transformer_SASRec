# Owner: Student A
"""History-length bucket evaluation (short/medium/long) and 3 representative failure cases."""

import csv
import json
import pickle
from pathlib import Path

import torch

from src.config import (
    ERROR_ANALYSIS_BUCKETS_CSV,
    EVAL_BATCH_SIZE,
    FAILURE_CASES_JSON,
    GRU4REC_CHECKPOINT_PATH,
    MAX_LEN,
    PAD_ID,
    PROCESSED_DATA_PATH,
    SASREC_CHECKPOINT_PATH,
    TOP_K,
)
from src.gru4rec import GRU4Rec
from src.metrics import evaluate_ranking
from src.popularity import PopularityModel
from src.sasrec import SASRec


def _bucket_name(history_len: int) -> str:
    """Assign a user's test history length to short, medium, or long bucket."""
    if history_len < 20:
        return "short (<20)"
    if history_len <= 100:
        return "medium (20-100)"
    return "long (>100)"


def _right_pad(histories: list[list[int]], max_len: int) -> torch.Tensor:
    """Truncate each history to the most recent `max_len` items and right-pad with PAD_ID."""
    padded = torch.full((len(histories), max_len), PAD_ID, dtype=torch.long)
    for row_idx, seq in enumerate(histories):
        recent = seq[-max_len:]
        padded[row_idx, : len(recent)] = torch.tensor(recent, dtype=torch.long)
    return padded


def _load_neural_checkpoint(model_type: str, ckpt_path: Path, device: torch.device) -> tuple[torch.nn.Module, int]:
    """Load a saved SASRec or GRU4Rec checkpoint and return (model, max_len)."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = dict(ckpt["config"])
    max_len = int(cfg.get("max_len", MAX_LEN))
    num_items = int(ckpt["num_items"])

    if model_type == "sasrec":
        model: torch.nn.Module = SASRec(
            num_items=num_items,
            max_len=max_len,
            embed_dim=cfg["embed_dim"],
            num_blocks=cfg["num_blocks"],
            num_heads=cfg["num_heads"],
            dropout=cfg["dropout"],
            pad_id=cfg.get("pad_id", PAD_ID),
        ).to(device)
    else:
        model = GRU4Rec(
            num_items=num_items,
            embed_dim=cfg["embed_dim"],
            hidden_dim=cfg["hidden_dim"],
            num_layers=cfg["num_layers"],
            dropout=cfg["dropout"],
            pad_id=cfg.get("pad_id", PAD_ID),
        ).to(device)

    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, max_len


def _format_movie(item_id: int, item2meta: dict[int, dict]) -> dict:
    """Format a movie ID into a concise dict with title and genres."""
    meta = item2meta.get(item_id, {"title": f"Item {item_id}", "genres": []})
    return {
        "item_id": int(item_id),
        "title": meta["title"],
        "genres": list(meta.get("genres", [])),
    }


def run_error_analysis(
    data_path: Path = PROCESSED_DATA_PATH,
    sasrec_ckpt: Path = SASREC_CHECKPOINT_PATH,
    gru4rec_ckpt: Path = GRU4REC_CHECKPOINT_PATH,
) -> dict:
    """Evaluate all available models by history-length buckets and export 3 failure cases."""
    if not data_path.exists():
        raise FileNotFoundError(f"Processed dataset not found at {data_path}. Run `python -m src.dataset` first.")

    with open(data_path, "rb") as f:
        data = pickle.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    user_ids = sorted(data["train"].keys())
    test_histories = [data["train"][u] + [data["val"][u]] for u in user_ids]
    test_targets = [data["test"][u] for u in user_ids]
    item2meta: dict[int, dict] = data["item2meta"]

    # 1. Evaluate Most-Popular
    pop_model = PopularityModel().fit(data["train"], num_items=data["num_items"])
    model_results: dict[str, dict] = {
        "popular": evaluate_ranking(
            pop_model.score_batch,
            test_histories,
            test_targets,
            top_k=TOP_K,
            batch_size=EVAL_BATCH_SIZE,
            return_per_user=True,
        )
    }

    # 2. Evaluate GRU4Rec and SASRec if checkpoints exist
    for name, ckpt_path in [("gru4rec", gru4rec_ckpt), ("sasrec", sasrec_ckpt)]:
        if not ckpt_path.exists():
            print(f"[Warning] Checkpoint not found for {name} at {ckpt_path}; skipping.")
            continue
        model, max_len = _load_neural_checkpoint(name, ckpt_path, device)

        def _make_score_fn(m: torch.nn.Module, seq_len: int):
            def _score_batch(batch_histories: list[list[int]]) -> torch.Tensor:
                inp = _right_pad(batch_histories, max_len=seq_len).to(device)
                with torch.no_grad():
                    return m.predict_next(inp).float().cpu()

            return _score_batch

        model_results[name] = evaluate_ranking(
            _make_score_fn(model, max_len),
            test_histories,
            test_targets,
            top_k=TOP_K,
            batch_size=EVAL_BATCH_SIZE,
            return_per_user=True,
        )

    # 3. Aggregate metrics by history-length buckets
    bucket_order = ["short (<20)", "medium (20-100)", "long (>100)"]
    bucket_indices: dict[str, list[int]] = {b: [] for b in bucket_order}
    for idx, hist in enumerate(test_histories):
        bucket_indices[_bucket_name(len(hist))].append(idx)

    bucket_rows: list[dict] = []
    print("\n=== Test HR@10 & NDCG@10 by History-Length Bucket ===")
    print(f"{'Bucket':<18} {'Users':>6}  {'Model':<10} {'HR@10':>8} {'NDCG@10':>9}")
    print("-" * 58)
    for bucket in bucket_order:
        idxs = bucket_indices[bucket]
        if not idxs:
            continue
        for model_name, res in model_results.items():
            hr = sum(res["per_user_hr"][i] for i in idxs) / len(idxs)
            ndcg = sum(res["per_user_ndcg"][i] for i in idxs) / len(idxs)
            print(f"{bucket:<18} {len(idxs):>6}  {model_name:<10} {hr:>8.4f} {ndcg:>9.4f}")
            bucket_rows.append(
                {
                    "bucket": bucket,
                    "num_users": len(idxs),
                    "model": model_name,
                    "hr10": f"{hr:.6f}",
                    "ndcg10": f"{ndcg:.6f}",
                }
            )

    ERROR_ANALYSIS_BUCKETS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(ERROR_ANALYSIS_BUCKETS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["bucket", "num_users", "model", "hr10", "ndcg10"])
        writer.writeheader()
        writer.writerows(bucket_rows)
    print(f"\nSaved bucket metrics to {ERROR_ANALYSIS_BUCKETS_CSV}.")

    # 4. Select 3 representative failure cases for the primary model (SASRec if available)
    primary_model = "sasrec" if "sasrec" in model_results else list(model_results.keys())[0]
    primary_res = model_results[primary_model]
    missed_indices = [i for i, hit in enumerate(primary_res["per_user_hr"]) if hit == 0.0]

    selected: list[tuple[str, int]] = []
    used_indices: set[int] = set()

    # Case 1: Short history failure (< 20 interactions)
    for i in missed_indices:
        if len(test_histories[i]) < 20:
            selected.append(("Short-history cold sequential context", i))
            used_indices.add(i)
            break

    # Case 2: Sudden genre shift (target movie shares 0 genres with the last 3 watched movies)
    for i in missed_indices:
        if i in used_indices or len(test_histories[i]) < 20:
            continue
        recent_genres = set()
        for item_id in test_histories[i][-3:]:
            recent_genres.update(item2meta.get(item_id, {}).get("genres", []))
        target_genres = set(item2meta.get(test_targets[i], {}).get("genres", []))
        if recent_genres and target_genres and recent_genres.isdisjoint(target_genres):
            selected.append(("Abrupt genre shift at target step", i))
            used_indices.add(i)
            break

    # Case 3: Baseline hit where primary missed (or long-history truncation miss)
    for i in missed_indices:
        if i in used_indices:
            continue
        gru_hit = "gru4rec" in model_results and model_results["gru4rec"]["per_user_hr"][i] > 0.0
        pop_hit = model_results["popular"]["per_user_hr"][i] > 0.0
        if gru_hit or pop_hit:
            reason = "GRU4Rec/Popular hit while SASRec missed"
            selected.append((reason, i))
            used_indices.add(i)
            break

    # Fill up to 3 cases if any category above had no match
    for i in missed_indices:
        if len(selected) >= 3:
            break
        if i not in used_indices:
            selected.append(("Long-history miss", i))
            used_indices.add(i)

    failure_cases: list[dict] = []
    print(f"\n=== 3 Representative Failure Cases ({primary_model.upper()}) ===")
    for case_num, (reason, idx) in enumerate(selected[:3], start=1):
        uid = user_ids[idx]
        hist = test_histories[idx]
        target_id = test_targets[idx]
        case = {
            "case_id": case_num,
            "reason": reason,
            "user_id": int(uid),
            "history_length": len(hist),
            "bucket": _bucket_name(len(hist)),
            "recent_5_watched": [_format_movie(i, item2meta) for i in hist[-5:]],
            "ground_truth_target": _format_movie(target_id, item2meta),
            "predictions_top5": {
                m_name: [_format_movie(i, item2meta) for i in res["topk_items"][idx][:5]]
                for m_name, res in model_results.items()
            },
        }
        failure_cases.append(case)

        recent_str = " -> ".join(f"{m['title']} [{'/'.join(m['genres'])}]" for m in case["recent_5_watched"])
        tgt = case["ground_truth_target"]
        print(f"\nCase {case_num}: {reason} (user={uid}, history_len={len(hist)}, bucket={case['bucket']})")
        print(f"  Recent 5 watched : {recent_str}")
        print(f"  Ground-truth next: {tgt['title']} [{'/'.join(tgt['genres'])}]")
        for m_name, preds in case["predictions_top5"].items():
            pred_str = ", ".join(m["title"] for m in preds)
            print(f"  {m_name:<8} Top-5   : {pred_str}")

    FAILURE_CASES_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(FAILURE_CASES_JSON, "w", encoding="utf-8") as f:
        json.dump(failure_cases, f, ensure_ascii=False, indent=2)
    print(f"\nSaved failure cases to {FAILURE_CASES_JSON}.")

    return {"buckets": bucket_rows, "failure_cases": failure_cases}


if __name__ == "__main__":
    run_error_analysis()
