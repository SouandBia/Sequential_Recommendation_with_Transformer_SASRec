# Owner: Student A
"""Simple argparse CLI for training and evaluating Most-Popular, GRU4Rec, and SASRec."""

import argparse
import csv
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.config import (
    BASELINES_CSV,
    BATCH_SIZE,
    CHECKPOINTS_DIR,
    DROPOUT,
    EMBED_DIM,
    EPOCHS,
    EVAL_BATCH_SIZE,
    FINAL_RESULTS_CSV,
    GRU_HIDDEN_DIM,
    GRU_NUM_LAYERS,
    LEARNING_RATE,
    MAX_LEN,
    NUM_BLOCKS,
    NUM_HEADS,
    PAD_ID,
    PROCESSED_DATA_PATH,
    SEED,
    TOP_K,
)
from src.gru4rec import GRU4Rec
from src.metrics import evaluate_ranking
from src.popularity import PopularityModel
from src.sasrec import SASRec


def _set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _right_pad_histories(histories: list[list[int]], max_len: int, pad_id: int = PAD_ID) -> torch.Tensor:
    """Truncate each history to its most recent `max_len` items and right-pad with `pad_id`."""
    batch_size = len(histories)
    padded = torch.full((batch_size, max_len), pad_id, dtype=torch.long)  # (B, L)
    for row_idx, seq in enumerate(histories):
        recent = seq[-max_len:]  # keep most recent L items
        if len(recent) == 0:
            raise ValueError("Every training/evaluation sequence must have at least 1 valid item.")
        padded[row_idx, : len(recent)] = torch.tensor(recent, dtype=torch.long)
    return padded


class _ShiftedSequenceDataset(Dataset):
    """Builds right-padded shifted (input_seq, target_seq) pairs from the train split."""

    def __init__(self, train_dict: dict[int, list[int]], max_len: int, pad_id: int = PAD_ID) -> None:
        self.samples: list[tuple[list[int], list[int]]] = []
        self.max_len = max_len
        self.pad_id = pad_id

        for user_id in sorted(train_dict.keys()):
            seq = train_dict[user_id]
            if len(seq) < 2:
                continue
            # Keep the most recent L+1 items so shifted input & target each have length <= L
            window = seq[-(max_len + 1) :]
            inp = window[:-1]
            tgt = window[1:]
            self.samples.append((inp, tgt))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        inp, tgt = self.samples[idx]
        inp_tensor = torch.full((self.max_len,), self.pad_id, dtype=torch.long)  # (L,)
        tgt_tensor = torch.full((self.max_len,), self.pad_id, dtype=torch.long)  # (L,)
        valid_len = len(inp)
        inp_tensor[:valid_len] = torch.tensor(inp, dtype=torch.long)
        tgt_tensor[:valid_len] = torch.tensor(tgt, dtype=torch.long)
        return inp_tensor, tgt_tensor


def _upsert_csv_row(csv_path: Path, row: dict) -> None:
    """Write or update a model's row in a results CSV file cleanly."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model",
        "val_hr10",
        "val_ndcg10",
        "test_hr10",
        "test_ndcg10",
        "best_epoch",
        "total_train_time_s",
        "peak_vram_mb",
        "seed",
        "max_len",
    ]
    existing_rows: list[dict] = []
    if csv_path.exists():
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            existing_rows = [r for r in reader if r.get("model") != row["model"]]

    existing_rows.append(row)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(existing_rows)


def _evaluate_neural_model(
    model: nn.Module,
    histories: list[list[int]],
    targets: list[int],
    max_len: int,
    device: torch.device,
    use_amp: bool,
) -> dict:
    """Evaluate a PyTorch sequential model using the shared full-catalog evaluator."""
    model.eval()

    def _score_batch(batch_histories: list[list[int]]) -> torch.Tensor:
        input_ids = _right_pad_histories(batch_histories, max_len=max_len, pad_id=PAD_ID).to(device)
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", enabled=use_amp):
            logits = model.predict_next(input_ids)  # (B, num_items + 1)
        return logits.float().cpu()

    return evaluate_ranking(
        score_fn=_score_batch,
        histories=histories,
        targets=targets,
        top_k=TOP_K,
        batch_size=EVAL_BATCH_SIZE,
        pad_id=PAD_ID,
    )


def _run_popular(data: dict, args: argparse.Namespace) -> None:
    """Fit Most-Popular strictly on train, evaluate on val and test once, and save CSVs."""
    start_time = time.perf_counter()
    user_ids = sorted(data["train"].keys())
    val_histories = [data["train"][u] for u in user_ids]
    val_targets = [data["val"][u] for u in user_ids]
    test_histories = [data["train"][u] + [data["val"][u]] for u in user_ids]
    test_targets = [data["test"][u] for u in user_ids]

    model = PopularityModel().fit(data["train"], num_items=data["num_items"])
    val_metrics = evaluate_ranking(model.score_batch, val_histories, val_targets, top_k=TOP_K)
    test_metrics = evaluate_ranking(model.score_batch, test_histories, test_targets, top_k=TOP_K)
    elapsed_s = time.perf_counter() - start_time

    print(
        f"[popular] Val HR@10={val_metrics['hr']:.4f}, Val NDCG@10={val_metrics['ndcg']:.4f} | "
        f"Test HR@10={test_metrics['hr']:.4f}, Test NDCG@10={test_metrics['ndcg']:.4f} "
        f"({elapsed_s:.2f}s)"
    )

    row = {
        "model": "popular",
        "val_hr10": f"{val_metrics['hr']:.6f}",
        "val_ndcg10": f"{val_metrics['ndcg']:.6f}",
        "test_hr10": f"{test_metrics['hr']:.6f}",
        "test_ndcg10": f"{test_metrics['ndcg']:.6f}",
        "best_epoch": 0,
        "total_train_time_s": f"{elapsed_s:.2f}",
        "peak_vram_mb": "0.00",
        "seed": args.seed,
        "max_len": args.max_len,
    }
    _upsert_csv_row(BASELINES_CSV, row)
    _upsert_csv_row(FINAL_RESULTS_CSV, row)
    print(f"Saved results to {BASELINES_CSV} and {FINAL_RESULTS_CSV}.")


def _run_neural(data: dict, args: argparse.Namespace) -> None:
    """Train GRU4Rec or SASRec with Full-Catalog Cross-Entropy, checkpoint on Val NDCG@10, test once."""
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    use_amp = device.type == "cuda"

    num_items = int(data["num_items"])
    user_ids = sorted(data["train"].keys())
    val_histories = [data["train"][u] for u in user_ids]
    val_targets = [data["val"][u] for u in user_ids]
    test_histories = [data["train"][u] + [data["val"][u]] for u in user_ids]
    test_targets = [data["test"][u] for u in user_ids]

    if args.model == "sasrec":
        model_config = {
            "max_len": args.max_len,
            "embed_dim": args.embed_dim,
            "num_blocks": args.num_blocks,
            "num_heads": args.num_heads,
            "dropout": args.dropout,
            "pad_id": PAD_ID,
        }
        model: nn.Module = SASRec(num_items=num_items, **model_config).to(device)
    elif args.model == "gru4rec":
        model_config = {
            "embed_dim": args.embed_dim,
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
            "pad_id": PAD_ID,
        }
        model = GRU4Rec(num_items=num_items, **model_config).to(device)
    else:
        raise ValueError(f"Unsupported neural model: {args.model}")

    train_dataset = _ShiftedSequenceDataset(data["train"], max_len=args.max_len, pad_id=PAD_ID)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)

    # Full-Catalog Cross-Entropy over shifted targets; PAD_ID=0 positions are ignored
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = CHECKPOINTS_DIR / f"{args.model}_best.pt"

    print(
        f"Training {args.model.upper()} on {device} (AMP={use_amp}, "
        f"users={len(user_ids)}, items={num_items}, L={args.max_len}, epochs={args.epochs})"
    )

    if use_amp:
        torch.cuda.reset_peak_memory_stats(device)

    best_val_ndcg = -1.0
    best_val_hr = 0.0
    best_epoch = 0
    total_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        total_loss = 0.0
        num_batches = 0

        for inp_ids, tgt_ids in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False):
            inp_ids = inp_ids.to(device)  # (B, L)
            tgt_ids = tgt_ids.to(device)  # (B, L)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                logits = model(inp_ids)  # (B, L, num_items + 1)
                loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_ids.reshape(-1))

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += float(loss.item())
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        val_metrics = _evaluate_neural_model(model, val_histories, val_targets, args.max_len, device, use_amp)
        epoch_time = time.perf_counter() - epoch_start
        peak_vram_mb = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 2) if use_amp else 0.0
        )

        marker = ""
        if val_metrics["ndcg"] > best_val_ndcg:
            best_val_ndcg = val_metrics["ndcg"]
            best_val_hr = val_metrics["hr"]
            best_epoch = epoch
            torch.save(
                {
                    "model_type": args.model,
                    "state_dict": model.state_dict(),
                    "config": {**model_config, "max_len": args.max_len},
                    "seed": args.seed,
                    "num_items": num_items,
                    "best_epoch": best_epoch,
                    "best_val_hr10": best_val_hr,
                    "best_val_ndcg10": best_val_ndcg,
                },
                checkpoint_path,
            )
            marker = " *best*"

        print(
            f"Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | "
            f"Val HR@10={val_metrics['hr']:.4f} | Val NDCG@10={val_metrics['ndcg']:.4f} | "
            f"time={epoch_time:.2f}s | peak_vram={peak_vram_mb:.1f} MB{marker}"
        )

    total_train_time = time.perf_counter() - total_start
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if use_amp else 0.0

    # Load best validation checkpoint and run Test evaluation ONCE
    best_ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["state_dict"])
    test_metrics = _evaluate_neural_model(model, test_histories, test_targets, args.max_len, device, use_amp)

    print(
        f"\n[{args.model}] Best Val Epoch={best_epoch} "
        f"(Val HR@10={best_val_hr:.4f}, Val NDCG@10={best_val_ndcg:.4f})\n"
        f"[{args.model}] Final Test HR@10={test_metrics['hr']:.4f}, "
        f"Test NDCG@10={test_metrics['ndcg']:.4f} | "
        f"Total time={total_train_time:.2f}s | Peak VRAM={peak_vram_mb:.1f} MB"
    )

    row = {
        "model": args.model,
        "val_hr10": f"{best_val_hr:.6f}",
        "val_ndcg10": f"{best_val_ndcg:.6f}",
        "test_hr10": f"{test_metrics['hr']:.6f}",
        "test_ndcg10": f"{test_metrics['ndcg']:.6f}",
        "best_epoch": best_epoch,
        "total_train_time_s": f"{total_train_time:.2f}",
        "peak_vram_mb": f"{peak_vram_mb:.2f}",
        "seed": args.seed,
        "max_len": args.max_len,
    }
    if args.model == "gru4rec":
        _upsert_csv_row(BASELINES_CSV, row)
    _upsert_csv_row(FINAL_RESULTS_CSV, row)
    print(f"Saved checkpoint to {checkpoint_path} and logged metrics to {FINAL_RESULTS_CSV}.")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for training Most-Popular, GRU4Rec, or SASRec."""
    parser = argparse.ArgumentParser(description="Train and evaluate MovieLens-1M recommenders.")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["popular", "gru4rec", "sasrec"],
        help="Model to run: popular, gru4rec, or sasrec.",
    )
    parser.add_argument("--data_path", type=str, default=str(PROCESSED_DATA_PATH))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--max_len", type=int, default=MAX_LEN)
    parser.add_argument("--embed_dim", type=int, default=EMBED_DIM)
    parser.add_argument("--num_blocks", type=int, default=NUM_BLOCKS)
    parser.add_argument("--num_heads", type=int, default=NUM_HEADS)
    parser.add_argument("--hidden_dim", type=int, default=GRU_HIDDEN_DIM)
    parser.add_argument("--num_layers", type=int, default=GRU_NUM_LAYERS)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    return parser.parse_args()


def main() -> None:
    """Entry point for training and evaluating a single recommender."""
    args = parse_args()
    _set_seed(args.seed)

    data_path = Path(args.data_path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {data_path}. "
            "Run Student B's preprocessing first: python -m src.dataset"
        )

    with open(data_path, "rb") as f:
        data = pickle.load(f)

    if args.model == "popular":
        _run_popular(data, args)
    else:
        _run_neural(data, args)


if __name__ == "__main__":
    main()
