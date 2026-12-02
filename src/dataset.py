# Owner: Student B
"""MovieLens-1M data loader, chronological Leave-One-Out splitter, and preprocessor."""

import json
import pickle
import re
from pathlib import Path

import pandas as pd

from src.config import (
    ITEM2TITLE_PATH,
    MIN_USER_INTERACTIONS,
    MOVIES_FILE,
    PAD_ID,
    PROCESSED_DATA_PATH,
    RATINGS_FILE,
)

GROUPLENS_URL = "https://grouplens.org/datasets/movielens/1m/"
_YEAR_PATTERN = re.compile(r"\((\d{4})\)\s*$")


def _parse_year(title: str) -> int | None:
    """Extract 4-digit release year from a MovieLens title like 'Toy Story (1995)'."""
    match = _YEAR_PATTERN.search(title.strip())
    return int(match.group(1)) if match else None


def _load_movies(movies_path: Path) -> dict[int, dict]:
    """Parse movies.dat ('MovieID::Title::Genres') with latin-1 encoding."""
    raw_meta: dict[int, dict] = {}
    with open(movies_path, "r", encoding="latin-1") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("::")
            if len(parts) < 3:
                continue
            raw_movie_id = int(parts[0])
            title = parts[1].strip()
            genres = [g.strip() for g in parts[2].split("|") if g.strip()]
            raw_meta[raw_movie_id] = {
                "title": title,
                "genres": genres,
                "year": _parse_year(title),
            }
    return raw_meta


def _load_ratings(ratings_path: Path) -> pd.DataFrame:
    """Parse ratings.dat ('UserID::MovieID::Rating::Timestamp') preserving row order."""
    records: list[tuple[int, int, int, int]] = []
    with open(ratings_path, "r", encoding="latin-1") as f:
        for row_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            parts = line.split("::")
            if len(parts) < 4:
                continue
            raw_user_id = int(parts[0])
            raw_movie_id = int(parts[1])
            timestamp = int(parts[3])
            records.append((raw_user_id, raw_movie_id, timestamp, row_idx))

    df = pd.DataFrame(records, columns=["user_id", "movie_id", "timestamp", "row_idx"])
    df["timestamp"] = df["timestamp"].astype("int64")
    return df


def leave_one_out_split(
    user_sequences: dict[int, list[int]],
    min_interactions: int = MIN_USER_INTERACTIONS,
) -> tuple[dict[int, list[int]], dict[int, int], dict[int, int]]:
    """Chronological Leave-One-Out split per user sequence (s_1, ..., s_n).

    Keeps only users with at least `min_interactions` interactions:
      - train[u]: s_1 .. s_{n-2}
      - val[u]:   s_{n-1}  (evaluated using history s_1 .. s_{n-2})
      - test[u]:  s_n      (evaluated using history s_1 .. s_{n-1})
    """
    train: dict[int, list[int]] = {}
    val: dict[int, int] = {}
    test: dict[int, int] = {}

    for user_id, seq in user_sequences.items():
        if len(seq) < min_interactions:
            continue
        train[user_id] = list(seq[:-2])
        val[user_id] = int(seq[-2])
        test[user_id] = int(seq[-1])

    return train, val, test


def build_dataset(
    ratings_path: Path = RATINGS_FILE,
    movies_path: Path = MOVIES_FILE,
    processed_path: Path = PROCESSED_DATA_PATH,
    item2title_path: Path = ITEM2TITLE_PATH,
    min_interactions: int = MIN_USER_INTERACTIONS,
) -> dict:
    """Process raw MovieLens-1M files and save ml1m_processed.pkl & item2title.json."""
    ratings_path = Path(ratings_path)
    movies_path = Path(movies_path)
    processed_path = Path(processed_path)
    item2title_path = Path(item2title_path)

    if not ratings_path.exists() or not movies_path.exists():
        missing = [str(p) for p in (ratings_path, movies_path) if not p.exists()]
        message = (
            f"Missing MovieLens-1M raw file(s): {', '.join(missing)}\n"
            f"Please download MovieLens-1M from {GROUPLENS_URL}\n"
            f"and extract ratings.dat and movies.dat into: {ratings_path.parent}"
        )
        print(message)
        raise FileNotFoundError(message)

    print(f"Loading ratings from {ratings_path} ...")
    ratings_df = _load_ratings(ratings_path)
    print(f"Loading movie metadata from {movies_path} ...")
    raw_movie_meta = _load_movies(movies_path)

    # Keep only users with >= min_interactions ratings
    user_counts = ratings_df["user_id"].value_counts()
    valid_users = set(user_counts[user_counts >= min_interactions].index.tolist())
    ratings_df = ratings_df[ratings_df["user_id"].isin(valid_users)].copy()

    # Deterministic chronological sort: (user_id, timestamp int64, original row_idx)
    ratings_df = ratings_df.sort_values(
        by=["user_id", "timestamp", "row_idx"],
        ascending=[True, True, True],
        kind="mergesort",
    )

    # Remap rated movie IDs contiguously to 1..N (0 is strictly reserved for PAD_ID)
    unique_raw_movies = sorted(ratings_df["movie_id"].unique().tolist())
    raw2id = {int(raw_id): idx for idx, raw_id in enumerate(unique_raw_movies, start=1)}
    id2raw = {idx: int(raw_id) for raw_id, idx in raw2id.items()}
    assert PAD_ID not in id2raw, "PAD_ID (0) must never be assigned to a real movie."

    ratings_df["item_id"] = ratings_df["movie_id"].map(raw2id).astype("int64")

    # Remap users contiguously 0 .. num_users - 1 and build ordered item lists
    raw_sequences: dict[int, list[int]] = {}
    for new_uid, (_, group) in enumerate(ratings_df.groupby("user_id", sort=True)):
        raw_sequences[new_uid] = group["item_id"].tolist()

    # Chronological Leave-One-Out split
    train, val, test = leave_one_out_split(raw_sequences, min_interactions=min_interactions)

    # Build item metadata table for all mapped items 1..N
    item2meta: dict[int, dict] = {}
    for item_id, raw_id in id2raw.items():
        meta = raw_movie_meta.get(
            raw_id,
            {"title": f"Movie {raw_id}", "genres": [], "year": None},
        )
        item2meta[item_id] = {
            "title": meta["title"],
            "genres": list(meta["genres"]),
            "year": meta["year"],
        }

    processed = {
        "train": train,
        "val": val,
        "test": test,
        "num_users": len(train),
        "num_items": len(raw2id),
        "item2meta": item2meta,
        "raw2id": raw2id,
        "id2raw": id2raw,
    }

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    with open(processed_path, "wb") as f:
        pickle.dump(processed, f)

    # Save JSON lookup table for FastAPI & React demo UI
    item2title = {
        str(item_id): {
            "item_id": item_id,
            "title": meta["title"],
            "genres": meta["genres"],
            "year": meta["year"],
        }
        for item_id, meta in item2meta.items()
    }
    item2title_path.parent.mkdir(parents=True, exist_ok=True)
    with open(item2title_path, "w", encoding="utf-8") as f:
        json.dump(item2title, f, ensure_ascii=False, indent=2)

    print(
        f"Saved processed dataset to {processed_path} "
        f"(users={processed['num_users']}, items={processed['num_items']})."
    )
    print(f"Saved item title lookup to {item2title_path}.")
    return processed


if __name__ == "__main__":
    build_dataset()
