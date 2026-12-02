# Owner: Student B
"""FastAPI backend serving movie search and live/mock SASRec, GRU4Rec, and Most-Popular recommendations."""

from contextlib import asynccontextmanager
import json
import pickle
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
import torch

from api.schemas import (
    AttentionInfo,
    MovieItem,
    RecommendationItem,
    RecommendRequest,
    RecommendResponse,
)
from src.config import (
    GRU4REC_CHECKPOINT_PATH,
    ITEM2TITLE_PATH,
    MAX_LEN,
    PAD_ID,
    PROCESSED_DATA_PATH,
    SASREC_CHECKPOINT_PATH,
)
from src.gru4rec import GRU4Rec
from src.popularity import PopularityModel
from src.sasrec import SASRec

# Built-in fallback movies so the API and UI work immediately before preprocessing MovieLens-1M
_FALLBACK_MOVIES: list[dict[str, Any]] = [
    {"item_id": 1, "title": "Toy Story (1995)", "genres": ["Animation", "Children's", "Comedy"], "year": 1995},
    {"item_id": 2, "title": "Jumanji (1995)", "genres": ["Adventure", "Children's", "Fantasy"], "year": 1995},
    {"item_id": 3, "title": "Heat (1995)", "genres": ["Action", "Crime", "Thriller"], "year": 1995},
    {"item_id": 4, "title": "GoldenEye (1995)", "genres": ["Action", "Adventure", "Thriller"], "year": 1995},
    {"item_id": 5, "title": "Twelve Monkeys (1995)", "genres": ["Drama", "Sci-Fi"], "year": 1995},
    {"item_id": 6, "title": "Se7en (1995)", "genres": ["Crime", "Thriller"], "year": 1995},
    {"item_id": 7, "title": "Usual Suspects, The (1995)", "genres": ["Crime", "Thriller"], "year": 1995},
    {"item_id": 8, "title": "Braveheart (1995)", "genres": ["Action", "Drama", "War"], "year": 1995},
    {"item_id": 9, "title": "Star Wars: Episode IV - A New Hope (1977)", "genres": ["Action", "Adventure", "Sci-Fi"], "year": 1977},
    {"item_id": 10, "title": "Pulp Fiction (1994)", "genres": ["Crime", "Drama"], "year": 1994},
    {"item_id": 11, "title": "Shawshank Redemption, The (1994)", "genres": ["Drama"], "year": 1994},
    {"item_id": 12, "title": "Forrest Gump (1994)", "genres": ["Comedy", "Romance", "War"], "year": 1994},
    {"item_id": 13, "title": "Jurassic Park (1993)", "genres": ["Action", "Adventure", "Sci-Fi"], "year": 1993},
    {"item_id": 14, "title": "Schindler's List (1993)", "genres": ["Drama", "War"], "year": 1993},
    {"item_id": 15, "title": "Silence of the Lambs, The (1991)", "genres": ["Drama", "Thriller"], "year": 1991},
    {"item_id": 16, "title": "Fargo (1996)", "genres": ["Crime", "Drama", "Thriller"], "year": 1996},
    {"item_id": 17, "title": "Godfather, The (1972)", "genres": ["Action", "Crime", "Drama"], "year": 1972},
    {"item_id": 18, "title": "Matrix, The (1999)", "genres": ["Action", "Sci-Fi", "Thriller"], "year": 1999},
    {"item_id": 19, "title": "Fight Club (1999)", "genres": ["Drama"], "year": 1999},
    {"item_id": 20, "title": "American Beauty (1999)", "genres": ["Comedy", "Drama"], "year": 1999},
    {"item_id": 21, "title": "Saving Private Ryan (1998)", "genres": ["Action", "Drama", "War"], "year": 1998},
    {"item_id": 22, "title": "Sixth Sense, The (1999)", "genres": ["Thriller"], "year": 1999},
    {"item_id": 23, "title": "Terminator 2: Judgment Day (1991)", "genres": ["Action", "Sci-Fi", "Thriller"], "year": 1991},
    {"item_id": 24, "title": "Raiders of the Lost Ark (1981)", "genres": ["Action", "Adventure"], "year": 1981},
]

# Simple in-memory server state populated on startup
_STATE: dict[str, Any] = {
    "device": torch.device("cpu"),
    "catalog": {},          # int item_id -> dict(item_id, title, genres, year)
    "catalog_list": [],     # sorted list of catalog dicts
    "catalog_is_mock": True,
    "num_items": 0,
    "sasrec": None,
    "sasrec_max_len": MAX_LEN,
    "gru4rec": None,
    "gru4rec_max_len": MAX_LEN,
    "popular": None,
}


def _load_resources() -> None:
    """Load MovieLens-1M catalog, Popularity counts, and PyTorch checkpoints if available."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _STATE["device"] = device

    # 1. Load item catalog from data/item2title.json (fallback to sample movies if missing)
    if ITEM2TITLE_PATH.exists():
        with open(ITEM2TITLE_PATH, "r", encoding="utf-8") as f:
            raw_json = json.load(f)
        catalog = {
            int(k): {
                "item_id": int(v.get("item_id", int(k))),
                "title": str(v["title"]),
                "genres": list(v.get("genres", [])),
                "year": v.get("year"),
            }
            for k, v in raw_json.items()
        }
        _STATE["catalog"] = catalog
        _STATE["catalog_list"] = [catalog[k] for k in sorted(catalog.keys())]
        _STATE["catalog_is_mock"] = False
        _STATE["num_items"] = max(catalog.keys()) if catalog else 0
    else:
        catalog = {m["item_id"]: dict(m) for m in _FALLBACK_MOVIES}
        _STATE["catalog"] = catalog
        _STATE["catalog_list"] = list(_FALLBACK_MOVIES)
        _STATE["catalog_is_mock"] = True
        _STATE["num_items"] = len(_FALLBACK_MOVIES)

    # 2. Load train split for Most-Popular baseline if ml1m_processed.pkl exists
    _STATE["popular"] = None
    if PROCESSED_DATA_PATH.exists():
        with open(PROCESSED_DATA_PATH, "rb") as f:
            data = pickle.load(f)
        _STATE["num_items"] = int(data["num_items"])
        _STATE["popular"] = PopularityModel().fit(data["train"], num_items=_STATE["num_items"])

    # 3. Load SASRec checkpoint if present
    _STATE["sasrec"] = None
    if SASREC_CHECKPOINT_PATH.exists():
        ckpt = torch.load(SASREC_CHECKPOINT_PATH, map_location=device, weights_only=True)
        cfg = ckpt["config"]
        max_len = int(cfg.get("max_len", MAX_LEN))
        model = SASRec(
            num_items=int(ckpt["num_items"]),
            max_len=max_len,
            embed_dim=int(cfg["embed_dim"]),
            num_blocks=int(cfg["num_blocks"]),
            num_heads=int(cfg["num_heads"]),
            dropout=float(cfg["dropout"]),
            pad_id=int(cfg.get("pad_id", PAD_ID)),
        ).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        _STATE["sasrec"] = model
        _STATE["sasrec_max_len"] = max_len

    # 4. Load GRU4Rec checkpoint if present
    _STATE["gru4rec"] = None
    if GRU4REC_CHECKPOINT_PATH.exists():
        ckpt = torch.load(GRU4REC_CHECKPOINT_PATH, map_location=device, weights_only=True)
        cfg = ckpt["config"]
        max_len = int(cfg.get("max_len", MAX_LEN))
        model = GRU4Rec(
            num_items=int(ckpt["num_items"]),
            embed_dim=int(cfg["embed_dim"]),
            hidden_dim=int(cfg["hidden_dim"]),
            num_layers=int(cfg["num_layers"]),
            dropout=float(cfg["dropout"]),
            pad_id=int(cfg.get("pad_id", PAD_ID)),
        ).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        _STATE["gru4rec"] = model
        _STATE["gru4rec_max_len"] = max_len


def _make_item(item_id: int, score: float, mock_label: bool = False) -> RecommendationItem:
    """Convert an item ID and raw score into a RecommendationItem."""
    meta = _STATE["catalog"].get(
        item_id,
        {"item_id": item_id, "title": f"Movie #{item_id}", "genres": []},
    )
    title = f"[Mock] {meta['title']}" if mock_label else meta["title"]
    return RecommendationItem(
        item_id=int(item_id),
        title=title,
        genres=list(meta.get("genres", [])),
        score=round(float(score), 4),
    )


def _rank_logits(logits_1d: torch.Tensor, history_ids: list[int], top_k: int) -> list[RecommendationItem]:
    """Mask PAD_ID and seen history items from a 1D logits tensor and return Top-K items."""
    scores = logits_1d.detach().float().cpu().clone()
    scores[PAD_ID] = float("-inf")
    for item_id in history_ids:
        if 0 <= item_id < scores.numel():
            scores[item_id] = float("-inf")

    k = min(top_k, scores.numel() - 1)
    vals, idxs = torch.topk(scores, k=k)
    items: list[RecommendationItem] = []
    for item_id, score in zip(idxs.tolist(), vals.tolist()):
        if score == float("-inf"):
            continue
        items.append(_make_item(item_id, score, mock_label=False))
    return items


def _mock_recommendations(
    history_ids: list[int],
    top_k: int,
    model_name: str,
) -> list[RecommendationItem]:
    """Generate deterministic, clearly labeled mock recommendations when checkpoints are absent."""
    seen = set(history_ids)
    # Prefer candidates sharing genres with the user's most recent movie so the mock feels realistic
    recent_genres: set[str] = set()
    for hid in history_ids[-3:]:
        meta = _STATE["catalog"].get(hid)
        if meta:
            recent_genres.update(meta.get("genres", []))

    offset = {"sasrec": 0.45, "gru4rec": 0.25, "popular": 0.0}[model_name]
    scored: list[tuple[float, int]] = []
    for rank_idx, movie in enumerate(_STATE["catalog_list"]):
        item_id = movie["item_id"]
        if item_id in seen or item_id == PAD_ID:
            continue
        overlap = len(recent_genres.intersection(movie.get("genres", [])))
        if model_name == "popular":
            # Simulate raw frequency counts for Most-Popular mock
            raw_score = max(100.0, 2800.0 - rank_idx * 47.0)
        else:
            # Simulate raw model logits for SASRec / GRU4Rec mock
            raw_score = 3.2 + offset + 0.65 * overlap - (rank_idx % 17) * 0.08
        scored.append((raw_score, item_id))

    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return [_make_item(item_id, score, mock_label=True) for score, item_id in scored[:top_k]]


def _build_input_tensor(history_ids: list[int], max_len: int, num_items: int) -> tuple[torch.Tensor, int]:
    """Filter valid item IDs, truncate to last `max_len`, and right-pad with PAD_ID=0."""
    valid = [int(i) for i in history_ids if 1 <= int(i) <= num_items]
    if not valid:
        raise HTTPException(
            status_code=400,
            detail=f"history_ids must contain at least one valid item ID in 1..{num_items}.",
        )
    recent = valid[-max_len:]
    tensor = torch.full((1, max_len), PAD_ID, dtype=torch.long, device=_STATE["device"])
    tensor[0, : len(recent)] = torch.tensor(recent, dtype=torch.long, device=_STATE["device"])
    return tensor, len(recent)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load catalog and trained checkpoints once at FastAPI startup."""
    _load_resources()
    yield


app = FastAPI(
    title="Sequential Recommendation API (SASRec vs GRU4Rec vs Most-Popular)",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Report catalog and checkpoint loading status for the UI and local verification."""
    return {
        "status": "ok",
        "catalog_size": len(_STATE["catalog"]),
        "catalog_is_mock": _STATE["catalog_is_mock"],
        "models_loaded": {
            "sasrec": _STATE["sasrec"] is not None,
            "gru4rec": _STATE["gru4rec"] is not None,
            "popular": _STATE["popular"] is not None,
        },
    }


@app.get("/api/movies", response_model=list[MovieItem])
def search_movies(
    q: str = Query(default="", description="Case-insensitive title search query."),
    limit: int = Query(default=20, ge=1, le=100),
) -> list[MovieItem]:
    """Search MovieLens-1M titles from data/item2title.json (or mock fallback catalog)."""
    query = q.strip().lower()
    movies = _STATE["catalog_list"]

    if not query:
        return [MovieItem(**m) for m in movies[:limit]]

    prefix_matches: list[dict] = []
    substring_matches: list[dict] = []
    for movie in movies:
        title_lower = movie["title"].lower()
        if title_lower.startswith(query):
            prefix_matches.append(movie)
        elif query in title_lower:
            substring_matches.append(movie)

    combined = (prefix_matches + substring_matches)[:limit]
    return [MovieItem(**m) for m in combined]


@app.post("/api/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest) -> RecommendResponse:
    """Return Top-K recommendations from SASRec, GRU4Rec, and Most-Popular with latency."""
    start = time.perf_counter()
    history_ids = [int(i) for i in req.history_ids]
    top_k = int(req.top_k)

    # 1. SASRec inference (or clearly labeled mock fallback)
    attention_info: AttentionInfo | None = None
    sasrec: SASRec | None = _STATE["sasrec"]
    if sasrec is not None:
        inp, valid_len = _build_input_tensor(history_ids, _STATE["sasrec_max_len"], sasrec.num_items)
        last_layer = sasrec.num_blocks - 1
        with torch.no_grad():
            logits, last_attn = sasrec.predict_next(
                inp,
                return_attention=True,
                attn_layer=last_layer,
                attn_head=0,
            )  # logits: (1, N+1), last_attn: (1, L)
        sasrec_recs = _rank_logits(logits[0], history_ids, top_k=top_k)
        weights = [round(float(w), 4) for w in last_attn[0, :valid_len].cpu().tolist()]
        attention_info = AttentionInfo(layer=last_layer, head=0, weights=weights)
    else:
        sasrec_recs = _mock_recommendations(history_ids, top_k=top_k, model_name="sasrec")
        # Provide illustrative recency-weighted mock attention summing to 1.0
        n_hist = len(history_ids)
        raw_w = [float(i + 1) for i in range(n_hist)]
        total_w = sum(raw_w)
        attention_info = AttentionInfo(
            layer=1,
            head=0,
            weights=[round(w / total_w, 4) for w in raw_w],
        )

    # 2. GRU4Rec inference (or mock fallback)
    gru4rec: GRU4Rec | None = _STATE["gru4rec"]
    if gru4rec is not None:
        inp, _ = _build_input_tensor(history_ids, _STATE["gru4rec_max_len"], gru4rec.num_items)
        with torch.no_grad():
            logits = gru4rec.predict_next(inp)  # (1, N+1)
        gru4rec_recs = _rank_logits(logits[0], history_ids, top_k=top_k)
    else:
        gru4rec_recs = _mock_recommendations(history_ids, top_k=top_k, model_name="gru4rec")

    # 3. Most-Popular inference (or mock fallback)
    popular: PopularityModel | None = _STATE["popular"]
    if popular is not None:
        pairs = popular.recommend(history_ids, top_k=top_k)
        popular_recs = [_make_item(item_id, score, mock_label=False) for item_id, score in pairs]
    else:
        popular_recs = _mock_recommendations(history_ids, top_k=top_k, model_name="popular")

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return RecommendResponse(
        history_ids=history_ids,
        latency_ms=latency_ms,
        sasrec_recommendations=sasrec_recs,
        gru4rec_recommendations=gru4rec_recs,
        popular_recommendations=popular_recs,
        attention=attention_info,
    )
