# Owner: Student B
"""Pydantic request and response schemas for the MovieLens-1M FastAPI backend."""

from pydantic import BaseModel, Field


class MovieItem(BaseModel):
    """Single movie entry returned by GET /api/movies."""

    item_id: int
    title: str
    genres: list[str]
    year: int | None = None


class RecommendRequest(BaseModel):
    """Input watch history and cutoff K for POST /api/recommend."""

    history_ids: list[int] = Field(..., min_length=1, description="Ordered list of watched item IDs (1..N).")
    top_k: int = Field(default=10, ge=1, le=50, description="Number of recommendations per model.")


class RecommendationItem(BaseModel):
    """Single recommended movie with raw model score."""

    item_id: int
    title: str
    genres: list[str]
    score: float


class AttentionInfo(BaseModel):
    """SASRec self-attention weights from the last valid position over watch history."""

    layer: int
    head: int
    weights: list[float]


class RecommendResponse(BaseModel):
    """Side-by-side Top-K recommendations from SASRec, GRU4Rec, and Most-Popular."""

    history_ids: list[int]
    latency_ms: float
    sasrec_recommendations: list[RecommendationItem]
    gru4rec_recommendations: list[RecommendationItem]
    popular_recommendations: list[RecommendationItem]
    attention: AttentionInfo | None = None
