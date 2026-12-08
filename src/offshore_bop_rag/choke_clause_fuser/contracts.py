"""Data contracts for heterogeneous BM25 + vector cosine RRF retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class ClauseFuserError(ValueError):
    """Raised on malformed query batches or invalid fusion parameters."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class FusedClauseHit:
    """Single retrieved SOP clause with branch ranks, raw branch scores, and RRF score."""

    clause_id: str
    title: str
    text: str
    scope: str
    equipment: str
    bm25_score: float
    vector_cosine: float
    bm25_rank: int
    vector_rank: int
    rrf_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "clause_id": self.clause_id,
            "title": self.title,
            "text": self.text,
            "scope": self.scope,
            "equipment": self.equipment,
            "bm25_score": round(self.bm25_score, 8),
            "vector_cosine": round(self.vector_cosine, 8),
            "bm25_rank": self.bm25_rank,
            "vector_rank": self.vector_rank,
            "rrf_score": round(self.rrf_score, 10),
        }


@dataclass(frozen=True)
class SingleRetrievalResult:
    """Retrieval result for one query against the permitted active clause pool."""

    query_text: str
    pool_size: int
    hits: tuple[FusedClauseHit, ...]
    all_logits: tuple[float, ...] = ()
    status: str = "OK"

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_text": self.query_text,
            "pool_size": self.pool_size,
            "status": self.status,
            "hits": [h.to_dict() for h in self.hits],
        }


@dataclass(frozen=True)
class BatchRetrievalResult:
    """Batch-invariant retrieval results across mixed-length padded queries."""

    results: tuple[SingleRetrievalResult, ...]
    batch_size: int
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_size": self.batch_size,
            "results": [r.to_dict() for r in self.results],
            "stats": dict(self.stats),
        }
