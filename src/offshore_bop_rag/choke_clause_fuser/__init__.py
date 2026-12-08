"""BM25 + dense vector cosine Reciprocal Rank Fusion public interface."""

from offshore_bop_rag.choke_clause_fuser.contracts import (
    BatchRetrievalResult,
    ClauseFuserError,
    FusedClauseHit,
    SingleRetrievalResult,
)
from offshore_bop_rag.choke_clause_fuser.service import ChokeClauseFuserService

__all__ = [
    "BatchRetrievalResult",
    "ChokeClauseFuserService",
    "ClauseFuserError",
    "FusedClauseHit",
    "SingleRetrievalResult",
]
