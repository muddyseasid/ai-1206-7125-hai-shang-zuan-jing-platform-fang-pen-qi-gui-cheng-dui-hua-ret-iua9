"""Offline RAG evaluation harness public interface."""

from offshore_bop_rag.offshore_rag_eval.contracts import (
    CaseEvalOutcome,
    EvalCaseInput,
    OfflineEvalReport,
    RagEvalError,
)
from offshore_bop_rag.offshore_rag_eval.service import OffshoreRagEvalService

__all__ = [
    "CaseEvalOutcome",
    "EvalCaseInput",
    "OfflineEvalReport",
    "OffshoreRagEvalService",
    "RagEvalError",
]
