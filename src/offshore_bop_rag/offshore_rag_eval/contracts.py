"""Data contracts for offline Recall@k, MRR, and citation faithfulness evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class RagEvalError(ValueError):
    """Raised when evaluation suite payload or parameters are invalid."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class EvalCaseInput:
    """Single offline evaluation case with expected relevant SOP IDs and refusal expectation."""

    case_id: str
    role: str
    cert_valid: bool
    as_of_utc: str
    turns: tuple[str, ...]
    relevant_clause_ids: tuple[str, ...]
    expected_refusal: bool = False


@dataclass(frozen=True)
class CaseEvalOutcome:
    """Evaluation breakdown for a single case separating empty-pool and empty-relevant buckets."""

    case_id: str
    bucket: str  # "NORMAL_EVALUATED" | "ACL_EMPTY_POOL" | "NO_RELEVANT_GROUND_TRUTH"
    permitted_pool_size: int
    relevant_count: int
    retrieved_ids: tuple[str, ...]
    recall_at_k: float | None
    reciprocal_rank: float | None
    faithfulness_score: float | None
    refused: bool
    expected_refusal: bool
    refusal_matched: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "bucket": self.bucket,
            "permitted_pool_size": self.permitted_pool_size,
            "relevant_count": self.relevant_count,
            "retrieved_ids": list(self.retrieved_ids),
            "recall_at_k": None if self.recall_at_k is None else round(self.recall_at_k, 6),
            "reciprocal_rank": None if self.reciprocal_rank is None else round(self.reciprocal_rank, 6),
            "faithfulness_score": None if self.faithfulness_score is None else round(self.faithfulness_score, 6),
            "refused": self.refused,
            "expected_refusal": self.expected_refusal,
            "refusal_matched": self.refusal_matched,
        }


@dataclass(frozen=True)
class OfflineEvalReport:
    """Aggregated offline evaluation metrics with explicit zero-denominator guard status."""

    eval_suite_id: str
    k: int
    status: str  # "OK" | "EMPTY_EVAL_SLICE" | "ACL_ONLY_SLICE" | "NO_RELEVANT_SLICE"
    total_cases: int
    normal_evaluated_count: int
    acl_empty_pool_count: int
    empty_relevant_count: int
    mean_recall_at_k: float | None
    mean_mrr: float | None
    mean_citation_faithfulness: float | None
    refusal_accuracy: float
    outcomes: tuple[CaseEvalOutcome, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "eval_suite_id": self.eval_suite_id,
            "k": self.k,
            "status": self.status,
            "total_cases": self.total_cases,
            "normal_evaluated_count": self.normal_evaluated_count,
            "acl_empty_pool_count": self.acl_empty_pool_count,
            "empty_relevant_count": self.empty_relevant_count,
            "mean_recall_at_k": None if self.mean_recall_at_k is None else round(self.mean_recall_at_k, 6),
            "mean_mrr": None if self.mean_mrr is None else round(self.mean_mrr, 6),
            "mean_citation_faithfulness": (
                None if self.mean_citation_faithfulness is None else round(self.mean_citation_faithfulness, 6)
            ),
            "refusal_accuracy": round(self.refusal_accuracy, 6),
            "outcomes": [o.to_dict() for o in self.outcomes],
        }
