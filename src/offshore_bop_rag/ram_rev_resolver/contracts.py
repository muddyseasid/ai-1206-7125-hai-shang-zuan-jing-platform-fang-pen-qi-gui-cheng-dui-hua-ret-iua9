"""Data contracts for BOP revision chain cycle detection and UTC half-open validity."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class RevisionCycleError(ValueError):
    """Raised when supersedes/depends_on edges form a directed cycle."""

    def __init__(self, cycle_path: list[str]) -> None:
        self.code = "REVISION_GRAPH_CYCLE"
        self.cycle_path = list(cycle_path)
        super().__init__(f"Revision dependency cycle detected: {' -> '.join(cycle_path)}")


class RevisionWindowError(ValueError):
    """Raised when an effective time window has invalid boundaries or timestamps."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class RevisionConflict:
    """Recorded conflict or automatic suppression reason for a SOP clause revision."""

    clause_id: str
    family_id: str
    conflict_type: str
    detail: str
    related_clause_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "clause_id": self.clause_id,
            "family_id": self.family_id,
            "conflict_type": self.conflict_type,
            "detail": self.detail,
            "related_clause_ids": list(self.related_clause_ids),
        }


@dataclass(frozen=True)
class RevisionResolutionResult:
    """Resolved active SOP clauses at a specific UTC instant with cycle/overlap diagnostics."""

    as_of_utc: str
    config_hash: str
    topological_order: tuple[str, ...]
    active_clauses: tuple[dict[str, Any], ...]
    suppressed_clauses: tuple[RevisionConflict, ...]
    overlap_conflicts: tuple[RevisionConflict, ...]
    cache_hit: bool = False
    stats: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "as_of_utc": self.as_of_utc,
            "config_hash": self.config_hash,
            "topological_order": list(self.topological_order),
            "active_clause_ids": [c["clause_id"] for c in self.active_clauses],
            "suppressed_clauses": [c.to_dict() for c in self.suppressed_clauses],
            "overlap_conflicts": [c.to_dict() for c in self.overlap_conflicts],
            "cache_hit": self.cache_hit,
            "stats": dict(self.stats),
        }
