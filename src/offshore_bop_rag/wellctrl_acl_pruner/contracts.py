"""Data contracts for pre-retrieval well-control certificate ACL pruning."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


ROLE_ALIASES: dict[str, str] = {
    "iwcf_l1_supervisor": "iwcf_l1_supervisor",
    "iwcf一级监督": "iwcf_l1_supervisor",
    "一级监督": "iwcf_l1_supervisor",
    "l2_driller": "l2_driller",
    "二级司钻": "l2_driller",
    "司钻": "l2_driller",
    "deck_trainee": "deck_trainee",
    "甲板见习": "deck_trainee",
    "rov_operator": "rov_operator",
    "水下机器人操作": "rov_operator",
    "rov操作员": "rov_operator",
}

ROLE_MIN_RANK: dict[str, int] = {
    "iwcf_l1_supervisor": 4,
    "l2_driller": 3,
    "rov_operator": 2,
    "deck_trainee": 1,
}


class AclValidationError(ValueError):
    """Raised when an operator role or credential payload is invalid."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class WellControlCredential:
    """Normalized offshore operator well-control certificate state."""

    role_code: str
    role_label: str
    rank: int
    cert_valid: bool = True
    cert_revoked: bool = False
    max_pressure_psi: int = 15000

    def to_dict(self) -> dict[str, Any]:
        return {
            "role_code": self.role_code,
            "role_label": self.role_label,
            "rank": self.rank,
            "cert_valid": self.cert_valid,
            "cert_revoked": self.cert_revoked,
            "max_pressure_psi": self.max_pressure_psi,
        }


@dataclass(frozen=True)
class AclRule:
    """Explicit priority-ordered ACL rule for pre-retrieval clause pruning."""

    rule_id: str
    priority: int
    effect: str  # "allow" or "deny"
    reason_code: str
    roles: tuple[str, ...] = ()
    scopes: tuple[str, ...] = ("*",)
    condition: str = ""

    def sort_key(self) -> tuple[int, int, str]:
        effect_weight = 1 if self.effect == "deny" else 0
        return (-self.priority, -effect_weight, self.rule_id)


@dataclass(frozen=True)
class AclDecisionRecord:
    """Audit decision explaining why a specific SOP clause passed or was blocked."""

    clause_id: str
    scope: str
    allowed: bool
    winning_rule_id: str
    reason_code: str
    matched_rule_ids: tuple[str, ...]
    conflict_detected: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "clause_id": self.clause_id,
            "scope": self.scope,
            "allowed": self.allowed,
            "winning_rule_id": self.winning_rule_id,
            "reason_code": self.reason_code,
            "matched_rule_ids": list(self.matched_rule_ids),
            "conflict_detected": self.conflict_detected,
        }


@dataclass(frozen=True)
class AclPruneResult:
    """Pre-retrieval ACL pruning output bound to active config_hash."""

    credential: WellControlCredential
    config_hash: str
    permitted_clauses: tuple[dict[str, Any], ...]
    blocked_clauses: tuple[AclDecisionRecord, ...]
    decisions: tuple[AclDecisionRecord, ...]
    cache_hit: bool = False
    empty_pool_reason: str = ""
    stats: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "credential": self.credential.to_dict(),
            "config_hash": self.config_hash,
            "permitted_clause_ids": [c["clause_id"] for c in self.permitted_clauses],
            "blocked_clauses": [b.to_dict() for b in self.blocked_clauses],
            "cache_hit": self.cache_hit,
            "empty_pool_reason": self.empty_pool_reason,
            "stats": dict(self.stats),
        }
