"""Data contracts for SHA-256 hash-chained BOP citation and ACL denial ledger."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


GENESIS_PREV_HASH = "0" * 64


class LedgerIntegrityError(ValueError):
    """Raised when ledger payload is malformed or hash chain fails validation."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class IdempotencyConflictError(ValueError):
    """Raised when a request_id is reused with a different logical request payload."""

    def __init__(self, request_id: str, existing_verdict: str, attempted_verdict: str) -> None:
        self.code = "IDEMPOTENCY_KEY_CONFLICT"
        self.request_id = request_id
        self.existing_verdict = existing_verdict
        self.attempted_verdict = attempted_verdict
        super().__init__(
            f"request_id {request_id!r} already bound to verdict {existing_verdict!r}, "
            f"cannot rebind to {attempted_verdict!r}"
        )


@dataclass(frozen=True)
class LedgerEntry:
    """Single immutable SHA-256 hash-chained audit record."""

    seq_no: int
    entry_id: str
    created_at_utc: str
    config_hash: str
    verdict_type: str  # "CHECKLIST_ISSUED" | "ACL_DENIED" | "OOD_REFUSED" | "UNGROUNDED_REFUSED"
    role_code: str
    prev_hash: str
    entry_hash: str
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq_no": self.seq_no,
            "entry_id": self.entry_id,
            "created_at_utc": self.created_at_utc,
            "config_hash": self.config_hash,
            "verdict_type": self.verdict_type,
            "role_code": self.role_code,
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
            "payload": dict(self.payload),
        }


@dataclass(frozen=True)
class IdempotentAppendResult:
    """Outcome of an idempotent ledger append: a fresh entry or a replayed prior verdict."""

    entry: LedgerEntry
    replayed: bool
    request_id: str
    stored_response: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry": self.entry.to_dict(),
            "replayed": self.replayed,
            "request_id": self.request_id,
            "stored_response": dict(self.stored_response),
        }


@dataclass(frozen=True)
class LedgerChainSummary:
    """Verified hash-chain summary bound to active config_hash."""

    valid: bool
    config_hash: str
    entry_count: int
    head_hash: str
    broken_seq: int | None
    checklist_count: int
    acl_denial_count: int
    ood_refusal_count: int
    cache_hit: bool = False
    entries: tuple[LedgerEntry, ...] = ()

    def to_dict(self, include_entries: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "valid": self.valid,
            "config_hash": self.config_hash,
            "entry_count": self.entry_count,
            "head_hash": self.head_hash,
            "broken_seq": self.broken_seq,
            "checklist_count": self.checklist_count,
            "acl_denial_count": self.acl_denial_count,
            "ood_refusal_count": self.ood_refusal_count,
            "cache_hit": self.cache_hit,
        }
        if include_entries:
            data["entries"] = [e.to_dict() for e in self.entries]
        return data
