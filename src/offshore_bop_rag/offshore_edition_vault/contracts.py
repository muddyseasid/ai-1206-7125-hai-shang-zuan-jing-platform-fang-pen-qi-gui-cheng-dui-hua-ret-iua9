"""Data contracts for optimistic-locked SOP edition vault and config_hash broadcast."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


class InvalidationObserver(Protocol):
    """Observer notified when the edition vault rotates config_hash."""

    def invalidate_for_config(self, new_config_hash: str) -> None:
        ...


class StaleEditionError(ValueError):
    """Raised when a publish or revoke request carries an outdated expected_version."""

    def __init__(self, expected_version: int, actual_version: int) -> None:
        self.code = "STALE_VERSION_CONFLICT"
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"Stale edition version {expected_version}; current vault version is {actual_version}"
        )


class VaultValidationError(ValueError):
    """Raised when edition publish/revoke arguments are missing or invalid."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class EditionRecord:
    """Persisted SOP edition snapshot inside SQLite WAL."""

    edition_id: str
    version_num: int
    status: str
    effective_start_utc: str
    effective_end_utc: str | None
    clauses: tuple[dict[str, Any], ...]
    config_hash: str
    updated_at_utc: str
    revoke_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "edition_id": self.edition_id,
            "version_num": self.version_num,
            "status": self.status,
            "effective_start_utc": self.effective_start_utc,
            "effective_end_utc": self.effective_end_utc,
            "clause_count": len(self.clauses),
            "config_hash": self.config_hash,
            "updated_at_utc": self.updated_at_utc,
            "revoke_reason": self.revoke_reason,
        }


@dataclass(frozen=True)
class EditionVaultState:
    """Current monotonic version, config_hash, and edition inventory."""

    current_version: int
    config_hash: str
    active_edition_id: str
    updated_at_utc: str
    editions: tuple[EditionRecord, ...]
    broadcast_targets: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "current_version": self.current_version,
            "config_hash": self.config_hash,
            "active_edition_id": self.active_edition_id,
            "updated_at_utc": self.updated_at_utc,
            "editions": [e.to_dict() for e in self.editions],
            "broadcast_targets": list(self.broadcast_targets),
        }
