"""SQLite WAL edition vault with BEGIN IMMEDIATE optimistic locking and cache invalidation."""

from __future__ import annotations

import json
from typing import Any, Sequence

from offshore_bop_rag.offshore_edition_vault.contracts import (
    EditionRecord,
    EditionVaultState,
    InvalidationObserver,
    StaleEditionError,
    VaultValidationError,
)
from offshore_bop_rag.offshore_wal_db import (
    OffshoreWalDatabase,
    parse_utc_timestamp,
    sha256_hex,
    utc_now_iso,
)


class OffshoreEditionVaultService:
    """Manages SOP edition publication/revocation and broadcasts config_hash invalidation."""

    def __init__(
        self,
        db: OffshoreWalDatabase,
        policy: dict[str, Any],
        seed_bundle: dict[str, Any],
    ) -> None:
        self._db = db
        self._policy_hash = sha256_hex(policy)
        self._observers: list[tuple[str, InvalidationObserver]] = []
        self._ensure_seeded(seed_bundle)

    def register_observer(self, name: str, observer: InvalidationObserver) -> None:
        """Register a downstream cache component to be invalidated on config_hash change."""
        for existing_name, existing_obs in self._observers:
            if existing_name == name and existing_obs is observer:
                return
        self._observers.append((name, observer))

    def _compute_config_hash(self, version_num: int, edition_rows: Sequence[dict[str, Any]]) -> str:
        digest_input = {
            "policy_hash": self._policy_hash,
            "version_num": version_num,
            "editions": [
                {
                    "edition_id": r["edition_id"],
                    "version_num": r["version_num"],
                    "status": r["status"],
                    "effective_start_utc": r["effective_start_utc"],
                    "effective_end_utc": r["effective_end_utc"],
                    "payload_hash": sha256_hex(r["payload_json"]),
                }
                for r in sorted(edition_rows, key=lambda x: str(x["edition_id"]))
            ],
        }
        return sha256_hex(digest_input)

    def _ensure_seeded(self, seed_bundle: dict[str, Any]) -> None:
        with self._db.immediate_tx() as conn:
            row = conn.execute("SELECT current_version FROM edition_meta WHERE id = 1").fetchone()
            if row is not None:
                return
            seed_id = str(seed_bundle.get("seed_edition_id", "BOP-SOP-SEED-R1"))
            clauses = list(seed_bundle.get("clauses", []))
            now_utc = utc_now_iso()
            payload_json = json.dumps({"clauses": clauses}, ensure_ascii=False)
            initial_edition = {
                "edition_id": seed_id,
                "version_num": 1,
                "status": "active",
                "effective_start_utc": "2024-01-01T00:00:00Z",
                "effective_end_utc": None,
                "payload_json": payload_json,
            }
            config_hash = self._compute_config_hash(1, [initial_edition])
            conn.execute(
                """
                INSERT INTO sop_editions (
                    edition_id, version_num, status, effective_start_utc, effective_end_utc,
                    payload_json, config_hash, updated_at_utc, revoke_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    seed_id,
                    1,
                    "active",
                    "2024-01-01T00:00:00Z",
                    None,
                    payload_json,
                    config_hash,
                    now_utc,
                    "",
                ),
            )
            conn.execute(
                """
                INSERT INTO edition_meta (
                    id, current_version, config_hash, active_edition_id, updated_at_utc
                ) VALUES (1, ?, ?, ?, ?)
                """,
                (1, config_hash, seed_id, now_utc),
            )

    def _broadcast_invalidation(self, new_config_hash: str) -> list[str]:
        notified: list[str] = []
        for name, observer in self._observers:
            observer.invalidate_for_config(new_config_hash)
            notified.append(name)
        return notified

    def get_state(self) -> EditionVaultState:
        """Read current vault metadata and persisted edition list."""
        conn = self._db.connect()
        try:
            meta = conn.execute("SELECT * FROM edition_meta WHERE id = 1").fetchone()
            rows = conn.execute("SELECT * FROM sop_editions ORDER BY version_num ASC, edition_id ASC").fetchall()
        finally:
            conn.close()

        if meta is None:
            raise VaultValidationError("VAULT_UNINITIALIZED", "Edition vault metadata missing")

        editions: list[EditionRecord] = []
        for row in rows:
            payload = json.loads(row["payload_json"])
            editions.append(
                EditionRecord(
                    edition_id=str(row["edition_id"]),
                    version_num=int(row["version_num"]),
                    status=str(row["status"]),
                    effective_start_utc=str(row["effective_start_utc"]),
                    effective_end_utc=row["effective_end_utc"],
                    clauses=tuple(payload.get("clauses", [])),
                    config_hash=str(row["config_hash"]),
                    updated_at_utc=str(row["updated_at_utc"]),
                    revoke_reason=str(row["revoke_reason"] or ""),
                )
            )
        return EditionVaultState(
            current_version=int(meta["current_version"]),
            config_hash=str(meta["config_hash"]),
            active_edition_id=str(meta["active_edition_id"]),
            updated_at_utc=str(meta["updated_at_utc"]),
            editions=tuple(editions),
            broadcast_targets=tuple(name for name, _ in self._observers),
        )

    def get_all_clauses(self) -> list[dict[str, Any]]:
        """Collect SOP clauses across editions, marking clauses under revoked editions as revoked."""
        state = self.get_state()
        merged: list[dict[str, Any]] = []
        for edition in state.editions:
            ed_revoked = edition.status != "active"
            for clause in edition.clauses:
                item = dict(clause)
                item["edition_id"] = edition.edition_id
                if ed_revoked:
                    item["status"] = "revoked"
                merged.append(item)
        return merged

    def publish_edition(
        self,
        edition_id: str,
        clauses: Sequence[dict[str, Any]],
        expected_version: int,
        effective_start_utc: str = "2026-01-01T00:00:00Z",
        effective_end_utc: str | None = None,
    ) -> EditionVaultState:
        """Atomically publish a new SOP edition under BEGIN IMMEDIATE optimistic lock."""
        if not edition_id or not isinstance(edition_id, str):
            raise VaultValidationError("INVALID_EDITION_ID", "edition_id must be a non-empty string")
        if not clauses:
            raise VaultValidationError("EMPTY_CLAUSES", "Published edition must include at least one clause")
        start_dt = parse_utc_timestamp(effective_start_utc)
        if effective_end_utc is not None:
            end_dt = parse_utc_timestamp(effective_end_utc)
            if end_dt <= start_dt:
                raise VaultValidationError("INVALID_WINDOW", "effective_end_utc must be after effective_start_utc")

        now_utc = utc_now_iso()
        payload_json = json.dumps({"clauses": [dict(c) for c in clauses]}, ensure_ascii=False)

        with self._db.immediate_tx() as conn:
            meta = conn.execute("SELECT current_version FROM edition_meta WHERE id = 1").fetchone()
            if meta is None:
                raise VaultValidationError("VAULT_UNINITIALIZED", "Edition vault metadata missing")
            actual_version = int(meta["current_version"])
            if int(expected_version) != actual_version:
                raise StaleEditionError(int(expected_version), actual_version)

            next_version = actual_version + 1
            existing_rows = [
                dict(r)
                for r in conn.execute("SELECT * FROM sop_editions WHERE edition_id != ?", (edition_id,)).fetchall()
            ]
            candidate_row = {
                "edition_id": edition_id,
                "version_num": next_version,
                "status": "active",
                "effective_start_utc": effective_start_utc,
                "effective_end_utc": effective_end_utc,
                "payload_json": payload_json,
            }
            new_config_hash = self._compute_config_hash(next_version, existing_rows + [candidate_row])

            conn.execute(
                """
                INSERT INTO sop_editions (
                    edition_id, version_num, status, effective_start_utc, effective_end_utc,
                    payload_json, config_hash, updated_at_utc, revoke_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(edition_id) DO UPDATE SET
                    version_num = excluded.version_num,
                    status = excluded.status,
                    effective_start_utc = excluded.effective_start_utc,
                    effective_end_utc = excluded.effective_end_utc,
                    payload_json = excluded.payload_json,
                    config_hash = excluded.config_hash,
                    updated_at_utc = excluded.updated_at_utc,
                    revoke_reason = ''
                """,
                (
                    edition_id,
                    next_version,
                    "active",
                    effective_start_utc,
                    effective_end_utc,
                    payload_json,
                    new_config_hash,
                    now_utc,
                    "",
                ),
            )
            conn.execute(
                """
                UPDATE edition_meta
                SET current_version = ?, config_hash = ?, active_edition_id = ?, updated_at_utc = ?
                WHERE id = 1
                """,
                (next_version, new_config_hash, edition_id, now_utc),
            )

        self._broadcast_invalidation(new_config_hash)
        return self.get_state()

    def revoke_edition(
        self,
        edition_id: str,
        expected_version: int,
        reason: str = "SUPERSEDED_OR_WITHDRAWN",
    ) -> EditionVaultState:
        """Atomically revoke an existing edition under optimistic lock and invalidate downstream caches."""
        if not edition_id or not isinstance(edition_id, str):
            raise VaultValidationError("INVALID_EDITION_ID", "edition_id must be a non-empty string")
        now_utc = utc_now_iso()

        with self._db.immediate_tx() as conn:
            meta = conn.execute(
                "SELECT current_version, active_edition_id FROM edition_meta WHERE id = 1"
            ).fetchone()
            if meta is None:
                raise VaultValidationError("VAULT_UNINITIALIZED", "Edition vault metadata missing")
            actual_version = int(meta["current_version"])
            if int(expected_version) != actual_version:
                raise StaleEditionError(int(expected_version), actual_version)

            target = conn.execute(
                "SELECT * FROM sop_editions WHERE edition_id = ?", (edition_id,)
            ).fetchone()
            if target is None:
                raise VaultValidationError("EDITION_NOT_FOUND", f"Edition {edition_id!r} does not exist")

            next_version = actual_version + 1
            all_rows = [dict(r) for r in conn.execute("SELECT * FROM sop_editions").fetchall()]
            updated_rows = []
            for row in all_rows:
                if row["edition_id"] == edition_id:
                    row["version_num"] = next_version
                    row["status"] = "revoked"
                updated_rows.append(row)
            new_config_hash = self._compute_config_hash(next_version, updated_rows)

            conn.execute(
                """
                UPDATE sop_editions
                SET version_num = ?, status = 'revoked', config_hash = ?, updated_at_utc = ?, revoke_reason = ?
                WHERE edition_id = ?
                """,
                (next_version, new_config_hash, now_utc, reason, edition_id),
            )
            active_ed = str(meta["active_edition_id"])
            if active_ed == edition_id:
                fallback = conn.execute(
                    "SELECT edition_id FROM sop_editions WHERE status = 'active' ORDER BY version_num DESC LIMIT 1"
                ).fetchone()
                active_ed = str(fallback["edition_id"]) if fallback else "NONE"
            conn.execute(
                """
                UPDATE edition_meta
                SET current_version = ?, config_hash = ?, active_edition_id = ?, updated_at_utc = ?
                WHERE id = 1
                """,
                (next_version, new_config_hash, active_ed, now_utc),
            )

        self._broadcast_invalidation(new_config_hash)
        return self.get_state()
