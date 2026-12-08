"""SHA-256 hash-chained citation ledger with config_hash cache and atomic JSON export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from offshore_bop_rag.offshore_wal_db import (
    OffshoreWalDatabase,
    atomic_write_json,
    sha256_hex,
    utc_now_iso,
)
from offshore_bop_rag.rig_cite_ledger.contracts import (
    GENESIS_PREV_HASH,
    IdempotentAppendResult,
    IdempotencyConflictError,
    LedgerChainSummary,
    LedgerEntry,
    LedgerIntegrityError,
)


VALID_VERDICT_TYPES = {
    "CHECKLIST_ISSUED",
    "ACL_DENIED",
    "OOD_REFUSED",
    "UNGROUNDED_REFUSED",
    "REVISION_BLOCKED",
}


class RigCiteLedgerService:
    """Maintains an immutable SHA-256 hash chain for checklists and ACL refusals."""

    def __init__(self, db: OffshoreWalDatabase, config_hash: str) -> None:
        self._db = db
        self._config_hash = config_hash
        self._summary_cache: dict[str, LedgerChainSummary] = {}
        self._invalidation_count = 0

    @property
    def config_hash(self) -> str:
        return self._config_hash

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    def invalidate_for_config(self, new_config_hash: str) -> None:
        """Invalidate cached chain summary when vault config_hash changes."""
        if new_config_hash != self._config_hash:
            self._summary_cache.clear()
            self._config_hash = new_config_hash
            self._invalidation_count += 1

    def _compute_entry_hash(
        self,
        seq_no: int,
        entry_id: str,
        created_at_utc: str,
        config_hash: str,
        verdict_type: str,
        role_code: str,
        prev_hash: str,
        payload: dict[str, Any],
    ) -> str:
        body = {
            "seq_no": seq_no,
            "entry_id": entry_id,
            "created_at_utc": created_at_utc,
            "config_hash": config_hash,
            "verdict_type": verdict_type,
            "role_code": role_code,
            "prev_hash": prev_hash,
            "payload": payload,
        }
        return sha256_hex(body)

    def append_entry(
        self,
        verdict_type: str,
        role_code: str,
        payload: dict[str, Any],
        config_hash: str | None = None,
        entry_id: str | None = None,
    ) -> LedgerEntry:
        """Append a new hash-chained ledger record under BEGIN IMMEDIATE lock."""
        if verdict_type not in VALID_VERDICT_TYPES:
            raise LedgerIntegrityError("INVALID_VERDICT_TYPE", f"Unsupported verdict type: {verdict_type!r}")
        if not role_code or not isinstance(role_code, str):
            raise LedgerIntegrityError("INVALID_ROLE_CODE", "role_code must be a non-empty string")
        if not isinstance(payload, dict):
            raise LedgerIntegrityError("INVALID_PAYLOAD", "payload must be a dict")

        active_hash = config_hash or self._config_hash
        if active_hash != self._config_hash:
            self.invalidate_for_config(active_hash)

        created_at = utc_now_iso()
        with self._db.immediate_tx() as conn:
            last = conn.execute(
                "SELECT seq_no, entry_hash FROM cite_ledger ORDER BY seq_no DESC LIMIT 1"
            ).fetchone()
            seq_no = (int(last["seq_no"]) + 1) if last is not None else 1
            prev_hash = str(last["entry_hash"]) if last is not None else GENESIS_PREV_HASH
            resolved_id = entry_id or f"LED-{seq_no:06d}"
            entry_hash = self._compute_entry_hash(
                seq_no=seq_no,
                entry_id=resolved_id,
                created_at_utc=created_at,
                config_hash=active_hash,
                verdict_type=verdict_type,
                role_code=role_code,
                prev_hash=prev_hash,
                payload=payload,
            )
            payload_json = json.dumps(payload, ensure_ascii=False, sort_keys=True)
            conn.execute(
                """
                INSERT INTO cite_ledger (
                    seq_no, entry_id, created_at_utc, config_hash,
                    verdict_type, role_code, prev_hash, entry_hash, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    seq_no,
                    resolved_id,
                    created_at,
                    active_hash,
                    verdict_type,
                    role_code,
                    prev_hash,
                    entry_hash,
                    payload_json,
                ),
            )

        self._summary_cache.clear()
        return LedgerEntry(
            seq_no=seq_no,
            entry_id=resolved_id,
            created_at_utc=created_at,
            config_hash=active_hash,
            verdict_type=verdict_type,
            role_code=role_code,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            payload=dict(payload),
        )

    def append_entry_idempotent(
        self,
        request_id: str,
        verdict_type: str,
        role_code: str,
        payload: dict[str, Any],
        response_snapshot: dict[str, Any],
        config_hash: str | None = None,
    ) -> IdempotentAppendResult:
        """Append under an idempotency key; a concurrent/duplicate retry replays the same verdict.

        The dedup lookup and the hash-chain insert run inside one BEGIN IMMEDIATE transaction, so
        parallel retries of the same sheet can never append a second row or mint a new verdict.
        Reusing a request_id for a logically different verdict raises IdempotencyConflictError.
        """
        if not request_id or not isinstance(request_id, str):
            raise LedgerIntegrityError("INVALID_REQUEST_ID", "request_id must be a non-empty string")
        if not isinstance(response_snapshot, dict):
            raise LedgerIntegrityError("INVALID_RESPONSE_SNAPSHOT", "response_snapshot must be a dict")

        active_hash = config_hash or self._config_hash
        if active_hash != self._config_hash:
            self.invalidate_for_config(active_hash)

        with self._db.immediate_tx() as conn:
            existing = conn.execute(
                "SELECT * FROM rag_idempotent_requests WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            if existing is not None:
                if str(existing["verdict_type"]) != verdict_type:
                    raise IdempotencyConflictError(
                        request_id,
                        str(existing["verdict_type"]),
                        verdict_type,
                    )
                row = conn.execute(
                    "SELECT * FROM cite_ledger WHERE seq_no = ?",
                    (int(existing["seq_no"]),),
                ).fetchone()
                replayed_payload = json.loads(row["payload_json"])
                replayed_entry = LedgerEntry(
                    seq_no=int(row["seq_no"]),
                    entry_id=str(row["entry_id"]),
                    created_at_utc=str(row["created_at_utc"]),
                    config_hash=str(row["config_hash"]),
                    verdict_type=str(row["verdict_type"]),
                    role_code=str(row["role_code"]),
                    prev_hash=str(row["prev_hash"]),
                    entry_hash=str(row["entry_hash"]),
                    payload=replayed_payload,
                )
                stored_response = json.loads(str(existing["response_json"]))
                return IdempotentAppendResult(
                    entry=replayed_entry,
                    replayed=True,
                    request_id=request_id,
                    stored_response=stored_response,
                )

            created_at = utc_now_iso()
            last = conn.execute(
                "SELECT seq_no, entry_hash FROM cite_ledger ORDER BY seq_no DESC LIMIT 1"
            ).fetchone()
            seq_no = (int(last["seq_no"]) + 1) if last is not None else 1
            prev_hash = str(last["entry_hash"]) if last is not None else GENESIS_PREV_HASH
            resolved_id = f"LED-{seq_no:06d}"
            entry_hash = self._compute_entry_hash(
                seq_no=seq_no,
                entry_id=resolved_id,
                created_at_utc=created_at,
                config_hash=active_hash,
                verdict_type=verdict_type,
                role_code=role_code,
                prev_hash=prev_hash,
                payload=payload,
            )
            payload_json = json.dumps(payload, ensure_ascii=False, sort_keys=True)
            conn.execute(
                """
                INSERT INTO cite_ledger (
                    seq_no, entry_id, created_at_utc, config_hash,
                    verdict_type, role_code, prev_hash, entry_hash, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    seq_no,
                    resolved_id,
                    created_at,
                    active_hash,
                    verdict_type,
                    role_code,
                    prev_hash,
                    entry_hash,
                    payload_json,
                ),
            )
            response_json = json.dumps(response_snapshot, ensure_ascii=False, sort_keys=True)
            conn.execute(
                """
                INSERT INTO rag_idempotent_requests (
                    request_id, seq_no, entry_id, verdict_type, created_at_utc, response_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (request_id, seq_no, resolved_id, verdict_type, created_at, response_json),
            )

        self._summary_cache.clear()
        entry = LedgerEntry(
            seq_no=seq_no,
            entry_id=resolved_id,
            created_at_utc=created_at,
            config_hash=active_hash,
            verdict_type=verdict_type,
            role_code=role_code,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            payload=dict(payload),
        )
        return IdempotentAppendResult(
            entry=entry,
            replayed=False,
            request_id=request_id,
            stored_response=dict(response_snapshot),
        )

    def verify_chain(self, config_hash: str | None = None) -> LedgerChainSummary:
        """Verify SHA-256 hash continuity across all ledger rows and cache against config_hash."""
        target_hash = config_hash or self._config_hash
        if target_hash != self._config_hash:
            self.invalidate_for_config(target_hash)

        cached = self._summary_cache.get(self._config_hash)
        if cached is not None:
            return LedgerChainSummary(
                valid=cached.valid,
                config_hash=cached.config_hash,
                entry_count=cached.entry_count,
                head_hash=cached.head_hash,
                broken_seq=cached.broken_seq,
                checklist_count=cached.checklist_count,
                acl_denial_count=cached.acl_denial_count,
                ood_refusal_count=cached.ood_refusal_count,
                cache_hit=True,
                entries=cached.entries,
            )

        conn = self._db.connect()
        try:
            rows = conn.execute("SELECT * FROM cite_ledger ORDER BY seq_no ASC").fetchall()
        finally:
            conn.close()

        entries: list[LedgerEntry] = []
        expected_prev = GENESIS_PREV_HASH
        broken_seq: int | None = None
        checklist_count = 0
        acl_denial_count = 0
        ood_refusal_count = 0

        for idx, row in enumerate(rows, start=1):
            seq_no = int(row["seq_no"])
            payload = json.loads(row["payload_json"])
            entry = LedgerEntry(
                seq_no=seq_no,
                entry_id=str(row["entry_id"]),
                created_at_utc=str(row["created_at_utc"]),
                config_hash=str(row["config_hash"]),
                verdict_type=str(row["verdict_type"]),
                role_code=str(row["role_code"]),
                prev_hash=str(row["prev_hash"]),
                entry_hash=str(row["entry_hash"]),
                payload=payload,
            )
            entries.append(entry)
            if entry.verdict_type == "CHECKLIST_ISSUED":
                checklist_count += 1
            elif entry.verdict_type == "ACL_DENIED":
                acl_denial_count += 1
            elif entry.verdict_type in {"OOD_REFUSED", "UNGROUNDED_REFUSED"}:
                ood_refusal_count += 1

            recomputed = self._compute_entry_hash(
                seq_no=entry.seq_no,
                entry_id=entry.entry_id,
                created_at_utc=entry.created_at_utc,
                config_hash=entry.config_hash,
                verdict_type=entry.verdict_type,
                role_code=entry.role_code,
                prev_hash=entry.prev_hash,
                payload=entry.payload,
            )
            if broken_seq is None and (
                seq_no != idx or entry.prev_hash != expected_prev or entry.entry_hash != recomputed
            ):
                broken_seq = seq_no
            expected_prev = entry.entry_hash

        head_hash = entries[-1].entry_hash if entries else GENESIS_PREV_HASH
        summary = LedgerChainSummary(
            valid=(broken_seq is None),
            config_hash=self._config_hash,
            entry_count=len(entries),
            head_hash=head_hash,
            broken_seq=broken_seq,
            checklist_count=checklist_count,
            acl_denial_count=acl_denial_count,
            ood_refusal_count=ood_refusal_count,
            cache_hit=False,
            entries=tuple(entries),
        )
        self._summary_cache[self._config_hash] = summary
        return summary

    def export_atomic_json(self, output_path: Path | str) -> Path:
        """Verify chain and atomically export full ledger snapshot via fsync + os.replace."""
        summary = self.verify_chain()
        if not summary.valid:
            raise LedgerIntegrityError(
                "CORRUPT_HASH_CHAIN",
                f"Cannot export corrupted hash chain (broken at seq_no={summary.broken_seq})",
            )
        return atomic_write_json(output_path, summary.to_dict(include_entries=True))
