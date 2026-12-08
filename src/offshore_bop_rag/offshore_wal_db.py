"""SQLite WAL persistence primitives and atomic file helpers for offshore BOP RAG."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS edition_meta (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    current_version INTEGER NOT NULL,
    config_hash TEXT NOT NULL,
    active_edition_id TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sop_editions (
    edition_id TEXT PRIMARY KEY,
    version_num INTEGER NOT NULL,
    status TEXT NOT NULL,
    effective_start_utc TEXT NOT NULL,
    effective_end_utc TEXT,
    payload_json TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL,
    revoke_reason TEXT
);

CREATE TABLE IF NOT EXISTS cite_ledger (
    seq_no INTEGER PRIMARY KEY,
    entry_id TEXT UNIQUE NOT NULL,
    created_at_utc TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    verdict_type TEXT NOT NULL,
    role_code TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    entry_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rag_idempotent_requests (
    request_id TEXT PRIMARY KEY,
    seq_no INTEGER NOT NULL,
    entry_id TEXT NOT NULL,
    verdict_type TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    response_json TEXT NOT NULL
);
"""


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 Z format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc_timestamp(value: str) -> datetime:
    """Parse ISO-8601 timestamp string (Z or explicit offset) into aware UTC datetime."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Timestamp must be a non-empty ISO-8601 string")
    raw = value.strip()
    if raw.endswith("Z") or raw.endswith("z"):
        raw = raw[:-1] + "+00:00"
    parsed = datetime.fromisoformat(raw)
    if parsed.tzinfo is None:
        raise ValueError(f"Timestamp missing timezone offset: {value!r}")
    return parsed.astimezone(timezone.utc)


def canonical_json(data: Any) -> str:
    """Serialize payload canonically with sorted keys for deterministic hashing."""
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_hex(data: Any) -> str:
    """Compute SHA-256 hex digest over canonical JSON or UTF-8 string."""
    raw = data if isinstance(data, str) else canonical_json(data)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def atomic_write_json(target_path: Path | str, payload: Any) -> Path:
    """Persist JSON atomically via temp file + flush + fsync + os.replace."""
    dest = Path(target_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest.name}.",
        suffix=".tmp",
        dir=str(dest.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
        dir_fd = os.open(str(dest.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        except OSError:
            pass
        finally:
            os.close(dir_fd)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return dest


class OffshoreWalDatabase:
    """SQLite WAL connection manager supporting BEGIN IMMEDIATE transactions."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def connect(self) -> sqlite3.Connection:
        """Open a WAL-mode SQLite connection with manual transaction control."""
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=10.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        conn = self.connect()
        try:
            conn.executescript(SCHEMA_SQL)
        finally:
            conn.close()

    @contextmanager
    def immediate_tx(self) -> Iterator[sqlite3.Connection]:
        """Acquire an immediate SQLite write lock and commit or roll back atomically."""
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            yield conn
            conn.execute("COMMIT;")
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()
