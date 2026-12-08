"""BOP revision graph resolver: cycle detection, UTC [start, end) windowing, and cache invalidation."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Any, Sequence

from offshore_bop_rag.offshore_wal_db import parse_utc_timestamp
from offshore_bop_rag.ram_rev_resolver.contracts import (
    RevisionConflict,
    RevisionCycleError,
    RevisionResolutionResult,
    RevisionWindowError,
)


class RamRevResolverService:
    """Resolves active BOP SOP revisions via DAG cycle checks and UTC half-open intervals."""

    def __init__(self, config_hash: str) -> None:
        self._config_hash: str = config_hash
        self._cache: dict[tuple[str, str, str], RevisionResolutionResult] = {}
        self._invalidation_count: int = 0

    @property
    def config_hash(self) -> str:
        return self._config_hash

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    def invalidate_for_config(self, new_config_hash: str) -> None:
        """Invalidate cached revision graph results when edition vault updates config_hash."""
        if new_config_hash != self._config_hash:
            self._cache.clear()
            self._config_hash = new_config_hash
            self._invalidation_count += 1

    def _build_dependency_graph(
        self, clauses: Sequence[dict[str, Any]]
    ) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
        """Construct directed graph where edge u -> v means u depends on / supersedes v."""
        nodes: dict[str, dict[str, Any]] = {}
        adj: dict[str, list[str]] = {}
        for clause in clauses:
            cid = str(clause["clause_id"])
            nodes[cid] = dict(clause)
            adj.setdefault(cid, [])

        for clause in clauses:
            cid = str(clause["clause_id"])
            edges: list[str] = []
            sup = clause.get("supersedes")
            if sup:
                edges.append(str(sup))
            for dep in clause.get("depends_on", ()) or ():
                dep_id = str(dep)
                if dep_id not in edges:
                    edges.append(dep_id)
            adj[cid] = edges
        return nodes, adj

    def detect_cycle_and_toposort(
        self, clauses: Sequence[dict[str, Any]]
    ) -> list[str]:
        """Run iterative 3-color DFS to detect cycles and emit topological dependency order."""
        nodes, adj = self._build_dependency_graph(clauses)
        state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=visited
        topo_order: list[str] = []

        for start_id in sorted(nodes):
            if state.get(start_id, 0) != 0:
                continue
            # Stack stores (node_id, next_neighbor_index)
            stack: list[tuple[str, int]] = [(start_id, 0)]
            path_index: dict[str, int] = {start_id: 0}
            state[start_id] = 1

            while stack:
                curr, idx = stack[-1]
                neighbors = adj.get(curr, [])
                if idx < len(neighbors):
                    nxt = neighbors[idx]
                    stack[-1] = (curr, idx + 1)
                    if nxt not in nodes:
                        continue
                    nxt_state = state.get(nxt, 0)
                    if nxt_state == 1:
                        pos = path_index[nxt]
                        cycle = [frame[0] for frame in stack[pos:]] + [nxt]
                        raise RevisionCycleError(cycle)
                    if nxt_state == 0:
                        state[nxt] = 1
                        path_index[nxt] = len(stack)
                        stack.append((nxt, 0))
                else:
                    stack.pop()
                    path_index.pop(curr, None)
                    state[curr] = 2
                    topo_order.append(curr)

        return topo_order

    def _parse_window(self, clause: dict[str, Any]) -> tuple[datetime, datetime | None]:
        start_raw = clause.get("effective_start_utc")
        if not start_raw:
            raise RevisionWindowError(
                "MISSING_EFFECTIVE_START",
                f"Clause {clause.get('clause_id')} missing effective_start_utc",
            )
        start_dt = parse_utc_timestamp(str(start_raw))
        end_raw = clause.get("effective_end_utc")
        end_dt = parse_utc_timestamp(str(end_raw)) if end_raw else None
        if end_dt is not None and end_dt <= start_dt:
            raise RevisionWindowError(
                "INVALID_HALF_OPEN_WINDOW",
                f"Clause {clause.get('clause_id')} has end <= start ({start_raw} .. {end_raw})",
            )
        return start_dt, end_dt

    def _intervals_overlap(
        self,
        a_start: datetime,
        a_end: datetime | None,
        b_start: datetime,
        b_end: datetime | None,
    ) -> bool:
        """Check whether two half-open intervals [a_start, a_end) and [b_start, b_end) overlap."""
        if a_end is not None and a_end <= b_start:
            return False
        if b_end is not None and b_end <= a_start:
            return False
        return True

    def _corpus_signature(self, clauses: Sequence[dict[str, Any]]) -> str:
        summary = [
            (
                str(c.get("clause_id", "")),
                str(c.get("status", "")),
                str(c.get("effective_start_utc", "")),
                str(c.get("effective_end_utc", "")),
                str(c.get("supersedes", "")),
            )
            for c in clauses
        ]
        return hashlib.sha256(
            json.dumps(summary, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]

    def resolve_revisions(
        self,
        clauses: Sequence[dict[str, Any]],
        as_of_utc: str,
        config_hash: str | None = None,
    ) -> RevisionResolutionResult:
        """Validate DAG acyclicity, enforce [start, end) UTC windows, and detect overlap conflicts."""
        if config_hash is not None and config_hash != self._config_hash:
            self.invalidate_for_config(config_hash)

        query_dt = parse_utc_timestamp(as_of_utc)
        normalized_utc = query_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        sig = self._corpus_signature(clauses)
        cache_key = (self._config_hash, normalized_utc, sig)

        cached = self._cache.get(cache_key)
        if cached is not None:
            return RevisionResolutionResult(
                as_of_utc=cached.as_of_utc,
                config_hash=cached.config_hash,
                topological_order=cached.topological_order,
                active_clauses=cached.active_clauses,
                suppressed_clauses=cached.suppressed_clauses,
                overlap_conflicts=cached.overlap_conflicts,
                cache_hit=True,
                stats=dict(cached.stats),
            )

        topo_order = self.detect_cycle_and_toposort(clauses)
        by_id = {str(c["clause_id"]): dict(c) for c in clauses}

        suppressed_ids: set[str] = set()
        suppressed_records: list[RevisionConflict] = []
        superseded_targets = {
            str(c["supersedes"])
            for c in clauses
            if c.get("supersedes") and str(c.get("status", "active")).lower() == "active"
        }

        windows: dict[str, tuple[datetime, datetime | None]] = {}
        active_candidates: list[dict[str, Any]] = []

        for cid in topo_order:
            clause = by_id[cid]
            family_id = str(clause.get("family_id", cid))
            status = str(clause.get("status", "active")).lower()
            start_dt, end_dt = self._parse_window(clause)
            windows[cid] = (start_dt, end_dt)

            if status in {"revoked", "superseded"}:
                suppressed_ids.add(cid)
                suppressed_records.append(
                    RevisionConflict(
                        clause_id=cid,
                        family_id=family_id,
                        conflict_type=f"STATUS_{status.upper()}",
                        detail=f"Clause marked {status}",
                    )
                )
                continue

            if cid in superseded_targets:
                suppressed_ids.add(cid)
                suppressed_records.append(
                    RevisionConflict(
                        clause_id=cid,
                        family_id=family_id,
                        conflict_type="SUPERSEDED_BY_NEWER_REVISION",
                        detail="Replaced by an active downstream revision",
                    )
                )
                continue

            # Strict half-open window: effective_start_utc <= query_dt < effective_end_utc
            if query_dt < start_dt or (end_dt is not None and query_dt >= end_dt):
                suppressed_ids.add(cid)
                reason = "BEFORE_EFFECTIVE_WINDOW" if query_dt < start_dt else "EXPIRED_HALF_OPEN_END"
                suppressed_records.append(
                    RevisionConflict(
                        clause_id=cid,
                        family_id=family_id,
                        conflict_type=reason,
                        detail=f"Query time {normalized_utc} outside [{start_dt.isoformat()}, {end_dt.isoformat() if end_dt else 'inf'})",
                    )
                )
                continue

            active_candidates.append(clause)

        # Detect overlapping active windows within the same clause family
        by_family: dict[str, list[dict[str, Any]]] = {}
        for clause in active_candidates:
            fam = str(clause.get("family_id", clause["clause_id"]))
            by_family.setdefault(fam, []).append(clause)

        overlap_conflicts: list[RevisionConflict] = []
        overlapped_ids: set[str] = set()
        for fam, group in sorted(by_family.items()):
            if len(group) <= 1:
                continue
            group_sorted = sorted(
                group,
                key=lambda c: (-int(c.get("revision", 0)), str(c["clause_id"])),
            )
            winner = group_sorted[0]
            w_start, w_end = windows[str(winner["clause_id"])]
            for other in group_sorted[1:]:
                oid = str(other["clause_id"])
                o_start, o_end = windows[oid]
                if self._intervals_overlap(w_start, w_end, o_start, o_end):
                    overlapped_ids.add(oid)
                    overlap_conflicts.append(
                        RevisionConflict(
                            clause_id=oid,
                            family_id=fam,
                            conflict_type="OVERLAPPING_EFFECTIVE_WINDOW",
                            detail=f"Overlaps active revision {winner['clause_id']} within family {fam}",
                            related_clause_ids=(str(winner["clause_id"]),),
                        )
                    )

        final_active = tuple(
            c for c in active_candidates if str(c["clause_id"]) not in overlapped_ids
        )

        result = RevisionResolutionResult(
            as_of_utc=normalized_utc,
            config_hash=self._config_hash,
            topological_order=tuple(topo_order),
            active_clauses=final_active,
            suppressed_clauses=tuple(suppressed_records),
            overlap_conflicts=tuple(overlap_conflicts),
            cache_hit=False,
            stats={
                "total_clauses": len(clauses),
                "active_count": len(final_active),
                "suppressed_count": len(suppressed_records),
                "overlap_conflict_count": len(overlap_conflicts),
            },
        )
        self._cache[cache_key] = result
        return result
