"""Unit tests for ram_rev_resolver."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from offshore_bop_rag.ram_rev_resolver import (
    RamRevResolverService,
    RevisionCycleError,
    RevisionWindowError,
)


ROOT = Path(__file__).resolve().parents[1]


class TestRamRevResolver(unittest.TestCase):
    def setUp(self) -> None:
        self.seed = json.loads((ROOT / "configs" / "bop_sop_seed.json").read_text(encoding="utf-8"))
        self.dirty = json.loads((ROOT / "sample_data" / "bop_revisions_dirty.json").read_text(encoding="utf-8"))
        self.resolver = RamRevResolverService(config_hash="cfg-1")

    def test_cycle_detection_rejects_two_node_and_self_loop(self) -> None:
        cycle_clauses = self.dirty["scenarios"][0]["clauses"]
        with self.assertRaises(RevisionCycleError) as ctx:
            self.resolver.resolve_revisions(cycle_clauses, "2026-06-15T08:00:00Z")
        self.assertEqual(ctx.exception.code, "REVISION_GRAPH_CYCLE")
        self.assertGreaterEqual(len(ctx.exception.cycle_path), 3)
        self.assertEqual(ctx.exception.cycle_path[0], ctx.exception.cycle_path[-1])

        self_loop = [
            {
                "clause_id": "SOP-SELF",
                "family_id": "SOP-SELF",
                "revision": 1,
                "supersedes": "SOP-SELF",
                "depends_on": [],
                "status": "active",
                "effective_start_utc": "2026-01-01T00:00:00Z",
                "effective_end_utc": "2027-01-01T00:00:00Z",
            }
        ]
        with self.assertRaises(RevisionCycleError) as self_ctx:
            self.resolver.resolve_revisions(self_loop, "2026-06-15T08:00:00Z")
        self.assertEqual(self_ctx.exception.cycle_path, ["SOP-SELF", "SOP-SELF"])

    def test_cycle_detection_and_half_open_boundary(self) -> None:
        # Exactly at 2026-06-01T00:00:00Z: [start, end) excludes old ending at 2026-06-01T00:00:00Z
        scenario = self.dirty["scenarios"][1]
        res = self.resolver.resolve_revisions(scenario["clauses"][:2], scenario["as_of_utc"])
        active_ids = {c["clause_id"] for c in res.active_clauses}
        suppressed_map = {s.clause_id: s.conflict_type for s in res.suppressed_clauses}
        self.assertIn("SOP-ANN-NEW", active_ids)
        self.assertNotIn("SOP-ANN-OLD", active_ids)
        self.assertIn("SOP-ANN-OLD", suppressed_map)

    def test_overlap_conflict_detection_within_same_family(self) -> None:
        scenario = self.dirty["scenarios"][1]
        res = self.resolver.resolve_revisions(scenario["clauses"], "2026-06-15T00:00:00Z")
        self.assertEqual(len(res.overlap_conflicts), 1)
        self.assertEqual(res.overlap_conflicts[0].conflict_type, "OVERLAPPING_EFFECTIVE_WINDOW")
        active_ids = [c["clause_id"] for c in res.active_clauses]
        # Higher revision SOP-ANN-DUP wins and older overlapping SOP-ANN-NEW is flagged
        self.assertEqual(active_ids, ["SOP-ANN-DUP"])

    def test_timezone_offset_equivalence_utc_and_plus8(self) -> None:
        clauses = [
            {
                "clause_id": "SOP-TZ-01",
                "family_id": "SOP-TZ",
                "revision": 1,
                "supersedes": None,
                "depends_on": [],
                "status": "active",
                "effective_start_utc": "2026-06-01T00:00:00Z",
                "effective_end_utc": "2026-06-01T08:00:00+08:00",  # == 2026-06-01T00:00:00Z wait -> invalid end==start
            }
        ]
        with self.assertRaises(RevisionWindowError) as ctx:
            self.resolver.resolve_revisions(clauses, "2026-06-01T00:00:00Z")
        self.assertEqual(ctx.exception.code, "INVALID_HALF_OPEN_WINDOW")

        valid_clause = [
            {
                "clause_id": "SOP-TZ-02",
                "family_id": "SOP-TZ",
                "revision": 1,
                "supersedes": None,
                "depends_on": [],
                "status": "active",
                "effective_start_utc": "2026-06-01T08:00:00+08:00",  # == 2026-06-01T00:00:00Z
                "effective_end_utc": "2026-06-02T00:00:00Z",
            }
        ]
        r_utc = self.resolver.resolve_revisions(valid_clause, "2026-06-01T00:00:00Z")
        r_plus8 = self.resolver.resolve_revisions(valid_clause, "2026-06-01T08:00:00+08:00")
        self.assertEqual(len(r_utc.active_clauses), 1)
        self.assertEqual(len(r_plus8.active_clauses), 1)
        self.assertEqual(r_utc.as_of_utc, r_plus8.as_of_utc)

    def test_seed_superseded_and_expired_clauses_masked(self) -> None:
        res = self.resolver.resolve_revisions(self.seed["clauses"], "2026-06-15T08:00:00Z")
        active_ids = {c["clause_id"] for c in res.active_clauses}
        self.assertNotIn("SOP-ANN-01-R1", active_ids)
        self.assertIn("SOP-ANN-01-R2", active_ids)

    def test_config_hash_cache_and_invalidation(self) -> None:
        first = self.resolver.resolve_revisions(self.seed["clauses"], "2026-06-15T08:00:00Z")
        self.assertFalse(first.cache_hit)
        second = self.resolver.resolve_revisions(self.seed["clauses"], "2026-06-15T08:00:00Z")
        self.assertTrue(second.cache_hit)

        self.resolver.invalidate_for_config("cfg-2")
        self.assertEqual(self.resolver.cache_size, 0)
        third = self.resolver.resolve_revisions(self.seed["clauses"], "2026-06-15T08:00:00Z")
        self.assertFalse(third.cache_hit)
        self.assertEqual(third.config_hash, "cfg-2")

    def test_missing_effective_start_raises_window_error(self) -> None:
        bad = [{"clause_id": "SOP-NO-START", "status": "active"}]
        with self.assertRaises(RevisionWindowError) as ctx:
            self.resolver.resolve_revisions(bad, "2026-06-15T08:00:00Z")
        self.assertEqual(ctx.exception.code, "MISSING_EFFECTIVE_START")


if __name__ == "__main__":
    unittest.main()
