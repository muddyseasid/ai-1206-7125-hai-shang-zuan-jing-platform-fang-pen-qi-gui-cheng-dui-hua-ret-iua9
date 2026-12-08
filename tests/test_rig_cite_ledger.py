"""Unit tests for rig_cite_ledger."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from offshore_bop_rag.offshore_wal_db import OffshoreWalDatabase
from offshore_bop_rag.rig_cite_ledger import (
    GENESIS_PREV_HASH,
    LedgerIntegrityError,
    RigCiteLedgerService,
)


class TestRigCiteLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "ledger.sqlite"
        self.db = OffshoreWalDatabase(self.db_path)
        self.ledger = RigCiteLedgerService(self.db, config_hash="hash-1")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_sha256_chain_continuity_across_multiple_entries(self) -> None:
        e1 = self.ledger.append_entry(
            verdict_type="CHECKLIST_ISSUED",
            role_code="iwcf_l1_supervisor",
            payload={"clause_id": "SOP-ANN-01-R2", "psi": 350},
        )
        e2 = self.ledger.append_entry(
            verdict_type="ACL_DENIED",
            role_code="l2_driller",
            payload={"reason": "ACL_SHEAR_RAM_RESTRICTED"},
        )
        self.assertEqual(e1.prev_hash, GENESIS_PREV_HASH)
        self.assertEqual(e2.prev_hash, e1.entry_hash)

        summary = self.ledger.verify_chain()
        self.assertTrue(summary.valid)
        self.assertEqual(summary.entry_count, 2)
        self.assertEqual(summary.head_hash, e2.entry_hash)
        self.assertEqual(summary.checklist_count, 1)
        self.assertEqual(summary.acl_denial_count, 1)

    def test_tampered_row_detected_by_verify_chain(self) -> None:
        self.ledger.append_entry(
            verdict_type="CHECKLIST_ISSUED",
            role_code="iwcf_l1_supervisor",
            payload={"clause_id": "SOP-RAM-01-R1"},
        )
        # Tamper directly in SQLite
        with self.db.immediate_tx() as conn:
            conn.execute("UPDATE cite_ledger SET role_code = 'deck_trainee' WHERE seq_no = 1")

        summary = self.ledger.verify_chain()
        self.assertFalse(summary.valid)
        self.assertEqual(summary.broken_seq, 1)

    def test_atomic_json_export_fsync_replace(self) -> None:
        self.ledger.append_entry(
            verdict_type="OOD_REFUSED",
            role_code="deck_trainee",
            payload={"reason": "LOW_EVIDENCE_OOD"},
        )
        export_path = Path(self.tmp.name) / "exports" / "rig_ledger.json"
        written = self.ledger.export_atomic_json(export_path)
        self.assertTrue(written.is_file())
        loaded = json.loads(written.read_text(encoding="utf-8"))
        self.assertTrue(loaded["valid"])
        self.assertEqual(loaded["entry_count"], 1)
        self.assertEqual(loaded["ood_refusal_count"], 1)

    def test_unwritable_parent_file_raises_oserror_on_export(self) -> None:
        self.ledger.append_entry(
            verdict_type="CHECKLIST_ISSUED",
            role_code="iwcf_l1_supervisor",
            payload={"clause_id": "SOP-GEN-01-R1"},
        )
        blocker = Path(self.tmp.name) / "not_a_dir"
        blocker.write_text("blocker", encoding="utf-8")
        with self.assertRaises(OSError):
            self.ledger.export_atomic_json(blocker / "nested.json")

    def test_corrupted_chain_blocks_atomic_export(self) -> None:
        self.ledger.append_entry(
            verdict_type="CHECKLIST_ISSUED",
            role_code="iwcf_l1_supervisor",
            payload={"clause_id": "SOP-ANN-01-R2"},
        )
        with self.db.immediate_tx() as conn:
            conn.execute("UPDATE cite_ledger SET entry_hash = 'deadbeef' WHERE seq_no = 1")
        with self.assertRaises(LedgerIntegrityError) as ctx:
            self.ledger.export_atomic_json(Path(self.tmp.name) / "blocked.json")
        self.assertEqual(ctx.exception.code, "CORRUPT_HASH_CHAIN")

    def test_config_hash_cache_hit_and_invalidation(self) -> None:
        self.ledger.append_entry("CHECKLIST_ISSUED", "iwcf_l1_supervisor", {"ok": True})
        s1 = self.ledger.verify_chain()
        self.assertFalse(s1.cache_hit)
        s2 = self.ledger.verify_chain()
        self.assertTrue(s2.cache_hit)

        self.ledger.invalidate_for_config("hash-2")
        self.assertEqual(self.ledger.invalidation_count, 1)
        s3 = self.ledger.verify_chain()
        self.assertFalse(s3.cache_hit)
        self.assertEqual(s3.config_hash, "hash-2")

    def test_invalid_verdict_type_or_role_rejected(self) -> None:
        with self.assertRaises(LedgerIntegrityError) as ctx:
            self.ledger.append_entry("UNKNOWN_VERDICT", "iwcf_l1_supervisor", {})
        self.assertEqual(ctx.exception.code, "INVALID_VERDICT_TYPE")

        with self.assertRaises(LedgerIntegrityError):
            self.ledger.append_entry("ACL_DENIED", "", {})

    def test_idempotent_append_replays_same_entry_on_retry(self) -> None:
        first = self.ledger.append_entry_idempotent(
            request_id="REQ-LEDGER-1",
            verdict_type="CHECKLIST_ISSUED",
            role_code="iwcf_l1_supervisor",
            payload={"clause_id": "SOP-RAM-01-R1"},
            response_snapshot={"grounding": {"refused": False}},
        )
        second = self.ledger.append_entry_idempotent(
            request_id="REQ-LEDGER-1",
            verdict_type="CHECKLIST_ISSUED",
            role_code="iwcf_l1_supervisor",
            payload={"clause_id": "SOP-RAM-01-R1"},
            response_snapshot={"grounding": {"refused": False}},
        )
        self.assertFalse(first.replayed)
        self.assertTrue(second.replayed)
        self.assertEqual(first.entry.seq_no, second.entry.seq_no)
        self.assertEqual(first.entry.entry_hash, second.entry.entry_hash)
        self.assertEqual(self.ledger.verify_chain().entry_count, 1)
        self.assertEqual(second.stored_response, {"grounding": {"refused": False}})

    def test_idempotent_request_id_rebound_to_other_verdict_conflicts(self) -> None:
        from offshore_bop_rag.rig_cite_ledger import IdempotencyConflictError

        self.ledger.append_entry_idempotent(
            request_id="REQ-LEDGER-2",
            verdict_type="CHECKLIST_ISSUED",
            role_code="iwcf_l1_supervisor",
            payload={},
            response_snapshot={},
        )
        with self.assertRaises(IdempotencyConflictError) as ctx:
            self.ledger.append_entry_idempotent(
                request_id="REQ-LEDGER-2",
                verdict_type="OOD_REFUSED",
                role_code="iwcf_l1_supervisor",
                payload={},
                response_snapshot={},
            )
        self.assertEqual(ctx.exception.code, "IDEMPOTENCY_KEY_CONFLICT")
        self.assertEqual(self.ledger.verify_chain().entry_count, 1)


if __name__ == "__main__":
    unittest.main()
