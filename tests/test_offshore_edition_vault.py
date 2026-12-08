"""Unit tests for offshore_edition_vault."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from offshore_bop_rag.offshore_edition_vault import (
    OffshoreEditionVaultService,
    StaleEditionError,
    VaultValidationError,
)
from offshore_bop_rag.offshore_wal_db import OffshoreWalDatabase
from offshore_bop_rag.ram_rev_resolver import RamRevResolverService
from offshore_bop_rag.rig_cite_ledger import RigCiteLedgerService
from offshore_bop_rag.wellctrl_acl_pruner import WellCtrlAclPrunerService


ROOT = Path(__file__).resolve().parents[1]


class TestOffshoreEditionVault(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "vault_test.sqlite"
        self.policy = json.loads((ROOT / "configs" / "offshore_rag_policy.json").read_text(encoding="utf-8"))
        self.seed = json.loads((ROOT / "configs" / "bop_sop_seed.json").read_text(encoding="utf-8"))
        self.db = OffshoreWalDatabase(self.db_path)
        self.vault = OffshoreEditionVaultService(self.db, self.policy, self.seed)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_initial_seed_persists_in_wal_with_version_1(self) -> None:
        state = self.vault.get_state()
        self.assertEqual(state.current_version, 1)
        self.assertEqual(state.active_edition_id, self.seed["seed_edition_id"])
        self.assertEqual(len(state.editions), 1)
        self.assertGreaterEqual(len(state.config_hash), 32)

    def test_publish_increments_version_and_rotates_config_hash(self) -> None:
        before = self.vault.get_state()
        new_clause = dict(self.seed["clauses"][1])
        new_clause["clause_id"] = "SOP-ANN-01-R3"
        new_clause["revision"] = 3
        after = self.vault.publish_edition(
            edition_id="BOP-SOP-2026-R4",
            clauses=[new_clause],
            expected_version=before.current_version,
            effective_start_utc="2026-06-01T00:00:00Z",
        )
        self.assertEqual(after.current_version, 2)
        self.assertNotEqual(after.config_hash, before.config_hash)
        self.assertEqual(after.active_edition_id, "BOP-SOP-2026-R4")

    def test_stale_lock_and_cache_invalidation(self) -> None:
        acl = WellCtrlAclPrunerService(self.policy, config_hash=self.vault.get_state().config_hash)
        rev = RamRevResolverService(config_hash=self.vault.get_state().config_hash)
        ledger = RigCiteLedgerService(self.db, config_hash=self.vault.get_state().config_hash)
        self.vault.register_observer("wellctrl_acl_pruner", acl)
        self.vault.register_observer("ram_rev_resolver", rev)
        self.vault.register_observer("rig_cite_ledger", ledger)

        # Populate caches first
        clauses = self.vault.get_all_clauses()
        acl.prune_clauses("iwcf_l1_supervisor", clauses)
        rev.resolve_revisions(clauses, "2026-06-15T08:00:00Z")
        ledger.verify_chain()
        self.assertEqual(acl.cache_size, 1)
        self.assertEqual(rev.cache_size, 1)

        # Publish version 2
        updated_state = self.vault.publish_edition(
            edition_id="BOP-SOP-2026-R4",
            clauses=[clauses[1]],
            expected_version=1,
        )
        self.assertEqual(acl.cache_size, 0)
        self.assertEqual(rev.cache_size, 0)
        self.assertEqual(acl.config_hash, updated_state.config_hash)
        self.assertEqual(rev.config_hash, updated_state.config_hash)
        self.assertEqual(ledger.config_hash, updated_state.config_hash)

        # Submitting with stale expected_version=1 must fail and leave version=2 intact
        with self.assertRaises(StaleEditionError) as ctx:
            self.vault.publish_edition(
                edition_id="BOP-STALE",
                clauses=[clauses[1]],
                expected_version=1,
            )
        self.assertEqual(ctx.exception.code, "STALE_VERSION_CONFLICT")
        self.assertEqual(self.vault.get_state().current_version, 2)

    def test_revoke_edition_marks_clauses_revoked_and_updates_hash(self) -> None:
        s1 = self.vault.get_state()
        s2 = self.vault.publish_edition(
            edition_id="BOP-TEMP-R4",
            clauses=[self.seed["clauses"][1]],
            expected_version=s1.current_version,
        )
        s3 = self.vault.revoke_edition(
            edition_id="BOP-TEMP-R4",
            expected_version=s2.current_version,
            reason="FIELD_TEST_SUPERSEDED",
        )
        self.assertEqual(s3.current_version, 3)
        self.assertNotEqual(s3.config_hash, s2.config_hash)
        revoked_ed = next(e for e in s3.editions if e.edition_id == "BOP-TEMP-R4")
        self.assertEqual(revoked_ed.status, "revoked")
        self.assertEqual(revoked_ed.revoke_reason, "FIELD_TEST_SUPERSEDED")

    def test_stale_revoke_rejected(self) -> None:
        with self.assertRaises(StaleEditionError):
            self.vault.revoke_edition(self.seed["seed_edition_id"], expected_version=99)

    def test_reopen_database_preserves_wal_state(self) -> None:
        self.vault.publish_edition(
            edition_id="BOP-PERSIST-R2",
            clauses=[self.seed["clauses"][2]],
            expected_version=1,
        )
        reopened_db = OffshoreWalDatabase(self.db_path)
        reopened_vault = OffshoreEditionVaultService(reopened_db, self.policy, self.seed)
        state = reopened_vault.get_state()
        self.assertEqual(state.current_version, 2)
        self.assertEqual(len(state.editions), 2)

    def test_invalid_publish_window_or_missing_edition_raises(self) -> None:
        with self.assertRaises(VaultValidationError) as ctx:
            self.vault.publish_edition(
                edition_id="BOP-BAD-WIN",
                clauses=[self.seed["clauses"][1]],
                expected_version=1,
                effective_start_utc="2026-06-01T00:00:00Z",
                effective_end_utc="2026-05-01T00:00:00Z",
            )
        self.assertEqual(ctx.exception.code, "INVALID_WINDOW")

        with self.assertRaises(VaultValidationError) as ctx_nf:
            self.vault.revoke_edition("NON-EXISTENT-ED", expected_version=1)
        self.assertEqual(ctx_nf.exception.code, "EDITION_NOT_FOUND")


if __name__ == "__main__":
    unittest.main()
