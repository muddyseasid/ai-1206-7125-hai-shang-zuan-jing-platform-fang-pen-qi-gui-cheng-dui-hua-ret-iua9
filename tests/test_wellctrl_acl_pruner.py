"""Unit tests for wellctrl_acl_pruner."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from offshore_bop_rag.wellctrl_acl_pruner import (
    AclRule,
    AclValidationError,
    WellCtrlAclPrunerService,
)


ROOT = Path(__file__).resolve().parents[1]


class TestWellCtrlAclPruner(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = json.loads((ROOT / "configs" / "offshore_rag_policy.json").read_text(encoding="utf-8"))
        self.seed = json.loads((ROOT / "configs" / "bop_sop_seed.json").read_text(encoding="utf-8"))
        self.clauses = self.seed["clauses"]
        self.pruner = WellCtrlAclPrunerService(self.policy, config_hash="hash-v1")

    def test_supervisor_accesses_all_scopes(self) -> None:
        res = self.pruner.prune_clauses("IWCF一级监督", self.clauses, cert_valid=True)
        self.assertEqual(res.credential.role_code, "iwcf_l1_supervisor")
        self.assertEqual(len(res.permitted_clauses), len(self.clauses))
        self.assertEqual(len(res.blocked_clauses), 0)

    def test_driller_blocked_from_blind_shear_ram_and_rov(self) -> None:
        res = self.pruner.prune_clauses("二级司钻", self.clauses, cert_valid=True)
        permitted_ids = {c["clause_id"] for c in res.permitted_clauses}
        blocked_map = {b.clause_id: b for b in res.blocked_clauses}
        self.assertNotIn("SOP-BSR-01-R2", permitted_ids)
        self.assertIn("SOP-RAM-01-R1", permitted_ids)
        self.assertEqual(blocked_map["SOP-BSR-01-R2"].reason_code, "ACL_SHEAR_RAM_RESTRICTED")
        self.assertTrue(blocked_map["SOP-BSR-01-R2"].conflict_detected or "SOP-ROV-01-R1" in blocked_map)

    def test_rule_order_invariance_with_reversed_and_shuffled_rules(self) -> None:
        rules_forward = list(self.policy["acl_rules"])
        rules_reversed = list(reversed(rules_forward))

        # Add conflicting allow/deny rules on blind_shear_ram at different priorities
        extra_allow = AclRule(
            rule_id="RULE_LOW_ALLOW_BSR",
            priority=650,
            effect="allow",
            reason_code="LOW_ALLOW",
            roles=("l2_driller",),
            scopes=("blind_shear_ram",),
        )
        p1 = WellCtrlAclPrunerService(self.policy, config_hash="h1")
        p1.set_rules(rules_forward + [extra_allow])
        p2 = WellCtrlAclPrunerService(self.policy, config_hash="h1")
        p2.set_rules([extra_allow] + rules_reversed)

        r1 = p1.prune_clauses("l2_driller", self.clauses, cert_valid=True)
        r2 = p2.prune_clauses("l2_driller", self.clauses, cert_valid=True)
        self.assertEqual(
            [c["clause_id"] for c in r1.permitted_clauses],
            [c["clause_id"] for c in r2.permitted_clauses],
        )
        b1 = {b.clause_id: (b.winning_rule_id, b.reason_code, b.conflict_detected) for b in r1.blocked_clauses}
        b2 = {b.clause_id: (b.winning_rule_id, b.reason_code, b.conflict_detected) for b in r2.blocked_clauses}
        self.assertEqual(b1, b2)
        self.assertTrue(b1["SOP-BSR-01-R2"][2])

    def test_expired_and_revoked_cert_yield_empty_permitted_pool(self) -> None:
        exp_res = self.pruner.prune_clauses("IWCF一级监督", self.clauses, cert_valid=False)
        self.assertEqual(len(exp_res.permitted_clauses), 0)
        self.assertEqual(exp_res.empty_pool_reason, "ACL_CERT_EXPIRED")

        rev_res = self.pruner.prune_clauses("IWCF一级监督", self.clauses, cert_valid=True, cert_revoked=True)
        self.assertEqual(len(rev_res.permitted_clauses), 0)
        self.assertEqual(rev_res.empty_pool_reason, "ACL_CERT_REVOKED")

    def test_rov_and_trainee_scope_separation(self) -> None:
        rov_res = self.pruner.prune_clauses("水下机器人操作", self.clauses, cert_valid=True)
        rov_ids = {c["clause_id"] for c in rov_res.permitted_clauses}
        self.assertEqual(rov_ids, {"SOP-ROV-01-R1", "SOP-GEN-01-R1"})

        trn_res = self.pruner.prune_clauses("甲板见习", self.clauses, cert_valid=True)
        trn_ids = {c["clause_id"] for c in trn_res.permitted_clauses}
        self.assertEqual(trn_ids, {"SOP-GEN-01-R1"})

    def test_config_hash_cache_hit_and_invalidation(self) -> None:
        first = self.pruner.prune_clauses("l2_driller", self.clauses, cert_valid=True)
        self.assertFalse(first.cache_hit)
        second = self.pruner.prune_clauses("l2_driller", self.clauses, cert_valid=True)
        self.assertTrue(second.cache_hit)
        self.assertEqual(self.pruner.cache_size, 1)

        self.pruner.invalidate_for_config("hash-v2")
        self.assertEqual(self.pruner.cache_size, 0)
        self.assertEqual(self.pruner.invalidation_count, 1)
        third = self.pruner.prune_clauses("l2_driller", self.clauses, cert_valid=True)
        self.assertFalse(third.cache_hit)
        self.assertEqual(third.config_hash, "hash-v2")

    def test_unknown_role_raises_acl_validation_error(self) -> None:
        with self.assertRaises(AclValidationError) as ctx:
            self.pruner.prune_clauses("catering_steward", self.clauses)
        self.assertEqual(ctx.exception.code, "UNKNOWN_ROLE")


if __name__ == "__main__":
    unittest.main()
