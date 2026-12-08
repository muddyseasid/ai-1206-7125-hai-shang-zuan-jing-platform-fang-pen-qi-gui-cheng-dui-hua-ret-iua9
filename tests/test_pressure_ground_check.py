"""Unit tests for pressure_ground_check."""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

from offshore_bop_rag.pressure_ground_check import (
    GroundingCheckError,
    PressureGroundCheckService,
)


ROOT = Path(__file__).resolve().parents[1]


class TestPressureGroundCheck(unittest.TestCase):
    def setUp(self) -> None:
        policy = json.loads((ROOT / "configs" / "offshore_rag_policy.json").read_text(encoding="utf-8"))
        seed = json.loads((ROOT / "configs" / "bop_sop_seed.json").read_text(encoding="utf-8"))
        self.clauses = [c for c in seed["clauses"] if c["status"] == "active"]
        self.grounder = PressureGroundCheckService(policy["grounding"])

    def test_extreme_logits_and_ood_refusal(self) -> None:
        # Extreme +/-500 logits must not overflow or yield NaN/Inf
        rep = self.grounder.shifted_softmax_and_energy([500.0, -500.0, 498.5])
        self.assertTrue(all(math.isfinite(p) for p in rep.probabilities))
        self.assertAlmostEqual(sum(rep.probabilities), 1.0, places=9)
        self.assertTrue(math.isfinite(rep.free_energy))
        self.assertFalse(rep.is_ood)

        # Flat low-evidence logits trigger OOD free-energy refusal
        ood_res = self.grounder.verify_grounding(
            cited_clauses=self.clauses[:2],
            logits=[-0.9, -1.0, -1.1, -1.05],
            acl_denied=False,
        )
        self.assertTrue(ood_res.refused)
        self.assertEqual(ood_res.refusal_reason, "LOW_EVIDENCE_OOD")
        self.assertEqual(ood_res.checklist_sentences, ())

    def test_temperature_calibration_reduces_ece_on_overconfident_logits(self) -> None:
        # Synthetic validation set where uncalibrated T=1.0 is overconfident
        val_samples = [
            ([3.6, 0.2, -0.5], 0),
            ([3.2, 0.5, -0.1], 1),
            ([3.4, 0.3, -0.4], 0),
            ([3.1, 0.4, -0.2], 1),
            ([3.5, 0.1, -0.3], 0),
            ([3.3, 0.2, -0.4], 0),
        ]
        ece_uncal = self.grounder.compute_ece(val_samples, temperature=1.0, num_bins=5)
        ece_cal = self.grounder.compute_ece(val_samples, temperature=2.5, num_bins=5)
        self.assertLess(ece_cal, ece_uncal)

    def test_valid_sentence_grounding_passes_all_checks(self) -> None:
        annular = next(c for c in self.clauses if c["clause_id"] == "SOP-ANN-01-R2")
        res = self.grounder.verify_grounding(
            cited_clauses=[annular],
            logits=[6.5, -1.0],
            proposed_sentences=[
                {
                    "sentence": "环形防喷器须先执行低压试压250psi至350psi并稳压5分钟无压降。",
                    "cited_clause_id": "SOP-ANN-01-R2",
                }
            ],
        )
        self.assertFalse(res.refused)
        self.assertEqual(res.faithfulness_score, 1.0)
        self.assertEqual(res.cited_clause_ids, ("SOP-ANN-01-R2",))

    def test_fabricated_pressure_number_triggers_ungrounded_refusal(self) -> None:
        annular = next(c for c in self.clauses if c["clause_id"] == "SOP-ANN-01-R2")
        res = self.grounder.verify_grounding(
            cited_clauses=[annular],
            logits=[6.5, -1.0],
            proposed_sentences=[
                {
                    "sentence": "环形防喷器低压试压9999psi并稳压30分钟。",
                    "cited_clause_id": "SOP-ANN-01-R2",
                }
            ],
        )
        self.assertTrue(res.refused)
        self.assertEqual(res.refusal_reason, "UNGROUNDED_CLAIM")
        # Unit-aware gate: fabricated pressure AND dwell time are both blocked with their kind.
        sentence = res.checklist_sentences[0]
        self.assertEqual(sentence.reason_code, "PRESSURE_DURATION_MISMATCH")
        mismatched = {(m.value, m.unit, m.kind) for m in sentence.mismatched_measurements}
        self.assertIn(("9999", "psi", "pressure"), mismatched)
        self.assertIn(("30", "分钟", "duration"), mismatched)

    def test_pressure_digit_elsewhere_in_clause_still_blocked(self) -> None:
        # 3500psi is the high-pressure dwell value in the clause; claiming it as the LOW-pressure
        # step must be rejected even though both "3500" and "psi" occur somewhere in the clause.
        annular = next(c for c in self.clauses if c["clause_id"] == "SOP-ANN-01-R2")
        res = self.grounder.verify_grounding(
            cited_clauses=[annular],
            logits=[6.5, -1.0],
            proposed_sentences=[
                {
                    "sentence": "环形防喷器低压试压3500psi并稳压5分钟。",
                    "cited_clause_id": "SOP-ANN-01-R2",
                }
            ],
        )
        self.assertTrue(res.refused)
        self.assertEqual(res.checklist_sentences[0].reason_code, "PRESSURE_DURATION_MISMATCH")

    def test_dwell_time_mismatch_blocked_even_when_pressure_matches(self) -> None:
        # Pressure 250psi exists, but a 9-minute dwell is not in the evidence (real value is 5).
        annular = next(c for c in self.clauses if c["clause_id"] == "SOP-ANN-01-R2")
        res = self.grounder.verify_grounding(
            cited_clauses=[annular],
            logits=[6.5, -1.0],
            proposed_sentences=[
                {
                    "sentence": "环形防喷器低压试压250psi并稳压9分钟。",
                    "cited_clause_id": "SOP-ANN-01-R2",
                }
            ],
        )
        self.assertTrue(res.refused)
        self.assertEqual(res.checklist_sentences[0].reason_code, "PRESSURE_DURATION_MISMATCH")
        self.assertEqual(
            [(m.value, m.kind) for m in res.checklist_sentences[0].mismatched_measurements],
            [("9", "duration")],
        )

    def test_synthesized_sentences_keep_post_semicolon_steps_in_order(self) -> None:
        ram = next(c for c in self.clauses if c["clause_id"] == "SOP-RAM-01-R1")
        items = self.grounder.synthesize_checklist_sentences([ram])
        # The RAM clause separates the pressure sequence from the pre-check confirmation by '；'.
        # Both fragments must survive, in original order, each on its own traceable checklist line.
        excerpts = [it["evidence_excerpt"] for it in items]
        self.assertEqual(len(excerpts), 2)
        self.assertIn("250psi", excerpts[0])
        self.assertIn("10000psi", excerpts[0])
        self.assertTrue(excerpts[1].startswith("试压前确认"))
        self.assertIn("手动锁紧轴", excerpts[1])
        indices = [it["source_fragment_index"] for it in items]
        self.assertEqual(indices, sorted(indices))

        # The full grounding run must issue and expose verbatim, ordered evidence fragments.
        res = self.grounder.verify_grounding(cited_clauses=[ram], logits=[6.5])
        self.assertFalse(res.refused)
        self.assertEqual(res.hold_status, "ISSUED")
        self.assertEqual(len(res.evidence_fragments), 2)
        self.assertEqual(
            [f.fragment_index for f in res.evidence_fragments],
            [0, 1],
        )
        self.assertTrue(res.evidence_fragments[1].excerpt.startswith("试压前确认"))
        kinds = {(m.kind) for f in res.evidence_fragments for m in f.measurements}
        self.assertIn("pressure", kinds)
        self.assertIn("duration", kinds)

    def test_partial_step_coverage_is_held_not_issued_as_full_procedure(self) -> None:
        ram = next(c for c in self.clauses if c["clause_id"] == "SOP-RAM-01-R1")
        # The request requires an additional clause the evidence cannot ground -> sheet is held.
        res = self.grounder.verify_grounding(
            cited_clauses=[ram],
            logits=[6.5],
            required_clause_ids=["SOP-RAM-01-R1", "SOP-MISSING-99"],
        )
        self.assertTrue(res.refused)
        self.assertEqual(res.refusal_reason, "PARTIAL_STEP_COVERAGE_HELD")
        self.assertEqual(res.hold_status, "HELD")
        self.assertLess(res.coverage_ratio, 1.0)
        self.assertIn("SOP-MISSING-99", res.metadata["missing_clause_ids"])

    def test_low_pressure_value_without_evidence_stage_still_accepted(self) -> None:
        # RAM clause states 250-350psi before the word 低压, so evidence carries no stage on those
        # values; an explicit low-pressure claim for 250psi must still be accepted.
        ram = next(c for c in self.clauses if c["clause_id"] == "SOP-RAM-01-R1")
        res = self.grounder.verify_grounding(
            cited_clauses=[ram],
            logits=[6.5],
            proposed_sentences=[
                {
                    "sentence": "半封闸板关闭后须先以低压250psi稳压5分钟。",
                    "cited_clause_id": "SOP-RAM-01-R1",
                }
            ],
        )
        self.assertFalse(res.refused, msg=res.checklist_sentences)

    def test_full_coverage_short_clause_issues_normally(self) -> None:
        annular = next(c for c in self.clauses if c["clause_id"] == "SOP-ANN-01-R2")
        res = self.grounder.verify_grounding(
            cited_clauses=[annular],
            logits=[6.5],
            required_clause_ids=["SOP-ANN-01-R2"],
        )
        self.assertFalse(res.refused)
        self.assertEqual(res.hold_status, "ISSUED")
        self.assertEqual(res.coverage_ratio, 1.0)

    def test_acl_denied_forces_explicit_refusal(self) -> None:
        res = self.grounder.verify_grounding(
            cited_clauses=self.clauses[:1],
            logits=[7.0],
            acl_denied=True,
            acl_reason="ACL_SHEAR_RAM_RESTRICTED",
        )
        self.assertTrue(res.refused)
        self.assertEqual(res.refusal_reason, "ACL_SHEAR_RAM_RESTRICTED")
        self.assertEqual(res.cited_clause_ids, ())

    def test_unknown_citation_id_rejected(self) -> None:
        annular = next(c for c in self.clauses if c["clause_id"] == "SOP-ANN-01-R2")
        res = self.grounder.verify_grounding(
            cited_clauses=[annular],
            logits=[6.5],
            proposed_sentences=[
                {"sentence": "环形防喷器低压250psi稳压5分钟。", "cited_clause_id": "SOP-FAKE-99"}
            ],
        )
        self.assertTrue(res.refused)
        self.assertEqual(res.refusal_reason, "UNGROUNDED_CLAIM")
        self.assertEqual(res.checklist_sentences[0].reason_code, "MISSING_OR_UNKNOWN_CITATION")

    def test_non_finite_logits_and_bad_temperature_raise(self) -> None:
        with self.assertRaises(GroundingCheckError) as ctx:
            self.grounder.shifted_softmax_and_energy([float("nan"), 1.0])
        self.assertEqual(ctx.exception.code, "NON_FINITE_LOGITS")

        with self.assertRaises(GroundingCheckError):
            PressureGroundCheckService({"temperature": 0.0})


if __name__ == "__main__":
    unittest.main()
