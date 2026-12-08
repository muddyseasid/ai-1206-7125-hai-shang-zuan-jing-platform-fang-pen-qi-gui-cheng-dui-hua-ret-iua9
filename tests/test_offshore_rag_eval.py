"""Unit tests for offshore_rag_eval."""

from __future__ import annotations

import unittest

from offshore_bop_rag.offshore_rag_eval import (
    EvalCaseInput,
    OffshoreRagEvalService,
    RagEvalError,
)


class TestOffshoreRagEval(unittest.TestCase):
    def setUp(self) -> None:
        self.evaluator = OffshoreRagEvalService()

    def test_recall_mrr_and_faithfulness_on_normal_cases(self) -> None:
        records = [
            {
                "case": EvalCaseInput(
                    case_id="C1",
                    role="iwcf_l1_supervisor",
                    cert_valid=True,
                    as_of_utc="2026-06-15T08:00:00Z",
                    turns=("环形防喷器低压试压",),
                    relevant_clause_ids=("SOP-ANN-01-R2",),
                    expected_refusal=False,
                ),
                "retrieved_ids": ["SOP-ANN-01-R2", "SOP-RAM-01-R1"],
                "permitted_pool_size": 6,
                "refused": False,
                "faithfulness_score": 1.0,
            },
            {
                "case": EvalCaseInput(
                    case_id="C2",
                    role="l2_driller",
                    cert_valid=True,
                    as_of_utc="2026-06-15T08:00:00Z",
                    turns=("半封闸板试压",),
                    relevant_clause_ids=("SOP-RAM-01-R1",),
                    expected_refusal=False,
                ),
                "retrieved_ids": ["SOP-CHK-01-R2", "SOP-RAM-01-R1"],
                "permitted_pool_size": 4,
                "refused": False,
                "faithfulness_score": 1.0,
            },
        ]
        rep = self.evaluator.evaluate_records(records, k=3)
        self.assertEqual(rep.status, "OK")
        self.assertAlmostEqual(rep.mean_recall_at_k or 0.0, 1.0, places=6)
        self.assertAlmostEqual(rep.mean_mrr or 0.0, 0.75, places=6)
        self.assertAlmostEqual(rep.mean_citation_faithfulness or 0.0, 1.0, places=6)

    def test_empty_relevant_and_acl_empty_separation(self) -> None:
        records = [
            {
                "case": EvalCaseInput(
                    case_id="C-NORM",
                    role="iwcf_l1_supervisor",
                    cert_valid=True,
                    as_of_utc="2026-06-15T08:00:00Z",
                    turns=("环形防喷器",),
                    relevant_clause_ids=("SOP-ANN-01-R2",),
                    expected_refusal=False,
                ),
                "retrieved_ids": ["SOP-ANN-01-R2"],
                "permitted_pool_size": 6,
                "refused": False,
                "faithfulness_score": 1.0,
            },
            {
                "case": EvalCaseInput(
                    case_id="C-ACL-EMPTY",
                    role="deck_trainee",
                    cert_valid=False,
                    as_of_utc="2026-06-15T08:00:00Z",
                    turns=("剪切闸板",),
                    relevant_clause_ids=("SOP-BSR-01-R2",),
                    expected_refusal=True,
                ),
                "retrieved_ids": [],
                "permitted_pool_size": 0,
                "refused": True,
                "faithfulness_score": 0.0,
            },
            {
                "case": EvalCaseInput(
                    case_id="C-EMPTY-REL",
                    role="iwcf_l1_supervisor",
                    cert_valid=True,
                    as_of_utc="2026-06-15T08:00:00Z",
                    turns=("直升机灯",),
                    relevant_clause_ids=(),
                    expected_refusal=True,
                ),
                "retrieved_ids": [],
                "permitted_pool_size": 6,
                "refused": True,
                "faithfulness_score": 0.0,
            },
        ]
        rep = self.evaluator.evaluate_records(records, k=3)
        self.assertEqual(rep.normal_evaluated_count, 1)
        self.assertEqual(rep.acl_empty_pool_count, 1)
        self.assertEqual(rep.empty_relevant_count, 1)
        self.assertAlmostEqual(rep.mean_recall_at_k or 0.0, 1.0, places=6)
        self.assertAlmostEqual(rep.refusal_accuracy, 1.0, places=6)
        self.assertEqual(rep.outcomes[1].bucket, "ACL_EMPTY_POOL")
        self.assertIsNone(rep.outcomes[1].recall_at_k)
        self.assertEqual(rep.outcomes[2].bucket, "NO_RELEVANT_GROUND_TRUTH")
        self.assertIsNone(rep.outcomes[2].recall_at_k)

    def test_only_acl_empty_cases_avoids_zero_division(self) -> None:
        records = [
            {
                "case": {
                    "case_id": "ACL-ONLY",
                    "role": "deck_trainee",
                    "cert_valid": False,
                    "turns": ["BOP"],
                    "relevant_clause_ids": ["SOP-ANN-01-R2"],
                    "expected_refusal": True,
                },
                "retrieved_ids": [],
                "permitted_pool_size": 0,
                "refused": True,
                "faithfulness_score": 0.0,
            }
        ]
        rep = self.evaluator.evaluate_records(records, k=3)
        self.assertEqual(rep.status, "ACL_ONLY_SLICE")
        self.assertIsNone(rep.mean_recall_at_k)
        self.assertIsNone(rep.mean_mrr)
        self.assertEqual(rep.refusal_accuracy, 1.0)

    def test_only_empty_relevant_cases_returns_explicit_status(self) -> None:
        records = [
            {
                "case": {
                    "case_id": "OOD-ONLY",
                    "role": "iwcf_l1_supervisor",
                    "cert_valid": True,
                    "turns": ["天气预报"],
                    "relevant_clause_ids": [],
                    "expected_refusal": True,
                },
                "retrieved_ids": [],
                "permitted_pool_size": 5,
                "refused": True,
                "faithfulness_score": 0.0,
            }
        ]
        rep = self.evaluator.evaluate_records(records, k=3)
        self.assertEqual(rep.status, "NO_RELEVANT_SLICE")
        self.assertIsNone(rep.mean_recall_at_k)

    def test_empty_records_list_returns_empty_eval_slice(self) -> None:
        rep = self.evaluator.evaluate_records([], k=3)
        self.assertEqual(rep.status, "EMPTY_EVAL_SLICE")
        self.assertEqual(rep.total_cases, 0)
        self.assertIsNone(rep.mean_recall_at_k)

    def test_evaluate_suite_invokes_pipeline_runner(self) -> None:
        cases = [
            {
                "case_id": "RUN-1",
                "role": "iwcf_l1_supervisor",
                "cert_valid": True,
                "turns": ["环形防喷器"],
                "relevant_clause_ids": ["SOP-ANN-01-R2"],
                "expected_refusal": False,
            }
        ]
        rep = self.evaluator.evaluate_suite(
            cases=cases,
            pipeline_runner=lambda c: {
                "retrieved_ids": ["SOP-ANN-01-R2"],
                "permitted_pool_size": 5,
                "refused": False,
                "faithfulness_score": 1.0,
            },
            k=2,
        )
        self.assertEqual(rep.status, "OK")
        self.assertEqual(rep.mean_recall_at_k, 1.0)

    def test_invalid_k_or_missing_turns_raises_error(self) -> None:
        with self.assertRaises(RagEvalError) as ctx:
            self.evaluator.evaluate_records([], k=0)
        self.assertEqual(ctx.exception.code, "INVALID_K")

        with self.assertRaises(RagEvalError):
            self.evaluator.parse_case({"case_id": "BAD", "turns": []})


if __name__ == "__main__":
    unittest.main()
