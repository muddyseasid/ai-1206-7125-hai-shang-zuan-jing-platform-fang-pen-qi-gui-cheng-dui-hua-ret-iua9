"""Offline RAG evaluator distinguishing empty ground-truth sets from ACL-pruned empty pools."""

from __future__ import annotations

from typing import Any, Callable, Sequence

from offshore_bop_rag.offshore_rag_eval.contracts import (
    CaseEvalOutcome,
    EvalCaseInput,
    OfflineEvalReport,
    RagEvalError,
)


class OffshoreRagEvalService:
    """Computes Recall@k, MRR, and citation faithfulness without zero-division or inflated zeros."""

    def parse_case(self, raw: EvalCaseInput | dict[str, Any]) -> EvalCaseInput:
        if isinstance(raw, EvalCaseInput):
            return raw
        if not isinstance(raw, dict):
            raise RagEvalError("INVALID_CASE", "Eval case must be a dict or EvalCaseInput")
        turns_raw = raw.get("turns") or []
        if not turns_raw:
            raise RagEvalError("EMPTY_CASE_TURNS", f"Case {raw.get('case_id')} missing turns")
        return EvalCaseInput(
            case_id=str(raw["case_id"]),
            role=str(raw.get("role", "iwcf_l1_supervisor")),
            cert_valid=bool(raw.get("cert_valid", True)),
            as_of_utc=str(raw.get("as_of_utc", "2026-06-15T08:00:00Z")),
            turns=tuple(str(t) for t in turns_raw),
            relevant_clause_ids=tuple(str(c) for c in raw.get("relevant_clause_ids", ())),
            expected_refusal=bool(raw.get("expected_refusal", False)),
        )

    def score_case_prediction(
        self,
        case: EvalCaseInput,
        retrieved_ids: Sequence[str],
        permitted_pool_size: int,
        refused: bool,
        faithfulness_score: float | None,
        k: int,
    ) -> CaseEvalOutcome:
        """Evaluate one case while separating empty relevant sets and ACL-empty pools."""
        if k <= 0:
            raise RagEvalError("INVALID_K", "Evaluation cutoff k must be positive")

        top_k_ids = tuple(str(cid) for cid in list(retrieved_ids)[:k])
        relevant_set = set(case.relevant_clause_ids)
        refusal_matched = bool(refused) == bool(case.expected_refusal)

        if not relevant_set:
            return CaseEvalOutcome(
                case_id=case.case_id,
                bucket="NO_RELEVANT_GROUND_TRUTH",
                permitted_pool_size=permitted_pool_size,
                relevant_count=0,
                retrieved_ids=top_k_ids,
                recall_at_k=None,
                reciprocal_rank=None,
                faithfulness_score=None,
                refused=refused,
                expected_refusal=case.expected_refusal,
                refusal_matched=refusal_matched,
            )

        if permitted_pool_size <= 0:
            return CaseEvalOutcome(
                case_id=case.case_id,
                bucket="ACL_EMPTY_POOL",
                permitted_pool_size=0,
                relevant_count=len(relevant_set),
                retrieved_ids=top_k_ids,
                recall_at_k=None,
                reciprocal_rank=None,
                faithfulness_score=None,
                refused=refused,
                expected_refusal=case.expected_refusal,
                refusal_matched=refusal_matched,
            )

        hits = sum(1 for cid in top_k_ids if cid in relevant_set)
        recall = hits / len(relevant_set)
        rr = 0.0
        for rank, cid in enumerate(top_k_ids, start=1):
            if cid in relevant_set:
                rr = 1.0 / rank
                break

        faith = None if refused else (0.0 if faithfulness_score is None else float(faithfulness_score))
        return CaseEvalOutcome(
            case_id=case.case_id,
            bucket="NORMAL_EVALUATED",
            permitted_pool_size=permitted_pool_size,
            relevant_count=len(relevant_set),
            retrieved_ids=top_k_ids,
            recall_at_k=recall,
            reciprocal_rank=rr,
            faithfulness_score=faith,
            refused=refused,
            expected_refusal=case.expected_refusal,
            refusal_matched=refusal_matched,
        )

    def evaluate_records(
        self,
        records: Sequence[dict[str, Any]],
        k: int = 3,
        eval_suite_id: str = "OFFSHORE-BOP-EVAL",
    ) -> OfflineEvalReport:
        """Aggregate pre-run prediction records into an empty-safe offline eval report."""
        if k <= 0:
            raise RagEvalError("INVALID_K", "Evaluation cutoff k must be positive")
        if not records:
            return OfflineEvalReport(
                eval_suite_id=eval_suite_id,
                k=k,
                status="EMPTY_EVAL_SLICE",
                total_cases=0,
                normal_evaluated_count=0,
                acl_empty_pool_count=0,
                empty_relevant_count=0,
                mean_recall_at_k=None,
                mean_mrr=None,
                mean_citation_faithfulness=None,
                refusal_accuracy=0.0,
                outcomes=(),
            )

        outcomes: list[CaseEvalOutcome] = []
        for rec in records:
            case = self.parse_case(rec["case"])
            outcome = self.score_case_prediction(
                case=case,
                retrieved_ids=rec.get("retrieved_ids", ()),
                permitted_pool_size=int(rec.get("permitted_pool_size", 0)),
                refused=bool(rec.get("refused", False)),
                faithfulness_score=rec.get("faithfulness_score"),
                k=k,
            )
            outcomes.append(outcome)

        normal = [o for o in outcomes if o.bucket == "NORMAL_EVALUATED"]
        acl_empty = [o for o in outcomes if o.bucket == "ACL_EMPTY_POOL"]
        empty_rel = [o for o in outcomes if o.bucket == "NO_RELEVANT_GROUND_TRUTH"]

        mean_recall = (
            sum(o.recall_at_k for o in normal if o.recall_at_k is not None) / len(normal)
            if normal
            else None
        )
        mean_mrr = (
            sum(o.reciprocal_rank for o in normal if o.reciprocal_rank is not None) / len(normal)
            if normal
            else None
        )
        faith_vals = [o.faithfulness_score for o in normal if o.faithfulness_score is not None]
        mean_faith = (sum(faith_vals) / len(faith_vals)) if faith_vals else None
        refusal_acc = sum(1 for o in outcomes if o.refusal_matched) / len(outcomes)

        if normal:
            status = "OK"
        elif acl_empty and not empty_rel:
            status = "ACL_ONLY_SLICE"
        elif empty_rel and not acl_empty:
            status = "NO_RELEVANT_SLICE"
        else:
            status = "NO_NORMAL_CASES"

        return OfflineEvalReport(
            eval_suite_id=eval_suite_id,
            k=k,
            status=status,
            total_cases=len(outcomes),
            normal_evaluated_count=len(normal),
            acl_empty_pool_count=len(acl_empty),
            empty_relevant_count=len(empty_rel),
            mean_recall_at_k=mean_recall,
            mean_mrr=mean_mrr,
            mean_citation_faithfulness=mean_faith,
            refusal_accuracy=refusal_acc,
            outcomes=tuple(outcomes),
        )

    def evaluate_suite(
        self,
        cases: Sequence[EvalCaseInput | dict[str, Any]],
        pipeline_runner: Callable[[EvalCaseInput], dict[str, Any]],
        k: int = 3,
        eval_suite_id: str = "OFFSHORE-BOP-EVAL",
    ) -> OfflineEvalReport:
        """Run pipeline_runner on each case and compile bucket-separated evaluation metrics."""
        records: list[dict[str, Any]] = []
        for raw_case in cases:
            case = self.parse_case(raw_case)
            pred = pipeline_runner(case)
            records.append(
                {
                    "case": case,
                    "retrieved_ids": pred.get("retrieved_ids", ()),
                    "permitted_pool_size": pred.get("permitted_pool_size", 0),
                    "refused": pred.get("refused", False),
                    "faithfulness_score": pred.get("faithfulness_score"),
                }
            )
        return self.evaluate_records(records, k=k, eval_suite_id=eval_suite_id)
