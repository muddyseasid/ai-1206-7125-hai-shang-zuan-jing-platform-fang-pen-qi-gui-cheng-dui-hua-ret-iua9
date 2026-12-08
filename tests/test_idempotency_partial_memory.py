"""Integration tests for idempotent retries, partial-step hold decisions, and long-clause memory."""

from __future__ import annotations

import json
import tempfile
import threading
import tracemalloc
import unittest
from pathlib import Path

from offshore_bop_rag.bop_coordinator import OffshoreBopCoordinator
from offshore_bop_rag.choke_clause_fuser import ChokeClauseFuserService
from offshore_bop_rag.offshore_wal_db import OffshoreWalDatabase
from offshore_bop_rag.rig_cite_ledger import (
    IdempotencyConflictError,
    RigCiteLedgerService,
)


ROOT = Path(__file__).resolve().parents[1]


class TestIdempotentRetry(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "idem.sqlite"
        self.coord = OffshoreBopCoordinator(
            db_path=self.db_path,
            policy_path=ROOT / "configs" / "offshore_rag_policy.json",
            seed_path=ROOT / "configs" / "bop_sop_seed.json",
            ledger_export_path=Path(self.tmp.name) / "ledger.json",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_retry_same_request_id_replays_verdict_without_new_ledger_row(self) -> None:
        kwargs = dict(
            role="IWCF一级监督",
            turns=["半封闸板10000psi试压前需要核对哪些钻杆与锁紧轴要求？"],
        )
        first = self.coord.ask_dialog(request_id="REQ-001", **kwargs)
        second = self.coord.ask_dialog(request_id="REQ-001", **kwargs)

        self.assertFalse(first["idempotent_replay"])
        self.assertTrue(second["idempotent_replay"])
        # Same sheet content and the same single ledger entry, no second verification conclusion.
        self.assertEqual(
            first["ledger_entry"]["entry_id"],
            second["ledger_entry"]["entry_id"],
        )
        self.assertEqual(
            first["ledger_entry"]["seq_no"],
            second["ledger_entry"]["seq_no"],
        )
        self.assertEqual(
            [s["sentence"] for s in first["grounding"]["checklist_sentences"]],
            [s["sentence"] for s in second["grounding"]["checklist_sentences"]],
        )
        chain = self.coord.ledger.verify_chain()
        self.assertEqual(chain.entry_count, 1)
        self.assertEqual(chain.checklist_count, 1)
        self.assertTrue(chain.valid)

    def test_distinct_request_ids_append_distinct_entries(self) -> None:
        kwargs = dict(
            role="IWCF一级监督",
            turns=["环形防喷器5000psi低压试压稳压几分钟？"],
        )
        r1 = self.coord.ask_dialog(request_id="REQ-A", **kwargs)
        r2 = self.coord.ask_dialog(request_id="REQ-B", **kwargs)
        self.assertNotEqual(r1["ledger_entry"]["seq_no"], r2["ledger_entry"]["seq_no"])
        self.assertEqual(self.coord.ledger.verify_chain().entry_count, 2)

    def test_concurrent_retries_collapse_to_single_verdict(self) -> None:
        results: list[dict] = []
        errors: list[Exception] = []
        barrier = threading.Barrier(6)

        def worker() -> None:
            try:
                barrier.wait()
                res = self.coord.ask_dialog(
                    request_id="REQ-CONCURRENT",
                    role="IWCF一级监督",
                    turns=["节流管汇与压井管汇上游平板阀正反向密封试压标准是多少？"],
                )
                results.append(res)
            except Exception as exc:  # pragma: no cover - surfaced via assertion below
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 6)
        seq_nos = {r["ledger_entry"]["seq_no"] for r in results}
        self.assertEqual(seq_nos, {results[0]["ledger_entry"]["seq_no"]})
        self.assertEqual(self.coord.ledger.verify_chain().entry_count, 1)

    def test_request_id_reused_for_different_verdict_raises_conflict(self) -> None:
        db = OffshoreWalDatabase(Path(self.tmp.name) / "raw.sqlite")
        ledger = RigCiteLedgerService(db, config_hash="h1")
        ledger.append_entry_idempotent(
            request_id="DUP-1",
            verdict_type="CHECKLIST_ISSUED",
            role_code="iwcf_l1_supervisor",
            payload={"ok": True},
            response_snapshot={"grounding": {"refused": False}},
        )
        with self.assertRaises(IdempotencyConflictError) as ctx:
            ledger.append_entry_idempotent(
                request_id="DUP-1",
                verdict_type="ACL_DENIED",
                role_code="iwcf_l1_supervisor",
                payload={"ok": False},
                response_snapshot={"grounding": {"refused": True}},
            )
        self.assertEqual(ctx.exception.code, "IDEMPOTENCY_KEY_CONFLICT")
        # The conflicting attempt must not have appended anything.
        self.assertEqual(ledger.verify_chain().entry_count, 1)

    def test_replay_returns_full_evidence_checklist_identical_to_original(self) -> None:
        kwargs = dict(
            role="IWCF一级监督",
            turns=["半封闸板10000psi试压前需要核对哪些钻杆与锁紧轴要求？"],
        )
        first = self.coord.ask_dialog(request_id="REQ-EVID", **kwargs)
        second = self.coord.ask_dialog(request_id="REQ-EVID", **kwargs)
        self.assertEqual(
            first["grounding"]["evidence_fragments"],
            second["grounding"]["evidence_fragments"],
        )


class TestPartialStepHoldDecision(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.coord = OffshoreBopCoordinator(
            db_path=Path(self.tmp.name) / "partial.sqlite",
            policy_path=ROOT / "configs" / "offshore_rag_policy.json",
            seed_path=ROOT / "configs" / "bop_sop_seed.json",
            ledger_export_path=Path(self.tmp.name) / "ledger.json",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_uncontroversial_short_clause_query_still_issues(self) -> None:
        res = self.coord.ask_dialog(
            role="IWCF一级监督",
            turns=["环形防喷器5000psi低压试压稳压几分钟？"],
        )
        self.assertFalse(res["grounding"]["refused"])
        self.assertEqual(res["grounding"]["hold_status"], "ISSUED")
        self.assertEqual(res["grounding"]["coverage_ratio"], 1.0)

    def test_post_semicolon_precheck_is_preserved_on_issued_sheet(self) -> None:
        res = self.coord.ask_dialog(
            role="IWCF一级监督",
            turns=["半封闸板10000psi试压前需要核对哪些钻杆与锁紧轴要求？"],
        )
        self.assertFalse(res["grounding"]["refused"])
        excerpts = [f["excerpt"] for f in res["grounding"]["evidence_fragments"]]
        # The post-semicolon pre-confirmation must be present and ordered after the pressure steps.
        self.assertTrue(any(e.startswith("试压前确认") for e in excerpts))
        pressure_excerpt = next(e for e in excerpts if "10000psi" in e)
        precheck_excerpt = next(e for e in excerpts if e.startswith("试压前确认"))
        self.assertLess(excerpts.index(pressure_excerpt), excerpts.index(precheck_excerpt))


class TestLongClauseMemory(unittest.TestCase):
    def setUp(self) -> None:
        policy = json.loads((ROOT / "configs" / "offshore_rag_policy.json").read_text(encoding="utf-8"))
        self.fuser = ChokeClauseFuserService(policy["retrieval"])

    def _make_corpus(self, repeat: int) -> list[dict]:
        # A single long clause whose length grows linearly with ``repeat``; vocabulary is fixed so
        # distinct-token memory stays bounded while raw text length doubles. Built via str
        # multiplication so the test itself does not allocate an O(n) token list.
        unit = "半封闸板 10000psi 低压 250psi 稳压 5分钟 锁紧 核验 巡检 "
        long_text = unit * repeat
        return [
            {
                "clause_id": f"LONG-{i}",
                "title": "长条款压测",
                "text": long_text,
                "scope": "pipe_ram_test",
                "equipment": "pipe_ram",
            }
            for i in range(8)
        ]

    def test_doubling_clause_length_does_not_double_peak_memory(self) -> None:
        small = self._make_corpus(500)
        large = self._make_corpus(1000)  # 2x the text length / token frequency
        xlarge = self._make_corpus(2000)  # another 2x to confirm the bound holds at scale

        def peak_for(corpus: list[dict]) -> int:
            tracemalloc.start()
            self.fuser.retrieve_single("半封闸板10000psi低压稳压", corpus, top_k=4)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return peak

        peak_small = peak_for(small)
        peak_large = peak_for(large)
        peak_xlarge = peak_for(xlarge)

        # Doubling input length must not double preparation-phase peak memory. The bounded hashed
        # vocabulary makes growth strongly sub-linear; allow headroom only for unavoidable O(input)
        # string buffers, but reject the old O(n) duplicated-expansion behavior.
        self.assertLess(peak_large, peak_small * 1.5, msg=(peak_small, peak_large))
        self.assertLess(peak_xlarge, peak_large * 1.5, msg=(peak_large, peak_xlarge))


if __name__ == "__main__":
    unittest.main()
