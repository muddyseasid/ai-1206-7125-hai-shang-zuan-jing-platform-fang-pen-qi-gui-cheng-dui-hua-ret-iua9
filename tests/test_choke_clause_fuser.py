"""Unit tests for choke_clause_fuser."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from offshore_bop_rag.choke_clause_fuser import ChokeClauseFuserService, ClauseFuserError


ROOT = Path(__file__).resolve().parents[1]


class TestChokeClauseFuser(unittest.TestCase):
    def setUp(self) -> None:
        policy = json.loads((ROOT / "configs" / "offshore_rag_policy.json").read_text(encoding="utf-8"))
        seed = json.loads((ROOT / "configs" / "bop_sop_seed.json").read_text(encoding="utf-8"))
        self.active_clauses = [c for c in seed["clauses"] if c["status"] == "active"]
        self.fuser = ChokeClauseFuserService(policy["retrieval"])

    def test_rrf_retrieves_relevant_annular_clause_top1(self) -> None:
        res = self.fuser.retrieve_single("环形防喷器 5000psi 低压试压稳压5分钟", self.active_clauses, top_k=3)
        self.assertEqual(res.status, "OK")
        self.assertEqual(res.hits[0].clause_id, "SOP-ANN-01-R2")

    def test_rrf_scale_invariance_when_multiplying_one_branch_by_constant(self) -> None:
        bm25_raw = {
            "SOP-ANN-01-R2": 4.2,
            "SOP-RAM-01-R1": 3.1,
            "SOP-CHK-01-R2": 2.4,
            "SOP-GEN-01-R1": 1.2,
        }
        vec_raw = {
            "SOP-ANN-01-R2": 0.65,
            "SOP-RAM-01-R1": 0.88,
            "SOP-CHK-01-R2": 0.42,
            "SOP-GEN-01-R1": 0.15,
        }
        subset = [c for c in self.active_clauses if c["clause_id"] in bm25_raw]
        base = self.fuser.fuse_branch_scores(subset, bm25_raw, vec_raw, top_k=4)

        scaled_bm25 = {k: v * 1000.0 for k, v in bm25_raw.items()}
        after_bm25_scale = self.fuser.fuse_branch_scores(subset, scaled_bm25, vec_raw, top_k=4)
        self.assertEqual([h.clause_id for h in base], [h.clause_id for h in after_bm25_scale])
        self.assertEqual([h.rrf_score for h in base], [h.rrf_score for h in after_bm25_scale])

        scaled_vec = {k: v * 500.0 for k, v in vec_raw.items()}
        after_vec_scale = self.fuser.fuse_branch_scores(subset, bm25_raw, scaled_vec, top_k=4)
        self.assertEqual([h.clause_id for h in base], [h.clause_id for h in after_vec_scale])

    def test_batch_invariance_with_padding(self) -> None:
        short_q = "节流管汇正反向试压"
        padded_short = short_q + (" <PAD>" * 30)
        long_q = (
            "全封剪切闸板 15000psi 空井低压试压 储能器液压 3000psi 管柱接头避让 "
            + " ".join(["防喷器试压记录"] * 20)
        )
        single = self.fuser.retrieve_single(short_q, self.active_clauses, top_k=4)
        batch = self.fuser.retrieve_batch([padded_short, long_q], self.active_clauses, top_k=4)

        self.assertEqual(batch.batch_size, 2)
        batched_first = batch.results[0]
        self.assertEqual([h.clause_id for h in single.hits], [h.clause_id for h in batched_first.hits])
        for h_single, h_batch in zip(single.hits, batched_first.hits):
            self.assertAlmostEqual(h_single.bm25_score, h_batch.bm25_score, places=12)
            self.assertAlmostEqual(h_single.vector_cosine, h_batch.vector_cosine, places=12)
            self.assertAlmostEqual(h_single.rrf_score, h_batch.rrf_score, places=12)

    def test_empty_clause_pool_returns_explicit_status(self) -> None:
        res = self.fuser.retrieve_single("环形防喷器试压", [], top_k=3)
        self.assertEqual(res.status, "EMPTY_CLAUSE_POOL")
        self.assertEqual(res.pool_size, 0)
        self.assertEqual(res.hits, ())

    def test_padding_tokens_excluded_from_tokenization(self) -> None:
        toks_clean = self.fuser.tokenize_for_retrieval("半封闸板 10000psi")
        toks_padded = self.fuser.tokenize_for_retrieval("半封闸板 10000psi <PAD> <PAD> <PAD>")
        self.assertEqual(toks_clean, toks_padded)

    def test_deterministic_tie_breaking_on_equal_scores(self) -> None:
        zero_scores = {c["clause_id"]: 0.0 for c in self.active_clauses}
        res1 = self.fuser.fuse_branch_scores(self.active_clauses, zero_scores, zero_scores, top_k=6)
        res2 = self.fuser.fuse_branch_scores(list(reversed(self.active_clauses)), zero_scores, zero_scores, top_k=6)
        self.assertEqual([h.clause_id for h in res1], [h.clause_id for h in res2])

    def test_invalid_batch_or_config_raises_error(self) -> None:
        with self.assertRaises(ClauseFuserError) as ctx:
            self.fuser.retrieve_batch([], self.active_clauses)
        self.assertEqual(ctx.exception.code, "EMPTY_BATCH")

        with self.assertRaises(ClauseFuserError):
            ChokeClauseFuserService({"rrf_k": 0})


if __name__ == "__main__":
    unittest.main()
