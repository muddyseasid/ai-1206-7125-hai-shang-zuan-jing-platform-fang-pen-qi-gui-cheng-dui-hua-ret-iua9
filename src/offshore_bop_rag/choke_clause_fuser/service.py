"""Heterogeneous BM25 + vector cosine RRF fuser with strict batch invariance."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter
from typing import Any, Sequence

from offshore_bop_rag.choke_clause_fuser.contracts import (
    BatchRetrievalResult,
    ClauseFuserError,
    FusedClauseHit,
    SingleRetrievalResult,
)


_WORD_RE = re.compile(r"[a-z0-9_]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


class ChokeClauseFuserService:
    """Fuses BM25 lexical and hashed-vector cosine branches via scale-invariant RRF."""

    def __init__(self, retrieval_cfg: dict[str, Any]) -> None:
        self.rrf_k = int(retrieval_cfg.get("rrf_k", 60))
        self.bm25_k1 = float(retrieval_cfg.get("bm25_k1", 1.5))
        self.bm25_b = float(retrieval_cfg.get("bm25_b", 0.75))
        self.bm25_weight = float(retrieval_cfg.get("bm25_weight", 1.0))
        self.vector_weight = float(retrieval_cfg.get("vector_weight", 1.0))
        self.vector_dim = int(retrieval_cfg.get("vector_dim", 64))
        self.default_top_k = int(retrieval_cfg.get("default_top_k", 4))
        if self.rrf_k <= 0 or self.vector_dim <= 0:
            raise ClauseFuserError("INVALID_CONFIG", "rrf_k and vector_dim must be positive")

    def tokenize_for_retrieval(
        self, text: str, padding_token: str = "<PAD>"
    ) -> list[str]:
        """Extract masked lexical tokens, stripping padding tokens and normalizing case."""
        if not text:
            return []
        cleaned = text.replace(padding_token, " ")
        cleaned = unicodedata.normalize("NFKC", cleaned).lower()
        tokens: list[str] = []
        for match in _WORD_RE.finditer(cleaned):
            tok = match.group(0)
            if tok != "pad":
                tokens.append(tok)
        for match in _CJK_RE.finditer(cleaned):
            seg = match.group(0)
            if len(seg) == 1:
                tokens.append(seg)
            else:
                for i in range(len(seg) - 1):
                    tokens.append(seg[i : i + 2])
        return tokens

    def _embed_tokens(self, tokens: Sequence[str], idf_map: dict[str, float]) -> list[float]:
        """Compute deterministic L2-normalized signed feature-hashed vector."""
        vec = [0.0] * self.vector_dim
        if not tokens:
            return vec
        counts = Counter(tokens)
        for tok, tf in counts.items():
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.vector_dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            weight = (1.0 + math.log(tf)) * idf_map.get(tok, 1.0)
            vec[idx] += sign * weight
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 1e-12:
            return [v / norm for v in vec]
        return vec

    def _cosine_similarity(self, vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
        return sum(a * b for a, b in zip(vec_a, vec_b))

    def _prepare_corpus_stats(
        self, clauses: Sequence[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[Counter[str]], dict[str, float], float, list[list[float]]]:
        """Compute fixed per-pool document tokens, IDF, avgdl, and document vectors."""
        docs: list[dict[str, Any]] = [dict(c) for c in clauses]
        doc_tfs: list[Counter[str]] = []
        df: Counter[str] = Counter()
        total_len = 0

        for doc in docs:
            combined = f"{doc.get('title', '')} {doc.get('text', '')} {doc.get('equipment', '')} {doc.get('scope', '')}"
            toks = self.tokenize_for_retrieval(combined)
            tf = Counter(toks)
            doc_tfs.append(tf)
            total_len += len(toks)
            for term in tf:
                df[term] += 1

        n_docs = len(docs)
        avgdl = (total_len / n_docs) if n_docs > 0 else 1.0
        idf_map: dict[str, float] = {}
        for term, freq in df.items():
            idf_map[term] = math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))

        doc_vecs = [self._embed_tokens(list(tf.elements()), idf_map) for tf in doc_tfs]
        return docs, doc_tfs, idf_map, avgdl, doc_vecs

    def fuse_branch_scores(
        self,
        clauses: Sequence[dict[str, Any]],
        bm25_scores: dict[str, float],
        vector_scores: dict[str, float],
        top_k: int | None = None,
    ) -> list[FusedClauseHit]:
        """Fuse pre-computed BM25 and cosine scores via scale-invariant Reciprocal Rank Fusion."""
        if not clauses:
            return []
        by_id = {str(c["clause_id"]): c for c in clauses}
        ids = sorted(by_id)

        bm25_ordered = sorted(ids, key=lambda cid: (-float(bm25_scores.get(cid, 0.0)), cid))
        vec_ordered = sorted(ids, key=lambda cid: (-float(vector_scores.get(cid, 0.0)), cid))

        bm25_ranks = {cid: rank for rank, cid in enumerate(bm25_ordered, start=1)}
        vec_ranks = {cid: rank for rank, cid in enumerate(vec_ordered, start=1)}

        fused: list[FusedClauseHit] = []
        for cid in ids:
            doc = by_id[cid]
            r_b = bm25_ranks[cid]
            r_v = vec_ranks[cid]
            rrf = (self.bm25_weight / (self.rrf_k + r_b)) + (self.vector_weight / (self.rrf_k + r_v))
            fused.append(
                FusedClauseHit(
                    clause_id=cid,
                    title=str(doc.get("title", "")),
                    text=str(doc.get("text", "")),
                    scope=str(doc.get("scope", "")),
                    equipment=str(doc.get("equipment", "")),
                    bm25_score=float(bm25_scores.get(cid, 0.0)),
                    vector_cosine=float(vector_scores.get(cid, 0.0)),
                    bm25_rank=r_b,
                    vector_rank=r_v,
                    rrf_score=rrf,
                )
            )

        fused.sort(key=lambda hit: (-hit.rrf_score, hit.clause_id))
        k_limit = self.default_top_k if top_k is None else max(1, int(top_k))
        return fused[:k_limit]

    def _score_single_against_prepared(
        self,
        query_text: str,
        docs: list[dict[str, Any]],
        doc_tfs: list[Counter[str]],
        idf_map: dict[str, float],
        avgdl: float,
        doc_vecs: list[list[float]],
        top_k: int | None = None,
        padding_token: str = "<PAD>",
    ) -> SingleRetrievalResult:
        if not docs:
            return SingleRetrievalResult(
                query_text=query_text,
                pool_size=0,
                hits=(),
                all_logits=(),
                status="EMPTY_CLAUSE_POOL",
            )

        q_tokens = self.tokenize_for_retrieval(query_text, padding_token=padding_token)
        q_vec = self._embed_tokens(q_tokens, idf_map)
        q_unique = set(q_tokens)

        bm25_scores: dict[str, float] = {}
        vector_scores: dict[str, float] = {}

        for doc, tf, d_vec in zip(docs, doc_tfs, doc_vecs):
            cid = str(doc["clause_id"])
            doc_len = sum(tf.values())
            bm25 = 0.0
            for term in q_unique:
                freq = tf.get(term, 0)
                if freq <= 0:
                    continue
                idf = idf_map.get(term, 0.0)
                denom = freq + self.bm25_k1 * (1.0 - self.bm25_b + self.bm25_b * (doc_len / max(avgdl, 1e-9)))
                bm25 += idf * ((freq * (self.bm25_k1 + 1.0)) / max(denom, 1e-9))
            bm25_scores[cid] = bm25
            vector_scores[cid] = self._cosine_similarity(q_vec, d_vec)

        hits = self.fuse_branch_scores(docs, bm25_scores, vector_scores, top_k=top_k)
        # Produce deterministic evidence logits for downstream calibration from bounded branch signals
        logits = tuple(
            (bm25_scores[h.clause_id] * 1.15) + (vector_scores[h.clause_id] * 4.5) - 1.2
            for h in hits
        )
        return SingleRetrievalResult(
            query_text=query_text,
            pool_size=len(docs),
            hits=tuple(hits),
            all_logits=logits,
            status="OK",
        )

    def retrieve_single(
        self,
        query_text: str,
        clauses: Sequence[dict[str, Any]],
        top_k: int | None = None,
        padding_token: str = "<PAD>",
    ) -> SingleRetrievalResult:
        """Retrieve ranked clauses for a single query."""
        if not isinstance(query_text, str):
            raise ClauseFuserError("INVALID_QUERY", "query_text must be a string")
        docs, doc_tfs, idf_map, avgdl, doc_vecs = self._prepare_corpus_stats(clauses)
        return self._score_single_against_prepared(
            query_text=query_text,
            docs=docs,
            doc_tfs=doc_tfs,
            idf_map=idf_map,
            avgdl=avgdl,
            doc_vecs=doc_vecs,
            top_k=top_k,
            padding_token=padding_token,
        )

    def retrieve_batch(
        self,
        queries: Sequence[str],
        clauses: Sequence[dict[str, Any]],
        top_k: int | None = None,
        padding_token: str = "<PAD>",
    ) -> BatchRetrievalResult:
        """Score a mixed-length padded batch with zero cross-sample statistical coupling."""
        if not queries:
            raise ClauseFuserError("EMPTY_BATCH", "queries sequence cannot be empty")
        docs, doc_tfs, idf_map, avgdl, doc_vecs = self._prepare_corpus_stats(clauses)
        results = tuple(
            self._score_single_against_prepared(
                query_text=q,
                docs=docs,
                doc_tfs=doc_tfs,
                idf_map=idf_map,
                avgdl=avgdl,
                doc_vecs=doc_vecs,
                top_k=top_k,
                padding_token=padding_token,
            )
            for q in queries
        )
        return BatchRetrievalResult(
            results=results,
            batch_size=len(results),
            stats={"pool_size": len(docs), "padding_token": padding_token},
        )
