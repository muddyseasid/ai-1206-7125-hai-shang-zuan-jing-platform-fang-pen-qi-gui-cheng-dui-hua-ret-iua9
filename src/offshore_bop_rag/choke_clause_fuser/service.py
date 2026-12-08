"""Heterogeneous BM25 + vector cosine RRF fuser with strict batch invariance."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from typing import Any, Sequence

from offshore_bop_rag.choke_clause_fuser.contracts import (
    BatchRetrievalResult,
    ClauseFuserError,
    FusedClauseHit,
    SingleRetrievalResult,
)


_WORD_RE = re.compile(r"[a-z0-9_]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_NONSPACE_RE = re.compile(r"\S+")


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
        # Bounded hashed vocabulary: term-frequency and document-frequency tables are fixed-size
        # integer arrays, so indexing an arbitrarily long clause cannot grow memory with text length.
        self.hashed_vocab_size = int(retrieval_cfg.get("hashed_vocab_size", 4096))
        if self.rrf_k <= 0 or self.vector_dim <= 0:
            raise ClauseFuserError("INVALID_CONFIG", "rrf_k and vector_dim must be positive")
        if self.hashed_vocab_size <= 0:
            raise ClauseFuserError("INVALID_CONFIG", "hashed_vocab_size must be positive")

    def _term_bucket(self, token: str) -> int:
        """Map a lexical token to a bounded vocabulary bucket via stable blake2b hashing."""
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest[:4], "little") % self.hashed_vocab_size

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

    def _stream_tokens(self, text: str, padding_token: str):
        """Yield normalized tokens span-by-span without materializing a split list or full string.

        Non-whitespace spans are read directly from the source and normalized individually, so peak
        transient memory scales with the longest word/CJK run rather than the whole clause length.
        """
        for span in _NONSPACE_RE.finditer(text):
            raw_chunk = span.group(0)
            if raw_chunk == padding_token:
                continue
            chunk = unicodedata.normalize("NFKC", raw_chunk).lower()
            if chunk == "pad":
                continue
            for match in _WORD_RE.finditer(chunk):
                yield match.group(0)
            for match in _CJK_RE.finditer(chunk):
                seg = match.group(0)
                if len(seg) == 1:
                    yield seg
                else:
                    for i in range(len(seg) - 1):
                        yield seg[i : i + 2]

    def hashed_tf_for_retrieval(
        self, text: str, padding_token: str = "<PAD>"
    ) -> tuple[list[int], int]:
        """Stream tokens straight into a fixed-size hashed term-frequency array.

        Returns ``(tf_buckets, token_length)``. The array size is ``hashed_vocab_size`` regardless
        of input length, and neither token strings nor a full normalized copy are retained, so peak
        memory stays bounded for arbitrarily long clauses.
        """
        buckets = [0] * self.hashed_vocab_size
        length = 0
        if not text:
            return buckets, 0
        for token in self._stream_tokens(text, padding_token=padding_token):
            buckets[self._term_bucket(token)] += 1
            length += 1
        return buckets, length

    def _cosine_similarity(self, vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
        return sum(a * b for a, b in zip(vec_a, vec_b))

    def _embed_hashed(
        self,
        tf_buckets: Sequence[int],
        idf_buckets: Sequence[float],
    ) -> list[float]:
        """Embed a bounded hashed term-frequency array using the same signed feature hashing.

        The signed 64-dim projection derives deterministically from the bucket index, keeping the
        vector branch equivalent in spirit while remaining O(hashed_vocab_size) in memory.
        """
        vec = [0.0] * self.vector_dim
        for bucket, tf in enumerate(tf_buckets):
            if tf <= 0:
                continue
            digest = hashlib.blake2b(str(bucket).encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.vector_dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            weight = (1.0 + math.log(tf)) * idf_buckets[bucket]
            vec[idx] += sign * weight
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 1e-12:
            return [v / norm for v in vec]
        return vec

    def _query_hashed_tf(self, query_text: str, padding_token: str) -> tuple[list[int], int]:
        return self.hashed_tf_for_retrieval(query_text, padding_token=padding_token)

    def _prepare_corpus_stats(
        self, clauses: Sequence[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[list[int]], list[float], float, list[list[float]], list[int]]:
        """Compute bounded hashed term/document frequencies, IDF, avgdl, and document vectors.

        All frequency state lives in fixed-size arrays of length ``hashed_vocab_size``; no per-token
        string tables are retained, so doubling clause length cannot double peak memory.
        """
        docs: list[dict[str, Any]] = list(clauses)
        n_docs = len(docs)
        doc_tf_buckets: list[list[int]] = []
        df_buckets = [0] * self.hashed_vocab_size
        doc_lengths: list[int] = []
        total_len = 0

        for doc in docs:
            combined = f"{doc.get('title', '')} {doc.get('text', '')} {doc.get('equipment', '')} {doc.get('scope', '')}"
            tf_buckets, doc_len = self.hashed_tf_for_retrieval(combined)
            doc_tf_buckets.append(tf_buckets)
            doc_lengths.append(doc_len)
            total_len += doc_len
            for bucket, freq in enumerate(tf_buckets):
                if freq > 0:
                    df_buckets[bucket] += 1

        avgdl = (total_len / n_docs) if n_docs > 0 else 1.0
        idf_buckets = [
            math.log(1.0 + (n_docs - df_buckets[b] + 0.5) / (df_buckets[b] + 0.5))
            for b in range(self.hashed_vocab_size)
        ]
        doc_vecs = [self._embed_hashed(tf_buckets, idf_buckets) for tf_buckets in doc_tf_buckets]
        return docs, doc_tf_buckets, idf_buckets, avgdl, doc_vecs, doc_lengths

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
        doc_tf_buckets: list[list[int]],
        idf_buckets: list[float],
        avgdl: float,
        doc_vecs: list[list[float]],
        doc_lengths: list[int],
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

        # Bounded hashed query vector/frequencies; only buckets the query touches are iterated.
        q_tf_buckets, _ = self._query_hashed_tf(query_text, padding_token=padding_token)
        q_vec = self._embed_hashed(q_tf_buckets, idf_buckets)
        active_query_buckets = [b for b, freq in enumerate(q_tf_buckets) if freq > 0]

        bm25_scores: dict[str, float] = {}
        vector_scores: dict[str, float] = {}

        for doc, tf_buckets, d_vec, doc_len in zip(docs, doc_tf_buckets, doc_vecs, doc_lengths):
            cid = str(doc["clause_id"])
            bm25 = 0.0
            for bucket in active_query_buckets:
                freq = tf_buckets[bucket]
                if freq <= 0:
                    continue
                idf = idf_buckets[bucket]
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
        docs, doc_tf_buckets, idf_buckets, avgdl, doc_vecs, doc_lengths = self._prepare_corpus_stats(clauses)
        return self._score_single_against_prepared(
            query_text=query_text,
            docs=docs,
            doc_tf_buckets=doc_tf_buckets,
            idf_buckets=idf_buckets,
            avgdl=avgdl,
            doc_vecs=doc_vecs,
            doc_lengths=doc_lengths,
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
        docs, doc_tf_buckets, idf_buckets, avgdl, doc_vecs, doc_lengths = self._prepare_corpus_stats(clauses)
        results = tuple(
            self._score_single_against_prepared(
                query_text=q,
                docs=docs,
                doc_tf_buckets=doc_tf_buckets,
                idf_buckets=idf_buckets,
                avgdl=avgdl,
                doc_vecs=doc_vecs,
                doc_lengths=doc_lengths,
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
