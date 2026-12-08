"""Pressure checklist sentence grounder with shifted Softmax calibration and free-energy OOD gate."""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Any, Sequence

from offshore_bop_rag.pressure_ground_check.contracts import (
    GroundedSentence,
    GroundingCheckError,
    GroundingResult,
    SoftmaxCalibrationReport,
)


_NUM_UNIT_RE = re.compile(r"\d+(?:\.\d+)?")
_WORD_RE = re.compile(r"[a-z0-9_]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_SENTENCE_SPLIT_RE = re.compile(r"[。！？\n;；]+")


class PressureGroundCheckService:
    """Verifies per-sentence clause citations and blocks ungrounded or OOD responses."""

    def __init__(self, grounding_cfg: dict[str, Any]) -> None:
        self.temperature = float(grounding_cfg.get("temperature", 1.45))
        self.ood_energy_threshold = float(grounding_cfg.get("ood_energy_threshold", -1.35))
        self.min_confidence = float(grounding_cfg.get("min_confidence", 0.42))
        self.min_sentence_overlap = float(grounding_cfg.get("min_sentence_overlap", 0.22))
        if self.temperature <= 0.0:
            raise GroundingCheckError("INVALID_TEMPERATURE", "temperature must be positive")

    def shifted_softmax_and_energy(
        self, logits: Sequence[float], temperature: float | None = None
    ) -> SoftmaxCalibrationReport:
        """Compute overflow-safe shifted Softmax probabilities and shifted LogSumExp free energy."""
        temp = self.temperature if temperature is None else float(temperature)
        if temp <= 0.0:
            raise GroundingCheckError("INVALID_TEMPERATURE", "temperature must be positive")
        if not logits:
            return SoftmaxCalibrationReport(
                temperature=temp,
                probabilities=(),
                top_probability=0.0,
                free_energy=0.0,
                ood_energy_threshold=self.ood_energy_threshold,
                is_ood=True,
            )

        scaled = [float(z) / temp for z in logits]
        if any(math.isnan(v) or math.isinf(v) for v in scaled):
            raise GroundingCheckError("NON_FINITE_LOGITS", "Logits contain NaN or Inf")

        max_scaled = max(scaled)
        exp_shifted = [math.exp(v - max_scaled) for v in scaled]
        sum_exp = sum(exp_shifted)
        probs = tuple(e / sum_exp for e in exp_shifted)
        top_prob = max(probs)
        free_energy = -temp * (max_scaled + math.log(sum_exp))
        is_ood = free_energy > self.ood_energy_threshold or top_prob < self.min_confidence

        return SoftmaxCalibrationReport(
            temperature=temp,
            probabilities=probs,
            top_probability=top_prob,
            free_energy=free_energy,
            ood_energy_threshold=self.ood_energy_threshold,
            is_ood=is_ood,
        )

    def compute_ece(
        self,
        samples: Sequence[tuple[Sequence[float], int]],
        temperature: float,
        num_bins: int = 10,
    ) -> float:
        """Compute Expected Calibration Error across multi-class logit samples."""
        if not samples:
            return 0.0
        bins: list[list[tuple[float, int]]] = [[] for _ in range(max(1, num_bins))]
        n_total = len(samples)
        for logits, label in samples:
            rep = self.shifted_softmax_and_energy(logits, temperature=temperature)
            if not rep.probabilities:
                continue
            pred_idx = max(range(len(rep.probabilities)), key=lambda idx: rep.probabilities[idx])
            conf = rep.probabilities[pred_idx]
            correct = 1 if pred_idx == int(label) else 0
            bin_idx = min(len(bins) - 1, int(conf * len(bins)))
            bins[bin_idx].append((conf, correct))

        ece = 0.0
        for bucket in bins:
            if not bucket:
                continue
            avg_conf = sum(c for c, _ in bucket) / len(bucket)
            avg_acc = sum(a for _, a in bucket) / len(bucket)
            ece += (len(bucket) / n_total) * abs(avg_acc - avg_conf)
        return ece

    def _extract_terms(self, text: str) -> set[str]:
        norm = unicodedata.normalize("NFKC", text).lower()
        terms: set[str] = set()
        for m in _WORD_RE.finditer(norm):
            terms.add(m.group(0))
        for m in _CJK_RE.finditer(norm):
            seg = m.group(0)
            if len(seg) == 1:
                terms.add(seg)
            else:
                for i in range(len(seg) - 1):
                    terms.add(seg[i : i + 2])
        return terms

    def _extract_numbers(self, text: str) -> set[str]:
        norm = unicodedata.normalize("NFKC", text)
        return set(_NUM_UNIT_RE.findall(norm))

    def synthesize_checklist_sentences(
        self, cited_clauses: Sequence[dict[str, Any]], max_sentences: int = 3
    ) -> list[dict[str, str]]:
        """Build structured verification sentences strictly from active retrieved clauses."""
        items: list[dict[str, str]] = []
        for clause in list(cited_clauses)[:max_sentences]:
            cid = str(clause["clause_id"])
            title = str(clause.get("title", "")).strip()
            body = str(clause.get("text", "")).strip()
            first_seg = next(
                (seg.strip() for seg in _SENTENCE_SPLIT_RE.split(body) if seg.strip()),
                body,
            )
            sentence = f"[{cid}] {title}：{first_seg}。"
            items.append({"sentence": sentence, "cited_clause_id": cid})
        return items

    def verify_grounding(
        self,
        cited_clauses: Sequence[dict[str, Any]],
        logits: Sequence[float],
        proposed_sentences: Sequence[dict[str, str] | str] | None = None,
        acl_denied: bool = False,
        acl_reason: str = "",
        evidence_scores: Sequence[tuple[float, float]] | None = None,
    ) -> GroundingResult:
        """Verify each checklist sentence against cited clauses and reject OOD/ACL-denied queries."""
        cal = self.shifted_softmax_and_energy(logits)

        if acl_denied:
            return GroundingResult(
                refused=True,
                refusal_reason=acl_reason or "ACL_DENIED",
                checklist_sentences=(),
                calibration=cal,
                cited_clause_ids=(),
                faithfulness_score=0.0,
                metadata={"gate": "acl_pre_pruning"},
            )

        if not cited_clauses:
            return GroundingResult(
                refused=True,
                refusal_reason="NO_ACTIVE_CLAUSES",
                checklist_sentences=(),
                calibration=cal,
                cited_clause_ids=(),
                faithfulness_score=0.0,
                metadata={"gate": "empty_active_pool"},
            )

        weak_lexical_signal = False
        if evidence_scores:
            max_bm25 = max(b for b, _ in evidence_scores)
            max_cos = max(v for _, v in evidence_scores)
            if max_bm25 <= 0.15 and max_cos <= 0.12:
                weak_lexical_signal = True

        if cal.is_ood or weak_lexical_signal:
            return GroundingResult(
                refused=True,
                refusal_reason="LOW_EVIDENCE_OOD",
                checklist_sentences=(),
                calibration=cal,
                cited_clause_ids=(),
                faithfulness_score=0.0,
                metadata={
                    "gate": "free_energy_ood",
                    "weak_lexical_signal": weak_lexical_signal,
                },
            )

        by_id = {str(c["clause_id"]): c for c in cited_clauses}
        if proposed_sentences is None:
            raw_items = self.synthesize_checklist_sentences(cited_clauses)
        else:
            raw_items = []
            for item in proposed_sentences:
                if isinstance(item, str):
                    raw_items.append({"sentence": item, "cited_clause_id": str(cited_clauses[0]["clause_id"])})
                elif isinstance(item, dict):
                    raw_items.append(
                        {
                            "sentence": str(item.get("sentence", "")),
                            "cited_clause_id": str(item.get("cited_clause_id", "")),
                        }
                    )
                else:
                    raise GroundingCheckError("INVALID_SENTENCE_ITEM", "Sentence entry must be dict or str")

        if not raw_items:
            return GroundingResult(
                refused=True,
                refusal_reason="EMPTY_CHECKLIST",
                checklist_sentences=(),
                calibration=cal,
                cited_clause_ids=(),
                faithfulness_score=0.0,
            )

        checked: list[GroundedSentence] = []
        used_cids: list[str] = []
        for idx, item in enumerate(raw_items):
            sent = item["sentence"].strip()
            cid = item["cited_clause_id"].strip()
            if not sent or cid not in by_id:
                checked.append(
                    GroundedSentence(
                        sentence_index=idx,
                        sentence=sent,
                        cited_clause_id=cid,
                        lexical_overlap=0.0,
                        numeric_match=False,
                        grounded=False,
                        reason_code="MISSING_OR_UNKNOWN_CITATION",
                    )
                )
                continue

            clause = by_id[cid]
            clause_corpus = f"{clause.get('title', '')} {clause.get('text', '')}"
            sent_terms = self._extract_terms(sent) - {cid.lower()}
            clause_terms = self._extract_terms(clause_corpus)
            overlap = (
                len(sent_terms & clause_terms) / len(sent_terms)
                if sent_terms
                else 0.0
            )
            sent_nums = self._extract_numbers(sent)
            clause_nums = self._extract_numbers(clause_corpus) | self._extract_numbers(cid)
            numeric_match = sent_nums.issubset(clause_nums)
            grounded = overlap >= self.min_sentence_overlap and numeric_match
            reason = (
                "GROUNDED_OK"
                if grounded
                else ("NUMERIC_CLAIM_MISMATCH" if not numeric_match else "INSUFFICIENT_LEXICAL_OVERLAP")
            )
            checked.append(
                GroundedSentence(
                    sentence_index=idx,
                    sentence=sent,
                    cited_clause_id=cid,
                    lexical_overlap=overlap,
                    numeric_match=numeric_match,
                    grounded=grounded,
                    reason_code=reason,
                )
            )
            if grounded and cid not in used_cids:
                used_cids.append(cid)

        grounded_count = sum(1 for s in checked if s.grounded)
        faithfulness = grounded_count / len(checked)
        all_grounded = grounded_count == len(checked)

        if not all_grounded:
            return GroundingResult(
                refused=True,
                refusal_reason="UNGROUNDED_CLAIM",
                checklist_sentences=tuple(checked),
                calibration=cal,
                cited_clause_ids=tuple(used_cids),
                faithfulness_score=faithfulness,
                metadata={"gate": "sentence_citation_audit"},
            )

        return GroundingResult(
            refused=False,
            refusal_reason="",
            checklist_sentences=tuple(checked),
            calibration=cal,
            cited_clause_ids=tuple(used_cids),
            faithfulness_score=faithfulness,
            metadata={"gate": "passed"},
        )
