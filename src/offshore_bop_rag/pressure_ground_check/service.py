"""Pressure checklist sentence grounder with shifted Softmax calibration and free-energy OOD gate."""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Any, Sequence

from offshore_bop_rag.pressure_ground_check.contracts import (
    EvidenceFragment,
    GroundedSentence,
    GroundingCheckError,
    GroundingResult,
    Measurement,
    SoftmaxCalibrationReport,
)


_NUM_UNIT_RE = re.compile(r"\d+(?:\.\d+)?")
_WORD_RE = re.compile(r"[a-z0-9_]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_SENTENCE_SPLIT_RE = re.compile(r"[。！？\n;；]+")
# Number + optional engineering/dwell unit. Used to bind numeric claims to a measurement kind so a
# pressure value cannot be accepted merely because the bare digits appear in the cited clause.
_MEASUREMENT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*"
    r"(psi|mpa|kpa|pa|分钟|min|mins|minute|minutes|秒|sec|secs|second|seconds|小时|hour|hours|%|％)",
    re.IGNORECASE,
)
_DURATION_UNITS = {
    "分钟", "min", "mins", "minute", "minutes",
    "秒", "sec", "secs", "second", "seconds",
    "小时", "hour", "hours",
}
_PRESSURE_UNITS = {"psi", "mpa", "kpa", "pa"}
_RATIO_UNITS = {"%", "％"}
# Lexical cues marking which pressure phase a measurement belongs to. A phase label applies within
# the current fragment only; high-pressure transition verbs start a new high-pressure phase so a
# post-ramp value is never mislabeled with an earlier low-pressure cue.
_LOW_PRESSURE_CUES = ("低压",)
_HIGH_PRESSURE_CUES = ("高压", "额定工作压力", "额定压力", "升至", "升压", "随后升", "再升")


def _normalize_unit(unit: str) -> str:
    return unicodedata.normalize("NFKC", unit).strip().lower().replace("％", "%")


def _measurement_kind(unit: str) -> str:
    norm = _normalize_unit(unit)
    if norm in _PRESSURE_UNITS:
        return "pressure"
    if norm in _DURATION_UNITS:
        return "duration"
    if norm in _RATIO_UNITS:
        return "ratio"
    return "dimensionless"


def _phase_at_position(text: str, end_pos: int) -> str:
    """Return the pressure-phase cue in effect at a measurement position within one fragment."""
    window = text[:end_pos]
    low_hits = [window.rfind(cue) for cue in _LOW_PRESSURE_CUES if cue in window]
    high_hits = [window.rfind(cue) for cue in _HIGH_PRESSURE_CUES if cue in window]
    latest_low = max(low_hits, default=-1)
    latest_high = max(high_hits, default=-1)
    if latest_low == -1 and latest_high == -1:
        return ""
    # A high-pressure transition after the last low-pressure cue starts the high-pressure phase.
    if latest_high >= latest_low:
        return "high_pressure"
    return "low_pressure"


class PressureGroundCheckService:
    """Verifies per-sentence clause citations and blocks ungrounded or OOD responses."""

    def __init__(self, grounding_cfg: dict[str, Any]) -> None:
        self.temperature = float(grounding_cfg.get("temperature", 1.45))
        self.ood_energy_threshold = float(grounding_cfg.get("ood_energy_threshold", -1.35))
        self.min_confidence = float(grounding_cfg.get("min_confidence", 0.42))
        self.min_sentence_overlap = float(grounding_cfg.get("min_sentence_overlap", 0.22))
        # Below this fraction of requested SOP steps backed by evidence, the whole sheet is held
        # instead of being issued (partial-step coverage is never presented as the full procedure).
        self.partial_coverage_hold_threshold = float(
            grounding_cfg.get("partial_coverage_hold_threshold", 0.999)
        )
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

    def _extract_measurements(self, text: str) -> tuple[Measurement, ...]:
        """Extract (value, unit, kind, stage) tuples so pressure/duration claims carry their phase."""
        norm = unicodedata.normalize("NFKC", text)
        found: list[Measurement] = []
        for match in _MEASUREMENT_RE.finditer(norm):
            value = match.group(1)
            unit = _normalize_unit(match.group(2))
            kind = _measurement_kind(unit)
            stage = _phase_at_position(norm, match.start()) if kind == "pressure" else ""
            found.append(Measurement(value=value, unit=unit, kind=kind, stage=stage))
        return tuple(found)

    def split_clause_fragments(self, body: str) -> list[str]:
        """Split SOP body on semicolons/sentence punctuation while keeping every fragment in order."""
        return [seg.strip() for seg in _SENTENCE_SPLIT_RE.split(body or "") if seg.strip()]

    def build_evidence_fragments(
        self, cited_clauses: Sequence[dict[str, Any]], max_clauses: int | None = None
    ) -> tuple[EvidenceFragment, ...]:
        """Flatten cited clauses into ordered, verbatim evidence fragments (post-semicolon steps kept)."""
        scoped = list(cited_clauses) if max_clauses is None else list(cited_clauses)[:max_clauses]
        fragments: list[EvidenceFragment] = []
        global_index = 0
        for clause in scoped:
            cid = str(clause["clause_id"])
            body = str(clause.get("text", "")).strip()
            for excerpt in self.split_clause_fragments(body) or [body]:
                fragments.append(
                    EvidenceFragment(
                        fragment_index=global_index,
                        clause_id=cid,
                        excerpt=excerpt,
                        scope=str(clause.get("scope", "")),
                        equipment=str(clause.get("equipment", "")),
                        measurements=self._extract_measurements(excerpt),
                    )
                )
                global_index += 1
        return tuple(fragments)

    def synthesize_checklist_sentences(
        self, cited_clauses: Sequence[dict[str, Any]], max_sentences: int | None = None
    ) -> list[dict[str, Any]]:
        """Build one verification sentence per ordered SOP fragment, retaining all semicolon steps."""
        items: list[dict[str, Any]] = []
        fragment_cursor = 0
        scoped = list(cited_clauses) if max_sentences is None else list(cited_clauses)[:max_sentences]
        for clause in scoped:
            cid = str(clause["clause_id"])
            title = str(clause.get("title", "")).strip()
            body = str(clause.get("text", "")).strip()
            fragments = self.split_clause_fragments(body) or [body]
            for local_index, excerpt in enumerate(fragments):
                items.append(
                    {
                        "sentence": f"[{cid}] {title}：{excerpt}。",
                        "cited_clause_id": cid,
                        "evidence_excerpt": excerpt,
                        "source_fragment_index": fragment_cursor + local_index,
                    }
                )
            fragment_cursor += len(fragments)
        return items

    def verify_grounding(
        self,
        cited_clauses: Sequence[dict[str, Any]],
        logits: Sequence[float],
        proposed_sentences: Sequence[dict[str, str] | str] | None = None,
        acl_denied: bool = False,
        acl_reason: str = "",
        evidence_scores: Sequence[tuple[float, float]] | None = None,
        required_clause_ids: Sequence[str] | None = None,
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
                hold_status="HELD",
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
                hold_status="HELD",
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
                hold_status="HELD",
            )

        evidence_fragments = self.build_evidence_fragments(cited_clauses)
        # Lookup of every (value, unit, kind, stage) measurement in the recalled evidence, so a
        # pressure/duration pair cannot pass on a bare-digit or wrong-phase coincidence.
        evidence_measurements: set[tuple[str, str, str, str]] = set()
        for frag in evidence_fragments:
            for meas in frag.measurements:
                evidence_measurements.add((meas.value, meas.unit, meas.kind, meas.stage))

        by_id = {str(c["clause_id"]): c for c in cited_clauses}
        if proposed_sentences is None:
            raw_items = self.synthesize_checklist_sentences(cited_clauses)
        else:
            raw_items = []
            for item in proposed_sentences:
                if isinstance(item, str):
                    raw_items.append(
                        {
                            "sentence": item,
                            "cited_clause_id": str(cited_clauses[0]["clause_id"]),
                            "evidence_excerpt": "",
                            "source_fragment_index": -1,
                        }
                    )
                elif isinstance(item, dict):
                    raw_items.append(
                        {
                            "sentence": str(item.get("sentence", "")),
                            "cited_clause_id": str(item.get("cited_clause_id", "")),
                            "evidence_excerpt": str(item.get("evidence_excerpt", "")),
                            "source_fragment_index": int(item.get("source_fragment_index", -1)),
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
                evidence_fragments=evidence_fragments,
                hold_status="HELD",
            )

        checked: list[GroundedSentence] = []
        used_cids: list[str] = []
        for idx, item in enumerate(raw_items):
            sent = item["sentence"].strip()
            cid = item["cited_clause_id"].strip()
            excerpt = str(item.get("evidence_excerpt", "")).strip()
            source_index = int(item.get("source_fragment_index", -1))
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
                        evidence_excerpt=excerpt,
                        source_fragment_index=source_index,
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

            # Unit-aware check: every measurement must occur with the SAME value and unit in the
            # evidence. When the sentence names a pressure phase we additionally require that the
            # evidence does not pin that value to a *different* explicit phase; an un-staged evidence
            # value (phase cue absent/after the number) is still accepted. Wrong pressure, wrong dwell
            # time, or a value only valid in another phase are all blocked here.
            sent_measurements = self._extract_measurements(sent)
            mismatched: list[Measurement] = []
            for meas in sent_measurements:
                if meas.stage:
                    supported = (meas.value, meas.unit, meas.kind, meas.stage) in evidence_measurements or (
                        meas.value,
                        meas.unit,
                        meas.kind,
                        "",
                    ) in evidence_measurements
                else:
                    supported = any(
                        (meas.value, meas.unit, meas.kind, stage) in evidence_measurements
                        for stage in ("", "low_pressure", "high_pressure")
                    )
                if not supported:
                    mismatched.append(meas)
            measurement_match = not mismatched

            # Backstop for unitless numeric claims (e.g. bare step numbers) against cited clause text.
            sent_nums = self._extract_numbers(sent)
            clause_nums = self._extract_numbers(clause_corpus) | self._extract_numbers(cid)
            bare_number_match = sent_nums.issubset(clause_nums)
            numeric_match = measurement_match and bare_number_match

            grounded = overlap >= self.min_sentence_overlap and numeric_match
            if grounded:
                reason = "GROUNDED_OK"
            elif not measurement_match:
                reason = "PRESSURE_DURATION_MISMATCH"
            elif not bare_number_match:
                reason = "NUMERIC_CLAIM_MISMATCH"
            else:
                reason = "INSUFFICIENT_LEXICAL_OVERLAP"
            checked.append(
                GroundedSentence(
                    sentence_index=idx,
                    sentence=sent,
                    cited_clause_id=cid,
                    lexical_overlap=overlap,
                    numeric_match=numeric_match,
                    grounded=grounded,
                    reason_code=reason,
                    evidence_excerpt=excerpt,
                    source_fragment_index=source_index,
                    claimed_measurements=sent_measurements,
                    mismatched_measurements=tuple(mismatched),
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
                evidence_fragments=evidence_fragments,
                coverage_ratio=faithfulness,
                hold_status="HELD",
            )

        # Every line is grounded. Decide whether the evidence covers the full requested procedure.
        # Coverage is measured at the clause level: if the caller required clauses/equipment that the
        # evidence cannot substantiate, the sheet is HELD rather than issued as a complete procedure.
        required_ids = (
            {str(cid) for cid in required_clause_ids if str(cid)}
            if required_clause_ids is not None
            else {str(c["clause_id"]) for c in cited_clauses}
        )
        grounded_ids = set(used_cids)
        covered_ids = required_ids & grounded_ids
        coverage_ratio = (len(covered_ids) / len(required_ids)) if required_ids else 1.0
        missing_ids = tuple(sorted(required_ids - grounded_ids))
        partial = bool(missing_ids) or coverage_ratio < self.partial_coverage_hold_threshold
        if partial:
            return GroundingResult(
                refused=True,
                refusal_reason="PARTIAL_STEP_COVERAGE_HELD",
                checklist_sentences=tuple(checked),
                calibration=cal,
                cited_clause_ids=tuple(used_cids),
                faithfulness_score=faithfulness,
                metadata={
                    "gate": "partial_step_coverage",
                    "required_clause_count": len(required_ids),
                    "grounded_clause_count": len(covered_ids),
                    "missing_clause_ids": list(missing_ids),
                },
                evidence_fragments=evidence_fragments,
                coverage_ratio=coverage_ratio,
                hold_status="HELD",
            )

        return GroundingResult(
            refused=False,
            refusal_reason="",
            checklist_sentences=tuple(checked),
            calibration=cal,
            cited_clause_ids=tuple(used_cids),
            faithfulness_score=faithfulness,
            metadata={"gate": "passed", "grounded_step_count": len(checked)},
            evidence_fragments=evidence_fragments,
            coverage_ratio=coverage_ratio,
            hold_status="ISSUED",
        )
