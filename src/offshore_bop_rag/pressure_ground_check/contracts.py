"""Data contracts for sentence-by-sentence pressure checklist grounding and OOD refusal."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class GroundingCheckError(ValueError):
    """Raised when calibration or grounding inputs violate numerical or schema constraints."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class SoftmaxCalibrationReport:
    """Shifted Softmax probability distribution and free-energy OOD diagnostic."""

    temperature: float
    probabilities: tuple[float, ...]
    top_probability: float
    free_energy: float
    ood_energy_threshold: float
    is_ood: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": round(self.temperature, 6),
            "probabilities": [round(p, 8) for p in self.probabilities],
            "top_probability": round(self.top_probability, 8),
            "free_energy": round(self.free_energy, 8),
            "ood_energy_threshold": round(self.ood_energy_threshold, 6),
            "is_ood": self.is_ood,
        }


@dataclass(frozen=True)
class Measurement:
    """A numeric claim bound to its measurement kind (pressure / duration / ratio / ...).

    ``stage`` records the pressure phase a measurement is anchored to ("low_pressure" /
    "high_pressure" / "" when no phase cue applies), so a high-stage pressure value cannot be
    accepted when the sentence presents it as the low-stage step.
    """

    value: str
    unit: str
    kind: str
    stage: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"value": self.value, "unit": self.unit, "kind": self.kind, "stage": self.stage}


@dataclass(frozen=True)
class GroundedSentence:
    """Single sentence of the BOP pressure checklist anchored to a verified SOP clause."""

    sentence_index: int
    sentence: str
    cited_clause_id: str
    lexical_overlap: float
    numeric_match: bool
    grounded: bool
    reason_code: str
    evidence_excerpt: str = ""
    source_fragment_index: int = -1
    claimed_measurements: tuple[Measurement, ...] = ()
    mismatched_measurements: tuple[Measurement, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "sentence_index": self.sentence_index,
            "sentence": self.sentence,
            "cited_clause_id": self.cited_clause_id,
            "lexical_overlap": round(self.lexical_overlap, 6),
            "numeric_match": self.numeric_match,
            "grounded": self.grounded,
            "reason_code": self.reason_code,
            "evidence_excerpt": self.evidence_excerpt,
            "source_fragment_index": self.source_fragment_index,
            "claimed_measurements": [m.to_dict() for m in self.claimed_measurements],
            "mismatched_measurements": [m.to_dict() for m in self.mismatched_measurements],
        }


@dataclass(frozen=True)
class EvidenceFragment:
    """One ordered, verbatim SOP fragment (split on semicolons/periods) backing a checklist line."""

    fragment_index: int
    clause_id: str
    excerpt: str
    scope: str
    equipment: str
    measurements: tuple[Measurement, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "fragment_index": self.fragment_index,
            "clause_id": self.clause_id,
            "excerpt": self.excerpt,
            "scope": self.scope,
            "equipment": self.equipment,
            "measurements": [m.to_dict() for m in self.measurements],
        }


@dataclass(frozen=True)
class GroundingResult:
    """Final checklist grounding and explicit refusal verdict."""

    refused: bool
    refusal_reason: str
    checklist_sentences: tuple[GroundedSentence, ...]
    calibration: SoftmaxCalibrationReport
    cited_clause_ids: tuple[str, ...]
    faithfulness_score: float
    metadata: dict[str, Any] = field(default_factory=dict)
    evidence_fragments: tuple[EvidenceFragment, ...] = ()
    coverage_ratio: float = 1.0
    hold_status: str = "ISSUED"

    def to_dict(self) -> dict[str, Any]:
        return {
            "refused": self.refused,
            "refusal_reason": self.refusal_reason,
            "hold_status": self.hold_status,
            "coverage_ratio": round(self.coverage_ratio, 6),
            "checklist_sentences": [s.to_dict() for s in self.checklist_sentences],
            "evidence_fragments": [f.to_dict() for f in self.evidence_fragments],
            "calibration": self.calibration.to_dict(),
            "cited_clause_ids": list(self.cited_clause_ids),
            "faithfulness_score": round(self.faithfulness_score, 6),
            "metadata": dict(self.metadata),
        }
