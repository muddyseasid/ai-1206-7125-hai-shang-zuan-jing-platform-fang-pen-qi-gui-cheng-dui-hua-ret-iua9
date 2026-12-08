"""Sentence-level grounding verification and shifted Softmax OOD gate."""

from offshore_bop_rag.pressure_ground_check.contracts import (
    EvidenceFragment,
    GroundedSentence,
    GroundingCheckError,
    GroundingResult,
    Measurement,
    SoftmaxCalibrationReport,
)
from offshore_bop_rag.pressure_ground_check.service import PressureGroundCheckService

__all__ = [
    "EvidenceFragment",
    "GroundedSentence",
    "GroundingCheckError",
    "GroundingResult",
    "Measurement",
    "PressureGroundCheckService",
    "SoftmaxCalibrationReport",
]
