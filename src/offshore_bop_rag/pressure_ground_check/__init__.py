"""Sentence-level grounding verification and shifted Softmax OOD gate."""

from offshore_bop_rag.pressure_ground_check.contracts import (
    GroundedSentence,
    GroundingCheckError,
    GroundingResult,
    SoftmaxCalibrationReport,
)
from offshore_bop_rag.pressure_ground_check.service import PressureGroundCheckService

__all__ = [
    "GroundedSentence",
    "GroundingCheckError",
    "GroundingResult",
    "PressureGroundCheckService",
    "SoftmaxCalibrationReport",
]
