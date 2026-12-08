"""Data contracts for BOP multi-turn dialog lexical normalization and offset tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


BOP_EQUIPMENT_ALIASES: dict[str, tuple[str, ...]] = {
    "annular_bop": ("环形防喷器", "annular bop", "annular preventer", "胶芯", "万能防喷器"),
    "pipe_ram": ("半封闸板", "pipe ram", "钻杆闸板", "半封"),
    "blind_shear_ram": ("全封剪切闸板", "blind shear ram", "bsr", "剪切闸板", "盲板剪切"),
    "choke_manifold": ("节流管汇", "压井管汇", "choke manifold", "kill manifold", "平板阀", "choke & kill"),
    "rov_panel": ("rov", "水下防喷器", "热插拔", "api 17h", "水下bop"),
    "accumulator": ("储能器", "蓄能器", "accumulator", "氮气预充"),
}

PRONOUN_ANCHORS: tuple[str, ...] = ("它", "该阀", "该防喷器", "这个闸板", "其", "上述设备")


class DialogLexerError(ValueError):
    """Raised when dialog payload violates schema or offset invariants."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class TokenSpan:
    """Normalized token anchored to both character and UTF-8 byte offsets in raw text."""

    token: str
    raw_slice: str
    char_start: int
    char_end: int
    byte_start: int
    byte_end: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "token": self.token,
            "raw_slice": self.raw_slice,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "byte_start": self.byte_start,
            "byte_end": self.byte_end,
        }


@dataclass(frozen=True)
class DialogTurnInput:
    """Single dialog turn before lexical normalization."""

    turn_index: int
    speaker: str
    text: str


@dataclass(frozen=True)
class LexedTurn:
    """Normalized turn preserving raw offset mapping and extracted BOP entities."""

    turn_index: int
    speaker: str
    raw_text: str
    cleaned_text: str
    stripped_cf_count: int
    normalized_fw_count: int
    tokens: tuple[TokenSpan, ...]
    detected_equipments: tuple[str, ...]
    resolved_equipments: tuple[str, ...]
    pressure_mentions_psi: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "speaker": self.speaker,
            "cleaned_text": self.cleaned_text,
            "stripped_cf_count": self.stripped_cf_count,
            "normalized_fw_count": self.normalized_fw_count,
            "tokens": [t.to_dict() for t in self.tokens],
            "detected_equipments": list(self.detected_equipments),
            "resolved_equipments": list(self.resolved_equipments),
            "pressure_mentions_psi": list(self.pressure_mentions_psi),
        }


@dataclass(frozen=True)
class LexedDialogResult:
    """Aggregated multi-turn dialog analysis ready for ACL pruning and retrieval."""

    turns: tuple[LexedTurn, ...]
    merged_query_text: str
    active_equipments: tuple[str, ...]
    pressure_mentions_psi: tuple[int, ...]
    all_tokens: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turns": [t.to_dict() for t in self.turns],
            "merged_query_text": self.merged_query_text,
            "active_equipments": list(self.active_equipments),
            "pressure_mentions_psi": list(self.pressure_mentions_psi),
            "all_tokens": list(self.all_tokens),
        }
