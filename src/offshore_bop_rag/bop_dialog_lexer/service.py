"""BOP multi-turn dialog lexer with exact character and UTF-8 byte offset alignment."""

from __future__ import annotations

import re
import unicodedata
from typing import Sequence

from offshore_bop_rag.bop_dialog_lexer.contracts import (
    BOP_EQUIPMENT_ALIASES,
    PRONOUN_ANCHORS,
    DialogLexerError,
    DialogTurnInput,
    LexedDialogResult,
    LexedTurn,
    TokenSpan,
)


_ASCII_OR_WORD_RE = re.compile(r"[a-z0-9_]+(?:[./-][a-z0-9_]+)*")
_CJK_SEQ_RE = re.compile(r"[\u4e00-\u9fff]+")
_PRESSURE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(psi|mpa|kpa)", re.IGNORECASE)

_EQUIPMENT_DISPLAY: dict[str, str] = {
    "annular_bop": "环形防喷器 Annular BOP",
    "pipe_ram": "半封闸板 Pipe Ram",
    "blind_shear_ram": "全封剪切闸板 Blind Shear Ram",
    "choke_manifold": "节流管汇压井管汇 Choke Kill Manifold",
    "rov_panel": "水下防喷器 ROV API 17H",
    "accumulator": "储能器蓄能器 Accumulator",
}


class BopDialogLexerService:
    """Cleans dirty offshore drilling text while preserving exact raw byte/char offsets."""

    def normalize_with_offsets(
        self, raw_text: str
    ) -> tuple[str, list[tuple[int, int]], list[int], int, int]:
        """Strip BOM/Cf format characters and normalize fullwidth text with raw span map."""
        if not isinstance(raw_text, str):
            raise DialogLexerError("INVALID_TEXT_TYPE", "Dialog turn text must be a string")

        raw_byte_offsets: list[int] = [0]
        acc_bytes = 0
        for ch in raw_text:
            acc_bytes += len(ch.encode("utf-8"))
            raw_byte_offsets.append(acc_bytes)

        clean_chars: list[str] = []
        char_origins: list[tuple[int, int]] = []
        stripped_cf_count = 0
        normalized_fw_count = 0

        idx = 0
        n = len(raw_text)
        while idx < n:
            ch = raw_text[idx]
            if ch == "\ufeff" or unicodedata.category(ch) == "Cf":
                stripped_cf_count += 1
                idx += 1
                continue

            # Group base character with trailing combining marks (Mn/Mc/Me) into one origin span
            end_idx = idx + 1
            while end_idx < n and unicodedata.category(raw_text[end_idx]) in {"Mn", "Mc", "Me"}:
                end_idx += 1
            cluster = raw_text[idx:end_idx]

            if cluster == "\r\n" or (cluster == "\r" and end_idx < n and raw_text[end_idx] == "\n"):
                idx += 1
                continue

            if cluster == "\u3000":
                norm = " "
                normalized_fw_count += 1
            else:
                norm = unicodedata.normalize("NFKC", cluster)
                if norm != cluster:
                    normalized_fw_count += 1

            lowered = norm.lower()
            for out_ch in lowered:
                clean_chars.append(out_ch)
                char_origins.append((idx, end_idx))

            idx = end_idx

        return (
            "".join(clean_chars),
            char_origins,
            raw_byte_offsets,
            stripped_cf_count,
            normalized_fw_count,
        )

    def tokenize_with_offsets(self, raw_text: str) -> tuple[str, list[TokenSpan], int, int]:
        """Tokenize raw text and emit TokenSpan objects bound to raw char and UTF-8 byte spans."""
        (
            cleaned,
            char_origins,
            raw_byte_offsets,
            stripped_cf_count,
            normalized_fw_count,
        ) = self.normalize_with_offsets(raw_text)

        spans: list[TokenSpan] = []
        raw_hits: list[tuple[int, int, str]] = []

        for match in _ASCII_OR_WORD_RE.finditer(cleaned):
            raw_hits.append((match.start(), match.end(), match.group(0)))

        for match in _CJK_SEQ_RE.finditer(cleaned):
            seg = match.group(0)
            base = match.start()
            if len(seg) <= 2:
                raw_hits.append((base, match.end(), seg))
            else:
                # Emit bigrams plus full segment for CJK lexical matching
                raw_hits.append((base, match.end(), seg))
                for offset in range(len(seg) - 1):
                    raw_hits.append((base + offset, base + offset + 2, seg[offset : offset + 2]))

        raw_hits.sort(key=lambda item: (item[0], item[1]))
        seen_spans: set[tuple[int, int, str]] = set()
        for c_start, c_end, tok in raw_hits:
            if c_start >= c_end or c_end > len(char_origins):
                continue
            orig_start = char_origins[c_start][0]
            orig_end = char_origins[c_end - 1][1]
            key = (orig_start, orig_end, tok)
            if key in seen_spans:
                continue
            seen_spans.add(key)
            byte_start = raw_byte_offsets[orig_start]
            byte_end = raw_byte_offsets[orig_end]
            spans.append(
                TokenSpan(
                    token=tok,
                    raw_slice=raw_text[orig_start:orig_end],
                    char_start=orig_start,
                    char_end=orig_end,
                    byte_start=byte_start,
                    byte_end=byte_end,
                )
            )
        return cleaned, spans, stripped_cf_count, normalized_fw_count

    def extract_equipments(self, cleaned_text: str) -> list[str]:
        """Identify canonical BOP equipment identifiers from cleaned text."""
        found: list[str] = []
        for equip_id, aliases in BOP_EQUIPMENT_ALIASES.items():
            for alias in aliases:
                if alias in cleaned_text:
                    found.append(equip_id)
                    break
        return found

    def extract_pressures_psi(self, cleaned_text: str) -> list[int]:
        """Extract pressure mentions and normalize MPa/kPa to integer psi."""
        pressures: list[int] = []
        for match in _PRESSURE_RE.finditer(cleaned_text):
            val = float(match.group(1))
            unit = match.group(2).lower()
            if unit == "psi":
                psi = int(round(val))
            elif unit == "mpa":
                psi = int(round(val * 145.038))
            else:
                psi = int(round(val * 0.145038))
            if psi not in pressures:
                pressures.append(psi)
        return pressures

    def lex_dialog(self, turns: Sequence[DialogTurnInput | dict[str, Any] | str]) -> LexedDialogResult:
        """Normalize multi-turn BOP dialog and carry over equipment entities across follow-ups."""
        if not turns:
            raise DialogLexerError("EMPTY_DIALOG", "At least one dialog turn is required")

        normalized_inputs: list[DialogTurnInput] = []
        for idx, item in enumerate(turns):
            if isinstance(item, DialogTurnInput):
                normalized_inputs.append(item)
            elif isinstance(item, str):
                normalized_inputs.append(DialogTurnInput(turn_index=idx, speaker="supervisor", text=item))
            elif isinstance(item, dict):
                if "text" not in item or not isinstance(item["text"], str):
                    raise DialogLexerError("MISSING_TURN_TEXT", f"Turn {idx} missing string 'text'")
                normalized_inputs.append(
                    DialogTurnInput(
                        turn_index=int(item.get("turn_index", idx)),
                        speaker=str(item.get("speaker", "supervisor")),
                        text=item["text"],
                    )
                )
            else:
                raise DialogLexerError("INVALID_TURN_ITEM", f"Unsupported turn payload at index {idx}")

        lexed_turns: list[LexedTurn] = []
        prior_equipments: list[str] = []
        merged_parts: list[str] = []
        all_pressures: list[int] = []
        all_tokens: list[str] = []

        for turn in normalized_inputs:
            if not turn.text.strip():
                raise DialogLexerError("EMPTY_TURN_TEXT", f"Turn {turn.turn_index} text is blank")
            cleaned, token_spans, cf_count, fw_count = self.tokenize_with_offsets(turn.text)
            if not cleaned.strip():
                raise DialogLexerError("ONLY_CONTROL_CHARS", f"Turn {turn.turn_index} contains only zero-width chars")

            detected = self.extract_equipments(cleaned)
            resolved = list(detected)
            if not resolved and prior_equipments and any(p in cleaned for p in PRONOUN_ANCHORS):
                resolved = list(prior_equipments)
            elif not resolved and prior_equipments and turn.turn_index > 0:
                # Follow-up question without explicit pronoun still inherits active BOP equipment
                resolved = list(prior_equipments)

            if detected:
                prior_equipments = list(dict.fromkeys(detected))

            pressures = self.extract_pressures_psi(cleaned)
            for p in pressures:
                if p not in all_pressures:
                    all_pressures.append(p)

            for sp in token_spans:
                all_tokens.append(sp.token)

            lexed_turns.append(
                LexedTurn(
                    turn_index=turn.turn_index,
                    speaker=turn.speaker,
                    raw_text=turn.text,
                    cleaned_text=cleaned,
                    stripped_cf_count=cf_count,
                    normalized_fw_count=fw_count,
                    tokens=tuple(token_spans),
                    detected_equipments=tuple(detected),
                    resolved_equipments=tuple(resolved),
                    pressure_mentions_psi=tuple(pressures),
                )
            )
            merged_parts.append(cleaned)

        active_equipments = list(
            dict.fromkeys(eq for t in lexed_turns for eq in t.resolved_equipments)
        )
        carry_tags = " ".join(_EQUIPMENT_DISPLAY[eq] for eq in active_equipments if eq in _EQUIPMENT_DISPLAY)
        merged_query = " ".join(merged_parts)
        if carry_tags:
            merged_query = f"{merged_query} {carry_tags}"

        return LexedDialogResult(
            turns=tuple(lexed_turns),
            merged_query_text=merged_query.strip(),
            active_equipments=tuple(active_equipments),
            pressure_mentions_psi=tuple(all_pressures),
            all_tokens=tuple(all_tokens),
        )
