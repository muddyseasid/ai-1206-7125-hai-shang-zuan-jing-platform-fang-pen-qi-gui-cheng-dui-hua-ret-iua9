"""Unit tests for bop_dialog_lexer."""

from __future__ import annotations

import unittest

from offshore_bop_rag.bop_dialog_lexer import (
    BopDialogLexerService,
    DialogLexerError,
    DialogTurnInput,
)


class TestBopDialogLexer(unittest.TestCase):
    def setUp(self) -> None:
        self.lexer = BopDialogLexerService()

    def test_bom_cf_and_fullwidth_utf8_offsets(self) -> None:
        raw = "\ufeff５０００ｐｓｉ　环形防喷器\u200b（Ａｎｎｕｌａｒ\u200c　ＢＯＰ）⚠️试压"
        cleaned, spans, cf_count, fw_count = self.lexer.tokenize_with_offsets(raw)
        self.assertGreaterEqual(cf_count, 3)
        self.assertGreaterEqual(fw_count, 10)
        self.assertNotIn("\ufeff", cleaned)
        self.assertNotIn("\u200b", cleaned)

        raw_bytes = raw.encode("utf-8")
        for span in spans:
            self.assertEqual(raw[span.char_start : span.char_end], span.raw_slice)
            self.assertEqual(
                raw_bytes[span.byte_start : span.byte_end].decode("utf-8"),
                span.raw_slice,
            )

        tokens_by_text = {s.token: s for s in spans}
        self.assertIn("5000psi", tokens_by_text)
        self.assertEqual(tokens_by_text["5000psi"].raw_slice, "５０００ｐｓｉ")
        self.assertIn("annular", tokens_by_text)
        self.assertEqual(tokens_by_text["annular"].raw_slice, "Ａｎｎｕｌａｒ")

    def test_combining_marks_and_emoji_cluster_offsets(self) -> None:
        raw = "API\u200d 17H cafe\u0301 🛢️ ３０００ｐｓｉ"
        _, spans, cf_count, _ = self.lexer.tokenize_with_offsets(raw)
        self.assertEqual(cf_count, 1)
        raw_bytes = raw.encode("utf-8")
        for span in spans:
            self.assertEqual(raw[span.char_start : span.char_end], span.raw_slice)
            self.assertEqual(
                raw_bytes[span.byte_start : span.byte_end].decode("utf-8"),
                span.raw_slice,
            )

    def test_multiturn_equipment_carryover_across_followup(self) -> None:
        res = self.lexer.lex_dialog(
            [
                DialogTurnInput(0, "supervisor", "环形防喷器5000psi试压低压稳压多少？"),
                DialogTurnInput(1, "supervisor", "那它高压段稳压几分钟？"),
            ]
        )
        self.assertEqual(res.turns[0].detected_equipments, ("annular_bop",))
        self.assertEqual(res.turns[1].detected_equipments, ())
        self.assertEqual(res.turns[1].resolved_equipments, ("annular_bop",))
        self.assertEqual(res.active_equipments, ("annular_bop",))

    def test_pressure_unit_conversion_mpa_and_kpa(self) -> None:
        res = self.lexer.lex_dialog(["半封闸板先以 2.0MPa 低压试压，再升至 68.95MPa 或 2000kPa 校核"])
        self.assertEqual(res.pressure_mentions_psi, (290, 10000))
        self.assertIn(10000, res.pressure_mentions_psi)

    def test_crlf_normalization_preserves_subsequent_offsets(self) -> None:
        raw = "第一行\r\n半封闸板 10000psi"
        _, spans, _, _ = self.lexer.tokenize_with_offsets(raw)
        raw_bytes = raw.encode("utf-8")
        psi_span = next(s for s in spans if s.token == "10000psi")
        self.assertEqual(raw[psi_span.char_start : psi_span.char_end], "10000psi")
        self.assertEqual(raw_bytes[psi_span.byte_start : psi_span.byte_end].decode("utf-8"), "10000psi")

    def test_only_zero_width_chars_raises_explicit_error(self) -> None:
        with self.assertRaises(DialogLexerError) as ctx:
            self.lexer.lex_dialog(["\ufeff\u200b\u200c\u200d"])
        self.assertEqual(ctx.exception.code, "ONLY_CONTROL_CHARS")

    def test_empty_dialog_and_invalid_turn_raise_errors(self) -> None:
        with self.assertRaises(DialogLexerError) as ctx_empty:
            self.lexer.lex_dialog([])
        self.assertEqual(ctx_empty.exception.code, "EMPTY_DIALOG")

        with self.assertRaises(DialogLexerError) as ctx_bad:
            self.lexer.lex_dialog([{"speaker": "supervisor"}])
        self.assertEqual(ctx_bad.exception.code, "MISSING_TURN_TEXT")


if __name__ == "__main__":
    unittest.main()
