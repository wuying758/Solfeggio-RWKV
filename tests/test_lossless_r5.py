"""Unit tests for lossless R5 span extraction and bar-state boundary checks."""
from pathlib import Path
import contextlib
import io
import json
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "tools"))

import ingest_lossless_r5
from ingest_lossless_r5 import _extract_lossless_r5_job
from ingest_rare_modes import _extract_bar_spans, compute_bar_state
from solfege.notation.events import lex_abc
from solfege.notation.parser import analyze_abc
from solfege.training.pretrain.corpus import canonical
from unify_corpus import SummaryState, _process_item


R5_BAR = "(3CCC C C (3CCC C C C8"


class LosslessR5Tests(unittest.TestCase):
    def test_extracts_clean_r5_span_when_outside_bar_has_hold(self):
        # Bars 0..3 are clean C-major R5; bar 4 introduces jump_over_octave & chromatic accidental.
        abc = (
            "M:4/4\nL:1/16\nK:C\n"
            + " | ".join([R5_BAR] * 4)
            + " | C4 c''4 ^F4 C4 |]\n"
        )
        outcome, recs = _extract_lossless_r5_job(("fixture", "s1", "fixture:g1", "candidate", abc, False))
        self.assertEqual(outcome, "ok")
        self.assertEqual(len(recs), 1)
        rec = recs[0]
        self.assertEqual(rec["group_id"], "fixture:g1")
        self.assertEqual(rec["split"], "candidate")
        self.assertFalse(rec["is_original_end"])
        self.assertEqual(rec["label"]["rhythm"], 5)
        self.assertEqual(rec["label"]["length"]["target_bars"], 4)
        self.assertTrue(rec["label"]["tonality"]["scale_compatible"])
        self.assertEqual(rec["label"]["holds"], [])

    def test_blocks_internal_repeat_separator_and_tracks_active_meter(self):
        # Bars 0..3 contain an internal repeat boundary so cannot form a 4-bar span;
        # a meter/key shift before bar 4 carries cleanly into bars 4..7.
        abc = (
            "M:4/4\nL:1/16\nK:C\n"
            + f"{R5_BAR} | {R5_BAR} |: {R5_BAR} | {R5_BAR} | "
            + "[K:G][M:4/4] "
            + " | ".join(["(3GGG G G (3GGG G G G8"] * 4)
            + " |]\n"
        )
        events = lex_abc(abc)
        body = next(e.start for e in events if e.kind == "TUPLET")
        bars = _extract_bar_spans(abc, events, body)
        _, bar_bad, sep_bad = compute_bar_state(abc, events, body, bars)
        self.assertFalse(any(bar_bad[:4]))
        self.assertTrue(sep_bad[1])

        outcome, recs = _extract_lossless_r5_job(("fixture", "s2", "fixture:g2", "train", abc, False))
        self.assertEqual(outcome, "ok")
        self.assertEqual(len(recs), 1)
        rec = recs[0]
        self.assertEqual(rec["label"]["tonality"]["tonic"], "G")
        self.assertTrue(rec["label"]["tonality"]["scale_compatible"])
        self.assertTrue(rec["is_original_end"])
        # Original 8 bars had identical-pitch note count only inside bars 4..7.
        self.assertEqual(len(analyze_abc(rec["abc"])["notation_notes"]), 44)

    def test_short_classified_parent_requires_scale_compatible_upgrade(self):
        # Already B<=32 hold-free classified parent with chromatic note in every bar should not re-slice.
        abc = "M:4/4\nL:1/16\nK:C\n" + " | ".join(["(3CCC C C (3CCC C C ^F8"] * 4) + " |]\n"
        outcome_short, recs_short = _extract_lossless_r5_job(("fixture", "s3", "fixture:g3", "candidate", abc, True))
        self.assertEqual((outcome_short, recs_short), ("no_clean_r5_span", []))

        outcome_unc, recs_unc = _extract_lossless_r5_job(("fixture", "s3", "fixture:g3", "candidate", abc, False))
        self.assertEqual(outcome_unc, "ok")
        self.assertFalse(recs_unc[0]["label"]["tonality"]["scale_compatible"])

    def test_preserves_omitted_unit_in_two_four_and_prefers_scale_compatible_subspan(self):
        # 2/4 without explicit L: defaults to 1/16; bars 4..7 are clean C major while bar 0..3 have ^F.
        abc = (
            "M:2/4\nK:C\n"
            + " | ".join(["^F2 G2 (3ccc C C"] * 4)
            + " | "
            + " | ".join(["G2 C2 (3ccc C C"] * 4)
            + " |]\n"
        )
        outcome, recs = _extract_lossless_r5_job(("fixture", "s4", "fixture:g4", "candidate", abc, False))
        self.assertEqual(outcome, "ok")
        compat = [r for r in recs if r["label"]["tonality"]["scale_compatible"]]
        self.assertEqual(len(compat), 1)
        self.assertEqual(compat[0]["label"]["length"]["target_bars"], 4)
        self.assertTrue(compat[0]["is_original_end"])

    def test_cli_appends_idempotently_and_preserves_summary_sections(self):
        abc = "M:4/4\nL:1/16\nK:C\n" + " | ".join([R5_BAR] * 4) + " | C4 c''4 ^F4 C4 |]\n"
        _, _, _, unc_rec = _process_item(("fixture", "fixture", "u1", "fixture:g-u1", "candidate", True, abc, None))
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp)
            (corpus / "classified.jsonl").write_text("", encoding="utf-8")
            (corpus / "uncovered.jsonl").write_text(canonical(unc_rec) + "\n", encoding="utf-8")
            (corpus / "summary.json").write_text(json.dumps(dict(rare_mode_ingestion=dict(omr_added=1))), encoding="utf-8")

            old_argv = sys.argv
            try:
                sys.argv = ["ingest_lossless_r5.py", "--out", str(corpus), "--workers", "1"]
                with contextlib.redirect_stdout(io.StringIO()):
                    ingest_lossless_r5.main()
                rows_1 = [json.loads(line) for line in (corpus / "classified.jsonl").read_text().splitlines() if line]
                summary_1 = json.loads((corpus / "summary.json").read_text())
                self.assertEqual(len(rows_1), 1)
                self.assertEqual(summary_1["rare_mode_ingestion"], dict(omr_added=1))
                self.assertEqual(summary_1["lossless_r5_ingestion"]["added_clean_scale_compatible"], 1)

                with contextlib.redirect_stdout(io.StringIO()):
                    ingest_lossless_r5.main()
                rows_2 = [json.loads(line) for line in (corpus / "classified.jsonl").read_text().splitlines() if line]
                self.assertEqual(len(rows_2), 1)
                check_state = SummaryState()
                check_state.load_existing(corpus)
                self.assertEqual(check_state.classified_count, 1)
            finally:
                sys.argv = old_argv


if __name__ == "__main__":
    unittest.main()
