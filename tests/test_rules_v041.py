"""Boundary fixtures for explicit native/tuplet subdivision and peak acceptance."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import assess
from solfege.rules.score import STANDARD, label_score


class GridBoundaryTests(unittest.TestCase):
    def label(self, body, meter="4/4", unit="1/16"):
        result = label_score(f"M:{meter}\nL:{unit}\nK:C\n{body}\n")
        self.assertEqual((result["status"], result["holds"]), ("classified", []))
        return result

    def test_single_ordinary_event_is_not_a_native_subdivision(self):
        for body, grade in (
            ("(3CCC C2 C4 C4 C4 |]", 2),
            ("C2 (3CCC C4 C4 C4 |]", 2),
            ("(3CCC C2 (3CCC C2 C8 |]", 3),
        ):
            with self.subTest(body=body):
                result = self.label(body)
                self.assertEqual((result["rhythm"], result["rhythm_peak"]), (grade, 3))

    def test_explicit_subdivision_in_both_orders_and_with_rest(self):
        for body in ("(3CCC C C C4 C4 C4 |]", "C C (3CCC C4 C4 C4 |]",
                     "(3CCC z C C4 C4 C4 |]", "C z (3CCC C4 C4 C4 |]"):
            with self.subTest(body=body):
                result = self.label(body)
                self.assertEqual((result["rhythm"], result["rhythm_peak"]), (4, 5))
                mixed = [e for e in result["evidence"] if e["skill"] == "same_beat_incompatible_grids"]
                self.assertTrue(mixed[0]["locations"])
                self.assertEqual(len(mixed[0]["ordinary_note_indices"]), 2)

    def test_tie_fragments_do_not_supply_subdivision(self):
        plain = self.label("(3CCC C2 (3CCC C2 C8 |]")
        tied = self.label("(3CCC C-C (3CCC C-C C8 |]")
        self.assertEqual((tied["rhythm"], tied["rhythm_peak"]), (3, 3))
        self.assertEqual(plain["rhythm"], tied["rhythm"])

    def test_separate_beats_do_not_mix(self):
        result = self.label("C C C C (3C2C2C2 C8 |]")
        self.assertEqual((result["rhythm"], result["rhythm_peak"]), (2, 3))

    def test_long_beat_units_are_separate_but_counts_use_basic_beats(self):
        # A quarter-note triplet and ordinary eighths in different half-beats.
        separate = self.label("(3C2C2C2 C2 C2 C8 |]", meter="2/2")
        self.assertEqual((separate["rhythm"], separate["rhythm_peak"]), (2, 3))
        # Two actual switches in one half-note beat count only once.
        same = self.label("C C (3CCC C C (3CCC C8 |]", meter="2/2")
        self.assertEqual((same["rhythm"], same["rhythm_peak"]), (4, 5))
        profile = next(e for e in same["evidence"] if e["skill"] == "rhythm_profile")
        self.assertEqual(profile["counts"][5], 1)

    def test_compound_native_thirds_need_their_own_boundary(self):
        for body, expected in (
            ("(2CC C3 C6 |]", (2, 3)),
            ("(2CC C C C C6 |]", (4, 5)),
            ("C C C (2CC C6 |]", (4, 5)),
            ("(2CC C C C (2CC C C C |]", (5, 5)),
            ("(2CC C-C-C C6 |]", (2, 3)),
        ):
            with self.subTest(body=body):
                result = self.label(body, meter="6/8")
                self.assertEqual((result["rhythm"], result["rhythm_peak"]), expected)

    def test_density_changes_with_length_but_grade_does_not(self):
        short = self.label("(3C2C2C2 (3C2C2C2 C8 |]")
        long = self.label("(3C2C2C2 (3C2C2C2 C8 | C16 |]")
        a, b = [next(e for e in r["evidence"] if e["skill"] == "rhythm_profile")
                for r in (short, long)]
        self.assertEqual(short["rhythm"], long["rhythm"])
        self.assertEqual((a["analyzed_beats"], b["analyzed_beats"]), (4, 8))
        self.assertEqual((a["trigger_density"][3], b["trigger_density"][3]), (0.5, 0.25))
        self.assertEqual(a["longest_runs"][3], 2)

    def test_pickup_counts_only_occupied_basic_beats(self):
        result = self.label("C2 | C16 |]")
        profile = next(e for e in result["evidence"] if e["skill"] == "rhythm_profile")
        self.assertEqual(profile["analyzed_beats"], 5)
        self.assertEqual(profile["trigger_counts"][2], 1)


class PeakAcceptanceTests(unittest.TestCase):
    def test_pitch_peak_is_checked_separately_from_grade(self):
        abc = "M:4/4\nL:1/4\nK:C\nC D E F | G F E D | F D E C | D4 |]\n"
        request = dict(task="declared", P=1, R=1, B=4, M="4/4", tonic="C", mode="major")
        for ceiling, expected in ((None, True), (1, False), (2, True)):
            checks = assess(abc, "eos", request, max_pitch_peak=ceiling)
            self.assertTrue(checks["P"])
            self.assertEqual(checks["actual_P_peak"], 2)
            self.assertEqual(checks["all_conditions"], expected)

    def test_rhythm_peak_rejection_does_not_change_grade_match(self):
        abc = "M:4/4\nL:1/16\nK:C\n(3CCC C2 C4 C4 C4 |]\n"
        request = dict(task="declared", P=1, R=2, B=1, M="4/4", tonic="C", mode="major")
        checks = assess(abc, "eos", request, max_rhythm_peak=2)
        self.assertTrue(checks["R"])
        self.assertEqual(checks["actual_R_peak"], 3)
        self.assertFalse(checks["R_peak_within_limit"])
        self.assertFalse(checks["all_conditions"])

    def test_invalid_limits_are_not_silently_ignored(self):
        for ceiling in (0, 6, True, 2.5):
            with self.assertRaises(ValueError):
                assess("", "eos", {}, max_pitch_peak=ceiling)

    def test_version_changed(self):
        self.assertEqual(STANDARD, "dual-gradient-v0.4.1")


if __name__ == "__main__":
    unittest.main()
