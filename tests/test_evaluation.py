"""Relative major and minor share a scale but must keep their requested key."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate import assess
from solfege.rules.score import label_score


class EvaluationTests(unittest.TestCase):
    def test_relative_key_does_not_pass_declared_request(self):
        request = dict(task="declared", P=1, R=1, B=4, M="4/4", tonic="C", mode="major")
        for key, matches in (("C", True), ("Am", False)):
            with self.subTest(key=key):
                abc = f"M:4/4\nL:1/4\nK:{key}\nC D E F | E D C2 | C D E D | C4 |]\n"
                checks = assess(abc, "eos", request)
                self.assertTrue(checks["scale"])
                self.assertTrue(checks["P"] and checks["R"])
                self.assertEqual(checks["declared_key"], matches)
                self.assertEqual(checks["all_conditions"], matches)


class RepeatTests(unittest.TestCase):
    def test_repeat_is_recorded_not_held(self):
        label = label_score("M:4/4\nL:1/4\nK:C\n|: C D E F | G F E D :| C D E F | G4 |]\n")
        self.assertEqual(label["status"], "classified")
        self.assertEqual(label["holds"], [])
        self.assertTrue(label["length"]["has_repeats"])


class PitchShareTests(unittest.TestCase):
    HEAD = "M:4/4\nL:1/4\nK:C\n"

    def label(self, body):
        return label_score(self.HEAD + body + "\n")

    def test_isolated_leap_keeps_peak_but_not_grade(self):
        label = self.label("C D E F | G F E D | F D E C | D4 |]")
        self.assertEqual((label["pitch"], label["pitch_peak"]), (1, 2))

    def test_tonic_triad_thirds_are_easy(self):
        label = self.label("C E G E | C4 |]")
        self.assertEqual((label["pitch"], label["pitch_peak"]), (1, 1))
        self.assertEqual(label_score("M:4/4\nL:1/4\nK:Am\nA c e c | A4 |]\n")["pitch"], 1)
        self.assertEqual(self.label("D F D F | D4 |]")["pitch"], 2)

    def test_leap_share_raises_grade(self):
        self.assertEqual(self.label("D F D F | D4 |]")["pitch"], 2)
        self.assertEqual(self.label("C c G c | G4 |]")["pitch"], 3)
        self.assertEqual(self.label("C A G A | G4 |]")["pitch"], 4)

    def test_single_chain_is_peak_five_but_grade_four(self):
        label = self.label("C A e2 | z4 | z4 | z4 |]")
        self.assertEqual((label["pitch"], label["pitch_peak"]), (4, 5))

    def test_chain_count_gives_p5(self):
        label = self.label("C A e A | C A e A | C A e A |]")
        self.assertEqual(label["pitch"], 5)

    def test_octave_jump_is_still_held(self):
        label = self.label("C d'2 z | C4 |]")
        self.assertEqual((label["pitch"], label["holds"]), (None, ["jump_over_octave"]))


class RhythmCoverageTests(unittest.TestCase):
    def test_compound_dotted_rhythm_is_graded(self):
        label = label_score("M:6/8\nL:1/8\nK:G\nA>A z2 B2 | c6 |]\n")
        self.assertEqual((label["status"], label["rhythm_peak"], label["holds"]), ("classified", 2, []))

    def test_long_beat_sixteenths_are_graded(self):
        label = label_score("M:2/2\nL:1/8\nK:C\nC/D/E/F/G2 G2 B2 | C8 |]\n")
        self.assertEqual((label["rhythm_peak"], label["holds"]), (2, []))

    def test_half_beat_tuplet_is_not_a_grid_switch(self):
        for abc in (
            "M:2/2\nL:1/8\nK:G\n(3GGG G2 G4 | G8 |]\n",
            "M:2/2\nL:1/8\nK:C\nC2 (3CDE F2 C2 | C8 |]\n",
        ):
            with self.subTest(abc=abc):
                label = label_score(abc)
                self.assertEqual((label["rhythm_peak"], label["holds"]), (3, []))

    def test_duple_and_triplet_in_one_beat_keeps_peak_five(self):
        label = label_score("M:4/4\nL:1/16\nK:C\nC D (3EFG C4 C8 | C16 |]\n")
        self.assertEqual((label["rhythm"], label["rhythm_peak"]), (4, 5))


class RhythmCountTests(unittest.TestCase):
    def label(self, body, meter="4/4", unit="1/8"):
        label = label_score(f"M:{meter}\nL:{unit}\nK:C\n{body}\n")
        self.assertEqual(label["status"], "classified", label)
        self.assertEqual(label["holds"], [])
        return label

    def profile(self, label):
        return next(e for e in label["evidence"] if e["skill"] == "rhythm_profile")

    def test_ordinary_rhythm_stays_one(self):
        label = self.label("C2 D2 E2 F2 | C8 |]")
        self.assertEqual((label["rhythm"], label["rhythm_peak"]), (1, 1))
        self.assertEqual(self.profile(label)["counts"], {2: 0, 3: 0, 4: 0, 5: 0})

    def test_subdivision_needs_two_distinct_beats(self):
        for body, grade, count in (
            ("C/D/E/F/ G2 E2 C2 | C8 |]", 1, 1),
            ("C/D/E/F/ G/A/B/c/ E2 C2 | C8 |]", 2, 2),
        ):
            with self.subTest(body=body):
                label = self.label(body)
                self.assertEqual((label["rhythm"], label["rhythm_peak"]), (grade, 2))
                self.assertEqual(self.profile(label)["counts"][2], count)

    def test_tuplets_need_two_distinct_beats(self):
        for body, grade, count in (
            ("(3CDE F2 E2 C2 | C8 |]", 2, 1),
            ("(3CDE F2 (3EDC C2 | C8 |]", 3, 2),
        ):
            with self.subTest(body=body):
                label = self.label(body)
                self.assertEqual((label["rhythm"], label["rhythm_peak"]), (grade, 3))
                self.assertEqual(self.profile(label)["counts"][3], count)

    def test_two_tuplet_groups_in_one_beat_count_once(self):
        label = self.label("(3CDE (3EDC C4 | C8 |]", meter="2/2")
        self.assertEqual((label["rhythm"], label["rhythm_peak"]), (2, 3))
        self.assertEqual(self.profile(label)["counts"][3], 1)

    def test_separate_simple_syncopations_need_two_beats(self):
        for body, grade in (
            ("C D2 E F2 G2 | C8 |]", 2),
            ("C D2 E F2 G2 | C D2 E F2 G2 | C8 |]", 3),
        ):
            with self.subTest(body=body):
                label = self.label(body)
                self.assertEqual((label["rhythm"], label["rhythm_peak"]), (grade, 3))

    def test_consecutive_syncopation_counts_pairs_not_evidence_rows(self):
        for body, grade, count in (
            ("C D2 E2 F G2 | C8 |]", 3, 1),
            ("C D2 E2 F2 G | C8 |]", 4, 2),
        ):
            with self.subTest(body=body):
                label = self.label(body)
                self.assertEqual((label["rhythm"], label["rhythm_peak"]), (grade, 4))
                self.assertEqual(self.profile(label)["counts"][4], count)

    def test_crossbar_ties_need_two_onset_beats(self):
        for body, grade, count in (
            ("C2 C2 C2 C C- | C C C2 C2 C2 | C8 |]", 3, 1),
            ("C2 C2 C2 C C- | C C C2 C2 C C- | C C C2 C2 C2 | C8 |]", 4, 2),
        ):
            with self.subTest(body=body):
                label = self.label(body)
                self.assertEqual((label["rhythm"], label["rhythm_peak"]), (grade, 4))
                self.assertEqual(self.profile(label)["counts"][4], count)

    def test_tie_fragments_do_not_add_occurrences(self):
        a = self.label("C2 C2 C2 C C- | C7 C | C8 |]")
        b = self.label("C2 C2 C2 C C- | C2- C2- C2- C C | C8 |]")
        self.assertEqual((a["rhythm"], b["rhythm"]), (3, 3))
        self.assertEqual(self.profile(a)["counts"], self.profile(b)["counts"])

    def test_a_long_tie_is_one_event_not_every_crossed_beat(self):
        label = self.label("C2 C2 C2 C C- | C8- | C2 D2 E2 F2 | C8 |]")
        self.assertEqual((label["rhythm"], label["rhythm_peak"]), (3, 4))
        self.assertEqual(self.profile(label)["counts"][4], 1)

    def test_irregular_tuplets_need_two_distinct_beats(self):
        for body, grade in (
            ("(3CzE F2 E2 C2 | C8 |]", 3),
            ("(3CzE F2 (3EzC C2 | C8 |]", 4),
        ):
            with self.subTest(body=body):
                label = self.label(body)
                self.assertEqual((label["rhythm"], label["rhythm_peak"]), (grade, 4))

    def test_mixed_grid_evidence_is_deduplicated(self):
        for body, grade, count in (
            ("C D (3EFG C4 C8 | C16 |]", 4, 1),
            ("C D (3EFG C D (3EFG C8 | C16 |]", 5, 2),
        ):
            with self.subTest(body=body):
                label = self.label(body, unit="1/16")
                self.assertEqual((label["rhythm"], label["rhythm_peak"]), (grade, 5))
                self.assertEqual(self.profile(label)["counts"], {2: 0, 3: 0, 4: 0, 5: count})

    def test_grace_notes_are_counted_by_beat(self):
        for body, grade, count in (
            ("{C}D E F G | C4 |]", 2, 1),
            ("{CD}E F G A | C4 |]", 2, 1),
            ("{C}D E {F}G A | C4 |]", 3, 2),
        ):
            with self.subTest(body=body):
                label = self.label(body, unit="1/4")
                self.assertEqual((label["rhythm"], label["rhythm_peak"]), (grade, 3))
                self.assertEqual(self.profile(label)["counts"][3], count)

    def test_harder_beats_also_support_lower_thresholds(self):
        label = self.label("(3CDE F2 (3EzC C2 | C8 |]")
        self.assertEqual((label["rhythm"], label["rhythm_peak"]), (3, 4))
        self.assertEqual(self.profile(label)["counts"], {2: 0, 3: 1, 4: 1, 5: 0})

    def test_compound_meter_uses_the_same_count_rule(self):
        for body, grade in (
            ("C>C z2 E2 | C6 |]", 1),
            ("C>C D E>E F | C6 |]", 2),
        ):
            with self.subTest(body=body):
                label = self.label(body, meter="6/8")
                self.assertEqual((label["rhythm"], label["rhythm_peak"]), (grade, 2))

    def test_easy_bars_do_not_dilute_counts(self):
        a = self.label("(3CDE F2 (3EDC C2 | C8 |]")
        b = self.label("(3CDE F2 (3EDC C2 | C8 | C8 | C8 |]")
        self.assertEqual((a["rhythm"], b["rhythm"]), (3, 3))
        self.assertEqual(self.profile(a)["counts"], self.profile(b)["counts"])

    def test_repeats_are_not_unfolded_into_extra_occurrences(self):
        label = self.label("|: C D2 E F2 G2 :| C8 |]")
        self.assertEqual((label["rhythm"], label["rhythm_peak"]), (2, 3))
        self.assertEqual(self.profile(label)["counts"][3], 1)

    def test_asymmetric_meter_retains_its_structural_floor(self):
        label = self.label("C D E F G | C5 |]", meter="(2+3)/8")
        self.assertEqual((label["rhythm"], label["rhythm_peak"]), (4, 4))
        self.assertEqual(self.profile(label)["floor"], 4)

    def test_invalid_and_uncovered_scores_keep_peak_schema(self):
        for abc in ("M:4/4\nL:1/8\nK:C\nC10 | C8 |]\n", "L:1/8\nK:C\nC8 |]\n"):
            with self.subTest(abc=abc):
                label = label_score(abc)
                self.assertIsNone(label["rhythm"])
                self.assertIsNone(label["rhythm_peak"])

    def test_generated_music_is_assessed_by_grade_not_peak(self):
        abc = "M:4/4\nL:1/8\nK:C\n(3CDE F2 E2 C2 | C8 |]\n"
        label = label_score(abc)
        request = dict(task="declared", P=label["pitch"], R=2, B=2, M="4/4", tonic="C", mode="major")
        checks = assess(abc, "eos", request)
        self.assertTrue(checks["R"])
        self.assertEqual((checks["actual_R"], checks["actual_R_peak"]), (2, 3))


if __name__ == "__main__":
    unittest.main()
