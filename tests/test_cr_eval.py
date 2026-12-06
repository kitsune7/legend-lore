"""Unit tests for the CHR-12 evaluation helpers. No audio, models or network."""
import tempfile
import unittest
from pathlib import Path

from experiments import cr_eval as ev

SRT = """1
00:00:59,000 --> 00:01:00,500
MATT: Before the clip.

2
00:01:00,000 --> 00:01:02,000
MATT: Roll for initiative!

3
00:01:02,000 --> 00:01:03,000
(laughter)

4
00:01:03,000 --> 00:01:05,500
LAURA and SAM: I'm "fine," thanks.

5
00:01:05,500 --> 00:01:07,000
still Sam talking

"""


class NormalizeTests(unittest.TestCase):
    def test_strips_tags_directions_and_punctuation(self):
        self.assertEqual(ev.normalize('LAURA and SAM: I’m "fine," thanks. (laughter)', strip_speakers=True),
                         "i'm fine thanks")

    def test_keeps_text_when_not_stripping_speakers(self):
        self.assertEqual(ev.normalize("Okay. Roll for initiative!"), "okay roll for initiative")

    def test_quote_marks_are_not_words(self):
        self.assertEqual(ev.normalize("'hello' rogue's"), "hello rogue's")


class SubtitleCueTests(unittest.TestCase):
    def test_window_and_relative_times(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.srt"
            p.write_text(SRT)
            cues = ev.subtitle_cues(p, 60.0, 6.0)
        self.assertEqual([round(a, 1) for a, _, _ in cues], [0.0, 2.0, 3.0, 5.5])
        self.assertEqual(cues[-1][1], 6.0)   # clipped to the window
        self.assertEqual(cues[1][2], "(laughter)")


class WerTests(unittest.TestCase):
    def test_counts(self):
        c = ev.wer_counts("roll for initiative now", "roll for the initiative")
        self.assertEqual(c["ref_words"], 4)
        self.assertAlmostEqual(ev.wer_of(c), 0.5)

    def test_empty_reference(self):
        c = ev.wer_counts("", "words here")
        self.assertEqual((c["ref_words"], c["ins"]), (0, 2))
        self.assertIsNone(ev.wer_of(c))


class ClassificationTests(unittest.TestCase):
    def test_accuracy_and_macro_f1_perfect(self):
        t = ["Matt", "Laura", "Matt"]
        self.assertEqual(ev.accuracy(t, t), 1.0)
        self.assertEqual(ev.macro_f1(t, t), 1.0)

    def test_majority_predictor_macro_f1(self):
        t = ["Matt"] * 6 + ["Laura"] * 2 + ["Sam"] * 2
        p = ["Matt"] * 10
        self.assertAlmostEqual(ev.accuracy(t, p), 0.6)
        # Matt F1 = 2*6/(12+4) = 0.75; Laura, Sam = 0
        self.assertAlmostEqual(ev.macro_f1(t, p), 0.25)

    def test_unknown_costs_recall(self):
        self.assertAlmostEqual(ev.macro_f1(["Matt", "Matt"], ["Matt", "unknown"]), 2 / 3)

    def test_empty(self):
        self.assertIsNone(ev.accuracy([], []))
        self.assertIsNone(ev.macro_f1([], []))

    def test_best_case_naming_one_person_per_cluster(self):
        groups = ["S0", "S0", "S0", "S1", "S1", "S2"]
        truth = ["Matt", "Matt", "Laura", "Matt", "Sam", "Laura"]
        named = ev.best_case_naming(groups, truth)
        self.assertEqual(named["S0"], "Matt")
        self.assertNotEqual(named.get("S1"), "Matt")
        self.assertEqual(named["S2"], "Laura")


class DerRateTests(unittest.TestCase):
    def test_rates(self):
        r = ev.der_rates({"total": 100.0, "miss": 10.0, "fa": 5.0, "conf": 5.0})
        self.assertAlmostEqual(r["der"], 0.2)
        self.assertAlmostEqual(r["miss"], 0.1)


if __name__ == "__main__":
    unittest.main()
