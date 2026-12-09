import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from experiments import cr_testset


class DownloadTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.srt = self.data / "crtest_exu.en.srt"
        self.captions = b"1\n00:00:01,000 --> 00:00:03,000\nBRENNAN: Welcome.\n"
        episodes = {"exu": {"video": "video-id", "clips": [("exu_a", 20, 10)], "pools": [(0, 20)]}}
        config = patch.multiple(cr_testset, DATA=self.data, EPISODES=episodes)
        config.start()
        self.addCleanup(config.stop)
        for name, length in (("exu_a", 10), ("exu_pool0", 20)):
            self.write_wav(name, length)

    def write_wav(self, name, seconds):
        sf.write(self.data / f"crtest_{name}.wav", np.zeros(seconds * cr_testset.SR), cr_testset.SR)

    def test_missing_first_clip_subtitles_reuses_cached_pool_subtitles(self):
        (self.data / "crtest_exu_pool0.en.srt").write_bytes(self.captions)
        with patch.object(subprocess, "run") as run:
            cr_testset.download()
        self.assertEqual(self.srt.read_bytes(), self.captions)
        run.assert_not_called()

    def test_no_cached_subtitles_fetches_only_subtitles(self):
        def fetch(args, **kwargs):
            if args[2:] == ["--subtitles-only", "video-id", "crtest_exu"]:
                self.srt.write_bytes(self.captions)
            return subprocess.CompletedProcess(args, 0, "", "")

        with patch.object(subprocess, "run", side_effect=fetch):
            cr_testset.download()
        self.assertEqual(self.srt.read_bytes(), self.captions)

    def test_subtitle_fetch_without_output_reports_missing_manual_subtitles(self):
        result = subprocess.CompletedProcess([], 0, "No subtitles available", "")
        with patch.object(subprocess, "run", return_value=result):
            with self.assertRaisesRegex(SystemExit, "exu: expected manual English subtitles") as error:
                cr_testset.download()
        self.assertIn("No subtitles available", str(error.exception))

    def test_short_cached_clip_is_replaced(self):
        self.srt.write_bytes(self.captions)
        self.write_wav("exu_a", 3)

        def fetch(args, **kwargs):
            self.write_wav(args[-1].removeprefix("crtest_"), 10)
            return subprocess.CompletedProcess(args, 0, "", "")

        with patch.object(subprocess, "run", side_effect=fetch):
            cr_testset.download()
        self.assertEqual(sf.info(self.data / "crtest_exu_a.wav").duration, 10)

    def test_successful_fetch_with_short_pool_reports_expected_duration(self):
        self.write_wav("exu_pool0", 5)
        with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", "")):
            with self.assertRaisesRegex(SystemExit, r"exu_pool0: expected 20\.0s, found 5\.0s"):
                cr_testset.download()


class SampleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.pool = root / "crtest_exu_pool0.wav"
        self.roster = root / "crtest_exu_roster.json"
        self.srt = root / "crtest_exu.en.srt"
        self.srt.write_text("1\n00:00:02,500 --> 00:00:04,000\nBRENNAN: Welcome.\n")
        patcher = patch.multiple(cr_testset, ROOT=root, DATA=root, EPISODES={
            "exu": {"pools": [(0, 4)], "cast": ["Brennan"]},
        })
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_short_pool_cannot_generate_enrollment(self):
        sf.write(self.pool, np.zeros(cr_testset.SR), cr_testset.SR)
        with self.assertRaisesRegex(SystemExit, r"expected 4\.0s, found 1\.0s.*--stage download"):
            cr_testset.build_samples()
        self.assertFalse(self.roster.exists())

    def test_empty_cached_enrollment_is_rebuilt(self):
        sf.write(self.pool, np.ones(4 * cr_testset.SR), cr_testset.SR)
        wav = self.pool.parent / "crtest_exu_voices/Brennan.wav"
        wav.parent.mkdir()
        sf.write(wav, np.empty(0), cr_testset.SR)
        self.roster.write_text(json.dumps({"players": [
            {"player_name": "Brennan", "enroll_wav": str(wav.relative_to(self.pool.parent))},
        ]}))

        cr_testset.build_samples()

        self.assertAlmostEqual(sf.info(wav).duration, 1.2)

    def test_subtitle_beyond_tolerated_pool_end_does_not_produce_empty_wav(self):
        self.srt.write_text("1\n00:00:03,950 --> 00:00:05,500\nBRENNAN: Welcome.\n")
        sf.write(self.pool, np.ones(4 * cr_testset.SR), cr_testset.SR)
        with self.assertRaisesRegex(SystemExit, "no usable solo lines"):
            cr_testset.build_samples()
        self.assertFalse(self.roster.exists())
        self.assertFalse((self.pool.parent / "crtest_exu_voices/Brennan.wav").exists())


class RunTests(unittest.TestCase):
    def test_identify_failure_reports_child_error_with_baseline_enabled(self):
        run_child = subprocess.run

        def child_cli(args, **kwargs):
            return run_child([sys.executable, "-c", "raise RuntimeError('sample decode failed')"], **kwargs)

        with tempfile.TemporaryDirectory() as tmp, patch.multiple(
            cr_testset, OUT=Path(tmp), EPISODES={"exu": {"clips": [("exu_a", 20, 10)]}},
        ), patch.object(subprocess, "run", side_effect=child_cli):
            with self.assertRaisesRegex(SystemExit, r"exu_a \(identify\) failed \(exit 1\)") as error:
                cr_testset.run("base", baseline=True)
        self.assertIn("RuntimeError: sample decode failed", str(error.exception))
