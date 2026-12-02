"""Experiment 5 — speaker labeling on Critical Role, scored against the speaker-named subtitles.

One command rebuilds the D&D test set locally and reproduces the --identify results:
  1. download   six 10-minute test clips + the episodes' subtitles (scripts/fetch_clip.sh),
                plus "pool" slices of the same episodes that don't overlap the test clips
  2. samples    cut ~20 s of voice per cast member from the pools, using the subtitles'
                speaker names, and write one roster JSON per episode
  3. run        the real CLI on each test clip:  --identify --align --roster <episode roster>
  4. score      each transcript line vs the subtitle speaker at the line's midpoint

Run (from the repo root; needs HF_TOKEN; ~600 MB of downloads; ~30–60 min on CPU):
  uv run python -m experiments.cr_testset
  uv run python -m experiments.cr_testset --baseline         # also score default clustering
  uv run python -m experiments.cr_testset --stage score       # re-score existing outputs

Audio lands in data/ and outputs/ (both gitignored). Critical Role audio is for local research
only — never commit or redistribute it.

Result (2026-12-02, Whisper base): lines 2 s+ correct 96.5% held-out (clustering ~85%);
exu_a was used for tuning and is left out of the held-out total.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "outputs"
SR, TRIM, SAMPLE_SECONDS = 16000, 0.15, 20.0
TUNING_CLIP = "exu_a"

# (YouTube id, test clips (name, start s), voice pools (start s, length s), cast)
EPISODES = {
    "exu": ("KlIkkeWmVvA", [("exu_a", 1200), ("exu_b", 1800)], [(0, 1200), (2400, 3600)],
            ["Aabria", "Brennan", "Lou", "Luis", "Marisha", "Sam", "Travis"]),
    "c2e1": ("byva0hOj8CU", [("c2e1_a", 6900), ("c2e1_b", 9900)], [(2100, 1800)],
             ["Ashley", "Laura", "Liam", "Marisha", "Matt", "Sam", "Taliesin", "Travis"]),
    "c3e1": ("P8pLvV3FjPc", [("c3e1_a", 7200), ("c3e1_b", 12600)], [(5700, 1200), (8100, 600)],
             ["Ashley", "Laura", "Liam", "Marisha", "Matt", "Robbie", "Sam", "Taliesin", "Travis"]),
}
CLIP_SECONDS = 600


# ---------- subtitles ----------
ALIASES = {"Bnnan": "Brennan", "San": "Sam"}   # typos in the published subtitles
NAME = re.compile(r"\b([A-Z]{2,}(?: (?:and|AND) [A-Z]{2,})*):")


def load_subtitles(srt: Path, start: float, length: float) -> list[tuple[float, float, str, str]]:
    """(start, end, speaker, text) for cues in [start, start + length), times relative to `start`.
    Critical Role subtitles name the speaker (e.g. "LAURA:") only when it changes, so the name
    carries forward; a cue naming several people ("TRAVIS: Oh! AABRIA: Yes!") is credited to the
    first, and the last one carries forward."""
    cues = re.findall(r"(\d+):(\d+):(\d+),(\d+) --> (\d+):(\d+):(\d+),(\d+)\n(.*?)(?:\n\n|\Z)", srt.read_text(), re.S)
    t = lambda h, m, s, ms: int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000
    fix = lambda n: ALIASES.get(n.title(), n.title())
    out, who = [], None
    for c in cues:
        a, b = t(*c[0:4]) - start, t(*c[4:8]) - start
        text = " ".join(c[8].splitlines())
        names = NAME.findall(text)
        first = fix(names[0].split()[0]) if names and text.startswith(names[0]) else who
        if 0 <= a < length and first and not text.startswith("("):
            out.append((a, min(b, length), first, text))
        if names:
            who = fix(names[-1].split()[-1])
    return out


# ---------- stages ----------
def download() -> None:
    for ep, (vid, clips, pools, _) in EPISODES.items():
        jobs = [(name, start, CLIP_SECONDS) for name, start in clips]
        jobs += [(f"{ep}_pool{i}", start, length) for i, (start, length) in enumerate(pools)]
        for name, start, length in jobs:
            if (DATA / f"crtest_{name}.wav").exists():
                continue
            hms = lambda s: f"{int(s // 3600):02d}:{int(s % 3600 // 60):02d}:{int(s % 60):02d}"
            print(f"[download] {name}: {vid} {hms(start)} +{hms(length)}", flush=True)
            r = subprocess.run(["bash", "scripts/fetch_clip.sh", vid, hms(start), hms(length), f"crtest_{name}"],
                               cwd=ROOT, capture_output=True, text=True)
            if r.returncode != 0 or not (DATA / f"crtest_{name}.wav").exists():
                # yt-dlp prints harmless "PO Token" warnings on success; only show its output on failure
                sys.exit(f"download failed for {name}:\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
        first = DATA / f"crtest_{clips[0][0]}.en.srt"
        srt = DATA / f"crtest_{ep}.en.srt"
        if not srt.exists():
            srt.write_text(first.read_text())   # every download carries the whole episode's subtitles


def build_samples() -> None:
    """~20 s per cast member from that episode's pools: their longest subtitle lines (>= 1.5 s),
    trimmed 0.15 s at each edge, concatenated."""
    import numpy as np
    import soundfile as sf

    for ep, (_, _, pools, cast) in EPISODES.items():
        roster_path = DATA / f"crtest_{ep}_roster.json"
        if roster_path.exists():
            continue
        srt = DATA / f"crtest_{ep}.en.srt"
        audio = [sf.read(DATA / f"crtest_{ep}_pool{i}.wav", dtype="float32")[0] for i in range(len(pools))]
        spans = defaultdict(list)
        for k, (start, length) in enumerate(pools):
            for a, b, who, _ in load_subtitles(srt, start, length):
                if who in cast and b - a >= 1.5:
                    spans[who].append((k, a + TRIM, b - TRIM))
        voices = DATA / f"crtest_{ep}_voices"
        voices.mkdir(exist_ok=True)
        players = []
        for who in cast:
            chunks, total = [], 0.0
            for k, a, b in sorted(spans[who], key=lambda s: s[1] - s[2]):   # longest first
                chunks.append(audio[k][int(a * SR):int(b * SR)])
                total += b - a
                if total >= SAMPLE_SECONDS:
                    break
            if not chunks:
                print(f"[samples] {ep}: no solo lines for {who} in the pools — left out of the roster")
                continue
            path = voices / f"{who}.wav"
            sf.write(path, np.concatenate(chunks)[: int(SAMPLE_SECONDS * SR)], SR)
            players.append({"player_name": who, "enroll_wav": str(path.relative_to(ROOT))})
            print(f"[samples] {ep}: {who:9} {min(total, SAMPLE_SECONDS):4.1f} s", flush=True)
        roster_path.write_text(json.dumps({"players": players}, indent=1))


def run(model: str, baseline: bool) -> None:
    for ep, (_, clips, _, _) in EPISODES.items():
        for name, _ in clips:
            for mode, flags in (("identify", ["--roster", str(DATA / f"crtest_{ep}_roster.json"), "--identify", "--align"]),
                                ("baseline", [])):
                if mode == "baseline" and not baseline:
                    continue
                out = OUT / f"cr_testset_{mode}"
                if (out / f"crtest_{name}.transcript.json").exists():
                    continue
                print(f"[run] {name} ({mode})", flush=True)
                subprocess.run([sys.executable, "-m", "dnd_notetaker.cli", "--audio", str(DATA / f"crtest_{name}.wav"),
                                "--model", model, "--out", str(out), *flags], cwd=ROOT, check=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def score() -> None:
    def tally(mode):
        res = {}
        for ep, (_, clips, _, cast) in EPISODES.items():
            for name, start in clips:
                path = OUT / f"cr_testset_{mode}" / f"crtest_{name}.transcript.json"
                if not path.exists():
                    continue
                lines = [s for s in json.loads(path.read_text())["segments"] if s["text"].strip()]
                subs = load_subtitles(DATA / f"crtest_{ep}.en.srt", start, CLIP_SECONDS + 5)
                at = lambda x: min(subs, key=lambda c: 0 if c[0] <= x < c[1] else min(abs(x - c[0]), abs(x - c[1])))[2]
                truth = [at((s["start"] + s["end"]) / 2) for s in lines]
                if mode == "identify":
                    pred = [s["player_name"] for s in lines]
                else:   # anonymous groups: name each after the person it holds most (best case)
                    cnt = Counter((s["speaker"], t) for s, t in zip(lines, truth) if s["speaker"])
                    named, used = {}, set()
                    for (g, t), _ in cnt.most_common():
                        if g not in named and t not in used:
                            named[g], used = t, used | {t}
                    pred = [named.get(s["speaker"]) for s in lines]
                r = defaultdict(float)
                for s, t, p in zip(lines, truth, pred):
                    if t not in cast:   # e.g. "ALL:" lines
                        continue
                    d, ok, w = s["end"] - s["start"], p == t, len(s["text"].split())
                    r["words_n"] += w; r["words_ok"] += w * ok
                    if d >= 2: r["ge2_n"] += 1; r["ge2_ok"] += ok
                    if d >= 1: r["sec_n"] += d; r["sec_ok"] += d * ok
                res[name] = r
        return res

    pct = lambda rs, k: 100 * sum(r[k + "_ok"] for r in rs) / max(sum(r[k + "_n"] for r in rs), 1)
    for mode in ("identify", "baseline"):
        res = tally(mode)
        if not res:
            continue
        label = "--identify --align" if mode == "identify" else "default clustering (best-case naming)"
        print(f"\n{label}")
        print(f"  {'clip':10} {'lines 2s+':>10} {'speech-time':>12} {'all words':>10}")
        for name, r in res.items():
            note = "  (tuning clip)" if name == TUNING_CLIP else ""
            print(f"  {name:10} {pct([r], 'ge2'):9.1f}% {pct([r], 'sec'):11.1f}% {pct([r], 'words'):9.1f}%{note}")
        held = [r for n, r in res.items() if n != TUNING_CLIP]
        print(f"  {'HELD-OUT':10} {pct(held, 'ge2'):9.1f}% {pct(held, 'sec'):11.1f}% {pct(held, 'words'):9.1f}%")
        (OUT / f"cr_testset_{mode}" / "scores.json").write_text(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description="Rebuild the Critical Role test set and score speaker labeling")
    ap.add_argument("--stage", choices=["all", "download", "samples", "run", "score"], default="all")
    ap.add_argument("--model", default="base", help="Whisper model (results above use base)")
    ap.add_argument("--baseline", action="store_true", help="also run and score default clustering")
    args = ap.parse_args()
    if args.stage in ("all", "download"): download()
    if args.stage in ("all", "samples"): build_samples()
    if args.stage in ("all", "run"): run(args.model, args.baseline)
    if args.stage in ("all", "score"): score()


if __name__ == "__main__":
    main()
