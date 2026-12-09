"""Experiment 6 — full-pipeline evaluation on the Critical Role test set (Linear CHR-12).

Scores the transcripts that experiments/cr_testset.py already produced, against the
speaker-named subtitles, on every metric the project charter lists:

  Diarization   DER (miss / false alarm / confusion), reference = subtitle speaker turns
  Player ID     accuracy and macro-F1 over the cast, lines 1 s+ and 2 s+
  ASR           WER (substitutions / deletions / insertions), reference = subtitle text
  In-character  macro-F1 — not scored yet: the IC/OOC stage (CHR-11) is not built

Systems compared (whichever outputs exist):
  identify    --identify --align with the episode roster (the recommended pipeline)
  baseline    unmodified pyannote clustering; each anonymous cluster is named after the
              person it holds most (best case, the same rule cr_testset uses)
  majority    majority-class predictor: every line goes to whoever talks most in that
              episode's voice-pool slices (never the test clips, so no peeking)

Run after cr_testset (from the repo root; no downloads, no GPU, ~1 min):
  uv run python -m experiments.cr_testset --baseline     # produce the transcripts first
  uv run python -m experiments.cr_eval                   # score them
  uv run python -m experiments.cr_eval --collar 0.5      # more forgiving DER boundaries

Writes outputs/cr_eval/results.json and outputs/cr_eval/results.md (tables for the report).

Caveats, all from using subtitles as ground truth:
- Subtitle cues are timed for reading, not to the millisecond, and never overlap, so DER is
  approximate; the default 0.25 s collar forgives some boundary jitter. Overlapping speech
  shows up as false alarm.
- Subtitles are lightly edited (fillers and false starts dropped, numbers sometimes spelled
  out), so WER is an upper bound on Whisper's real error.
- A cue naming several people ("BRENNAN and TRAVIS:") is credited to the first.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from experiments import cr_testset as ct

SYSTEMS = ("identify", "baseline", "majority")
LABELS = {
    "identify": "--identify --align (roster)",
    "baseline": "pyannote clustering (best-case naming)",
    "majority": "majority-class predictor",
}

# ---------- text normalization (WER) ----------
_SPEAKER = re.compile(r"\b[A-Z]{2,}(?: (?:and|AND|&) [A-Z]{2,})*:")
_BRACKETS = re.compile(r"\([^)]*\)|\[[^\]]*\]")
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "—": " ", "–": " "})


def normalize(text: str, strip_speakers: bool = False) -> str:
    """Lowercase words for WER: drop speaker tags ("LAURA:") and stage directions
    ("(laughter)", "[music]"), keep apostrophes inside words, drop other punctuation."""
    text = text.translate(_QUOTES)
    if strip_speakers:
        text = _SPEAKER.sub(" ", text)
    text = _BRACKETS.sub(" ", text).replace("♪", " ").lower()
    text = re.sub(r"[^\w\s']", " ", text)
    text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)
    return " ".join(text.split())


def subtitle_cues(srt: Path, start: float, length: float) -> list[tuple[float, float, str]]:
    """Every cue (stage directions included) starting in [start, start + length), times relative to start."""
    cues = re.findall(r"(\d+):(\d+):(\d+),(\d+) --> (\d+):(\d+):(\d+),(\d+)\n(.*?)(?:\n\n|\Z)", srt.read_text(), re.S)
    t = lambda h, m, s, ms: int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000
    out = []
    for c in cues:
        a, b = t(*c[0:4]) - start, t(*c[4:8]) - start
        if 0 <= a < length:
            out.append((a, min(b, length), " ".join(c[8].splitlines())))
    return out


def wer_counts(reference: str, hypothesis: str) -> dict:
    import jiwer

    if not reference.split():
        return {"ref_words": 0, "sub": 0, "del": 0, "ins": len(hypothesis.split())}
    o = jiwer.process_words(reference, hypothesis or "")
    return {"ref_words": o.hits + o.substitutions + o.deletions,
            "sub": o.substitutions, "del": o.deletions, "ins": o.insertions}


def wer_of(c: dict) -> float | None:
    return (c["sub"] + c["del"] + c["ins"]) / c["ref_words"] if c["ref_words"] else None


# ---------- classification (player ID) ----------
def accuracy(truth: list, pred: list) -> float | None:
    return sum(t == p for t, p in zip(truth, pred)) / len(truth) if truth else None


def macro_f1(truth: list, pred: list) -> float | None:
    """Unweighted mean F1 over the classes that occur in `truth`. A prediction that is no class
    (None / "unknown" / a wrong name) costs recall for the true class and precision for the
    predicted one, so abstaining is never free."""
    classes = sorted(set(truth))
    if not classes:
        return None
    f1s = []
    for c in classes:
        tp = sum(t == c and p == c for t, p in zip(truth, pred))
        fp = sum(t != c and p == c for t, p in zip(truth, pred))
        fn = sum(t == c and p != c for t, p in zip(truth, pred))
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(f1s) / len(f1s)


def best_case_naming(groups: list, truth: list) -> dict:
    """Name each anonymous cluster after the person it holds most, one person per cluster
    (greedy, largest overlap first) — identical to cr_testset's baseline rule."""
    cnt = Counter((g, t) for g, t in zip(groups, truth) if g)
    named, used = {}, set()
    for (g, t), _ in cnt.most_common():
        if g not in named and t not in used:
            named[g], used = t, used | {t}
    return named


def majority_speaker(ep: dict, srt: Path) -> str:
    """Whoever has the most subtitle speech time in the episode's voice pools (not the test clips)."""
    talk = Counter()
    for start, length in ep["pools"]:
        for a, b, who, _ in ct.load_subtitles(srt, start, length):
            if who in ep["cast"]:
                talk[who] += b - a
    return talk.most_common(1)[0][0]


# ---------- diarization ----------
def reference_turns(subs, cast) -> list[tuple[float, float, str]]:
    return [(a, b, who) for a, b, who, _ in subs if who in cast and b > a]


def der_components(ref_turns, hyp_rttm: Path, length: float, collar: float) -> dict:
    from pyannote.core import Annotation, Segment, Timeline
    from pyannote.metrics.diarization import DiarizationErrorRate

    from dnd_notetaker.evaluate import load_annotation

    ref = Annotation()
    for i, (a, b, who) in enumerate(ref_turns):
        ref[Segment(a, b), i] = who
    hyp = load_annotation(hyp_rttm)
    uem = Timeline([Segment(0, length)])
    d = DiarizationErrorRate(collar=collar)(ref, hyp, uem=uem, detailed=True)
    return {"total": d["total"], "miss": d["missed detection"], "fa": d["false alarm"],
            "conf": d["confusion"], "clusters": len(hyp.labels())}


def der_rates(c: dict) -> dict:
    tot = c["total"] or 1.0
    return {"der": (c["miss"] + c["fa"] + c["conf"]) / tot,
            "miss": c["miss"] / tot, "fa": c["fa"] / tot, "conf": c["conf"] / tot}


# ---------- per clip ----------
def score_clip(ep: dict, name: str, start: float, length: float, srt: Path, collar: float) -> dict:
    cast = ep["cast"]
    subs = ct.load_subtitles(srt, start, length + 5)
    in_clip = [c for c in subs if c[0] < length]
    at = lambda x: min(subs, key=lambda c: 0 if c[0] <= x < c[1] else min(abs(x - c[0]), abs(x - c[1])))[2]
    ref_text = normalize(" ".join(t for _, _, t in subtitle_cues(srt, start, length)), strip_speakers=True)
    clip = {"systems": {}}

    transcripts = {}
    for mode in ("identify", "baseline"):
        p = ct.OUT / f"cr_testset_{mode}" / f"crtest_{name}.transcript.json"
        if p.exists():
            transcripts[mode] = (p, [s for s in json.loads(p.read_text())["segments"] if s["text"].strip()])
    if not transcripts:
        return clip
    any_lines = next(iter(transcripts.values()))[1]
    majority = majority_speaker(ep, srt)

    for mode in SYSTEMS:
        src = "identify" if mode == "majority" and "identify" in transcripts else mode
        if mode == "majority" and src not in transcripts:
            src = next(iter(transcripts))
        if src not in transcripts:
            continue
        path, lines = transcripts[src]
        truth = [at((s["start"] + s["end"]) / 2) for s in lines]
        if mode == "identify":
            pred = [s.get("player_name") for s in lines]
        elif mode == "baseline":
            named = best_case_naming([s.get("speaker") for s in lines], truth)
            pred = [named.get(s.get("speaker")) for s in lines]
        else:
            pred = [majority] * len(lines)
        rows = [(s["end"] - s["start"], t, p) for s, t, p in zip(lines, truth, pred) if t in cast]
        r = {"lines_1s": [(t, p) for d, t, p in rows if d >= 1],
             "lines_2s": [(t, p) for d, t, p in rows if d >= 2]}
        if mode != "majority":
            r["der"] = der_components(reference_turns(in_clip, cast), path.with_suffix("").with_suffix(".rttm"),
                                      length, collar)
            hyp_text = normalize(" ".join(s["text"] for s in lines if (s["start"] + s["end"]) / 2 < length))
            r["wer"] = wer_counts(ref_text, hyp_text)
        else:
            r["majority_speaker"] = majority
        clip["systems"][mode] = r
    clip["n_ref_words"] = len(ref_text.split())
    clip["n_lines"] = len(any_lines)
    return clip


# ---------- aggregate + report ----------
def summarize(clips: dict, names: list[str], mode: str) -> dict | None:
    rs = [clips[n]["systems"][mode] for n in names if mode in clips[n]["systems"]]
    if not rs:
        return None
    out = {}
    for k in ("lines_1s", "lines_2s"):
        pairs = [x for r in rs for x in r[k]]
        t, p = [a for a, _ in pairs], [b for _, b in pairs]
        out[k] = {"n": len(pairs), "accuracy": accuracy(t, p), "macro_f1": macro_f1(t, p)}
    if "der" in rs[0]:
        tot = {k: sum(r["der"][k] for r in rs) for k in ("total", "miss", "fa", "conf")}
        out["der"] = der_rates(tot)
        w = {k: sum(r["wer"][k] for r in rs) for k in ("ref_words", "sub", "del", "ins")}
        out["wer"] = {"wer": wer_of(w), **{k: v / max(w["ref_words"], 1) for k, v in w.items() if k != "ref_words"},
                      "ref_words": w["ref_words"]}
    return out


def fmt(x, pct=True):
    return "—" if x is None else (f"{100 * x:.1f}%" if pct else f"{x:.3f}")


def report(per_clip: dict, held: list[str], all_names: list[str]) -> tuple[str, dict]:
    summary = {"held_out": {m: summarize(per_clip, held, m) for m in SYSTEMS},
               "all_clips": {m: summarize(per_clip, all_names, m) for m in SYSTEMS}}
    md = ["## Player identification (held-out clips)", "",
          "| System | Accuracy 2 s+ | Macro-F1 2 s+ | Accuracy 1 s+ | Macro-F1 1 s+ | Lines 1 s+ |",
          "|---|---|---|---|---|---|"]
    for m in SYSTEMS:
        s = summary["held_out"][m]
        if s:
            a, b = s["lines_2s"], s["lines_1s"]
            md.append(f"| {LABELS[m]} | {fmt(a['accuracy'])} | {fmt(a['macro_f1'], False)} | "
                      f"{fmt(b['accuracy'])} | {fmt(b['macro_f1'], False)} | {b['n']} |")
    md += ["", "## Diarization and ASR (held-out clips)", "",
           "| System | DER | Miss | False alarm | Confusion | WER | Sub | Del | Ins |",
           "|---|---|---|---|---|---|---|---|---|"]
    for m in ("identify", "baseline"):
        s = summary["held_out"][m]
        if s and "der" in s:
            d, w = s["der"], s["wer"]
            md.append(f"| {LABELS[m]} | {fmt(d['der'])} | {fmt(d['miss'])} | {fmt(d['fa'])} | {fmt(d['conf'])} | "
                      f"{fmt(w['wer'])} | {fmt(w['sub'])} | {fmt(w['del'])} | {fmt(w['ins'])} |")
    md += ["", "## Per clip", "",
           "| Clip | System | Acc 2 s+ | Macro-F1 1 s+ | DER | WER |", "|---|---|---|---|---|---|"]
    for n in all_names:
        for m in SYSTEMS:
            s = summarize(per_clip, [n], m)
            if s:
                tag = f"{n} (tuning)" if n not in held else n
                md.append(f"| {tag} | {m} | {fmt(s['lines_2s']['accuracy'])} | {fmt(s['lines_1s']['macro_f1'], False)} | "
                          f"{fmt(s.get('der', {}).get('der'))} | {fmt(s.get('wer', {}).get('wer'))} |")
    md += ["", "Macro-F1 weights every cast member equally, so someone with one or two short lines in a clip "
           "moves it a lot (a 10-minute clip is usually dominated by the DM and one or two players); "
           "the pooled held-out figure is steadier than any single clip.",
           "", "In-character / out-of-character macro-F1: not scored — the IC/OOC stage (CHR-11) is not built yet.",
           "Baselines not run: LLM zero-shot (applies to the IC/OOC task)."]
    return "\n".join(md), summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Full-pipeline evaluation (DER, player-ID acc/macro-F1, WER) on the CR test set")
    ap.add_argument("--config", type=Path, default=ct.DEFAULT_CONFIG)
    ap.add_argument("--episodes", default=None, help="comma-separated episode keys, e.g. c2e1,c3e1")
    ap.add_argument("--collar", type=float, default=0.25, help="DER collar in seconds (default 0.25)")
    args = ap.parse_args()
    ct.load_config(args.config, args.episodes.split(",") if args.episodes else None)

    per_clip = {}
    for key, ep in ct.EPISODES.items():
        srt = ct.DATA / f"crtest_{key}.en.srt"
        if not srt.exists():
            print(f"[skip] {key}: no subtitles — run experiments.cr_testset first")
            continue
        for name, start, length in ep["clips"]:
            c = score_clip(ep, name, start, length, srt, args.collar)
            if c["systems"]:
                per_clip[name] = c
            else:
                print(f"[skip] {name}: no transcripts in outputs/cr_testset_*/")
    if not per_clip:
        raise SystemExit("nothing to score — run `uv run python -m experiments.cr_testset --baseline` first")

    names = list(per_clip)
    held = [n for n in names if n not in ct.TUNING]
    md, summary = report(per_clip, held, names)
    header = (f"# Legend Lore — full-pipeline evaluation (CHR-12)\n\nClips: {len(names)} "
              f"({len(held)} held out); DER collar {args.collar} s; ground truth = speaker-named subtitles.\n")
    out = ct.OUT / "cr_eval"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.md").write_text(header + "\n" + md + "\n")
    (out / "results.json").write_text(json.dumps({"collar": args.collar, "held_out_clips": held,
                                                  "summary": summary}, indent=1))
    print(header + "\n" + md)
    print(f"\nWrote {out / 'results.md'} and {out / 'results.json'}")


if __name__ == "__main__":
    main()
