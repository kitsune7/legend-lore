"""Step 4 — merge ASR text with diarization labels.

Each WORD is assigned the diarization cluster it overlaps most in time, and a
Whisper line is split wherever the speaker changes — otherwise a line covering
two people gets one label and the quieter speaker disappears from the transcript.
Words that fall in a gap between diarization turns inherit a neighbouring word's
speaker; a line with no speech overlap at all gets speaker=None.

Optionally (`min_speech_fraction` > 0) lines that barely overlap detected speech
are dropped, since Whisper can invent text over silence. Off by default: on AMI
it also dropped real words wherever the diarizer missed a quiet speaker.
Produces the output transcript records (the I/O contract from the plan).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import groupby

from .asr import AsrSegment
from .diarize import DiarSegment

# Suggested value for --drop-silence: share of a line that must overlap detected speech.
DROP_SILENCE_FRACTION = 0.2
# --keep-sentences: inside a sentence, ignore speaker changes shorter than this (seconds).
KEEP_SENTENCES_MIN_RUN = 1.0


@dataclass
class Utterance:
    start: float
    end: float
    text: str
    speaker: str | None               # raw diarization cluster; None = no speech overlap
    player_name: str | None = None    # filled only if enrollment ran
    spk_confidence: float | None = None
    low_confidence: bool = False      # short burst or close call: treat the speaker as a guess
    ic_ooc: str | None = None         # downstream hook — left null by this component
    character_name: str | None = None # downstream hook — left null by this component

    def to_dict(self) -> dict:
        return {
            "start": round(self.start, 2),
            "end": round(self.end, 2),
            "text": self.text,
            "speaker": self.speaker,
            "player_name": self.player_name,
            "spk_confidence": self.spk_confidence,
            "low_confidence": self.low_confidence,
            "ic_ooc": self.ic_ooc,
            "character_name": self.character_name,
        }


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _best_speaker(start: float, end: float, diar_segs: list[DiarSegment]) -> tuple[str | None, float]:
    """(speaker with most overlap, total speech overlap) for a time span."""
    best_label, best_ov, speech = None, 0.0, 0.0
    for d in diar_segs:
        ov = _overlap(start, end, d.start, d.end)
        speech += ov
        if ov > best_ov:
            best_ov, best_label = ov, d.speaker
    return best_label, speech


def _split_by_speaker(seg: AsrSegment, diar_segs: list[DiarSegment], min_run: float = 0.0,
                      keep_sentences: bool = False) -> list[Utterance]:
    labels = [_best_speaker(w.start, w.end, diar_segs)[0] for w in seg.words]
    if not any(labels):
        return [Utterance(seg.start, seg.end, seg.text, None)]

    # Words in a gap between turns take the previous word's speaker (or the next
    # one's at the start of a line), so short gaps don't fragment a sentence.
    for i in range(len(labels)):
        if labels[i] is None and i > 0:
            labels[i] = labels[i - 1]
    for i in reversed(range(len(labels))):
        if labels[i] is None:
            labels[i] = labels[i + 1]

    # sentence number of each word (a new sentence starts after . ? !)
    sent, n = [], 0
    for w in seg.words:
        sent.append(n)
        n += bool(re.search(r"[.?!][\"')]*$", w.text.strip()))
    key = (lambda iw: (labels[iw[0]], sent[iw[0]])) if keep_sentences else (lambda iw: labels[iw[0]])
    runs = []
    for k, group in groupby(enumerate(seg.words), key=key):
        ws = [w for _, w in group]
        runs.append([k[0] if keep_sentences else k, ws, sent[seg.words.index(ws[0])]])
    # A speaker change shorter than `min_run` seconds inside one sentence is usually the voice
    # match flickering, not a real interruption: give that run to its neighbour (the previous
    # run, or the next one at the start) instead of chopping the sentence.
    # With keep_sentences, runs are only merged with neighbours in the same sentence: a new
    # sentence is a plausible place for a real speaker change.
    dur = lambda r: r[1][-1].end - r[1][0].start
    same = lambda a, b: not keep_sentences or runs[a][2] == runs[b][2]
    while min_run > 0 and len(runs) > 1:
        cand = [i for i in range(len(runs)) if dur(runs[i]) < min_run and
                ((i > 0 and same(i, i - 1)) or (i + 1 < len(runs) and same(i, i + 1)))]
        if not cand:
            break
        i = min(cand, key=lambda i: dur(runs[i]))
        j = i - 1 if i > 0 and same(i, i - 1) else i + 1
        lo, hi = sorted((i, j))
        runs[lo:hi + 1] = [[runs[j][0], runs[lo][1] + runs[hi][1], runs[lo][2]]]
        k = 0   # neighbours that now share a speaker (and sentence) become one run
        while k < len(runs) - 1:
            if runs[k][0] == runs[k + 1][0] and same(k, k + 1):
                runs[k:k + 2] = [[runs[k][0], runs[k][1] + runs[k + 1][1], runs[k][2]]]
            else:
                k += 1
    if keep_sentences:   # rejoin same-speaker runs that were only separated by a sentence break
        out = []
        for r in runs:
            if out and out[-1][0] == r[0]:
                out[-1][1] += r[1]
            else:
                out.append(r)
        runs = out
    return [Utterance(ws[0].start, ws[-1].end, "".join(w.text for w in ws).strip(), label) for label, ws, _ in runs]


def merge(
    asr_segs: list[AsrSegment],
    diar_segs: list[DiarSegment],
    min_speech_fraction: float = 0.0,
    min_run: float = 0.0,
    keep_sentences: bool = False,
) -> list[Utterance]:
    """Attach speakers to ASR text, splitting lines at speaker changes.
    `min_speech_fraction` > 0 drops lines mostly over silence (see module doc)."""
    out: list[Utterance] = []
    for seg in asr_segs:
        label, speech = _best_speaker(seg.start, seg.end, diar_segs)
        if speech < min_speech_fraction * max(seg.end - seg.start, 1e-6):
            continue  # mostly silence -> likely a Whisper hallucination
        if seg.words:
            out.extend(_split_by_speaker(seg, diar_segs, min_run, keep_sentences))
        else:
            out.append(Utterance(seg.start, seg.end, seg.text, label))
    return out
