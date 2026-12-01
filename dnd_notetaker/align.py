"""Optional step after ASR — forced alignment of Whisper's words to the audio.

Whisper's timestamps drift: on Critical Role clips about 1 in 6 lines started 0.5 s or
more later than Whisper said (up to ~3 s). This pins each word to where it is actually
spoken using torchaudio's MMS_FA (a wav2vec2 forced aligner), so line splits, speaker
lookups and output times use the real timing.

Each Whisper segment is aligned inside a window around its reported time. A wildcard
token on both sides absorbs neighbouring speech that isn't part of the segment;
without it the aligner drags the first word back over the earlier speech.
"""
from __future__ import annotations

import re
from pathlib import Path

from .asr import AsrSegment, Word

PAD_BEFORE, PAD_AFTER = 2.0, 1.0   # search window around Whisper's segment time, seconds
SHORT_WORDS, MAX_SHORT_MOVE = 3, 1.0
# Below this mean aligner score the match is unreliable; keep Whisper's time. Picked on one
# tuning clip; on 5 held-out Critical Role clips it never hurt a clip (+0.6 pt on 2 s+ lines).
MIN_ALIGN_SCORE = 0.15
SR = 16000


_model = None


def _load():
    global _model
    if _model is None:
        import torchaudio

        bundle = torchaudio.pipelines.MMS_FA
        _model = (bundle.get_model(with_star=True).eval(), bundle.get_aligner(), bundle.get_dict(star="*"))
    return _model


def _normalize(word: str, vocab: set[str]) -> str:
    w = re.sub(r"[^a-z']", "", word.lower().replace("-", ""))
    return w if w and all(c in vocab for c in w) else ""


def align_detailed(asr_segs: list[AsrSegment], wav_16k: str | Path) -> list[tuple[AsrSegment, AsrSegment | None, dict]]:
    """Align every segment; return (whisper segment, aligned segment or None, diagnostics).
    Diagnostics: share of words alignable, the aligner's mean token score, the aligned/Whisper
    length ratio, and how far the first alignable word moved."""
    import soundfile as sf
    import torch

    model, aligner, vocab_map = _load()
    vocab = set(vocab_map) - {"*"}
    audio, _ = sf.read(str(wav_16k), dtype="float32")
    total = len(audio) / SR
    out = []

    for seg in asr_segs:
        norm = [_normalize(w.text, vocab) for w in seg.words]
        idx = [i for i, n in enumerate(norm) if n]
        if not idx:
            out.append((seg, None, {"alignable": 0.0}))
            continue
        w0, w1 = max(0.0, seg.start - PAD_BEFORE), min(total, seg.end + PAD_AFTER)
        wav = torch.from_numpy(audio[int(w0 * SR):int(w1 * SR)])[None]
        with torch.inference_mode():
            emission, _ = model(wav)
        tokens = [[vocab_map["*"]]] + [[vocab_map[c] for c in norm[i]] for i in idx] + [[vocab_map["*"]]]
        spans = aligner(emission[0], tokens)[1:-1]          # drop the two wildcard spans
        sec = wav.size(1) / emission.size(1) / SR
        times = {i: (w0 + sp[0].start * sec, w0 + sp[-1].end * sec) for i, sp in zip(idx, spans)}

        words, prev_end = [], times[idx[0]][0]
        shift = times[idx[0]][0] - seg.words[idx[0]].start   # Whisper -> aligned offset, updated per aligned word
        for i, w in enumerate(seg.words):
            if i in times:
                s, e = times[i]
                shift = s - w.start
            else:   # unalignable token (e.g. "17"): Whisper's duration, same offset as the last aligned word
                s = max(prev_end, w.start + shift)
                e = s + (w.end - w.start)
            words.append(Word(float(s), float(e), w.text))
            prev_end = e
        new = AsrSegment(words[0].start, words[-1].end, seg.text, words)
        info = {
            "alignable": len(idx) / max(len(seg.words), 1),
            "n_alignable": len(idx),
            "score": float(sum(t.score for sp in spans for t in sp) / max(sum(len(sp) for sp in spans), 1)),
            "ratio": (new.end - new.start) / max(seg.end - seg.start, 1e-3),
            "move": abs(times[idx[0]][0] - seg.words[idx[0]].start),
        }
        out.append((seg, new, info))
    return out


def keep_aligned(info: dict) -> bool:
    """Fall back to Whisper's time when the alignment looks unreliable: the aligner's own score
    is low, or a short phrase (<= 3 alignable words) moved more than 1 s (likely matched to the
    wrong nearby occurrence)."""
    if info["score"] < MIN_ALIGN_SCORE:
        return False
    return not (info["n_alignable"] <= SHORT_WORDS and info["move"] > MAX_SHORT_MOVE)


def align(asr_segs: list[AsrSegment], wav_16k: str | Path) -> list[AsrSegment]:
    """Return segments with forced-aligned word and segment times, falling back to Whisper's
    times for a segment when its alignment looks unreliable (see keep_aligned).
    Words that can't be aligned (digits, symbols) keep Whisper's duration and their
    offset from the previous aligned word."""
    return [new if new is not None and keep_aligned(info) else seg
            for seg, new, info in align_detailed(asr_segs, wav_16k)]
