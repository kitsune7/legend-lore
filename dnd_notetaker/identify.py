"""Step 3 alternative — identify known players directly instead of clustering.

Clustering (diarize.py) groups voices first and names the groups afterwards, so a
player who speaks rarely never gets a group and can't be named. When we have a
roster with enrollment samples, we can skip clustering: slide a 1.5s window over
the speech, embed each window, and give it the closest player's name.

  speech / overlap regions  <- pyannote segmentation-3.0 (VAD + overlap detection)
  voiceprints               <- pyannote wespeaker-voxceleb-resnet34-LM
  per window                <- cosine vs each player's enrollment embedding(s);
                               best player if >= threshold, else "unknown";
                               in detected overlap, also the runner-up if >= threshold

A roster entry's `enroll_wav` may be a single path or a list (e.g. a player's
natural voice plus their character voice); a window scores against the closest one.
Instead of a recording, an entry may give `enroll_spans`: [[start, end], ...] in the
session audio itself (e.g. lines the user tapped and named), so no separate recording
is needed. About 10 s of voice per player is enough; 5 s loses ~5 points.

`adapt()` is an optional second pass: each player also gets a fingerprint built from the
windows confidently assigned to them in this session, which adapts to the room and mic.
Output segments use player names as speaker labels, so merge.py works unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import hf
from .diarize import DiarSegment, write_rttm

SEGMENTATION_MODEL = "pyannote/segmentation-3.0"
EMBEDDING_MODEL = "pyannote/wespeaker-voxceleb-resnet34-LM"
WINDOW, STEP = 1.5, 0.75  # seconds
# Cosine similarity. On AMI ES2004a, 0.1 was best (DER 20.4%); 0.3 -> 26.5%, 0.5 -> 45.6%.
DEFAULT_THRESHOLD = 0.1
UNKNOWN = "unknown"
# A line is flagged low confidence if it is shorter than this, or its speaker wins by less
# than this margin over the next-closest player (see line_confidence).
LOW_CONFIDENCE_SECONDS = 1.0
LOW_CONFIDENCE_MARGIN = 0.05


@dataclass
class WindowScores:
    """Per-window similarity to each player, plus the speech/overlap regions."""
    centers: np.ndarray        # (n_windows,) window centre times, seconds
    scores: np.ndarray         # (n_windows, n_players) cosine similarity, smoothed
    players: list[str]
    speech: object             # pyannote Timeline
    overlap: object            # pyannote Timeline
    duration: float
    win: np.ndarray | None = None              # (n_windows, dim) window fingerprints
    modes: list[np.ndarray] | None = None      # per player: (n_modes, dim) enrollment fingerprints


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def score_windows(wav_16k: str | Path, roster: dict) -> WindowScores:
    from pyannote.audio import Inference, Model
    from pyannote.audio.pipelines import OverlappedSpeechDetection, VoiceActivityDetection
    import soundfile as sf

    hf._patch_torch_load()
    wav = str(wav_16k)

    seg_model = Model.from_pretrained(SEGMENTATION_MODEL, use_auth_token=hf.token())
    vad = VoiceActivityDetection(segmentation=seg_model)
    vad.instantiate({"min_duration_on": 0.0, "min_duration_off": 0.0})
    osd = OverlappedSpeechDetection(segmentation=seg_model)
    osd.instantiate({"min_duration_on": 0.0, "min_duration_off": 0.0})
    speech = vad(wav).get_timeline().support()
    overlap = osd(wav).get_timeline().support()

    emb_model = Model.from_pretrained(EMBEDDING_MODEL, use_auth_token=hf.token())
    whole = Inference(emb_model, window="whole")
    import torch

    audio, sr = sf.read(wav, dtype="float32")
    players, modes = [], []
    for p in roster["players"]:
        vecs = []
        wavs = p.get("enroll_wav") or []
        for w in wavs if isinstance(wavs, list) else [wavs]:
            vecs.append(np.asarray(whole(w)).reshape(-1))
        if p.get("enroll_spans"):   # voice taken from the session itself (tapped lines)
            x = np.concatenate([audio[int(a * sr):int(b * sr)] for a, b in p["enroll_spans"]])
            vecs.append(np.asarray(whole({"waveform": torch.from_numpy(x)[None], "sample_rate": sr})).reshape(-1))
        if not vecs:
            raise ValueError(f"roster entry {p.get('player_name')!r} needs enroll_wav or enroll_spans")
        players.append(p["player_name"])
        modes.append(_unit(np.stack(vecs)))

    feats = Inference(emb_model, window="sliding", duration=WINDOW, step=STEP)(wav)
    win = _unit(np.nan_to_num(feats.data))
    # Each player scores as their closest enrollment "voice mode".
    sw = feats.sliding_window
    centers = np.array([sw[i].middle for i in range(len(win))])
    return WindowScores(centers, _score(win, modes), players, speech, overlap,
                        len(audio) / sr, win=win, modes=modes)


def _score(win: np.ndarray, modes: list[np.ndarray]) -> np.ndarray:
    """Each player scores as their closest fingerprint, lightly smoothed over neighbouring windows."""
    scores = np.stack([(win @ m.T).max(axis=1) for m in modes], axis=1)
    kernel = np.ones(3) / 3
    return np.stack([np.convolve(scores[:, j], kernel, mode="same") for j in range(scores.shape[1])], axis=1)


def adapt(ws: WindowScores, margin: float = 0.05, min_windows: int = 4) -> WindowScores:
    """Second pass: add a session fingerprint per player from windows confidently assigned to
    them (best beats runner-up by `margin`, inside speech), then rescore."""
    srt = np.sort(ws.scores, axis=1)
    conf = srt[:, -1] - srt[:, -2] >= margin
    top = ws.scores.argmax(axis=1)
    in_speech = np.array([ws.speech.crop(_region(ws, i)).duration() >= 0.5 * STEP for i in range(len(ws.centers))])
    modes = []
    for j, m in enumerate(ws.modes):
        pick = (top == j) & conf & in_speech
        modes.append(np.vstack([m, _unit(ws.win[pick].mean(axis=0))[None]]) if pick.sum() >= min_windows else m)
    return WindowScores(ws.centers, _score(ws.win, modes), ws.players, ws.speech, ws.overlap,
                        ws.duration, win=ws.win, modes=modes)


def _region(ws: WindowScores, i: int):
    from pyannote.core import Segment

    c = ws.centers[i]
    return Segment(0.0 if i == 0 else c - STEP / 2, ws.duration if i == len(ws.centers) - 1 else c + STEP / 2)


def line_confidence(ws: WindowScores, start: float, end: float, name: str | None) -> float | None:
    """How clearly `name` wins over the closest other player on the windows inside [start, end]:
    mean of (score of name - best other score). Below ~0.05 is a close call."""
    if name not in ws.players:
        return None
    j = ws.players.index(name)
    inside = (ws.centers + STEP / 2 > start) & (ws.centers - STEP / 2 < end)
    if not inside.any():
        return None
    sc = ws.scores[inside]
    others = np.delete(sc, j, axis=1)
    return float(np.mean(sc[:, j] - (others.max(axis=1) if others.size else 0.0)))


def label_windows(ws: WindowScores, threshold: float = DEFAULT_THRESHOLD) -> list[DiarSegment]:
    """Turn window scores into named speech segments."""
    from pyannote.core import Annotation

    ann = Annotation()
    order = np.argsort(-ws.scores, axis=1)
    for i in range(len(ws.centers)):
        region = _region(ws, i)
        best, second = order[i, 0], order[i, 1] if ws.scores.shape[1] > 1 else None
        names = [ws.players[best] if ws.scores[i, best] >= threshold else UNKNOWN]
        for part in ws.speech.crop(region):
            ann[part, f"{i}a"] = names[0]
        if second is not None and ws.scores[i, second] >= threshold and names[0] != UNKNOWN:
            for part in ws.overlap.crop(region):
                ann[part, f"{i}b"] = ws.players[second]

    segs: list[DiarSegment] = []
    for label in ann.labels():
        for seg in ann.label_timeline(label).support():
            segs.append(DiarSegment(seg.start, seg.end, label))
    return sorted(segs, key=lambda s: s.start)


def identify(
    wav_16k: str | Path,
    roster: dict,
    threshold: float | None = None,
    rttm_out: str | Path | None = None,
    second_pass: bool = True,
) -> tuple[list[DiarSegment], WindowScores]:
    """Named speech segments for the roster, plus the window scores (for line confidence)."""
    if threshold is None:
        threshold = float(roster.get("identify_threshold", DEFAULT_THRESHOLD))
    ws = score_windows(wav_16k, roster)
    if second_pass:
        ws = adapt(ws)
    segs = label_windows(ws, threshold)
    if rttm_out:
        write_rttm(segs, Path(wav_16k).stem, rttm_out)
    return segs, ws
