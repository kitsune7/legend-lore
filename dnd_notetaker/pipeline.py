"""Orchestrates the MVP pipeline and writes JSON / SRT / RTTM outputs."""
from __future__ import annotations

import json
from pathlib import Path

from . import align, asr, diarize, enroll, identify, merge, preprocess, youtube


def _fmt_ts(t: float) -> str:
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int((s - int(s)) * 1000):03d}"


def write_srt(utterances, path: str | Path) -> None:
    with open(path, "w") as fh:
        for i, u in enumerate(utterances, 1):
            who = (u.player_name or u.speaker or "unknown") + (" (?)" if u.low_confidence else "")
            fh.write(f"{i}\n{_fmt_ts(u.start)} --> {_fmt_ts(u.end)}\n{who}: {u.text}\n\n")


def run(
    audio: str | Path,
    out_dir: str | Path,
    model_size: str = "small",
    num_speakers: int | None = None,
    roster: dict | None = None,
    language: str | None = None,
    drop_silence: bool = False,
    min_speakers: int | None = None,
    use_identify: bool = False,
    align_words: bool = False,
    keep_sentences: bool = False,
) -> dict:
    """`use_identify` labels speech by matching each 1.5 s window to the roster's voices
    (needs a roster with enroll_wav or enroll_spans per player) instead of clustering.
    `align_words` forced-aligns Whisper's words to the audio before lines are split.
    `keep_sentences` keeps a sentence with one speaker unless the change lasts 1 s or more."""
    if use_identify and not (roster and roster.get("players")):
        raise ValueError("--identify needs --roster with a voice sample (enroll_wav or enroll_spans) per player")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src = str(audio)
    vid = youtube.video_id(src)
    if vid:
        stem = vid
        print("[1/5] fetch YouTube audio -> 16kHz mono (streaming)")
        wav = youtube.stream_to_16k_mono(src, out_dir / f"{stem}_16k.wav")
    elif youtube.is_youtube_host(src):
        raise ValueError(
            f"unsupported YouTube URL (need a single video: watch?v=, youtu.be/, "
            f"/shorts/, /live/, /embed/): {src}"
        )
    else:
        stem = Path(audio).stem
        print("[1/5] preprocess -> 16kHz mono")
        wav = preprocess.to_16k_mono(audio, out_dir / f"{stem}_16k.wav")

    # ASR runs before diarization on purpose: Whisper's word timestamps compile a
    # numba kernel on first use, and that compile crashes if pyannote has already
    # imported speechbrain (its lazy `k2` placeholder module raises when touched).
    print(f"[2/5] ASR (whisper {model_size})")
    asr_segs = asr.transcribe(wav, model_size=model_size, language=language)
    print(f"      {len(asr_segs)} transcript segments")

    # Save the raw Whisper transcript before diarization so it survives a
    # diarization failure and can be inspected independently of speaker labels.
    asr_txt_path = out_dir / f"{stem}.raw_transcript.txt"
    asr_txt_path.write_text("\n".join(s.text for s in asr_segs) + "\n")
    print(f"      wrote {asr_txt_path}")

    if align_words:
        print("      forced-aligning words to the audio")
        asr_segs = align.align(asr_segs, wav)

    rttm = out_dir / f"{stem}.rttm"
    window_scores = None
    if use_identify:
        print("[3/5] identify roster players (who spoke when)")
        diar_segs, window_scores = identify.identify(wav, roster, rttm_out=rttm)
        print(f"      {len(diar_segs)} segments, {len({d.speaker for d in diar_segs})} player(s) heard")
    else:
        print("[3/5] diarize (who spoke when)")
        diar_segs = diarize.diarize(wav, num_speakers=num_speakers,
                                    min_speakers=min_speakers, rttm_out=rttm)
        print(f"      {len(diar_segs)} segments, "
              f"{len({d.speaker for d in diar_segs})} speaker cluster(s)")

    print("[4/5] merge text + speaker")
    utterances = merge.merge(
        asr_segs, diar_segs,
        min_speech_fraction=merge.DROP_SILENCE_FRACTION if drop_silence else 0.0,
        min_run=merge.KEEP_SENTENCES_MIN_RUN if keep_sentences else 0.0,
        keep_sentences=keep_sentences,
    )
    print(f"      {len(utterances)} utterances "
          f"({sum(u.speaker is None for u in utterances)} with no detected speaker)")

    if use_identify:
        print("[5/5] confidence per line")
        for u in utterances:
            named = u.speaker if u.speaker not in (None, identify.UNKNOWN) else None
            u.player_name = named or identify.UNKNOWN
            conf = identify.line_confidence(window_scores, u.start, u.end, named)
            u.spk_confidence = None if conf is None else round(conf, 3)
            u.low_confidence = (u.end - u.start < identify.LOW_CONFIDENCE_SECONDS or conf is None
                                or conf < identify.LOW_CONFIDENCE_MARGIN)
        print(f"      {sum(u.low_confidence for u in utterances)} of {len(utterances)} lines flagged low confidence")
    elif roster and roster.get("players"):
        print("[5/5] enrollment: match clusters -> players")
        utterances = enroll.assign_players(utterances, diar_segs, wav, roster)
    else:
        print("[5/5] no roster -> keeping anonymous SPEAKER_xx labels")

    transcript = {"audio": str(audio), "segments": [u.to_dict() for u in utterances]}
    json_path = out_dir / f"{stem}.transcript.json"
    srt_path = out_dir / f"{stem}.srt"
    json_path.write_text(json.dumps(transcript, indent=2))
    write_srt(utterances, srt_path)

    print(f"\nWrote:\n  {asr_txt_path}\n  {json_path}\n  {srt_path}\n  {rttm}")
    return {"json": str(json_path), "srt": str(srt_path), "rttm": str(rttm),
            "whisper_txt": str(asr_txt_path),
            "utterances": utterances, "diar_segs": diar_segs}
