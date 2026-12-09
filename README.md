# Legend Lore

D&D actual-play audio → **timestamped transcript labeled with which player is speaking**.
CS6352 project (Bradshaw, Walton, Jackson). This is the proof of concept: pretrained models
only, no training. See [`docs/plan.md`](docs/plan.md) for the design.

Pipeline: `preprocess → ASR → (optional) align → diarize or identify → merge → evaluate`

Two ways to label speakers:
- **Default (clustering)** — no voice samples needed; speakers come out anonymous
  (`SPEAKER_00`, …). About 85% of lines 2 s or longer get the right speaker on D&D audio.
- **Recommended: `--identify` with a roster** — each player gives a short voice sample (or the
  user names two of their lines). About 96% of lines 2 s or longer get the right *named*
  player. See [Roster identification](#roster-identification-recommended).

- **ASR** — OpenAI Whisper produces the text, with per-word timestamps.
- **Diarization** — pyannote `speaker-diarization-community-1` answers *who spoke when* as
  anonymous clusters (`SPEAKER_00`, `SPEAKER_01`, …).
- **Merge** — each word gets the cluster it overlaps most in time, and lines are split where
  the speaker changes.
- **Enrollment (optional)** — renames clusters to real players by cosine-matching each cluster
  against a short voice sample per player; below `unknown_threshold` it says `unknown`.

In-character / out-of-character and per-character labels are not built yet — the output JSON
leaves `ic_ooc` and `character_name` as `null` for those later stages.

## Setup

Use [uv](https://docs.astral.sh/uv/) for Python and dependency management. The project
supports Python 3.11–3.13; `.python-version` selects Python 3.11 by default. uv can download
that interpreter, so a separate Python installation is not required.

1. Install uv and `ffmpeg` (required on PATH, with shared FFmpeg libraries for pyannote audio decoding). On macOS:

   ```bash
   brew install uv ffmpeg
   ```

   On Linux, follow the [uv installation instructions](https://docs.astral.sh/uv/getting-started/installation/)
   and install `ffmpeg` with your package manager (e.g. `sudo apt install ffmpeg`).

2. From the repository root, install the project and its locked dependencies:

   ```bash
   uv sync --locked
   uv run python -m dnd_notetaker.cli --help
   ```

   uv creates `.venv` automatically; no environment activation is needed. The first sync
   downloads the PyTorch/audio stack and may take a while. `pyproject.toml` declares the
   dependencies; the committed `uv.lock` pins the full dependency graph.

3. Configure Hugging Face access below if you need speaker diarization or enrollment.

Diarization and enrollment use **gated** pyannote models, so each person needs a free
Hugging Face token:

1. Create a **Read** token at https://huggingface.co/settings/tokens
2. While logged in, accept the terms for the modes you use:
   - Default diarization: [speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1). Access to the older 3.1 model does not carry over.
   - `--identify`: [segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0).
   - Optional cluster enrollment: [embedding](https://huggingface.co/pyannote/embedding).
3. `cp .env.example .env` and paste the token in (or `export HF_TOKEN=...`). `.env` is gitignored.

Without a token the pipeline still runs, but labels everything `SPEAKER_00`.

## Run

```bash
# synthetic 2-voice smoke test (macOS `say`, no downloads)
bash scripts/make_sample_audio.sh
uv run python -m dnd_notetaker.cli --audio data/sample_session.wav --model base \
    --roster config/roster.sample.json

# a real actual-play clip: <url> <start> <duration> <name>
# this grabs the full audio and then runs the transcription and diarization
bash scripts/fetch_clip.sh "https://www.youtube.com/watch?v=XXXX" 00:30:00 00:02:00 cr_clip
uv run python -m dnd_notetaker.cli --audio data/cr_clip.wav --model base
```

`--audio` also accepts a single-video YouTube URL (`watch?v=`, `youtu.be/`, `/shorts/`,
`/live/`, `/embed/`). The audio is streamed through yt-dlp into ffmpeg and written as
`outputs/<video_id>_16k.wav` (about 115 MB per hour); outputs are named by video ID.
Each run re-downloads. Playlists, in-progress live streams and premieres are rejected.

```bash
uv run python -m dnd_notetaker.cli --audio "https://youtu.be/XXXXXXXXXXX" --model base
```

Outputs go to `outputs/`: `<name>.transcript.json` (full schema), `<name>.srt` (readable),
`<name>.rttm` (for scoring). Whisper sizes: `base`/`small` are fine on CPU; `large-v3` wants a GPU.
The first transcription downloads the selected Whisper model; gated pyannote models also
download on first use. An internet connection is required for those initial downloads.

Options:
- `--drop-silence` — remove lines that are mostly silence (often Whisper inventing text). Off by
  default because it also removes real speech the diarizer missed. Lines with no detected
  speech are otherwise kept and labeled `unknown`.
- `--min-speakers N` — a floor on the speaker count. Unlike `--num-speakers` it doesn't force an
  exact count, which made results worse on AMI.
- `--identify` — label speakers by matching against the roster's voices (needs `--roster`).
- `--align` — forced-align Whisper's words to the audio to fix its timestamp drift. The first
  use downloads a ~1.2 GB aligner model.
- `--keep-sentences` — inside a sentence, ignore speaker changes shorter than 1 s (usually a
  voice-match flicker) so sentences stay whole; on D&D clips +1 pt of words with the right speaker,
  but split-second interruptions get folded into the surrounding sentence. Off by default.

## Roster identification (recommended)

```bash
uv run python -m dnd_notetaker.cli --audio data/session.wav --roster roster.json --identify --align
```

Each speech window (1.5 s) is matched to the closest player's voice fingerprint, then a second
pass refreshes each player's fingerprint from the lines confidently assigned to them in this
session. Every player is known from the start, so even a quiet player is recognized on their
first line, and lines come out with real names.

**Roster format** — one entry per person at the table (DM included). Give each player either a
recording or lines from the session itself:

```json
{"players": [
  {"player_name": "Matt",  "enroll_wav": "voices/matt.wav"},
  {"player_name": "Laura", "enroll_wav": ["voices/laura.wav", "voices/laura_character.wav"]},
  {"player_name": "Sam",   "enroll_spans": [[512.3, 515.0], [640.1, 643.8]]}
]}
```

- `enroll_wav` — a clean recording of that person talking. **About 10 s is enough** (20 s is
  ~1 point better; 5 s loses ~5 points). A list adds extra voices (e.g. a character voice).
- `enroll_spans` — `[start, end]` seconds in *this session's* audio where that person is talking
  (e.g. two lines the user tapped and named). No separate recording needed; ~6 points less
  accurate than a recording.

**Confidence** — every line gets `spk_confidence` (how clearly the chosen player beat the next
closest) and `low_confidence: true` when the line is under 1 s or the margin is under 0.05.
The SRT marks those lines `(?)`. On our tests about 7% of lines (1 s+) were flagged and they were
right only ~51% of the time, versus ~93% for unflagged lines — treat flagged speakers as guesses.

**Results on D&D audio** (Critical Role, 5 held-out 10-minute clips, 3 casts incl. two DMs;
ground truth from the speaker-named subtitles; settings tuned on one separate clip):

| Setup | Lines 2 s+ correct | Speech-time correct |
|---|---|---|
| Default clustering | ~85% | ~83% |
| `--identify --align`, 20 s samples | **~96%** | **~93%** |
| `--identify --align`, 10 s samples | ~95% | ~93% |
| `--identify --align`, two tapped lines per person | ~90% | ~87% |

Lines under 1 s ("Oh!", "Yeah.") are left out of these numbers: they carry little voice
information and the subtitle timing is least reliable there. Results are approximate — the
subtitles themselves are occasionally wrong.

## Output format

Each run writes to `outputs/` (named after the audio file or YouTube video ID):

| File | What it is |
|---|---|
| `<name>.transcript.json` | Every line with timing, text and speaker — the input for later stages |
| `<name>.srt` | Human-readable subtitles, `Name: text` (`(?)` = low confidence) |
| `<name>.rttm` | Who spoke when, for scoring with `dnd_notetaker.evaluate` |
| `<name>.raw_transcript.txt` | Whisper's text only, written before speaker labeling |

`transcript.json` is `{"audio": "...", "segments": [line, ...]}`, one object per line:

| Field | Meaning |
|---|---|
| `start`, `end` | Seconds from the start of the audio (forced-aligned with `--align`) |
| `text` | What was said (Whisper) |
| `speaker` | Raw label: player name with `--identify`, else `SPEAKER_xx`; `null` if no speech was detected |
| `player_name` | Player name (`--identify`, or `--roster` naming); `"unknown"` if no player matched |
| `spk_confidence` | How clearly the speaker won (higher = clearer); `null` without `--identify` |
| `low_confidence` | `true` = treat the speaker as a guess (short line or close call) |
| `ic_ooc`, `character_name` | Always `null` for now — filled by the planned in-character stage |

## Evaluate

Score a run against hand-labeled ground truth (format in [`docs/gold-labels.md`](docs/gold-labels.md)):

```bash
uv run python -m dnd_notetaker.evaluate \
    --pred-rttm outputs/cr_clip.rttm --gold-rttm data/gold/cr_clip.gold.rttm \
    --pred-json outputs/cr_clip.transcript.json --gold-labels data/gold/cr_clip.gold_labels.json
```

## Reproduce the D&D results

One command rebuilds the Critical Role test set on your machine and scores `--identify --align`
against the speaker-named subtitles (needs `HF_TOKEN`; ~600 MB of downloads; ~30–60 min on CPU):

```bash
uv run python -m experiments.cr_testset             # download, voice samples + rosters, run, score
uv run python -m experiments.cr_testset --baseline  # also score default clustering
uv run python -m experiments.cr_testset --episodes c2e1 --config my_episodes.json   # other videos
```

The videos, clip times, voice-sample sources and cast are in
[`experiments/cr_testset_episodes.json`](experiments/cr_testset_episodes.json); copy it and pass
`--config` to test other episodes (any YouTube video whose subtitles name the speaker).

It downloads six 10-minute test clips from three episodes (Exandria Unlimited: Calamity E1,
C2E1, C3E1) plus other parts of the same episodes, cuts ~20 s of voice per cast member from
those parts using the subtitles, writes a roster per episode (`data/crtest_<episode>_roster.json`),
runs the CLI on each clip and prints accuracy per clip. Audio stays in `data/` and `outputs/`
(gitignored) — don't commit or share it.

Rerun the same command after a failed download: complete WAVs are reused, and incomplete
clips and voice pools are downloaded again. If you run `--stage samples` on its own and it
reports a short or missing pool, run `--stage download` first.

If the episode's subtitle file is missing, the download stage
reuses subtitles from any cached clip or voice pool for that episode, or fetches just the
manual English subtitles if no cached copy is available.

## Full-pipeline evaluation (CHR-12)

After `experiments.cr_testset --baseline` has produced its transcripts, one command scores them
on every metric in the project charter, against the same speaker-named subtitles (no downloads,
no GPU, about a minute):

```bash
uv run python -m experiments.cr_eval              # DER collar 0.25 s
uv run python -m experiments.cr_eval --collar 0.5
```

| Metric | Systems |
|---|---|
| Player ID — accuracy and macro-F1 over the cast, lines 1 s+ and 2 s+ | `--identify --align`, pyannote clustering (best-case naming), majority-class predictor |
| DER — miss / false alarm / confusion | `--identify --align`, pyannote clustering |
| WER — substitutions / deletions / insertions | Whisper (same text in both runs) |

The majority-class predictor gives every line to whoever talks most in the episode's voice-pool
slices, never the test clips. Results go to `outputs/cr_eval/results.md` (tables for the report)
and `results.json`.

Subtitles are an approximate ground truth: cues are timed for reading and never overlap (so
overlapping speech counts as false alarm), and the text is lightly edited (fillers dropped), so
DER and WER are upper bounds. In-character macro-F1 and the LLM zero-shot baseline wait on the
IC/OOC stage (CHR-11).

## Experiments (AMI benchmark)

AMI is a meeting corpus with ground-truth speaker labels. Before running the scripts below,
run `bash scripts/fetch_ami.sh` from the repo root.

These results predate the switch to Community-1; the scripts now use the current stack.

| Script | Question | Result |
|---|---|---|
| `uv run python -m experiments.ami_compare` | Does forcing the speaker count help? | No — 19.4% DER auto vs 39.9% forced |
| `uv run python -m experiments.overlap_eval` | How much error is overlapping speech? | ~8 points: 19.4% → 11.3% without overlap |
| `uv run python -m experiments.vad_tuning` | Can tuning cut missed speech? | No — misses stuck at ~11% in every config |
| `uv run python -m experiments.ami_identify` | Does identifying roster players directly beat clustering? | No — 20.4% vs 19.4% DER; a quiet speaker talking over others is still missed |

(`ami_compare` and `vad_tuning` take ~20 min on CPU; `ami_identify` ~2 min.)

On AMI meetings, identification only tied clustering; on D&D audio it is clearly better (see
[Roster identification](#roster-identification-recommended)) and is now the `--identify` option.

## Dependency changes

Use `uv add <package>` / `uv remove <package>` to update dependencies, or edit an existing
pin in `pyproject.toml` and run `uv lock`. Then run `uv sync --locked` and commit both
`pyproject.toml` and `uv.lock`. Keep the model-stack compatibility constraints documented
in `pyproject.toml`; do not upgrade them independently without checking the pipeline.

## Layout

```
dnd_notetaker/   pipeline package (preprocess, asr, align, diarize, identify, merge, enroll,
                 evaluate, cli, hf, youtube)
experiments/     one-off AMI experiments, each documents its own result
scripts/         sample audio, YouTube clip fetch, AMI download (+ ES2004b for enrollment)
config/          roster files (player names + enrollment wavs)
docs/            plan, gold-label format
data/, outputs/  local only — gitignored, never commit audio
```

Audio from actual-play shows is for local research only; don't commit or redistribute it.
