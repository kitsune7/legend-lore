# Evaluation results (CHR-12)

Full-pipeline evaluation of the Critical Role test set, run on 2026-12-05/06 with
`experiments.cr_testset --baseline` and then `experiments.cr_eval`. Five held-out
10-minute clips from three episodes (`exu_a` was used for tuning and is left out
of the held-out totals). The ground truth is the episodes' speaker-named subtitles.

To reproduce, run `uv run python -m experiments.cr_testset --baseline --model <whisper>`
and then `uv run python -m experiments.cr_eval`.

## Systems

- **Roster identification:** `--identify --align` with about 20 s of voice per cast member.
- **Clustering:** unmodified pyannote diarization. Each anonymous cluster is named after
  the person it holds most, which is the best case for clustering.
- **Majority class:** every line goes to whoever talks most in the episode's voice-pool
  slices. The test clips are never used, so this baseline doesn't see the answers.

## Headline (Whisper large-v3, held-out clips)

| System | Accuracy, lines 2 s+ | Macro-F1, lines 2 s+ | Accuracy, lines 1 s+ | Macro-F1, lines 1 s+ |
|---|---|---|---|---|
| Roster identification | **95.5%** | **0.957** | **90.5%** | **0.891** |
| Clustering | 88.0% | 0.723 | 79.6% | 0.629 |
| Majority class | 43.0% | 0.102 | 41.6% | 0.101 |

| System | DER | Miss | False alarm | Confusion | WER |
|---|---|---|---|---|---|
| Roster identification | 35.0% | 11.9% | 11.9% | **11.2%** | 14.3% |
| Clustering | 40.7% | 12.1% | 11.9% | 16.6% | 14.3% |

DER uses a 0.25 s collar. WER is the same for both systems because diarization does
not change the words.

## Whisper base vs large-v3 (held-out clips)

| | base | large-v3 |
|---|---|---|
| WER | 25.6% | **14.3%** |
| Substitutions / deletions / insertions | 11.5 / 6.7 / 7.4% | 4.4 / 4.3 / 5.6% |
| Roster identification, accuracy 2 s+ / macro-F1 2 s+ | 95.5% / 0.939 | 95.5% / 0.957 |
| Clustering, accuracy 2 s+ / macro-F1 2 s+ | 88.9% / 0.735 | 88.0% / 0.723 |
| DER, roster / clustering | 35.0% / 40.7% | 35.0% / 40.7% |

A larger Whisper model nearly halves WER, mostly by cutting substitutions (misheard
words). Speaker labeling barely moves, and DER doesn't move at all, because
diarization works from the audio alone.

## Per clip (Whisper large-v3)

| Clip | System | Accuracy 2 s+ | Macro-F1 1 s+ | DER | WER |
|---|---|---|---|---|---|
| exu_a (tuning) | roster | 100.0% | 0.434 | 27.0% | 11.2% |
| exu_a (tuning) | clustering | 91.3% | 0.304 | 32.7% | 11.2% |
| exu_b | roster | 97.0% | 0.793 | 16.5% | 8.3% |
| exu_b | clustering | 92.9% | 0.368 | 20.4% | 8.3% |
| c2e1_a | roster | 97.5% | 0.869 | 41.4% | 15.1% |
| c2e1_a | clustering | 83.5% | 0.717 | 50.4% | 15.1% |
| c2e1_b | roster | 93.9% | 0.798 | 38.5% | 19.4% |
| c2e1_b | clustering | 86.7% | 0.659 | 40.0% | 19.4% |
| c3e1_a | roster | 92.1% | 0.879 | 37.3% | 14.8% |
| c3e1_a | clustering | 86.8% | 0.604 | 42.2% | 14.8% |
| c3e1_b | roster | 96.2% | 0.748 | 41.6% | 13.4% |
| c3e1_b | clustering | 88.3% | 0.549 | 51.7% | 13.4% |

Macro-F1 counts every cast member equally. Someone with one or two short lines in a clip
moves the score a lot, so the pooled held-out figure is steadier than any single clip.

## Who gets mislabeled: low talk time, not low volume

This breakdown uses Whisper base and covers the 33 held-out speaker-clip pairs with at
least 3 lines. It gives the share of each person's lines (1 s+) that were labeled correctly.

| | People who talk less | People who talk more |
|---|---|---|
| Clustering | 66% | 85% |
| Roster identification | 87% | 91% |

- Clustering learns voices from the clip itself, so a player with little speech often gets
  folded into someone else's cluster. Roster identification already knows every voice and
  mostly closes the gap.
- Volume doesn't explain the errors. Almost every speaker sits within about 4 dB of the
  clip average, because Critical Role is mixed with a mic per player. Correct-label rates
  for the quietest and loudest thirds were 92% vs 91% for roster identification. A home
  recording with one table mic would test soft voices properly.
- Players with only 1 or 2 lines in a clip are hit or miss for both systems.

## Caveats

- **The subtitle timing is approximate.** Cues are timed for reading and never overlap, so
  both systems show about 12% missed speech and 12% false alarm. Speaker confusion is the
  fair comparison between systems, and the absolute DER should be read as an upper bound.
- **The subtitle text is lightly edited.** Fillers and false starts are dropped, so WER
  overstates Whisper's real error.
- **Not scored yet:** in-character / out-of-character macro-F1 and the LLM zero-shot
  baseline. Both wait on the IC/OOC stage (CHR-11).
