"""Experiment 3 — can VAD/clustering hyperparameters cut the missed detection?

Sweeps Community-1 knobs on the 5-min AMI slice, loading the model once.
  segmentation.min_duration_off  — bridge short silences
  clustering.threshold           — tune the initial agglomerative clustering
  clustering.Fa, clustering.Fb    — tune VBx within-/between-speaker scaling

Prereq: bash scripts/fetch_ami.sh
Run:    uv run python -m experiments.vad_tuning      (~3 min per config on CPU)

The earlier speaker-diarization-3.1 sweep found no improvement; its clustering
parameters differ from Community-1's.
"""
from __future__ import annotations

import copy

from dnd_notetaker import hf
from dnd_notetaker.evaluate import format_header, format_row, load_annotation, score_der

AUDIO = "data/ami/ES2004a_5min.wav"
GOLD = "data/ami/ES2004a_5min.gold.rttm"

pipe = hf.load_pipeline()
base = dict(pipe.parameters(instantiated=True))
print("default params:", base)
ref = load_annotation(GOLD)


def tweak(**changes) -> dict:
    params = copy.deepcopy(base)
    for dotted, value in changes.items():
        section, key = dotted.split(".")
        params[section][key] = value
    return params


configs = [
    ("baseline (defaults)", base),
    ("min_duration_off=0.5", tweak(**{"segmentation.min_duration_off": 0.5})),
    ("threshold=0.5", tweak(**{"clustering.threshold": 0.5})),
    ("threshold=0.8", tweak(**{"clustering.threshold": 0.8})),
    ("Fa=0.2", tweak(**{"clustering.Fa": 0.2})),
    ("Fb=2.0", tweak(**{"clustering.Fb": 2.0})),
]

print("\n" + format_header())
for name, params in configs:
    pipe.instantiate(params)
    hyp = pipe(AUDIO).speaker_diarization
    print(format_row(name, score_der(ref, hyp)), flush=True)
