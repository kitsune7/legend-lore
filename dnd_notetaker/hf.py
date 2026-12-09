"""Hugging Face authentication and loading for the project's pyannote models."""
from __future__ import annotations

import os
from pathlib import Path

DIARIZATION_PIPELINE = "pyannote/speaker-diarization-community-1"
EMBEDDING_MODEL = "pyannote/embedding"


def token() -> str | None:
    """HF token from the environment, falling back to a local `.env` file."""
    for name in ("HF_TOKEN", "HUGGINGFACE_TOKEN"):
        if os.environ.get(name):
            return os.environ[name]
    env = Path(".env")
    if env.exists():
        for line in env.read_text().splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "HF_TOKEN" and value.strip():
                return value.strip()
    return None


def load_pipeline(name: str = DIARIZATION_PIPELINE):
    from pyannote.audio import Pipeline

    pipe = Pipeline.from_pretrained(name, token=token())
    if pipe is None:
        raise RuntimeError(_access_error(name))
    return pipe


def _access_error(name: str) -> str:
    return f"Could not load {name}. Check HF_TOKEN and model access at https://huggingface.co/{name}."


def load_model(name: str):
    from pyannote.audio import Model

    model = Model.from_pretrained(name, token=token())
    if model is None:
        raise RuntimeError(_access_error(name))
    return model


def load_embedding(name: str = EMBEDDING_MODEL):
    from pyannote.audio import Inference

    return Inference(load_model(name), window="whole")
