"""Shared fixtures. Every test runs against a throwaway data folder, never the real store."""

from __future__ import annotations

import json
import math
import shutil
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SR = 16000


@pytest.fixture(autouse=True)
def isolated_data(tmp_path, monkeypatch):
    """Point APPDATA, LOCALAPPDATA and the XDG folders at tmp_path."""
    roaming, local = tmp_path / "Roaming", tmp_path / "Local"
    roaming.mkdir()
    local.mkdir()
    for name, value in (("APPDATA", roaming), ("LOCALAPPDATA", local),
                        ("XDG_DATA_HOME", roaming), ("XDG_CACHE_HOME", local)):
        monkeypatch.setenv(name, str(value))
    return tmp_path


def write_wav(path: Path, seconds: float, voiced=()) -> Path:
    """Quiet noise, with a 150 Hz voice-like tone over each (start, end) in voiced."""
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.002, int(seconds * SR))
    t = np.arange(len(x)) / SR
    for start, end in voiced:
        a, b = int(start * SR), int(end * SR)
        x[a:b] += 0.3 * np.sin(2 * math.pi * 150 * t[a:b])
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return path


def write_record(path: Path, segments, **extra) -> Path:
    path.write_text(json.dumps({"segments": segments, **extra}), encoding="utf-8")
    return path


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
