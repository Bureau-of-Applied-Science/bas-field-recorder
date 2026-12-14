"""Voice matching (speakers.py), merges in the store and transcript, and their effect on analysis."""

from __future__ import annotations

import json
import math
import wave

import numpy as np
import pytest

import emotion
import speakers
from conftest import SR, needs_ffmpeg, write_record


# ---------------------------------------------------------------------------
# Suggestions from similarities
# ---------------------------------------------------------------------------

def _sims(pairs):
    out = {}
    for (a, b), v in pairs.items():
        out[(a, b)] = out[(b, a)] = v
    return out


def test_strong_clear_match_is_merged():
    talk = {"A": 1000, "B": 800, "a": 20}
    sims = _sims({("a", "A"): 0.85, ("a", "B"): 0.4, ("A", "B"): 0.3})
    suggested, auto = speakers.suggest(sims, talk)
    assert suggested == {"a": "A"} and auto == {"a": "A"}


def test_likely_match_is_only_suggested():
    talk = {"A": 1000, "B": 800, "a": 20}
    sims = _sims({("a", "A"): 0.7, ("a", "B"): 0.4, ("A", "B"): 0.3})
    assert speakers.suggest(sims, talk) == ({"a": "A"}, {})


def test_no_clear_winner_no_suggestion():
    """One compressed line: everyone sounds alike, so nothing is decided."""
    talk = {"A": 1000, "B": 800, "C": 600, "a": 20}
    sims = _sims({("a", "A"): 0.85, ("a", "B"): 0.7, ("a", "C"): 0.6,
                  ("A", "B"): 0.6, ("A", "C"): 0.55, ("B", "C"): 0.58})
    assert speakers.typical_difference(sims, talk) == 0.58
    assert speakers.suggest(sims, talk) == ({}, {})
    # The same match on a normal call, where distinct voices sit near 0.3:
    normal = _sims({("a", "A"): 0.85, ("a", "B"): 0.4, ("a", "C"): 0.35,
                    ("A", "B"): 0.3, ("A", "C"): 0.25, ("B", "C"): 0.2})
    assert speakers.suggest(normal, talk) == ({"a": "A"}, {"a": "A"})


def test_merges_go_to_the_bigger_voice_and_chains_resolve():
    talk = {"A": 1000, "B": 900, "b": 50, "c": 10}
    sims = _sims({("b", "A"): 0.9, ("c", "b"): 0.95, ("c", "A"): 0.82,
                  ("A", "B"): 0.3, ("b", "B"): 0.35, ("c", "B"): 0.3})
    suggested, auto = speakers.suggest(sims, talk)
    assert suggested == {"b": "A", "c": "A"} and auto == suggested


def test_two_fragments_of_one_person_do_not_block_each_other():
    """Each fragment's closest rival is the other fragment, which also sounds like A."""
    talk = {"A": 1000, "B": 900, "a1": 30, "a2": 20}
    sims = _sims({("a1", "A"): 0.8, ("a2", "A"): 0.78, ("a1", "a2"): 0.79,
                  ("A", "B"): 0.3, ("a1", "B"): 0.35, ("a2", "B"): 0.33})
    suggested, _ = speakers.suggest(sims, talk)
    assert suggested == {"a1": "A", "a2": "A"}


def test_digest_matches_the_store():
    from recorder import json_store
    segs = [{"start": 1, "end": "2.5", "speaker": "A", "text": " hi "},
            {"start": None, "end": float("nan"), "text": None},
            {"start": 3.004, "end": 4.0, "speaker": "B", "text": "日本"}]
    assert speakers.transcript_digest(segs) == json_store.transcript_digest(segs)
    assert speakers.transcript_digest(segs) != json_store.transcript_digest(segs[:2])


# ---------------------------------------------------------------------------
# A whole run, with a stand-in voice model
# ---------------------------------------------------------------------------

def _tones(path, seconds, spans):
    """Silence, with a tone of the given frequency over each (start, end, hz)."""
    x = np.random.default_rng(0).normal(0, 0.002, int(seconds * SR))
    t = np.arange(len(x)) / SR
    for start, end, hz in spans:
        a, b = int(start * SR), int(end * SR)
        x[a:b] += 0.3 * np.sin(2 * math.pi * hz * t[a:b])
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return path


def fake_embed(clip):
    """A 'voice' is its pitch: 150 Hz and 300 Hz are different people."""
    hz = np.argmax(np.abs(np.fft.rfft(clip))) * SR / len(clip)
    return np.array([1.0, 0.0]) if hz < 225 else np.array([0.0, 1.0])


@pytest.fixture
def split_call(tmp_path):
    """A at 150 Hz, B at 300 Hz, and "A2": a few lines of A's voice under another label."""
    segs, spans = [], []
    for i in range(30):
        start = i * 4.0
        label = "B" if i % 2 else ("A2" if i % 10 == 4 else "A")
        segs.append({"start": start, "end": start + 3, "speaker": label, "text": f"line {i}"})
        spans.append((start, start + 3, 300 if label == "B" else 150))
    audio = _tones(tmp_path / "call.wav", 122, spans)
    return write_record(tmp_path / "call.json", segs), audio


@needs_ffmpeg
def test_match_voices_finds_the_split(split_call):
    from recorder import json_store
    record, audio = split_call
    result = speakers.match_voices(record, audio, embed=fake_embed)
    assert result["auto"] == {"A2": "A"} and result["suggested"] == {"A2": "A"}
    a2 = result["speakers"]["A2"]
    assert a2["nearest"] == "A" and a2["similarity"] == 1.0 and a2["runner_up"] == 0.0
    assert a2["lines"] == 3 and len(a2["sample"]) == 2
    assert not list(emotion.work_dir().glob("voices-*")), "scratch audio left behind"
    json.dumps(result, allow_nan=False)

    # The GUI stores it; the strong match becomes a merge.
    out = record.with_name("call.voices.json")
    out.write_text(json.dumps(result), encoding="utf-8")
    assert json_store.merge_voices(out, record)
    stored = json_store.load(record)
    assert stored["speaker_merges"] == {"A2": "A"} and stored["speaker_voices"]["auto"] == {"A2": "A"}

    # The user undid it: a later run does not merge again.
    json_store.update_fields(record, speaker_merges={})
    out.write_text(json.dumps(result), encoding="utf-8")
    assert json_store.merge_voices(out, record)
    assert json_store.load(record)["speaker_merges"] == {}


def test_merge_voices_refuses_a_changed_transcript(tmp_path):
    from recorder import json_store
    record = write_record(tmp_path / "r.json", [{"start": 0, "end": 1, "speaker": "A", "text": "x"}])
    out = tmp_path / "r.voices.json"
    out.write_text(json.dumps({"digest": "something else", "auto": {"A": "B"}}), encoding="utf-8")
    assert not json_store.merge_voices(out, record)
    assert "speaker_merges" not in json_store.load(record) and not out.exists()


# ---------------------------------------------------------------------------
# Merges in the transcript and in analysis
# ---------------------------------------------------------------------------

def test_transcript_reads_merged_labels_as_one():
    from recorder.transcript import build_transcript, speaker_numbers
    data = {"segments": [
        {"start": 0, "end": 1, "speaker": "S2", "text": "Hello."},
        {"start": 1, "end": 2, "speaker": "S0", "text": "Hi."},
        {"start": 2, "end": 3, "speaker": "S1", "text": "Me again."},
    ], "speaker_names": {"S0": "Ann"}, "speaker_merges": {"S1": "S0"}}
    assert build_transcript(data, "reading") == "SPEAKER 1\nHello.\n\nANN\nHi. Me again."
    lines = build_transcript(data).splitlines()
    assert "Ann" in lines[2]
    assert speaker_numbers(data) == {"S2": 0, "S0": 1, "S1": 1}
    # A merge cycle (hand-edited file) must not hang.
    data["speaker_merges"] = {"S1": "S0", "S0": "S1"}
    assert build_transcript(data)


@needs_ffmpeg
def test_analysis_scores_merged_labels_as_one(split_call, monkeypatch):
    record, audio = split_call
    data = json.loads(record.read_text(encoding="utf-8"))
    data["speaker_merges"] = {"A2": "A"}
    record.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(emotion, "ANALYZERS", {"prosody": emotion.prosody})
    monkeypatch.setattr(emotion, "VOICE_MODELS", ("prosody",))
    monkeypatch.setattr(emotion, "_device", lambda: "cpu")
    result = emotion.analyze(record, audio, isolate=False)
    assert {t["speaker"] for t in result["turns"]} == {"A", "B"}
    assert {r["speaker"] for r in result["rows"]} == {"A", "A2", "B"}, "rows keep raw labels"
    assert result["speaker_merges"] == {"A2": "A"}
    assert len(result["arc"]["speakers"]) == 2
