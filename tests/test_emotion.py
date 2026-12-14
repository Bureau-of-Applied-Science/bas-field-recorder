"""emotion.py with stand-in voice and text models; prosody, audio and flow are real."""

from __future__ import annotations

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

import emotion
from conftest import SR, needs_ffmpeg, write_record, write_wav


# ---------------------------------------------------------------------------
# Stand-ins
# ---------------------------------------------------------------------------

class Calls:
    def __init__(self):
        self.n = {}

    def hit(self, name):
        self.n[name] = self.n.get(name, 0) + 1


@pytest.fixture
def calls(monkeypatch):
    """Stub voice and text models: sad voice on lines containing 'fine'."""
    c = Calls()

    def voice(name):
        def fn(utts, clips, context):
            c.hit(name)
            assert all(len(x) >= SR // 2 for x in clips)
            assert all(len(x) <= emotion.MAX_CLIP * SR + 1 for x in clips)
            return [{"emotion": "sad" if "fine" in u["text"] else "neutral"} for u in utts]
        return fn

    def text(utts, clips, context):
        c.hit("text")
        return [{"sentiment": "positive" if "fine" in u["text"] else "neutral", "confidence": 0.9}
                for u in utts]

    monkeypatch.setattr(emotion, "ANALYZERS", {
        "sensevoice": voice("sensevoice"),
        "emotion2vec": voice("emotion2vec"),
        "prosody": emotion.prosody,
        "text": text,
    })
    monkeypatch.setattr(emotion, "_device", lambda: "cpu")
    return c


def segments(n, step=5.0, length=3.0, speaker="SPEAKER_00"):
    return [{"start": i * step, "end": i * step + length, "speaker": speaker,
             "text": "that is fine" if i % 4 == 0 else "we talked about the plan"}
            for i in range(n)]


@pytest.fixture
def short_record(tmp_path):
    segs = segments(12)
    audio = write_wav(tmp_path / "call.wav", 62, [(s["start"], s["end"]) for s in segs])
    return write_record(tmp_path / "call.json", segs), audio


class FakeServer:
    """llama-server or Ollama on localhost, with a scripted reply per request."""

    def __init__(self, reply):
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, body):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._send(200, {"status": "ok"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.path, body))
                code, out = reply(len(outer.requests), self.path, body)
                self._send(code, out)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def llama_reply(fail=()):
    def reply(n, path, body):
        if n in fail or "all" in fail:
            return 500, {"error": "clip rejected"}
        return 200, {"choices": [{"message": {"content": f"Sounds tense ({n})."}}]}
    return reply


def ollama_reply(n, path, body):
    return 200, {"message": {"content": f"## Note {n}\nSomething happened."}}


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------

def test_pitch_track_finds_a_tone():
    t = np.arange(SR) / SR
    f0 = emotion.pitch_track((0.3 * np.sin(2 * math.pi * 150 * t)).astype(np.float32))
    assert len(f0) > 50
    assert abs(float(np.median(f0)) - 150) < 3


def test_english_detection():
    latin = [{"text": "this is fine"}]
    cjk = [{"text": "这个没问题"}]
    assert emotion._english("en", cjk)
    assert not emotion._english("ja", latin)
    assert emotion._english("auto", latin)
    assert not emotion._english("auto", cjk)
    assert not emotion._english(None, [{"text": ""}])


def test_plain_converts_numpy():
    value = {"a": np.float32(0.5), "b": np.arange(3), "c": [np.int64(2)], "d": float("nan"), "e": object()}
    out = emotion._plain(value)
    json.dumps(out, allow_nan=False)
    assert out["a"] == 0.5 and out["b"] == [0, 1, 2] and out["c"] == [2] and out["d"] is None


def test_local_norm_on_long_recordings():
    """A voice that drifts over a day is compared with the surrounding hour."""
    utts, measures = [], []
    for i in range(10 * 60):  # one line a minute for ten hours
        utts.append({"start": i * 60.0, "end": i * 60.0 + 3, "speaker": "A", "text": "x"})
        measures.append({"pitch_hz": 100.0 + (i // 300) * 100 + (i % 3), "loudness_db": -20.0,
                         "words_per_s": 2.0})
    z = emotion.baselines(utts, measures)
    late = [abs(z[i]["pitch_hz"]) for i in range(420, 480)]  # hour 7, well inside the 200 Hz half
    assert max(late) < 2, "should not be flagged against the morning's lower voice"


def test_cost_counts_cjk_heavier():
    assert emotion._cost("abcd") == 4
    assert emotion._cost("这个") == 8
    lines = [f"[0:{i:02d}] A: \"{'这' * 200}\"" for i in range(60)]
    chunks = emotion._chunks(lines)
    assert len(chunks) > 1
    assert all(emotion._cost(c) <= emotion.CHUNK_ROOM + 1000 for c in chunks)
    short = emotion._shorten("这" * 10000, 2000)
    assert emotion._cost(short) <= 2000 + 40


# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------

@needs_ffmpeg
def test_audio_reads_are_clamped(tmp_path):
    audio = emotion.Audio(write_wav(tmp_path / "a.wav", 10), tmp_path / "a.pcm")
    audio.decode()
    assert abs(audio.duration - 10) < 0.01
    assert len(audio.read(-5, 2)) == 2 * SR
    assert len(audio.read(8, 3600)) == 2 * SR      # not the rest of a long file
    assert len(audio.read(50, 5)) == 0
    assert len(audio.read(float("nan"), 1)) == SR


def test_missing_ffmpeg_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(emotion.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="ffmpeg was not found"):
        emotion.Audio(tmp_path / "a.wav", tmp_path / "a.pcm").decode()


def test_scratch_is_machine_local(isolated_data):
    assert str(emotion.work_dir()).startswith(str(isolated_data / "Local"))


# ---------------------------------------------------------------------------
# Whole runs
# ---------------------------------------------------------------------------

@needs_ffmpeg
def test_cpu_run_flags_and_cleans_up(short_record, calls):
    record, audio = short_record
    result = emotion.analyze(record, audio)
    json.dumps(result, allow_nan=False)
    rows = result["rows"]
    assert len(rows) == 12
    fine = [r for r in rows if "fine" in r["text"]]
    assert all("positive words, negative voice" in r["flags"] for r in fine)
    assert rows[1]["analysis"]["prosody"]["pitch_hz"] == pytest.approx(150, abs=5)
    assert "No NVIDIA GPU" in result["report"]
    assert result["warnings"] == []
    assert not list(emotion.work_dir().glob("*/*"))  # audio and checkpoint gone


@needs_ffmpeg
def test_bad_timestamps_lose_nothing(tmp_path, calls):
    segs = segments(6)
    segs[0]["start"] = -5.0                     # before the recording
    segs[1]["end"] = 1e9                         # far past it
    segs[2]["start"] = None                      # missing
    segs[3]["end"] = segs[3]["start"] - 2        # ends before it starts
    segs[4]["start"] = float("nan")
    audio = write_wav(tmp_path / "a.wav", 40)
    record = tmp_path / "a.json"
    record.write_text(json.dumps({"segments": segs}), encoding="utf-8")  # NaN as JSON allows
    result = emotion.analyze(record, audio)
    assert result["warnings"] == []
    assert all("sensevoice" in r["analysis"] and "prosody" in r["analysis"] for r in result["rows"])
    json.dumps(result, allow_nan=False)


@needs_ffmpeg
def test_plugin_numpy_values_are_saved(short_record, calls, monkeypatch):
    def plugin(utts, clips, context):
        return [{"energy": np.float32(np.abs(x).mean()), "peak": np.max(x)} for x in clips]
    emotion.ANALYZERS["energy"] = plugin
    result = emotion.analyze(*short_record)
    text = json.dumps(result, allow_nan=False)
    assert '"energy"' in text and result["warnings"] == []


@needs_ffmpeg
def test_one_failing_block_is_skipped(tmp_path, calls):
    segs = segments(300, step=5.0)  # 25 minutes: three ten-minute blocks
    audio = write_wav(tmp_path / "a.wav", 1505)
    record = write_record(tmp_path / "a.json", segs)

    def flaky(utts, clips, context):
        if utts[0]["start"] < emotion.BLOCK_SECONDS:
            raise RuntimeError("CUDA out of memory")
        return [{"ok": True} for _ in utts]
    emotion.ANALYZERS["flaky"] = flaky
    result = emotion.analyze(record, audio)
    assert any("flaky failed on 1 of 3 blocks" in w for w in result["warnings"])
    assert result["rows"][-1]["analysis"]["flaky"] == {"ok": True}
    assert result["rows"][0]["analysis"]["flaky"] == {}


@needs_ffmpeg
def test_rerun_resumes_after_a_crash(short_record, calls, monkeypatch):
    real_fuse = emotion.fuse
    monkeypatch.setattr(emotion, "fuse", lambda *a: (_ for _ in ()).throw(RuntimeError("killed")))
    with pytest.raises(RuntimeError, match="killed"):
        emotion.analyze(*short_record)
    before = dict(calls.n)
    assert not list(emotion.work_dir().glob("*/audio.pcm"))
    monkeypatch.setattr(emotion, "fuse", real_fuse)
    emotion.analyze(*short_record)
    assert calls.n == before, "finished analyzer blocks were redone"


def test_stray_audio_from_a_killed_run_is_removed(isolated_data):
    stray = emotion.work_dir() / "abc" / "audio.pcm"
    stray.parent.mkdir(parents=True)
    stray.write_bytes(b"\0" * 10)
    emotion.remove_stray_audio()
    assert not stray.exists()


def test_old_roaming_checkpoints_are_removed(isolated_data, tmp_path):
    old = emotion.instrument_dir() / "checkpoints" / "x"
    old.mkdir(parents=True)
    emotion.Checkpoint(tmp_path / "r.json", [1])
    assert not old.parent.exists()


# ---------------------------------------------------------------------------
# Listening pass
# ---------------------------------------------------------------------------

def _rows_for_listening(audio_seconds=60):
    rows = []
    for i in range(8):
        rows.append({"start": i * 5.0, "end": i * 5.0 + 3, "speaker": "A", "text": "x",
                     "analysis": {}, "z": {}, "flags": ["f"], "priority": 3.0 - i * 0.1})
    return rows


@needs_ffmpeg
@pytest.mark.parametrize("fail, heard, warning", [
    ({1}, 5, "skipped 1 of 6"),
    ({"all"}, 0, "Listening pass failed"),
])
def test_listening_survives_bad_moments(tmp_path, fail, heard, warning):
    audio = emotion.Audio(write_wav(tmp_path / "a.wav", 60), tmp_path / "a.pcm")
    audio.decode()
    server = FakeServer(llama_reply(fail))
    try:
        rows, warnings = _rows_for_listening(), []
        cp = emotion.Checkpoint(tmp_path / "r.json", [1])
        emotion.listen(rows, audio, 6, cp, warnings, url=server.url)
    finally:
        server.close()
    assert sum(1 for r in rows if r.get("heard")) == heard
    assert warning in " ".join(warnings)
    if "all" in fail:
        assert len(server.requests) == 3, "kept trying a dead server"


# ---------------------------------------------------------------------------
# Write-up
# ---------------------------------------------------------------------------

def _day_of_rows(hours=10):
    rows = []
    for i in range(hours * 720):  # a line every five seconds
        start = i * 5.0
        flagged = i % 37 == 0
        rows.append({"start": start, "end": start + 4, "speaker": f"S{i % 3}",
                     "text": "a line of speech " * 4,
                     "analysis": {"emotion2vec": {"emotion": "sad" if flagged else "neutral"}},
                     "z": {}, "flags": ["plain words, charged voice"] if flagged else [],
                     "priority": 2.0 if flagged else 0.0})
    return rows


def test_ten_hour_write_up_covers_every_hour(tmp_path):
    rows = _day_of_rows()
    labels = emotion.speaker_labels(rows, {})
    server = FakeServer(ollama_reply)
    try:
        cp = emotion.Checkpoint(tmp_path / "r.json", [1])
        summary = emotion.write_up(rows, labels, "stub", cp, url=server.url)
    finally:
        server.close()
    assert summary
    prompts = [body["messages"][1]["content"] for _, body in server.requests]
    assert len(prompts) == 11  # one per hour, then the report
    final = prompts[-1]
    for h in range(10):
        assert f"## {emotion.stamp(h * 3600)} to" in final
    assert all(emotion._cost(p) < 4 * 12000 for p in prompts), "prompt could overflow 16k tokens"
    assert server.requests[-1][1]["keep_alive"] == 0


@needs_ffmpeg
def test_gpu_run_without_llm_tools_still_reports(short_record, calls, monkeypatch):
    monkeypatch.setattr(emotion, "_device", lambda: "cuda")
    monkeypatch.setattr(emotion, "find_llama_server", lambda: None)
    result = emotion.analyze(*short_record, ollama_url="http://127.0.0.1:9")
    text = " ".join(result["warnings"])
    assert "llama-server (llama.cpp) was not found" in text
    assert "Written summary skipped" in text
    assert "Flagged moments" in result["report"]


@needs_ffmpeg
def test_progress_file(short_record, calls, tmp_path, monkeypatch):
    progress = tmp_path / "progress.txt"
    monkeypatch.setattr(emotion, "PROGRESS_FILE", str(progress))
    emotion.analyze(*short_record)
    assert progress.read_text(encoding="utf-8") == "Saving"
