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

    def voice(utts, clips, context):
        c.hit("emotion2vec")
        assert all(len(x) >= SR // 2 for x in clips)
        assert all(len(x) <= emotion.MAX_CLIP * SR + 1 for x in clips)
        return [stub_voice("sad" if "fine" in u["text"] else "neutral") for u in utts]

    def text(utts, clips, context):
        c.hit("text")
        return [{"sentiment": "positive" if "fine" in u["text"] else "neutral", "confidence": 0.9}
                for u in utts]

    monkeypatch.setattr(emotion, "ANALYZERS", {
        "emotion2vec": voice,
        "prosody": emotion.prosody,
        "text": text,
    })
    monkeypatch.setattr(emotion, "_device", lambda: "cpu")
    return c


def stub_voice(label, strength=0.8):
    probs = {k: 0.0 for k in ("angry", "disgusted", "fearful", "happy", "neutral", "other",
                              "sad", "surprised", "unk")}
    probs["neutral"] = round(1 - strength, 3)
    probs[label] = probs.get(label, 0.0) + strength
    return {"emotion": label, "confidence": strength, "probs": probs, "model": "stub"}


def run(record, audio, **kw):
    """analyze() in this process, where the stand-in models are."""
    return emotion.analyze(record, audio, isolate=False, **kw)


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


def llama_reply(fail=(), content=None):
    def reply(n, path, body):
        if n in fail or "all" in fail:
            return 500, {"error": "clip rejected"}
        text = content or json.dumps({"feeling": "frustrated", "confidence": "high",
                                      "cue": "sigh", "note": f"Sounds tense ({n})."})
        return 200, {"choices": [{"message": {"content": text}}]}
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
    result = run(record, audio)
    json.dumps(result, allow_nan=False)
    rows, turns = result["rows"], result["turns"]
    assert len(rows) == 12 and len(turns) == 12  # gaps of 2 s: one turn each
    assert [r["turn"] for r in rows] == list(range(12))
    fine = [t for t in turns if "fine" in t["text"]]
    assert all("positive words, negative voice" in t["flags"] for t in fine)
    assert not any(t["flags"] for t in turns if "fine" not in t["text"])
    assert turns[1]["analysis"]["prosody"]["pitch_hz"] == pytest.approx(150, abs=5)
    assert "No NVIDIA GPU" in result["report"] and result["notes"]
    assert result["warnings"] == []
    assert result["arc"]["speakers"][0]["points"]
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
    result = run(record, audio)
    assert result["warnings"] == []
    assert len(result["rows"]) == 6
    assert all("emotion2vec" in t["analysis"] and "prosody" in t["analysis"] for t in result["turns"])
    json.dumps(result, allow_nan=False)


@needs_ffmpeg
def test_plugin_numpy_values_are_saved(short_record, calls, monkeypatch):
    def plugin(utts, clips, context):
        return [{"energy": np.float32(np.abs(x).mean()), "peak": np.max(x)} for x in clips]
    emotion.ANALYZERS["energy"] = plugin
    result = run(*short_record)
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
    result = run(record, audio)
    assert any("flaky failed on 1 of 3 blocks" in w for w in result["warnings"])
    assert result["turns"][-1]["analysis"]["flaky"] == {"ok": True}
    assert result["turns"][0]["analysis"]["flaky"] == {}


@needs_ffmpeg
def test_rerun_resumes_after_a_crash(short_record, calls, monkeypatch):
    real_fuse = emotion.fuse
    monkeypatch.setattr(emotion, "fuse", lambda *a: (_ for _ in ()).throw(RuntimeError("killed")))
    with pytest.raises(RuntimeError, match="killed"):
        run(*short_record)
    before = dict(calls.n)
    assert not list(emotion.work_dir().glob("*/audio.pcm"))
    monkeypatch.setattr(emotion, "fuse", real_fuse)
    run(*short_record)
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
    if heard:
        assert all("listener hears frustrated" in r["flags"] for r in rows if r.get("heard"))
        assert server.requests[0][1]["response_format"] == {"type": "json_object"}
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
    arc = emotion.build_arc(rows, labels, 36000)
    server = FakeServer(ollama_reply)
    try:
        cp = emotion.Checkpoint(tmp_path / "r.json", [1])
        summary = emotion.write_up(rows, labels, arc, "stub", cp, url=server.url)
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
    result = run(*short_record, ollama_url="http://127.0.0.1:9")
    text = " ".join(result["warnings"])
    assert "llama-server (llama.cpp) was not found" in text
    assert "Written summary skipped" in text
    assert "Flagged moments" in result["report"]
    assert not any("llama" in n for n in result["notes"])


@needs_ffmpeg
def test_progress_file(short_record, calls, tmp_path, monkeypatch):
    progress = tmp_path / "progress.txt"
    monkeypatch.setattr(emotion, "PROGRESS_FILE", str(progress))
    run(*short_record)
    assert progress.read_text(encoding="utf-8") == "Saving"


# ---------------------------------------------------------------------------
# Turns and speaker-relative flags
# ---------------------------------------------------------------------------

def _seg(start, end, speaker="A", text="some words here today"):
    return {"start": start, "end": end, "speaker": speaker, "text": text}


def test_turns_merge_one_speakers_run():
    utts = [_seg(0, 2), _seg(2.5, 4), _seg(4.2, 6, "B"), _seg(9, 10, "B"),  # gap 3 s: new turn
            _seg(10.5, 30, "B"), _seg(30.2, 40, "B")]                       # 25 s cap
    turns = emotion.build_turns(utts)
    assert [t["segments"] for t in turns] == [[0, 1], [2], [3, 4], [5]]
    assert turns[0]["start"] == 0 and turns[0]["end"] == 4
    assert turns[0]["text"] == "some words here today some words here today"


def _turns_with(voice, pitch=None, speaker="A", n=20, text="we went over the plan again"):
    turns = [{"start": i * 10.0, "end": i * 10.0 + 4, "speaker": speaker, "text": text}
             for i in range(n)]
    results = {
        "emotion2vec": [stub_voice(*voice(i)) for i in range(n)],
        "prosody": [{"pitch_hz": (pitch(i) if pitch else 120.0 + i % 3), "loudness_db": -20.0 + i % 2,
                     "words_per_s": 2.0 + (i % 3) / 10} for i in range(n)],
        "text": [{"sentiment": "neutral", "confidence": 0.9} for _ in range(n)],
    }
    return turns, results


def test_a_voice_that_always_reads_sad_is_not_flagged():
    turns, results = _turns_with(lambda i: ("sad", 0.6 + (i % 3) / 100))
    emotion.fuse(turns, results)
    assert not any(t["flags"] for t in turns)


def test_a_change_from_their_usual_is_flagged():
    turns, results = _turns_with(lambda i: ("angry", 0.9) if i == 7 else ("neutral", 0.1))
    emotion.fuse(turns, results)
    assert turns[7]["flags"] == ["voice more negative than usual for them"]
    assert turns[7]["priority"] > 1.5
    assert sum(1 for t in turns if t["flags"]) == 1


def test_pitch_octave_errors_are_folded():
    turns, results = _turns_with(lambda i: ("neutral", 0.1),
                                 pitch=lambda i: 240.0 if i == 5 else 120.0 + i % 3)
    emotion.fuse(turns, results)
    assert not turns[5]["flags"]


def test_one_word_turns_get_no_prosody_flags():
    turns, results = _turns_with(lambda i: ("neutral", 0.1), pitch=lambda i: 170.0 if i == 3 else 120.0 + i % 3)
    turns[3]["text"] = "Yeah."
    emotion.fuse(turns, results)
    assert not turns[3]["flags"]
    turns, results = _turns_with(lambda i: ("neutral", 0.1), pitch=lambda i: 170.0 if i == 3 else 120.0 + i % 3)
    emotion.fuse(turns, results)
    assert turns[3]["flags"] == ["pitch above speaker's norm"]


# ---------------------------------------------------------------------------
# Listener votes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reply, feeling, confidence", [
    ('{"feeling": "Angry", "confidence": "high", "cue": "raised voice", "note": "Shouting."}', "angry", "high"),
    ('```json\n{"feeling": "tired", "confidence": "medium", "cue": "slow", "note": "Flat."}\n```', "tired", "medium"),
    ('{"feeling": "furious", "confidence": "very", "note": "x"}', "uncertain", "low"),
    ("She sounds calm and even.", "uncertain", "low"),
    ("[1, 2]", "uncertain", "low"),
])
def test_parse_vote(reply, feeling, confidence):
    vote, note = emotion.parse_vote(reply)
    assert (vote["feeling"], vote["confidence"]) == (feeling, confidence)
    assert note


def test_votes_change_priority():
    def turn(feeling, confidence):
        return {"flags": ["f"], "priority": 2.0,
                "heard_vote": {"feeling": feeling, "confidence": confidence, "cue": ""}}
    angry, calm, unsure = turn("angry", "high"), turn("neutral", "high"), turn("sad", "low")
    for t in (angry, calm, unsure):
        emotion.apply_vote(t)
    assert angry["priority"] == 4.0 and "listener hears angry" in angry["flags"]
    assert calm["priority"] == 1.2 and calm["flags"] == ["f"]
    assert unsure["priority"] == 2.0


# ---------------------------------------------------------------------------
# Arc
# ---------------------------------------------------------------------------

def test_arc_finds_a_tense_stretch():
    turns = []
    for i in range(240):  # 40 minutes, a turn every 10 s, alternating speakers
        tense = 1200 <= i * 10 < 1800 and i % 2 == 0
        turns.append({"start": i * 10.0, "end": i * 10.0 + 8, "speaker": "AB"[i % 2], "text": "x",
                      "z": {"neg": 2.0 if tense else 0.0, "pos": 0.0},
                      "flags": ["f"] if tense else []})
    labels = {"A": "Ann", "B": "Bo"}
    arc = emotion.build_arc(turns, labels, 2400)
    assert arc["window"] == 120 and len(arc["speakers"]) == 2  # 20 windows
    ann = next(s for s in arc["speakers"] if s["name"] == "Ann")
    assert [p[2] for p in ann["points"]] == [0] * 10 + [2.0] * 5 + [0] * 5
    assert ann["points"][10][4] == 6  # her turns in that window
    assert emotion.build_arc(turns, labels, 36000)["window"] == 1800
    lines = emotion.arc_lines(arc)
    assert lines == ["Ann sounded more negative than their usual from 20:00 to 30:00 (average +2.0 vs usual)"]


def test_arc_ignores_windows_with_little_speech():
    turns = [{"start": 0.0, "end": 3.0, "speaker": "A", "text": "x", "z": {"neg": 4.0, "pos": 0.0}}]
    assert emotion.arc_lines(emotion.build_arc(turns, {"A": "A"}, 600)) == []


# ---------------------------------------------------------------------------
# The analyzers' child process
# ---------------------------------------------------------------------------

@needs_ffmpeg
def test_child_process_failure_is_reported(short_record, monkeypatch):
    real = emotion.subprocess.run

    def crash(cmd, stdout=None, **kw):
        if "--analyzers" not in cmd:
            return real(cmd, stdout=stdout, **kw)  # ffmpeg
        stdout.write(b"Traceback ...\ntorch.OutOfMemoryError: CUDA out of memory\n")
        return type("Done", (), {"returncode": 3})()
    monkeypatch.setattr(emotion.subprocess, "run", crash)
    with pytest.raises(RuntimeError, match="(?s)exit 3.*CUDA out of memory"):
        emotion.analyze(*short_record)
    assert not list(emotion.work_dir().glob("*/child.job"))


@needs_ffmpeg
def test_child_process_results_come_back(short_record, monkeypatch):
    seen, real = {}, emotion.subprocess.run

    def child(cmd, stdout=None, **kw):
        if "--analyzers" not in cmd:
            return real(cmd, stdout=stdout, **kw)  # ffmpeg
        job = json.loads(open(cmd[-1], encoding="utf-8").read())
        seen.update(job)
        out = {"device": "cpu", "warnings": ["w"],
               "results": {"emotion2vec": [stub_voice("neutral", 0.2) for _ in job["turns"]]}}
        open(job["out"], "w", encoding="utf-8").write(json.dumps(out))
        return type("Done", (), {"returncode": 0})()
    monkeypatch.setattr(emotion.subprocess, "run", child)
    result = emotion.analyze(*short_record)
    assert len(seen["turns"]) == 12 and seen["samples"] > 0
    assert result["warnings"] == ["w"] and len(result["turns"]) == 12


def test_one_word_turns_get_no_voice_flags():
    turns, results = _turns_with(lambda i: ("angry", 0.9) if i == 7 else ("neutral", 0.1))
    turns[7]["text"] = "Yeah."
    emotion.fuse(turns, results)
    assert not turns[7]["flags"]
