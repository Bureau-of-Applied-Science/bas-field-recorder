"""The service endpoints, merging a result into a record, and the MCP view of it."""

from __future__ import annotations

import json

import pytest

from conftest import write_record


# ---------------------------------------------------------------------------
# json_store.merge_analysis
# ---------------------------------------------------------------------------

def _result_for(segments):
    import emotion
    rows = [{"start": emotion._finite(s.get("start")), "end": emotion._finite(s.get("end")),
             "speaker": s.get("speaker", ""), "text": str(s.get("text") or "").strip(),
             "flags": [], "analysis": {}} for s in segments]
    return {"rows": rows, "report": "r", "warnings": []}


def test_merge_matches_rows_to_segments(tmp_path):
    from recorder import json_store
    segs = [{"start": 0, "end": 1, "speaker": "A", "text": " hi "},
            {"start": None, "end": float("nan"), "speaker": None, "text": None}]
    record = write_record(tmp_path / "r.json", segs, notes="keep me")
    result = tmp_path / "r.analysis.json"
    result.write_text(json.dumps(_result_for(segs)), encoding="utf-8")
    assert json_store.merge_analysis(result, record)
    merged = json.loads(record.read_text(encoding="utf-8"))
    assert merged["analysis"]["report"] == "r" and merged["notes"] == "keep me"
    assert not result.exists()


def test_merge_refuses_a_changed_transcript(tmp_path):
    from recorder import json_store
    segs = [{"start": 0, "end": 1, "speaker": "A", "text": "hi"}]
    record = write_record(tmp_path / "r.json", segs)
    result = tmp_path / "r.analysis.json"
    result.write_text(json.dumps(_result_for(segs)), encoding="utf-8")
    write_record(record, [{"start": 0, "end": 1, "speaker": "A", "text": "hello"}])
    assert not json_store.merge_analysis(result, record)
    assert "analysis" not in json.loads(record.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# transcription_server
# ---------------------------------------------------------------------------

@pytest.fixture
def client():
    fastapi = pytest.importorskip("fastapi.testclient")
    try:
        import transcription_server as ts
    except TypeError as exc:  # FastAPI and Starlette versions that do not fit together
        pytest.skip(f"this Python's FastAPI cannot start ({exc}); run with the backend Python")
    ts._jobs.clear()
    ts._queue.clear()
    yield fastapi.TestClient(ts.app), ts
    ts._jobs.clear()
    ts._queue.clear()


def _analyze_body(**over):
    body = {"audio_path": "C:/r/a.mp3", "record_path": "C:/r/a.json",
            "result_path": "C:/tmp/a.analysis.json", "listen": 999}
    body.update(over)
    return body


def test_health_reports_api_version(client):
    c, ts = client
    assert c.get("/health").json() == {"status": "ready", "api": ts.API_VERSION}


def test_analyze_queues_with_clamped_listen(client):
    c, ts = client
    r = c.post("/analyze", json=_analyze_body())
    assert r.status_code == 201
    job = ts._jobs[r.json()["job_id"]]
    assert job.kind == "analyze" and job.analysis["listen_per_hour"] == 50
    listed = c.get("/jobs").json()[0]
    assert listed["kind"] == "analyze" and listed["progress"] == ""


@pytest.mark.parametrize("field, value", [
    ("result_path", "C:/Windows/system32/evil.dll"),
    ("record_path", "C:/r/a.txt"),
])
def test_analyze_rejects_unexpected_paths(client, field, value):
    c, _ = client
    assert c.post("/analyze", json=_analyze_body(**{field: value})).status_code == 422


def test_running_job_reports_progress(client, tmp_path):
    c, ts = client
    job_id = c.post("/analyze", json=_analyze_body()).json()["job_id"]
    job = ts._jobs[job_id]
    job.status, job.progress_file = "running", str(tmp_path / "p.txt")
    (tmp_path / "p.txt").write_text("Analyzing (1/3 emotion2vec): block 2 of 9", encoding="utf-8")
    assert c.get(f"/jobs/{job_id}").json()["progress"].endswith("block 2 of 9")


# ---------------------------------------------------------------------------
# MCP
# ---------------------------------------------------------------------------

def test_get_record_leaves_rows_to_get_analysis(isolated_data):
    pytest.importorskip("mcp")
    import bas_records_mcp as m
    from recorder import user_data
    rows = [{"start": float(i), "end": i + 1.0, "speaker": "A", "text": "t",
             "flags": ["f"] if i % 2 else [], "priority": float(i)} for i in range(1000)]
    write_record(user_data.records_dir() / "x.json", [], record_id="rid",
                 analysis={"rows": rows, "report": "the report", "created_at": "now"})
    out = m.get_record("rid")
    assert out["analysis"]["report"] == "the report"
    assert out["analysis"]["flagged_total"] == 500
    assert len(json.dumps(out)) < 2000
    got = m.get_analysis("rid", start_seconds=100, end_seconds=200, limit=10)
    assert got["flagged_total"] == 50 and len(got["flagged_moments"]) == 10
    assert [r["start"] for r in got["flagged_moments"]] == sorted(r["start"] for r in got["flagged_moments"])


def test_get_analysis_gives_turns_arc_and_marks(isolated_data):
    pytest.importorskip("mcp")
    import bas_records_mcp as m
    from recorder import user_data
    turns = [{"start": i * 10.0, "end": i * 10.0 + 5, "speaker": "A", "text": "t",
              "flags": ["f"] if i % 2 else [], "priority": 1.0} for i in range(10)]
    arc = {"window": 300, "speakers": [{"speaker": "A", "name": "Speaker 1", "talk": 50,
                                        "points": [[0, 50.0, 0.5, 0.0, 5]]}]}
    write_record(user_data.records_dir() / "x.json", [], record_id="rid", speaker_names={"A": "Ann"},
                 analysis={"rows": [], "turns": turns, "arc": arc, "report": "r"},
                 analysis_feedback={"30.00": {"useful": False}})
    assert m.get_record("rid")["analysis"]["flagged_total"] == 5
    got = m.get_analysis("rid")
    assert [t["start"] for t in got["flagged_moments"]] == [10.0, 30.0, 50.0, 70.0, 90.0]
    assert [t["user_marked_useful"] for t in got["flagged_moments"]][:2] == [None, False]
    assert got["arc"]["speakers"][0]["speaker"] == "Ann"


def test_voices_job_is_queued(client, tmp_path):
    client, ts = client
    body = {"audio_path": str(tmp_path / "a.mp3"), "record_path": str(tmp_path / "a.json"),
            "result_path": str(tmp_path / "a.voices.json")}
    r = client.post("/voices", json=body)
    assert r.status_code == 201
    job = ts._jobs[r.json()["job_id"]]
    assert job.kind == "voices" and job.analysis["result_path"].endswith(".voices.json")
    assert ts._SCRIPT_JOBS["voices"] == ("speakers", "match_voices")
    bad = dict(body, result_path=str(tmp_path / "a.analysis.json"))
    assert client.post("/voices", json=bad).status_code == 422
