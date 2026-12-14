"""The GUI side of an analysis job: queue mirror, merge on completion, detail view. Offscreen Qt."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from conftest import write_record  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class FakeServer:
    def __init__(self):
        self.jobs, self.posts = [], []

    def is_ready(self):
        return True

    def get(self, path, timeout=3.0):
        return self.jobs

    def post(self, path, body=None, timeout=5.0):
        self.posts.append((path, body))
        return {"job_id": "j1", "status": "queued"}

    def delete(self, path, timeout=5.0):
        return {"cancelled": True}


@pytest.fixture
def record(isolated_data):
    from recorder import user_data
    segs = [{"start": 0.0, "end": 2.0, "speaker": "A", "text": "hello"}]
    audio = user_data.records_dir() / "call.mp3"
    audio.write_bytes(b"")
    write_record(audio.with_suffix(".json"), segs, record_id="rid", notes="n")
    return audio, segs


def test_analysis_job_progress_and_merge(app, record):
    from recorder import json_store
    from recorder.settings import Settings
    from recorder.transcription_queue import TranscriptionQueue

    audio, segs = record
    server = FakeServer()
    queue = TranscriptionQueue(server)
    queue._poll_timer.stop()
    done, errors = [], []
    queue.job_done.connect(done.append)
    queue.job_error.connect(lambda *a: errors.append(a))

    assert queue.enqueue_analysis(audio, Settings()) == "j1"
    path, body = server.posts[0]
    assert path == "/analyze" and body["result_path"].endswith("call.analysis.json")
    assert queue.enqueue_analysis(audio, Settings()) is None, "second job for the same record"

    server.jobs = [{"job_id": "j1", "status": "running", "kind": "analyze",
                    "audio_path": str(audio), "progress": "Analyzing (1/4 sensevoice): block 1 of 1"}]
    queue._poll()
    assert queue.active_job_for(audio).progress.endswith("block 1 of 1")

    rows = [dict(s, flags=[], analysis={}) for s in segs]
    Path(body["result_path"]).write_text(json.dumps({"rows": rows, "report": "## Done"}), encoding="utf-8")
    server.jobs[0].update(status="done", progress="")
    queue._poll()
    assert done == ["j1"] and not errors
    merged = json_store.load(audio.with_suffix(".json"))
    assert merged["analysis"]["report"] == "## Done" and merged["notes"] == "n"


def test_detail_view_shows_job_and_report(app, record):
    from recorder.recording_detail import RecordingDetail
    from recorder.transcription_queue import QueuedJob, TranscriptionQueue

    audio, segs = record
    queue = TranscriptionQueue(FakeServer())
    queue._poll_timer.stop()
    detail = RecordingDetail(queue)
    detail._audio_path = audio
    detail._data = {"segments": segs, "analysis": {"report": "## Summary\n\n- calm <b>x</b> ![i](C:/x.png)"}}

    queue._jobs["j"] = QueuedJob("j", str(audio), "call", status="running", kind="analyze",
                                 progress="Listening again: moment 2 of 6")
    queue.queue_updated.emit()
    assert not detail._btn_analyze.isEnabled()
    assert detail._btn_analyze.text() == "Analyzing…"
    assert detail._job_label.text() == "Listening again: moment 2 of 6"

    queue._jobs["j"].status = "done"
    queue.queue_updated.emit()
    assert detail._btn_analyze.isEnabled() and detail._job_label.isHidden()

    detail._show_analysis = True
    detail._render_view()
    html = detail._report_view.toHtml()
    assert "Summary" in detail._report_view.toPlainText()
    assert "<img" not in html, "images in model text must not load"


def test_settings_analysis_tab_saves(app, isolated_data):
    from recorder.settings import Settings, SettingsWindow

    class NoDevices:
        def list_input_devices(self):
            return []

        def list_loopback_devices(self):
            return []

    s = Settings()
    win = SettingsWindow(s, NoDevices())
    win._auto_analyze_cb.setChecked(True)
    win._listen_spin.setValue(0)
    win._writer_edit.setText("  ")
    win._llm_cpu_cb.setChecked(True)
    win._save()
    loaded = Settings.load()
    assert loaded.auto_analyze and loaded.analysis_listen == 0 and loaded.analysis_llm_on_cpu
    assert loaded.analysis_writer == "qwen3.5:9b-q4_K_M"
