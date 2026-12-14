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
                    "audio_path": str(audio), "progress": "Analyzing (1/3 emotion2vec): block 1 of 1"}]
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


def _analysis(n=40):
    turns = [{"start": i * 10.0, "end": i * 10.0 + 4, "speaker": "A" if i % 2 else "B",
              "text": f"line *{i}* [x](file:///c:/)", "flags": ["voice more negative than usual for them"] if i % 4 == 0 else [],
              "priority": float(i % 7), "analysis": {"emotion2vec": {"emotion": "sad"}},
              "z": {"neg": 1.0, "pos": 0.0}} for i in range(n)]
    arc = {"window": 300, "duration": n * 10.0, "speakers": [
        {"speaker": "A", "name": "Speaker 1", "talk": 80, "points": [[0, 80.0, 1.2, 0.0, 3], [300, 5.0, None, None, 0]]},
        {"speaker": "B", "name": "Speaker 2", "talk": 80, "points": [[0, 80.0, -0.1, 1.5, 0], [300, 20.0, 0.0, 0.0, 1]]}]}
    return {"revision": 3, "turns": turns, "arc": arc, "speakers": {"A": "Speaker 1", "B": "Speaker 2"},
            "report": "old report", "warnings": [], "notes": []}


def test_analysis_view_plays_and_takes_marks(app, record):
    from recorder import json_store
    from recorder.analysis_view import moment_key
    from recorder.recording_detail import RecordingDetail
    from recorder.transcription_queue import TranscriptionQueue
    from PySide6.QtCore import QUrl

    audio, _ = record
    queue = TranscriptionQueue(FakeServer())
    queue._poll_timer.stop()
    detail = RecordingDetail(queue)
    detail._audio_path = audio
    detail._json_path = audio.with_suffix(".json")
    detail._data = {"segments": [], "analysis": _analysis(), "speaker_names": {"A": "Ann"}}
    detail._show_analysis = True
    detail._render_view()

    text = detail._report_view.toPlainText()
    assert "Moments worth re-listening to" in text and "Ann:" in text
    assert "line *0* [x](file:///c:/)" in text, "speech shown as typed, not as markdown"
    assert "Useful" in text and "Not useful" in text
    assert detail._arc_view.isVisible() or not detail.isVisible()
    assert detail._arc_view.height() > 0

    played = []
    detail._player_bar.play_from = played.append
    detail._on_report_link(QUrl("play:40.00"))
    assert played == [39.0]

    key = moment_key(detail._data["analysis"]["turns"][4])
    detail._on_report_link(QUrl(f"fb:{key}:1"))
    saved = json_store.load(audio.with_suffix(".json"))["analysis_feedback"]
    assert saved[key]["useful"] is True and saved[key]["flags"] == ["voice more negative than usual for them"]
    assert "Marked useful" in detail._report_view.toPlainText()
    assert json_store.feedback_totals()["by_flag"] == {"voice more negative than usual for them": [1, 1]}

    detail._on_report_link(QUrl(f"fb:{key}:x"))
    assert json_store.load(audio.with_suffix(".json"))["analysis_feedback"] == {}

    image = detail._arc_view.grab()  # paints without error
    assert not image.isNull()


def test_old_analysis_shows_its_own_report(app, record):
    from recorder.recording_detail import RecordingDetail
    from recorder.transcription_queue import TranscriptionQueue

    queue = TranscriptionQueue(FakeServer())
    queue._poll_timer.stop()
    detail = RecordingDetail(queue)
    detail._data = {"segments": [], "analysis": {"report": "## Old style\n\nrows only", "rows": []}}
    detail._show_analysis = True
    detail._render_view()
    assert "Old style" in detail._report_view.toPlainText()
    assert detail._arc_view.isHidden()


def test_show_all_moments():
    from recorder.analysis_view import shown_moments
    turns = _analysis(4000)["turns"]  # 11 hours, 1000 flagged
    top = shown_moments(turns, False)
    assert len(top) == 12 * 5 and top == sorted(top, key=lambda i: turns[i]["start"])
    assert len(shown_moments(turns, True)) == 1000


def _speaker_data():
    segs, t = [], 0.0
    # S0 talks most, S1 next, S2 a fragment of S0's voice, then five tiny voices.
    for label, n in (("S1", 3), ("S0", 10), ("S2", 2), ("S1", 6), ("T1", 1), ("T2", 1), ("T3", 1), ("T4", 1)):
        for _ in range(n):
            segs.append({"start": t, "end": t + (1 if label[0] == "T" else 10), "speaker": label, "text": "words"})
            t += 6
    voices = {"suggested": {"S2": "S0"}, "auto": {}, "speakers": {
        k: {"sample": [1.0, 4.0], "similarity": 0.72 if k == "S2" else 0.3} for k in
        ("S0", "S1", "S2", "T1", "T2", "T3", "T4")}}
    return {"segments": segs, "speaker_names": {"S0": "Ann"}, "speaker_voices": voices}


def test_speaker_dialog_suggests_merges_and_plays(app):
    from recorder.speaker_dialog import SpeakerDialog
    played = []
    dlg = SpeakerDialog(_speaker_data(), play=lambda s, e: played.append((s, e)))
    # Rows by talk time; numbering by first appearance (S1 speaks first).
    assert dlg._order[:2] == ["S0", "S1"]
    assert dlg._labels["S1"].text() == "Speaker 1" and dlg._labels["S0"].text() == "Speaker 2"
    # Five voices under 2%, folded away.
    assert dlg._labels["T1"].isHidden() and "Show" in dlg._more_btn.text()
    # The suggestion is offered, not applied.
    assert "Sounds like Speaker 2 (Ann): 72% voice match" in dlg._hints["S2"].text()
    assert not dlg._hints["S2"].isHidden() or not dlg.isVisible()
    assert dlg._combos["S2"].currentData() is None
    dlg._accept_hint("S2")
    assert dlg._combos["S2"].currentData() == "S0" and not dlg._names["S2"].isEnabled()
    assert dlg._names["S2"].placeholderText() == "Same as Speaker 2 (Ann)"
    # A merged-into voice cannot itself be merged elsewhere (no chains).
    assert not dlg._combos["S0"].isEnabled()
    # Play a sample.
    row = dlg._grid.getItemPosition(dlg._grid.indexOf(dlg._labels["S1"]))[0]
    dlg._grid.itemAtPosition(row, 2).widget().click()
    assert played == [(1.0, 4.0)]
    dlg._names["S1"].setText("Bo")
    dlg._on_accept()
    assert dlg.result_merges == {"S2": "S0"}
    assert dlg.result_names["S1"] == "Bo" and dlg.result_names["S0"] == "Ann" and dlg.result_names["S2"] == ""


def test_speaker_dialog_without_voice_matching(app):
    from recorder.speaker_dialog import SpeakerDialog
    data = _speaker_data()
    del data["speaker_voices"]
    asked = []
    dlg = SpeakerDialog(data, play=None, find_voices=lambda: asked.append(1) or True)
    assert "not compared yet" in dlg._status.text() and not dlg._compare_btn.isHidden()
    dlg._compare_btn.click()
    assert asked and "updates when it finishes" in dlg._status.text()
    # Results arrive while it is open: the strong match is merged.
    fresh = _speaker_data()
    fresh["speaker_voices"]["auto"] = {"S2": "S0"}
    fresh["speaker_merges"] = {"S2": "S0"}
    dlg.update_voices(fresh)
    assert dlg._combos["S2"].currentData() == "S0" and "1 label merged" in dlg._status.text()


def test_voices_job_merges_into_the_record(app, record):
    from recorder import json_store
    from recorder.transcription_queue import TranscriptionQueue

    audio, segs = record
    server = FakeServer()
    queue = TranscriptionQueue(server)
    queue._poll_timer.stop()
    done = []
    queue.job_done.connect(done.append)
    assert queue.enqueue_voices(audio, then_analyze=True) == "j1"
    path, body = server.posts[0]
    assert path == "/voices" and body["result_path"].endswith("call.voices.json")
    assert queue.job("j1").then_analyze and queue.enqueue_voices(audio) is None

    result = {"digest": json_store.transcript_digest(segs), "auto": {}, "suggested": {}, "speakers": {}}
    Path(body["result_path"]).write_text(json.dumps(result), encoding="utf-8")
    server.jobs = [{"job_id": "j1", "status": "done", "kind": "voices", "audio_path": str(audio)}]
    queue._poll()
    assert done == ["j1"]
    stored = json_store.load(audio.with_suffix(".json"))
    assert stored["speaker_voices"]["digest"] == result["digest"] and stored["speaker_merges"] == {}


def test_analysis_view_notes_changed_speakers():
    from recorder.analysis_view import build_markdown
    analysis = _analysis(4)
    analysis["speaker_merges"] = {}
    assert "merged or separated" in build_markdown(analysis, {}, {}, False, {"B": "A"})
    assert "merged or separated" not in build_markdown(analysis, {}, {}, False, {})
