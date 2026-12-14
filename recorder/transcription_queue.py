"""Transcription queue — submits jobs to the REST server and tracks their state.

TranscriptionQueue is owned by SystemTrayApp and talks to ServerManager for
all HTTP calls. It maintains a local mirror of job state so the UI can reflect
queue depth and individual job status without polling on every paint.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from PySide6.QtCore import QObject, QTimer, Signal, Slot
from PySide6.QtWidgets import QMessageBox

from . import json_store, user_data

if TYPE_CHECKING:
    from .server_manager import ServerManager
    from .settings import Settings


# ---------------------------------------------------------------------------
# Job mirror
# ---------------------------------------------------------------------------

@dataclass
class QueuedJob:
    job_id: str
    audio_path: str
    display_name: str
    status: str = "queued"   # queued | running | done | error | cancelled
    error: Optional[str] = None
    # GUI-managed fields captured from the stub before the transcriber
    # overwrites the JSON; restored once the job finishes.
    gui_snapshot: Optional[dict] = None
    kind: str = "transcribe"  # transcribe | analyze | voices
    progress: str = ""        # latest step a running analysis reported
    then_analyze: bool = False  # voices job queued after a transcription, with auto-analyze on


# Fields owned by the GUI that the transcriber must not clobber.
_GUI_FIELDS = (
    "record_id", "format_revision", "display_name", "created_at",
    "source", "duration_seconds", "participants",
    "speaker_names", "notes", "retain",
)


# ---------------------------------------------------------------------------
# TranscriptionQueue
# ---------------------------------------------------------------------------

class TranscriptionQueue(QObject):
    """Manages the local view of server-side transcription jobs.

    Signals
    -------
    queue_updated()  — emitted whenever the job list changes
    job_done(str)    — job_id of a successfully completed transcription
    job_error(str, str) — (job_id, error_message)
    """

    queue_updated = Signal()
    job_done = Signal(str)
    job_error = Signal(str, str)

    _POLL_MS = 3_000

    def __init__(self, server: "ServerManager", parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._server = server
        self._jobs: dict[str, QueuedJob] = {}   # job_id → QueuedJob
        self._paused = False

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(self._POLL_MS)
        self._poll_timer.timeout.connect(self._poll)
        self._poll_timer.start()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def enqueue(self, audio_path: Path, settings: "Settings") -> Optional[str]:
        """Submit a job. Returns job_id on success, None on failure."""
        if not self._server.is_ready():
            return None

        json_path = audio_path.with_suffix(".json")
        stub = json_store.load(json_path) if json_path.exists() else {}

        # Snapshot the GUI-owned fields now, while the stub still holds the
        # user's name/notes — the transcriber will overwrite the JSON. Mirror
        # it to disk so the fields survive a crash mid-transcription.
        gui_snapshot = {k: stub[k] for k in _GUI_FIELDS if k in stub}
        json_store.write_gui_snapshot(audio_path, gui_snapshot)

        body = {
            "audio_path": str(audio_path),
            "workspace_path": str(user_data.records_dir()),
            "backend": settings.transcription_backend,
            "model": settings.model,
            "language": settings.language or "en",
            "speakers": None,
            "hf_token": settings.hf_token or None,
            "api_key": settings.assemblyai_api_key or None,
            "display_name": stub.get("display_name", audio_path.stem),
        }

        resp = self._server.post("/jobs", body=body)
        if resp is None:
            return None

        job_id = resp.get("job_id")
        if not job_id:
            return None

        self._jobs[job_id] = QueuedJob(
            job_id=job_id,
            audio_path=str(audio_path),
            display_name=body["display_name"],
            status="queued",
            gui_snapshot=gui_snapshot,
        )
        self.queue_updated.emit()
        return job_id

    def enqueue_analysis(self, audio_path: Path, settings: "Settings") -> Optional[str]:
        """Queue emotion analysis of a transcribed record.

        Returns None when the service is not ready or the record already has a
        job in flight.
        """
        if not self._server.is_ready():
            return None
        if any(j.audio_path == str(audio_path) and j.status in ("queued", "running")
               for j in self._jobs.values()):
            return None
        record_path = audio_path.with_suffix(".json")
        record = json_store.load(record_path)
        if not record.get("segments"):
            return None

        name = record.get("display_name") or audio_path.stem
        result_path = json_store.analysis_result_path(audio_path)
        result_path.unlink(missing_ok=True)
        resp = self._server.post("/analyze", body={
            "audio_path": str(audio_path),
            "record_path": str(record_path),
            "result_path": str(result_path),
            "language": settings.language or "en",
            "listen": settings.analysis_listen,
            "writer": settings.analysis_writer,
            "llm_on_cpu": settings.analysis_llm_on_cpu,
            "display_name": name,
        })
        job_id = (resp or {}).get("job_id")
        if not job_id:
            return None
        self._jobs[job_id] = QueuedJob(
            job_id=job_id, audio_path=str(audio_path), display_name=name, kind="analyze",
        )
        self.queue_updated.emit()
        return job_id

    def enqueue_voices(self, audio_path: Path, then_analyze: bool = False) -> Optional[str]:
        """Queue voice matching of a record's speaker labels (speakers.py).

        Quick: seconds of GPU time. Returns None when the service is not ready,
        the record has a job in flight, or it has no transcript.
        """
        if not self._server.is_ready() or self.active_job_for(audio_path):
            return None
        record_path = audio_path.with_suffix(".json")
        record = json_store.load(record_path)
        if not record.get("segments"):
            return None
        name = record.get("display_name") or audio_path.stem
        result_path = json_store.voices_result_path(audio_path)
        result_path.unlink(missing_ok=True)
        resp = self._server.post("/voices", body={
            "audio_path": str(audio_path),
            "record_path": str(record_path),
            "result_path": str(result_path),
            "display_name": name,
        })
        job_id = (resp or {}).get("job_id")
        if not job_id:
            return None
        self._jobs[job_id] = QueuedJob(
            job_id=job_id, audio_path=str(audio_path), display_name=name, kind="voices",
            then_analyze=then_analyze,
        )
        self.queue_updated.emit()
        return job_id

    def job(self, job_id: str) -> Optional[QueuedJob]:
        return self._jobs.get(job_id)

    def active_job_for(self, audio_path: Path) -> Optional[QueuedJob]:
        """The queued or running job for this record, if any."""
        for j in self._jobs.values():
            if j.audio_path == str(audio_path) and j.status in ("queued", "running"):
                return j
        return None

    def cancel_job(self, job_id: str, parent_widget=None) -> None:
        """Cancel a job with a user-facing warning for running jobs."""
        job = self._jobs.get(job_id)
        if job is None:
            return

        if job.status == "running":
            noun = {"analyze": "analysis", "voices": "voice matching"}.get(job.kind, "transcription")
            lost = (
                "Finished steps are kept, so analyzing again picks up from there."
                if job.kind == "analyze" else
                "Voice matching can simply be run again." if job.kind == "voices" else
                f"Cancelling a running {noun} discards all progress."
            )
            reply = QMessageBox.warning(
                parent_widget,
                f"Cancel {noun}",
                f"{lost}\nThe audio file is not affected.\n\nCancel anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        self._server.delete(f"/jobs/{job_id}")
        if job_id in self._jobs:
            self._jobs[job_id].status = "cancelled"
            self._clear_snapshot(self._jobs[job_id])
        self.queue_updated.emit()

    def pause_queue(self) -> None:
        self._server.post("/queue/pause")
        self._paused = True
        self.queue_updated.emit()

    def resume_queue(self) -> None:
        self._server.post("/queue/resume")
        self._paused = False
        self.queue_updated.emit()

    def is_paused(self) -> bool:
        return self._paused

    def jobs(self) -> list[QueuedJob]:
        return list(self._jobs.values())

    def active_count(self) -> int:
        return sum(
            1 for j in self._jobs.values()
            if j.status in ("queued", "running")
        )

    # ------------------------------------------------------------------
    # Polling
    # ------------------------------------------------------------------

    @Slot()
    def _poll(self) -> None:
        if not self._server.is_ready():
            return

        server_jobs = self._server.get("/jobs")
        if server_jobs is None:
            return

        changed = False
        for sj in server_jobs:
            job_id = sj.get("job_id")
            status = sj.get("status", "")
            local = self._jobs.get(job_id)

            if local is None:
                # Job exists on server but not locally (app restarted, GUI
                # re-attached). Reload the crash-fallback snapshot from disk so
                # name/notes can still be restored when the job finishes.
                audio_path = sj.get("audio_path", "")
                kind = sj.get("kind", "transcribe")
                snapshot = (
                    json_store.read_gui_snapshot(Path(audio_path))
                    if audio_path and kind == "transcribe"
                    else {}
                )
                local = QueuedJob(
                    job_id=job_id,
                    audio_path=audio_path,
                    display_name=sj.get("display_name", ""),
                    status=status,
                    error=sj.get("error"),
                    gui_snapshot=snapshot or None,
                    kind=kind,
                )
                self._jobs[job_id] = local
                changed = True
                # A re-attached job may already be done/errored — handle it now
                # rather than waiting for a status change that never comes.
                if status == "done":
                    self._on_job_done(local)
                elif status == "error":
                    self._clear_snapshot(local)
                    self.job_error.emit(job_id, local.error or "Unknown error")
                continue

            progress = sj.get("progress") or ""
            if local.progress != progress:
                local.progress = progress
                changed = True

            if local.status == status:
                continue

            local.status = status
            local.error = sj.get("error")
            changed = True

            if status == "done":
                self._on_job_done(local)
            elif status == "error":
                self._clear_snapshot(local)
                self.job_error.emit(job_id, local.error or "Unknown error")

        if changed:
            self.queue_updated.emit()

    def _on_job_done(self, job: QueuedJob) -> None:
        """Merge transcriber output into the JSON stub, preserving GUI fields.

        The transcriber overwrote the .json with just its output, so the
        name/notes/etc. must come from the snapshot captured at enqueue time
        (reading the .json here would only recover the clobbered values). The
        in-memory snapshot is used first, falling back to the on-disk copy for
        jobs re-attached after a crash.
        """
        audio_path = Path(job.audio_path)
        json_path = audio_path.with_suffix(".json")
        if job.kind == "analyze":
            result = json_store.analysis_result_path(audio_path)
            # Absent means an earlier poll or startup already collected it.
            if result.exists() and not json_store.merge_analysis(result, json_path):
                self.job_error.emit(job.job_id, "The transcript changed during analysis. Run it again.")
                return
            self.job_done.emit(job.job_id)
            return
        if job.kind == "voices":
            result = json_store.voices_result_path(audio_path)
            if result.exists() and not json_store.merge_voices(result, json_path):
                self.job_error.emit(job.job_id, "The transcript changed during voice matching. Run it again.")
                return
            self.job_done.emit(job.job_id)
            return
        snapshot = job.gui_snapshot or json_store.read_gui_snapshot(audio_path)
        if json_path.exists() and snapshot:
            try:
                json_store.enrich_post_transcription(json_path, snapshot)
            except Exception:
                pass

        self._clear_snapshot(job)
        self.job_done.emit(job.job_id)

    def _clear_snapshot(self, job: QueuedJob) -> None:
        job.gui_snapshot = None
        if job.audio_path and job.kind == "transcribe":
            json_store.clear_gui_snapshot(Path(job.audio_path))
