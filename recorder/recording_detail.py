"""RecordingDetail — right pane of the Records Viewer.

Shows metadata, playback controls, transcript, and notes for the selected record.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, TYPE_CHECKING

from PySide6.QtCore import QObject, QThread, QTimer, Signal, Slot, Qt
from PySide6.QtGui import QColor, QTextCharFormat, QTextCursor, QTextDocument
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QTextBrowser,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from . import json_store, user_data
from .player_bar import PlayerBar
from .speaker_dialog import SpeakerDialog
from .analysis_view import ArcView, arc_legend, build_markdown, mark
from .transcript import build_transcript

if TYPE_CHECKING:
    from .transcription_queue import TranscriptionQueue


# ---------------------------------------------------------------------------
# Off-thread record loader
# ---------------------------------------------------------------------------

class _LoadWorker(QObject):
    finished = Signal(dict, str)   # (data, transcript_text)

    def __init__(self, json_path: Path) -> None:
        super().__init__()
        self._path = json_path

    @Slot()
    def run(self) -> None:
        data = json_store.load(self._path)
        transcript = _build_transcript(data, mode="timestamps")
        self.finished.emit(data, transcript)


# Transcript rendering lives in recorder.transcript so the MCP server renders
# identically without pulling in Qt.
_build_transcript = build_transcript


# ---------------------------------------------------------------------------
# Section label helper
# ---------------------------------------------------------------------------

def _section_label(text: str) -> QLabel:
    lbl = QLabel(text.upper())
    lbl.setProperty("role", "section")
    return lbl


def _rule() -> QFrame:
    f = QFrame()
    f.setFrameShape(QFrame.Shape.HLine)
    f.setFixedHeight(1)
    f.setProperty("role", "rule")
    return f


# ---------------------------------------------------------------------------
# RecordingDetail
# ---------------------------------------------------------------------------

class RecordingDetail(QWidget):
    record_deleted = Signal(str)   # record_id

    def __init__(self, queue: "TranscriptionQueue", parent=None) -> None:
        super().__init__(parent)
        self._queue = queue
        self._record_id: str = ""
        self._data: dict = {}
        self._json_path: Optional[Path] = None
        self._audio_path: Optional[Path] = None
        self._transcript_mode: str = "timestamps"
        self._notes_dirty: bool = False
        self._show_analysis: bool = False
        self._show_all_moments: bool = False
        self._speaker_dialog: Optional[SpeakerDialog] = None
        self._preserve_session: bool = False

        self._load_thread: Optional[QThread] = None
        self._load_worker: Optional[_LoadWorker] = None

        self._notes_timer = QTimer()
        self._notes_timer.setSingleShot(True)
        self._notes_timer.setInterval(1000)
        self._notes_timer.timeout.connect(self._save_notes)

        self._build_ui()
        self._show_empty()
        self._queue.queue_updated.connect(self._refresh_job_state)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(0)

        # ── Empty / error state placeholder ──────────────────────────
        self._empty_widget = QWidget()
        empty_v = QVBoxLayout(self._empty_widget)
        empty_v.addStretch()
        empty_v.addWidget(_section_label("Records"))
        empty_v.addWidget(_rule())
        self._empty_lbl = QLabel("Select a record from the list.")
        self._empty_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_lbl.setProperty("role", "empty-state")
        empty_v.addWidget(self._empty_lbl)
        empty_v.addStretch()
        layout.addWidget(self._empty_widget)

        # ── Detail content ────────────────────────────────────────────
        self._content = QWidget()
        self._content.hide()
        content_v = QVBoxLayout(self._content)
        content_v.setContentsMargins(0, 0, 0, 0)
        content_v.setSpacing(12)

        # Name — inline editable; saves on Enter or blur
        self._name_edit = QLineEdit()
        self._name_edit.setProperty("role", "record-title-edit")
        self._name_edit.setPlaceholderText("Untitled")
        self._name_edit.editingFinished.connect(self._on_name_edited)
        content_v.addWidget(self._name_edit)

        # Meta: date + duration
        self._meta_lbl = QLabel()
        self._meta_lbl.setProperty("role", "record-meta")
        content_v.addWidget(self._meta_lbl)

        content_v.addWidget(_rule())

        # Toolbar
        toolbar = QHBoxLayout()
        toolbar.setSpacing(4)
        self._btn_speakers = QPushButton("Identify speakers")
        self._btn_speakers.clicked.connect(self._on_identify_speakers)
        toolbar.addWidget(self._btn_speakers)
        self._btn_retranscribe = QPushButton("Retranscribe")
        self._btn_retranscribe.clicked.connect(self._on_retranscribe)
        toolbar.addWidget(self._btn_retranscribe)
        self._btn_analyze = QPushButton("Analyze emotion")
        self._btn_analyze.clicked.connect(self._on_analyze)
        toolbar.addWidget(self._btn_analyze)
        self._btn_reveal = QPushButton("Reveal")
        self._btn_reveal.clicked.connect(self._on_reveal)
        toolbar.addWidget(self._btn_reveal)
        self._btn_delete = QPushButton("Delete")
        self._btn_delete.setProperty("role", "destructive")
        self._btn_delete.clicked.connect(self._on_delete)
        toolbar.addWidget(self._btn_delete)
        toolbar.addStretch()
        self._btn_hold = QPushButton("Retention hold")
        self._btn_hold.setProperty("role", "hold-btn")
        self._btn_hold.setCheckable(True)
        self._btn_hold.toggled.connect(self._on_hold_toggled)
        toolbar.addWidget(self._btn_hold)
        content_v.addLayout(toolbar)

        # Player bar
        self._player_bar = PlayerBar()
        content_v.addWidget(self._player_bar)

        content_v.addWidget(_rule())

        # Transcript section
        transcript_header = QHBoxLayout()
        self._view_label = _section_label("Transcript")
        transcript_header.addWidget(self._view_label)
        transcript_header.addStretch()
        self._job_label = QLabel()
        self._job_label.setProperty("role", "metadata")
        self._job_label.hide()
        transcript_header.addWidget(self._job_label)
        self._btn_view = QPushButton("Analysis")
        self._btn_view.setProperty("role", "mode-toggle")
        self._btn_view.clicked.connect(self._toggle_view)
        self._btn_view.hide()
        transcript_header.addWidget(self._btn_view)
        self._btn_mode = QPushButton("Timestamps")
        self._btn_mode.setProperty("role", "mode-toggle")
        self._btn_mode.clicked.connect(self._toggle_transcript_mode)
        transcript_header.addWidget(self._btn_mode)
        content_v.addLayout(transcript_header)
        content_v.addWidget(_rule())

        self._transcript = QPlainTextEdit()
        self._transcript.setReadOnly(True)
        self._transcript.setProperty("role", "transcript")
        content_v.addWidget(self._transcript, stretch=1)

        # Analysis view: each speaker's arc, then the moments with play and
        # feedback links (recorder/analysis_view.py).
        self._analysis_box = QWidget()
        analysis_v = QVBoxLayout(self._analysis_box)
        analysis_v.setContentsMargins(0, 8, 0, 0)
        analysis_v.setSpacing(4)
        self._arc_view = ArcView()
        self._arc_view.seek_requested.connect(self._play_from)
        analysis_v.addWidget(self._arc_view)
        self._arc_legend = QLabel()
        self._arc_legend.setProperty("role", "metadata")
        self._arc_legend.setWordWrap(True)
        analysis_v.addWidget(self._arc_legend)
        self._report_view = QTextBrowser()
        self._report_view.setOpenLinks(False)
        self._report_view.anchorClicked.connect(self._on_report_link)
        self._report_view.setProperty("role", "transcript")
        analysis_v.addWidget(self._report_view, stretch=1)
        self._analysis_box.hide()
        content_v.addWidget(self._analysis_box, stretch=1)

        # Notes section
        content_v.addWidget(_section_label("Notes"))
        content_v.addWidget(_rule())
        self._notes = QPlainTextEdit()
        self._notes.setProperty("role", "notes")
        self._notes.setFixedHeight(80)
        self._notes.textChanged.connect(self._on_notes_changed)
        content_v.addWidget(self._notes)

        layout.addWidget(self._content)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def loaded_record_id(self) -> str:
        return self._record_id

    @property
    def player_bar(self) -> PlayerBar:
        return self._player_bar

    @Slot(str, str)
    def load_record(self, record_id: str, json_filename: str = "") -> None:
        if not record_id and not json_filename:
            self._player_bar.release()
            self._record_id = ""
            self._data = {}
            self._json_path = None
            self._audio_path = None
            self._show_empty()
            return

        # Prefer direct path from filename (fast); fall back to full-dir scan
        if json_filename:
            candidate = user_data.records_dir() / json_filename
            json_path = candidate if candidate.exists() else self._find_json(record_id)
        else:
            json_path = self._find_json(record_id)

        if json_path is None:
            self._show_error(f"Record not found on disk.")
            return

        # Derive record_id from file when not provided (e.g. pre-migration records)
        if not record_id:
            import json as _json
            try:
                record_id = _json.loads(json_path.read_text(encoding="utf-8")).get("record_id", "") or json_path.stem
            except Exception:
                record_id = json_path.stem

        self._save_notes_immediate()
        self._player_bar.release()
        self._show_analysis = False
        self._show_all_moments = False
        self._record_id = record_id
        self._json_path = json_path
        self._audio_path = json_store.audio_path_for(json_path)

        self._show_content()
        self._start_load(json_path)

    def refresh_after_transcription(self, record_id: str) -> None:
        """Re-read this record to show a newly-arrived transcript without
        disturbing the user's session: keeps audio playback and the live
        notes/name edits intact, and persists those edits so they win over
        whatever the post-transcription restore wrote to disk.
        """
        if not record_id or record_id != self._record_id or self._json_path is None:
            return
        # Live notes are the source of truth — persist them (and refresh the
        # crash-fallback snapshot) before re-reading the transcript.
        self._save_notes_immediate()
        self._start_load(self._json_path, preserve_session=True)

    # ------------------------------------------------------------------
    # Internal: load
    # ------------------------------------------------------------------

    def _find_json(self, record_id: str) -> Optional[Path]:
        for p in user_data.records_dir().glob("*.json"):
            try:
                import json as _json
                data = _json.loads(p.read_text(encoding="utf-8"))
                if data.get("record_id") == record_id:
                    return p
            except Exception:
                pass
        return None

    def _start_load(self, json_path: Path, preserve_session: bool = False) -> None:
        # preserve_session: keep audio playback and the live notes/name edits
        # (used when refreshing in place after transcription).
        self._preserve_session = preserve_session
        # Abort any in-flight load
        if self._load_thread and self._load_thread.isRunning():
            self._load_thread.quit()
            self._load_thread.wait()

        self._load_thread = QThread(self)
        self._load_worker = _LoadWorker(json_path)
        self._load_worker.moveToThread(self._load_thread)
        self._load_thread.started.connect(self._load_worker.run)
        self._load_worker.finished.connect(self._on_load_finished)
        self._load_worker.finished.connect(self._load_thread.quit)
        self._load_thread.start()

    @Slot(dict, str)
    def _on_load_finished(self, data: dict, transcript: str) -> None:
        if self._speaker_dialog is not None and data.get("speaker_voices"):
            self._speaker_dialog.update_voices(data)
        preserve = self._preserve_session
        self._data = data

        # Name — don't clobber an in-progress rename
        if not self._name_edit.hasFocus():
            self._name_edit.setText(data.get("display_name") or "")

        # Meta
        from datetime import datetime
        created_str = data.get("created_at", "")
        dur = data.get("duration_seconds")
        dur_str = ""
        if dur is not None:
            total = int(dur); m, s = divmod(total, 60); h, m = divmod(m, 60)
            dur_str = f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
        try:
            dt = datetime.fromisoformat(created_str).astimezone()
            date_str = dt.strftime("%B %d, %Y  %H:%M")
        except (ValueError, TypeError):
            date_str = ""
        meta = "  |  ".join(x for x in [date_str, dur_str] if x)
        self._meta_lbl.setText(meta)

        # Player — keep current playback untouched when refreshing in place
        # (the audio file is unchanged by transcription)
        if not preserve and self._audio_path and self._audio_path.exists():
            self._player_bar.load(self._audio_path, data.get("duration_seconds"))

        self._refresh_job_state()

        # Transcript (or the analysis, if that is the view in use)
        self._transcript_mode = "timestamps"
        self._btn_mode.setText("Reading")
        self._render_view(transcript)

        # Notes — preserve the live editor (and cursor) on an in-place refresh;
        # the user's notes were already persisted before the reload
        if not preserve:
            self._notes.blockSignals(True)
            self._notes.setPlainText(data.get("notes") or "")
            self._notes.blockSignals(False)

        # Retention hold button
        self._btn_hold.blockSignals(True)
        self._btn_hold.setChecked(bool(data.get("retain")))
        self._btn_hold.setText("Hold applied" if data.get("retain") else "Retention hold")
        self._btn_hold.setProperty("active", str(bool(data.get("retain"))).lower())
        self._btn_hold.blockSignals(False)

    # ------------------------------------------------------------------
    # Toolbar actions
    # ------------------------------------------------------------------

    def _persist(self, **fields) -> None:
        """Write GUI-owned fields to the record, and mirror them into the
        crash-fallback snapshot if a transcription is in flight — so edits made
        while transcribing aren't reverted when the record is restored."""
        if not self._json_path:
            return
        json_store.update_fields(self._json_path, **fields)
        if self._audio_path:
            json_store.update_gui_snapshot(self._audio_path, **fields)

    @Slot()
    def _on_name_edited(self) -> None:
        if not self._json_path:
            return
        name = self._name_edit.text().strip()
        self._data["display_name"] = name
        self._persist(display_name=name)

    def _on_identify_speakers(self) -> None:
        if not self._json_path:
            return
        if not self._data.get("segments"):
            QMessageBox.information(self, "No speakers", "This record has no speaker labels yet. Transcribe it first.")
            return

        audio = self._audio_path
        dlg = SpeakerDialog(
            self._data,
            play=self._player_bar.play_span if self._player_bar.is_loaded() else None,
            find_voices=(lambda: self._queue.enqueue_voices(audio) is not None) if audio else None,
            parent=self,
        )
        self._speaker_dialog = dlg
        try:
            accepted = dlg.exec() == SpeakerDialog.DialogCode.Accepted
        finally:
            self._speaker_dialog = None
        if not accepted:
            return
        self._data["speaker_names"] = dlg.result_names
        self._persist(speaker_names=dlg.result_names)
        if dlg.result_merges != (self._data.get("speaker_merges") or {}) or "speaker_merges" not in self._data:
            self._data["speaker_merges"] = dlg.result_merges
            # Straight to the record, not the retranscription snapshot: a new
            # transcript has new labels, and old merges would be wrong for it.
            json_store.update_fields(self._json_path, speaker_merges=dlg.result_merges)
        # Refresh transcript with new names
        self._render_view()

    def _on_retranscribe(self) -> None:
        if not self._json_path or not self._audio_path:
            return

        reply = QMessageBox.question(
            self,
            "Retranscribe",
            "Retranscribing may reassign speaker labels. Identities will need to be "
            "confirmed after the new transcript is ready.\n\n"
            f"Audio: {self._audio_path.name}\n\nContinue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        # Save notes and speaker_names before enqueue
        self._save_notes_immediate()
        json_store.update_fields(
            self._json_path,
            notes=self._notes.toPlainText(),
            speaker_names=self._data.get("speaker_names") or {},
        )
        # enqueue() below captures a fresh snapshot from the just-updated stub

        # Reload settings at enqueue time (not at window-open time)
        from .settings import Settings
        settings = Settings.load()
        self._queue.enqueue(self._audio_path, settings)

    # ------------------------------------------------------------------
    # Emotion analysis
    # ------------------------------------------------------------------

    def _report(self) -> str:
        return ((self._data.get("analysis") or {}).get("report") or "").strip()

    def _analysis_markdown(self) -> str:
        analysis = self._data.get("analysis") or {}
        if not analysis.get("turns"):  # stored by an earlier version: its own report
            return self._report()
        return build_markdown(analysis, self._data.get("speaker_names") or {},
                              self._data.get("analysis_feedback") or {}, self._show_all_moments,
                              self._data.get("speaker_merges") or {})

    def _render_view(self, transcript: Optional[str] = None) -> None:
        report = self._report()
        if not report:
            self._show_analysis = False
        self._btn_view.setVisible(bool(report))
        self._btn_view.setText("Transcript" if self._show_analysis else "Analysis")
        self._view_label.setText("ANALYSIS" if self._show_analysis else "TRANSCRIPT")
        self._btn_mode.setVisible(not self._show_analysis)
        self._transcript.setVisible(not self._show_analysis)
        self._analysis_box.setVisible(self._show_analysis)
        if self._show_analysis:
            analysis = self._data.get("analysis") or {}
            self._arc_view.set_arc(analysis.get("arc"), self._data.get("speaker_names") or {})
            self._arc_legend.setText(arc_legend(analysis.get("arc")))
            self._arc_legend.setVisible(bool((analysis.get("arc") or {}).get("speakers")))
            scroll = self._report_view.verticalScrollBar().value()
            # The report holds model-written text: no raw HTML, and no images,
            # which would make Qt open whatever path the text names.
            self._report_view.document().setMarkdown(
                self._analysis_markdown().replace("![", "["),
                QTextDocument.MarkdownFeature.MarkdownNoHTML
                | QTextDocument.MarkdownFeature.MarkdownDialectGitHub,
            )
            # Qt sets headings flush against the text above them, and colours
            # links from its own default palette rather than the widget's.
            block = self._report_view.document().begin().next()
            while block.isValid():
                fmt = block.blockFormat()
                if fmt.headingLevel():
                    fmt.setTopMargin(16)
                    fmt.setBottomMargin(6)
                    QTextCursor(block).setBlockFormat(fmt)
                it = block.begin()
                while not it.atEnd():
                    frag = it.fragment()
                    if frag.isValid() and frag.charFormat().isAnchor():
                        cursor = QTextCursor(self._report_view.document())
                        cursor.setPosition(frag.position())
                        cursor.setPosition(frag.position() + frag.length(), QTextCursor.MoveMode.KeepAnchor)
                        link = QTextCharFormat()
                        link.setForeground(QColor("#C9740E"))  # accent
                        link.setFontUnderline(False)
                        cursor.mergeCharFormat(link)
                    it += 1
                block = block.next()
            self._report_view.verticalScrollBar().setValue(scroll)
        else:
            if transcript is None:
                transcript = _build_transcript(self._data, mode=self._transcript_mode)
            self._transcript.setPlainText(transcript)

    def _refresh_job_state(self) -> None:
        """Show on the Analyze button what is happening to this record."""
        job = self._queue.active_job_for(self._audio_path) if self._audio_path else None
        if job is None:
            self._btn_analyze.setText("Analyze emotion")
            self._btn_analyze.setToolTip("")
            self._btn_analyze.setEnabled(True)
            self._job_label.hide()
            return
        if job.kind == "voices":
            text = "Matching voices…" if job.status == "running" else "Voice matching queued"
        elif job.kind != "analyze":
            text = "Transcribing…" if job.status == "running" else "Waiting to transcribe"
        elif job.status == "queued":
            text = "Analysis queued"
        else:
            text = "Analyzing…"
        self._btn_analyze.setText(text)
        self._btn_analyze.setToolTip(job.progress or text)
        self._btn_analyze.setEnabled(False)
        self._job_label.setText(job.progress)
        self._job_label.setVisible(bool(job.progress))

    def _play_from(self, seconds: float) -> None:
        # A second of lead-in, so the moment is heard in context.
        self._player_bar.play_from(max(seconds - 1.0, 0.0))

    def _on_report_link(self, url) -> None:
        scheme, rest = url.scheme(), url.path()
        if scheme == "play":
            try:
                self._play_from(float(rest))
            except ValueError:
                pass
        elif scheme == "more":
            self._show_all_moments = rest == "all"
            self._render_view()
        elif scheme == "fb" and ":" in rest:
            key, value = rest.rsplit(":", 1)
            analysis = self._data.get("analysis") or {}
            feedback = mark(self._data.get("analysis_feedback") or {}, analysis.get("turns") or [],
                            key, value, analysis.get("revision"))
            self._data["analysis_feedback"] = feedback
            self._persist(analysis_feedback=feedback)
            self._render_view()

    def _toggle_view(self) -> None:
        self._show_analysis = not self._show_analysis
        self._render_view()

    def _on_analyze(self) -> None:
        if not self._json_path or not self._audio_path:
            return
        if not (self._data.get("segments") or []):
            QMessageBox.information(self, "Not transcribed", "Transcribe this record first.")
            return

        from .settings import Settings
        from .setup_wizard import AnalysisInstall, analysis_ready, backend_ready
        if not backend_ready():
            QMessageBox.information(
                self, "Service not installed",
                "Install the on-device transcription service first (Settings, Service).")
            return
        if not analysis_ready():
            reply = QMessageBox.question(
                self, "Analysis components",
                "Emotion analysis needs extra components. Model weights (several GB) "
                "download on first use.\n\nInstall now?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if reply != QMessageBox.StandardButton.Yes:
                return
            if AnalysisInstall(self).exec() != AnalysisInstall.DialogCode.Accepted:
                return

        self._save_notes_immediate()
        if self._queue.enqueue_analysis(self._audio_path, Settings.load()) is None:
            QMessageBox.information(
                self, "Not queued",
                "The service is not ready, or this record already has a job in progress. "
                "If you just updated Field Recorder, restart it.")
        self._refresh_job_state()

    def _on_reveal(self) -> None:
        if not self._audio_path:
            return
        _reveal_path(self._audio_path)

    def _on_delete(self) -> None:
        if not self._json_path:
            return
        txt_path = self._json_path.with_suffix(".txt")
        # The audio may be absent (missing or already removed); the record is
        # still deletable — we just have fewer files to remove.
        candidates = [p for p in (self._audio_path, self._json_path, txt_path) if p]
        files = "\n".join(str(p.name) for p in candidates if p.exists())
        reply = QMessageBox.question(
            self,
            "Delete record",
            f"Permanently delete these files?\n\n{files}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        rid = self._record_id
        self._player_bar.release()

        # Delete the audio first — if this fails, abort (record remains coherent)
        try:
            if self._audio_path and self._audio_path.exists():
                self._audio_path.unlink()
        except OSError as e:
            QMessageBox.critical(
                self,
                "Delete failed",
                f"Could not delete {self._audio_path.name}.\n{e}\n\nNo files were removed.",
            )
            return

        try:
            self._json_path.unlink(missing_ok=True)
            txt_path.unlink(missing_ok=True)
        except OSError:
            pass

        self._record_id = ""
        self._data = {}
        self._json_path = None
        self._audio_path = None
        self._show_empty()
        self.record_deleted.emit(rid)

    @Slot(bool)
    def _on_hold_toggled(self, checked: bool) -> None:
        if not self._json_path:
            return
        self._data["retain"] = checked
        self._persist(retain=checked)
        self._btn_hold.setText("Hold applied" if checked else "Retention hold")
        self._btn_hold.setProperty("active", str(checked).lower())
        # Re-polish so QSS picks up the property change
        self._btn_hold.style().unpolish(self._btn_hold)
        self._btn_hold.style().polish(self._btn_hold)

    def _toggle_transcript_mode(self) -> None:
        if self._transcript_mode == "timestamps":
            self._transcript_mode = "reading"
            self._btn_mode.setText("Timestamps")
        else:
            self._transcript_mode = "timestamps"
            self._btn_mode.setText("Reading")
        if self._data:
            self._render_view()

    # ------------------------------------------------------------------
    # Notes auto-save
    # ------------------------------------------------------------------

    @Slot()
    def _on_notes_changed(self) -> None:
        self._notes_timer.start()

    @Slot()
    def _save_notes(self) -> None:
        if self._json_path and self._record_id:
            text = self._notes.toPlainText()
            self._persist(notes=text)
            if self._data:
                self._data["notes"] = text

    def _save_notes_immediate(self) -> None:
        self._notes_timer.stop()
        self._save_notes()

    # ------------------------------------------------------------------
    # UI state helpers
    # ------------------------------------------------------------------

    def _show_empty(self) -> None:
        self._empty_lbl.setText("Select a record from the list.")
        self._empty_widget.show()
        self._content.hide()

    def _show_error(self, msg: str) -> None:
        self._empty_lbl.setText(msg)
        self._empty_widget.show()
        self._content.hide()

    def _show_content(self) -> None:
        self._empty_widget.hide()
        self._content.show()


# ---------------------------------------------------------------------------
# OS helper (mirrors tray._reveal_path)
# ---------------------------------------------------------------------------

def _reveal_path(path: Path) -> None:
    import subprocess
    if sys.platform == "win32":
        # Passing this as an arg list makes subprocess quote the whole
        # "/select,<path>" token together (list2cmdline quotes any token
        # containing spaces) — but explorer's /select parser only handles
        # spaces correctly when just the path portion is quoted, not the
        # "/select," prefix too. Pass the exact command line as a string so
        # only the path gets quoted, matching the form explorer expects.
        subprocess.Popen(f'explorer /select,"{path}"')
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path.parent)])
