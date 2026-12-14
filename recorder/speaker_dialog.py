"""SpeakerDialog — name each voice, and merge labels that are the same person.

The diarizer often splits one person into several labels (docs/speaker_cleanup.md).
Voice matching (speakers.py) compares the labels' voices: strong matches arrive
already merged, likelier ones as suggestions. Everyone gets a clip to play, so
a merge or a name can be checked by ear.

Writes nothing itself: after exec() == Accepted, read result_names (raw label
-> name) and result_merges (raw label -> the label it is the same person as).
"""

from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .transcript import merged_speaker

SMALL_SHARE = 0.02   # voices under 2% of the talk start folded away
SHOW_SMALL = 3       # unless there are this few


def _clock(seconds: float) -> str:
    m, s = divmod(int(max(seconds, 0)), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def speaker_stats(data: dict) -> dict:
    """Talk time, line count and first appearance of each raw label."""
    stats: dict = {}
    for seg in data.get("segments") or []:
        sp = seg.get("speaker", "")
        try:
            start, end = float(seg.get("start") or 0), float(seg.get("end") or 0)
        except (TypeError, ValueError):
            start = end = 0.0
        st = stats.setdefault(sp, {"talk": 0.0, "lines": 0, "first": start})
        st["talk"] += max(end - start, 0.0)
        st["lines"] += 1
        st["first"] = min(st["first"], start)
    return stats


class SpeakerDialog(QDialog):
    def __init__(
        self,
        data: dict,
        play: Optional[Callable[[float, float], None]] = None,
        find_voices: Optional[Callable[[], bool]] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Identify speakers")
        self.setMinimumWidth(640)
        self._data = data
        self._play = play
        self._find_voices = find_voices
        self._stats = speaker_stats(data)
        self._order = sorted(self._stats, key=lambda k: -self._stats[k]["talk"])
        self._total = sum(s["talk"] for s in self._stats.values()) or 1.0
        names = data.get("speaker_names") or {}
        self._merges = {k: v for k, v in (data.get("speaker_merges") or {}).items()
                        if k in self._stats and v in self._stats and k != v}
        self.result_names: dict[str, str] = dict(names)
        self.result_merges: dict[str, str] = dict(self._merges)

        self._names: dict[str, QLineEdit] = {}
        self._combos: dict[str, QComboBox] = {}
        self._labels: dict[str, QLabel] = {}
        self._hints: dict[str, QLabel] = {}
        self._small_rows: list[list[QWidget]] = []

        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        header = QLabel(
            "Name each voice. When two labels are the same person, set the smaller one's "
            "<b>Same as</b>; the transcript and the analysis then treat them as one. "
            "Play a clip to check."
        )
        header.setWordWrap(True)
        layout.addWidget(header)

        status_row = QHBoxLayout()
        self._status = QLabel()
        self._status.setProperty("role", "metadata")
        self._status.setWordWrap(True)
        status_row.addWidget(self._status, stretch=1)
        self._compare_btn = QPushButton("Compare voices")
        self._compare_btn.clicked.connect(self._on_compare)
        status_row.addWidget(self._compare_btn)
        layout.addLayout(status_row)

        rule = QFrame()
        rule.setFrameShape(QFrame.Shape.HLine)
        rule.setFixedHeight(1)
        rule.setProperty("role", "rule")
        layout.addWidget(rule)

        body = QWidget()
        self._grid = QGridLayout(body)
        self._grid.setHorizontalSpacing(10)
        self._grid.setVerticalSpacing(6)
        for col, title in enumerate(("Voice", "Spoke for", "", "Name", "Same as")):
            head = QLabel(title)
            head.setProperty("role", "metadata")
            self._grid.addWidget(head, 0, col)
        small = [k for k in self._order if self._stats[k]["talk"] / self._total < SMALL_SHARE]
        fold = len(small) > SHOW_SMALL
        row = 1
        for key in self._order:
            if fold and key == small[0]:
                self._more_btn = QPushButton(f"Show {len(small)} smaller voices")
                self._more_btn.setFlat(True)
                self._more_btn.clicked.connect(self._toggle_small)
                self._grid.addWidget(self._more_btn, row, 0, 1, 5, Qt.AlignmentFlag.AlignLeft)
                row += 1
            widgets = self._add_row(key, row, names.get(key, ""))
            if fold and key in small:
                self._small_rows.append(widgets)
                for w in widgets:
                    w.hide()
            row += 2
        self._grid.setColumnStretch(3, 1)
        self._grid.setRowStretch(row + 1, 1)  # rows pack at the top

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(body)
        scroll.setMinimumHeight(min(120 + 34 * len(self._order), 460))
        layout.addWidget(scroll, stretch=1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._refresh()

    # ------------------------------------------------------------------

    def _voices(self) -> dict:
        voices = self._data.get("speaker_voices") or {}
        return voices.get("speakers") or {}

    def _add_row(self, key: str, row: int, name: str) -> list[QWidget]:
        stats = self._stats[key]
        label = QLabel()
        label.setProperty("role", "measured")
        self._labels[key] = label
        talk = QLabel(f"{_clock(stats['talk'])} · {100 * stats['talk'] / self._total:.0f}%"
                      if stats["talk"] / self._total >= 0.01 else f"{_clock(stats['talk'])} · <1%")
        talk.setProperty("role", "metadata")
        play = QPushButton("Play")
        play.setFixedWidth(56)
        sample = self._voices().get(key, {}).get("sample")
        play.setEnabled(bool(self._play and sample))
        play.setToolTip("Play a typical line of this voice" if sample else "Compare voices first")
        if sample:
            play.clicked.connect(lambda _=False, s=sample: self._play(float(s[0]), float(s[1])))
        field = QLineEdit(name)
        self._names[key] = field
        combo = QComboBox()
        combo.setMinimumWidth(170)
        combo.currentIndexChanged.connect(lambda _=0, k=key: self._on_merge_changed(k))
        self._combos[key] = combo
        hint = QLabel()
        hint.setProperty("role", "metadata")
        hint.setTextFormat(Qt.TextFormat.RichText)
        hint.linkActivated.connect(lambda _href, k=key: self._accept_hint(k))
        hint.hide()
        self._hints[key] = hint
        for col, w in enumerate((label, talk, play, field, combo)):
            self._grid.addWidget(w, row, col)
        self._grid.addWidget(hint, row + 1, 3, 1, 2)
        return [label, talk, play, field, combo, hint]

    def _numbers(self) -> dict:
        """Speaker N for each raw label as the transcript will number it, merges applied."""
        canon = {k: merged_speaker(k, self._merges) for k in self._stats}
        firsts: dict = {}
        for k, c in canon.items():
            firsts[c] = min(firsts.get(c, float("inf")), self._stats[k]["first"])
        order = sorted(firsts, key=firsts.get)
        return {k: order.index(canon[k]) + 1 for k in self._stats}

    def _display(self, key: str, numbers: dict) -> str:
        target = merged_speaker(key, self._merges)
        name = self._names[target].text().strip() if target in self._names else ""
        return f"Speaker {numbers[key]}" + (f" ({name})" if name else "")

    def _refresh(self) -> None:
        """Labels, merge choices and hints, after any change."""
        numbers = self._numbers()
        voices = self._voices()
        suggested = (self._data.get("speaker_voices") or {}).get("suggested") or {}
        for key in self._order:
            merged = key in self._merges
            self._labels[key].setText("merged ↳" if merged else f"Speaker {numbers[key]}")
            field = self._names[key]
            field.setEnabled(not merged)
            field.setPlaceholderText(
                f"Same as {self._display(self._merges[key], numbers)}" if merged else "Name")

            combo = self._combos[key]
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("—", None)
            for other in self._order:
                # Only into a voice that is not itself merged elsewhere, never into a chain back here.
                if other == key or other in self._merges or merged_speaker(other, self._merges) == key:
                    continue
                combo.addItem(self._display(other, numbers), other)
            current = self._merges.get(key)
            combo.setCurrentIndex(max(combo.findData(current), 0) if current else 0)
            is_target = any(v == key for v in self._merges.values())
            combo.setEnabled(not is_target or merged)
            combo.setToolTip("Other labels are merged into this one. Undo those first."
                             if is_target and not merged else "")
            combo.blockSignals(False)

            hint = self._hints[key]
            target = suggested.get(key)
            info = voices.get(key) or {}
            if target and not merged and target in self._stats and combo.findData(target) >= 0:
                hint.setText(f"Sounds like {self._display(target, numbers)}: "
                             f"{int(round(100 * (info.get('similarity') or 0)))}% voice match. "
                             f"<a href='use' style='color:#C9740E'>Merge them</a>")  # accent
                hint.setVisible(self._row_visible(key))
            else:
                hint.hide()

        voices_meta = self._data.get("speaker_voices") or {}
        if voices_meta:
            merged = len(self._merges)
            suggestions = sum(1 for k, v in suggested.items() if k not in self._merges)
            self._status.setText(
                f"Voices compared. {merged} label{'s' if merged != 1 else ''} merged"
                + (f", {suggestions} more suggested below." if suggestions else ".")
            )
            self._compare_btn.hide()
        else:
            self._status.setText("Voices not compared yet. Comparing takes under a minute and "
                                 "suggests which labels are the same person.")
            self._compare_btn.setVisible(self._find_voices is not None)

    def _row_visible(self, key: str) -> bool:
        return not self._labels[key].isHidden()

    def _toggle_small(self) -> None:
        show = self._small_rows and self._small_rows[0][0].isHidden()
        for widgets in self._small_rows:
            for w in widgets[:-1]:
                w.setVisible(show)
        self._more_btn.setText("Hide smaller voices" if show else f"Show {len(self._small_rows)} smaller voices")
        self._refresh()

    def _on_merge_changed(self, key: str) -> None:
        target = self._combos[key].currentData()
        if target:
            self._merges[key] = target
        else:
            self._merges.pop(key, None)
        self._refresh()

    def _accept_hint(self, key: str) -> None:
        target = ((self._data.get("speaker_voices") or {}).get("suggested") or {}).get(key)
        if target:
            self._merges[key] = target
            self._refresh()

    def _on_compare(self) -> None:
        if self._find_voices and self._find_voices():
            self._status.setText("Comparing voices. This window updates when it finishes.")
            self._compare_btn.setEnabled(False)
        else:
            self._status.setText("Could not start: the transcription service is busy with this "
                                 "record or not running. Try again shortly.")

    def update_voices(self, data: dict) -> None:
        """New voice-matching results arrived while the dialog is open."""
        self._data = dict(self._data, speaker_voices=data.get("speaker_voices"))
        if not self._merges and not self.result_merges:
            self._merges = {k: v for k, v in (data.get("speaker_merges") or {}).items()
                            if k in self._stats and v in self._stats and k != v}
        for key in self._order:
            sample = self._voices().get(key, {}).get("sample")
            row = self._grid.getItemPosition(self._grid.indexOf(self._labels[key]))[0]
            play = self._grid.itemAtPosition(row, 2).widget()
            if sample and self._play:
                try:
                    play.clicked.disconnect()
                except (RuntimeError, TypeError):
                    pass
                play.clicked.connect(lambda _=False, s=sample: self._play(float(s[0]), float(s[1])))
                play.setEnabled(True)
                play.setToolTip("Play a typical line of this voice")
        self._compare_btn.setEnabled(True)
        self._refresh()

    def _on_accept(self) -> None:
        self.result_names = {key: field.text().strip() for key, field in self._names.items()}
        for key in self._merges:
            self.result_names[key] = ""  # the person's name lives on the label merged into
        self.result_merges = dict(self._merges)
        self.accept()
