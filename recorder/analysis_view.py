"""The Analysis view of a record: each speaker's arc, then the flagged moments.

Built from the analysis that emotion.py stores in the record (revision 3 and
later have "turns" and "arc"). Each moment links to play it, and to mark it
useful or not; those marks are what the flags get tuned against
(docs/emotion_analysis_roadmap.md, Phase 2).
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timezone
from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget

# Diverging pair on the dark ground (validated with the dataviz palette checks
# against #1F1C18: CVD separation 20.7, contrast >= 3:1). Gray midpoint = as usual.
WARM = QColor("#eb6263")     # more negative than their usual
COOL = QColor("#338ced")     # brighter than their usual
MID = QColor("#383838")      # as usual
GROUND = QColor("#1F1C18")
RULE = QColor("#2E2A25")
TEXT = QColor("#F9EDD9")
MUTED = QColor("#A39B90")
MIN_TALK = 15.0              # seconds of speech in a window before it is coloured
MAX_LANES = 8


def stamp(t: float) -> str:
    m, s = divmod(max(int(t or 0), 0), 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:d}:{s:02d}"


def tilt(neg: Optional[float], pos: Optional[float]) -> Optional[float]:
    """One number per window: + more negative than usual, - brighter than usual."""
    if neg is None and pos is None:
        return None
    return max(-2.0, min(2.0, ((neg or 0.0) - (pos or 0.0)) / 2))


def cell_color(value: Optional[float]) -> QColor:
    """Three steps per arm, lightness monotonic from the gray midpoint."""
    if value is None or abs(value) < 0.25:
        return MID
    pole = WARM if value > 0 else COOL
    mix = 0.4 if abs(value) < 0.75 else 0.7 if abs(value) < 1.25 else 1.0
    return QColor(
        round(MID.red() + (pole.red() - MID.red()) * mix),
        round(MID.green() + (pole.green() - MID.green()) * mix),
        round(MID.blue() + (pole.blue() - MID.blue()) * mix),
    )


# ---------------------------------------------------------------------------
# Arc
# ---------------------------------------------------------------------------

class ArcView(QWidget):
    """Speakers as rows, time as columns. Hover for the numbers, click to play from there."""

    seek_requested = Signal(float)

    _ROW, _GAP, _LABEL_W, _AXIS_H = 18, 2, 120, 18

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._arc: dict = {}
        self._names: dict = {}
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_arc(self, arc: Optional[dict], names: dict) -> None:
        self._arc = arc or {}
        self._names = names
        lanes = min(len(self._arc.get("speakers", [])), MAX_LANES)
        self.setFixedHeight(lanes * (self._ROW + self._GAP) + self._AXIS_H if lanes else 0)
        self.setVisible(bool(lanes))
        self.update()

    def _lanes(self) -> list:
        return self._arc.get("speakers", [])[:MAX_LANES]

    def _name(self, lane: dict) -> str:
        return (self._names.get(lane.get("speaker")) or lane.get("name") or "").strip() or "Speaker"

    def _geometry(self):
        lanes = self._lanes()
        columns = max((len(l["points"]) for l in lanes), default=0)
        width = max(self.width() - self._LABEL_W - 4, 1)
        return lanes, columns, (width / columns if columns else 0)

    def _cell_at(self, pos: QPointF):
        lanes, columns, col_w = self._geometry()
        x, y = pos.x() - self._LABEL_W, pos.y()
        row = int(y // (self._ROW + self._GAP))
        if x < 0 or not col_w or row >= len(lanes):
            return None
        col = int(x // col_w)
        if col >= len(lanes[row]["points"]):
            return None
        return lanes[row], lanes[row]["points"][col]

    def paintEvent(self, _event) -> None:  # noqa: N802
        lanes, columns, col_w = self._geometry()
        if not lanes:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        label_font = QFont(self.font())
        p.setFont(label_font)
        for r, lane in enumerate(lanes):
            top = r * (self._ROW + self._GAP)
            p.setPen(MUTED)
            p.drawText(QRectF(0, top, self._LABEL_W - 8, self._ROW),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       p.fontMetrics().elidedText(self._name(lane), Qt.TextElideMode.ElideRight,
                                                  self._LABEL_W - 8))
            for c, (start, talk, neg, pos, flagged) in enumerate(lane["points"]):
                # 2 px ground gap between neighbouring cells.
                rect = QRectF(self._LABEL_W + c * col_w + 1, top, max(col_w - 2, 1), self._ROW)
                if talk < MIN_TALK:
                    p.setPen(QPen(RULE, 1))
                    p.drawLine(QPointF(rect.left(), rect.center().y()),
                               QPointF(rect.right(), rect.center().y()))
                    continue
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(cell_color(tilt(neg, pos)))
                p.drawRoundedRect(rect, 2, 2)
                if flagged and col_w >= 6:
                    p.setBrush(TEXT)
                    p.drawEllipse(QPointF(rect.right() - 3.5, rect.top() + 3.5), 1.6, 1.6)
        # Time axis: start, middle, end.
        axis_top = len(lanes) * (self._ROW + self._GAP)
        duration = self._arc.get("duration") or columns * self._arc.get("window", 300)
        mono = QFont("Consolas")
        mono.setPointSizeF(max(label_font.pointSizeF() - 1, 7))
        p.setFont(mono)
        p.setPen(MUTED)
        span_w = self.width() - self._LABEL_W - 4
        for frac, align in ((0, Qt.AlignmentFlag.AlignLeft), (0.5, Qt.AlignmentFlag.AlignHCenter),
                            (1, Qt.AlignmentFlag.AlignRight)):
            x = self._LABEL_W + frac * span_w
            box = QRectF(x - (0 if frac == 0 else 60 if frac == 0.5 else 120), axis_top, 120, self._AXIS_H)
            p.drawText(box, align | Qt.AlignmentFlag.AlignVCenter, stamp(duration * frac))
        p.end()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        hit = self._cell_at(event.position())
        if not hit:
            QToolTip.hideText()
            return
        lane, (start, talk, neg, pos, flagged) = hit
        window = self._arc.get("window", 300)
        lines = [f"{self._name(lane)}, {stamp(start)} to {stamp(start + window)}",
                 f"Spoke for {stamp(talk)}"]
        if talk < MIN_TALK:
            lines.append("Too little speech to judge")
        else:
            value = tilt(neg, pos)
            if value is None:
                lines.append("No voice scores")
            elif abs(value) < 0.25:
                lines.append("Voice about as usual for them")
            else:
                word = "more negative" if value > 0 else "brighter"
                lines.append(f"Voice {word} than their usual "
                             f"(negative {neg or 0:+.1f}, bright {pos or 0:+.1f} vs usual)")
        if flagged:
            lines.append(f"{flagged} flagged moment{'s' if flagged != 1 else ''}")
        lines.append("Click to play from here")
        QToolTip.showText(event.globalPosition().toPoint(), "\n".join(lines), self)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        hit = self._cell_at(event.position())
        if hit and event.button() == Qt.MouseButton.LeftButton:
            self.seek_requested.emit(float(hit[1][0]))

    def leaveEvent(self, _event) -> None:  # noqa: N802
        QToolTip.hideText()


def arc_legend(arc: Optional[dict]) -> str:
    minutes = max(1, int((arc or {}).get("window", 300)) // 60)
    return (f"Each row is a speaker; each cell {minutes} minute{'s' if minutes != 1 else ''}. "
            "Red: voice more negative than their usual. Blue: brighter than their usual. "
            "Gray: as usual. A line: too little speech. A dot: flagged moments. "
            "Hover for numbers; click to play from there.")


# ---------------------------------------------------------------------------
# Moments and feedback
# ---------------------------------------------------------------------------

def md(text) -> str:
    """Keep quoted speech and names from being read as markdown."""
    return re.sub(r"([\\`*_\[\]<>~#|])", r"\\\1", " ".join(str(text).split()))


def moment_key(turn: dict) -> str:
    """Stable for the same transcript, so marks survive re-running the analysis."""
    return f"{float(turn.get('start', 0.0)):.2f}"


def _hour(turn: dict) -> int:
    return int(max(float(turn.get("start", 0.0)), 0.0) // 3600)


def shown_moments(turns: list, show_all: bool) -> list:
    """Indexes of the flagged turns to list: the strongest per hour, or all, in time order."""
    flagged = [i for i, t in enumerate(turns) if t.get("flags")]
    if show_all:
        return sorted(flagged, key=lambda i: turns[i]["start"])
    hours = len({_hour(t) for t in turns}) or 1
    per_hour = 25 if hours == 1 else max(3, 60 // hours)
    picks, taken = [], Counter()
    for i in sorted(flagged, key=lambda i: -turns[i].get("priority", 0)):
        if taken[_hour(turns[i])] < per_hour:
            taken[_hour(turns[i])] += 1
            picks.append(i)
    return sorted(picks, key=lambda i: turns[i]["start"])


def speaker_name(speaker, analysis: dict, names: dict) -> str:
    return ((names or {}).get(speaker) or "").strip() or \
        (analysis.get("speakers") or {}).get(str(speaker)) or str(speaker or "Speaker")


def heard(turn: dict) -> str:
    vote = turn.get("heard_vote")
    if not vote:
        return turn.get("heard", "")
    cue = f": {vote['cue']}" if vote.get("cue") else ""
    note = f" {turn['heard']}" if turn.get("heard") else ""
    return f"{vote['feeling']} ({vote['confidence']} confidence){cue}.{note}"


def feedback_line(feedback: dict) -> str:
    marks = [v.get("useful") for v in (feedback or {}).values()]
    if not marks:
        return ("Mark moments **Useful** or **Not useful** as you listen. "
                "The marks are what the flags get tuned against.")
    useful = sum(1 for m in marks if m)
    return f"Your marks on this record: {useful} useful, {len(marks) - useful} not useful."


def build_markdown(analysis: dict, names: dict, feedback: dict, show_all: bool,
                   merges_now: Optional[dict] = None) -> str:
    """The Analysis view's text, with play and feedback links (play:, fb:, more:)."""
    turns = analysis.get("turns") or []
    out = []
    if merges_now is not None and (analysis.get("speaker_merges") or {}) != (merges_now or {}):
        out += ["*Speakers were merged or separated since this analysis ran. "
                "Analyze again to see each person as one.*", ""]
    summary = (analysis.get("summary") or "").strip()
    if summary:
        out += [summary.replace("![", "["), ""]
    else:
        out += ["## Overview", "", "No written summary for this run.", ""]
        stats: dict = {}
        for t in turns:
            s = stats.setdefault(t["speaker"], [0, 0, Counter()])
            s[0] += 1
            s[1] += bool(t.get("flags"))
            label = (t.get("analysis", {}).get("emotion2vec") or {}).get("emotion")
            if label not in (None, "unk", "other"):
                s[2][label] += 1
        for speaker, (n, flagged, labels) in stats.items():
            top = ", ".join(f"{k} {v}" for k, v in labels.most_common(3)) or "no label"
            out.append(f"- **{md(speaker_name(speaker, analysis, names))}:** {n} turns, "
                       f"{flagged} flagged, voice model's commonest labels {md(top)}")
        out.append("")

    picks = shown_moments(turns, show_all)
    total = sum(1 for t in turns if t.get("flags"))
    out += ["## Moments worth re-listening to", "", feedback_line(feedback), ""]
    if not picks:
        out.append("Nothing stood out.")
    for i in picks:
        t = turns[i]
        key = moment_key(t)
        quote = t["text"] if len(t["text"]) <= 220 else t["text"][:220] + "…"
        out.append(f"- [▶ {stamp(t['start'])}](play:{max(float(t['start']), 0.0):.2f}) "
                   f"**{md(speaker_name(t['speaker'], analysis, names))}:** \"{md(quote)}\"")
        out.append(f"    - {md('; '.join(t['flags']))}")
        if heard(t):
            out.append(f"    - Heard: {md(heard(t))}")
        mark = (feedback or {}).get(key)
        if mark is None:
            out.append(f"    - [Useful](fb:{key}:1) · [Not useful](fb:{key}:0)")
        else:
            word = "useful" if mark.get("useful") else "not useful"
            out.append(f"    - Marked {word} · [undo](fb:{key}:x)")
    if total > len(picks):
        out += ["", f"{total - len(picks)} more flagged moments. [Show all {total}](more:all)"]
    elif show_all and total:
        out += ["", "[Show only the strongest](more:top)"]

    notes = (analysis.get("notes") or []) + (analysis.get("warnings") or [])
    if notes:
        out += ["", "## Run notes", ""] + [f"- {md(n)}" for n in notes]
    return "\n".join(out)


def mark(feedback: dict, turns: list, key: str, value: str, revision) -> dict:
    """Return feedback with one moment marked (value "1" or "0") or unmarked ("x")."""
    feedback = dict(feedback or {})
    if value == "x":
        feedback.pop(key, None)
        return feedback
    turn = next((t for t in turns if moment_key(t) == key), {})
    feedback[key] = {
        "useful": value == "1",
        "flags": list(turn.get("flags", [])),
        "priority": turn.get("priority"),
        "revision": revision,
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return feedback
