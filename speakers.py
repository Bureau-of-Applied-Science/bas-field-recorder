"""Find diarization labels that are the same person's voice.

The diarizer often splits one person into several labels: across the user's
records, 246 of 392 labels held under 2% of the talk each, and most recurred
through the whole call. Comparing each label's voice with the others, using
the same speaker-embedding model the diarizer uses, separates the two cases:
on two calls, distinct people scored at most 0.49 cosine similarity with each
other, while most small labels matched one main voice at 0.6 to 0.85.

match_voices() runs as a service job (transcription_server.py, /voices). It
only reads the record; the GUI stores the result in the record and applies or
suggests the merges (recorder/json_store.merge_voices).

Nothing here keeps voice embeddings: the result holds similarities, not
voiceprints.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import emotion

REVISION = 1
EMBED_MODEL = "pyannote/wespeaker-voxceleb-resnet34-LM"

# Cut-offs for cosine similarity between two labels' average voices, measured
# on the user's calls (docs/speaker_cleanup.md). One person against themselves
# scored 0.76 to 0.93; different people mostly near 0.3, but up to 0.78, and on
# one call, where everyone shared one compressed line, 0.57 typically. So a
# match must also stand clear of the runner-up.
SAME_VOICE = 0.6     # at or above, with MARGIN: suggest the smaller label is the larger
MARGIN = 0.15
AUTO_MERGE = 0.8     # at or above, with AUTO_MARGIN: merged unless the user says otherwise
AUTO_MARGIN = 0.2
TYPICAL = 0.3        # similarity of distinct voices on a normal call; the cut-offs above assume it
MIN_LINE = 1.5       # seconds; shorter lines give unsteady embeddings
MAX_LINES = 40       # lines sampled per label
MAX_CLIP = 10.0      # seconds of each line embedded


def _num(t) -> float:
    try:
        t = float(t)
    except (TypeError, ValueError):
        return 0.0
    return t if math.isfinite(t) else 0.0


def transcript_digest(segments) -> str:
    """Identifies a transcript. Must match json_store.transcript_digest."""
    rows = [[round(_num(s.get("start")), 2), round(_num(s.get("end")), 2),
             str(s.get("speaker", "")), str(s.get("text") or "").strip()] for s in segments or []]
    return hashlib.sha1(json.dumps(rows, ensure_ascii=False).encode("utf-8")).hexdigest()


def sample_line(lines):
    """The line to play when someone asks "who is this?": about six seconds, if there is one."""
    best = min(lines, key=lambda s: (abs(min(s["end"] - s["start"], 12) - 6), -len(s["text"])))
    return [round(best["start"], 2), round(min(best["end"], best["start"] + 12), 2)]


def typical_difference(sims: dict, talk: dict) -> float:
    """How alike this call's distinct main voices sound: the median similarity
    between labels with at least 2% of the talk, never below 0.3.

    Normal calls measured 0.18 to 0.30; a call where everyone shared one
    compressed line measured 0.57, and there every cut-off must rise with it.
    Needs three main voices; with fewer, two of them may be one person.
    """
    total = sum(talk.values()) or 1.0
    main = [k for k in talk if talk[k] / total >= 0.02]
    pairs = [sims[(a, b)] for i, a in enumerate(main) for b in main[i + 1:] if (a, b) in sims]
    return max(TYPICAL, float(np.median(pairs))) if len(main) >= 3 and pairs else TYPICAL


def suggest(sims: dict, talk: dict) -> tuple[dict, dict]:
    """(suggested, automatic) merges from pairwise similarities.

    sims[(a, b)] for every pair, symmetric. A label is only merged into one
    with more talk, and chains resolve to the end label. The runner-up that a
    match must beat is the closest *bigger* label that does not itself sound
    like the target. Smaller labels are left out: one with a few lines has a
    noisy average, and two fragments of one person must not block each other. Cut-offs rise on calls where distinct voices sound unusually alike.
    """
    lift = typical_difference(sims, talk) - TYPICAL
    same, auto_at = SAME_VOICE + lift, AUTO_MERGE + lift
    order = sorted(talk, key=lambda k: -talk[k])
    suggested, auto = {}, {}
    for k in order:
        bigger = [(sims[(k, o)], o) for o in order if talk[o] > talk[k] and (k, o) in sims]
        if not bigger:
            continue
        best, target = max(bigger)
        rivals = [v for v, o in bigger if o != target and sims.get((o, target), 0.0) < same]
        runner = max(rivals, default=-1.0)
        if best < same or best - runner < MARGIN:
            continue
        suggested[k] = target
        if best >= auto_at and best - runner >= AUTO_MARGIN:
            auto[k] = target

    def root(k, merges):
        seen = set()
        while k in merges and k not in seen:
            seen.add(k)
            k = merges[k]
        return k
    return ({k: root(v, suggested) for k, v in suggested.items()},
            {k: root(v, auto) for k, v in auto.items()})


def _embedder():
    import torch
    from transcribe import allow_pyannote_checkpoints
    allow_pyannote_checkpoints()
    from pyannote.audio import Inference, Model
    model = Model.from_pretrained(EMBED_MODEL)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inference = Inference(model, window="whole", device=device)

    def embed(x: np.ndarray) -> np.ndarray:
        v = inference({"waveform": torch.from_numpy(np.ascontiguousarray(x))[None], "sample_rate": emotion.SR})
        v = np.asarray(v, dtype=np.float64).ravel()
        n = np.linalg.norm(v)
        return v / n if n else v
    return embed


def match_voices(record_path, audio_path, embed=None) -> dict:
    """Pairwise voice similarity between a record's speaker labels, and merge suggestions."""
    record = json.loads(Path(record_path).read_text(encoding="utf-8"))
    segments = record.get("segments") or []
    lines: dict = {}
    for s in segments:
        start, end = _num(s.get("start")), _num(s.get("end"))
        if end > start:
            lines.setdefault(str(s.get("speaker", "")), []).append(
                {"start": start, "end": end, "text": str(s.get("text") or "")})
    if not lines:
        raise ValueError("This record has no transcript yet.")
    talk = {k: sum(x["end"] - x["start"] for x in v) for k, v in lines.items()}

    # audio.pcm inside its own folder, where emotion.remove_stray_audio finds it after a kill.
    scratch = emotion.work_dir() / f"voices-{transcript_digest(segments)[:12]}"
    audio = emotion.Audio(audio_path, scratch / "audio.pcm")
    rng = np.random.default_rng(0)
    centroids, used = {}, {}
    try:
        emotion.progress("Decoding the audio")
        audio.decode()
        emotion.progress("Loading the voice model")
        embed = embed or _embedder()
        for n, (label, own) in enumerate(sorted(lines.items(), key=lambda kv: -talk[kv[0]]), 1):
            emotion.progress(f"Comparing voices: speaker {n} of {len(lines)}")
            long = [x for x in own if x["end"] - x["start"] >= MIN_LINE]
            pool = long or sorted(own, key=lambda x: x["start"] - x["end"])[:5]
            pick = [pool[i] for i in sorted(rng.choice(len(pool), min(len(pool), MAX_LINES), replace=False))]
            vectors = []
            for x in pick:
                clip = audio.read(x["start"], min(x["end"] - x["start"], MAX_CLIP))
                if len(clip) >= emotion.SR // 2:
                    vectors.append(embed(clip))
            if vectors:
                c = np.mean(vectors, axis=0)
                centroids[label] = c / (np.linalg.norm(c) or 1.0)
                used[label] = len(vectors)
    finally:
        audio.pcm.unlink(missing_ok=True)
        try:
            scratch.rmdir()
        except OSError:
            pass

    sims = {}
    for a in centroids:
        for b in centroids:
            if a != b:
                sims[(a, b)] = round(float(centroids[a] @ centroids[b]), 3)
    suggested, auto = suggest(sims, {k: v for k, v in talk.items() if k in centroids})

    total = sum(talk.values()) or 1.0
    speakers = {}
    for label, own in lines.items():
        ranked = sorted(((sims[(label, o)], o) for o in centroids if (label, o) in sims), reverse=True)
        speakers[label] = {
            "talk": round(talk[label], 1),
            "share": round(talk[label] / total, 4),
            "lines": len(own),
            "embedded": used.get(label, 0),
            "sample": sample_line(own),
            "nearest": ranked[0][1] if ranked else None,
            "similarity": ranked[0][0] if ranked else None,
            "runner_up": ranked[1][0] if len(ranked) > 1 else None,
        }
    emotion.progress("Saving")
    return {
        "revision": REVISION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": EMBED_MODEL,
        "digest": transcript_digest(segments),
        "speakers": speakers,
        "suggested": suggested,
        "auto": auto,
    }
