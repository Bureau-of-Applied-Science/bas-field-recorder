# Speaker cleanup: merging labels that are the same person

This document describes how Field Recorder finds diarization labels that belong to one person, how merges are stored and applied, and the measurements behind the cut-offs. The user-facing summary is in the README under **Speakers**.

Everything runs on the user's machine. Nothing leaves it, and no voiceprints are kept.

## The problem

The transcriber (whisperX with pyannote 3.1) labels each line `SPEAKER_00`, `SPEAKER_01`, and so on. On long calls it often splits one person into several labels. Measured on 28 of the user's records:

| Measure | Value |
|---|---|
| Labels in total | 392 |
| Labels holding under 2% of the talk each | 246 (63%) |
| Their lines that sit between two lines of the same main speaker | 9% |
| Typical spread of a small label across the call | half to nine tenths of its length |

A small label that recurs through the whole call, rather than appearing once as an interjection, is the signature of a split voice, not of an extra person.

Text alone cannot tell the two cases apart. Voice can.

The splits also cost more than a long speaker list:
- Nobody names 26 labels: only one of the 28 records had any names (2 of its 10 labels).
- Emotion analysis judges each person against their own usual. A split person's usual misses part of their speech, and a fragment with under five turns is compared against everyone.
- The written report profiled a fragment as a separate person. On one call, "Speaker 5" was Speaker 2 at 0.85 similarity.

## How voices are compared

`speakers.match_voices()` runs as a service job (`POST /voices`, job kind `voices`):

1. Decode the audio once to 16 kHz PCM on disk (`emotion.Audio`). Ranges are read as needed, so a ten-hour file is never held in memory.
2. For each label, embed up to 40 of its lines of at least 1.5 s (at most 10 s each). The model is `pyannote/wespeaker-voxceleb-resnet34-LM`, the one the diarizer itself uses, so it is already downloaded wherever local transcription works. Labels with no line that long use their five longest lines.
3. Average each label's embeddings, and compare every pair of labels by cosine similarity.
4. Decide merges with `suggest()` (below). Store per label: talk time, share, line count, a sample line to play (about 6 s), the nearest label, and its similarity and runner-up.

The result holds similarities, not embeddings. Nothing that could re-identify a voice in another recording is saved.

It takes about 10 to 40 seconds a record on an RTX 3070 Laptop, mostly decoding.

## Deciding merges

Calibration, from eight calls:

| Call | Labels | Same person (10 lines vs 10 other lines) | Different main speakers, median | Different main speakers, max |
|---|---|---|---|---|
| 2.5 h, 6 labels | 6 | — | 0.27 | 0.49 |
| 158 min | 19 | — | 0.18 | 0.36 |
| 289 min | 26 | 0.84–0.91 | 0.28 | 0.64 |
| 89 min | 14 | 0.76–0.93 | 0.30 | 0.78 |
| 276 min | 20 | 0.82–0.93 | **0.57** | 0.85 |
| Aug 4 | 27 | 0.75–0.94 | 0.28 | 0.44 |
| Jul | 19 | 0.84–0.91 | 0.39 | 0.83 |
| cfyc2 | 9 | 0.70–0.95 | 0.35 | 0.65 |

What the table shows:

- One person against themselves scores 0.70–0.95. Different people usually score near 0.3, but some pairs reach 0.6–0.85. Those may be distinct people with similar voices, or one person split into two large labels; only listening tells.
- On the 276-minute call, everyone sounds alike to the model (median 0.57). Most likely all voices came through one compressed line.

So `suggest()` follows these rules:

1. **Only into a bigger voice.** A label is matched against labels with more talk. Chains resolve to the end label: if c → b and b → A, then c → A.
2. **The match must stand clear.** It has to lead the runner-up by at least 0.15 (0.2 to merge automatically). The runner-up is the closest *bigger* label that does not itself sound like the target. Smaller labels are left out: one with a few lines has a noisy average, and two fragments of one person sound alike and must not block each other.
3. **Calibrate per call.** `typical_difference()` is the median similarity between labels with at least 2% of the talk, floored at 0.3, and needs three such labels. Every cut-off rises by however far that exceeds 0.3. On the 276-minute call, the suggest cut-off becomes 0.87, so nothing is merged there.
4. **Cut-offs:**

| Outcome | Similarity | Lead over runner-up |
|---|---|---|
| Suggest | ≥ 0.6 (+ lift) | ≥ 0.15 |
| Merge automatically | ≥ 0.8 (+ lift) | ≥ 0.2 |

Constants: `SAME_VOICE`, `MARGIN`, `AUTO_MERGE`, `AUTO_MARGIN`, `TYPICAL` in `speakers.py`.

### Results on the user's calls

These are runs of the shipped rules.

| Call | Labels | Under 2% | Merged automatically | Suggested only | Time |
|---|---|---|---|---|---|
| 2.5 h | 6 | 2 | 1 (0.8% of talk) | 0 | 40 s |
| 158 min | 19 | 14 | 1 (0.9%) | 6 (4.3%) | 12 s |
| 276 min, one line | 20 | 8 | 0 | 0 | 21 s |
| 289 min | 26 | 20 | 2 (2.1%) | 9 (7.4%) | 21 s |
| Aug 4 | 27 | 23 | 0 | 5 (2.6%) | 13 s |
| cfyc2 | 9 | 6 | 0 | 1 (1.4%) | 9 s |
| Jul | 19 | 15 | 0 | 2 (10.0%) | 12 s |
| 89 min | 14 | 8 | 0 | 5 (6.6%) | 6 s |

Automatic merges are deliberately rare. Most fragments match their person at 0.6–0.75, short of the 0.8 bar, so they arrive as suggestions to confirm by ear. The remaining small labels match no one clearly: crosstalk, noise, or people who really did speak briefly. The dialog folds them away.

An earlier variant counted every other label as a rival, including tiny ones. It suggested about half as many merges, because noisy fragments eroded genuine leads.

## Storage

In the record:

```jsonc
"speaker_merges": {"SPEAKER_17": "SPEAKER_02"},     // label -> the label it is the same person as
"speaker_voices": {
  "revision": 1, "created_at": "…", "model": "pyannote/wespeaker-voxceleb-resnet34-LM",
  "digest": "sha1 of the transcript",               // stale results are refused
  "speakers": {"SPEAKER_17": {"talk": 152.3, "share": 0.009, "lines": 21, "embedded": 21,
                              "sample": [812.4, 818.6], "nearest": "SPEAKER_02",
                              "similarity": 0.74, "runner_up": 0.41}},
  "suggested": {"SPEAKER_17": "SPEAKER_02"},
  "auto": {}
}
```

- **Segments keep their raw labels.** A merge is a lookup, so it can be undone. Emotion analysis also matches its rows to the transcript by raw label.
- **`json_store.merge_voices()` stores the result** only if the transcript is unchanged (`transcript_digest()`, identical in `speakers.py` and `json_store.py`). It copies `auto` into `speaker_merges` only when the record has no `speaker_merges` yet. Once the user (or an earlier run) has decided, a re-run never overrides them.
- **Retranscribing clears both.** New transcripts have new labels. Neither field is GUI-owned, so neither is restored after a retranscription. Merges are also written straight to the record, not to the retranscription snapshot.

## Where merges apply

- **Transcript** (`recorder/transcript.py`, shared with the MCP server). A merged label reads as the label it points to, with that label's name. Numbering stays by first appearance, after merging. Reading mode joins consecutive lines of the same merged speaker.
- **Emotion analysis** (`emotion.analyze`). Turns, each speaker's usual, the arc and the write-up use merged labels; stored rows keep raw labels. The analysis records the merges it ran with. The Analysis view notes when they have changed since, and asks for a re-run.
- **MCP.** `get_transcript` follows the transcript. `get_record` returns both fields.

## When it runs

1. **After each transcription.** The tray queues `voices`, then `analyze` if **Analyze each record after it is transcribed** is on. Merges are therefore in place before the analysis builds each person's usual. If voice matching fails, the analysis still runs, and no notice is shown: the speakers simply stay as transcribed.
2. **For older records**, on demand: **Identify speakers → Compare voices**. The open dialog updates when the result arrives.

## The Identify speakers dialog

`recorder/speaker_dialog.py`:

- **Rows.** Sorted by talk time. Each row shows the Speaker N the transcript uses, time spoken and share, **Play** (the sample line, through the record's player, stopping at the line's end), a name, and **Same as**.
- **Smaller voices.** Labels under 2% are folded under "Show N smaller voices" when there are more than three.
- **Suggestions** appear under the row: "Sounds like Speaker 2: 74% voice match. Merge them". Nothing is applied until clicked.
- **Merged rows** read "merged ↳", and their name field shows whose they are.
- **No chains.** A label others are merged into can't itself be merged elsewhere until those merges are undone.
- **OK** saves names and merges. A merged label's own name is cleared, since the person's name lives on the label it was merged into.

## Not done yet

- **Names from the conversation.** Self-introductions and being addressed by name ("thanks, Ann") are cues an LLM could read, to suggest names with the quote as evidence. Some calls have dozens of introductions, most a handful.
- **Voices across records.** Recognizing a named person, starting with the user, in later recordings would need stored voiceprints. That is biometric data: opt-in, local, and deletable.
- **Lines with two speakers.** whisperX gives each sentence-length line to the speaker who talks most during it, so a quick interjection inside it disappears. Records do not keep word-level speakers, so this cannot be measured yet.
- **A speaker-count hint** to the diarizer (minimum and maximum speakers). Cheap, but people often don't know the number.
- **A newer diarizer.** pyannote 4 / community-1 is blocked by the memory regression noted in `requirements.txt`.
