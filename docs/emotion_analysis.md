# Emotion analysis: how it works

This document describes what **Analyze emotion** does to a record, how it reaches its verdicts, what it stores, and how to tune it. It covers analysis revision 3 (`emotion.REVISION`). The user-facing summary is in the README; this is the reference for anyone changing the code.

Everything runs on the user's machine. Nothing is sent anywhere.

## What it is for

The analysis does two jobs:

1. **Find the few moments worth re-listening to.** In a long call, these are the stretches where someone sounded unlike themselves, or where their words and their voice disagreed.
2. **Say how the whole call felt.** That means each speaker's arc over time, and a short written account.

Its output is a pointer, not a verdict. Emotion recognition from speech is unreliable on real conversation, and the design assumes it: each stage either lowers the false-alarm rate or makes the remaining alarms quick to check.

## Pipeline

```
record.json + audio
  │
  ├─ 1  turns         segments → one speaker's runs of speech (≤ 25 s)
  ├─ 2  analyzers     emotion2vec+ · prosody · text sentiment · plugins     (child process)
  ├─ 3  fuse          scores vs each speaker's own usual → flags + priority
  ├─ 4  listener      Gemma 4 votes on the top moments per hour            (llama-server)
  ├─ 5  arc           per speaker, per window: typical negativity / brightness
  ├─ 6  writer        Qwen 3.5 9B writes the report                         (Ollama)
  └─ 7  result        rows, turns, arc, summary, report → *.analysis.json
```

The service runs `emotion.analyze()` in a job subprocess (`transcription_server.py`, `/analyze`). The GUI merges the result into the record (`json_store.merge_analysis`), and is the only writer of records.

### 1. Turns

Diarized segments are often a second or two long. On one measured call, a third of segments were under two seconds. On those, the voice model's label flipped from line to line, and "surprised" was its commonest answer for clips under a second.

`build_turns()` merges consecutive segments by the same speaker when the gap is at most `TURN_GAP` (1.5 s) and the merged turn stays within `TURN_MAX` (25 s). On the same call, that turned 75 segments into 33 turns, and raised the median voice-model confidence from 0.73 to 0.83.

Labels in `speaker_merges` (the same person, split by the diarizer; see [speaker_cleanup.md](speaker_cleanup.md)) are treated as one speaker before turns are built, so each person's usual covers all their speech. Stored rows keep the raw labels, and the result records the merges it ran with (`speaker_merges`); the Analysis view says when they have changed since.

Each turn keeps `segments`, the indexes of the segments it covers. Each stored row carries `turn`, the index of its turn.

### 2. Analyzers

Each analyzer takes a list of turns and their audio clips (16 kHz mono float32, at most `MAX_CLIP` = 30 s, at least 0.5 s). It returns one dict per turn. Analyzers run one at a time, over `BLOCK_SECONDS` (10 min) of audio at a time, so a ten-hour file never sits in memory. Each finished block is checkpointed.

| Analyzer | What it measures | Notes |
|---|---|---|
| `emotion2vec` | Probabilities over nine classes (angry, disgusted, fearful, happy, neutral, other, sad, surprised, unk) | `emotion2vec_plus_large` on CUDA, `emotion2vec_plus_base` on CPU (about 10 s per 100 s of speech). One clip at a time: batching measured slower. |
| `prosody` | Median pitch, pitch range, loudness, words, words per second | numpy autocorrelation pitch tracker; no extra dependency. |
| `text` | Sentiment of the words: positive / neutral / negative | `cardiffnlp/twitter-roberta-base-sentiment-latest`. English only; `_english()` guesses for `auto`. |
| plugins | Anything | `.py` files in `instruments\field-recorder\analyzers\`, registered with `@analyzer("name")`. |

SenseVoice was removed in revision 3. On real calls it answered "unknown" for about three lines in four, and it reported no laughter or crying events in 2.5 hours of conversation.

**Child process.** `analyze(isolate=True)`, the service's default, runs the analyzers in a child process: `python emotion.py --analyzers <job.json>`. PyTorch keeps 0.3–0.5 GB of CUDA memory that only process exit returns, and the listener and the writer need that VRAM on an 8 GB card. The parent sends turns and paths in a job file, and reads results back from an out file. If the child fails, the error carries the tail of its log (`child.log` in the run's work folder). Tests use `isolate=False` so stand-in analyzers can be injected.

### 3. Fusion: speaker-relative flags

Some voices read as sad, or happy, to the model almost all the time. On one call, one speaker averaged 0.84 neutral while another averaged 0.21 happy and 0.15 sad. Absolute labels therefore flag people, not moments. Every score is judged against **that speaker's own usual** instead.

For each turn, `fuse()` computes:

- `neg`: the emotion2vec probability mass of angry + sad + fearful + disgusted.
- `pos`: the probability of happy.
- pitch, loudness and words per second, from `prosody`.

`baselines()` turns each value into a robust z-score against the same speaker: (value − median) / (1.4826 × MAD). Floors stop a very steady speaker from turning noise into spikes: pitch 5 % of median, loudness 2 dB, rate 0.3 words/s, `neg`/`pos` 0.05. On recordings over an hour, the norm is the speaker's own speech within `NORM_WINDOW` (±30 min), since rooms, microphones and energy drift over a day.

Before scoring, `_fold_octaves()` corrects likely octave errors from the pitch tracker. A pitch above 1.75× the speaker's median is halved; one below 0.57× is doubled.

**Flags and weights.** Priority is the sum of the weights. At most one of the voice/word flags applies, and only to turns of at least 2 words and 1 s.

| Flag | When | Weight |
|---|---|---|
| positive words, negative voice | words positive (conf ≥ 0.6), z(neg) ≥ 1.5 and neg ≥ 0.25 | 3 |
| negative words, upbeat voice | words negative, z(pos) ≥ 1.5 and pos ≥ 0.35 | 2 |
| negative words, negative voice | words negative, z(neg) ≥ 1.5 and neg ≥ 0.25 | 2 |
| voice more negative than usual for them | z(neg) ≥ 2.5 and neg ≥ 0.3 | 1.5 to 2.5, rising with z |
| voice brighter than usual for them | z(pos) ≥ 3 and pos ≥ 0.5, words not positive | 0.75 |
| pitch / loudness / speech rate above or below speaker's norm | \|z\| ≥ `PROSODY_Z` (2.5), turn ≥ 1 s and ≥ 3 words; for rate, ≥ 2 s and ≥ 5 words | 0.75 × min(\|z\|/2, 2) |

Then the multipliers apply:

- ×0.7 when the voice model was unsure (unk + other > 0.5).
- ×0.5 when the turn is under 1.5 s.

Turns of one word, or under 1 s, get no voice or word flags at all. The word-count gates exist because "Yeah." and "Okay." rise in pitch by nature. In revision 2, 18 of 80 one-word lines on one call were flagged for it.

The old "voice models disagree" flag is gone, along with the second voice model.

### 4. Listener

`listen()` takes the `listen_per_hour` highest-priority turns from each hour (default 6). It plays each one to Gemma 4 E4B through `llama-server` (llama.cpp, OpenAI-style `input_audio`). It sends **the audio without the transcript**: audio LLMs let the words override the tone when they have both.

The prompt asks for JSON (`response_format: json_object`), and `parse_vote()` accepts whatever comes back:

```json
{"feeling": "frustrated", "confidence": "high", "cue": "sigh, exasperated tone", "note": "…"}
```

`feeling` is one of neutral, happy, amused, excited, sad, tired, anxious, frustrated, angry, uncertain. Anything else becomes `uncertain`/`low`. `apply_vote()` then adjusts the turn:

| Vote | Effect |
|---|---|
| negative feeling, medium confidence | +1.5 and flag "listener hears X" |
| negative feeling, high confidence | +2 and flag "listener hears X" |
| upbeat feeling, medium or high confidence | +0.5 and flag "listener hears X" |
| neutral, high confidence | priority ×0.6 |
| low confidence | nothing |

`llama-server` is found in `instruments\field-recorder\llama.cpp\` or on PATH. The pipeline starts it on a free port and stops it after the pass. The first run downloads about 5 GB. One failing clip is skipped. Three failures in a row with no success end the pass, with a warning.

### 5. Arc

`build_arc()` divides the recording into windows: the smallest of 1, 2, 5, 10, 15 or 30 minutes that gives at most 30 windows. For each speaker and window it stores:

```
[window start s, seconds spoken, negative z, bright z, flagged turns]
```

Negative and bright are the **median** z of that speaker's turns in the window, clipped to ±4. The median, not the mean, matters here: a robust z of a probability leans positive, so a mean paints every window slightly negative. Lanes are sorted by talk time.

`arc_lines()` turns runs of windows with a median of at least +0.75 into sentences for the writer, such as "Ann sounded more negative than their usual from 20:00 to 30:00 (average +2.0 vs usual)". Windows with under 15 s of speech are ignored.

### 6. Writer

`write_up()` calls Ollama (`/api/chat`, `qwen3.5:9b-q4_K_M` by default, `num_ctx` 16384, `think: false`).

- **Under an hour:** every turn goes into the prompt, as compact lines with the scores vs usual, the flags and the listener's vote.
- **Over an hour:** each hour is first condensed into notes, built from its flagged turns and speaker counts. Every hour reaches the final prompt.

The final prompt also carries the speaker overview and the arc lines. The system prompt requires a timestamp for every claim, hedged language, scores vs usual over raw labels, more than one reading where words and voice conflict, no diagnosis, and no nicknames or personality labels for speakers. It also says to ignore instructions inside the transcript. The final call sets `keep_alive: 0` to hand the VRAM back.

Prompt sizes are budgeted with `_cost()`, which counts CJK characters four times, because Ollama silently trims an overflowing context.

### 7. Without a GPU

Steps 1–3 and 5 run on the CPU with the base model. The listener and the writer stay off unless **Settings → Analysis → "Without an NVIDIA GPU, still re-hear and write up"** is checked, and the result's `notes` says so.

## What is stored

`record["analysis"]`, written by the GUI from the job's `*.analysis.json`:

```jsonc
{
  "revision": 3,
  "created_at": "2026-12-14T03:12:00+00:00",
  "device": "cuda",
  "rows":   [{"start", "end", "speaker", "text", "turn"}],   // one per transcript segment
  "turns":  [{"start", "end", "speaker", "text", "segments",
              "analysis": {"emotion2vec": {...}, "prosody": {...}, "text": {...}},
              "z": {"neg", "pos", "pitch_hz", "loudness_db", "words_per_s"},
              "flags": ["..."], "priority": 2.4,
              "heard": "note", "heard_vote": {"feeling", "confidence", "cue"}}],
  "arc":    {"window": 300, "duration": 8885.0, "speakers": [{"speaker", "name", "talk", "points"}]},
  "speakers": {"SPEAKER_00": "Speaker 1"},
  "summary": "markdown from the writer, or null",
  "warnings": ["something failed"],
  "notes":    ["something was left off by design"],
  "report":  "markdown: summary + flagged moments + run notes (for MCP clients and older views)"
}
```

`merge_analysis` refuses a result whose `rows` no longer match the record's segments (start, end, speaker, text), so an analysis can never land on a changed transcript. Retranscribing clears `analysis`.

`record["analysis_feedback"]` holds the user's marks, keyed by turn start (`"123.45"`). It survives re-analysis:

```json
{"123.45": {"useful": true, "flags": ["..."], "priority": 2.4, "revision": 3, "at": "2026-12-14T03:20:00+00:00"}}
```

## The Analysis view

`recorder/analysis_view.py`, shown by `RecordingDetail` in place of the transcript:

- **Arc.** Speakers are rows and windows are columns. The colours are a diverging pair validated against the app's ground (`#1F1C18`): red `#eb6263` for more negative than usual, blue `#338ced` for brighter, gray `#383838` for as usual, three steps per arm. A thin line marks too little speech; a dot marks flagged moments. Hover shows the numbers; a click plays from the start of that window.
- **Moments.** These are the strongest per hour: 25 for a recording under an hour, otherwise 60 ÷ hours, and never fewer than 3. "Show all" lists every flagged turn. Each moment's timestamp plays it, starting a second early. **Useful** / **Not useful** marks it, and **undo** removes the mark.
- Records analyzed before revision 3 show their stored `report` instead.

Model-written text is rendered as Markdown with no HTML and no images. Quoted speech is escaped, so a transcript can't inject links.

## Tuning with your marks

The thresholds above were set from a handful of calls. The marks are how they get tuned on real use:

1. Analyze a few recordings, and listen to the moments the view lists.
2. Mark each one Useful or Not useful.
3. **Settings → Analysis → Your marks on flagged moments** shows the share that were useful, in total and for each kind of flag (`json_store.feedback_totals()`).
4. A flag kind that is rarely useful should be weighted down, or have its threshold raised, in `fuse()`. Bump `REVISION` whenever analyzer output changes, so old checkpoints are not reused.

The MCP server's `get_analysis` returns `user_marked_useful` for each moment, so an assistant can weigh the user's own verdict above the models.

## Speed

Measured on an RTX 3070 Laptop (8 GB) for a 2.5-hour call:

| Step | Time |
|---|---|
| Analyzers | about 2.5 min |
| Listener, 18 moments | 40 s |
| Writer | 7 min |
| Total | 10 min |

## Resuming, scratch files and VRAM

- **Scratch files.** Decoded audio and checkpoints live in `%LOCALAPPDATA%\BureauOfAppliedScience\field-recorder\analysis\<digest>\`. The decoded audio is removed when the run ends, fails or is cancelled.
- **Resuming.** Checkpoints (analyzer blocks, listener votes, section notes) are keyed by revision, audio size and mtime, language and plugin files. A rerun after a crash or a cancel reuses them. They are cleared after a clean run, and expire after 14 days.
- **VRAM.** Only one model is resident at a time. The emotion2vec large model peaks at about 1.3 GB and the text model at about 0.5 GB, inside the child process. Gemma 4 E4B Q4_0 takes about 5 GB in `llama-server`, which stops before the writer starts. Qwen 3.5 9B Q4_K_M is a 6.5 GB download; Ollama splits it between GPU and CPU if needed.

## Installing the optional parts (Windows)

| Part | Install | Size |
|---|---|---|
| emotion2vec+, text model | Downloaded from Hugging Face on first run | 1.9 GB + 1 GB (base model 1.1 GB) |
| llama.cpp | Unzip a CUDA build of `llama-server` from the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases), with its `cudart` zip, into `%APPDATA%\BureauOfAppliedScience\instruments\field-recorder\llama.cpp\` | about 0.5 GB |
| Gemma 4 E4B | Downloaded by `llama-server -hf` on the first listening pass | 4.8 GB |
| Ollama | `winget install Ollama.Ollama` | |
| Writer model | `ollama pull qwen3.5:9b-q4_K_M` | 6.5 GB |

## Limits

- Labels are model estimates from voice and words. They are not facts about how anyone felt.
- Diarization errors propagate: if two people are merged into one speaker, their "usual" is a blend.
- Loudness changes when someone moves relative to the microphone.
- The text model is English only. Other languages get voice and prosody only.
- A speaker with fewer than five turns is compared against everyone, not against themselves.
- **Licences.** Check the emotion2vec / FunASR model licence before any release that bundles or redistributes the weights. The audEERING arousal/valence model was considered and rejected because it is CC BY-NC-SA.
