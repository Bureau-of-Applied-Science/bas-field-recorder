# MCP Server over the Records Store

**Status:** built (`bas_records_mcp.py`); works, but not yet good enough for real use on long calls. §9 has the measured state and the plan to make it work well, a near-term priority.
Phase 5 — Ingestion (brand doc §7.4).

The deliverable named in the brand doc: *an MCP server over `records/` — search
records, fetch a record, fetch a transcript, list participants, filter by date and
speaker.* This document specifies that server, plus the write surface agreed for
it: import and annotate. There is no delete.

The store is bureau-level, not instrument-level (decision 6), so the server serves
records from **every** Bureau instrument, not only Field Recorder.

---

## 1. Position

The records store is the product. The GUI is one reader of it; this server is the
second. An instrument that cannot be queried by the tools its operator already uses
is an island, and the store's value is in being read.

The instrument's position is that audio stays on the machine. The server does not
weaken it: it is a local process, speaking over stdio, reading a local directory. It
opens no port.

## 2. Architecture

| Property | Decision |
|---|---|
| Transport | **stdio** — the server is launched as a child process by the host |
| Network surface | none; no HTTP listener, no bind, no remote transport |
| Data access | direct reads/writes of the records store on disk |
| Process | separate from the GUI; neither requires the other to be running |
| Protocol | Model Context Protocol |

stdio is the correct transport because the store is local and single-operator.
Streamable HTTP would introduce an authenticated network service and an exposure
surface for a product whose stated position is that recordings do not leave the
machine. If remote access is ever wanted, it is a separate document with a separate
threat model.

### Implementation

Python, using the official SDK (`mcp[cli]`):

```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("bas-records")

@mcp.tool()
def get_transcript(record_id: str, mode: str = "timestamps") -> str:
    """Return a record's transcript.

    Args:
        record_id: The record's stable UUID.
        mode: "timestamps" or "reading".
    """
    ...

if __name__ == "__main__":
    mcp.run(transport="stdio")
```

Tool schemas are generated from type hints and docstrings; the docstring is what the
model reads to decide whether to call the tool, so it is written for that reader.

The server reuses `recorder.json_store` and `recorder.user_data` rather than
reimplementing record access. It must not duplicate the schema.

### Registration

An entry under `mcpServers` in the host's configuration. On Windows, Claude for
Desktop reads `%APPDATA%\Claude\claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "bas-records": {
      "command": "<python>",
      "args": ["<path>\\bas_records_mcp.py"]
    }
  }
}
```

**As built:** this is a hand edit, and `<python>` must be an interpreter with
`pip install "mcp<2"`. The dev machine has no entry yet. §9.3 step 1 replaces this
with a one-step **Settings → Connect an assistant** using the app's bundled Python.

## 3. Tool surface

Read, import, and annotate. **No delete tool exists**, by design: deletion is
irreversible, and the retention policy plus the Records window already provide it
under direct operator control.

### Read

| Tool | Arguments | Returns |
|---|---|---|
| `search_records` | `query?`, `from_date?`, `to_date?`, `speaker?`, `limit?` | Record summaries: `record_id`, `display_name`, `created_at`, `duration_seconds`, transcription status |
| `get_record` | `record_id` | The full Revision 1 record, without the analysis rows. **As built it includes every segment: 427k characters for a 4.8-hour call (§9.2).** Planned: a summary by default, segments on request |
| `get_transcript` | `record_id`, `mode` = `timestamps` \| `reading` | Transcript text, with speaker merges applied. **No paging yet: 122k–205k characters for the same call.** Planned: a time range and a character cap |
| `get_analysis` | `record_id`, … | Emotion analysis: summary, strongest flagged turns, per-speaker arc, the user's Useful / Not useful marks. Compact (about 150 characters when no analysis has been run) |
| `list_participants` | — | Distinct identities across `participants` and `speaker_names`, with record counts |

`search_records` is the entry point; it returns summaries, not full records with
segments, so a broad search does not flood the context window. As built, it says
*which* records match but not *where*: a common word matched all 28 records, and
`speaker` finds only named speakers, so "Speaker 1" returned nothing. §9.3 adds
passage search and speaker tools. `get_record` and
`get_transcript` are the drill-down.

`get_transcript` mirrors the two modes the Records window offers. The rendering
logic is shared with the GUI, not reimplemented — a transcript must not read
differently depending on which reader produced it.

### Write

| Tool | Arguments | Effect |
|---|---|---|
| `import_audio` | `source_path`, `display_name?` | Copies audio into the store, creates the record, optionally queues transcription |
| `set_notes` | `record_id`, `notes` | Replaces the record's notes |
| `rename_record` | `record_id`, `display_name` | Sets the display name |
| `set_retention_hold` | `record_id`, `retain` | Sets or clears the hold |

`import_audio` calls the same import path as the GUI (`recorder.audio_import`), so
format rules, naming, collision handling, and provenance are identical regardless of
which surface performed the import. See `audio_import_spec.md`.

The annotate tools write only GUI-owned fields. None of them touch `segments`,
`record_id`, `created_at`, or the audio file.

## 4. Resources

Records are also exposed as resources, addressed by URI:

```
bas://records/{record_id}
```

Resources are application-controlled context rather than model-invoked actions:
the host decides to attach a record, and it arrives as material to read. This is the
right primitive for "work from this record", where a tool call is the right
primitive for "find the record". Both are provided because they answer different
questions.

## 4a. Prompts

Three pre-written entry points for the workflows an operator actually has, for
clients that surface MCP prompts as a first-class UI element (a slash command, a
picker):

| Prompt | Arguments | Purpose |
|---|---|---|
| `summarize_record` | `record_id` | Key points, decisions, action items for one record |
| `prep_for_followup` | `speaker` | Open items and last-discussed topics with someone |
| `weekly_digest` | `from_date?` | What was recorded in the last 7 days, or since a date |

A prompt returns **instructions**, never data. Each one directs the assistant to
call the read tools above and report only what they return, and each one says so
explicitly — "do not invent," "say so plainly," "do not pad the digest" — because a
prompt is exactly where a model is tempted to answer from its own sense of what a
plausible summary looks like rather than from the record. The prompt's job is to
close that gap, not just to save the operator from typing the request out.

Prompts are read-only by construction: none of the three references a write tool.

## 5. Writing safely while the GUI is running

**This section is load-bearing. A server that ignores it will silently destroy
operator edits.**

The transcriber overwrites a record's `.json` in full, keeping only its own output.
The GUI-owned fields are restored afterward from a snapshot captured when the job
was **enqueued**. Any write that lands during a transcription — and does not update
that snapshot — is reverted when the job finishes.

Therefore every MCP write to a GUI-owned field must go through **both**:

```python
json_store.update_fields(json_path, **fields)        # the record
json_store.update_gui_snapshot(audio_path, **fields) # the in-flight snapshot
```

`update_gui_snapshot` is a no-op when no transcription is in flight, so this is
always correct and never conditional. The GUI routes its own edits through a single
helper for exactly this reason; the MCP server must do the same.

This is not hypothetical. It is the defect fixed in commits `6fe9492` and
`4a58afb`, and the shape of the store makes it easy to reintroduce.

Two further rules:

- **Read before write.** Records may change under the server at any moment. Do not
  cache a record across tool calls and write back a stale copy.
- **Never write `segments`.** Transcript content belongs to the transcriber.

## 6. Security

- **Path confinement.** Every path argument is resolved to a canonical form and
  verified to sit inside the records store. Reject `..`, symlinks that escape, and
  absolute paths outside the store. `import_audio` is the one tool that reads from
  outside the store; it copies in, and never writes out.
- **No deletion.** There is no tool that removes a record or an audio file.
- **Reversible writes only.** Notes, name, and retention hold are metadata and can
  be set back.
- **Host approval.** Tool invocation is gated by the host application; the server
  assumes each call was approved and does not implement its own consent.
- **No secrets.** The server reads no API keys and holds no credentials. Queuing
  transcription is a request to the local service, which owns its own configuration.

## 7. Schema

Record Format Revision 1 is the contract. The server returns records as they are on
disk and does not invent, rename, or flatten fields. `format_revision` is returned
so a caller can tell what it is holding.

Where a field is `null` it is returned as `null`. A record with no transcript
returns an empty transcript, not an error — "not transcribed yet" is a state, not a
failure.

## 8. Out of scope

- Any network transport, and any multi-user or remote-access model.
- Deleting records; editing transcript segments; re-running transcription with
  different settings.
- Serving audio bytes over the protocol. Tools return the audio **path**; a local
  client can open it.
- Cross-store federation, or serving a store that lives on another machine.

---

## 9. Status and next phase (measured 2026-12-14)

**Priority: near term.** The MCP server is how an assistant reaches the records, and
it should work really well. Today it runs correctly but is not yet usable on the
user's own long calls.

### 9.1 What works

Measured over stdio against the real store: 28 records, read-only, sizes and timings only.

- The server starts and lists its 9 tools, 3 prompts and 1 resource template.
- Every call answers in 0.1 to 0.2 s.
- Unknown record ids return a clean error, and each tool has tests (`tests/test_service_and_store.py`).
- `get_analysis` returns the strongest flagged moments, the per-speaker arc and the user's Useful / Not useful marks. `get_record` leaves the analysis rows out.

### 9.2 What does not work well

| Problem | Measured | Effect |
|---|---|---|
| **Not set up.** | No `bas-records` entry in Claude for Desktop's config on the dev machine. Setup needs a separate Python with `pip install "mcp<2"` and a hand-edited JSON path. | Nobody is using it. |
| **`get_record` is far too big.** | 427k characters (about 107k tokens) for a 4.8-hour call: it includes every transcript segment. 16 of 28 records are over 100k characters. | One call fills or overflows a client's context. |
| **`get_transcript` has no paging.** | 205k characters (timestamps) or 122k (reading) for the same call. | Long calls can't be read whole, and there is no way to ask for a stretch. |
| **Search finds records, not places.** | `query` is a substring match over name and transcript text, and returns only record summaries. A common word matched all 28 records. | "Where did we talk about X?" gets a list of files, with no timestamps or snippets. |
| **Speaker search finds nothing.** | `speaker` matches only participants and named speakers. Almost no speakers are named (one record has two names), so a search for "Speaker 1" returned nothing. | Filtering by person is effectively broken. It depends on speaker cleanup (`docs/speaker_cleanup.md`). |
| **Speaker merges are invisible.** | `get_transcript` applies `speaker_merges`, but `get_record` returns raw labels and `speakers_detected` counts raw labels. | A record split into 26 labels reports 26 speakers. |
| **No speaker tools.** | There is no way to name a speaker or confirm a merge. | An assistant that works out who someone is can't save it. |

### 9.3 Plan

In order of value:

1. **Make it installable from the app.** Ship the MCP server with the app's backend runtime, which already has Python, and add **Settings → Connect an assistant**. That button writes the Claude for Desktop config entry, or shows it to copy, with the correct absolute paths. Test it from a clean machine.
2. **Bounded reads.**
   - `get_record` drops `segments` by default. It returns a summary instead: speakers with talk time, duration, notes, and whether an analysis exists. Add `include_segments` for the rare client that wants everything.
   - `get_transcript` takes `start_seconds`, `end_seconds` and a character budget. A truncated reply ends with a "continue from 1:23:45" marker.
   - Every tool caps its output, around 25k characters, and says how to get the rest.
3. **Search that finds places.** `search_transcripts(query, …)` returns matching passages: record, timestamp, speaker and a short snippet, ranked by match. Use word matching first. Later add local embeddings, built with the transcript and stored beside it, so search finds by meaning.
4. **Speakers.**
   - Every reader applies `speaker_merges`, and `speakers_detected` counts people, not labels.
   - Add `list_speakers(record_id)`: talk time, share, suggested merges.
   - Add `name_speaker(record_id, label, name)` and `merge_speakers(record_id, label, into)`, so an assistant can save what it learned. They write only those fields, with the same safe-write rules as §5.
   - Speaker filtering then works across records.
5. **Summaries an assistant can trust.** A `get_overview(record_id)` that fits in a few thousand tokens:
   - who spoke and for how long;
   - the stored analysis summary, if any;
   - the top flagged moments;
   - the user's notes.

   A long call is then answerable without reading the transcript.
6. **Evaluation.** Keep a short list of real questions the user asks, such as "what did I agree to with X last week?" and "when did the tone change?". Run them through a client after each change, and record whether the answers were right and how many tokens they cost. This is the measure of "working really well".

How to tell it is done:

- A fresh install connects from Settings in one step.
- No tool reply exceeds the cap.
- "Where did we discuss X" returns timestamps.
- A speaker named in one record is findable across the store.
- The §9.3.6 question set answers correctly within a normal context budget.
