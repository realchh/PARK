# PARK

**Presence-Aware Retention and Prefetching of KV caches for coding agents** (CS854 project).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the raw trace into `data/raw/`:

```bash
mkdir -p data/raw
curl -L -o data/raw/syfi_coding_trace.duckdb \
  https://github.com/uw-syfi/TraceLab/releases/download/v0.0.2/syfi_coding_trace.duckdb
```

Source: [TraceLab v0.0.2](https://github.com/uw-syfi/TraceLab/releases/tag/v0.0.2) (CC BY 4.0).
Tables: `rounds`, `timing_events`, `tool_calls`. It has no prompt text.

## Dataset Collection

Run in order from the repo root. Each step reads the previous step's output, so you only need to
rerun from the step you change. Every random draw uses seed 0, so reruns give identical output.

| Step | Script | What it does | Output |
|---|---|---|---|
| 1 | `scripts/extract_pauses.py` | Extracts every wait on a human: user messages, question prompts, session ends, with KV-cache size | `data/pauses.parquet` |
| 2 | `scripts/flag_non_human.py` | Flags pauses that are not human think time: negative, too fast to type (keystroke-level model), automated loops | `data/pauses_flagged.parquet` |
| 3 | `scripts/user_away.py` | Log-normal mixture on pause length, giving each pause P(user away) and a seeded away label | `data/pauses_away.parquet`, `data/away_model.json` |
| 4 | `scripts/user_typing.py` | Typed vs pasted messages, per-user typing speed, giving when typing starts (upper and lower bound) | `data/pauses_typing.parquet`, `data/typing_model.json` |
| 5 | `scripts/session_close.py` | Session-close evidence (same user restarts in the same project within 10 min) and close delay | `data/pauses_close.parquet` |
| 6 | `scripts/make_signals.py` | Turns the ground truth into the signals a real system sees: awaiting user, away, back, typing, closed (with detection delay, misses, false alarms) | `data/signals.parquet`, `data/signal_settings.json` |
| 7 | `scripts/export_events.py` | Exports requests (every TraceLab round) + signals as an event trace for the policy simulator | `data/events/events_*.csv` |
| 8 | *to do* | Datasheet | |

```bash
python scripts/extract_pauses.py
python scripts/flag_non_human.py
python scripts/user_away.py
python scripts/user_typing.py
python scripts/session_close.py
python scripts/make_signals.py
python scripts/export_events.py --sessions 200   # sample; drop --sessions for the full trace
```

Figures with the evidence for each step go to `figures/`.
`notebooks/view_raw_data.ipynb` is a guided tour of the raw TraceLab tables.

## Signals

| Signal | Where it comes from | When it fires |
|---|---|---|
| `awaiting_user` | Recorded in TraceLab | The agent finishes its turn and waits on the human |
| `away` | `user_away.py` + 3-min idle timeout | 3 min after the agent finishes, if the user has not started typing or answering |
| `back` | `user_typing.py` | The user starts typing or answers, after an `away` |
| `typing` | `user_typing.py` | The user starts typing a message (best and worst-case warning kept) |
| `closed` | `session_close.py` | After a session ends; non-evidence closes fire when `close_ticket <= q`, swept over q = 0, 0.5, 1 |

## Simulator input

`scripts/export_events.py` writes the trace in the policy simulator's `Event(time, kind, sid, append_tokens)`
format, one CSV row per event, `time` in seconds from the start of the trace:

| kind | From | Meaning |
|---|---|---|
| `request` | TraceLab rounds | A request arrives; `append_tokens` = how much the session's KV cache grows |
| `agent_tool` | TraceLab rounds | The agent is running tools; another request follows |
| `awaiting`, `typing`, `away`, `closed` | `data/signals.parquet` | Presence signals (Step 6) |

Extra columns: `cache_tokens` (true cache size after the request), `shrinks_to` (set when the history got
shorter; trim the cache to `cache_tokens - append_tokens` before the request), `signal_truth`.

Options: `--q` (closed-signal rate, default 0.5), `--typing best|worst`, `--shrink` (scale typing
warnings), `--sessions N` (seeded sample). The full trace (8,058 sessions, 1.39M events, 117 MB) is not in
git; `data/events/events_q0.5_best_shrink1_n200.csv` (200 sessions) is.

Load it into the playground:

```python
ev = pd.read_csv("data/events/events_q0.5_best_shrink1_n200.csv")
trace = [Event(r.time, r.kind, r.sid, int(r.append_tokens)) for r in ev.itertuples()]
```
