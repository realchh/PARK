"""Export the dataset as an event trace for the PARK policy simulator.

The simulator reads Event(time, kind, sid, append_tokens), with time in seconds and kinds
request / agent_tool / awaiting / typing / away / closed. This script writes one CSV row per event:

  request     one per TraceLab round, at the moment its input is complete (the user message or
              the last tool result). append_tokens = how much the session's KV cache grows:
              (input + output tokens after this round) - (the same after the previous round).
              cache_tokens = the true cache size after the round. When the history gets shorter
              (clear / compact, or the agent dropping its earlier reasoning: about half the drops
              are under 5%), append_tokens is 0 and shrinks_to says the new size. A simulator
              should trim the session's cache to cache_tokens - append_tokens before the request.
  agent_tool  the agent's round ended with tool calls and it is waiting on the tools, not the user
              (the next round's input is a tool result).
  awaiting / typing / away / closed   from data/signals.parquet (Step 6):
              awaiting_user -> awaiting; back is dropped (it fires with typing, which the simulator
              already treats as the user returning); closed rows kept only when close_ticket <= q.
              typing fires at  message arrival - shrink * warning, using the best- or worst-case
              warning.

time = seconds since the start of the exported trace. All sessions share one clock, so sessions that
overlap in real life compete for the GPU cache in the simulation.

--sessions N exports a seeded random sample of N sessions (the full trace has 8,058 sessions and
~850k events, too slow for a pure-Python simulator).

Input:  raw TraceLab DB, data/signals.parquet (Step 6)
Output: data/events/events_<settings>.csv
"""
import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent  # project folder, so scripts run from anywhere

SEED = 0
KIND = {"awaiting_user": "awaiting", "typing": "typing", "away": "away", "closed": "closed"}
PRIORITY = {"closed": 1, "agent_tool": 1, "awaiting": 1, "away": 1, "typing": 1, "request": 2}  # as in the simulator

ROUNDS_SQL = """
select r.session_id, r.round_index, r.first_input_event_type,
       r.input_tokens_total, r.prefix_tokens, r.output_tokens,
       coalesce(max(e.timestamp) filter (where e.event_type in ('user_message', 'tool_result')),
                min(e.timestamp)) as request_at,
       max(e.timestamp) as round_end_at
from rounds r join timing_events e using (round_pk)
group by all
"""


def requests_and_tools(db, sessions):
    r = duckdb.connect(str(db), read_only=True).execute(ROUNDS_SQL).df()
    r = r[r.session_id.isin(sessions)].sort_values(["session_id", "round_index"]).reset_index(drop=True)
    r["cache_tokens"] = r.input_tokens_total + r.output_tokens
    prev = r.groupby("session_id").cache_tokens.shift(1).fillna(0)
    growth = r.cache_tokens - prev
    prefill = np.where(growth < 0, r.input_tokens_total - r.prefix_tokens.fillna(0), r.input_tokens_total - prev)
    req = pd.DataFrame({
        "time": r.request_at, "kind": "request", "sid": r.session_id,
        "round_index": r.round_index,
        "append_tokens": growth.clip(lower=0).astype(int),
        "prefill_tokens": np.clip(prefill, 0, None).astype(int),
        "provider_cached_tokens": r.prefix_tokens,
        "input_tokens": r.input_tokens_total, "output_tokens": r.output_tokens,
        "cache_tokens": r.cache_tokens,
        "shrinks_to": np.where(growth < 0, r.input_tokens_total, np.nan),
    })
    nxt = r.groupby("session_id").first_input_event_type.shift(-1)
    nxt_at = r.groupby("session_id").request_at.shift(-1)
    t = r[nxt == "tool_result"]
    tool = pd.DataFrame({"time": np.minimum(t.round_end_at, nxt_at[t.index]),  # tools can start mid-stream
                         "kind": "agent_tool", "sid": t.session_id, "append_tokens": 0})
    return req, tool


def signal_events(signals, sessions, q, typing_case, shrink):
    s = signals[signals.session_id.isin(sessions) & signals.signal.isin(KIND)].copy()
    s = s[(s.signal != "closed") | (s.close_ticket <= q)]
    typ = s.signal == "typing"
    warn = s.warning_best_s if typing_case == "best" else s.warning_worst_s
    arrival = s.time + pd.to_timedelta(s.warning_best_s, unit="s")
    s.loc[typ, "time"] = arrival[typ] - pd.to_timedelta(shrink * warn[typ], unit="s")
    return pd.DataFrame({"time": s.time, "kind": s.signal.map(KIND), "sid": s.session_id,
                         "append_tokens": 0, "signal_truth": s.truth})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=ROOT / "data/raw/syfi_coding_trace.duckdb")
    ap.add_argument("--signals", default=ROOT / "data/signals.parquet")
    ap.add_argument("--outdir", default=ROOT / "data/events")
    ap.add_argument("--q", type=float, default=0.5, help="closed-signal rate for sessions without proof (0, 0.5, 1)")
    ap.add_argument("--typing", choices=["best", "worst"], default="best", help="typing warning case")
    ap.add_argument("--shrink", type=float, default=1.0, help="scale every typing warning (e.g. 0.5)")
    ap.add_argument("--sessions", type=int, default=None, help="export a seeded random sample of N sessions")
    args = ap.parse_args()

    signals = pd.read_parquet(args.signals)
    sessions = np.sort(signals.session_id.unique())
    if args.sessions:
        sessions = np.sort(np.random.default_rng(SEED).choice(sessions, args.sessions, replace=False))

    req, tool = requests_and_tools(args.db, set(sessions))
    sig = signal_events(signals, set(sessions), args.q, args.typing, args.shrink)
    ev = pd.concat([req, tool, sig], ignore_index=True)
    t0 = ev.time.min()
    ev["time"] = (ev.time - t0).dt.total_seconds().round(3)
    ev["priority"] = ev.kind.map(PRIORITY)
    ev = ev.sort_values(["time", "priority", "sid"], kind="stable").drop(columns="priority").reset_index(drop=True)

    name = f"events_q{args.q:g}_{args.typing}_shrink{args.shrink:g}" + (f"_n{args.sessions}" if args.sessions else "")
    out = Path(args.outdir) / f"{name}.csv"
    out.parent.mkdir(exist_ok=True)
    ev.to_csv(out, index=False)

    print(f"sessions: {len(sessions)}   events: {len(ev):,}   trace start: {t0}   span: {ev.time.max() / 86400:.0f} days")
    print(ev.kind.value_counts().to_string())
    rq = ev[ev.kind == "request"]
    drop = 1 - rq.shrinks_to / rq.groupby("sid").cache_tokens.shift(1)
    print(f"cache shrinks: {ev.shrinks_to.notna().sum():,} (under 5%: {(drop < .05).sum():,}, 30% or more: {(drop >= .3).sum():,})")
    print(f"cache size after each request (tokens): median {req.cache_tokens.median():,.0f}, "
          f"p90 {req.cache_tokens.quantile(.9):,.0f}, max {req.cache_tokens.max():,.0f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
