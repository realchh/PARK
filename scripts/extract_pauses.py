"""Extract every point where the serving system waits on a human.

Source: TraceLab v0.0.2 (uw-syfi/TraceLab, release asset syfi_coding_trace.duckdb).

One row per pause, three kinds:
  message      agent's round ends -> the user's next message opens a new round
  question     agent calls AskUserQuestion / request_user_input / ExitPlanMode
               -> the human's answer returns as that tool's result
  session_end  the session's final round ends; the user never returns in the trace

Columns:
  pause_start, pause_end, pause_s   wall-clock bounds of the wait (pause_end is null for session_end)
  context_tokens                    KV-cache size held during the pause = previous round's
                                    input_tokens_total + output_tokens
  next_prefix_tokens                prefix the next round actually reuses (message pauses only);
                                    if context_tokens drop it means the cache was recomputed
  user_message_chars                characters in the user's message (message) or answer (question)

Output: data/pauses.parquet
"""
import argparse
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent  # project folder, so scripts run from anywhere

QUESTION_TOOLS = ("AskUserQuestion", "request_user_input", "ExitPlanMode")

SQL = f"""
with round_times as (
    select r.round_pk, r.session_id, r.round_index, r."user" as user_id, r.provider, r.model,
           r.first_input_event_type, r.input_tokens_total, r.prefix_tokens, r.output_tokens,
           r.current_user_message_chars,
           min(e.timestamp) filter (where e.event_type = 'user_message') as user_msg_at,
           max(e.timestamp) as round_end_at
    from rounds r join timing_events e using (round_pk)
    group by all
),
ordered as (
    select *,
           lag(round_end_at)                       over w as prev_end_at,
           lag(input_tokens_total + output_tokens) over w as prev_context_tokens,
           max(round_index) over (partition by session_id) as last_round_index
    from round_times
    window w as (partition by session_id order by round_index)
),
message_pauses as (
    select session_id, user_id, provider, model, round_index as next_round_index,
           'message' as pause_kind, null::varchar as question_tool,
           prev_end_at as pause_start, user_msg_at as pause_end,
           prev_context_tokens as context_tokens, prefix_tokens as next_prefix_tokens,
           current_user_message_chars as user_message_chars
    from ordered
    where first_input_event_type = 'user_message' and round_index > 0 and user_msg_at is not null
),
question_pauses as (
    select o.session_id, o.user_id, o.provider, o.model, o.round_index + 1 as next_round_index,
           'question' as pause_kind, t.tool_name as question_tool,
           t.emitted_at as pause_start, t.result_at as pause_end,
           o.input_tokens_total + o.output_tokens as context_tokens, null::bigint as next_prefix_tokens,
           t.result_chars as user_message_chars
    from tool_calls t join ordered o using (round_pk)
    where t.tool_name in {QUESTION_TOOLS} and t.result_at is not null
),
session_ends as (
    select session_id, user_id, provider, model, round_index + 1 as next_round_index,
           'session_end' as pause_kind, null::varchar as question_tool,
           round_end_at as pause_start, null::timestamp as pause_end,
           input_tokens_total + output_tokens as context_tokens, null::bigint as next_prefix_tokens,
           null::bigint as user_message_chars
    from ordered
    where round_index = last_round_index
)
select row_number() over (order by session_id, pause_start, pause_kind, next_round_index, pause_end, question_tool) as pause_id, *,  -- full tie-break so reruns match
       epoch(pause_end - pause_start) as pause_s
from (select * from message_pauses
      union all select * from question_pauses
      union all select * from session_ends)
order by pause_id
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=ROOT / "data/raw/syfi_coding_trace.duckdb")
    ap.add_argument("--out", default=ROOT / "data/pauses.parquet")
    args = ap.parse_args()

    df = duckdb.connect(args.db, read_only=True).execute(SQL).df()
    df.to_parquet(args.out, index=False)

    print(f"sessions: {df.session_id.nunique()}  users: {df.user_id.nunique()}  rows: {len(df)}")
    print(df.groupby("pause_kind").agg(
        n=("pause_id", "size"),
        median_pause_s=("pause_s", "median"),
        p90_pause_s=("pause_s", lambda s: s.quantile(.9)),
        median_context_tokens=("context_tokens", "median"),
    ).to_string())
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
