"""Ground truth for the session-closed signal.

TraceLab records when each session's last round ends, not whether or when the user closed it.
Evidence available: if the same user starts a new session in the same project shortly after
(without overlap), they almost certainly exited or cleared the old one (Claude Code's SessionEnd
hook has reasons clear / resume / logout / prompt_input_exit / other).

session_end rows get:
  next_session_gap_s  time until the same user's next session in the same project starts
                      (negative = parallel sessions, NaN = no later session)
  close_evidence      0 <= next_session_gap_s < 10 min: user closed/cleared and started over
  close_delay_s       time from the last response to the close signal. Evidence rows use the
                      observed gap (an upper bound: the old session closed no later than the new
                      one started). Other rows draw from the empirical distribution of those gaps.
Within-session pauses get:
  resume_candidate    the away_hours state (multi-hour absence, Step 3): the user may have
                      exited and later resumed, which would fire a (false) close signal

Whether a close actually fires for non-evidence rows is a Step 6 parameter (no data exists).

Input:  data/pauses_typing.parquet   (Step 4), raw TraceLab DB for session boundaries
Output: data/pauses_close.parquet
"""
import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent  # project folder, so scripts run from anywhere

EVIDENCE_WINDOW_S = 600
SEED = 0

SESSIONS_SQL = """
select r.session_id, min(r."user") as user_id, min(r.project) as project,
       min(e.timestamp) as start_at, max(e.timestamp) as end_at
from rounds r join timing_events e using (round_pk)
group by r.session_id
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=ROOT / "data/raw/syfi_coding_trace.duckdb")
    ap.add_argument("--inp", default=ROOT / "data/pauses_typing.parquet")
    ap.add_argument("--out", default=ROOT / "data/pauses_close.parquet")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)

    s = duckdb.connect(str(args.db), read_only=True).execute(SESSIONS_SQL).df()
    s = s.sort_values(["user_id", "project", "start_at", "session_id"])  # session_id breaks ties so reruns match
    s["next_session_gap_s"] = (s.groupby(["user_id", "project"]).start_at.shift(-1) - s.end_at).dt.total_seconds()

    df = pd.read_parquet(args.inp)
    df = df.merge(s[["session_id", "next_session_gap_s"]], on="session_id", how="left")
    end = df.pause_kind == "session_end"
    df.loc[~end, "next_session_gap_s"] = np.nan

    gap = df.next_session_gap_s
    df["close_evidence"] = end & gap.between(0, EVIDENCE_WINDOW_S, inclusive="left")
    observed = gap[df.close_evidence].values
    df["close_delay_s"] = np.nan
    df.loc[df.close_evidence, "close_delay_s"] = observed
    other = end & ~df.close_evidence
    df.loc[other, "close_delay_s"] = rng.choice(observed, other.sum())

    df["resume_candidate"] = (df.pause_kind != "session_end") & df.away_hours.fillna(False).astype(bool)
    df.to_parquet(args.out, index=False)

    e = df[end]
    print(f"session ends: {len(e)}")
    print(f"  close evidence (new session in same project within {EVIDENCE_WINDOW_S // 60} min): "
          f"{e.close_evidence.sum()} ({e.close_evidence.mean():.1%})")
    print(f"  parallel sessions (next starts before this ends): {(e.next_session_gap_s < 0).mean():.1%}")
    print(f"  no later session in same project: {e.next_session_gap_s.isna().mean():.1%}")
    print(f"  observed close delay (s): median {np.median(observed):.0f}, p25 {np.percentile(observed, 25):.0f}, "
          f"p75 {np.percentile(observed, 75):.0f}")
    print(f"resume candidates (within-session multi-hour absences): {df.resume_candidate.sum()}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
