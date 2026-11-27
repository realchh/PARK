"""Signals -> what a real system would see, built from the ground truth of Steps 3-5.

The truth says what the user really did. A real system only gets signals, which come late and are
sometimes wrong. One row per signal. awaiting_user comes straight from the trace; the user
signals (away, back, typing, closed) only go on human pauses (Step 2 is_human) and session ends,
since nobody is there during the other pauses.

  awaiting_user  The agent finished its turn and is waiting on the human: fires at pause_start for
           every message, question and session-end pause, except nonpositive ones (the next
           message had already arrived, so the agent never waited). Recorded by TraceLab, not
           modelled, so always correct.
  away     Idle detector: fires IDLE_TIMEOUT_S (3 min, the ActivityWatch AFK default) after the
           agent finishes if the user has not started typing (message) or answered (question)
           by then. Checked against the Step 3 away_3min label: away -> correct, present -> false_alarm
           (the user was reading or thinking without typing). Away pauses shorter than the
           timeout never fire; they are counted as misses in the summary.
  back     Fires when typing starts (message) or the answer arrives (question), after an away.
  typing   Fires at typing_start (Step 4), messages only. warning_best_s = warning before the message
           arrives (best case); warning_worst_s = the same with long untypeable messages treated as
           pasted (worst case). The simulator can also scale the warning by SHRINK.
  closed   Session ends with close evidence (Step 5) fire at end + observed delay -> correct.
           Other session ends fire at end + sampled delay; whether the session was really closed
           is unknown. Long within-session absences (Step 5 resume_candidate) fire a false close
           at pause start + sampled delay, only if that is before the user returns -> false_alarm.
           No data says how often these fire, so each non-evidence row gets a seeded close_ticket ~
           U(0, 1) (a lottery ticket) and fires when close_ticket <= q; evidence rows have close_ticket = 0 (always fire).
           Results are reported for every q in Q_VALUES.

Input:  data/pauses_close.parquet   (Step 5)
Output: data/signals.parquet, data/signal_settings.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent  # project folder, so scripts run from anywhere

IDLE_TIMEOUT_S = 180  # ActivityWatch AFK default, also the Step 3 away_3min cutoff
Q_VALUES = [0, 0.5, 1]
SHRINK_VALUES = [1, 0.5]
SEED = 0

COLUMNS = ["pause_id", "session_id", "user_id", "pause_kind", "signal", "time",
           "warning_best_s", "warning_worst_s", "truth", "close_ticket"]


def rows(df, signal, time, truth, **extra):
    out = df[["pause_id", "session_id", "user_id", "pause_kind"]].copy()
    out["signal"] = signal
    out["time"] = time.values
    out["truth"] = truth if isinstance(truth, str) else np.asarray(truth)
    for col, val in extra.items():
        out[col] = val if np.isscalar(val) else np.asarray(val)
    return out.reindex(columns=COLUMNS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default=ROOT / "data/pauses_close.parquet")
    ap.add_argument("--out", default=ROOT / "data/signals.parquet")
    ap.add_argument("--settings", default=ROOT / "data/signal_settings.json")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)

    df = pd.read_parquet(args.inp)
    human = df[df.is_human].copy()
    end = df[df.pause_kind == "session_end"].copy()

    w = df[~df.nonpositive]
    awaiting = rows(w, "awaiting_user", w.pause_start, "correct")

    # user activity that ends the pause: typing start for messages, the answer for questions
    msg = human.pause_kind == "message"
    human["activity"] = human.pause_end.where(~msg, human.typing_start.astype("datetime64[us]"))
    timeout = pd.to_timedelta(IDLE_TIMEOUT_S, unit="s")
    fired = human.activity > human.pause_start + timeout
    away_label = human.away_3min.fillna(False).astype(bool)
    a = human[fired]
    away = rows(a, "away", a.pause_start + timeout, np.where(away_label[fired], "correct", "false_alarm"))
    back = rows(a, "back", a.activity, "correct", warning_best_s=(a.pause_end - a.activity).dt.total_seconds())

    t = human[msg]
    typing = rows(t, "typing", t.typing_start, "correct", warning_best_s=t.typing_warning_best_s, warning_worst_s=t.typing_warning_worst_s)

    # closes
    delays = end.loc[end.close_evidence, "close_delay_s"].values
    ev = end.close_evidence
    close_end = rows(end, "closed", end.pause_start + pd.to_timedelta(end.close_delay_s, unit="s"),
                     np.where(ev, "correct", "unknown"), close_ticket=np.where(ev, 0.0, rng.random(len(end))))
    r = human[human.resume_candidate].copy()
    r["delay"] = rng.choice(delays, len(r))
    r = r[r.pause_start + pd.to_timedelta(r.delay, unit="s") < r.activity]
    close_false = rows(r, "closed", r.pause_start + pd.to_timedelta(r.delay, unit="s"), "false_alarm",
                       close_ticket=rng.random(len(r)))

    sig = pd.concat([awaiting, away, back, typing, close_end, close_false], ignore_index=True)
    sig = sig.sort_values(["session_id", "time"], kind="stable").reset_index(drop=True)
    sig.insert(0, "signal_id", np.arange(len(sig)))
    sig.to_parquet(args.out, index=False)

    # summary
    n_away = int(away_label.sum())
    misses = int((away_label & ~fired).sum())
    false_alarms = int((away.truth == "false_alarm").sum())
    print("signals:", sig.signal.value_counts().to_dict())
    print(f"\naway (idle timeout {IDLE_TIMEOUT_S} s) vs Step 3 away_3min label:")
    print(f"  fired {len(away)}: correct {len(away) - false_alarms}, false alarm {false_alarms} "
          f"({false_alarms / len(away):.1%} of fired)")
    print(f"  missed {misses} of {n_away} away pauses ({misses / n_away:.1%}, absence shorter than the timeout)")
    strict = human.away_hours.fillna(False).astype(bool)
    print(f"  strict (multi-hour) away pauses detected: {(strict & fired).sum() / strict.sum():.1%}")
    print(f"  away signal fires {away.time.sub(human.loc[fired, 'pause_start'].values).dt.total_seconds().median():.0f} s "
          f"after the agent finishes; user returns a median "
          f"{(a.activity - a.pause_start).dt.total_seconds().median() - IDLE_TIMEOUT_S:.0f} s after it fires")
    q = typing.warning_best_s.quantile([.1, .5, .9]).round(1).to_list()
    qw = typing.warning_worst_s.quantile([.1, .5, .9]).round(1).to_list()
    print(f"\ntyping warning (s) p10/p50/p90: best case {q}, worst case {qw}")
    c = sig[sig.signal == "closed"]
    print("\nclosed signals that fire, by q:")
    for qv in Q_VALUES:
        f = c[c.close_ticket <= qv]
        print(f"  q={qv}: {len(f)} ({(f.truth == 'correct').sum()} correct, {(f.truth == 'unknown').sum()} unknown, "
              f"{(f.truth == 'false_alarm').sum()} false)")

    json.dump({
        "idle_timeout_s": IDLE_TIMEOUT_S,
        "q_values": Q_VALUES,
        "shrink_values": SHRINK_VALUES,
        "seed": SEED,
        "how_to_use": {
            "closed": "keep a closed row when close_ticket <= q (evidence rows have close_ticket = 0, so they always fire)",
            "typing": "fire at the message arrival minus shrink * warning_best_s (best) or shrink * warning_worst_s (worst)",
        },
        "sources": {
            "idle_timeout_s": "ActivityWatch AFK watcher default timeout (3 min)",
            "typing": "Step 4 typing model (Dhakal et al. 2018, Karat et al. 1999, keystroke-level model)",
            "closed": "Step 5 close evidence; q has no data and is swept",
        },
        "away_summary": {"fired": len(away), "false_alarms": false_alarms,
                         "away_pauses": n_away, "missed": misses},
    }, open(args.settings, "w"), indent=2)
    print(f"\nwrote {args.out}\nwrote {args.settings}")


if __name__ == "__main__":
    main()
