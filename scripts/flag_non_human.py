"""Flag pauses that are not human think time.

  nonpositive  pause_s <= 0: the user's message arrived before the agent's round ended
               (typed while the agent was working), so the server never waited.
  instant      too fast for a human, with a threshold per pause kind:
               message  < 2 s. 
               question < 0.5 s. 
  automated    message pauses whose prompt length repeats >= 3 times in a session with either
               periodic timing (coefficient of variation < 0.5) or >= 20% of them inside
               260-290 s, 

  is_human = not any flag (session_end rows have no length and are never flagged).

Input:  data/pauses.parquet            
Output: data/pauses_flagged.parquet
        figures/non_human_pause_hist.png   before/after evidence
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent  # project folder, so scripts run from anywhere

INSTANT_S = {"message": 2.0, "question": 0.5}
MIN_REPEATS = 3
MAX_PERIODIC_CV = 0.5
LOOP_WINDOW_S = (260, 290)
MIN_LOOP_WINDOW_FRAC = 0.2


def flag_automated(df, min_repeats=MIN_REPEATS, max_cv=MAX_PERIODIC_CV, min_loop_frac=MIN_LOOP_WINDOW_FRAC):
    msg = df[df.pause_kind == "message"]
    g = msg.groupby(["session_id", "user_message_chars"]).pause_s
    repeats = g.transform("size")
    cv = g.transform(lambda s: s.std() / s.mean())
    loop_frac = g.transform(lambda s: s.between(*LOOP_WINDOW_S).mean())
    auto = (repeats >= min_repeats) & ((cv < max_cv) | (loop_frac >= min_loop_frac))
    return auto.reindex(df.index, fill_value=False)


def scan_spikes(s, min_ratio=1.3, min_count=50):
    """Every pause interval with more pauses than its surroundings.

    Log-spaced bins ~5% wide from 2 s to 3 h; each bin's count is compared with the mean of the
    bins 2-3 steps away on each side. Returns local maxima with ratio > min_ratio.
    """
    edges = np.exp(np.arange(np.log(2), np.log(3 * 3600), 0.05))
    c = np.histogram(s, edges)[0].astype(float)
    nb = (np.roll(c, 3) + np.roll(c, -3) + np.roll(c, 2) + np.roll(c, -2)) / 4
    r = np.where(nb > 0, c / np.where(nb > 0, nb, 1), np.nan)
    r[:3] = r[-3:] = np.nan
    peaks = [i for i in range(len(c)) if r[i] > min_ratio and c[i] >= min_count
             and r[i] >= np.nanmax(r[max(i - 2, 0):i + 3])]
    return pd.DataFrame({"from_s": edges[peaks].round(), "to_s": edges[np.array(peaks, dtype=int) + 1].round(),
                         "ratio": r[peaks].round(2), "pauses": c[peaks].astype(int)})


def baseline_share(df, msg):
    """Share of pauses in the loop window among messages never repeated in their session.
    Such messages cannot belong to a repeating loop, so this baseline does not depend on the rule."""
    m = df[msg]
    once = m.groupby(["session_id", "user_message_chars"]).pause_s.transform("size") == 1
    return m[once].pause_s.between(*LOOP_WINDOW_S).mean(), int(once.sum())


def summarize(s):
    return f"n={len(s):>6}  median={s.median():6.0f}s  p90={s.quantile(.9):6.0f}s"


def sensitivity(df, base):
    """Human message-pause statistics as each automated-rule threshold varies."""
    rows = []
    for name, kwargs in [("default", {}),
                         ("repeats>=4", {"min_repeats": 4}),
                         ("cv<0.3", {"max_cv": 0.3}), ("cv<0.75", {"max_cv": 0.75}),
                         ("loop_frac>=0.1", {"min_loop_frac": 0.1}), ("loop_frac>=0.3", {"min_loop_frac": 0.3})]:
        auto = flag_automated(df, **kwargs)
        s = df[base & ~auto].pause_s
        rows.append({"rule": name, "flagged_automated": int(auto.sum()), "human_pauses": len(s),
                     "median_s": round(s.median(), 1), "p90_s": round(s.quantile(.9), 1),
                     "in_260_290s": int(s.between(*LOOP_WINDOW_S).sum()),
                     "in_230_260s": int(s.between(230, 260).sum())})
    return pd.DataFrame(rows)


def plot(df, out):
    msg = df[df.pause_kind == "message"]
    bins = np.logspace(0, 6.5, 80)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(msg.pause_s.clip(lower=1), bins=bins, color="#bbbbbb", label="all message pauses")
    ax.hist(msg[msg.is_human].pause_s, bins=bins, color="#1f77b4", alpha=.8, label="human (after flags)")
    ax.axvspan(*LOOP_WINDOW_S, color="red", alpha=.15, label="260-290 s loop cadence")
    ax.set(xscale="log", xlabel="pause length (s, log scale)", ylabel="pauses",
           title="Message pauses before and after removing non-human pauses")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default=ROOT / "data/pauses.parquet")
    ap.add_argument("--out", default=ROOT / "data/pauses_flagged.parquet")
    ap.add_argument("--fig", default=ROOT / "figures/non_human_pause_hist.png")
    args = ap.parse_args()

    df = pd.read_parquet(args.inp)
    has_len = df.pause_kind != "session_end"
    df["nonpositive"] = has_len & (df.pause_s <= 0)
    df["instant"] = has_len & (df.pause_s > 0) & (df.pause_s < df.pause_kind.map(INSTANT_S))
    df["automated"] = flag_automated(df)
    df["is_human"] = has_len & ~(df.nonpositive | df.instant | df.automated)
    df.to_parquet(args.out, index=False)

    for kind in ["message", "question"]:
        k = df[df.pause_kind == kind]
        print(f"\n{kind} pauses: {len(k)}")
        for flag in ["nonpositive", "instant", "automated"]:
            print(f"  {flag:<12} {k[flag].sum():>6}  ({k[flag].mean():.1%})")
        print(f"  before: {summarize(k[k.pause_s > 0].pause_s)}")
        print(f"  human:  {summarize(k[k.is_human].pause_s)}")

    msg = df.pause_kind == "message"
    flagged = df[msg & df.automated].pause_s
    clean = df[msg & ~df.automated].pause_s
    print(f"\nshare of pauses in 260-290 s: automated {flagged.between(*LOOP_WINDOW_S).mean():.1%}"
          f"  vs  not automated {clean.between(*LOOP_WINDOW_S).mean():.1%}")

    base = msg & ~df.nonpositive & ~df.instant
    print("\nsensitivity of the automated rule (human message pauses):")
    print(sensitivity(df, base).to_string(index=False))

    share, n_once = baseline_share(df, base)
    print(f"\nbaseline: messages never repeated in their session (n={n_once}) fall in "
          f"{LOOP_WINDOW_S[0]}-{LOOP_WINDOW_S[1]} s {share:.2%} of the time")
    for name, s in [("all message pauses", df[base].pause_s), ("after flags (human)", df[base & df.is_human].pause_s)]:
        print(f"\nspike scan, {name} (ratio = pauses in bin / neighbouring bins):")
        peaks = scan_spikes(s)
        print(peaks.to_string(index=False) if len(peaks) else "  none")

    Path(args.fig).parent.mkdir(exist_ok=True)
    plot(df, args.fig)
    print(f"\nwrote {args.out}\nwrote {args.fig}")


if __name__ == "__main__":
    main()
