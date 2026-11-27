"""Log-normal mixture model of human pause lengths -> P(user away) per pause.

Fit a Gaussian mixture to log(pause_s) of human message pauses (a log-normal mixture);
BIC picks the number of components. Two definitions of an "away" state are kept:
  3min    components whose median exceeds 3 min (ActivityWatch AFK default)
  hours   components whose median exceeds 1 h: the long-absence state that matches the
          proposal's "screen locked / laptop closed / asleep" (any cutoff between the 9-min and
          3-h components selects the same component)
Each pause gets, for both definitions,
  p_away_*  posterior probability that it came from an away component
  away_*    a seeded draw from Bernoulli(p_away_*) — hidden ground truth for the away signal (Step 6)
Session ends have no length; they are handled by the close signal (Step 5).

Input:  data/pauses_flagged.parquet   (Step 2)
Output: data/pauses_away.parquet, data/away_model.json, figures/away_*.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.mixture import GaussianMixture

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent 

AFK_S = 180  # ActivityWatch aw-watcher-afk default
STRICT_S = 3600
AWAY_DEFS = {"3min": AFK_S, "hours": STRICT_S}  # column suffixes: p_away_3min, away_hours, ...

K_RANGE = range(1, 8)
SEED = 0


def fit(x, k):
    return GaussianMixture(k, n_init=5, random_state=SEED).fit(x.reshape(-1, 1))


def describe(gm):
    order = np.argsort(gm.means_.ravel())
    return pd.DataFrame({
        "weight": gm.weights_[order],
        "median_s": np.exp(gm.means_.ravel()[order]),
        "sd_log": np.sqrt(gm.covariances_.ravel()[order]),
    }), order


def mixture_cdf(gm, logx):
    mu, sd, w = gm.means_.ravel(), np.sqrt(gm.covariances_.ravel()), gm.weights_
    return (w * stats.norm.cdf((logx[:, None] - mu) / sd)).sum(axis=1)


def p_away(gm, away_idx, pause_s):
    resp = gm.predict_proba(np.log(pause_s).reshape(-1, 1))
    return resp[:, away_idx].sum(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default=ROOT / "data/pauses_flagged.parquet")
    ap.add_argument("--out", default=ROOT / "data/pauses_away.parquet")
    ap.add_argument("--model", default=ROOT / "data/away_model.json")
    ap.add_argument("--figdir", default=ROOT / "figures")
    args = ap.parse_args()
    figdir = Path(args.figdir)
    figdir.mkdir(exist_ok=True)

    df = pd.read_parquet(args.inp)
    human_msg = df[df.is_human & (df.pause_kind == "message")]
    x = np.log(human_msg.pause_s.values)

    # 1. number of components by BIC
    fits = {k: fit(x, k) for k in K_RANGE}
    bic = pd.Series({k: g.bic(x.reshape(-1, 1)) for k, g in fits.items()})
    k_best = int(bic.idxmin())
    gm = fits[k_best]
    comps, order = describe(gm)
    away_idx = {}
    for name, cutoff in AWAY_DEFS.items():
        comps[f"away_{name}"] = comps.median_s > cutoff
        away_idx[name] = order[comps[f"away_{name}"].values]
    print("BIC by number of components:\n" + bic.round(0).to_string())
    print(f"\nchosen K = {k_best}\n" + comps.round(3).to_string())

    # 2. goodness of fit: largest gap between data and model CDFs (KS distance)
    xs = np.sort(x)
    emp = np.arange(1, len(xs) + 1) / len(xs)
    ks = {k: np.abs(emp - mixture_cdf(g, xs)).max() for k, g in fits.items()}
    print("\nKS distance (lower = closer fit):", {k: round(v, 3) for k, v in ks.items()})

    # 3. robustness: same fit per provider, and on question pauses
    for name, sub in [("claude", human_msg[human_msg.provider == "claude"]),
                      ("codex", human_msg[human_msg.provider == "codex"])]:
        c, _ = describe(fit(np.log(sub.pause_s.values), k_best))
        print(f"\n{name} (K={k_best}):\n" + c.round(3).to_string())
    q = df[df.is_human & (df.pause_kind == "question")]
    for name, idx in away_idx.items():
        print(f"\nshare classified away ({name}) — message: {p_away(gm, idx, human_msg.pause_s.values).mean():.1%}"
              f"  question: {p_away(gm, idx, q.pause_s.values).mean():.1%}")

    # 4. label every human pause
    rng = np.random.default_rng(SEED)
    has_len = df.is_human
    u = rng.random(has_len.sum())  # one draw per pause, shared so away_hours implies away_3min
    for name, idx in away_idx.items():
        df[f"p_away_{name}"] = np.nan
        df.loc[has_len, f"p_away_{name}"] = p_away(gm, idx, df.loc[has_len, "pause_s"].values)
        df[f"away_{name}"] = pd.array([pd.NA] * len(df), dtype="boolean")
        df.loc[has_len, f"away_{name}"] = u < df.loc[has_len, f"p_away_{name}"].values
    df.to_parquet(args.out, index=False)

    json.dump({
        "fit_on": "log(pause_s) of human message pauses (Step 2 is_human)",
        "n": int(len(x)), "k": k_best, "away_definitions_s": AWAY_DEFS, "seed": SEED,
        "components": comps.to_dict(orient="records"),
        "bic": {int(k): float(v) for k, v in bic.items()},
        "ks": {int(k): float(v) for k, v in ks.items()},
    }, open(args.model, "w"), indent=2)

    # figures
    fig, ax = plt.subplots(figsize=(8, 4))
    grid = np.linspace(x.min(), x.max(), 400)
    ax.hist(x, bins=100, density=True, color="#cccccc", label="human pauses")
    dens = np.exp(gm.score_samples(grid.reshape(-1, 1)))
    ax.plot(grid, dens, "k", lw=2, label=f"mixture (K={k_best})")
    for i, row in comps.iterrows():
        j = order[i]
        part = gm.weights_[j] * stats.norm.pdf(grid, gm.means_[j, 0], np.sqrt(gm.covariances_[j, 0, 0]))
        state = "away (hours)" if row.away_hours else "away (3+ min)" if row.away_3min else "present"
        color = {"present": "#1f77b4", "away (3+ min)": "#ff7f0e", "away (hours)": "#d62728"}[state]
        ax.plot(grid, part, "--", color=color, label=f"{state}: median {row.median_s:.0f}s")
    ax.axvline(np.log(AFK_S), color="gray", ls=":", label="3 min (AFK)")
    ticks = [1, 10, 60, 600, 3600, 36000, 360000]
    ax.set_xticks(np.log(ticks), ["1s", "10s", "1m", "10m", "1h", "10h", "100h"])
    ax.set(xlabel="pause length (log scale)", ylabel="density", title="Log-normal mixture fit to human pauses")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figdir / "away_mixture_fit.png", dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].plot(list(bic.index), bic.values, "o-")
    axes[0].set(xlabel="number of components K", ylabel="BIC (lower is better)", title="Model selection")
    s = np.logspace(0, 6, 300)
    for name, idx in away_idx.items():
        axes[1].plot(s, p_away(gm, idx, s), label=name)
    axes[1].axvline(AFK_S, color="gray", ls=":")
    axes[1].legend()
    axes[1].set(xscale="log", xlabel="pause length (s)", ylabel="P(away)", title="P(away | pause length)")
    fig.tight_layout()
    fig.savefig(figdir / "away_bic_and_p_away.png", dpi=150)

    print(f"\nwrote {args.out}\nwrote {args.model}\nwrote figures to {figdir}")


if __name__ == "__main__":
    main()
