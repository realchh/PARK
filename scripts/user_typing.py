"""Typing model -> when the user starts typing each message.

We know when each message was sent and how long it is, but not when the user started typing it.
We estimate that in three steps.

1. Typed or pasted? Message lengths form two groups: short ones (typed by hand) and long ones
   (with pasted text, code or logs). A 2-group Gaussian mixture on log(length) gives each message
   a chance of being pasted (p_pasted); a seeded coin flip with that chance sets `pasted`.
   For a pasted message, only a short typed part counts as typing (its length is drawn from the
   typed group); the paste itself is one keypress.
2. How fast does this user type? mean 51.56 words/min.
   But writing a prompt means thinking while typing, which is slower than copying text, so the
   speed is scaled by 19.0 / 32.5 (Karat et al. 1999: composing vs copying speed).
3. When did typing start? typing time = typed characters / typing speed, and
   typing_start = message sent - typing time (never before the agent finished).
   typing_warning_best_s = how many seconds before the message the typing signal fires (the warning).
   Sometimes the typing time is longer than the whole pause, so the message could not have been
   typed in it. Then there are two possibilities, and the trace cannot tell which:
     - the user typed while the agent was still working -> warning = whole pause
       (typing_warning_best_s, upper bound)
     - the user pasted it -> warning = Cmd+V + Enter, about 1.95 s (keystroke-level model:
       1.35 s to get ready + 3 keys x 0.2 s) (typing_warning_worst_s, lower bound)
   Both are kept, so results can be reported for the best and worst case.

Only message pauses get a typing time. Question prompts are answered by picking an option, so
they get none (conservative: no early warning).

Input:  data/pauses_away.parquet   (Step 3)
Output: data/pauses_typing.parquet, data/typing_model.json, figures/typing_model.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent  # project folder, so scripts run from anywhere

TRANSCRIPTION_WPM_MEAN = 51.56  # Dhakal et al. 2018, Table 3
TRANSCRIPTION_WPM_SD = 20.20
COMPOSITION_RATIO = 19.0 / 32.5  # Karat et al. 1999
CHARS_PER_WORD = 5
PASTE_LEAD_S = 1.35 + 3 * 0.20  # KLM: mental preparation + Cmd, V, Enter
SEED = 0


def lognormal_params(mean, sd):
    """mu, sigma of a log-normal with the given mean and standard deviation."""
    sigma2 = np.log(1 + (sd / mean) ** 2)
    return np.log(mean) - sigma2 / 2, np.sqrt(sigma2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default=ROOT / "data/pauses_away.parquet")
    ap.add_argument("--out", default=ROOT / "data/pauses_typing.parquet")
    ap.add_argument("--model", default=ROOT / "data/typing_model.json")
    ap.add_argument("--figdir", default=ROOT / "figures")
    args = ap.parse_args()
    figdir = Path(args.figdir)
    rng = np.random.default_rng(SEED)

    df = pd.read_parquet(args.inp)
    msg = df.is_human & (df.pause_kind == "message") & (df.user_message_chars > 0)
    chars = df.loc[msg, "user_message_chars"].values.astype(float)
    logc = np.log(chars)

    # 1. typed vs pasted
    bic = {k: GaussianMixture(k, n_init=3, random_state=SEED).fit(logc.reshape(-1, 1)).bic(logc.reshape(-1, 1))
           for k in (1, 2, 3)}
    gm = GaussianMixture(2, n_init=5, random_state=SEED).fit(logc.reshape(-1, 1))
    typed_c, pasted_c = np.argsort(gm.means_.ravel())
    mu_t, sd_t = gm.means_[typed_c, 0], np.sqrt(gm.covariances_[typed_c, 0, 0])
    p_pasted = gm.predict_proba(logc.reshape(-1, 1))[:, pasted_c]
    pasted = rng.random(len(chars)) < p_pasted
    typed_chars = chars.copy()
    typed_chars[pasted] = np.minimum(chars[pasted], np.exp(rng.normal(mu_t, sd_t, pasted.sum())))
    typed_chars = np.maximum(np.round(typed_chars), 1)

    # 2. composition speed per user
    mu_w, sd_w = lognormal_params(TRANSCRIPTION_WPM_MEAN, TRANSCRIPTION_WPM_SD)
    users = np.sort(df.user_id.unique())
    wpm = dict(zip(users, np.exp(rng.normal(mu_w, sd_w, len(users))) * COMPOSITION_RATIO))
    user_wpm = df.loc[msg, "user_id"].map(wpm).values
    chars_per_s = user_wpm * CHARS_PER_WORD / 60

    # 3. typing start
    typing_s = typed_chars / chars_per_s
    start = df.loc[msg, "pause_start"].values
    end = df.loc[msg, "pause_end"].values
    typing_start = np.maximum(end - pd.to_timedelta(typing_s, unit="s").values, start)

    for col in ["p_pasted", "typed_chars", "user_wpm", "typing_s", "typing_warning_best_s", "typing_warning_worst_s"]:
        df[col] = np.nan
    df["pasted"] = pd.array([pd.NA] * len(df), dtype="boolean")
    df["typing_start"] = pd.NaT
    df.loc[msg, "p_pasted"] = p_pasted
    df.loc[msg, "pasted"] = pasted
    df.loc[msg, "typed_chars"] = typed_chars
    df.loc[msg, "user_wpm"] = user_wpm
    df.loc[msg, "typing_s"] = typing_s
    df.loc[msg, "typing_start"] = typing_start
    df.loc[msg, "typing_warning_best_s"] = lead = (end - typing_start) / np.timedelta64(1, "s")
    pause_s = df.loc[msg, "pause_s"].values
    df.loc[msg, "typing_warning_worst_s"] = np.where(typing_s >= pause_s, np.minimum(PASTE_LEAD_S, pause_s), lead)
    df.to_parquet(args.out, index=False)

    # report
    m = df[msg]
    print("typed vs pasted — BIC:", {k: round(v) for k, v in bic.items()})
    print(f"  typed component:  weight {gm.weights_[typed_c]:.2f}, median {np.exp(mu_t):.0f} chars")
    print(f"  pasted component: weight {gm.weights_[pasted_c]:.2f}, median {np.exp(gm.means_[pasted_c, 0]):.0f} chars")
    print(f"  drawn pasted: {pasted.mean():.1%}")
    w = np.array(list(wpm.values()))
    print(f"\ncomposition speed over {len(users)} users: mean {w.mean():.1f} WPM, "
          f"range {w.min():.1f}-{w.max():.1f} (population mean {TRANSCRIPTION_WPM_MEAN * COMPOSITION_RATIO:.1f})")
    q = m.typing_warning_best_s.quantile([.1, .25, .5, .75, .9]).round(1)
    print("\ntyping lead time (s) quantiles:", q.to_dict())
    print(f"  share inside the proposal's 2-30 s: {m.typing_warning_best_s.between(2, 30).mean():.1%}")
    print("typing lead time, lower bound (s) quantiles:", m.typing_warning_worst_s.quantile([.1, .25, .5, .75, .9]).round(1).to_dict())
    clipped = m.typing_s >= m.pause_s
    print(f"  typing time >= whole pause (typing starts when agent finishes): {clipped.mean():.1%}")
    print(f"    among typed (not pasted): {clipped[~m.pasted.astype(bool)].mean():.1%}")

    json.dump({
        "typed_vs_pasted": {"bic": {int(k): float(v) for k, v in bic.items()},
                            "typed": {"weight": float(gm.weights_[typed_c]), "mu_log_chars": float(mu_t), "sd_log_chars": float(sd_t)},
                            "pasted": {"weight": float(gm.weights_[pasted_c]), "mu_log_chars": float(gm.means_[pasted_c, 0]),
                                       "sd_log_chars": float(np.sqrt(gm.covariances_[pasted_c, 0, 0]))}},
        "speed": {"transcription_wpm_mean": TRANSCRIPTION_WPM_MEAN, "transcription_wpm_sd": TRANSCRIPTION_WPM_SD,
                  "composition_ratio": COMPOSITION_RATIO, "chars_per_word": CHARS_PER_WORD,
                  "per_user_composition_wpm": {u: float(v) for u, v in wpm.items()}},
        "seed": SEED,
    }, open(args.model, "w"), indent=2)

    # figures
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    grid = np.linspace(logc.min(), logc.max(), 400)
    axes[0].hist(logc, bins=80, density=True, color="#cccccc", label="human messages")
    for c, name, color in [(typed_c, "typed", "#1f77b4"), (pasted_c, "pasted / attached", "#d62728")]:
        pdf = gm.weights_[c] * np.exp(-(grid - gm.means_[c, 0]) ** 2 / (2 * gm.covariances_[c, 0, 0])) \
              / np.sqrt(2 * np.pi * gm.covariances_[c, 0, 0])
        axes[0].plot(grid, pdf, "--", color=color, label=f"{name}: median {np.exp(gm.means_[c, 0]):.0f} chars")
    ticks = [1, 10, 100, 1000, 10000, 100000]
    axes[0].set_xticks(np.log(ticks), [f"{t:,}" for t in ticks])
    axes[0].set(xlabel="message length (chars, log scale)", ylabel="density", title="Typed vs pasted messages")
    axes[0].legend(fontsize=8)
    bins = np.logspace(-1, 4, 80)
    axes[1].hist(m.typing_warning_best_s.clip(lower=0.1), bins=bins, color="#1f77b4")
    axes[1].axvspan(2, 30, color="orange", alpha=.2, label="proposal: uniform 2-30 s")
    axes[1].set(xscale="log", xlabel="typing lead time (s, log scale)", ylabel="messages",
                title="How early the typing signal fires")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(figdir / "typing_model.png", dpi=150)
    print(f"\nwrote {args.out}\nwrote {args.model}\nwrote {figdir / 'typing_model.png'}")


if __name__ == "__main__":
    main()
