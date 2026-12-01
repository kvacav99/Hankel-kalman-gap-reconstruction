"""
Step 6. Plot the mean NRMSE of each method against the gap length.

Reads the trials table (same input as scripts/05_statistics.py) and saves
nrmse_vs_gap.png with the mean over blocks and a 95 % bootstrap interval
that resamples delivery positions.

Run
---
  python scripts/06_plot_results.py                  (reads outputs/benchmark/trials.csv)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as CFG                                   # noqa: E402

HOURS = {24: 12, 96: 48, 336: 168, 672: 336, 1440: 720, 2880: 1440, 4416: 2208}
SHOW = {"proposed": "Proposed", "slow_only": "Slow channel only",
        "profile_interp": "Weekly-profile interpolation", "delay_embedded_blending":
        "Delay-embedded blending", "ssa_best": "SSA imputation (best rank)", "saits": "SAITS",
        "profile_anchored": "Weekly profile, edge-anchored"}


def ci_positions(s, col, B=10000, seed=2026):
    """95 % interval of the mean over blocks, resampling positions."""
    g = s.groupby("position")[col]
    S, N = g.sum().to_numpy(), g.size().to_numpy().astype(float)
    idx = np.random.default_rng(seed).integers(0, len(S), (B, len(S)))
    st = S[idx].sum(1) / N[idx].sum(1)
    return np.quantile(st, [0.025, 0.975])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", default=str(CFG.OUT_DIR / "benchmark" / "trials.csv"))
    ap.add_argument("--out", default="nrmse_vs_gap.png")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T = pd.read_csv(a.trials)
    ks = [c for c in T.columns if c.startswith("ssa_k") and c[5:].isdigit()]
    if ks:                              # best SSA rank per gap length, among all ranks
        best = {g: min(ks, key=lambda c: s[c].mean()) for g, s in T.groupby("gap")}
        T["ssa_best"] = [r[best[r.gap]] for _, r in T.iterrows()]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for m, lab in SHOW.items():
        if m not in T.columns:
            continue
        xs, ys, lo, hi = [], [], [], []
        for g, s in T.groupby("gap"):
            s = s[["position", m]].dropna()
            if s.empty:
                continue
            a_, b_ = ci_positions(s, m)
            xs.append(HOURS.get(g, g / 2)); ys.append(s[m].mean()); lo.append(a_); hi.append(b_)
        ys, lo, hi = np.array(ys), np.array(lo), np.array(hi)
        ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], marker="o", ms=4, capsize=2, lw=1, label=lab)
    ax.set_xscale("log")
    ax.set_xticks(list(HOURS.values()))
    ax.set_xticklabels(["12 h", "2 d", "7 d", "14 d", "30 d", "60 d", "92 d"])
    ax.set_xlabel("Gap length"); ax.set_ylabel("Mean NRMSE [%]")
    ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(a.out, dpi=150)
    print("figure saved:", a.out)


if __name__ == "__main__":
    main()
