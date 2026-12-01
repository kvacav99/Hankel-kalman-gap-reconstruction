"""
Step 5. Statistics of the benchmark.

Reads a table with one row per hidden block (the trials.csv written by
scripts/03_benchmark.py) and writes:

  summary_by_method.csv   mean, median and interquartile range of the NRMSE
                          of every method at every gap length
  paired_differences.csv  mean difference proposed - competitor in NRMSE
                          points, with 95 % paired bootstrap intervals that
                          resample delivery positions and, if a substation
                          column is present, substations
  equivalence.csv         equivalence test against weekly-profile
                          interpolation: 90 % bootstrap interval of the
                          difference compared with a margin of +-1 point
  coverage.csv            mean coverage of the 95 % intervals of the
                          proposed method (if the column cov95 is present)

How the bootstrap works: blocks of the same position are not independent,
so the statistic is the mean over positions of the per-position mean
difference. Each bootstrap replicate draws positions with replacement
(10 000 replicates, seed 2026). The substation version draws whole
substations and weights each by its number of positions.

Run
---
  python scripts/05_statistics.py                    (reads outputs/benchmark/trials.csv)
  python scripts/05_statistics.py --trials other_run/trials.csv --saits outputs/benchmark/saits/trials_saits.csv

To use the extended SSA rank grid, merge the columns ssa_k2, ssa_k3, ssa_k30
and ssa_k40 of the extra SSA run into trials.csv before running this script
(same position, gap and start).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as CFG                                   # noqa: E402

LABEL = {24: "12 h", 96: "2 d", 336: "7 d", 672: "14 d", 1440: "30 d", 2880: "60 d", 4416: "92 d"}
METHODS = ["conventional_baseline", "profile_interp", "ssa_best", "delay_embedded_blending",
           "slow_only", "proposed", "saits", "profile_weather", "baseline_anchored",
           "profile_anchored", "sameperiod_years"]
B, SEED = 10000, 2026
MARGIN = 1.0


def add_ssa_best(T):
    """SSA with the rank that gives the lowest mean NRMSE at each gap length,
    chosen among all ranks present in the table (columns ssa_k<rank>).
    Choosing the rank after the fact favours this competitor."""
    ks = sorted(int(c[5:]) for c in T.columns if c.startswith("ssa_k") and c[5:].isdigit())
    if not ks:
        return T
    best = {}
    for g, s in T.groupby("gap"):
        cand = [k for k in ks if s[f"ssa_k{k}"].notna().all()]
        if cand:
            best[g] = min(cand, key=lambda k: s[f"ssa_k{k}"].mean())
    T["ssa_best"] = [r[f"ssa_k{best[r.gap]}"] if r.gap in best else np.nan for _, r in T.iterrows()]
    return T


def boot_diff(T, gap, comp, ref="proposed", level=0.95, group_col=None):
    """Paired bootstrap of the mean over positions of (ref - comp).
    With group_col, whole groups (e.g. substations) are resampled."""
    s = T[T.gap == gap][["position", ref, comp] + ([group_col] if group_col else [])].dropna()
    if s.empty:
        return None
    pm = s.groupby("position")[[ref, comp]].mean()
    d = pm[ref] - pm[comp]
    rng = np.random.default_rng(SEED)
    q = ((1 - level) / 2, 1 - (1 - level) / 2)
    if group_col is None:
        v = d.to_numpy()
        stats = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
        n_units = len(v)
    else:
        grp = s.groupby("position")[group_col].first().reindex(d.index)
        S = d.groupby(grp).sum().to_numpy()
        N = d.groupby(grp).size().to_numpy().astype(float)
        idx = rng.integers(0, len(S), (B, len(S)))
        stats = S[idx].sum(1) / N[idx].sum(1)
        n_units = len(S)
    return dict(diff=float(d.mean()), lo=float(np.quantile(stats, q[0])),
                hi=float(np.quantile(stats, q[1])), n_units=n_units, n_trials=len(s))


def main():
    ap = argparse.ArgumentParser(description="Statistics of the benchmark.")
    ap.add_argument("--trials", default=str(CFG.OUT_DIR / "benchmark" / "trials.csv"))
    ap.add_argument("--saits", default=None, help="optional trials_saits.csv to merge")
    ap.add_argument("--out", default=str(CFG.OUT_DIR / "statistics"))
    a = ap.parse_args()
    T = pd.read_csv(a.trials)
    if a.saits:
        S = pd.read_csv(a.saits)[["position", "gap", "start", "saits"]]
        T = T.drop(columns=["saits"], errors="ignore").merge(S, on=["position", "gap", "start"],
                                                             how="left")
    T = add_ssa_best(T)
    M = [m for m in METHODS if m in T.columns]
    group_col = "sub" if "sub" in T.columns else None
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    rows = []
    for g, s in T.groupby("gap"):
        for m in M:
            v = s[m].dropna()
            if v.empty:
                continue
            q1, q3 = np.quantile(v, [0.25, 0.75])
            rows.append(dict(gap=LABEL.get(g, g), method=m, n=len(v), mean=v.mean(),
                             median=v.median(), q25=q1, q75=q3))
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "summary_by_method.csv", index=False)

    rows = []
    for g in sorted(T.gap.unique()):
        for c in M:
            if c == "proposed":
                continue
            r = boot_diff(T, g, c)
            if r is None:
                continue
            row = dict(gap=LABEL.get(g, g), competitor=c, n_trials=r["n_trials"],
                       n_positions=r["n_units"], diff=r["diff"], ci95_lo=r["lo"], ci95_hi=r["hi"])
            if group_col:
                rs = boot_diff(T, g, c, group_col=group_col)
                row.update(n_groups=rs["n_units"], ci95_group_lo=rs["lo"], ci95_group_hi=rs["hi"])
            rows.append(row)
    diffs = pd.DataFrame(rows)
    diffs.to_csv(out / "paired_differences.csv", index=False)

    rows = []
    for g in sorted(T.gap.unique()):
        r = boot_diff(T, g, "profile_interp", level=0.90)
        if r is None:
            continue
        if -MARGIN <= r["lo"] and r["hi"] <= MARGIN:
            verdict = "equivalent"
        elif r["lo"] > MARGIN or r["hi"] < -MARGIN:
            verdict = "not equivalent"
        else:
            verdict = "inconclusive"
        rows.append(dict(gap=LABEL.get(g, g), diff=r["diff"], ci90_lo=r["lo"], ci90_hi=r["hi"],
                         margin=MARGIN, conclusion=verdict))
    pd.DataFrame(rows).to_csv(out / "equivalence.csv", index=False)

    if "cov95" in T.columns:
        cov = T.groupby("gap")["cov95"].mean().rename(index=LABEL).reset_index()
        cov.to_csv(out / "coverage.csv", index=False)

    pd.set_option("display.width", 140)
    wide = summ.pivot(index="method", columns="gap", values="mean")
    wide = wide[[LABEL[g] for g in sorted(T.gap.unique()) if LABEL.get(g) in wide.columns]]
    print("Mean NRMSE [%] by method and gap length\n")
    print(wide.round(2).to_string())
    print("\nProposed minus weekly-profile interpolation [points], 95 % interval over positions\n")
    print(diffs[diffs.competitor == "profile_interp"][["gap", "diff", "ci95_lo", "ci95_hi"]]
          .round(2).to_string(index=False))
    print(f"\nTables written to {out}")


if __name__ == "__main__":
    main()
