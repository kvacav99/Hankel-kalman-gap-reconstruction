"""
Quick example: reconstruct hidden blocks of a synthetic series.

The script builds two years of synthetic half-hourly demand with one missing
month, hides a 30-day block and a 2-day block, reconstructs them with the
proposed method and compares the result with the true values and with
weekly-profile interpolation.

Run from the repository folder:
  python examples/quick_example.py
It takes a few seconds and saves examples/quick_example.png.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "examples"))
from gapfill import reconstruct_gap                    # noqa: E402
from gapfill.baselines import profile_interp           # noqa: E402
from synthetic_data import DAILY, HOLIDAYS, daily_weather, demand_series   # noqa: E402


def nrmse(pred, true, scale):
    """Root-mean-square error divided by the mean absolute demand, in %."""
    return 100 * np.sqrt(np.mean((pred - true) ** 2)) / scale


def main():
    rng = np.random.default_rng(2026)
    ts = pd.date_range("2021-01-01", "2022-12-31 23:30", freq="30min")
    weather = daily_weather(pd.date_range("2021-01-01", "2022-12-31", freq="D"), rng)
    y_true = demand_series(ts, weather, rng)
    theta = weather[["t_mean", "cdd", "precip_sum"]].to_numpy()

    # one whole month is missing, as in the records of the study
    y_obs = y_true.copy()
    y_obs[(ts >= "2022-03-01") & (ts < "2022-04-01")] = np.nan
    scale = np.nanmean(np.abs(y_obs))

    blocks = {"30 d": ("2021-09-10", 30), "2 d": ("2022-06-14", 2)}
    results = {}
    for name, (start, days) in blocks.items():
        s0 = int(np.searchsorted(ts, pd.Timestamp(start)))
        e0 = s0 + days * DAILY - 1
        y = y_obs.copy()
        y[s0:e0 + 1] = np.nan                                     # hide the block
        pred, sd, slow = reconstruct_gap(y, ts, theta, s0, e0, holidays=HOLIDAYS)
        ok = np.isfinite(y)
        prof = profile_interp(np.nan_to_num(y), ok, ts, s0, e0)
        true = y_true[s0:e0 + 1]
        cover = 100 * np.mean(np.abs(true - pred) <= 1.96 * sd)
        results[name] = dict(s0=s0, e0=e0, pred=pred, sd=sd, prof=prof)
        print(f"{name:>5}: NRMSE proposed {nrmse(pred, true, scale):5.2f} %, "
              f"weekly profile {nrmse(prof, true, scale):5.2f} %, "
              f"coverage of the 95 % band {cover:5.1f} %")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(2, 1, figsize=(9, 6))
    for ax, (name, r) in zip(axes, results.items()):
        a, b = r["s0"] - 3 * DAILY, r["e0"] + 1 + 3 * DAILY
        tg = ts[r["s0"]:r["e0"] + 1]
        ax.plot(ts[a:b], y_true[a:b], color="0.6", lw=0.8, label="true")
        ax.plot(tg, r["prof"], color="tab:orange", lw=0.8, label="weekly profile")
        ax.plot(tg, r["pred"], color="tab:blue", lw=0.9, label="proposed")
        ax.fill_between(tg, r["pred"] - 1.96 * r["sd"], r["pred"] + 1.96 * r["sd"],
                        color="tab:blue", alpha=0.15, lw=0, label="95 % band")
        ax.set_title(f"Hidden block of {name} (synthetic data)", fontsize=9)
        ax.set_ylabel("MW")
    axes[0].legend(fontsize=7, ncol=4)
    fig.autofmt_xdate(); fig.tight_layout()
    out = ROOT / "examples" / "quick_example.png"
    fig.savefig(out, dpi=150)
    print("figure saved:", out)


if __name__ == "__main__":
    main()
