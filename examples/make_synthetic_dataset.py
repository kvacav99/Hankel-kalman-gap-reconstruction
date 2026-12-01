"""
Write a small synthetic data set in the format produced by step 1, so that
the benchmark (step 3) and the statistics (step 5) can be run without the
utility data.

It creates, in DEMAND_OUT_DIR (default ./outputs):
  positions/demo__P1.csv ... demo__P4.csv   four synthetic delivery positions
  position_inventory.csv                     list of the positions
  exog/demo.csv                              daily weather of the region "demo"

Each position has three years of half-hourly demand and two common missing
months, as in the records of the study.

Run from the repository folder:
  python examples/make_synthetic_dataset.py
  python scripts/03_benchmark.py --gaps 96 1440 --workers 4
  python scripts/05_statistics.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "examples"))
import config as CFG                                                        # noqa: E402
from gapfill.core import robust_flags                                       # noqa: E402
from synthetic_data import DAILY, daily_weather, demand_series              # noqa: E402

N_POSITIONS = 4


def main():
    CFG.ensure_dirs()
    rng = np.random.default_rng(7)
    ts = pd.date_range("2020-01-01", "2022-12-31 23:30", freq="30min")
    days = pd.date_range("2020-01-01", "2022-12-31", freq="D")
    weather = daily_weather(days, rng)
    weather.to_csv(CFG.OUT_DIR / "exog" / "demo.csv")
    common = ((ts >= "2020-11-01") & (ts < "2020-12-01")) | ((ts >= "2022-05-01") & (ts < "2022-06-01"))
    slot = np.arange(len(ts)) % DAILY
    inv = []
    for p in range(1, N_POSITIONS + 1):
        y = demand_series(ts, weather, rng, base_mw=rng.uniform(10, 80))
        y[common] = np.nan
        obs = np.isfinite(y)
        ok, _ = robust_flags(np.nan_to_num(y), obs, slot, mad_k=CFG.MAD_THRESHOLD)
        uid = f"demo__P{p}"
        pd.DataFrame({"timestamp": ts, "power_mw": y, "is_observed_raw": obs.astype(int),
                      "is_reliable": ok.astype(int), "intraday_slot": slot}
                     ).to_csv(CFG.OUT_DIR / "positions" / f"{uid}.csv", index=False)
        inv.append(dict(position=uid, is_aggregate=False,
                        missing_pct_full=round(100 * (1 - ok.mean()), 2),
                        mean_mw=round(float(np.nanmean(y)), 2)))
    pd.DataFrame(inv).to_csv(CFG.OUT_DIR / "position_inventory.csv", index=False)
    print(pd.DataFrame(inv).to_string(index=False))
    print("synthetic data set written to", CFG.OUT_DIR)


if __name__ == "__main__":
    main()
