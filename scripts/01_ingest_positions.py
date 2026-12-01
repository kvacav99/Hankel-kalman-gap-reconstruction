"""
Step 1. Read the demand files and write one clean series per delivery position.

Input
-----
One CSV file per delivery position in DEMAND_DATA_DIR (default ./data), named

    <region>__<position>.csv        for example  north__P1.csv

with two columns:

    timestamp   date and time of the sample (any format pandas can read)
    power_mw    demand [MW]; empty or missing rows are treated as gaps

<region> must be one of the keys of regions.json (see
templates/regions.example.json); it tells step 2 which weather series to use.

Output (in DEMAND_OUT_DIR, default ./outputs)
------
  positions/<region>__<position>.csv   the series on a regular half-hourly grid:
        timestamp        regular time stamps
        power_mw         demand [MW], empty where missing
        is_observed_raw  1 if a value was recorded
        is_reliable      1 if the value passes the screening (mask m_k)
        intraday_slot    half-hour slot of the day, 0..47
  position_inventory.csv  coverage, period and magnitude of every series
  common_gap_blocks.csv   gaps in which no position reports ("common gaps")

Run
---
  python scripts/01_ingest_positions.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as CFG                                   # noqa: E402
from gapfill.core import robust_flags, DAILY           # noqa: E402

FREQ = "%dmin" % CFG.SAMPLING_MINUTES


def read_position(path):
    """Read one file and place it on a regular grid. Repeated time stamps
    keep their median, which is robust to a single bad value."""
    d = pd.read_csv(path)
    missing = {"timestamp", "power_mw"} - set(d.columns)
    if missing:
        raise SystemExit("%s: missing columns %s" % (path.name, sorted(missing)))
    ts = pd.to_datetime(d["timestamp"], errors="coerce")
    v = pd.to_numeric(d["power_mw"], errors="coerce")
    s = pd.DataFrame({"ts": ts, "v": v}).dropna(subset=["ts"]).groupby("ts")["v"].median()
    grid = pd.date_range(s.index.min().floor("D"), s.index.max().ceil("D") - pd.Timedelta(FREQ),
                         freq=FREQ)
    return s.reindex(grid)


def gap_blocks(mask_bad, index):
    """Runs of consecutive missing samples."""
    rows, i, n = [], 0, len(mask_bad)
    while i < n:
        if not mask_bad[i]:
            i += 1
            continue
        s = i
        while i + 1 < n and mask_bad[i + 1]:
            i += 1
        rows.append(dict(start=str(index[s]), end=str(index[i]),
                         length_days=(i - s + 1) / DAILY))
        i += 1
    return pd.DataFrame(rows)


def main():
    CFG.ensure_dirs()
    pos_dir = CFG.OUT_DIR / "positions"
    for f in pos_dir.glob("*.csv"):
        f.unlink()                      # do not mix outputs of earlier runs
    files = sorted(CFG.DATA_DIR.glob("*__*.csv"))
    if not files:
        raise SystemExit("No files named <region>__<position>.csv in %s" % CFG.DATA_DIR)

    inventory, masks = [], {}
    for path in files:
        uid = path.stem
        region = uid.split("__")[0]
        if CFG.REGIONS and region not in CFG.REGIONS:
            print("warning: region '%s' of %s is not in regions.json" % (region, path.name))
        s = read_position(path)
        y = s.to_numpy(float)
        slot = ((s.index.hour * 60 + s.index.minute) // CFG.SAMPLING_MINUTES).to_numpy()
        obs = np.isfinite(y)
        ok, flags = robust_flags(y, obs, slot, mad_k=CFG.MAD_THRESHOLD)
        if ok.sum() < 200:
            print("skipped %s: fewer than 200 reliable samples" % path.name)
            continue
        pd.DataFrame({"timestamp": s.index, "power_mw": y, "is_observed_raw": obs.astype(int),
                      "is_reliable": ok.astype(int), "intraday_slot": slot}
                     ).to_csv(pos_dir / (uid + ".csv"), index=False)
        masks[uid] = pd.Series(ok, index=s.index)
        inventory.append(dict(position=uid, is_aggregate=False,
                              first=str(s.index[ok][0].date()), last=str(s.index[ok][-1].date()),
                              n_grid=len(y), n_reliable=int(ok.sum()),
                              missing_pct_full=round(100 * (1 - ok.mean()), 2),
                              mean_mw=round(float(np.mean(y[ok])), 3),
                              peak_mw=round(float(np.max(y[ok])), 3), **flags))
        print("%-30s %6.2f %% missing" % (uid, inventory[-1]["missing_pct_full"]))

    inv = pd.DataFrame(inventory).sort_values("missing_pct_full")
    inv.to_csv(CFG.OUT_DIR / "position_inventory.csv", index=False)

    # Common gaps: instants at which no position reports.
    M = pd.DataFrame(masks).fillna(False).astype(bool).sort_index()
    common = ~M.any(axis=1).to_numpy()
    blocks = gap_blocks(common, M.index)
    blocks.to_csv(CFG.OUT_DIR / "common_gap_blocks.csv", index=False)
    print("\n%d positions written to %s; %d common gaps" % (len(inv), pos_dir, len(blocks)))


if __name__ == "__main__":
    main()
