"""
Step 2. Download the daily weather regressors (ERA5 reanalysis through Open-Meteo).

Inside a long gap the demand was not recorded, but the weather was. The
reanalysis has no gaps, so it gives information exactly where the demand
record has none. It is the only external input of the method.

Source: Open-Meteo historical archive API (ERA5, free, no key needed).
The coordinates and time zone of each region are read from regions.json.

Output: outputs/exog/<region>.csv, one row per day with the columns
        t_mean, t_max, t_min [deg C], cdd (cooling degree-days, base in
        config.py), hum_mean [%], precip_sum [mm], day-of-week dummies,
        holiday flag and annual harmonics. The method uses t_mean, cdd and
        precip_sum (config.THETA_COLUMNS).

Run (needs internet access):
  python scripts/02_download_weather.py

Without internet, or without weather data, set USE_EXOGENOUS = False in
config.py: the slow channel then runs without weather (ablation A1).
"""
from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as CFG                                   # noqa: E402

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"


def fetch_open_meteo(lat, lon, start, end, variables, retries=3, tz="UTC"):
    """Hourly reanalysis for one point and period, as returned by the API."""
    q = urllib.parse.urlencode({
        "latitude": lat, "longitude": lon,
        "start_date": start, "end_date": end,
        "hourly": ",".join(variables),
        "timezone": tz,
    })
    url = f"{ARCHIVE}?{q}"
    last = None
    for k in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.loads(r.read().decode())
        except Exception as e:                      # pragma: no cover
            last = e; time.sleep(5 * (k + 1))
    raise SystemExit("Could not download the weather data.\n  reason: %s\n  URL: %s\n"
                     "Check the connection, or set USE_EXOGENOUS = False in config.py."
                     % (last, url))


def build_daily_features(js, holidays_fixed, cdd_base):
    """Daily regressors from the hourly reanalysis."""
    df = pd.DataFrame(js["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    df = df.set_index("time")
    day = df.index.floor("D")

    out = pd.DataFrame(index=pd.Index(sorted(set(day)), name="date"))
    t = df["temperature_2m"]
    out["t_mean"] = t.groupby(day).mean()
    out["t_max"] = t.groupby(day).max()
    out["t_min"] = t.groupby(day).min()
    out["cdd"] = (t - cdd_base).clip(lower=0).groupby(day).mean()
    if "relative_humidity_2m" in df:
        out["hum_mean"] = df["relative_humidity_2m"].groupby(day).mean()
    if "precipitation" in df:
        out["precip_sum"] = df["precipitation"].groupby(day).sum()

    idx = out.index
    for i in range(7):
        out[f"dow_{i}"] = (idx.dayofweek == i).astype(float)
    out["holiday"] = np.isin(idx.strftime("%m-%d"), holidays_fixed).astype(float)
    doy = idx.dayofyear.to_numpy()
    for k in (1, 2):
        out[f"doy_sin_{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        out[f"doy_cos_{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    return out


def main():
    CFG.ensure_dirs()
    d = CFG.OUT_DIR / "exog"
    # The period comes from the ingested series, so the reanalysis covers
    # exactly the period of the data.
    pos = sorted((CFG.OUT_DIR / "positions").glob("*.csv"))
    if not pos:
        raise SystemExit("No series in %s. Run scripts/01_ingest_positions.py first."
                         % (CFG.OUT_DIR / "positions"))
    span = {}
    for f in pos:
        reg = f.stem.split("__")[0]
        t = pd.read_csv(f, usecols=["timestamp"], parse_dates=["timestamp"])["timestamp"]
        lo, hi = t.min(), t.max()
        if reg in span:
            lo, hi = min(lo, span[reg][0]), max(hi, span[reg][1])
        span[reg] = (lo, hi)

    for region, meta in CFG.REGIONS.items():
        if region not in span:
            print("[%s] no ingested series, skipped" % region)
            continue
        start = span[region][0].strftime("%Y-%m-%d")
        end = span[region][1].strftime("%Y-%m-%d")
        print(f"[{region}] downloading {start} -> {end} ...")
        js = fetch_open_meteo(meta["lat"], meta["lon"], start, end, CFG.WEATHER_VARS,
                              tz=meta.get("timezone", "UTC"))
        feats = build_daily_features(js, CFG.HOLIDAYS_FIXED, CFG.CDD_BASE_C)
        feats.to_csv(d / (region + ".csv"))
        print("[%s] %d days, %d regressors -> %s" % (region, len(feats), feats.shape[1],
                                                     d / (region + ".csv")))
        if feats.isna().any().any():
            raise SystemExit("[%s] the downloaded reanalysis has gaps" % region)


if __name__ == "__main__":
    main()
