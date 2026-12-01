"""
Synthetic half-hourly demand with the structure the method assumes.

The utility data of the study cannot be distributed, so the examples use
this generator instead. Each series has:

  * a daily level with a slow trend, a random walk and a temperature effect,
  * a within-day profile that depends on the half-hour, the day type and the month,
  * a within-day residual with short memory (AR(2)).

Because the series follows the model, the method does well on it. The
examples show how to run the code; they are not evidence of its accuracy on
real records.
"""
import numpy as np
import pandas as pd

DAILY = 48
HOLIDAYS = ["01-01", "05-01", "12-25"]


def daily_weather(days, rng):
    """Daily mean temperature [deg C], cooling degree-days and precipitation [mm]."""
    day = np.arange(len(days))
    t_mean = 26 + 2.5 * np.sin(2 * np.pi * (day - 40) / 365.25) + rng.normal(0, 0.8, len(day))
    cdd = np.maximum(t_mean - 22, 0)
    precip = rng.gamma(0.6, 4.0, len(day)) * (np.sin(2 * np.pi * (day - 10) / 365.25) > 0)
    return pd.DataFrame({"t_mean": t_mean, "cdd": cdd, "precip_sum": precip},
                        index=pd.Index(days, name="date"))


def demand_series(ts, weather, rng, base_mw=40.0):
    """Half-hourly demand [MW] for the time stamps `ts`."""
    n, nd = len(ts), len(ts) // DAILY
    day = np.arange(nd)
    walk = np.cumsum(rng.normal(0, 0.15, nd))
    level = base_mw + 0.004 * day + walk + 1.2 * weather["cdd"].to_numpy() \
        - 0.05 * weather["precip_sum"].to_numpy()
    slot = np.arange(n) % DAILY
    hour = slot / 2.0
    holiday = np.isin(ts.strftime("%m-%d"), HOLIDAYS)
    daytype = ((ts.dayofweek >= 5) | holiday).astype(int)
    month = ts.month.to_numpy() - 1
    base = 6 * np.sin(2 * np.pi * (hour - 8) / 24) + 4 * np.exp(-((hour - 20) ** 2) / 4)
    prof = base * (1 - 0.25 * daytype) - 3 * daytype + 0.8 * np.cos(2 * np.pi * month / 12)
    e = np.zeros(n)
    w = rng.normal(0, 0.9, n)
    for k in range(2, n):
        e[k] = 1.2 * e[k - 1] - 0.3 * e[k - 2] + w[k]
    return level[np.arange(n) // DAILY] + prof * base_mw / 40.0 + 0.4 * e
