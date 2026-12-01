"""
Competing methods used in the benchmark.

  (b)   profile_interp       weekly profile of the four weeks before and after
                             the gap, blended with a linear ramp
  (c)   ssa_impute           iterative singular spectrum analysis (SSA) imputation
  (g)   profile_weather      weekly profile with the weather adjustment of the
                             slow channel
  (h-a) baseline_anchored    trend + profile baseline anchored to the gap edges
  (h-b) profile_anchored     weekly profile anchored to the gap edges
  (i)   sameperiod_years     same slot and date of the other years, anchored

The trend + profile baseline (a) and the delay-embedded blending competitor
(d) are in core.py. The deep-learning competitor SAITS (j) is in
scripts/04_saits.py.

Every function uses only samples with ok == True.
"""
import numpy as np
import pandas as pd

from .core import DAILY, blending_weights

WEEKS4 = 4 * 7 * DAILY
SHIFT_YEAR = 364 * DAILY        # one "year" aligned on the day of the week
EDGE_N = 48                     # reliable samples on each side used to anchor (h-a, h-b)


# ------------------------------------------------------------ (b) weekly profile
def profile_interp(y, ok, ts, s0, e0, weeks=4):
    """Weekly profile (day of week x half-hour slot) estimated on the `weeks`
    weeks before the gap and on the `weeks` weeks after it, blended across
    the gap with a linear ramp."""
    W = weeks * 7 * DAILY
    dow = ts.dayofweek.to_numpy(); slot = (ts.hour * 2 + ts.minute // 30).to_numpy()
    cell = dow * DAILY + slot

    def prof(a, b):
        sel = np.zeros(len(y), bool); sel[max(0, a):min(len(y), b)] = True
        sel &= ok
        df = pd.DataFrame({"c": cell[sel], "y": y[sel], "s": slot[sel]})
        pc = df.groupby("c").y.mean(); ps = df.groupby("s").y.mean()
        cg = cell[s0:e0 + 1]; sg = slot[s0:e0 + 1]
        v = pc.reindex(cg).to_numpy()
        return np.where(np.isfinite(v), v, ps.reindex(sg).to_numpy())

    before = prof(s0 - W, s0); after = prof(e0 + 1, e0 + 1 + W)
    g = e0 - s0 + 1
    wgt = 1.0 - np.arange(1, g + 1) / (g + 1.0)
    out = wgt * before + (1 - wgt) * after
    return np.where(np.isfinite(out), out, np.nanmean(y[ok]))


def _cells(ts):
    dow = ts.dayofweek.to_numpy(); slot = (ts.hour * 2 + ts.minute // 30).to_numpy()
    return dow * DAILY + slot, slot


def weekly_profile_at(y, ok, ts, a, b, idx):
    """Weekly profile estimated with the reliable samples of [a, b) and
    evaluated at the indices `idx`. Empty cells take the slot mean. It is the
    same estimator as in profile_interp."""
    cell, slot = _cells(ts)
    sel = np.zeros(len(y), bool); sel[max(0, a):min(len(y), b)] = True
    sel &= ok
    df = pd.DataFrame({"c": cell[sel], "y": y[sel], "s": slot[sel]})
    pc = df.groupby("c").y.mean(); ps = df.groupby("s").y.mean()
    v = pc.reindex(cell[idx]).to_numpy()
    return np.where(np.isfinite(v), v, ps.reindex(slot[idx]).to_numpy())


# ------------------------------------------------------------ (c) SSA imputation
def ssa_impute(x, miss, init, M=7 * DAILY, k=20, maxit=150, tol=1e-3):
    """Iterative low-rank imputation of the trajectory (Hankel) matrix, in the
    style of Kondrashov and Ghil (2006).

    The missing values start at `init`. At each iteration the Hankel matrix
    with window M is approximated by its first k singular components, the
    anti-diagonals are averaged, and only the missing values are replaced.
    The loop stops when the largest change is below `tol`.
    Returns (completed series, number of iterations).
    """
    z = x.astype(float).copy()
    mean = float(np.mean(z[~miss])); sd = float(np.std(z[~miss])) or 1.0
    z = (z - mean) / sd
    z[miss] = (init[miss] - mean) / sd
    n = len(z); K = n - M + 1
    w = np.minimum(np.minimum(np.arange(1, n + 1), M), np.minimum(K, np.arange(n, 0, -1)))
    nfft = 1 << int(np.ceil(np.log2(n + M)))
    it = 0
    ii = np.arange(M)
    for it in range(1, maxit + 1):
        # Lag-covariance matrix C = X X' (X: M x K trajectory matrix), computed
        # exactly from cumulative sums of lagged products, without forming X.
        C = np.empty((M, M))
        for lag in range(M):
            cs = np.concatenate([[0.0], np.cumsum(z[:n - lag] * z[lag:])])
            i = ii[:M - lag]
            v = cs[i + K] - cs[i]
            C[i, i + lag] = v; C[i + lag, i] = v
        vals, vecs = np.linalg.eigh(C)
        U = vecs[:, ::-1][:, :k]
        FU = np.fft.rfft(U.T, nfft)
        Y = np.fft.irfft(np.fft.rfft(z, nfft)[None, :] * np.conj(FU), nfft)[:, :K]   # U' X
        rc = np.fft.irfft(np.sum(FU * np.fft.rfft(Y, nfft), axis=0), nfft)[:n]
        rc = rc / w
        delta = float(np.max(np.abs(rc[miss] - z[miss])))
        z[miss] = rc[miss]
        if delta < tol:
            break
    return z * sd + mean, it


# ------------------------------------------------------------ (g) weekly profile + weather
def profile_weather(prof_gap, fit_daily, ok, dayidx, s0, e0):
    """Weekly profile plus a daily weather adjustment.

    `fit_daily` is the weather part of the level estimated by the slow
    channel (info["fit"]), one value per day. The adjustment of day d of the
    gap is fit_d minus the mean of fit over the days with data in the four
    weeks before and after the gap; it is added to every sample of that day.
    """
    n = len(ok)
    win = np.zeros(n, bool)
    win[max(0, s0 - WEEKS4):s0] = True; win[e0 + 1:min(n, e0 + 1 + WEEKS4)] = True
    days = np.unique(dayidx[win & ok])
    ref = float(np.mean(fit_daily[days])) if len(days) else 0.0
    return prof_gap + (fit_daily[dayidx[s0:e0 + 1]] - ref)


# ------------------------------------------------------------ (h) edge anchoring
def _edge_idx(ok, s0, e0, k):
    left = np.flatnonzero(ok[:s0])[-k:]
    right = e0 + 1 + np.flatnonzero(ok[e0 + 1:])[:k]
    return left, right


def anchor(pred_gap, off_left, off_right):
    """Add a level correction that goes linearly from off_left to off_right."""
    w = blending_weights(len(pred_gap))
    return pred_gap + w * off_left + (1 - w) * off_right


def baseline_anchored(b1_full, y, ok, s0, e0):
    """(h-a) Trend + profile baseline with a level correction; each offset
    is the mean of y - prediction on the 48 reliable samples next to the gap."""
    li, ri = _edge_idx(ok, s0, e0, EDGE_N)
    return anchor(b1_full[s0:e0 + 1], float(np.mean(y[li] - b1_full[li])),
                  float(np.mean(y[ri] - b1_full[ri])))


def profile_anchored(prof_gap, y, ok, ts, s0, e0):
    """(h-b) Weekly profile with the same correction. On the left the profile
    of the four weeks before the gap is used, on the right that of the four
    weeks after it, each evaluated on the 48 reliable samples of its edge."""
    li, ri = _edge_idx(ok, s0, e0, EDGE_N)
    pl = weekly_profile_at(y, ok, ts, s0 - WEEKS4, s0, li)
    pr = weekly_profile_at(y, ok, ts, e0 + 1, e0 + 1 + WEEKS4, ri)
    return anchor(prof_gap, float(np.mean(y[li] - pl)), float(np.mean(y[ri] - pr)))


# ------------------------------------------------------------ (i) same period of other years
def sameperiod_at(y, ok, idx):
    """Mean of y at idx + j * 364 days (j != 0) over the years with a reliable
    sample. Returns (mean, number of years used)."""
    n = len(y)
    jmax = n // SHIFT_YEAR + 1
    acc = np.zeros(len(idx)); cnt = np.zeros(len(idx))
    for j in range(-jmax, jmax + 1):
        if j == 0:
            continue
        k = idx + j * SHIFT_YEAR
        v = (k >= 0) & (k < n)
        kk = np.where(v, k, 0)
        v &= ok[kk]
        acc += np.where(v, y[kk], 0.0); cnt += v
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan), cnt


def sameperiod_years(y, ok, s0, e0, fallback_gap):
    """(i) For each sample of the gap, mean of the same slot on the same date
    of the other years (shifts of 364 days), anchored to the local level with
    the mean of y - prediction on the reliable samples of the four weeks
    before and after the gap. Samples without any year available take
    `fallback_gap` (the weekly profile).
    Returns (prediction, number of samples that used the fallback)."""
    n = len(y)
    g_idx = np.arange(s0, e0 + 1)
    pg, _ = sameperiod_at(y, ok, g_idx)
    li = np.arange(max(0, s0 - WEEKS4), s0); li = li[ok[li]]
    ri = np.arange(e0 + 1, min(n, e0 + 1 + WEEKS4)); ri = ri[ok[ri]]
    pl, _ = sameperiod_at(y, ok, li); pr, _ = sameperiod_at(y, ok, ri)
    ol = float(np.nanmean(y[li] - pl)) if np.isfinite(pl).any() else 0.0
    orr = float(np.nanmean(y[ri] - pr)) if np.isfinite(pr).any() else 0.0
    nfb = int(np.sum(~np.isfinite(pg)))
    out = anchor(np.where(np.isfinite(pg), pg, np.nan), ol, orr)
    return np.where(np.isfinite(out), out, fallback_gap), nfb
