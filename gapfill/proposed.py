"""
Proposed method (slow channel + fast channel) and its ablations.

The function most users need is `reconstruct_gap`: it takes a demand series
with a gap and returns the reconstruction and its standard deviation on the
gap. The other functions are the building blocks and the ablation variants
used in the benchmark.

In every function `ok` is the reliability mask. In the benchmark it already
excludes the hidden block, so no function ever uses the values it is
evaluated on.
"""
import numpy as np

from .core import (DAILY, daily_index, daily_level, shape_profile, apply_profile,
                   level_given_profile, slow_channel, normalize_fast, fit_dmd_mosaic,
                   rts_reconstruct, kalman_filter_fast, reliable_segments, blending_weights,
                   calendar_features, robust_flags)

# Default settings (the same values as in config.py)
SLOW_KW = dict(ridge=1.0, delta=0.9, R_grid=(0.05, 0.15, 0.30, 0.60, 1.00),
               Qmu_grid=(0.03, 0.08, 0.15, 0.25, 0.40), q_tau_frac=0.002,
               P00_diag=(1e4, 1e2))


# ------------------------------------------------------------ building blocks
def slow_fit(y, ok, dayidx, slot, dt, mo, Theta, slow_kw, n_iter=2, n_daytypes=2):
    """Slow channel with the alternating profile/level updates.

    Returns (b2, sigma_L, P, info):
      b2       smoothed level + profile, per sample (the "slow-only" estimate),
      sigma_L  standard deviation of the smoothed level, per sample,
      P        profile of the last pass,
      info     dict of the last call to core.slow_channel.
    """
    ndays = int(dayidx.max()) + 1
    Lhat = daily_level(y, ok, dayidx).reindex(range(ndays)).to_numpy()
    for _ in range(n_iter):
        P = shape_profile(y, ok, slot, dt, mo, Lhat[dayidx], n_daytypes=n_daytypes)
        lev = level_given_profile(y, ok, dayidx, P, slot, dt, mo).reindex(range(ndays)).to_numpy()
        Lhat, Lsd, info = slow_channel(lev, exog=Theta, **slow_kw)
    return Lhat[dayidx] + apply_profile(P, slot, dt, mo), Lsd[dayidx], P, info


def fast_rts(b2, lsd, y, ok, s0, e0, win, L, r, min_seg, eps, train_mask=None):
    """Fast channel on the residual y - b2: mosaic Hankel identification,
    Kalman filter and RTS smoother over the window [s0 - win, e0 + win].

    `train_mask` (default: ok) restricts only the identification; the filter
    and the smoother use the reliable samples of the window.
    Returns (prediction, total standard deviation) on the gap [s0, e0].
    """
    n = len(y)
    s2, mu2, sd2 = normalize_fast(y - b2, ok)
    m = fit_dmd_mosaic(s2, ok if train_mask is None else train_mask, L=L, r=r,
                       min_seg=min_seg, eps=eps)
    a, b = max(0, s0 - win), min(n, e0 + 1 + win)
    mh, ms = rts_reconstruct(m, s2[a:b], ok[a:b])
    pred = b2[s0:e0 + 1] + sd2 * mh[s0 - a:e0 + 1 - a] + mu2
    tot = np.sqrt(lsd[s0:e0 + 1] ** 2 + (sd2 * ms[s0 - a:e0 + 1 - a]) ** 2)
    return pred, tot


def reconstruct_gap(y, ts, theta, s0, e0, holidays=(), observed=None, slow_kw=None,
                    n_iter=2, L=48, r=20, min_seg_days=7, window_days=45, mad_k=6.0,
                    eps=1e-9):
    """Reconstruct the samples s0..e0 (inclusive) of a half-hourly series.

    Parameters
    ----------
    y        : array of demand values (NaN where missing), one per half hour,
               starting at 00:00 of the first day.
    ts       : pandas.DatetimeIndex of the same length.
    theta    : array (n_days x p) of daily weather regressors, or None.
    s0, e0   : first and last index of the gap.
    holidays : fixed-date holidays as "MM-DD" strings.
    observed : optional boolean mask of present samples (default: finite y).

    Returns (y_hat, sigma, slow_only) on the gap, where sigma is the standard
    deviation of the reconstruction and slow_only the slow-channel estimate.
    """
    y = np.asarray(y, float)
    n = len(y)
    obs = np.isfinite(y) if observed is None else np.asarray(observed, bool)
    obs = obs.copy(); obs[s0:e0 + 1] = False
    slot = np.arange(n) % DAILY
    dayidx = daily_index(n)
    dt, mo = calendar_features(ts, holidays)
    ok, _ = robust_flags(np.nan_to_num(y), obs, slot, mad_k=mad_k)
    yy = np.nan_to_num(y)
    b2, lsd, _, _ = slow_fit(yy, ok, dayidx, slot, dt, mo, theta,
                             SLOW_KW if slow_kw is None else slow_kw, n_iter)
    pred, sd = fast_rts(b2, lsd, yy, ok, s0, e0, window_days * DAILY, L, r,
                        min_seg_days * DAILY, eps)
    return pred, sd, b2[s0:e0 + 1]


# ------------------------------------------------------------ ablations
def abl_noweather(y, ok, dayidx, slot, dt, mo, s0, e0, slow_kw, win, L, r, min_seg, eps, n_iter=2):
    """A1: proposed method without weather regressors in the slow channel."""
    b2, lsd, _, _ = slow_fit(y, ok, dayidx, slot, dt, mo, None, slow_kw, n_iter)
    pred, tot = fast_rts(b2, lsd, y, ok, s0, e0, win, L, r, min_seg, eps)
    return pred, b2[s0:e0 + 1], tot


def abl_longestseg(b2, lsd, y, ok, s0, e0, win, L, r, min_seg, eps):
    """A2: fast channel identified only on the longest reliable segment
    instead of the mosaic of all segments. If that segment does not give
    rank(X1) = L, fit_dmd_mosaic raises ValueError and the caller leaves the
    result empty."""
    segs = reliable_segments(ok, 1)
    s, e = max(segs, key=lambda t: t[1] - t[0])
    mask = np.zeros(len(ok), bool); mask[s:e + 1] = True
    pred, tot = fast_rts(b2, lsd, y, ok, s0, e0, win, L, r, min_seg, eps, train_mask=mask)
    return pred, tot, (s, e)


def abl_ramp(b2, y, ok, s0, e0, win, L, r, min_seg, eps):
    """A3: fast channel without the RTS smoother. A forward Kalman prediction
    from before the gap and a prediction of a filter run on the reversed
    series (model identified on reversed segments) from after the gap are
    blended with a linear ramp."""
    n = len(y)
    s2, mu2, sd2 = normalize_fast(y - b2, ok)
    g = e0 - s0 + 1
    a, b = max(0, s0 - win), min(n, e0 + 1 + win)
    mf = fit_dmd_mosaic(s2, ok, L=L, r=r, min_seg=min_seg, eps=eps)
    mb = fit_dmd_mosaic(s2, ok, L=L, r=r, min_seg=min_seg, eps=eps, reverse=True)
    xp, _, _, _ = kalman_filter_fast(mf, s2[a:e0 + 1], ok[a:e0 + 1])
    pf = (xp @ mf["C"])[s0 - a:]
    rev, okr = s2[s0:b][::-1], ok[s0:b][::-1]
    xpb, _, _, _ = kalman_filter_fast(mb, rev, okr)
    pb = (xpb @ mb["C"])[::-1][:g]
    w = blending_weights(g)
    return b2[s0:e0 + 1] + sd2 * (w * pf + (1 - w) * pb) + mu2


def abl_ar48(b2, lsd, y, ok, s0, e0, win, L, min_seg, eps):
    """A4: full-order fast channel (r = L = 48), i.e. a least-squares AR(48)
    model in companion form."""
    return fast_rts(b2, lsd, y, ok, s0, e0, win, L, 48, min_seg, eps)


def prop_7daytypes(y, ok, dayidx, slot, dt7, mo, Theta, s0, e0, slow_kw, win, L, r, min_seg, eps,
                   n_iter=2):
    """A5: proposed method with a profile by slot x day of the week (7) x month."""
    b2, lsd, _, _ = slow_fit(y, ok, dayidx, slot, dt7, mo, Theta, slow_kw, n_iter, n_daytypes=7)
    pred, tot = fast_rts(b2, lsd, y, ok, s0, e0, win, L, r, min_seg, eps)
    return pred, b2[s0:e0 + 1], tot
