"""
Core of the reconstruction method.

The demand of one delivery position is written as

    y_k = Lambda_d(k) + pi_h(k) + e_k

where k is the half-hour sample, d(k) its day and h(k) its profile cell
(half-hour slot, day type and month).

* Slow channel (daily level Lambda_d): the weather part of the level is
  removed by ridge regression, the rest follows a damped local linear trend,
  and a Kalman filter plus a Rauch-Tung-Striebel (RTS) smoother fill the days
  without data. The noise variances are chosen by maximum likelihood.
* Fast channel (within-day residual e_k): a reduced delay-embedded DMD model
  identified on a mosaic Hankel matrix built only from reliable segments,
  written as a state-space model and filled with the same filter + smoother
  pair.

All functions are pure and work on numpy arrays. The sections follow the
order of the method:

  1. screening (reliability mask m_k)
  2. calendar and weather regressors
  3. level and profile
  4. slow channel
  5. normalisation of the residual
  6. fast channel
  7. competitor "delay-embedded blending" and the trend + profile baseline
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DAILY = 48  # samples per day at 30-min resolution


# ============================================================
# 1. SCREENING -> reliability mask m_k
# ============================================================
def robust_flags(y, obs, slot, mad_k=6.0, zero_tol=1e-9):
    """Reliability mask m_k.

    A sample is reliable (m_k = 1) when it is present, it is not zero and its
    modified z-score based on the median absolute deviation (MAD) is not
    larger than `mad_k`. The z-score is computed separately for each of the
    48 half-hour slots, so that night and day values are not compared.

    `obs` says which samples enter the median and the MAD. In the hidden-block
    experiments `obs` already excludes the hidden block, so the screening
    never looks at the values it will be evaluated on.

    Returns (mask, dict with the number of samples removed by each rule).
    """
    y = np.asarray(y, float)
    ok = np.asarray(obs, bool).copy() & np.isfinite(y)
    n_zero = int(np.sum(ok & (np.abs(y) <= zero_tol)))
    ok &= ~(np.abs(y) <= zero_tol)

    n_out = 0
    for s in range(DAILY):
        m = ok & (slot == s)
        if m.sum() < 30:
            continue
        v = y[m]
        med = np.median(v)
        mad = np.median(np.abs(v - med))
        if mad <= 0:
            continue
        z = 0.6745 * (y - med) / mad
        bad = m & (np.abs(z) > mad_k)
        n_out += int(bad.sum())
        ok &= ~bad
    return ok, {"n_zeros_removed": n_zero, "n_mad_outliers": n_out}


# ============================================================
# 2. CALENDAR AND WEATHER REGRESSORS
# ============================================================
def calendar_features(ts, holidays_fixed, n_daytypes=2):
    """Day type and month of every sample (part of the profile cell h(k)).

    With n_daytypes=2 the day type is 0 for working days and 1 for weekends
    and fixed-date holidays. With n_daytypes=7 it is the day of the week
    (0 = Monday ... 6 = Sunday) and holidays count as Sunday.
    Returns (daytype, month), with month in 0..11.
    """
    ts = pd.DatetimeIndex(ts)
    holiday = np.isin(np.asarray(ts.strftime("%m-%d")), list(holidays_fixed))
    if n_daytypes == 7:
        return np.where(holiday, 6, np.asarray(ts.dayofweek)).astype(int), np.asarray(ts.month) - 1
    if n_daytypes != 2:
        raise ValueError("n_daytypes must be 2 or 7")
    weekend = np.asarray(ts.dayofweek) >= 5
    return (weekend | holiday).astype(int), np.asarray(ts.month) - 1


def load_theta(exog_csv, ts, columns):
    """Matrix Theta (n_days x p) of daily weather regressors theta_d.

    Only the requested `columns` are returned, in physical units; centring
    and scaling are done inside `slow_channel`. Returns None if the file
    does not exist.
    """
    from pathlib import Path
    p = Path(exog_csv)
    if not p.is_file():
        return None
    ex = pd.read_csv(p, parse_dates=["date"]).set_index("date")
    missing = [c for c in columns if c not in ex.columns]
    if missing:
        raise ValueError("regressors %s are missing in %s" % (missing, p))
    ex = ex[list(columns)].astype(float)
    days = pd.DatetimeIndex(pd.DatetimeIndex(ts).floor("D").unique())
    ex = ex.reindex(days).interpolate().bfill().ffill()
    return ex.to_numpy(dtype=float)


# ============================================================
# 3. LEVEL AND PROFILE
# ============================================================
def daily_index(n, offset=0):
    """Day number d(k) of each of the n samples."""
    return (np.arange(n) + offset) // DAILY


def daily_level(y, ok, dayidx, min_obs=1):
    """Starting level: mean of the reliable samples of each day.
    NaN on days without any reliable sample."""
    df = pd.DataFrame({"d": dayidx, "y": np.where(ok, y, np.nan)})
    g = df.groupby("d")["y"]
    lev = g.mean()
    lev[g.count() < min_obs] = np.nan
    return lev


def shape_profile(y, ok, slot, daytype, month, level_per_sample, min_cell=8, n_daytypes=2):
    """Profile update: pi_h = mean over reliable samples of cell h of
    (y_k - Lambda_hat_d(k)), with cells h = (slot, day type, month).

    A cell with fewer than `min_cell` reliable samples falls back to
    (slot, day type) and, if that is also too small, to the slot mean.
    Returns an array P of shape (48, n_daytypes, 12).
    """
    dvals = y - level_per_sample
    m = ok & np.isfinite(dvals)
    df = pd.DataFrame({"s": slot[m], "t": daytype[m], "mo": month[m], "d": dvals[m]})

    g3 = df.groupby(["s", "t", "mo"])["d"].agg(["mean", "size"])
    g2 = df.groupby(["s", "t"])["d"].agg(["mean", "size"])
    g1 = df.groupby("s")["d"].mean()

    P = np.zeros((DAILY, n_daytypes, 12))
    for sname in range(DAILY):
        base_s = g1.get(sname, 0.0)
        for t in range(n_daytypes):
            v2 = g2["mean"].get((sname, t), np.nan)
            n2 = g2["size"].get((sname, t), 0)
            base_st = v2 if (n2 >= min_cell and np.isfinite(v2)) else base_s
            for mo in range(12):
                v3 = g3["mean"].get((sname, t, mo), np.nan)
                n3 = g3["size"].get((sname, t, mo), 0)
                P[sname, t, mo] = v3 if (n3 >= min_cell and np.isfinite(v3)) else base_st
    return P


def apply_profile(P, slot, daytype, month):
    """Profile value pi_h(k) of every sample."""
    return P[slot, daytype, month]


def level_given_profile(y, ok, dayidx, P, slot, daytype, month, min_obs=1):
    """Level update: Lambda_d = mean over reliable samples of day d of
    (y_k - pi_hat_h(k)). Days without a reliable sample stay NaN."""
    adj = y - apply_profile(P, slot, daytype, month)
    df = pd.DataFrame({"d": dayidx, "v": np.where(ok, adj, np.nan)})
    g = df.groupby("d")["v"]
    lev = g.mean()
    lev[g.count() < min_obs] = np.nan
    return lev


# ============================================================
# 4. SLOW CHANNEL
# ============================================================
def llt_matrices(delta):
    """Damped local linear trend: state [mu_d, tau_d],
    transition T = [[1, 1], [0, delta]], observation Z = [1, 0]."""
    return np.array([[1.0, 1.0], [0.0, delta]]), np.array([[1.0, 0.0]])


def llt_filter(z, R, Q, delta, x00, P00):
    """Kalman filter of the damped local linear trend, with its Gaussian
    log-likelihood.

    The filter starts from x_{0|0} = x00, P_{0|0} = P00. On days without an
    observation (z is NaN) the update step is skipped, so the prediction is
    carried forward.
    """
    # Scalar implementation of the 2x2 matrix operations; P is symmetric and
    # is stored as (p00, p01, p11).
    n = len(z)
    zl = [float(v) for v in z]
    qm, qt = float(Q[0, 0]), float(Q[1, 1])
    x0, x1 = float(x00[0]), float(x00[1])
    p00, p01, p11 = float(P00[0, 0]), float(P00[0, 1]), float(P00[1, 1])
    rec_p = [(x0, x1, p00, p01, p11)]
    rec_f = [(x0, x1, p00, p01, p11)]
    loglik = 0.0
    log2pi = np.log(2 * np.pi)
    for d in range(1, n):
        # prediction: x_{d|d-1} = T x,  P_{d|d-1} = T P T' + Q
        x0, x1 = x0 + x1, delta * x1
        p00, p01, p11 = (p00 + 2 * p01 + p11 + qm, delta * (p01 + p11),
                         delta * delta * p11 + qt)
        rec_p.append((x0, x1, p00, p01, p11))
        zd = zl[d]
        if zd == zd:                                     # observed (not NaN)
            F = p00 + R                                  # innovation variance
            nu = zd - x0                                 # innovation
            loglik += -0.5 * (log2pi + np.log(F) + nu * nu / F)
            k0, k1 = p00 / F, p01 / F                    # Kalman gain
            x0, x1 = x0 + k0 * nu, x1 + k1 * nu
            p00, p01, p11 = p00 - k0 * p00, p01 - k0 * p01, p11 - k1 * p01
        rec_f.append((x0, x1, p00, p01, p11))

    def unpack(rec):
        a = np.asarray(rec)
        x = a[:, :2].copy()
        P = np.empty((n, 2, 2))
        P[:, 0, 0] = a[:, 2]; P[:, 0, 1] = P[:, 1, 0] = a[:, 3]; P[:, 1, 1] = a[:, 4]
        return x, P
    xp, Pp = unpack(rec_p)
    xf, Pf = unpack(rec_f)
    return dict(xp=xp, Pp=Pp, xf=xf, Pf=Pf, loglik=float(loglik))


def rts_smoother(xp, Pp, xf, Pf, T):
    """Rauch-Tung-Striebel smoother.

    Inputs are the predicted (xp, Pp) and filtered (xf, Pf) states of a
    Kalman filter with transition matrix T. The gains
    G_d = P_{d|d} T' (P_{d+1|d})^{-1} are obtained by solving linear systems
    (no matrix is inverted explicitly), and the backward recursion starts at
    the last sample, where smoothed and filtered states coincide.
    """
    n = len(xf)
    xs = xf.copy(); Ps = Pf.copy()
    if n < 2:
        return xs, Ps
    # The gains do not depend on the backward recursion, so all of them are
    # computed at once.
    Gall = np.linalg.solve(np.transpose(Pp[1:], (0, 2, 1)),
                           np.transpose(Pf[:-1] @ T.T, (0, 2, 1)))
    Gall = np.transpose(Gall, (0, 2, 1))
    for d in range(n - 2, -1, -1):
        G = Gall[d]
        xs[d] = xf[d] + G @ (xs[d + 1] - xp[d + 1])
        Ps[d] = Pf[d] + G @ (Ps[d + 1] - Pp[d + 1]) @ G.T
    return xs, Ps


def theta_scaling(Theta, level):
    """Centre and scale of the weather regressors, computed over the days that
    have a level observation.

    With regressors centred over those days, a ridge regression without
    intercept gives the same slopes as one with an unpenalised intercept, and
    the mean level stays in the trend state mu_d. Returns (centre, scale).
    """
    obs = np.isfinite(np.asarray(level, float))
    A = np.asarray(Theta, float)[obs]
    sd = A.std(axis=0)
    return A.mean(axis=0), np.where(sd > 0, sd, 1.0)


def exog_fit(info, Theta):
    """Weather part beta' theta_d for each row of Theta, with the scaling
    stored in `info` by `slow_channel`."""
    if info.get("beta") is None or Theta is None:
        return None
    return ((np.asarray(Theta, float) - info["theta_center"]) / info["theta_scale"]) @ info["beta"]


def ridge_beta(level, Theta, lam):
    """Ridge regression of the daily level on the (already scaled) weather
    regressors, without intercept:
    beta = argmin sum_d (Lambda_d - beta' theta_d)^2 + lam ||beta||^2."""
    z = np.asarray(level, float)
    obs = np.isfinite(z)
    A = Theta[obs]
    return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ z[obs])


def slow_channel(level, exog=None, ridge=1.0, delta=0.9,
                 R_grid=(0.05, 0.15, 0.30, 0.60, 1.00),
                 Qmu_grid=(0.03, 0.08, 0.15, 0.25, 0.40),
                 q_tau_frac=0.002, P00_diag=(1e4, 1e2)):
    """Complete slow channel for one position.

    Steps:
      1. ridge regression of the daily level on the weather (if `exog` is given);
      2. deviation Lambda_dev = level - weather part;
      3. Kalman filter of the damped local linear trend on Lambda_dev, with
         (Q_mu, R_Lambda) chosen by maximum likelihood on a 5 x 5 grid
         (values given as fractions of the standard deviation of Lambda_dev);
         Q_tau = (q_tau_frac * sd)^2 is fixed;
      4. RTS smoother;
      5. smoothed level = weather part + smoothed trend level.

    `level` has one value per day, NaN on days without data.
    Returns (smoothed level per day, its standard deviation per day, info).
    """
    z_raw = np.asarray(level, float)
    n = len(z_raw)
    obs = np.isfinite(z_raw)
    beta = None
    fit = np.zeros(n)
    th_c = th_s = None
    if exog is not None:
        th_c, th_s = theta_scaling(exog, z_raw)
        Theta = (np.asarray(exog, float) - th_c) / th_s
        beta = ridge_beta(z_raw, Theta, ridge)
        fit = Theta @ beta
    z = z_raw - fit                                       # level without the weather part

    sd = float(np.nanstd(z[obs])) if obs.sum() > 2 else 1.0
    if not np.isfinite(sd) or sd <= 0:
        sd = 1.0
    first = np.flatnonzero(obs)
    x00 = np.array([z[first[0]] if len(first) else 0.0, 0.0])   # start at the first observed day
    P00 = np.diag(P00_diag)
    Qtau = (q_tau_frac * sd) ** 2

    best = None
    for Rf in R_grid:
        for qf in Qmu_grid:
            R = (Rf * sd) ** 2
            Q = np.diag([(qf * sd) ** 2, Qtau])
            flt = llt_filter(z, R, Q, delta, x00, P00)
            if best is None or flt["loglik"] > best[0]:
                best = (flt["loglik"], flt, R, Q, Rf, qf)
    ll, flt, R, Q, Rf, qf = best
    T, _ = llt_matrices(delta)
    xs, Ps = rts_smoother(flt["xp"], flt["Pp"], flt["xf"], flt["Pf"], T)
    mu_s, var_s = xs[:, 0], Ps[:, 0, 0]
    info = dict(beta=beta, theta_center=th_c, theta_scale=th_s,
                R=R, Q=Q, R_frac=Rf, q_frac=qf, delta=delta,
                x00=x00, P00=P00, sd_dev=sd, loglik=ll, fit=fit)
    return fit + mu_s, np.sqrt(np.maximum(var_s, 0.0)), info


def decompose_two_scale(y, ok, dayidx, slot, daytype, month, exog=None,
                        n_iter=2, ridge=1.0, delta=0.9, return_history=False,
                        **slow_kw):
    """Alternating updates of profile and level (outer loop of the slow channel):

        Lambda_hat <- daily mean of the reliable samples
        repeat n_iter times:
            pi_hat     <- profile update      (shape_profile)
            Lambda_d   <- level update        (level_given_profile)
            Lambda_hat <- slow channel        (slow_channel)

    Returns (Lambda_hat per sample, its standard deviation per sample,
    profile of the last pass, info). With `return_history=True` one extra
    diagnostic pass is run (it does not change the result) and
    info["als_delta"] reports how much Lambda_hat moves between passes.
    """
    ndays = int(dayidx.max()) + 1
    Lhat = daily_level(y, ok, dayidx).reindex(range(ndays)).to_numpy()
    history = []
    out = None
    for it in range(n_iter + (1 if return_history else 0)):
        P = shape_profile(y, ok, slot, daytype, month, Lhat[dayidx])
        lev = level_given_profile(y, ok, dayidx, P, slot, daytype, month
                                  ).reindex(range(ndays)).to_numpy()
        Lhat, Lsd, info = slow_channel(lev, exog=exog, ridge=ridge, delta=delta,
                                       **slow_kw)
        history.append(Lhat.copy())
        if it == n_iter - 1:
            out = (Lhat.copy(), Lsd.copy(), P.copy(), dict(info), lev.copy())
    Lhat, Lsd, P, info, lev = out
    info["level_obs"] = lev
    info["profile"] = P
    if return_history:
        d = [np.abs(history[i + 1] - history[i]) for i in range(len(history) - 1)]
        info["als_delta"] = [dict(max=float(np.max(v)), mean=float(np.mean(v))) for v in d]
    return Lhat[dayidx], Lsd[dayidx], P, info


# ============================================================
# 5. NORMALISATION OF THE RESIDUAL
# ============================================================
def normalize_fast(e, ok):
    """Centre and scale the residual once, with the mean and standard
    deviation of its reliable samples. Returns (e_tilde, mean, sd)."""
    good = ok & np.isfinite(e)
    mu = float(np.mean(e[good])) if good.sum() else 0.0
    sd = float(np.std(e[good])) if good.sum() > 2 else 1.0
    if not np.isfinite(sd) or sd <= 0:
        sd = 1.0
    return np.nan_to_num((e - mu) / sd), mu, sd


# ============================================================
# 6. FAST CHANNEL
# ============================================================
def reliable_segments(mask, min_len):
    """Runs of consecutive reliable samples with at least `min_len` samples.
    Returns a list of (first index, last index)."""
    segs, i, n = [], 0, len(mask)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        s = i
        while i + 1 < n and mask[i + 1]:
            i += 1
        if i - s + 1 >= min_len:
            segs.append((s, i))
        i += 1
    return segs


def hankel(z, L):
    """Hankel matrix of a segment: column k is the delay vector
    x_k = [z_{k-L+1} ... z_k]', with the most recent sample last."""
    return np.stack([z[j:j + L] for j in range(len(z) - L + 1)], axis=1)


def mosaic_snapshots(sig, mask, L, min_seg, reverse=False):
    """Mosaic Hankel matrices X1, X2.

    One Hankel matrix is built for each reliable segment, and the matrices
    are placed side by side. X2 holds the columns shifted by one sample, so
    every pair (x_k, x_{k+1}) comes from the same segment and no pair crosses
    a gap. With `reverse=True` every segment is reversed in time (used only by
    the backward models of the blending competitor and of one ablation).
    Returns (X1, X2, number of segments).
    """
    segs = reliable_segments(mask, min_seg)
    X1, X2 = [], []
    for s, e in segs:
        z = sig[s:e + 1][::-1] if reverse else sig[s:e + 1]
        if len(z) < L + 1:
            continue
        H = hankel(z, L)
        X1.append(H[:, :-1]); X2.append(H[:, 1:])
    if not X1:
        raise ValueError("not enough reliable segments")
    return np.concatenate(X1, 1), np.concatenate(X2, 1), len(segs)


def fit_dmd_mosaic(sig, mask, L=DAILY, r=20, min_seg=7 * DAILY, eps=1e-9, reverse=False):
    """Identification of the fast channel.

    * Reduced DMD model: X1 = U S V', A_r = U_r' X2 V_r S_r^{-1}, with U_r the
      first r left singular vectors.
    * The pooled matrix X1 must have full rank L; otherwise a ValueError is
      raised.
    * The full-order model A_L = X2 X1^+ is also computed. Its first L-1 rows
      should equal the shift matrix (companion form); `companion_err` is the
      largest deviation and should be of the order of rounding error.
    * State-space form: g = U_r' e_L, observation vector C = g',
      innovation variance sigma_in^2 (mean squared error of the last row),
      process noise Q = sigma_in^2 g g' + eps I, and observation noise R
      (mean squared truncation error).

    Returns a dict with the model and diagnostics.
    """
    X1, X2, n_seg = mosaic_snapshots(sig, mask, L, min_seg, reverse=reverse)
    n_c = X1.shape[1]
    if n_c < L:
        raise ValueError("only %d pooled columns, fewer than L=%d" % (n_c, L))
    U, s_, Vt = np.linalg.svd(X1, full_matrices=False)
    tol = max(X1.shape) * np.finfo(float).eps * s_[0]
    eff_rank = int(np.sum(s_ > tol))
    if eff_rank < L:
        raise ValueError("rank(X1)=%d is smaller than L=%d" % (eff_rank, L))
    re = int(min(r, L))
    Ur = U[:, :re]
    Ar = Ur.T @ X2 @ Vt[:re].T @ np.diag(1.0 / s_[:re])

    # full-order model and check of the companion form
    AL = np.linalg.lstsq(X1.T, X2.T, rcond=None)[0].T
    S = np.eye(L, k=1)
    companion_err = float(np.max(np.abs(AL[:-1, :] - S[:-1, :])))

    b = np.zeros(L); b[-1] = 1.0
    g = Ur.T @ b
    C = g.copy()
    Z1 = Ur.T @ X1
    sig_in2 = float(np.mean((X2[-1, :] - C @ (Ar @ Z1)) ** 2))
    Q = sig_in2 * np.outer(g, g) + eps * np.eye(re)
    Rm = float(np.mean((X1[-1, :] - C @ Z1) ** 2))
    return {"A": Ar, "U": Ur, "C": C, "g": g, "Q": Q, "R": Rm, "r": re,
            "sigma_in2": sig_in2, "A_L": AL, "a": AL[-1, :].copy(),
            "companion_err": companion_err, "rank_X1": eff_rank,
            "sv_ratio": float(s_[L - 1] / s_[0]),
            "rho": float(np.max(np.abs(np.linalg.eigvals(Ar)))),
            "energy": float(np.sum(s_[:re] ** 2) / np.sum(s_ ** 2)),
            "g_norm2": float(g @ g),
            "n_segments": int(n_seg), "n_snapshots": int(n_c)}


def kalman_filter_fast(model, obs_sig, obs_mask, x0=None, P0=None):
    """Kalman filter of the fast channel with (A_r, C, Q, R) from
    `fit_dmd_mosaic`. The update is skipped where obs_mask is False.
    Starts from zeta_0 = 0, P_0 = I. Returns (xp, Pp, xf, Pf)."""
    A, C, Q, R = model["A"], model["C"], model["Q"], model["R"]
    r = model["r"]
    n = len(obs_sig)
    xf = np.zeros((n, r)); Pf = np.zeros((n, r, r))
    xp = np.zeros((n, r)); Pp = np.zeros((n, r, r))
    x = np.zeros(r) if x0 is None else np.asarray(x0, float).copy()
    P = np.eye(r) if P0 is None else np.asarray(P0, float).copy()
    for k in range(n):
        if k > 0:
            x = A @ x
            P = A @ P @ A.T + Q
        xp[k], Pp[k] = x, P
        if obs_mask[k]:
            S = float(C @ P @ C) + R
            K = P @ C / S
            x = x + K * (obs_sig[k] - float(C @ x))
            P = P - np.outer(K, C @ P)
        xf[k], Pf[k] = x, P
    return xp, Pp, xf, Pf


def rts_reconstruct(model, obs_sig, obs_mask):
    """Filter + RTS smoother of the fast channel.

    Returns the smoothed estimate of the normalised residual, C zeta_{k|n},
    and its standard deviation sqrt(g' P_{k|n} g).
    """
    xp, Pp, xf, Pf = kalman_filter_fast(model, obs_sig, obs_mask)
    xs, Ps = rts_smoother(xp, Pp, xf, Pf, model["A"])
    C = model["C"]
    mean = xs @ C
    var = np.einsum("i,kij,j->k", C, Ps, C)
    return mean, np.sqrt(np.maximum(var, 0.0))


# ============================================================
# 7. COMPETITOR "DELAY-EMBEDDED BLENDING" AND TREND + PROFILE BASELINE
# ============================================================
def fit_delay_dmd(sig, mask, L=DAILY, min_seg=7 * DAILY, reverse=False):
    """Full-order DMD model (r = L) identified on the mosaic Hankel matrix.
    With reverse=True the model is identified on time-reversed segments; this
    is the backward model of the blending competitor."""
    X1, X2, _ = mosaic_snapshots(sig, mask, L, min_seg, reverse=reverse)
    U, s_, Vt = np.linalg.svd(X1, full_matrices=False)
    re = min(L, len(s_))
    Ur = U[:, :re]
    return Ur.T @ X2 @ Vt[:re].T @ np.diag(1.0 / np.maximum(s_[:re], 1e-12)), Ur


def propagate(A, Ur, x0, h):
    """Free propagation of h steps from the delay vector x0; returns the
    most recent sample of each step."""
    z = Ur.T @ np.asarray(x0, float).reshape(-1, 1)
    o = np.empty(h)
    for k in range(h):
        z = A @ z
        o[k] = float(np.real(Ur @ z)[-1, 0])
    return o


def blending_weights(g):
    """Linear ramp over a gap of g samples: w = 1 - d / (g + 1), d = 1..g.
    The forward prediction gets weight w and the backward one 1 - w."""
    d = np.arange(1, g + 1)
    return 1.0 - d / (g + 1.0)


def conventional_baseline(y, ok, slot):
    """Baseline (a): global linear trend plus a fixed profile of 48 slots,
    both fitted on the reliable samples."""
    n = len(y)
    t = np.arange(n, dtype=float)
    A = np.column_stack([t[ok], np.ones(int(ok.sum()))])
    c = np.linalg.lstsq(A, y[ok], rcond=None)[0]
    tr = c[0] * t + c[1]
    det = y - tr
    prof = np.array([np.mean(det[ok & (slot == s)]) for s in range(DAILY)])
    return tr + prof[slot]


def delay_embedded_blending(y, ok, slot, s0, e0, L=DAILY, min_seg=7 * DAILY):
    """Competitor (d): trend + profile baseline plus a full-order DMD model
    of its residual, run forward from the last reliable sample before the gap
    and backward (with a model identified on reversed segments) from the
    first one after it, blended with a linear ramp.
    Returns (baseline, prediction) on the gap [s0, e0]."""
    b1 = conventional_baseline(y, ok, slot)
    r1 = y - b1
    s1, mu1, sd1 = normalize_fast(r1, ok)
    g = e0 - s0 + 1
    Af, Uf = fit_delay_dmd(s1, ok, L, min_seg, reverse=False)
    Ab, Ub = fit_delay_dmd(s1, ok, L, min_seg, reverse=True)
    pf = propagate(Af, Uf, s1[s0 - L:s0], g)
    pb = propagate(Ab, Ub, s1[e0 + 1:e0 + 1 + L][::-1], g)[::-1]
    w = blending_weights(g)
    return b1[s0:e0 + 1], b1[s0:e0 + 1] + (w * pf + (1 - w) * pb) * sd1 + mu1
