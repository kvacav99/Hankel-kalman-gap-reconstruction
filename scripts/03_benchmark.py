"""
Step 3. Hidden-block benchmark.

For every delivery position and gap length, blocks of reliable data are
hidden, every method reconstructs them from the rest of the record, and the
errors are stored. The hidden values are never used: the screening, the
model identification and all averages are computed with the block removed.

Design
------
* Positions: the non-aggregate series with less than --max-missing percent
  of missing samples (default 11 %), read from outputs/position_inventory.csv.
* Gap lengths in half-hour samples: 24 (12 h), 96 (2 d), 336 (7 d), 672 (14 d),
  1440 (30 d), 2880 (60 d), 4416 (92 d). The default list is the one of the
  first experiment; add 672 with --gaps.
* Up to 8 blocks per position and length, drawn at random (seed --seed) among
  fully reliable stretches, at least one week from the ends of the record.
  Blocks of the same position and length do not overlap (margin of L samples).

Methods (names used with --methods)
-----------------------------------
  proposed           (f) proposed method
  slow_only          (e) slow channel only
  sensitivity        proposed method with other L, r and number of passes
  baseline           (a) trend + profile
  blending           (d) delay-embedded blending
  ssa                (c) SSA imputation with the ranks given by --ssa-ks
  profile            (b) weekly-profile interpolation
  profile_weather    (g) weekly profile + weather
  baseline_anchored  (h-a) trend + profile anchored to the gap edges (gaps up to 14 d)
  profile_anchored   (h-b) weekly profile anchored to the gap edges (gaps up to 14 d)
  sameperiod_years   (i) same period of other years
  abl_noweather, abl_longestseg, abl_ramp, abl_ar48, prop_7daytypes
                     ablations A1-A5 (see gapfill/proposed.py)
The deep-learning competitor SAITS (j) runs in its own environment:
scripts/04_saits.py.

--variant changes one setting at a time for the sensitivity analysis
(delta_0.8, delta_0.95, qtau_frac_0.001, qtau_frac_0.004, ridge_0.1,
ridge_10, rts_window_days_30, rts_window_days_90, mad_4, mad_8) or adds one
ablation as an extra column next to proposed and slow_only.

Output (in --out, default outputs/benchmark)
------
  trials_<position>_<gap>.csv   one row per hidden block: NRMSE [%], RMSE and
                                MAE [MW] of every method, coverage of the
                                intervals of the proposed method
  samples_<position>_<gap>.npz  per-sample errors, standardised errors and
                                distance to the gap edge
  trials.csv                    all rows together
  logs/                         one log per job

Run
---
  python scripts/03_benchmark.py --workers 8
  python scripts/03_benchmark.py --quick              (one position, two blocks: a test)
See README.md for the commands of every run of the study.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as CFG                                                         # noqa: E402
from gapfill.core import (DAILY, daily_index, daily_level, shape_profile,     # noqa: E402
                          apply_profile, level_given_profile, slow_channel,
                          normalize_fast, fit_dmd_mosaic, rts_reconstruct,
                          robust_flags, calendar_features, conventional_baseline,
                          delay_embedded_blending)
from gapfill import proposed as PM                                            # noqa: E402
from gapfill import baselines as BL                                           # noqa: E402

POS = CFG.OUT_DIR / "positions"
GAPS = [24, 96, 336, 1440, 2880, 4416]          # 12 h, 2 d, 7 d, 30 d, 60 d, 92 d
TRIALS = 8
L0, R0, IT0 = CFG.WINDOW_L, CFG.RANK_R, CFG.DECOMP_ITERATIONS
FAST_VARIANTS = [(48, 20), (48, 10), (48, 30), (24, 20), (96, 20)]   # (L, r), with 2 passes
ITER_VARIANTS = [2, 3, 5]                                            # passes, with (L, r) = (48, 20)
SSA_KS = (5, 10, 20)
SSA_WIN_DAYS = 60                                # SSA works on +-60 days around the gap
NOMINAL = [0.50, 0.80, 0.90, 0.95, 0.99]         # nominal coverage levels checked

DEFAULT_METHODS = ["proposed", "slow_only", "sensitivity", "blending", "baseline", "ssa", "profile"]
EXTRA_METHODS = ["abl_noweather", "abl_longestseg", "abl_ramp", "abl_ar48", "profile_weather",
                 "baseline_anchored", "profile_anchored", "sameperiod_years", "prop_7daytypes"]
COLUMN_VARIANTS = ["abl_noweather", "abl_longestseg", "abl_ramp", "abl_ar48", "prop_7daytypes"]
SENS_KEYS = {"delta": CFG.LLT_DELTA, "qtau_frac": CFG.LLT_QTAU_FRAC, "ridge": CFG.RIDGE_LAMBDA,
             "rts_window_days": CFG.RTS_WINDOW_DAYS, "mad": CFG.MAD_THRESHOLD}
ANCHORED_MAX_GAP = 672                           # anchored baselines only up to 14 d


def default_opts():
    return dict(out=str(CFG.OUT_DIR / "benchmark"), seed=CFG.VALIDATION_SEED,
                ssa_ks=list(SSA_KS), methods=list(DEFAULT_METHODS), variant=None,
                slow_kw=CFG.slow_kwargs(), rts_window_days=CFG.RTS_WINDOW_DAYS,
                mad=CFG.MAD_THRESHOLD, max_missing=11.0)


def apply_variant(opts, name):
    """--variant: add an ablation column, or change one setting (sensitivity)."""
    if name is None:
        return opts
    opts["variant"] = name
    if name in COLUMN_VARIANTS:
        if name not in opts["methods"]:
            opts["methods"].append(name)
        return opts
    key, _, val = name.rpartition("_")
    if key not in SENS_KEYS:
        raise SystemExit("unknown variant: %s" % name)
    v = float(val)
    if key == "delta":
        opts["slow_kw"]["delta"] = v
    elif key == "qtau_frac":
        opts["slow_kw"]["q_tau_frac"] = v
    elif key == "ridge":
        opts["slow_kw"]["ridge"] = v
    elif key == "rts_window_days":
        opts["rts_window_days"] = int(v)
    elif key == "mad":
        opts["mad"] = v
    return opts


def benchmark_positions(max_missing):
    """Non-aggregate positions with less than `max_missing` % missing samples."""
    inv = pd.read_csv(CFG.OUT_DIR / "position_inventory.csv")
    p = inv[(~inv.is_aggregate.astype(bool)) & (inv.missing_pct_full < max_missing)]
    return sorted(p.position.tolist())


def load_position(uid):
    d = pd.read_csv(POS / (uid + ".csv"), parse_dates=["timestamp"])
    ts = pd.DatetimeIndex(d["timestamp"])
    y = d["power_mw"].to_numpy(float)
    obs = d["is_observed_raw"].to_numpy() == 1
    ok0 = d["is_reliable"].to_numpy() == 1
    slot = d["intraday_slot"].to_numpy(int)
    dt, mo = calendar_features(ts, CFG.HOLIDAYS_FIXED)
    return ts, y, obs, ok0, slot, daily_index(len(d)), dt, mo, CFG.theta_for(uid, ts)


def sample_blocks(ok0, n, glen, rng, trials, margin):
    """Start indices of up to `trials` non-overlapping hidden blocks of length
    glen. A block (plus L samples on each side) must be fully reliable and
    must lie at least one week from both ends of the record."""
    good = np.convolve(ok0.astype(int), np.ones(glen + 2 * L0, int), "valid") == (glen + 2 * L0)
    cand = np.where(good)[0] + L0
    cand = cand[(cand > 7 * DAILY) & (cand + glen < n - 7 * DAILY)]
    cand = rng.permutation(cand)
    chosen = []
    for s in cand:
        if all(s + glen + margin <= c or c + glen + margin <= s for c in chosen):
            chosen.append(int(s))
            if len(chosen) == trials:
                break
    return sorted(chosen)


def slow_passes(y, ok, dayidx, slot, dt, mo, Theta, keep, slow_kw, infos=None):
    """Slow channel (same loop as core.decompose_two_scale) that keeps the
    results of the passes listed in `keep`, for the sensitivity analysis."""
    ndays = int(dayidx.max()) + 1
    Lhat = daily_level(y, ok, dayidx).reindex(range(ndays)).to_numpy()
    out = {}
    for it in range(1, max(keep) + 1):
        P = shape_profile(y, ok, slot, dt, mo, Lhat[dayidx])
        lev = level_given_profile(y, ok, dayidx, P, slot, dt, mo).reindex(range(ndays)).to_numpy()
        Lhat, Lsd, inf = slow_channel(lev, exog=Theta, **slow_kw)
        if it in keep:
            out[it] = (Lhat[dayidx], Lsd[dayidx], P)
            if infos is not None:
                infos[it] = inf
    return out


def run_job(args):
    """All hidden blocks of one position and one gap length."""
    uid, gaps, trials, log_dir, opts = args
    M = set(opts["methods"])
    OUTd = Path(opts["out"])
    seed = opts["seed"]
    slow_kw = opts["slow_kw"]
    t0 = time.time()
    ts, y, obs, ok0, slot, dayidx, dt, mo, Theta = load_position(uid)
    n = len(y)
    scale = float(np.mean(np.abs(y[ok0])))           # NRMSE denominator, fixed per position
    WIN = opts["rts_window_days"] * DAILY
    MS = CFG.MIN_RELIABLE_SEGMENT
    rows, samples = [], {}
    tag_job = f"{uid}_{gaps[0]}" if len(gaps) == 1 else uid
    log = open(Path(log_dir) / f"{tag_job}.log", "w", buffering=1)
    if opts["variant"]:
        log.write(f"variant {opts['variant']}; methods {sorted(M)}\n")
    need_prop = bool(M & {"proposed", "sensitivity"})
    need_slow = bool(M & {"proposed", "slow_only", "sensitivity", "profile_weather",
                          "abl_longestseg", "abl_ramp", "abl_ar48"})
    need_prof = bool(M & {"profile", "profile_weather", "profile_anchored", "sameperiod_years"})
    dt7 = calendar_features(ts, CFG.HOLIDAYS_FIXED, n_daytypes=7)[0] if "prop_7daytypes" in M else None
    tdef = f"prop_L{L0}_r{R0}_it{IT0}"
    for glen in gaps:
        rng = np.random.default_rng([seed, glen])
        starts = sample_blocks(ok0, n, glen, rng, trials, margin=L0)
        log.write(f"gap {glen}: {len(starts)} non-overlapping blocks\n")
        for s0 in starts:
            e0 = s0 + glen - 1
            masked = np.zeros(n, bool); masked[s0:e0 + 1] = True
            ok, _ = robust_flags(y, obs & ~masked, slot, mad_k=opts["mad"])   # block removed
            truth = y[s0:e0 + 1]
            preds, extra = {}, {}
            nanv = np.full(glen, np.nan)

            # (a) trend + profile and (d) delay-embedded blending
            if M & {"baseline", "blending"}:
                b1, blend = delay_embedded_blending(y, ok, slot, s0, e0, L=L0, min_seg=MS)
                if "baseline" in M:
                    preds["conventional_baseline"] = b1
                if "blending" in M:
                    preds["delay_embedded_blending"] = blend

            # (e) slow channel and (f) proposed method, with the sensitivity variants
            sig, passes = None, None
            if need_slow:
                infos = {}
                keep = ITER_VARIANTS if "sensitivity" in M else [IT0]
                passes = slow_passes(y, ok, dayidx, slot, dt, mo, Theta, keep=keep,
                                     slow_kw=slow_kw, infos=infos)
                a, b = max(0, s0 - WIN), min(n, e0 + 1 + WIN)
                for it_, (lev, lsd, P) in passes.items():
                    b2 = lev + apply_profile(P, slot, dt, mo)
                    s2, mu2, sd2 = normalize_fast(y - b2, ok)
                    if it_ == IT0:
                        variants = FAST_VARIANTS if "sensitivity" in M else (
                            [(L0, R0)] if need_prop else [])
                    else:
                        variants = [(L0, R0)]
                    for (Lv, rv) in variants:
                        tag = f"prop_L{Lv}_r{rv}_it{it_}"
                        try:
                            m = fit_dmd_mosaic(s2, ok, L=Lv, r=rv, min_seg=MS, eps=CFG.Q_EPS)
                            mh, ms = rts_reconstruct(m, s2[a:b], ok[a:b])
                            pred = b2[s0:e0 + 1] + sd2 * mh[s0 - a:e0 + 1 - a] + mu2
                            tot = np.sqrt(lsd[s0:e0 + 1] ** 2 + (sd2 * ms[s0 - a:e0 + 1 - a]) ** 2)
                        except ValueError as exc:          # rank condition not met
                            log.write(f"  {tag} s0={s0}: {exc}\n")
                            continue
                        preds[tag] = pred
                        extra[tag] = tot
                    if it_ == IT0:
                        if "slow_only" in M:
                            preds["slow_only"] = b2[s0:e0 + 1]
                        b2_def, lsd_def = b2, lsd
                if need_prop:
                    if tdef not in preds:
                        log.write(f"  proposed s0={s0}: no prediction (left empty)\n")
                        preds[tdef], extra[tdef] = nanv.copy(), nanv.copy()
                    sig = extra[tdef]
                    pred_def = preds[tdef]
                    if "proposed" in M:
                        preds["proposed"] = pred_def
                    if "sensitivity" not in M:
                        preds.pop(tdef); extra.pop(tdef)

            # (c) SSA imputation
            nits = []
            t_ssa = time.time()
            if "ssa" in M:
                Ws = SSA_WIN_DAYS * DAILY
                a2, b2_ = max(0, s0 - Ws), min(n, e0 + 1 + Ws)
                miss = ~ok[a2:b2_]
                init = conventional_baseline(y, ok, slot)[a2:b2_]
                for kk in opts["ssa_ks"]:
                    rec, nit = BL.ssa_impute(y[a2:b2_], miss, init=init, k=kk)
                    preds[f"ssa_k{kk}"] = rec[s0 - a2:e0 + 1 - a2]; nits.append(nit)
            ssa_sec = round(time.time() - t_ssa, 1)

            # (b) weekly-profile interpolation
            prof = BL.profile_interp(y, ok, ts, s0, e0) if need_prof else None
            if "profile" in M:
                preds["profile_interp"] = prof

            # ablations A1-A5 and baselines (g), (h-a), (h-b), (i)
            def _try(name, fn):
                try:
                    return fn()
                except (ValueError, np.linalg.LinAlgError) as exc:
                    log.write(f"  {name} s0={s0}: {exc} (left empty)\n")
                    return None
            if "abl_noweather" in M:
                r_ = _try("abl_noweather", lambda: PM.abl_noweather(
                    y, ok, dayidx, slot, dt, mo, s0, e0, slow_kw, WIN, L0, R0, MS, CFG.Q_EPS, IT0))
                preds["abl_noweather"] = r_[0] if r_ else nanv
                preds["abl_noweather_slow"] = r_[1] if r_ else nanv
                extra["abl_noweather"] = r_[2] if r_ else nanv
            if "abl_longestseg" in M:
                r_ = _try("abl_longestseg", lambda: PM.abl_longestseg(
                    b2_def, lsd_def, y, ok, s0, e0, WIN, L0, R0, MS, CFG.Q_EPS))
                preds["abl_longestseg"] = r_[0] if r_ else nanv
                extra["abl_longestseg"] = r_[1] if r_ else nanv
                if r_:
                    log.write(f"  abl_longestseg s0={s0}: segment {r_[2][0]}-{r_[2][1]} "
                              f"({(r_[2][1] - r_[2][0] + 1) / DAILY:.1f} d)\n")
            if "abl_ramp" in M:
                r_ = _try("abl_ramp", lambda: PM.abl_ramp(b2_def, y, ok, s0, e0, WIN, L0, R0, MS,
                                                          CFG.Q_EPS))
                preds["abl_ramp"] = r_ if r_ is not None else nanv
            if "abl_ar48" in M:
                r_ = _try("abl_ar48", lambda: PM.abl_ar48(b2_def, lsd_def, y, ok, s0, e0, WIN, L0, MS,
                                                          CFG.Q_EPS))
                preds["abl_ar48"] = r_[0] if r_ else nanv
                extra["abl_ar48"] = r_[1] if r_ else nanv
            if "prop_7daytypes" in M:
                r_ = _try("prop_7daytypes", lambda: PM.prop_7daytypes(
                    y, ok, dayidx, slot, dt7, mo, Theta, s0, e0, slow_kw, WIN, L0, R0, MS,
                    CFG.Q_EPS, IT0))
                preds["prop_7daytypes"] = r_[0] if r_ else nanv
                preds["prop_7daytypes_slow"] = r_[1] if r_ else nanv
                extra["prop_7daytypes"] = r_[2] if r_ else nanv
            if "profile_weather" in M:
                preds["profile_weather"] = BL.profile_weather(prof, infos[IT0]["fit"], ok, dayidx,
                                                              s0, e0)
            if glen <= ANCHORED_MAX_GAP and "baseline_anchored" in M:
                preds["baseline_anchored"] = BL.baseline_anchored(conventional_baseline(y, ok, slot),
                                                                  y, ok, s0, e0)
            if glen <= ANCHORED_MAX_GAP and "profile_anchored" in M:
                preds["profile_anchored"] = BL.profile_anchored(prof, y, ok, ts, s0, e0)
            if "sameperiod_years" in M:
                preds["sameperiod_years"], nfb = BL.sameperiod_years(y, ok, s0, e0, prof)
                if nfb:
                    log.write(f"  sameperiod_years s0={s0}: {nfb} samples without any other year "
                              f"(weekly profile used)\n")

            # errors of every method on this block
            row = dict(position=uid, gap=glen, start=s0, start_ts=str(ts[s0]),
                       end_ts=str(ts[e0]), scale_MW=scale, ssa_iters=str(nits),
                       ssa_seconds=ssa_sec)
            if opts["variant"]:
                row["variant"] = opts["variant"]
            for k_, p_ in preds.items():
                err = p_ - truth
                row[k_] = 100 * float(np.sqrt(np.mean(err ** 2))) / scale     # NRMSE [%]
                row[k_ + "_rmse_MW"] = float(np.sqrt(np.mean(err ** 2)))
                row[k_ + "_mae_MW"] = float(np.mean(np.abs(err)))
            for tag, tot in extra.items():
                zt = (truth - preds[tag]) / tot
                row[tag + "_cov95"] = 100 * float(np.mean(np.abs(zt) <= 1.959964))
            dist = np.minimum(np.arange(1, glen + 1), np.arange(glen, 0, -1))   # distance to edge
            key = f"{glen}_{s0}"
            if sig is not None:
                z = (truth - pred_def) / sig                                    # standardised errors
                from scipy.stats import norm
                for q in NOMINAL:
                    row[f"cov{int(q * 100)}"] = 100 * float(np.mean(np.abs(z) <= norm.ppf(0.5 + q / 2)))
                row["width95_MW"] = float(np.mean(2 * 1.959964 * sig))
                row["z_mean"] = float(np.mean(z)); row["z_sd"] = float(np.std(z))
            rows.append(row)

            # per-sample values
            if sig is not None:
                samples[key + "_z"] = z.astype(np.float32)
                samples[key + "_sig_slow"] = passes[IT0][1][s0:e0 + 1].astype(np.float32)
                samples[key + "_sig"] = sig.astype(np.float32)
            samples[key + "_dist"] = dist.astype(np.int32)
            for k_ in preds:
                if not k_.startswith("prop_L"):
                    samples[key + "_err_" + k_] = (preds[k_] - truth).astype(np.float32)
            msg = " ".join(f"{lab} {row[c]:.2f}" for lab, c in
                           (("proposed", "proposed"), ("blending", "delay_embedded_blending"),
                            ("ssa_k10", "ssa_k10"), ("profile", "profile_interp")) if c in row)
            if "cov95" in row:
                msg += f" cov95 {row['cov95']:.1f}"
            log.write(f"  gap {glen} s0 {s0}: {msg} [{time.time() - t0:.0f}s]\n")
    np.savez_compressed(OUTd / f"samples_{tag_job}.npz", **samples)
    pd.DataFrame(rows).to_csv(OUTd / f"trials_{tag_job}.csv", index=False)
    log.write(f"END {time.time() - t0:.0f}s\n"); log.close()
    return uid, len(rows), round(time.time() - t0, 1)


def main():
    ap = argparse.ArgumentParser(description="Hidden-block benchmark (see the module docstring).")
    ap.add_argument("--workers", type=int, default=8, help="parallel processes")
    ap.add_argument("--positions", nargs="*", help="position ids (default: all benchmark positions)")
    ap.add_argument("--gaps", nargs="+", type=int, default=list(GAPS), help="gap lengths in samples")
    ap.add_argument("--seed", type=int, default=CFG.VALIDATION_SEED, help="seed of the hidden blocks")
    ap.add_argument("--ssa-ks", nargs="+", type=int, default=list(SSA_KS), help="SSA ranks")
    ap.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS),
                    choices=DEFAULT_METHODS + EXTRA_METHODS)
    ap.add_argument("--variant", default=None, help="sensitivity setting or ablation column")
    ap.add_argument("--max-missing", type=float, default=11.0,
                    help="positions with less than this %% of missing samples")
    ap.add_argument("--out", default=str(CFG.OUT_DIR / "benchmark"))
    ap.add_argument("--quick", action="store_true", help="one position, 30 and 92 d, one block each")
    args = ap.parse_args()

    opts = default_opts()
    opts.update(out=args.out, seed=args.seed, ssa_ks=list(args.ssa_ks),
                methods=list(args.methods), max_missing=args.max_missing)
    opts = apply_variant(opts, args.variant)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logd = out / "logs"; logd.mkdir(exist_ok=True)
    pos = args.positions or benchmark_positions(args.max_missing)
    gaps, trials = list(args.gaps), TRIALS
    if args.quick:
        pos, gaps, trials = pos[:1], [1440, 4416], 1
    print("positions:", pos, flush=True)
    print("methods:", opts["methods"], "variant:", opts["variant"], flush=True)

    # one job per (position, gap length) spreads the load better
    jobs = [(p, [g], trials, str(logd), opts) for g in sorted(gaps, reverse=True) for p in pos]
    if len(jobs) == 1 or args.workers == 1:
        res = [run_job(j) for j in jobs]
    else:
        from multiprocessing import Pool
        with Pool(min(args.workers, len(jobs))) as pool:
            res = []
            for r_ in pool.imap_unordered(run_job, jobs):
                print("done", r_, flush=True); res.append(r_)
    files = [out / f"trials_{p}_{g}.csv" for p in pos for g in gaps]
    df = pd.concat([pd.read_csv(f) for f in files if f.exists()], ignore_index=True)
    df.to_csv(out / "trials.csv", index=False)
    print(f"{len(df)} hidden blocks -> {out / 'trials.csv'}", flush=True)


if __name__ == "__main__":
    main()
