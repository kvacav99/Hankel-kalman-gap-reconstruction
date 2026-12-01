"""
Step 4. Deep-learning competitor (j): SAITS, trained with PyPOTS.

SAITS needs PyTorch and PyPOTS 0.7.1, so it runs in a separate environment
(see requirements-saits.txt and README.md). A GPU is used if available.

Protocol
--------
* Gap lengths 24, 96 and 336 samples (12 h, 2 d, 7 d), on the same hidden
  blocks as the benchmark (read from outputs/benchmark/trials.csv).
* One model per delivery position. Before any window is built, all hidden
  blocks of that position (all three lengths) and all unreliable samples are
  set to missing, so the network never sees the values it is evaluated on.
* Six inputs per time step: normalised demand, sine and cosine of the
  half-hour slot, sine and cosine of the day of the week, and the normalised
  daily mean temperature (repeated over the 48 slots of the day).
* Windows of 14 days (672 steps) with a stride of one day. The last 10 % of
  the windows in time are used for early stopping; training windows that
  overlap them are dropped.
* Training mask (default): in every window and epoch one contiguous block of
  the demand, of length 24, 96 or 336 drawn at random and at a random
  position, is removed and used as the imputation target, so that training
  matches the contiguous gaps of the test. The validation windows hide one
  block in the same way. With --point-mask the PyPOTS default is used
  instead (20 % of the observed values removed at random); this gave much
  higher errors on contiguous gaps.
* Architecture of the PyPOTS documentation example (2 layers, d_model 256,
  4 heads, d_k = d_v = 64, d_ffn 128, no dropout), at most 50 epochs,
  patience 5. No setting is tuned on the hidden blocks.
* To impute a block, the 14-day window centred on the block is used, with the
  block missing, and the output is de-normalised.

Output (in --out, default outputs/benchmark/saits)
------
  trials_saits.csv   NRMSE [%], RMSE and MAE [MW] of every block
  samples_saits.npz  per-sample errors
  saits_config.json  versions, settings and training time per position

Run (in the SAITS environment)
---
  python scripts/04_saits.py
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as CFG                                   # noqa: E402

POS = CFG.OUT_DIR / "positions"
TRIALS = CFG.OUT_DIR / "benchmark" / "trials.csv"
DAILY = 48
N_STEPS, STRIDE = 14 * DAILY, DAILY
VAL_FRAC, VAL_HIDE = 0.10, 0.10
MIN_OBS_FRAC = 0.10            # windows with less than 10 % observed demand are dropped
SEED = 2026
ARCH = dict(n_layers=2, d_model=256, n_heads=4, d_k=64, d_v=64, d_ffn=128, dropout=0.0)
BATCH = 32
BLOCK_LENS = (24, 96, 336)


def install_block_mask():
    """Replace the SAITS training dataset of PyPOTS 0.7.1 by a version that
    removes one contiguous block of the demand (input 0) in every window."""
    import torch
    import pypots.imputation.saits.model as sm
    from pypots.imputation.saits.data import DatasetForSAITS
    from pygrinder import fill_and_get_mask_torch

    class DatasetForSAITSBlock(DatasetForSAITS):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self._gen = torch.Generator().manual_seed(SEED)

        def _fetch_data_from_array(self, idx):
            if self.return_X_ori:                        # validation set: fixed masks
                return super()._fetch_data_from_array(idx)
            X_ori = self.X[idx].clone()
            X = X_ori.clone()
            L = BLOCK_LENS[int(torch.randint(len(BLOCK_LENS), (1,), generator=self._gen))]
            s = int(torch.randint(0, X.shape[0] - L + 1, (1,), generator=self._gen))
            X[s:s + L, 0] = float("nan")
            X, missing_mask = fill_and_get_mask_torch(X)
            X_ori, X_ori_missing_mask = fill_and_get_mask_torch(X_ori)
            indicating_mask = (X_ori_missing_mask - missing_mask).to(torch.float32)
            sample = [torch.tensor(idx), X, missing_mask, X_ori, indicating_mask]
            if self.return_y:
                sample.append(self.y[idx].to(torch.long))
            return sample

    sm.DatasetForSAITS = DatasetForSAITSBlock


def features(uid, hide):
    """Input matrix (n x 6) of one position, with the hidden samples missing."""
    d = pd.read_csv(POS / (uid + ".csv"), parse_dates=["timestamp"])
    ts = pd.DatetimeIndex(d["timestamp"])
    y = d["power_mw"].to_numpy(float)
    rel = d["is_reliable"].to_numpy() == 1
    vis = rel & ~hide
    mu, sd = float(np.mean(y[vis])), float(np.std(y[vis]))
    yn = np.where(vis, (y - mu) / sd, np.nan)
    slot = d["intraday_slot"].to_numpy(int)
    dow = ts.dayofweek.to_numpy()
    region = uid.split("__")[0]
    ex = pd.read_csv(CFG.OUT_DIR / "exog" / (region + ".csv"), parse_dates=["date"]).set_index("date")
    tm = ex["t_mean"].reindex(pd.DatetimeIndex(ts.floor("D"))).interpolate().bfill().ffill().to_numpy()
    tm = (tm - tm.mean()) / tm.std()
    X = np.column_stack([yn, np.sin(2 * np.pi * slot / DAILY), np.cos(2 * np.pi * slot / DAILY),
                         np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7), tm]).astype(np.float32)
    return X, y, rel, mu, sd


def windows(X):
    starts = np.arange(0, len(X) - N_STEPS + 1, STRIDE)
    W = np.stack([X[s:s + N_STEPS] for s in starts])
    keep = np.mean(np.isfinite(W[:, :, 0]), axis=1) >= MIN_OBS_FRAC
    return W[keep], starts[keep]


def run_position(uid, blocks, gaps, epochs, device, out_log, block_mask=True):
    import torch
    from pypots.imputation import SAITS
    n = len(pd.read_csv(POS / (uid + ".csv"), usecols=["power_mw"]))
    hide = np.zeros(n, bool)
    for _, r in blocks.iterrows():                      # every hidden block, all lengths
        hide[int(r.start):int(r.start) + int(r.gap)] = True
    X, y, rel, mu, sd = features(uid, hide)
    W, st = windows(X)
    cut = st[int(np.floor((1 - VAL_FRAC) * len(st)))]
    tr = W[st + N_STEPS <= cut]
    va_ori = W[st >= cut].copy()
    rng = np.random.default_rng(SEED)
    va = va_ori.copy()
    obs = np.isfinite(va[:, :, 0])
    if block_mask:                                      # one contiguous block per window
        hid = np.zeros_like(obs)
        for i in range(len(va)):
            L = BLOCK_LENS[int(rng.integers(len(BLOCK_LENS)))]
            s = int(rng.integers(0, N_STEPS - L + 1))
            hid[i, s:s + L] = True
        hid &= obs
    else:
        hid = obs & (rng.random(obs.shape) < VAL_HIDE)
    va[:, :, 0][hid] = np.nan
    torch.manual_seed(SEED); np.random.seed(SEED)
    model = SAITS(n_steps=N_STEPS, n_features=X.shape[1], batch_size=BATCH, epochs=epochs,
                  patience=min(5, epochs - 1) or None, device=device, num_workers=0, **ARCH)
    t0 = time.time()
    model.fit(train_set={"X": tr}, val_set={"X": va, "X_ori": va_ori})
    t_train = time.time() - t0
    ep = getattr(model, "best_epoch", None)

    # imputation of every hidden block with the window centred on it
    rows, samples = [], {}
    bl = blocks[blocks.gap.isin(gaps)].sort_values(["gap", "start"])
    batch, meta = [], []
    for _, r in bl.iterrows():
        s0, g = int(r.start), int(r.gap)
        a = int(np.clip(s0 + g // 2 - N_STEPS // 2, 0, n - N_STEPS))
        w = X[a:a + N_STEPS].copy()
        w[s0 - a:s0 - a + g, 0] = np.nan
        batch.append(w); meta.append((r, a))
    imp = model.predict({"X": np.stack(batch)})["imputation"]
    for (r, a), wi in zip(meta, imp):
        s0, g = int(r.start), int(r.gap)
        pred = wi[s0 - a:s0 - a + g, 0] * sd + mu
        err = pred - y[s0:s0 + g]
        rmse = float(np.sqrt(np.mean(err ** 2)))
        rows.append(dict(position=uid, gap=g, start=s0, saits=100 * rmse / float(r.scale_MW),
                         saits_rmse_MW=rmse, saits_mae_MW=float(np.mean(np.abs(err)))))
        samples[f"{g}_{s0}_err_saits"] = err.astype(np.float32)
    info = dict(n_train_windows=int(len(tr)), n_val_windows=int(len(va)),
                n_val_hidden=int(hid.sum()), best_epoch=None if ep is None else int(ep),
                train_seconds=round(t_train, 1), n_blocks=len(rows))
    out_log.write(f"{uid}: {info}\n"); out_log.flush()
    return rows, samples, info


def main():
    ap = argparse.ArgumentParser(description="SAITS competitor (see the module docstring).")
    ap.add_argument("--positions", nargs="*")
    ap.add_argument("--gaps", nargs="+", type=int, default=[24, 96, 336])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--point-mask", action="store_true",
                    help="train with the PyPOTS default mask (scattered values) instead of blocks")
    ap.add_argument("--threads", type=int, default=None, help="torch.set_num_threads")
    ap.add_argument("--out", default=str(CFG.OUT_DIR / "benchmark" / "saits"))
    a = ap.parse_args()
    import torch
    import pypots
    if a.threads:
        torch.set_num_threads(a.threads)
    block_mask = not a.point_mask
    if block_mask:
        install_block_mask()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tri = pd.read_csv(TRIALS)
    tri = tri[tri.gap.isin([24, 96, 336])]              # the three lengths are always hidden
    pos = a.positions or sorted(tri.position.unique())
    rows, samples, per = [], {}, {}
    t_all = time.time()
    with open(out / "saits_run.log", "a", encoding="utf-8") as lg:
        lg.write(f"--- {time.ctime()} device={device} epochs={a.epochs} positions={len(pos)} "
                 f"block_mask={block_mask}\n")
        for uid in pos:
            r_, s_, info = run_position(uid, tri[tri.position == uid], a.gaps, a.epochs, device, lg,
                                        block_mask=block_mask)
            rows += r_; samples.update(s_); per[uid] = info
            pd.DataFrame(rows).to_csv(out / "trials_saits.csv", index=False)
            np.savez_compressed(out / "samples_saits.npz", **samples)
    cfg = dict(pypots_version=pypots.__version__, torch_version=torch.__version__,
               device=device, gpu=(torch.cuda.get_device_name(0) if device == "cuda" else None),
               model="SAITS", architecture=ARCH, batch_size=BATCH, epochs=a.epochs, patience=5,
               n_steps=N_STEPS, stride=STRIDE, val_fraction=VAL_FRAC, min_obs_fraction=MIN_OBS_FRAC,
               seed=SEED, gaps=a.gaps, block_mask=block_mask,
               features=["demand_z", "sin_slot", "cos_slot", "sin_dow", "cos_dow", "t_mean_z"],
               per_position=per, total_seconds=round(time.time() - t_all, 1))
    (out / "saits_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    main()
