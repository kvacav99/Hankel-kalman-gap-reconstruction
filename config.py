"""Settings of the pipeline.

Every quantity of the method and of the benchmark is fixed here, before any
experiment is run. Paths can be changed with environment variables:

  DEMAND_DATA_DIR   folder with the demand files, one CSV per position (default ./data)
  DEMAND_OUT_DIR    folder for all outputs                                  (default ./outputs)
  DEMAND_REGIONS    JSON file with the coordinates of each region          (default ./regions.json)

templates/regions.example.json shows the format of regions.json. Each key is
a region name; it is the prefix of the position files (<region>__<position>.csv)
and the name of the weather file outputs/exog/<region>.csv.
"""
import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("DEMAND_DATA_DIR", str(BASE_DIR / "data")))
OUT_DIR = Path(os.environ.get("DEMAND_OUT_DIR", str(BASE_DIR / "outputs")))
_REG = Path(os.environ.get("DEMAND_REGIONS", str(BASE_DIR / "regions.json")))
REGIONS = json.loads(_REG.read_text(encoding="utf-8")) if _REG.is_file() else {}

# Time grid
SAMPLING_MINUTES = 30
DAILY_PERIOD = 48           # samples per day

# Screening (reliability mask)
MAD_THRESHOLD = 6.0         # robust z-score threshold, per half-hour slot

# Slow channel
DECOMP_ITERATIONS = 2       # passes of the profile/level updates
RIDGE_LAMBDA = 1.0          # ridge penalty of the weather regression
LLT_DELTA = 0.9             # damping of the trend slope
LLT_P00 = (1e4, 1e2)        # initial state covariance (level, slope)
LLT_R_GRID = (0.05, 0.15, 0.30, 0.60, 1.00)   # sqrt(R_Lambda) / sd, maximum-likelihood grid
LLT_QMU_GRID = (0.03, 0.08, 0.15, 0.25, 0.40) # sqrt(Q_mu) / sd, maximum-likelihood grid
LLT_QTAU_FRAC = 0.002       # sqrt(Q_tau) / sd, fixed

# Fast channel
WINDOW_L = 48               # delay-embedding length (one day)
RANK_R = 20                 # rank of the reduced model
MIN_RELIABLE_SEGMENT = 7 * DAILY_PERIOD   # shortest segment used in the mosaic
Q_EPS = 1e-9                # small term added to the process noise
RTS_WINDOW_DAYS = 45        # the fast smoother runs within +-45 days of the gap

# Weather regressors theta_d
WEATHER_VARS = ["temperature_2m", "relative_humidity_2m", "precipitation"]
CDD_BASE_C = 22.0           # base temperature of the cooling degree-days
USE_EXOGENOUS = True
THETA_COLUMNS = ["t_mean", "cdd", "precip_sum"]
# Fixed-date holidays as "MM-DD" strings, for example ["01-01", "12-25"].
# Fill in the holidays of your country; they are treated like weekend days.
HOLIDAYS_FIXED = []

# Benchmark
VALIDATION_SEED = 2026      # seed of the hidden blocks (the study also uses 11 and 12)


def ensure_dirs():
    """Create the output folders."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ("positions", "exog", "benchmark"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)


def slow_kwargs():
    """Settings of core.slow_channel as a dict."""
    return dict(ridge=RIDGE_LAMBDA, delta=LLT_DELTA, R_grid=LLT_R_GRID,
                Qmu_grid=LLT_QMU_GRID, q_tau_frac=LLT_QTAU_FRAC, P00_diag=LLT_P00)


def theta_for(position_id, ts):
    """Daily weather regressors of one position (None if not used)."""
    if not USE_EXOGENOUS:
        return None
    from gapfill.core import load_theta
    region = position_id.split("__")[0]
    return load_theta(OUT_DIR / "exog" / (region + ".csv"), ts, THETA_COLUMNS)
