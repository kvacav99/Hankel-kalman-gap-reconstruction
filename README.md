# Reconstruction of long gaps in half-hourly electricity demand records

This repository contains the code of a study on how to fill gaps of up to three months in half-hourly demand records of an electricity distribution network. The gaps of interest are whole months in which no delivery position reported data, so the demand has to be rebuilt from the series' own past and future and from weather data.

The method splits the demand into two parts, each handled by a state-space model and a Kalman smoother:

1. The slow channel estimates the daily level. The daily mean demand is regressed on daily weather (ridge regression on temperature, cooling degree-days and precipitation). What the weather does not explain follows a damped local linear trend. A Kalman filter and a Rauch–Tung–Striebel (RTS) smoother fill the days without data.
2. The fast channel models the variation within the day. The residual after removing the level and a daily profile is modelled with a reduced delay-embedded dynamic mode decomposition (DMD). The model is identified on a *mosaic Hankel matrix*: one Hankel matrix per reliable segment of the record, placed side by side, so no sample is ever filled before identification. The same filter and smoother fill the gap from both of its edges.
3. Both smoothers return a variance, so every reconstructed sample has a standard deviation.

The repository also contains the benchmark used to evaluate the method: blocks of known data are hidden, every method reconstructs them, and the errors are compared.

## Contents

```
gapfill/                      the method, as a small Python package
    core.py                   screening, slow channel, fast channel, smoothers
    proposed.py               complete method (reconstruct_gap) and its ablations
    baselines.py              competing methods of the benchmark
scripts/                      the pipeline, numbered in the order it runs
    01_ingest_positions.py    raw files -> one clean series per delivery position
    02_download_weather.py    daily weather from the ERA5 reanalysis (Open-Meteo)
    03_benchmark.py           hidden-block benchmark
    04_saits.py               deep-learning competitor (SAITS), separate environment
    05_statistics.py          means, medians, bootstrap intervals, equivalence test
    06_plot_results.py        error against gap length
    run_all.bat, run_all.sh   every run of the study, in one file
examples/
    quick_example.py          reconstruct two hidden blocks of a synthetic series
    make_synthetic_dataset.py synthetic data in the format of step 1
    synthetic_data.py         generator of the synthetic series
templates/                    templates of the private configuration files
config.py                     every setting of the method and of the benchmark
```

## Installation

Python 3.8 or later. From the repository folder:

```
pip install -r requirements.txt
```

The SAITS competitor needs PyTorch and PyPOTS 0.7.1 (the last version that imports on Python 3.8). Install them in a separate environment so the main one is not affected:

```
python -m venv .venv_saits
.venv_saits\Scripts\activate          (Windows)   or   source .venv_saits/bin/activate
pip install -r requirements-saits.txt
```

## Quick start

The demand records of the study cannot be shared (see *Data* below), so the quickest test uses synthetic data:

```
python examples/quick_example.py
```

In a few seconds it builds two years of synthetic demand with one missing month, hides a 30-day and a 2-day block, reconstructs them and prints the error and the coverage of the 95 % band. It also saves `examples/quick_example.png`. The synthetic series follows the structure the method assumes, so the example shows how to use the code; the accuracy on real records is the one reported in the study.

To reconstruct a gap in your own series, call the method directly:

```python
from gapfill import reconstruct_gap

# y: half-hourly demand with NaN where missing, starting at 00:00
# ts: pandas.DatetimeIndex of y; theta: daily weather (n_days x 3) or None
# s0, e0: first and last index of the gap
y_hat, sigma, slow_only = reconstruct_gap(y, ts, theta, s0, e0, holidays=["01-01", "12-25"])
```

## Running the pipeline

Run every command from the repository folder. All outputs go to `outputs/` (change it with the environment variable `DEMAND_OUT_DIR`).

### Step 1. Clean series

Put one CSV file per delivery position in `data/`, named `<region>__<position>.csv` (for example `north__P1.csv`), with the columns `timestamp` and `power_mw`. Copy `templates/regions.example.json` to `regions.json` and write the coordinates and time zone of each region; they are used to download the weather in step 2. Write the fixed-date holidays of your country in `HOLIDAYS_FIXED` in `config.py`. Then

```
python scripts/01_ingest_positions.py
```

The script places every series on a regular half-hourly grid, computes the reliability mask and writes one file per position to `outputs/positions/` and the list `outputs/position_inventory.csv`.

### Step 2. Weather

```
python scripts/02_download_weather.py
```

This needs internet access. Without weather data, set `USE_EXOGENOUS = False` in `config.py`.

### Step 3. Benchmark

```
python scripts/03_benchmark.py --workers 8
python scripts/03_benchmark.py --quick                 (a short test: one position, two blocks)
```

The SSA competitor is by far the slowest part. To try the benchmark without SSA, add `--methods proposed slow_only blending baseline profile`.

### Step 4. SAITS

In its own environment, after step 3:

```
python scripts/04_saits.py
```

### Steps 5 and 6. Statistics and figure

```
python scripts/05_statistics.py --saits outputs/benchmark/saits/trials_saits.csv
python scripts/06_plot_results.py
```

### The whole pipeline on synthetic data

To see every step run without real data:

```
python examples/make_synthetic_dataset.py
python scripts/03_benchmark.py --gaps 96 1440 --workers 4
python scripts/05_statistics.py
```

## Reproducing the runs of the study

`scripts/run_all.bat` (Windows) and `scripts/run_all.sh` (Linux, macOS) contain every run of the study: the main benchmark, the 14-day length, the extended SSA rank grid, the additional baselines, the five ablations, the profile with seven day types, the repetitions with seeds 11 and 12, the sensitivity analysis and SAITS. Each run writes to its own folder in `outputs/`. The extended SSA rank grid runs separately; to use it in the statistics, add its columns `ssa_k2`, `ssa_k3`, `ssa_k30` and `ssa_k40` to `outputs/benchmark/trials.csv` (matching position, gap and start) before step 5. All settings are fixed in `config.py` before any block is hidden; the only choice made after the runs is the best SSA rank at each gap length, which favours that competitor.

The method's settings are:

| setting | value |
|---|---|
| delay-embedding length L, rank r, profile/level passes | 48, 20, 2 |
| shortest segment in the mosaic | 7 days |
| profile cells | 48 slots × 2 day types × 12 months |
| outlier threshold | robust z-score 6, per slot |
| ridge penalty; slope damping | 1; 0.9 |
| maximum-likelihood grids for sqrt(R)/sd, sqrt(Q_mu)/sd | 0.05–1.00; 0.03–0.40 (5 values each) |
| sqrt(Q_tau)/sd | 0.002 |
| window of the fast smoother | ±45 days around the gap |

## Data

The demand records used in the study are not part of this repository. The weather data are public (ERA5 through Open-Meteo).

## License

MIT, see `LICENSE`. If you use this code, please cite it as indicated in `CITATION.cff`.
