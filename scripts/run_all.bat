@echo off
REM Every run of the study, in order. Run from the repository folder after
REM steps 1 and 2 (see README.md). Each run writes to its own folder in outputs\.
REM The whole sequence takes several hours; SSA and SAITS are the slowest parts.
setlocal
set W=8
set B=python scripts\03_benchmark.py --workers %W%
set O=outputs

REM main benchmark: 11 positions, 6 lengths, seed 2026, methods (a)-(f)
%B% --out %O%\benchmark

REM 14-day gaps with all methods
%B% --gaps 672 --methods proposed slow_only sensitivity blending baseline ssa profile profile_weather baseline_anchored profile_anchored sameperiod_years --out %O%\gap14d

REM SSA with the extended rank grid (2, 3, 30, 40; ranks 5, 10, 20 are in the main run)
%B% --methods ssa --ssa-ks 2 3 30 40 --gaps 24 96 336 672 1440 2880 4416 --out %O%\ssa_grid

REM baselines (g), (h-a), (h-b), (i) at the six lengths of the main run
%B% --methods profile_weather baseline_anchored profile_anchored sameperiod_years --out %O%\baselines

REM ablations A1-A4 and the profile with seven day types (A5)
for %%V in (abl_noweather abl_longestseg abl_ramp abl_ar48 prop_7daytypes) do %B% --methods proposed slow_only --variant %%V --out %O%\ablations\%%V

REM repetitions with other draws of the hidden blocks
for %%S in (11 12) do (
    %B% --seed %%S --methods proposed slow_only blending baseline profile --out %O%\seed%%S
    %B% --seed %%S --methods ssa --ssa-ks 5 10 20 --out %O%\seed%%S_ssa
)

REM sensitivity: one setting changed at a time
for %%V in (delta_0.8 delta_0.95 qtau_frac_0.001 qtau_frac_0.004 ridge_0.1 ridge_10 rts_window_days_30 rts_window_days_90 mad_4 mad_8) do %B% --methods proposed slow_only --variant %%V --out %O%\sensitivity\%%V

REM SAITS (j), in its own environment
.venv_saits\Scripts\python scripts\04_saits.py

REM statistics of the main run with SAITS
python scripts\05_statistics.py --trials %O%\benchmark\trials.csv --saits %O%\benchmark\saits\trials_saits.csv
endlocal
