# Changelog

## Unreleased

- `combine_forecasts` / `inverse_mse_weights`: forecast combination
  baseline (simple average, or weights proportional to inverse
  validation MSE; zero-MSE models take all weight). On the
  synthetic benchmark, AR(32)+Kalman weights from a validation half
  (0.71/0.29) score RMSE 0.0141 m on the held-out half, between AR
  alone (0.0133 m) and Kalman alone (0.0213 m) -- combination
  honestly loses when one model dominates and errors correlate;
  README says so and warns weights must not be fit on test data

- `clark_west`: Clark-West (2007) test for nested forecast models
  (AR(32) vs AR(8), VAR vs diagonal restriction, with vs without
  exogenous inputs), where the Diebold-Mariano null distribution
  does not apply. Tests the adjusted MSPE differential that adds
  back the squared forecast gap, long-run variance to lag
  `horizon - 1`, one-sided Student-t p-value in favour of the
  large model, no SciPy. On the synthetic benchmark AR(8) vs
  AR(32) gives CW = 15.0 (p ~ 2e-46, n = 1000)

- `giacomini_white`: Giacomini-White (2006) test of conditional
  predictive ability -- whether the loss differential between two
  forecasts is predictable from instruments known at forecast time
  (default constant + lagged differential), the regime-switching
  question Diebold-Mariano's unconditional average cannot see.
  Bartlett-weighted long-run covariance to lag `horizon - 1`,
  chi-square p-value without SciPy. On the synthetic benchmark
  AR(32) vs Kalman gives Wald 244 (2 df, p ~ 1e-53), consistent
  with DM; the test suite also constructs the case DM misses
  (alternating-sign differential: DM p = 0.94, GW p < 1e-10)

- `diebold_mariano`: Diebold-Mariano (1995) test of equal predictive
  accuracy between two forecasts (squared or absolute loss), with
  long-run variance summed to lag `horizon - 1` for overlapping
  multi-step errors and the Harvey-Leybourne-Newbold (1997)
  small-sample correction; two-sided Student-t p-value computed
  without SciPy. On the synthetic benchmark AR(32) vs Kalman
  one-step gives DM = -15.6 (p < 1e-40, n = 1000), so the RMSE gap
  is not split luck; README warns that at this n significance is
  cheap and the effect size must be reported alongside

- `mase` / `rmsse`: scale-free errors against the in-sample naive
  forecast on the training segment (Hyndman & Koehler MASE and its
  squared twin), so heave/pitch/roll and different sea states are
  comparable and below 1 beats in-sample naive. On the synthetic
  benchmark AR(32) scores MASE 0.229 / RMSSE 0.234 and Kalman
  0.365 / 0.369, while persistence itself scores 1.180 / 1.170 out
  of sample -- the test segment is rougher than the training
  segment, documented in the README as a shift alarm

- `rolling_origin_backtest`: expanding-window backtest that refits a
  fresh model at each origin on past samples only (leakage-safe;
  `refit=False` freezes the first fit) and reports per-horizon
  RMSE/MAE/signed mean error. On synthetic heave (30 origins, 5 s
  horizon) AR(32) scores 0.0111 m at 0.1 s vs the single-split
  headline 0.0133 m -- split choice alone moves the number ~20%,
  documented in the README

- `NaiveModel`: persistence (`period=1`) and seasonal-naive
  (`period>1`, in samples) baselines with the same
  fit/predict_one/forecast shape as the other models. On the
  synthetic benchmark persistence scores one-step heave RMSE
  0.0665 m (AR(32): 0.0133 m); seasonal naive at the 8 s peak
  period scores 0.84 m -- broadband seas are not strictly
  periodic, documented in the README

- `resample_irregular`: linearly resample irregularly sampled data
  (AIS fixes, dropped MRU frames) onto a fixed-step grid for the
  fixed-step baselines; `max_gap` turns grid points inside a long
  silence into NaN instead of an invented straight line, NaN samples
  are not silently filled, and angular channels must be unwrapped
  first. On synthetic heave subsampled to ~0.5 s irregular intervals
  plus a 20 s dropout, resampling to 0.1 s gives RMSE 0.020 m where
  observed (93.1% of the grid); interpolating across the dropout
  instead scores RMSE 1.11 m there, worse than the heave std 0.70 m

- `load_ais_track` hardening after a Gemini review (each finding
  reproduced before fixing): UTF-8 BOM headers accepted, other
  vessels' bad rows no longer block a selected track, spreadsheet-
  mangled MMSI (`111111111.0`, leading zeros) matches, AIS
  "not available" sentinels `cog=360`/`heading=511` become NaN,
  heading range-checked, non-finite time/sog rejected

- `load_ais_track`: load one vessel's AIS track from a headed CSV
  (alias-matched columns, epoch or ISO 8601 timestamps read as UTC,
  rows sorted with duplicate fixes dropped, lat/lon and sog/cog
  range-checked); a multi-vessel file raises unless `mmsi=` selects
  one track, so vessels are never silently mixed. Sampling stays
  irregular -- resample before fixed-step models

- `load_csv_channels`: load a headed multi-channel CSV (e.g. an MRU
  log) as a name-to-array dict in requested order, ready to stack for
  `VARModel` / `quiescent_windows`; missing/duplicate columns and bad
  cells raise with column/row, and a loaded `time` column must be
  strictly increasing

- `ARXModel`: autoregression with an exogenous input channel (wave
  elevation -> heave), centred/scaled ridge, recursive forecast
  taking the exogenous window explicitly. Synthetic lagged-response
  check: one-step heave RMSE AR(32) 0.0319 m -> ARX(16, 16) with
  true wave input 0.0106 m; ARX fed pure noise 0.0358 m (worse than
  AR) -- README documents both and the leakage timing caveat

- `DirectVARModel`: direct per-horizon multi-step VAR (one ridge map
  per horizon, shared design matrix, no recursive error feedback).
  On the synthetic benchmark it ties recursive VAR at short leads
  (0.1 s heave RMSE 0.0137 both) and wins ~15% at 5 s
  (0.3138 vs 0.3715 m); README documents the horizon table

- `quiescent_windows`: multi-channel calm-window detection (all
  channels within absolute thresholds for at least a minimum
  duration) for go/no-go decisions such as landing or transfer;
  README documents the synthetic one-hour counts (reference sea
  state: 3 windows >= 5 s totalling 20.6 s; half amplitude 42% of
  the hour; double amplitude none)

- `VARModel`: joint multi-DOF vector autoregression (ridge, channels
  centred/scaled) with `examples/multi_dof.py`. On the synthetic
  benchmark, whose channels are independent by construction, VAR(32)
  ties independent AR(32) (heave RMSE 0.0136 vs 0.0135 m); with a
  pitch->heave coupling lag added it cuts heave RMSE ~24%
  (0.0137 vs 0.0180 m) -- README documents both

- `motion_sickness_dose` / `vomiting_incidence`: ISO 2631-1 Annex D
  motion-sickness dose value and estimated vomiting incidence from
  Wf-weighted vertical acceleration (worked anchor 0.35 m/s^2 x 1 h ->
  MSDV 21.0, 7%); README documents the unweighted synthetic screening
  numbers and the noisy-displacement double-differentiation caveat

- `conformal_interval` / `interval_coverage`: split-conformal
  prediction intervals from calibration residuals; on the synthetic
  benchmark nominal 90% covers 0.902 in-distribution but only 0.436
  under a rougher/noisier sea state (README documents both)

- CI: bump actions/checkout and actions/setup-python to v7 (Node 24,
  clears the Node 20 deprecation warnings), add Python 3.13 to the
  test matrix, and enable weekly Dependabot updates for GitHub Actions

- Fix `LinearWindowModel` intercept bias (Gemini-assisted review): the
  ridge fit centred targets but not features, so series with a nonzero
  offset (e.g. draft) were systematically biased (offset benchmark RMSE
  0.152 -> 0.013 m); regression test added
- `load_csv_series` accepts a header name (`column="heave"`), skips
  blank lines and reports bad cells with their row number
- `examples/horizon_benchmark.py`: multi-horizon (0.1-5 s) RMSE decay
  for AR / ridge / Kalman, with the table in the README

- Cross-sea-state generalisation: `synthetic_wave_motion` gains
  `period_scale` / `amplitude_scale` / `noise_scale` sea-state factors
  (defaults reproduce the reference benchmark exactly);
  `examples/generalization.py` trains AR(32)/Kalman on the reference
  sea state and reports RMSE/nRMSE in shifted sea states; README gains
  the results table, a vision-input roadmap note and related projects

- Robustness pass (Gemini-assisted review): input validation for
  `ARModel` / `LinearWindowModel` / `make_windows` / metrics shape
  checks, overflow-safe GRU sigmoid, Joseph-form Kalman covariance
  update; `make_windows` vectorized with `sliding_window_view`
  (~7x faster on long series)

- `KalmanModel`: constant-velocity Kalman filter baseline with noise
  levels estimated from the training series (synthetic benchmark:
  RMSE 0.0209 m, correlation 0.9998, one-step heave)

## 0.1.0 — 2026-12-14

- Initial release: synthetic wave-driven motion generator,
  sliding-window datasets, CSV loading
- Baselines: AR (least squares), ridge linear window model,
  pure-NumPy GRU with manual BPTT + Adam
- Metrics: RMSE, MAE, correlation
