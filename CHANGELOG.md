# Changelog

## Unreleased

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
