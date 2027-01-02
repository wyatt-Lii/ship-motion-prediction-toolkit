# Ship Motion Prediction Toolkit

[![tests](https://github.com/wyatt-Lii/ship-motion-prediction-toolkit/actions/workflows/tests.yml/badge.svg)](https://github.com/wyatt-Lii/ship-motion-prediction-toolkit/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![NumPy only](https://img.shields.io/badge/dependencies-NumPy%20only-orange.svg)](pyproject.toml)

Baseline toolkit for short-term ship motion prediction (heave / pitch / roll),
built for research prototyping: data utilities, classical and neural
baselines, synthetic wave-driven motion, and evaluation metrics.
Only dependency: NumPy.

![AR(32) one-step heave prediction](docs/assets/prediction.png)

## Install

```bash
# install straight from GitHub (not on PyPI yet):
pip install git+https://github.com/wyatt-Lii/ship-motion-prediction-toolkit.git
# or from a clone, editable:
git clone https://github.com/wyatt-Lii/ship-motion-prediction-toolkit.git
cd ship-motion-prediction-toolkit && pip install -e .
# or run the example straight from a clone, no install needed:
python examples/quickstart.py
```

Requires Python 3.10+ (CI-tested on 3.10–3.12); sole dependency NumPy.

On the bundled synthetic benchmark (seed 0, 0.1 s-ahead heave),
AR(32) reaches RMSE 0.0133 m, MAE 0.0106 m, correlation 0.9999;
the constant-velocity Kalman baseline reaches RMSE 0.0209 m,
MAE 0.0168 m, correlation 0.9998. The floor both must beat,
persistence (`NaiveModel`, next = last value), is RMSE 0.0665 m;
seasonal naive at the 8 s peak period (80 samples) is far worse
(RMSE 0.84 m) -- broadband wave motion is not strictly periodic,
so repeating one cycle ago is no baseline at all here.

## Quickstart

```python
from ship_motion import synthetic_wave_motion, ARModel, evaluate

data = synthetic_wave_motion(n=3000, dt=0.1, seed=0)
heave = data["heave"]
model = ARModel(order=32).fit(heave[:2000])
preds = [model.predict_one(heave[2000+i-32:2000+i]) for i in range(1000)]
print(evaluate(heave[2000:], preds))   # RMSE / MAE / correlation
print(model.forecast(heave[-32:], steps=10))
```

## What's inside

- `ship_motion.data` — CSV loading (`load_csv_series` for one column,
  `load_csv_channels` for a headed multi-channel MRU log, returned as a
  name-to-array dict with a strictly-increasing `time` check;
  `load_ais_track` for one vessel's AIS CSV -- alias-matched columns,
  ISO/epoch timestamps sorted and de-duplicated, multi-vessel files
  must select an `mmsi` explicitly; `resample_irregular` puts such
  irregular samples on a fixed-step grid, with `max_gap` leaving
  long silences as NaN instead of interpolating across them),
  sliding-window datasets,
  synthetic wave motion generator (JONSWAP-like component spread)
- `ship_motion.models` — `NaiveModel` (persistence / seasonal-naive
  floor every model should beat), `ARModel` (least-squares autoregression),
  `VARModel` (joint multi-DOF vector autoregression, ridge),
  `DirectVARModel` (direct per-horizon multi-step VAR),
  `ARXModel` (autoregression with an exogenous input, e.g. wave
  elevation driving heave),
  `LinearWindowModel` (ridge), `KalmanModel` (constant-velocity Kalman
  filter, noise levels estimated from the training series), `SimpleGRU`
  (pure-NumPy GRU with manual BPTT + Adam, for teaching/baselines;
  use PyTorch for production)
- `ship_motion.metrics` — RMSE, MAE, correlation, `evaluate()`,
  scale-free MASE/RMSSE against the in-sample naive forecast
  (`mase`, `rmsse`), split-conformal prediction intervals
  (`conformal_interval`,
  `interval_coverage`), rolling-origin backtests
  (`rolling_origin_backtest`), Diebold-Mariano equal-accuracy tests
  (`diebold_mariano`), conditional predictive-ability tests
  (`giacomini_white`), Clark-West nested-model tests
  (`clark_west`), forecast combination (`combine_forecasts`,
  `inverse_mse_weights`), motion-sickness dose (`motion_sickness_dose`,
  `vomiting_incidence`, ISO 2631-1 Annex D)
- `examples/` — `quickstart.py`, `generalization.py` (cross-sea-state),
  `horizon_benchmark.py` (multi-horizon decay), `multi_dof.py`
  (joint VAR vs independent AR); `tests/` (pytest)

## Cross-sea-state generalisation

`synthetic_wave_motion` takes `period_scale` / `amplitude_scale` /
`noise_scale` sea-state factors (all 1.0 = reference benchmark).
`examples/generalization.py` fits AR(32) and the Kalman baseline on the
reference sea state and evaluates them one-step-ahead in shifted sea
states (nRMSE = RMSE / test std):

| sea state | heave std (m) | AR(32) RMSE | AR nRMSE | Kalman RMSE | Kalman nRMSE |
|---|---|---|---|---|---|
| reference | 0.716 | 0.0135 | 0.019 | 0.0203 | 0.028 |
| calmer (amp x0.5) | 0.358 | 0.0131 | 0.037 | 0.0168 | 0.047 |
| rougher (amp x2) | 1.432 | 0.0149 | 0.010 | 0.0306 | 0.021 |
| shorter waves (period x0.75) | 0.698 | 0.0249 | 0.036 | 0.0275 | 0.039 |
| longer waves (period x1.25) | 0.708 | 0.0139 | 0.020 | 0.0175 | 0.025 |
| noisier sensors (noise x3) | 0.717 | 0.0390 | 0.054 | 0.0482 | 0.067 |
| rough + short + noisy | 1.396 | 0.0577 | 0.041 | 0.0650 | 0.047 |

Amplitude shift alone barely hurts (the dynamics are near-linear);
shorter wave periods and sensor noise are what degrade both baselines.
Reproduce with `python examples/generalization.py`.

## Multi-horizon benchmark

One-step scores flatter every model; usable lead time is what matters.
`examples/horizon_benchmark.py` (heave, reference sea state, held-out
RMSE in metres; ridge is trained directly per horizon, AR/Kalman are
propagated recursively):

| horizon | AR(32) | Ridge | Kalman |
|---|---|---|---|
| 0.1 s | 0.0133 | 0.0133 | 0.0201 |
| 0.5 s | 0.0252 | 0.0262 | 0.1054 |
| 1.0 s | 0.0595 | 0.0594 | 0.3158 |
| 2.0 s | 0.1710 | 0.1669 | 1.0123 |
| 5.0 s | 0.3517 | 0.3010 | 3.2828 |

The constant-velocity Kalman baseline is competitive one step ahead but
diverges at longer horizons (it extrapolates velocity, not oscillation)
— exactly the failure mode a learned dynamics model must beat.

## Prediction intervals (uncertainty)

A point forecast says nothing about how wrong it may be.
`conformal_interval(y_cal, yhat_cal, yhat, level=0.9)` builds a
split-conformal interval from calibration residuals (finite-sample
corrected quantile, no distributional assumptions). On the synthetic
benchmark (AR(32), calibrated on 1000 held-out points, tested on the
next 1000): nominal 90% gives half-width 0.0225 m and empirical
coverage 0.902. Calibrated on the reference sea state but tested in a
rougher, noisier one (amplitude x2, noise x3), coverage collapses to
0.436 — intervals must be recalibrated per sea state, which is exactly
the failure mode a world-model / adaptive approach has to fix.

## Motion-sickness dose (application layer)

Forecasts earn their keep when they feed a decision. `motion_sickness_dose`
implements the ISO 2631-1 Annex D dose value
`MSDV = sqrt(integral of a_w^2 dt)` (m/s^1.5) from frequency-weighted
(Wf) vertical acceleration, and `vomiting_incidence` maps it to the
estimated percentage of unadapted adults who may vomit (`MSDV / 3`,
capped at 100%). Sanity anchor: a constant weighted 0.35 m/s^2 for one
hour gives MSDV 21.0 and 7% incidence.

On the synthetic benchmark (noise-free heave, double-differentiated,
**unweighted** — a screening number only, since Wf attenuates away from
~0.17 Hz), two hours gives MSDV 45.8 / ~15% incidence in the reference
sea state and 91.6 / ~31% at double amplitude. Caveat found the hard
way: double-differentiating noisy displacement inflates the dose badly
(sensor noise dominates the second derivative) — feed measured or
smoothed, Wf-weighted acceleration for a standards-grade value.

## Joint multi-DOF prediction (VAR)

`VARModel(order, alpha)` fits all channels at once by ridge regression
(channels centred/scaled first, since heave is in metres and pitch/roll
in degrees), so cross-DOF coupling can help. `examples/multi_dof.py`
compares one-step RMSE against independent AR(32) per channel
(train 3000, test 2000, seed 0):

| channel | AR(32) | VAR(32) | AR(32), coupled | VAR(32), coupled |
|---|---|---|---|---|
| heave (m) | 0.0135 | 0.0136 | 0.0180 | 0.0137 |
| pitch (deg) | 0.0390 | 0.0399 | 0.0390 | 0.0398 |
| roll (deg) | 0.0645 | 0.0648 | 0.0645 | 0.0649 |

The synthetic generator draws each channel's phases independently, so
there is no coupling to exploit and VAR merely ties AR. Add a realistic
cross-DOF lag (heave responding to pitch 0.5 s earlier) and VAR cuts
heave RMSE by ~24% while AR, blind to pitch, degrades. Lesson: judge
joint models on measured, coupled MRU data — independent-channel
synthetics cannot show their value either way.

For multi-step joint forecasts, `DirectVARModel(order, horizon)`
fits one ridge map per horizon instead of recursing the one-step
VAR, so forecast errors never feed back as inputs. Heave RMSE on
the synthetic benchmark (train 3000, test origins every 0.5 s,
order 32):

| horizon | recursive VAR | direct VAR |
|---|---|---|
| 0.1 s | 0.0137 | 0.0137 |
| 0.5 s | 0.0275 | 0.0273 |
| 1.0 s | 0.0635 | 0.0625 |
| 2.0 s | 0.1803 | 0.1776 |
| 5.0 s | 0.3715 | 0.3138 |

Direct and recursive tie at short leads (at h = 1 they are the same
model); the direct maps only pull ahead once recursion error
compounds, ~15% at 5 s here, at the cost of `horizon` times the
parameters and no forecasts beyond the fitted horizon.

## Exogenous input (ARX): wave in, motion out

`ARXModel(order, exog_order)` predicts `y_t` from past `y` plus an
exogenous series `u` at lags `0..exog_order-1` -- wave elevation from
an upwave gauge, radar or camera features driving heave, which
responds with a lag, so the current wave sample is known at
prediction time. That timing is the whole model: if `u_t` is not
really available when predicting `y_t`, shift `u` first or the score
is leakage. Multi-step `forecast` likewise needs `u` over the
forecast window supplied.

Synthetic check (heave = 0.7*eta delayed 0.5 s + 0.3*eta delayed
1.5 s + 0.01 m noise, train 4000, test 2000, seed 1), one-step
heave RMSE: AR(32) 0.0319 m, ARX(16, 16) with the true wave input
0.0106 m (near the noise floor), ARX fed pure noise instead
0.0358 m -- worse than AR. An exogenous channel only pays if it
really drives the motion; this is the linear skeleton of the
vision-conditioned route in the roadmap.

## Quiescent windows (go / no-go)

Many operations do not need a forecast curve, they need a calm window:
landing, personnel transfer and crane lifts all wait for heave, pitch
and roll to stay inside limits together for long enough.
`quiescent_windows(channels, thresholds, dt, min_duration)` returns
the maximal `(start_s, end_s)` runs where every channel is within its
absolute threshold (no defaults -- limits are operation-specific).
Run it on a forecast to plan, on measured motion to audit.

On one synthetic hour (seed 0, thresholds heave 0.5 m / pitch 2 deg /
roll 3 deg, minimum 5 s): the reference sea state gives only
3 windows totalling 20.6 s (longest 8.3 s), half amplitude gives
124 windows covering 42% of the hour, and double amplitude gives
none. Joint limits are far stricter than any single channel -- and
the synthetic channels are independent, so treat the counts as an
illustration of the method, not an operability estimate.

## Irregular sampling (AIS / dropped frames)

Real feeds do not arrive on the model's fixed step: AIS fixes are
irregular and MRU logs drop frames. `resample_irregular(time, values,
dt, max_gap=...)` linearly interpolates onto a fixed grid, but grid
points inside a silence longer than `max_gap` become NaN rather than
a straight line inventing unobserved motion (unwrap angular channels
such as COG first, or interpolation swings through 180 degrees).
Measured on synthetic heave subsampled to ~0.5 s irregular intervals
with one 20 s dropout, resampling back to 0.1 s gives RMSE 0.020 m
where observed, covering 93.1% of the grid -- resampling error alone
is already larger than the AR(32) one-step RMSE above. Interpolating
across the dropout instead scores RMSE 1.11 m inside it, worse than
predicting the mean (heave std 0.70 m). Split training windows at
NaN gaps; do not train through them.

## Rolling-origin backtest (honest evaluation)

Every number above comes from one train/test split -- one segment of
one sea state. `rolling_origin_backtest(series, make_model, horizon,
initial_train, step)` refits a fresh model at many origins on past
samples only and scores each horizon separately, which is the
leakage-safe protocol a claimed improvement should survive before it
is believed (`refit=False` instead freezes the first fit, as deployed
between retrains). On synthetic heave (n=5000, initial train 2000,
30 origins every 10 s, horizon 5 s), per-horizon RMSE in metres:

| horizon | AR(32) | persistence |
|---|---|---|
| 0.1 s | 0.0111 | 0.0522 |
| 0.5 s | 0.0274 | 0.2548 |
| 1.0 s | 0.0731 | 0.4940 |
| 2.0 s | 0.2029 | 0.9523 |
| 5.0 s | 0.3765 | 1.3353 |

The 0.1 s AR score (0.0111) is better than the single-split headline
(0.0133) -- split choice alone moves the number by ~20%, which is
exactly why one split is not evidence. Per-horizon scores are the
honest read; the pooled RMSE double-counts overlapping horizons.

RMSE in metres also does not compare across channels (heave vs pitch
in degrees) or sea states. `mase(y, yhat, y_train)` / `rmsse(...)`
scale the error by the in-sample naive (persistence) error on the
training segment, so below 1 beats naive on train. On the synthetic
benchmark above: AR(32) MASE 0.229 / RMSSE 0.234, Kalman 0.365 /
0.369 -- and persistence itself scores 1.180 / 1.170 out of sample,
because the test segment is rougher than the training segment the
scale came from. That is the metric working as intended: a scaled
score above 1 for the naive forecast is a sea-state-shift alarm,
not an arithmetic error. Scale from training data only; scaling by
the test segment leaks.

Is a lower RMSE real, or split luck? `diebold_mariano(y, yhat1,
yhat2, horizon=1)` tests equal predictive accuracy from the loss
differential (negative statistic = first forecast better), with
autocovariances summed to lag `horizon - 1` -- pass the forecast
horizon in samples for multi-step forecasts, since overlapping
errors are serially correlated and ignoring that overstates
significance -- plus the Harvey-Leybourne-Newbold small-sample
correction. On the synthetic benchmark, AR(32) vs Kalman one-step
gives DM = -15.6 (p < 1e-40, n = 1000): the 0.0133 vs 0.0209 m RMSE
gap is not split luck. With n this large almost any real gap is
"significant", so report the effect size (RMSE/MASE) next to the
p-value; and for nested models the standard DM null distribution
does not apply (use `clark_west`, below).

DM still only compares averages. `giacomini_white(y, yhat1, yhat2)`
(Giacomini & White, 2006) tests whether the loss differential is
predictable from instruments known at forecast time (default: a
constant plus the lagged loss differential), i.e. whether *which*
model wins switches with conditions -- what a sea-state shift does
to a fixed baseline, and what an unconditional tie can hide when each
model wins in a different regime. On the benchmark above it also
rejects overwhelmingly (Wald statistic 244 on 2 df, p ~ 1e-53,
n = 999), consistent with DM; its value is the case DM misses, which
the test suite constructs explicitly: a loss differential alternating
in sign ties on average (DM p = 0.94) while the lagged differential
predicts the next winner (GW p < 1e-10). Instruments must be known
when the forecast is made -- feeding contemporaneous outcomes leaks
and invalidates the test.

Nested comparisons (AR(32) vs AR(8), VAR vs its diagonal
restriction, with vs without wave inputs) need
`clark_west(y, yhat_small, yhat_large)` instead of DM: under the
null the large model's extra parameters only add estimation noise,
which biases the raw loss differential against it. Clark & West
(2007) test an adjusted differential that adds back the squared
forecast gap, with a one-sided p-value in favour of the large
model. On the benchmark, AR(8) (RMSE 0.0156 m) vs AR(32)
(0.0133 m) gives CW = 15.0 (p ~ 2e-46, n = 1000): the extra lags
earn their keep on this sea state. Argument order matters --
restricted forecast first -- and squared loss only, since the
adjustment is derived for MSPE.

Before picking a winner, try averaging: `combine_forecasts` takes a
`(n_models, n)` stack and returns the simple average, or a weighted
one with weights from `inverse_mse_weights(y_val, forecasts_val)`
(proportional to 1/validation MSE). Combination is the oldest
baseline in forecasting (Bates & Granger, 1969) and wins when model
errors are imperfectly correlated. On this benchmark it honestly
loses: weights estimated on heave[2000:2500] (AR 0.71 / Kalman 0.29)
give a combined RMSE of 0.0141 m on the held-out second half,
between AR alone (0.0133 m) and Kalman alone (0.0213 m), and the
simple average is worse still (0.0156 m) -- one model dominates
and the errors are highly correlated, so there is little
diversification to harvest. Estimate weights on validation data
only; weights fit on the test segment leak.

## Roadmap

- Multi-step GRU (direct per-horizon VAR done; see above)
- Vision-conditioned state inputs (wave field / sea-surface image
  features feeding the same forecasting baselines; linear ARX
  version done, see above)
- Physics-informed residuals (Cummins-equation skeleton)
- Real-data loaders (multi-channel MRU CSV via `load_csv_channels`
  and single-vessel AIS tracks via `load_ais_track` done)

## Related projects

- [PythonVehicleSimulator](https://github.com/cybergalactic/PythonVehicleSimulator)
  — Fossen's marine-craft simulator; reference for synthetic data
- [Deep learning models for ship motion prediction from images](https://github.com/Nazotron1923/Deep_learning_models_for_ship_motion_prediction_from_images)
  — sea-surface images to motion, the vision route above
- [Awesome-Ship-Model](https://github.com/JingQF/Awesome-Ship-Model)
  — ship-motion simulation resources

## License

MIT

---

# 船体运动预测工具包（中文）

面向船体运动短期预测（升沉/纵摇/横摇）的研究基线工具包：
数据加载与滑窗、AR/线性/GRU基线模型、合成波浪运动数据、评估指标。
唯一依赖 NumPy。安装与用法见上，运行 `python examples/quickstart.py` 快速体验，
`pytest` 运行测试。
