import numpy as np
from ship_motion import (make_windows, synthetic_wave_motion, NaiveModel, ARModel,
                         LinearWindowModel, KalmanModel, SimpleGRU, evaluate)


def test_windows():
    X, y = make_windows(np.arange(100.0), window=10, horizon=5)
    assert X.shape == (86, 10) and y[0] == 14.0


def test_synthetic():
    d = synthetic_wave_motion(500, seed=1)
    assert len(d["heave"]) == 500 and np.isfinite(d["pitch"]).all()


def test_ar_beats_persistence():
    s = synthetic_wave_motion(2000, seed=2)["heave"]
    train, test = s[:1500], s[1500:]
    m = ARModel(order=16).fit(train)
    preds = np.array([m.predict_one(s[1500 + i - 16:1500 + i])
                      for i in range(len(test))])
    assert evaluate(test, preds)["corr"] > 0.9


def test_linear_and_gru():
    s = synthetic_wave_motion(1500, seed=3)["pitch"]
    lin = LinearWindowModel(window=24, horizon=3).fit(s[:1000])
    X, y = make_windows(s[1000:], 24, 3)
    assert evaluate(y, lin.predict(X))["corr"] > 0.8
    Xtr, ytr = make_windows(s[:800], 16, 1)
    gru = SimpleGRU(hidden=12).fit(Xtr[::4], ytr[::4], epochs=8)
    assert np.isfinite(gru.predict_raw(X[:5])).all()


def test_kalman_one_step():
    s = synthetic_wave_motion(3000, dt=0.1, seed=0)["heave"]
    model = KalmanModel(dt=0.1).fit(s[:2000])
    preds = model.predict_series(s)[2000:]
    result = evaluate(s[2000:], preds)
    assert result["corr"] > 0.99
    assert result["rmse"] < 0.05
    assert np.isfinite(model.predict_one(s[:2000]))
    assert model.forecast(s[:2000], steps=10).shape == (10,)


def test_input_validation():
    import pytest
    with pytest.raises(ValueError):
        make_windows(np.zeros((10, 2)), window=4)
    with pytest.raises(ValueError):
        make_windows(np.arange(5.0), window=10)
    with pytest.raises(ValueError):
        ARModel(order=0)
    with pytest.raises(ValueError):
        ARModel(order=8).fit(np.arange(5.0))
    with pytest.raises(RuntimeError):
        ARModel(order=4).predict_one(np.arange(10.0))
    with pytest.raises(ValueError):
        ARModel(order=4).fit(np.arange(20.0)).predict_one(np.arange(2.0))
    with pytest.raises(RuntimeError):
        LinearWindowModel().predict(np.zeros((2, 32)))
    with pytest.raises(ValueError):
        evaluate(np.zeros(3), np.zeros(4))
    # windows are an independent writable copy, not a view of the input
    s = np.arange(50.0)
    X, _ = make_windows(s, window=10, horizon=1)
    X[0, 0] = -999.0
    assert s[0] == 0.0


def test_sea_state_scales():
    import pytest
    base = synthetic_wave_motion(2000, seed=5)
    rough = synthetic_wave_motion(2000, seed=5, amplitude_scale=2.0,
                                  noise_scale=0.0)
    calm = synthetic_wave_motion(2000, seed=5, amplitude_scale=0.5,
                                 noise_scale=0.0)
    # same phases: doubling amplitude doubles the noise-free motion
    assert np.std(rough["heave"]) > 3 * np.std(calm["heave"])
    longer = synthetic_wave_motion(2000, seed=5, period_scale=1.5)
    assert np.isfinite(longer["heave"]).all()
    # default scales reproduce the reference benchmark exactly
    again = synthetic_wave_motion(2000, seed=5, period_scale=1.0,
                                  amplitude_scale=1.0, noise_scale=1.0)
    assert np.array_equal(base["heave"], again["heave"])
    with pytest.raises(ValueError):
        synthetic_wave_motion(100, period_scale=0)
    with pytest.raises(ValueError):
        synthetic_wave_motion(100, amplitude_scale=-1)


def test_linear_offset_series():
    # Regression test: intercept must account for feature means, so a
    # series with a large offset (e.g. draft) is not systematically biased.
    s = synthetic_wave_motion(3000, seed=0)["heave"] + 5.0
    m = LinearWindowModel(window=32, horizon=1).fit(s[:2000])
    X, y = make_windows(s[2000:], 32, 1)
    assert evaluate(y, m.predict(X))["rmse"] < 0.03


def test_load_csv_by_name(tmp_path=None):
    import tempfile, os
    from ship_motion import load_csv_series
    fd, path = tempfile.mkstemp(suffix=".csv")
    with os.fdopen(fd, "w") as f:
        f.write("time,heave,pitch\n0.0,0.10,1.0\n0.1,0.20,1.1\n\n0.2,0.15,0.9\n")
    try:
        assert np.allclose(load_csv_series(path, column="heave"),
                           [0.10, 0.20, 0.15])
        assert np.allclose(load_csv_series(path, column=2), [1.0, 1.1, 0.9])
        import pytest
        with pytest.raises(ValueError):
            load_csv_series(path, column="roll")
    finally:
        os.unlink(path)


def test_conformal_interval_coverage():
    # Calibrate on the first half of held-out residuals, check coverage
    # on the second half: nominal 90% should land near 0.9, and the
    # interval must bracket the point forecast symmetrically.
    from ship_motion import conformal_interval, interval_coverage
    s = synthetic_wave_motion(4000, seed=0)["heave"]
    m = ARModel(order=32).fit(s[:2000])
    preds = np.array([m.predict_one(s[2000 + i - 32:2000 + i])
                      for i in range(2000)])
    y = s[2000:]
    lower, upper = conformal_interval(y[:1000], preds[:1000],
                                      preds[1000:], level=0.9)
    assert np.all(lower <= preds[1000:]) and np.all(upper >= preds[1000:])
    cov = interval_coverage(y[1000:], lower, upper)
    assert 0.82 < cov < 0.98
    import pytest
    with pytest.raises(ValueError):
        conformal_interval(y[:10], preds[:10], preds[:5], level=1.0)


def test_motion_sickness_dose():
    # ISO 2631-1 Annex D worked relation: constant weighted vertical
    # acceleration 0.35 m/s^2 for 1 h -> MSDV = 0.35*sqrt(3600) = 21
    # m/s^1.5, incidence = MSDV/3 = 7% of unadapted adults.
    from ship_motion import motion_sickness_dose, vomiting_incidence
    dose = motion_sickness_dose(np.full(36000, 0.35), dt=0.1)
    assert abs(dose - 21.0) < 1e-9
    assert abs(vomiting_incidence(dose) - 7.0) < 1e-9
    assert vomiting_incidence(1e6) == 100.0  # capped
    # dose grows with sqrt(duration), not linearly
    assert abs(motion_sickness_dose(np.full(144000, 0.35), 0.1)
               - 2 * dose) < 1e-9
    import pytest
    with pytest.raises(ValueError):
        motion_sickness_dose([], dt=0.1)
    with pytest.raises(ValueError):
        motion_sickness_dose([0.1], dt=0)
    with pytest.raises(ValueError):
        vomiting_incidence(-1.0)


def test_var_joint_prediction():
    # Coupled channels: heave responds to pitch lagged 5 steps, which an
    # independent AR cannot see but a joint VAR can -- VAR must win there.
    # On the independent synthetic channels it should roughly tie AR.
    from ship_motion import VARModel
    d = synthetic_wave_motion(n=5000, dt=0.1, seed=0)
    Y = np.column_stack([d["heave"], d["pitch"], d["roll"]])
    coupled = Y.copy()
    coupled[5:, 0] += 0.3 * Y[:-5, 1]
    for data, var_must_win in [(coupled, True), (Y, False)]:
        train, test = data[:3000], data[3000:]
        var = VARModel(order=32).fit(train)
        var_preds = np.array(
            [var.predict_one(data[3000 + i - 32:3000 + i])
             for i in range(len(test))])
        ar = ARModel(order=32).fit(train[:, 0])
        ar_preds = [ar.predict_one(data[3000 + i - 32:3000 + i, 0])
                    for i in range(len(test))]
        var_rmse = evaluate(test[:, 0], var_preds[:, 0])["rmse"]
        ar_rmse = evaluate(test[:, 0], ar_preds)["rmse"]
        if var_must_win:
            assert var_rmse < 0.85 * ar_rmse
        else:
            assert var_rmse < 1.1 * ar_rmse  # tie, not a blow-up
    # forecast shape, offset channels (centring/scaling), validation
    model = VARModel(order=8).fit(Y[:1000] + np.array([5.0, 10.0, -3.0]))
    assert model.forecast(Y[:1000], steps=10).shape == (10, 3)
    assert np.isfinite(model.predict_one(Y[:100])).all()
    import pytest
    with pytest.raises(ValueError):
        VARModel(order=0)
    with pytest.raises(ValueError):
        VARModel(order=8).fit(np.arange(100.0))  # 1-D, not (n, channels)
    with pytest.raises(RuntimeError):
        VARModel(order=8).predict_one(Y[:100])
    with pytest.raises(ValueError):
        VARModel(order=8).fit(Y[:1000]).predict_one(Y[:4])


def test_quiescent_windows():
    # Calm only where ALL channels are within threshold, and only runs
    # at least min_duration long count; end is exclusive.
    from ship_motion import quiescent_windows
    heave = np.array([0.0] * 30 + [1.0] + [0.0] * 10 + [0.0] * 40)
    pitch = np.zeros_like(heave)
    pitch[60:] = 5.0  # second long heave-calm run is not pitch-calm
    windows = quiescent_windows(
        {"heave": heave, "pitch": pitch},
        {"heave": 0.3, "pitch": 1.0}, dt=0.1, min_duration=3.0)
    assert windows == [(0.0, 3.0)]
    # relaxing pitch admits the tail run (samples 31..81 -> 3.1..8.1 s)
    windows = quiescent_windows(
        {"heave": heave, "pitch": pitch},
        {"heave": 0.3, "pitch": 10.0}, dt=0.1, min_duration=3.0)
    assert windows == [(0.0, 3.0), (3.1, 8.1)]
    import pytest
    with pytest.raises(ValueError):
        quiescent_windows({"heave": heave}, {"pitch": 1.0}, 0.1, 3.0)
    with pytest.raises(ValueError):
        quiescent_windows({"heave": heave}, {"heave": -1.0}, 0.1, 3.0)
    with pytest.raises(ValueError):
        quiescent_windows({"heave": heave, "pitch": pitch[:5]},
                          {"heave": 0.3, "pitch": 1.0}, 0.1, 3.0)


def test_direct_var_multistep():
    # Direct per-horizon maps: no error feedback, so at long horizons
    # they should beat recursing the one-step VAR; at h=1 they tie.
    from ship_motion import DirectVARModel, VARModel
    d = synthetic_wave_motion(n=5000, dt=0.1, seed=0)
    Y = np.column_stack([d["heave"], d["pitch"], d["roll"]])
    rec = VARModel(order=32).fit(Y[:3000])
    direct = DirectVARModel(order=32, horizon=50).fit(Y[:3000])
    assert direct.forecast(Y[:100]).shape == (50, 3)
    assert direct.forecast(Y[:100], steps=3).shape == (3, 3)
    err = {1: ([], []), 50: ([], [])}
    for o in range(3000, 5000 - 50, 5):
        fr = rec.forecast(Y[o - 32:o], steps=50)
        fd = direct.forecast(Y[o - 32:o])
        for h in err:
            err[h][0].append(Y[o + h - 1, 0] - fr[h - 1, 0])
            err[h][1].append(Y[o + h - 1, 0] - fd[h - 1, 0])
    rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))
    assert rmse(err[1][1]) < 1.05 * rmse(err[1][0])   # tie at 0.1 s
    assert rmse(err[50][1]) < 0.9 * rmse(err[50][0])  # win at 5 s
    import pytest
    with pytest.raises(ValueError):
        DirectVARModel(order=0)
    with pytest.raises(ValueError):
        DirectVARModel(horizon=0)
    with pytest.raises(RuntimeError):
        DirectVARModel(order=8, horizon=5).forecast(Y[:100])
    with pytest.raises(ValueError):
        direct.forecast(Y[:100], steps=51)  # beyond fitted horizon
    with pytest.raises(ValueError):
        DirectVARModel(order=32, horizon=50).fit(Y[:50])  # too short


def test_arx_exogenous_input():
    # Heave responding to wave elevation with a lag: knowing the wave
    # (upwave gauge / camera) should cut one-step RMSE hard, while a
    # useless exogenous channel must not magically help.
    from ship_motion import ARModel, ARXModel
    d = synthetic_wave_motion(n=6000, dt=0.1, seed=1)
    eta = d["heave"] * 3.0
    rng = np.random.default_rng(0)
    y = np.zeros_like(eta)
    y[15:] = 0.7 * eta[10:-5] + 0.3 * eta[:-15]
    y = y + rng.normal(0, 0.01, len(y))
    idx = np.arange(4000, 6000)
    ar = ARModel(order=32).fit(y[:4000])
    rmse_ar = float(np.sqrt(np.mean(
        (y[idx] - [ar.predict_one(y[i - 32:i]) for i in idx]) ** 2)))
    arx = ARXModel(order=16, exog_order=16).fit(y[:4000], eta[:4000])
    rmse_arx = float(np.sqrt(np.mean(
        (y[idx] - [arx.predict_one(y[i - 16:i], eta[i - 15:i + 1])
                   for i in idx]) ** 2)))
    assert rmse_arx < 0.5 * rmse_ar
    noise = rng.normal(0, 1, len(y))
    arx_n = ARXModel(order=16, exog_order=16).fit(y[:4000], noise[:4000])
    rmse_noise = float(np.sqrt(np.mean(
        (y[idx] - [arx_n.predict_one(y[i - 16:i], noise[i - 15:i + 1])
                   for i in idx]) ** 2)))
    assert rmse_noise > rmse_arx
    fc = arx.forecast(y[3984:4000], eta[3984:4000], eta[4000:4010])
    assert fc.shape == (10,)
    import pytest
    with pytest.raises(ValueError):
        ARXModel(order=0)
    with pytest.raises(RuntimeError):
        ARXModel().predict_one(y[:16], eta[:16])
    with pytest.raises(ValueError):
        ARXModel(order=16, exog_order=16).fit(y[:100], eta[:50])


def test_load_csv_channels():
    # Multi-channel MRU-style log: named selection in requested order,
    # ready to stack for VAR; bad time / missing column must fail loud.
    import os, tempfile
    from ship_motion import load_csv_channels
    fd, path = tempfile.mkstemp(suffix=".csv")
    try:
        with os.fdopen(fd, "w") as f:
            f.write("time,heave,pitch,roll\n0.0,0.1,1.0,2.0\n"
                    "0.1,0.2,1.1,2.1\n\n0.2,0.3,0.9,1.9\n")
        ch = load_csv_channels(path, columns=["heave", "pitch", "roll"])
        assert list(ch) == ["heave", "pitch", "roll"]
        assert np.allclose(ch["heave"], [0.1, 0.2, 0.3])
        assert np.column_stack(list(ch.values())).shape == (3, 3)
        assert list(load_csv_channels(path)) == ["time", "heave", "pitch", "roll"]
        import pytest
        with pytest.raises(ValueError):
            load_csv_channels(path, columns=["yaw"])
        with open(path, "w") as f:
            f.write("time,heave\n0.1,0.1\n0.1,0.2\n")
        with pytest.raises(ValueError):
            load_csv_channels(path)
    finally:
        os.unlink(path)


def test_load_ais_track():
    # AIS export: ISO timestamps out of order, a duplicate fix, and a
    # second vessel that must be selected explicitly, never mixed in.
    import os, tempfile
    from ship_motion import load_ais_track
    fd, path = tempfile.mkstemp(suffix=".csv")
    try:
        with os.fdopen(fd, "w") as f:
            f.write("MMSI,Timestamp,Latitude,Longitude,SOG,COG\n"
                    "111,2026-12-23T00:01:00Z,20.01,110.02,8.0,90.0\n"
                    "111,2026-12-23T00:00:00Z,20.00,110.00,7.5,88.0\n"
                    "111,2026-12-23T00:01:00Z,20.99,110.99,8.0,90.0\n"
                    "222,2026-12-23T00:00:30Z,21.00,111.00,5.0,10.0\n")
        import pytest
        with pytest.raises(ValueError):
            load_ais_track(path)
        tr = load_ais_track(path, mmsi=111)
        assert list(tr) == ["time", "lat", "lon", "sog", "cog"]
        assert np.allclose(tr["time"], [0.0, 60.0])
        assert np.allclose(tr["lat"], [20.00, 20.01])
        with pytest.raises(ValueError):
            load_ais_track(path, mmsi=999)
        with open(path, "w") as f:
            f.write("time,lat,lon\n1700000060,20.1,110.1\n"
                     "1700000000,20.0,110.0\n")
        tr = load_ais_track(path)
        assert np.allclose(tr["time"], [0.0, 60.0])
        with open(path, "w") as f:
            f.write("time,lat,lon\n0,95.0,110.0\n")
        with pytest.raises(ValueError):
            load_ais_track(path)
        # Gemini review 2026-12-23: BOM header, other vessel's bad row,
        # spreadsheet-mangled MMSI, AIS sentinels, non-finite values.
        with open(path, "wb") as f:
            f.write(b"\xef\xbb\xbftime,lat,lon\n0,20.0,110.0\n")
        assert load_ais_track(path)["lat"][0] == 20.0
        with open(path, "w") as f:
            f.write("mmsi,time,lat,lon\n111111111.0,0,20.0,110.0\n"
                    "222,0,91.0,110.0\n")
        tr = load_ais_track(path, mmsi=111111111)
        assert len(tr["time"]) == 1
        with open(path, "w") as f:
            f.write("time,lat,lon,sog,cog,heading\n"
                    "0,20.0,110.0,8.0,360,511\n")
        tr = load_ais_track(path)
        assert np.isnan(tr["cog"][0]) and np.isnan(tr["heading"][0])
        for bad in ("time,lat,lon,sog\n0,20.0,110.0,nan\n",
                    "time,lat,lon,heading\n0,20.0,110.0,-10\n",
                    "time,lat,lon\nnan,20.0,110.0\n"):
            with open(path, "w") as f:
                f.write(bad)
            with pytest.raises(ValueError):
                load_ais_track(path)
    finally:
        os.unlink(path)


def test_resample_irregular():
    # Irregular samples -> fixed grid; a long silence must become NaN
    # with max_gap, not an invented straight line across the gap.
    from ship_motion import resample_irregular
    grid, v = resample_irregular([0.0, 2.0, 3.0], [0.0, 2.0, 3.0], dt=1.0)
    assert np.allclose(grid, [0, 1, 2, 3]) and np.allclose(v, [0, 1, 2, 3])
    grid, v = resample_irregular([0.0, 1.0, 10.0, 11.0],
                                 [0.0, 1.0, 10.0, 11.0], dt=1.0, max_gap=2.0)
    assert v[0] == 0.0 and v[1] == 1.0 and v[-2] == 10.0 and v[-1] == 11.0
    assert np.all(np.isnan(v[2:-2]))
    # 2-D channels keep their shape; NaN samples are not silently filled.
    grid, v = resample_irregular([0.0, 1.0, 2.0],
                                 [[0.0, np.nan], [1.0, 10.0], [2.0, 20.0]],
                                 dt=0.5)
    assert v.shape == (5, 2) and np.allclose(v[:, 0], [0, 0.5, 1, 1.5, 2])
    assert np.isnan(v[1, 1])
    import pytest
    for bad_time, bad_values, bad_dt in (
            ([0.0, 0.0], [1.0, 2.0], 1.0),      # not increasing
            ([0.0, 1.0], [1.0], 1.0),           # length mismatch
            ([0.0, 1.0], [1.0, 2.0], 0.0),      # dt
            ([0.0], [1.0], 1.0)):               # too few samples
        with pytest.raises(ValueError):
            resample_irregular(bad_time, bad_values, dt=bad_dt)
    with pytest.raises(ValueError):
        resample_irregular([0.0, 1.0], [1.0, 2.0], dt=1.0, max_gap=-1.0)


def test_naive_baselines():
    import pytest
    s = np.arange(10.0)
    assert NaiveModel().fit(s).predict_one(s) == 9.0
    assert np.allclose(NaiveModel().forecast(s, steps=3), [9.0, 9.0, 9.0])
    seasonal = NaiveModel(period=4).fit(s)
    assert seasonal.predict_one(s) == 6.0
    assert np.allclose(seasonal.forecast(s, steps=6),
                       [6.0, 7.0, 8.0, 9.0, 6.0, 7.0])
    with pytest.raises(ValueError):
        NaiveModel(period=0)
    with pytest.raises(ValueError):
        NaiveModel(period=4).predict_one(s[:3])
    with pytest.raises(ValueError):
        NaiveModel().forecast(s, steps=0)


def test_rolling_origin_backtest():
    import pytest
    from ship_motion import rolling_origin_backtest
    s = np.arange(20.0)
    # Persistence on a unit ramp misses by exactly the horizon step.
    out = rolling_origin_backtest(s, NaiveModel, horizon=3,
                                  initial_train=10, step=5)
    assert np.array_equal(out["origins"], [10, 15])
    assert out["y_true"].shape == (2, 3)
    assert np.allclose(out["rmse_by_horizon"], [1.0, 2.0, 3.0])
    assert np.allclose(out["mean_error_by_horizon"], [-1.0, -2.0, -3.0])
    # Leakage guard: every fit/forecast sees only samples before its
    # origin, and refit=True builds a fresh model per origin.
    seen, fits = [], []

    class Spy:
        def fit(self, series):
            fits.append(len(series))
            return self

        def forecast(self, history, steps):
            seen.append(len(history))
            return np.repeat(history[-1], steps)

    rolling_origin_backtest(s, Spy, horizon=2, initial_train=8, step=4)
    assert fits == [8, 12, 16] and seen == [8, 12, 16]
    fits.clear()
    rolling_origin_backtest(s, Spy, horizon=2, initial_train=8, step=4,
                            refit=False)
    assert fits == [8] and seen[-3:] == [8, 12, 16]
    for kwargs in ({"horizon": 0}, {"step": 0},
                   {"initial_train": 19, "horizon": 2},
                   {"initial_train": 0}):
        with pytest.raises(ValueError):
            rolling_origin_backtest(s, NaiveModel, **kwargs)
    with pytest.raises(ValueError):
        rolling_origin_backtest(s, NaiveModel())  # instance, not factory


def test_mase_rmsse_scaled_errors():
    import pytest
    from ship_motion import mase, rmsse
    train = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    # In-sample naive MAE/RMSE on this train are both exactly 1.
    assert mase([1.0, 1.0], [1.0, 0.0], train) == 0.5
    assert np.isclose(rmsse([1.0, 1.0], [1.0, 0.0], train), np.sqrt(0.5))
    # Perfect forecast scores 0; seasonal scale uses period-step diffs.
    seasonal = np.array([0.0, 10.0, 1.0, 11.0, 2.0, 12.0])
    assert mase([3.0], [2.0], seasonal, period=2) == 1.0
    with pytest.raises(ValueError):
        mase([1.0], [1.0], np.ones(5))  # zero naive scale
    with pytest.raises(ValueError):
        rmsse([1.0], [1.0], train, period=0)
    with pytest.raises(ValueError):
        mase([1.0], [1.0], train[:1])  # train not longer than period


def test_diebold_mariano():
    import pytest
    from ship_motion import diebold_mariano
    rng = np.random.default_rng(0)
    y = rng.normal(size=500)
    good = y + rng.normal(scale=0.1, size=500)
    bad = y + rng.normal(scale=1.0, size=500)
    res = diebold_mariano(y, good, bad)
    assert res["statistic"] < 0 and res["p_value"] < 1e-10
    assert res["mean_loss_diff"] < 0 and res["n"] == 500
    # Swapping the forecasts flips the sign, same p-value.
    swapped = diebold_mariano(y, bad, good)
    assert np.isclose(swapped["statistic"], -res["statistic"])
    assert np.isclose(swapped["p_value"], res["p_value"])
    # Identical forecasts: no difference, p = 1.
    same = diebold_mariano(y, good, good)
    assert same["statistic"] == 0.0 and same["p_value"] == 1.0
    # Absolute loss and a multi-step horizon both run.
    assert diebold_mariano(y, good, bad, loss="absolute")["statistic"] < 0
    assert diebold_mariano(y, good, bad, horizon=10)["horizon"] == 10
    with pytest.raises(ValueError):
        diebold_mariano(y, good, bad, loss="huber")
    with pytest.raises(ValueError):
        diebold_mariano(y, good, bad, horizon=500)
    with pytest.raises(ValueError):
        diebold_mariano(y, good, bad[:-1])


def test_giacomini_white():
    import pytest
    from ship_motion import diebold_mariano, giacomini_white
    rng = np.random.default_rng(0)
    # Conditional-only difference: the loss differential alternates
    # sign, so the models tie on average (DM sees nothing) but the
    # lagged differential predicts who wins next (GW rejects).
    t = np.arange(400)
    d = 0.5 * (-1.0) ** t + rng.normal(scale=0.05, size=400)
    y, yhat2 = np.zeros(400), np.ones(400)
    yhat1 = np.sqrt(1.0 + d)
    assert diebold_mariano(y, yhat1, yhat2)["p_value"] > 0.5
    gw = giacomini_white(y, yhat1, yhat2)
    assert gw["p_value"] < 1e-10 and gw["df"] == 2 and gw["n"] == 399
    # Equally good noisy forecasts: no rejection at this seed.
    y = rng.normal(size=500)
    a = y + rng.normal(scale=0.5, size=500)
    b = y + rng.normal(scale=0.5, size=500)
    assert giacomini_white(y, a, b)["p_value"] > 0.05
    # Identical forecasts and explicit instruments both run.
    same = giacomini_white(y, a, a)
    assert same["statistic"] == 0.0 and same["p_value"] == 1.0
    const = np.ones((500, 1))
    assert giacomini_white(y, a, b, instruments=const)["df"] == 1
    assert giacomini_white(y, a, b, loss="absolute",
                           horizon=10)["horizon"] == 10
    with pytest.raises(ValueError):
        giacomini_white(y, a, b, instruments=np.ones((499, 1)))
    with pytest.raises(ValueError):
        giacomini_white(y, a, b, loss="huber")
    with pytest.raises(ValueError):
        giacomini_white(y, a, b, horizon=500)


def test_clark_west():
    import pytest
    from ship_motion import clark_west
    rng = np.random.default_rng(0)
    y = rng.normal(size=500)
    small = y + rng.normal(scale=0.5, size=500)
    # Large model with real signal: strong rejection, one-sided.
    large = y + rng.normal(scale=0.1, size=500)
    res = clark_west(y, small, large)
    assert res["statistic"] > 0 and res["p_value"] < 1e-10
    assert res["mean_adjusted_diff"] > 0 and res["n"] == 500
    # Large model = small + pure noise (extra params, no signal):
    # the adjustment must not manufacture significance.
    noisy = small + rng.normal(scale=0.1, size=500)
    assert clark_west(y, small, noisy)["p_value"] > 0.05
    # Identical forecasts: no evidence for the large model.
    same = clark_west(y, small, small)
    assert same["statistic"] == 0.0 and same["p_value"] == 1.0
    # Multi-step horizon runs; bad inputs raise.
    assert clark_west(y, small, large, horizon=10)["horizon"] == 10
    with pytest.raises(ValueError):
        clark_west(y, small, large, horizon=500)
    with pytest.raises(ValueError):
        clark_west(y, small, large[:-1])
    with pytest.raises(ValueError):
        clark_west(y, small, np.full(500, np.nan))


def test_combine_forecasts():
    import pytest
    from ship_motion import combine_forecasts, inverse_mse_weights, rmse
    rng = np.random.default_rng(0)
    y = rng.normal(size=500)
    # Uncorrelated equal errors: the average beats both members.
    a = y + rng.normal(scale=0.5, size=500)
    b = y + rng.normal(scale=0.5, size=500)
    combo = combine_forecasts([a, b])
    assert np.allclose(combo, 0.5 * (a + b))
    assert rmse(y, combo) < min(rmse(y, a), rmse(y, b))
    # Explicit weights are normalised; zero weight drops a model.
    assert np.allclose(combine_forecasts([a, b], weights=[2, 0]), a)
    # Inverse-MSE weights favour the better validation forecast and
    # sum to one; a perfect validation forecast takes all weight.
    w = inverse_mse_weights(y, [a, y + rng.normal(scale=0.1, size=500)])
    assert w.sum() == 1.0 and w[1] > w[0]
    assert np.allclose(inverse_mse_weights(y, [y, a]), [1.0, 0.0])
    with pytest.raises(ValueError):
        combine_forecasts([a, b], weights=[1, -1])
    with pytest.raises(ValueError):
        combine_forecasts([a, b[:-1]])
    with pytest.raises(ValueError):
        inverse_mse_weights(y[:-1], [a, b])
