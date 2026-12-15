# Ship Motion Prediction Toolkit

[![tests](https://github.com/wyatt-Lii/ship-motion-prediction-toolkit/actions/workflows/tests.yml/badge.svg)](https://github.com/wyatt-Lii/ship-motion-prediction-toolkit/actions/workflows/tests.yml)

Baseline toolkit for short-term ship motion prediction (heave / pitch / roll),
built for research prototyping: data utilities, classical and neural
baselines, synthetic wave-driven motion, and evaluation metrics.
Only dependency: NumPy.

![AR(32) one-step heave prediction](docs/assets/prediction.png)

## Install

```bash
pip install -e .
# or run the example straight from a clone, no install needed:
python examples/quickstart.py
```

On the bundled synthetic benchmark (seed 0, 0.1 s-ahead heave),
AR(32) reaches RMSE 0.0133 m, MAE 0.0106 m, correlation 0.9999;
the constant-velocity Kalman baseline reaches RMSE 0.0209 m,
MAE 0.0168 m, correlation 0.9998.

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

- `ship_motion.data` — CSV series loading, sliding-window datasets,
  synthetic wave motion generator (JONSWAP-like component spread)
- `ship_motion.models` — `ARModel` (least-squares autoregression),
  `LinearWindowModel` (ridge), `KalmanModel` (constant-velocity Kalman
  filter, noise levels estimated from the training series), `SimpleGRU`
  (pure-NumPy GRU with manual BPTT + Adam, for teaching/baselines;
  use PyTorch for production)
- `ship_motion.metrics` — RMSE, MAE, correlation, `evaluate()`
- `examples/quickstart.py`, `tests/` (pytest)

## Roadmap

- Multi-step / multi-DOF joint prediction
- Vision-conditioned state inputs (wave field features)
- Physics-informed residuals (Cummins-equation skeleton)

## License

MIT

---

# 船体运动预测工具包（中文）

面向船体运动短期预测（升沉/纵摇/横摇）的研究基线工具包：
数据加载与滑窗、AR/线性/GRU基线模型、合成波浪运动数据、评估指标。
唯一依赖 NumPy。安装与用法见上，运行 `python examples/quickstart.py` 快速体验，
`pytest` 运行测试。
