"""Quickstart: predict heave 1s ahead on synthetic wave motion."""
from ship_motion import synthetic_wave_motion, make_windows, ARModel, evaluate

data = synthetic_wave_motion(n=3000, dt=0.1, seed=0)
heave = data["heave"]
train, test = heave[:2000], heave[2000:]
model = ARModel(order=32).fit(train)
preds = [model.predict_one(heave[2000 + i - 32:2000 + i]) for i in range(len(test))]
print("AR(32) 0.1s-ahead heave:", evaluate(test, preds))
print("10-step forecast:", model.forecast(heave[-32:], steps=10).round(3))
