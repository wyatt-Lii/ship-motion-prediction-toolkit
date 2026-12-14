# Contributing

Issues and pull requests are welcome, especially:

- Real (anonymised) motion datasets or loaders for common formats
- Additional baselines (Kalman, LSTM/Transformer, physics-informed)
- Multi-step and multi-DOF evaluation protocols

## Development

```bash
pip install -e ".[dev]"
python examples/quickstart.py
pytest -q
```

Please keep the core dependency footprint to NumPy; put heavier
dependencies behind optional extras. New models should ship with a
test and a short entry in the README's "What's inside" section.
