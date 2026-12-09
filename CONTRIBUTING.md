# Contributing

BorderShield is a local presentation prototype. Keep changes scoped, runnable
without private footage or weights, and covered by deterministic tests.

## Development setup

Use Python 3.14 from this repository:

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements-cpu.lock
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python -m pytest -q
```

Run `python -m bordershield --help` and start the dashboard with
`python -m streamlit run src/bordershield/app.py`. Keep imports for model,
camera and UI runtimes lazy so unit tests can run without loading weights or
opening hardware.

## Data and model handling

Do not commit credentials, private footage, annotations, databases, generated
output, model weights or virtual environments. Keep `.basecamp/` and local
configuration untouched. Training and evaluation must use explicit local
weights and user-supplied YOLO dataset configuration; never download assets
automatically. Do not claim accuracy, physical-camera validation or real-time
performance without evidence.

The included annotation and dataset workflow supports one `person` class.
Keep train, validation and test data separated by recording session and preserve
the source/checksum metadata where available. A passing format check is not a
quality or accuracy result.

## Adapted contribution

The dataset extraction, annotation, preparation, validation, model workflow,
event scoring and guided menu adapt code from
[Naks-bro/BorderShield](https://github.com/Naks-bro/BorderShield/tree/copilot/exam-ready-workflow).
The author explicitly permitted reuse. This branch had no declared license;
do not infer a general license or reuse unrelated assets from it.
