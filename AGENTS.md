# BorderShield development instructions

This repository is the clean BorderShield application. Work here, not in the
older `prototype1/` directory outside this repository. That trial build is archived
in place; consult matching code only when useful, without modifying or running it.

## Scope

Develop source code and tests. Reports, research writing, phase documents and
Basecamp updates are deferred unless the user requests them. Initial scope is
one local camera or recorded video, person detection, ByteTrack, named polygon
zones, outside-to-inside entry events, snapshots, SQLite/JSON history and Streamlit.
No cloud services, microservices, identity recognition or sensors. Model
fine-tuning is an optional documented workflow only when a permitted,
representative labelled dataset and a frozen evaluation split are available.
Never claim accuracy, real-time performance or novelty without measured evidence.

Continuation checkpoint: `docs/phase-20-final-project.md` indexes the 8 December
2026 phase commits and unresolved gates. Phase records are checkpoints, not proof
that research, sustained performance or the physical camera demo is complete.

## Structure and commands

- `src/bordershield/`: records, geometry, assessment, vision, storage, controller,
  CLI and operator app. `frontend/` bundles the offline polygon component.
- `tests/`: deterministic unit and integration tests; fake inference requires no
  weights, hardware or network.
- Python 3.14. Create `.venv`, install CPU requirements and `pip install -e '.[dev]'`.
- Run `python -m pytest -q`, `python -m bordershield --help` and
  `python -m streamlit run src/bordershield/app.py` from this repository.
- Inspect the actual environment before changing dependencies. Keep the CPU lock
  reproducible. Do not mix dependencies from the archived prototype.

## Engineering

Use four-space indentation, snake_case, dataclasses and useful type hints. Keep
geometry/event logic independent of OpenCV, Ultralytics and Streamlit. Imports
must not load models, open cameras or access the network. Each session owns fresh
tracking state. Worker threads never call Streamlit. Keep preview memory bounded.
Test failure cleanup and event semantics, not just happy paths. Run relevant tests
after changes. Real-model smoke checks must fully decode output and check metadata;
they are not accuracy benchmarks. Physical camera checks must be identified as
unverified when hardware is unavailable.

Never commit credentials, `.basecamp/`, environments, footage, databases, weights,
datasets or training output. Accept explicit local weight paths; never download
on monitoring start.
Do not push, publish or add a license on the user's behalf without instruction.
