# Exam-ready BorderShield demo

This checklist produces a repeatable demonstration and evidence without claiming
unmeasured accuracy or real-time performance.

## Before the exam

1. Use one permitted, representative recorded clip and save a zone configuration.
   The provided `config/zones.example.json` shows the multi-zone format; replace
   its polygons with zones drawn for your clip.
2. Keep the clip, `.pt` weights and any custom dataset outside Git. Verify their
   provenance and terms. Make sure the required model file exists before launch;
   monitoring does not download weights.
3. If comparing a fine-tuned model, follow
   [model-fine-tuning.md](model-fine-tuning.md). Keep a frozen test recording
   separate from the training and validation sessions.
4. Run the same clip and zone config with the baseline and candidate model.
   Keep both output directories so the comparison can be reproduced.
5. Review event snapshots and exported JSON. Count true entries, missed entries,
   duplicate alerts and false alerts during no-entry footage. Record clip
   duration, alert delay, processing FPS, model checksum and settings.
6. Prepare a short narration: problem, architecture, demo, measured comparison,
   privacy/limitations, and what remains to be done.

## Run on the host

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements-cpu.lock
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python -m streamlit run src/bordershield/app.py
```

In Setup, select the recorded clip, choose existing local weights, load the first
frame, draw and name each zone, and click **Add zone**. Start monitoring and show
the Monitor and History tabs. History can filter alerts by zone and type and
exports event JSON. Each output run includes `run.json`, snapshots and optionally
an annotated video.

The durable output is under `data/sessions/<session-id>/` and the event database
is `data/events.sqlite3`. Export the completed session and create an event report
using labelled entry times:

```bash
.venv/bin/python -m bordershield export --data-dir data --session SESSION_ID > data/session-events.json
.venv/bin/python -m bordershield score-events --truth data/ground-truth.csv --events data/session-events.json --duration-seconds 120 --output data/session-metrics.json
```

Replace `SESSION_ID` and `120` with the actual run and clip duration. The metrics
JSON reports counts and precision/recall/F1, false alerts per hour, and alert
delay overall and for each zone. Use the same labelled clip, window, zone setup
and detector settings for both model runs.

## Run in Docker

Create `models/` and `videos/`, put the local model and clip there, then:

```bash
docker compose up --build -d
docker compose logs -f
```

Use `/app/videos/<clip>` and `/app/models/<weights>` inside the app. Stop with
`docker compose stop`. The `bordershield-data` volume preserves history; back it
up before resetting it. The container runs the CPU configuration and does not
provide webcam passthrough or GPU acceleration.

## Results to show

Show actual measured values from your own held-out material: detection precision,
recall and mAP from model validation; event precision/recall, F1, false alerts
per hour and alert delay from `score-events`; and processing FPS. Include the
number of clips, sessions, frames and ground-truth entries. Explain that synthetic
simulation checks event logic, while model validation checks annotated boxes;
neither alone proves field performance.
If you do not have a representative annotated dataset, present that as a
limitation instead of inventing an accuracy percentage.
