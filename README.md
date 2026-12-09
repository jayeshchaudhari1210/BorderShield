# BorderShield

Local person tracking, polygon entry alerts, snapshots and SQLite/JSON history.
The Streamlit dashboard and CLI use the same engine. No cloud account is needed.

## Install and run

From this repository, using Python 3.14:

```bash
./scripts/run.sh
```

On Windows, run `scripts\run.bat`. On first launch the script creates `.venv`,
installs the locked CPU environment, installs BorderShield, then opens the
interactive menu. Later launches reuse that environment. To run a direct
subcommand instead, append it, for example `./scripts/run.sh --help` or
`scripts\run.bat check-dataset --data datasets/bordershield/data.yaml`.
Alternatively, install and launch manually:

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements-cpu.lock
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python -m streamlit run src/bordershield/app.py
```

On Windows, replace `.venv/bin/python` with `.venv\Scripts\python.exe` and
create the environment with `py -3.14 -m venv .venv`. The locked environment has
been exercised on Linux x86-64; Windows and physical webcams are not yet validated.

Obtain trusted pretrained weights from the
[official Ultralytics releases](https://github.com/ultralytics/assets/releases/tag/v8.4.0)
and save them under `models/`. Start with `yolo26n.pt`; `yolo11n.pt` is the comparison
candidate. Downloads happen during your setup, never when monitoring starts.
Review the model/provider's distribution terms before sharing weights or software.

In Setup, select a video or local camera, load the first frame, name a zone, click
its polygon corners, and choose **Add zone**. Repeat to create up to 16 zones;
each zone tracks entry state independently and alerts identify the zone. Start
monitoring, then open Monitor. History is newest-first and supports filtering by
zone and alert type, evidence review, and JSON export. Local-camera input refers
to the machine running the app, not a remote browser's camera. Closing the
dashboard stops its unattended worker after 60 seconds. Stop the Streamlit
server with Ctrl+C.

The dashboard saves its zone set to `data/zones.json`. The CLI accepts either the
legacy single-zone object in `config/zone.example.json` or a multi-zone object:

```json
{
  "zones": [
    {"zone_id": "north_gate", "vertices": [[0.1, 0.1], [0.45, 0.1], [0.45, 0.9]]},
    {"zone_id": "loading_area", "vertices": [[0.55, 0.1], [0.9, 0.1], [0.9, 0.9]]}
  ]
}
```

Each zone needs a unique `zone_id` and a valid polygon of 3–64 normalized
vertices. `config/zones.example.json` is a complete sample. The limit is 16 zones
per source; overlapping zones can each generate an event for the same crossing.

The menu's **Build train/validation/test data** step takes annotated session
directories separated with semicolons. Assign each entire recording session to
one split; never mix frames from a recording between training, validation and
test. The menu runs the validator before training and preserves model reports
under ignored `runs/`. Menu actions also expose model fine-tuning, test-split
comparison, event scoring, dashboard launch, Docker demo and tests. Existing
YOLO-format datasets downloaded locally can go directly to **Check dataset**,
then evaluation/training; formats such as COCO need conversion first.

The workflow does not download datasets, choose their license, infer missing
labels, or claim accuracy. You must obtain footage/data and model weights on
your own machine, verify terms, manually annotate, freeze session-based splits,
and review the generated metrics. Fine-tuning requires a valid labelled dataset
and can take a long time on CPU.

Inference defaults to size 320 with a 2-CPU-thread budget (`--cpu-threads` on
the CLI) for responsive CPU playback; larger inference sizes may detect smaller
people but process more slowly. The first session in a dashboard process spends
several seconds loading the local model and warming the detector (the Monitor
tab shows the phase and startup time); later sessions start faster. If
processing falls below the source frame rate, recorded frames are still
processed in order, so playback can lag behind source timing.

## Run in a container (Windows, Linux and macOS)

Install Docker with Compose; on Windows use Docker Desktop with Linux containers
(WSL 2). From a copy of this repository, create `models/` and `videos/`, put trusted
`.pt` weights in `models/` and a recorded clip in `videos/`. No host Python setup
is needed. Run these commands from the repository in PowerShell or a terminal:

```bash
docker compose up --build -d
docker compose logs -f
```

Open **http://localhost:8501**. In Setup use `/app/videos/your-clip.mp4`,
`/app/models/yolo26n.pt` and data directory `data`. These are container paths;
host paths such as `C:\Videos\clip.mp4` are not visible inside the app. The model
and video folders are mounted read-only. The first build needs internet access
for dependencies; monitoring uses your local weights.

The same image runs the CLI:

```bash
docker compose run --rm bordershield python -m bordershield run --video /app/videos/your-clip.mp4 --weights /app/models/yolo26n.pt --zone config/zones.example.json --data-dir data --max-frames 30
docker compose run --rm bordershield python -m bordershield export --data-dir data
docker compose stop
```

Use a zone appropriate to your clip. Dashboard and CLI history share a persistent
Docker volume. `docker compose down` preserves it; `docker compose down -v`
deletes it. JSON exports reference snapshots; to copy the complete history and
evidence to the host, stop monitoring, then run:

```bash
docker compose cp bordershield:/app/data ./bordershield-backup
```

The container runs as a non-root user with Linux capabilities dropped and
no-new-privileges enabled, and exposes the dashboard only on localhost.
It uses the existing Linux x86-64 CPU dependency lock. Intel/AMD hosts are the
initial target; ARM laptops use emulation and may be substantially slower.
Windows/macOS execution still needs host verification. Containerization does not
resolve inference speed or startup delays. Host webcams are not mapped by this
configuration: use recorded video for portable runs; physical camera access needs
platform-specific setup and remains unverified.

## Command line

```bash
.venv/bin/python -m bordershield run --video /absolute/path/clip.mp4 --weights models/yolo26n.pt --zone config/zones.example.json --max-frames 30
.venv/bin/python -m bordershield run --camera 0 --weights models/yolo26n.pt --zone config/zone.example.json
.venv/bin/python -m bordershield menu
.venv/bin/python -m bordershield prepare-dataset --train datasets/frames/session-train --val datasets/frames/session-val --test datasets/frames/session-test --output-dir datasets/bordershield
.venv/bin/python -m bordershield train-model --data datasets/bordershield/data.yaml --weights models/yolo26n.pt --output-dir runs/bordershield/fine-tune
.venv/bin/python -m bordershield evaluate-models --data datasets/bordershield/data.yaml --weights models/yolo26n.pt runs/bordershield/fine-tune/weights/best.pt --output runs/bordershield/test-comparison.json
.venv/bin/python -m bordershield export --data-dir data
.venv/bin/python -m bordershield score-events --help
.venv/bin/python -m bordershield extract-frames --help
.venv/bin/python -m bordershield annotate-frames --help
.venv/bin/python -m bordershield check-dataset --data datasets/bordershield/data.yaml
.venv/bin/python -m bordershield simulate
.venv/bin/python -m bordershield compare --video /absolute/path/clip.mp4 --weights models/yolo26n.pt models/yolo11n.pt --frames 100 --warmup 3 --output data/comparison.json
.venv/bin/python -m pytest -q
```

For the complete recommended order—from local footage through annotation,
session-based dataset splits, baseline evaluation, fine-tuning, alert scoring
and exam presentation—see [the local project workflow](docs/local-project-workflow.md).

`--help` lists all commands. Use `--fps` when timing metadata is unavailable or
to override it. Use `--no-video` to disable annotated MP4 output. The example zone
is illustrative: draw or supply a zone appropriate to your actual source.
Polygons support up to 64 vertices. Benchmark output must use a new filename;
existing files are never overwritten.

The comparison command measures unlabelled processing performance; it does not
evaluate accuracy or choose a winning model. Process RSS includes shared allocations.

`simulate` replays fourteen deterministic tracked-observation scenarios, including
crossings, boundary jitter, gaps and an ID switch. It creates a fresh directory
under `data/simulations/` with labelled synthetic videos, snapshots, a SQLite
history and `report.json`. Use `--output-dir` to choose a fresh directory.
YOLO and ByteTrack are bypassed: these are event-engine tests, not detector
accuracy tests. The report separates compliance with current rules from missed
ground-truth entries, so known gaps are not hidden behind passing policy checks.
Use `simulate --baseline` to disable recovery and compare the same trajectories.
The 0.5-second alert scoring window remains unchanged: a late recovered crossing
still fails that gate and is also listed separately as a late match within 3 seconds.

## Runtime files and entry rules

`data/events.sqlite3` holds sessions and indexed events with complete JSON payloads.
`data/sessions/<id>/` contains snapshots, optional annotated video, and `run.json`.
Snapshots use paths relative to `data/`. Back up the database and its evidence
directories together while monitoring is stopped. Exported JSON contains references
to evidence, not embedded images. Each run preserves its settings and result.

A tracked person's bottom-center crossing from known outside to inside generates
one entry event. Initial presence inside does not. Boundary observations are
uncertain, and one second without a definite observation expires ordinary membership.
The default 3-second continuity window can retain context across a missing track.
Recovery checks time, displacement and box size, requires at least two observations,
and rejects competing associations. A new-ID match additionally requires prior
motion in a compatible direction; a still-visible track cannot be claimed.
Recovered events are `possible_zone_entry`, explicitly marked as inferred in
their explanation, video banner and version-2 JSON `continuity` field. Existing
version-1 event records remain readable without a database migration.
Use `--recovery-seconds 0` or the dashboard's recovery-window setting to disable it.
CLI `--recovery-speed` and `--recovery-distance` bound motion/search in units of the
image's shorter side. These are configurable heuristics, not verified identities.
Track IDs remain temporary, session-local identifiers. Geometric recovery can
still confuse different people with similar motion and dimensions; review its evidence.

The engine reports observation-based events, not identity, authorization or intent.
Loitering, sensor fusion, audible alarms and multi-camera support are not implemented.

## Fine-tuning and exam demo

Fine-tuning needs permitted, representative footage, person-box annotations, and
recording-session-based train/validation/test splits. No dataset or weights are
bundled. Follow [the fine-tuning and accuracy workflow](docs/model-fine-tuning.md)
to compare a pretrained checkpoint with a fine-tuned one on frozen test data.
Detector metrics alone do not measure zone-entry alert quality. For repeatable
exam setup and a checklist of measured results to show, see
[the exam demo guide](docs/exam-demo.md). Never report accuracy values that have
not been measured on representative held-out footage.

## Continue in Codex

Open this repository directly in Codex or launch Codex CLI from it. `AGENTS.md`
contains the shared working instructions; no private Codex configuration is needed.
Run the test suite before making changes. Keep `.basecamp/`, local environments,
weights, footage, databases and outputs untracked. The older prototype remains
outside this repository, archived in place. No code imports or runtime paths depend
on it. The [phase handoff](docs/phase-20-final-project.md) indexes the reviewed
architecture, evidence and individual commits. Representative accuracy, sustained
performance and the physical camera demonstration remain open; the slow measured
full-pipeline run did not meet the exploratory FPS target. Formal academic
deliverables still require review against the actual evidence. Multi-zone
configuration, fine-tuning and exam preparation steps are described above; they
do not replace those open validation gates.
