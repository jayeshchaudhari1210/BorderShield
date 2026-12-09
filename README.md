# BorderShield

BorderShield is a local, presentation-ready Semester 1 prototype for monitoring
one perimeter zone in recorded video or a local camera feed. It uses a YOLO
detector with ByteTrack, saves alert snapshots and SQLite/JSON history, and
provides a Streamlit operator console. This is a runnable prototype, not a
validated security product: accuracy, field reliability and real-time operation
have not been established.

## Run the demo

Use Python 3.14 from this repository:

```bash
./scripts/run.sh
```

On Windows, run `scripts\run.bat`. First launch creates `.venv`, installs the
locked CPU environment and opens the guided menu. To start the dashboard
directly, run `.venv/bin/python -m streamlit run src/bordershield/app.py`
(`.venv\Scripts\python.exe` on Windows).

For a recorded-video demo, put a trusted local `.pt` checkpoint and clip on the
machine running the app. In **Setup**, select the video, enter the checkpoint
path, load the first frame, draw and confirm the polygon, then start monitoring.
Choose only classes present in the selected model; the default options are
person, car, motorcycle, bus, truck and dog. For a person-only fine-tuned model,
select **person** only. The app does not download model weights or videos.
Local-camera input refers to the machine running Streamlit, not the browser.

## Detection and alert behavior

The application resolves selected class names from the loaded model rather than
assuming fixed numeric class IDs. Zone occupancy is approximated by five points
on the detection box (four corners and center); at least three must be inside
the polygon. This is a bounding-box approximation, not a person silhouette,
pose estimate or identity check.

An outside-to-inside crossing creates a **LOW** alert. People and vehicles may
escalate to **MEDIUM** after 5 seconds in-zone and **HIGH** after 15 seconds or
three entries within 60 seconds. Animal entries remain LOW-only. These are
configurable thresholds, not evidence that a real threat has been identified.
The Monitor view shows the effective inference device and recent alert; History
can filter by class and severity, review snapshots and export JSON.

The default path is CPU. **Auto** uses CUDA only when the installed PyTorch build
can access it; an explicit CUDA request fails clearly when unavailable. The
included dependency lock and Docker image are CPU-oriented. GPU operation needs
a separately installed compatible PyTorch environment and a smoke test on the
presentation machine. Processing speed depends on the model, input size,
hardware and source video; no real-time guarantee is made.

## Training and evaluation

Training is optional and requires a permission-cleared, labelled dataset. The
repository does not track datasets or model weights. The guided menu and CLI can
extract frames, manually annotate the six target classes, build
train/validation/test splits, check YOLO labels, evaluate local checkpoints and
fine-tune from an existing local `.pt` file. The validator accepts a nonempty
prefix of the ordered classes person, car, motorcycle, bus, truck and dog. A
person-only training dataset produces a person-only model. Dataset and
checkpoint files are never downloaded by these commands.

Keep complete recording sessions separated between train, validation and test.
Use validation for decisions and hold the test split for final comparison.
Detection metrics do not measure zone-entry quality; `score-events` separately
compares exported crossing alerts with manually labelled entry times. Structural
checks do not establish annotation quality, representative coverage or model
accuracy. See [model fine-tuning](docs/model-fine-tuning.md) for the workflow
and the [model/data resource register](docs/model-data-resource-register.md) for
provenance and dataset-license gates.

Example:

```bash
./scripts/run.sh check-dataset --data /path/to/dataset/data.yaml
./scripts/run.sh evaluate-models --data /path/to/dataset/data.yaml \
  --weights /path/to/local-model.pt --split val --device cpu \
  --output /path/to/results/validation.json
./scripts/run.sh train-model --data /path/to/dataset/data.yaml \
  --weights /path/to/local-model.pt --device cpu \
  --output-dir /path/to/results/person-finetune
```

Keep footage, labels, checkpoints and generated reports outside Git. Check
`git status` before every commit; ignore rules are not a substitute for review.
Review the terms for all data and model weights before sharing.

## Docker

Docker Compose keeps the existing single-container architecture and CPU lock.
Create `models/` and `videos/`, place local files there, then run:

```bash
docker compose up --build -d
```

Open **http://localhost:8501** and use container paths such as
`/app/videos/demo.mp4` and `/app/models/model.pt`. The default Compose setup does
not map a physical camera or provide CUDA. Stop it with `docker compose stop`.
The persistent data volume preserves event history; `docker compose down -v`
removes it.

## CLI and checks

```bash
./scripts/run.sh --help
./scripts/run.sh run --video /path/to/demo.mp4 --weights /path/to/model.pt \
  --zone config/zone.example.json --device auto --max-frames 30
./scripts/run.sh export --data-dir data
./scripts/run.sh simulate
./scripts/run.sh
.venv/bin/python -m pytest -q
```

The simulation exercises event rules with synthetic observations, not the
detector or real footage. Run the tests from this repository; local models,
videos, databases, environments and generated output should remain untracked.

## Contribution credit

The local dataset preparation, annotation, training and event-scoring workflow
adapts work from [Naks-bro/BorderShield](https://github.com/Naks-bro/BorderShield/tree/copilot/exam-ready-workflow),
used with the author's explicit permission. See [CONTRIBUTING.md](CONTRIBUTING.md).
