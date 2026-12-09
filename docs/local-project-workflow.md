# Run BorderShield as a local exam project

This is the single-machine workflow for preparing a labelled dataset, training
and comparing local person-priority models, scoring alerts, and launching the
exam demo. It does not fetch datasets or model weights. Obtain files yourself,
check their terms, and keep original videos, labels and checkpoints out of Git.

## Start the guided menu

On Linux/macOS, open a terminal in the repository and run:

```bash
./scripts/run.sh
```

On Windows, run `scripts\run.bat`. First launch requires Python 3.14 and internet
access to install the pinned CPU environment; subsequent runs reuse `.venv`.
The terminal menu lists the available tasks. To skip the menu, append a normal
BorderShield CLI command, for example `./scripts/run.sh check-dataset --data
datasets/bordershield/data.yaml`.

## Recommended order

1. **Prepare source sessions.** Use the menu's frame extraction once per
   permitted recording. Give every session a separate output directory. Annotate
   frames with the menu's manual box annotator; mark empty frames explicitly and
   leave skipped frames pending.
2. **Build data splits.** Assign whole recording sessions—not random frames—to
   train, validation and test. In the menu, enter paths separated by semicolons.
   The build step copies image/label pairs to a new dataset directory and writes
   `data.yaml`. An existing output directory is never overwritten.
3. **Check the dataset.** Run the menu's dataset checker. Correct missing labels,
   malformed target-class boxes, duplicate images across splits and empty directories.
   Then inspect annotation quality yourself; a structural pass cannot assess it.
4. **Measure baseline.** Evaluate the pretrained `.pt` checkpoint against the
   validation split and keep the JSON report and checkpoint checksum. Use that
   result to decide whether fine-tuning is justified; keep the test split unseen.
5. **Fine-tune if the baseline justifies it.** Choose parameters and inspect
   training output. CPU training can be slow. Preserve the baseline; the best
   checkpoint and training summary are stored in the new run directory.
6. **Compare on the frozen test split.** Evaluate baseline and candidate in the
   same command using the same data YAML, image size and device. Do this final
   test comparison once; do not tune against its results.
7. **Measure entry alerts.** Run both checkpoints on the same recorded clip and
   zone configuration. Export each session, label actual zone crossing times,
   and use event scoring with a fixed matching window. Review snapshots and
   false alarms; detector mAP is not alert accuracy.
8. **Run the presentation demo.** Use a representative recording, local weights
   and one polygon zone. Show the annotated view, alert history and measured
   results. The menu can also launch the local Docker Compose demo.

## Use an existing local dataset

If a dataset has already been acquired with permission and converted to
Ultralytics YOLO format, you do not need to extract or annotate it again. Create
a `data.yaml` with train, validation and test **image** directories. The current
validator accepts a nonempty prefix of the ordered target classes `person`,
`car`, `motorcycle`, `bus`, `truck`, `dog`, with class IDs starting at 0.
Person-only data uses class 0 and produces a person-only fine-tuned model; it does
not preserve the other pretrained classes. Run **Check dataset**, then
**Measure/evaluate** and **Fine-tune**. The loader does not convert
COCO/CSV/other annotation formats or verify the dataset publisher's license;
review and convert those datasets separately.

## Keep outputs separate from source

Keep `datasets/`, `runs/`, `models/`, `videos/` and generated `data/` local.
Check `git status` before every commit; ignore rules are not a substitute for
review. Never stage raw footage, private annotations, model weights or generated
databases with source changes.

## Known boundaries

- Dataset discovery/download and license decisions are manual.
- Frame selection is uniform sampling; it does not identify informative frames.
- Boxes are manual; the annotator does not decide whether a person is present.
- Exact file checks cannot detect visually similar adjacent frames or poor splits.
- Fine-tuning requires a valid dataset and may need a GPU for practical speed.
- Detector metrics and event-alert metrics answer different questions.
- GPU capability, physical cameras, and Windows/macOS container performance need
  verification on the actual demonstration machine.
