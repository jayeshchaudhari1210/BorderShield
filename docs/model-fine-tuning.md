# BorderShield model fine-tuning and accuracy evaluation

This workflow is for an explicitly approved, locally collected and labelled
person-priority or multi-class dataset. No footage, annotations or weights are
included in the repository. Do not describe a fine-tuned model as more accurate
until its frozen held-out results support that claim.

## 1. Collect and annotate suitable footage

Record scenes resembling the intended fixed-camera use: camera height and angle,
person distance and scale, lighting, occlusion, clothing variation, empty periods,
and multiple people. Use footage you have permission to record and process, and
obtain consent where appropriate. Keep original video private and outside Git.

Extract candidate images separately for each recorded session. This command
samples at one-second intervals by default; change the interval to balance
annotation workload against visual variety:

```bash
.venv/bin/python -m bordershield extract-frames --video videos/session-01.mp4 --output-dir datasets/frames/session-01 --interval-seconds 1
```

The output includes `images/`, a `manifest.csv` with frame index, source time,
image checksum and `annotation_status=pending`, and a summary with the source
video checksum. Output directories must be new; choose a different directory
for every recording session. Extracted frames are not labels and are deliberately
not ready for training until a human annotates them.

On a desktop with OpenCV GUI support, start the offline box annotator:

```bash
.venv/bin/python -m bordershield annotate-frames --input-dir datasets/frames/session-01
```

The annotator supports the ordered classes `person`, `car`, `motorcycle`, `bus`,
`truck`, and `dog`. Press `1`–`6` to select the class, then `A` and draw one box;
repeat for each visible object. Press `S` to save boxes, `E` to explicitly mark
a reviewed frame as empty, `U` to undo the last box, `C` to clear all boxes,
`N` to leave the frame pending and move on, or `Q` to stop. `S` only saves when
a box exists; pressing it without a box leaves the frame open. `E` only records
a negative when no boxes are drawn. YOLO labels
are saved beside the extracted images under `labels/`, and the manifest tracks
review status. Continue refining boxes or use a dedicated annotation tool for
large datasets.

The output labels use the YOLO detection format:

```text
class_id x_center y_center width height
```

Coordinates are normalized to 0–1. Class ID 0 is `person`, followed by the
classes in the order above. The validator accepts a nonempty prefix of that
ordered list. For a person-only model use `names: [person]`; for a multi-class
model include the classes actually annotated in that exact order. A person-only
fine-tuned model will not retain the other pretrained classes. Include
negative/empty frames with empty label files. Do not label only successful zone
crossings: that biases the detector and does not measure false detections.
Update the manifest after annotation/review and organize completed image/label
pairs into the train, validation and test directories below. Allocate complete
recording sessions to only one split.

## 2. Split without leakage

Use complete recording sessions or camera locations for each split. Never place
nearby frames from the same clip in both training and test. Keep augmentation
copies in their source split. A practical starting structure is:

```text
datasets/bordershield/
  data.yaml
  images/{train,val,test}/
  labels/{train,val,test}/
```

Create `datasets/bordershield/data.yaml`:

```yaml
path: /absolute/path/to/datasets/bordershield
train: images/train
val: images/val
test: images/test
names:
  0: person
```

Keep a separate manifest with clip checksum, source/permission, recording
conditions, split, annotation version and frame extraction settings. Freeze the
test split before tuning confidence, image size, epochs or other parameters.

Before any model run, check the dataset structure and labels:

```bash
.venv/bin/python -m bordershield check-dataset --data datasets/bordershield/data.yaml
```

The command prints JSON with image/label/box counts per split and returns a
nonzero exit status if required splits, labels, box values, class IDs or exact
cross-split duplicate checks fail. Empty label files are valid negative images.
This catches structural mistakes, not adjacent-frame leakage, poor annotations
or whether the footage represents your intended use; review those manually.

## 3. Measure a development baseline

Evaluate the current model on the same held-out dataset before training. From the
repository root, using the installed Ultralytics environment:

```bash
./scripts/run.sh evaluate-models --data datasets/bordershield/data.yaml --weights models/yolo26n.pt --split val --image-size 640 --device cpu --output runs/bordershield/baseline-val.json
```

On a supported CUDA environment, use its verified device and batch size instead.
The current dependency lock is CPU-oriented; GPU training is not configured by
the Docker image. Keep the environment, model checksum and command with the
results. The generated JSON contains the dataset summary, checkpoint checksum
and Ultralytics validation metrics. Use this validation result to decide whether
fine-tuning is justified; do not use the test split for decisions.

For the locally acquired MOT20 subset, prepare and evaluate the sequence-split
data outside the repository:

```bash
.venv/bin/python -m bordershield prepare-mot20 --source-dir /path/to/mot20-source --output-dir /path/outside/repository/mot20-yolo --frame-step 25
.venv/bin/python -m bordershield evaluate-mot20 --source-dir /path/to/mot20-source --dataset-dir /path/outside/repository/mot20-yolo --weights models/yolo26n.pt --split val --image-size 640 --device cpu --confidence 0.35 --cpu-threads 2 --output /path/outside/repository/mot20-val.json
```

The converter uses whole-sequence splits (02+05 train, 01 validation, 03
held-out test) and keeps only marked pedestrian boxes as training positives.
The evaluation reports precision/recall, AP50, mAP50-95, pixel-height recall,
confidence sweeps, startup/inference timing and resource use. It filters marked
MOT20 distractor classes but is not an official TrackEval score. MOT20 is a
dense pedestrian benchmark, not a BorderShield perimeter-camera validation set.
Use validation for model/input/confidence decisions; reserve sequence 03 for a
single final comparison.

## 4. Fine-tune only if the baseline shows a detector gap

The annotator and training workflow support the six target classes, but the
checkpoint can only learn classes represented in its dataset. Select at runtime
only classes present in a fine-tuned checkpoint; a person-only dataset requires
`--classes person`. No custom intrusion or identity class is needed. A
conservative CPU starting run is:

```bash
./scripts/run.sh train-model --data datasets/bordershield/data.yaml --weights models/yolo26n.pt --epochs 20 --image-size 320 --batch 2 --device cpu --output-dir runs/bordershield/person-finetune
```

Training is CPU-intensive and may take a long time. On a verified GPU setup,
choose an image size and batch size that fit available memory; record them rather
than changing several variables at once. The resulting checkpoint is normally
written to:

```text
runs/bordershield/person-finetune/weights/best.pt
```

Do not overwrite the baseline weights. Keep the dataset, caches, training output,
and checkpoints local and untracked; review the model and dataset distribution
terms before sharing.

## 5. Compare once on frozen test data

Evaluate the baseline and fine-tuned checkpoints with the exact same test split,
image size and device:

```bash
./scripts/run.sh evaluate-models --data datasets/bordershield/data.yaml --weights models/yolo26n.pt runs/bordershield/person-finetune/weights/best.pt --image-size 640 --device cpu --output runs/bordershield/frozen-test-comparison.json
```

Compare precision, recall, mAP50 and mAP50-95, plus per-image false detections and
misses in the stored results. Keep the baseline result. Do not select settings by
repeatedly inspecting test results; use validation data for tuning. Detection
scores do not equal zone-entry alert accuracy.

For the prepared MOT20 data, use `evaluate-mot20 --split test` only after
freezing the checkpoint and inference settings. The held-out labels are for one
final comparison, not iterative tuning. Box-height bins are apparent pixel
scale only; they do not establish physical distance.

For event evaluation, run both weight files on the same held-out clips with
the same zone and settings, then compare alerts against manually labelled
crossing times and zone IDs. Report event precision/recall, duplicate alerts,
missed entries, false alerts per hour, alert delay, and processing FPS. Inspect
false positives and misses individually. The built-in `simulate` command tests
the event rules with synthetic observations only; it does not evaluate YOLO,
real footage or model accuracy.

For a reproducible alert report, copy
`config/ground-truth.example.csv` to a new file and replace the example rows with
the true entry time (seconds from the start of the clip) and zone ID for every
crossing. Export a completed session, then score it:

```bash
.venv/bin/python -m bordershield export --data-dir data --session SESSION_ID > data/session-events.json
.venv/bin/python -m bordershield score-events --truth data/ground-truth.csv --events data/session-events.json --duration-seconds 120 --window-seconds 0.5 --output data/session-metrics.json
```

Use the actual clip duration. The report contains TP/FP/FN, precision, recall,
F1, false alerts per hour and mean alert delay overall and by zone. Matching is
one-to-one, requires the same zone ID, and accepts an alert no later than the
configured window after a labelled crossing. Review whether that window is
appropriate before testing and keep it fixed across model comparisons.

## 6. Use the chosen local checkpoint

After recording the comparison and choosing a checkpoint based on held-out
evidence, point Setup at that existing `.pt` file or run:

```bash
.venv/bin/python -m bordershield run --video /absolute/path/test-clip.mp4 --weights runs/bordershield/person-finetune/weights/best.pt --zone config/zone.example.json --classes person --data-dir data/final-demo
```

Keep a copy of the exact model checksum, dataset manifest, training settings,
test metrics and known limitations with the exam results. A model that improves
box detection may still worsen entry alerts or run too slowly for the source.
