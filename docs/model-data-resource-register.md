# BorderShield model and dataset resource register

This register records sources reviewed for local person-detection evaluation.
It is a provenance and permission gate, not an endorsement or legal opinion.
Four official MOT20 training-sequence videos and their label archive were
downloaded for non-commercial, local evaluation; all remain outside Git. No
third-party checkpoint was downloaded.

## Project dataset leads

| Lead from the project master | Suitability and current gate |
|---|---|
| i-LIDS Sterile Zone | Relevant fixed-camera scenario, but current access and license were not established. Treat as a lead only; confirm current terms before access or use. |
| FOLDOUT | The cited study says supporting data are not public. Not an obtainable dataset for this run. |
| UCF-Crime, ShanghaiTech, Avenue, UCSD Ped1/Ped2 | Anomaly/localization data can support anomaly research, but are not a substitute for person boxes or labeled perimeter-entry events. Check each dataset's own terms if considered for another experiment. |
| Consented local recordings | Best match for the intended camera, distance, zone and alert behavior. Record permission, source checksum, camera/session and scene conditions; label full clips, including empty and occluded cases. None with verified person labels was found locally for this evaluation. |

## Dataset platforms and specific candidates

| Source | Review required before use |
|---|---|
| [Roboflow Universe](https://universe.roboflow.com/) | Review the exact project and version: license, original-media rights, class mapping, annotation quality, split leakage, export terms and permission for training/use of derived weights. Roboflow says the project license is shown in “Cite this Project”; if no license is specified, the author reserves all rights. See [license guidance](https://docs.roboflow.com/datasets/universe/universe/find-a-dataset-on-universe) and [versioning](https://docs.roboflow.com/datasets/versions/dataset-versions). |
| [Hugging Face Datasets](https://huggingface.co/datasets) | Read the exact dataset card, license metadata, source-media terms and files. A card's metadata or a mirror does not grant rights beyond the original source. See [dataset-card guidance](https://huggingface.co/docs/hub/datasets-cards). |
| [Kaggle Datasets](https://www.kaggle.com/datasets) | Review the uploader's exact license field and upstream provenance. Mirrors may add restrictions or omit source-media rights; do not infer permission from search results. See [Kaggle dataset guidance](https://www.kaggle.com/docs/datasets). |
| [CrowdHuman](https://www.crowdhuman.org/download.html) | The published terms limit use to non-commercial research/education and say not to distribute the images. Potentially useful for occlusion research, but not approved here; evaluate derivative-model and presentation/distribution implications before any use. |
| [MOT20](https://motchallenge.net/data/MOT20/) | Published as CC BY-NC-SA 3.0, with possible additional original-source conditions. Four official training sequences and labels are used locally under the confirmed non-commercial, no-redistribution boundary; checksums and sequence splits are recorded below. |

### Platform listings checked

These are discovery leads, not approved acquisitions. Listing metadata does not
replace a version-specific rights and annotation review.

| Listing | Observed metadata | Decision |
|---|---|---|
| [Person CCTV Dataset by Projects (Roboflow)](https://universe.roboflow.com/projects-l2904/person-cctv-dataset) | Search listing reports 1,800 images, four versions, a `person` class and CC BY 4.0. The project page could not be fetched in this review (HTTP 403), so the exact version, source media, annotations and license were not independently checked. | Potential scene-fit lead only. Do not download until the exact version and source-media terms are verified. |
| [MOT20 on Hugging Face](https://huggingface.co/datasets/Lekim89/MOT20) | Mirror page describes pedestrian detection/tracking and the MOTChallenge structure. Its visible license field was blank; the card instructs users to follow the original MOTChallenge terms. It reports training annotations, but test ground truth is not publicly provided. | Prefer the original MOTChallenge source and terms. The older local MOT20-06 excerpt remains unlabelled; the separate official training subset below supplies sequence-level labels. Do not download the mirror. |
| [People Detection (Kaggle), version 1](https://www.kaggle.com/datasets/adilshamim8/people-detection) | Kaggle metadata declares CC BY-ND 4.0 and a 2,086,864,755-byte archive. Its description points to [Leo Ueno's Roboflow project](https://universe.roboflow.com/leo-ueno/people-detection-o4rdr); upstream image rights and exact source-version provenance still need independent review. | Do not use for training or derivative weights without resolving the NoDerivatives and upstream-rights issues. No download. |

Before any additional acquisition or training, record the exact dataset/version,
owner and source-media terms, license, permitted purpose, annotations/classes,
split construction, attribution, checksum, and whether a trained model may be
used or shared. The current acquisition is limited to the approved MOT20 subset;
keep source material and derivatives outside Git.

## Local checkpoint provenance

| Local checkpoint | SHA-256 | Provenance and disposition |
|---|---|---|
| YOLO26n | `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef` | Matches the locally available prototype copy. The prototype asset record points to the official Ultralytics assets release. Check the applicable Ultralytics terms before distributing weights or a derived model. |
| YOLO26s | `646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b` | Matches the locally available prototype copy and its recorded official assets source. Treat weight terms separately from source-code licensing; do not redistribute in this project. |
| YOLO26m | `401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7` | Matches the locally available prototype copy and its recorded official assets source. Larger size alone does not establish a quality advantage. |
| YOLO11n | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` | Present locally and recorded in the historical model-selection phase. Exact acquisition provenance/terms were not independently established in this review; restrict to local evaluation and do not redistribute. |

The GitHub repositories reviewed at pinned revisions in
[`phase-03-existing-solutions.md`](phase-03-existing-solutions.md) are not
approved checkpoint sources:

| Repository | Code license observed | Weight/data status | Disposition |
|---|---|---|---|
| [AI-Based-Threat-Detection-for-Border](https://github.com/rezwan-codes/AI-Based-Threat-Detection-for-Border) | No recognized repository license | `best.pt` and dataset YAML are present, but provenance and terms are not established. | Do not use its code, weights or dataset. |
| [Border-Surveillance-System](https://github.com/subhayudas/Border-Surveillance-System) | No recognized repository license | `yolov8n.pt` is present; its source and terms are not established. | Do not use its code or checkpoint. |
| [AI-Driven-Border-Security-and-Strategic-Management-System](https://github.com/keshav-077/AI-Driven-Border-Security-and-Strategic-Management-System) | MIT | Code licensing does not establish rights for notebook outputs, weights or training data. | Code is not a compatible drop-in; do not use its weights/data. |
| [KAVACH](https://github.com/ritvik302005/KAVACH) | No recognized repository license | No tracked `.pt` checkpoint was found in the inspected tree. | Do not use its code or assume the README establishes a model artifact. |
| [BorderGuard-AI](https://github.com/avartan007/BorderGuard-AI) | MIT | A `best.pt` is tracked, but checkpoint/data provenance and terms are separate and unresolved. | Do not use the checkpoint; README model claims were not reproduced. |

README claims and tracked `.pt` files do not establish checkpoint provenance,
model quality or dataset rights. No code, checkpoint or dataset from those
repositories was copied or downloaded.

## Local qualitative clips

The following existing clips were used for CPU speed and tracked-observation
checks only. Their checksums pin the exact local inputs; counts from an
unlabeled clip are not precision, recall or accuracy.

| Clip | SHA-256 | Source and terms |
|---|---|---|
| `wide-plaza.mp4` | `ea7643738a28ebab4ac5adb9e412df2830206c79deb65ed7005c1e91807830a7` | Pexels source, Evgenij Mikhailov; see [Pexels license](https://www.pexels.com/license/). |
| `meva-cctv-courtyard-active.mp4` | `b398ebded67d0d3d068657c9e5979398cd9585e6e658d2faaddbc03c976976a1` | MEVA KF1 excerpt, CC BY 4.0; retain attribution and note trimming/re-encoding if sharing any derived media. |
| `mot20-busy-street.mp4` | `cec90e4908b895bfda47456693c4c0fd5a9a5d0b4268c0048383d521b02aff27` | MOT20-06 excerpt, CC BY-NC-SA 3.0, with possible original-source conditions; non-commercial local evaluation only. |

These clips remain unlabeled. No human-authored person boxes matching local
BorderShield footage were found in the inspected active `datasets/` and `data/`
paths or the authorized prototype `data/` folder. The MOT20 measurements below
apply only to the external MOT20 domain; they do not establish accuracy on
BorderShield's intended cameras or zone-entry alerts.

## Initial isolated CPU comparison

Each checkpoint was measured in a fresh process on the first 60 frames of each
clip, with 3 warm-up inferences, image size 640, confidence 0.35, CPU and 2 CPU
threads. Environment: PyTorch `2.14.1+cpu`, Ultralytics `8.4.173`. This is one
pass per model/clip, not a repeated or statistically supported ranking.

“Decode + infer/track FPS” includes video reads and `YoloTracker.infer`, but not
overlay rendering, evidence persistence or annotated-video encoding. “p95”
is per-frame inference/tracking latency; RSS is peak process memory after model
loading and includes runtime allocations. Person counts are tracked observations
over 60 frames, not unique people or labeled true positives.

| Clip | Checkpoint | Decode + infer/track FPS | p95 inference (ms) | Peak RSS (MiB) | Person observations |
|---|---|---:|---:|---:|---:|
| Wide plaza | YOLO26n | 9.64 | 116.4 | 527 | 738 |
| Wide plaza | YOLO26s | 4.46 | 276.4 | 607 | 817 |
| Wide plaza | YOLO26m | 1.76 | 617.8 | 734 | 787 |
| Wide plaza | YOLO11n | 9.51 | 122.0 | 530 | 761 |
| MEVA courtyard | YOLO26n | 9.14 | 124.1 | 524 | 69 |
| MEVA courtyard | YOLO26s | 4.05 | 296.2 | 610 | 151 |
| MEVA courtyard | YOLO26m | 1.72 | 635.2 | 686 | 282 |
| MEVA courtyard | YOLO11n | 9.79 | 119.3 | 532 | 72 |
| MOT20 street | YOLO26n | 12.76 | 86.0 | 493 | 482 |
| MOT20 street | YOLO26s | 5.46 | 224.7 | 571 | 324 |
| MOT20 street | YOLO26m | 2.18 | 543.3 | 675 | 453 |
| MOT20 street | YOLO11n | 12.60 | 99.6 | 494 | 569 |

Different observation counts are not evidence of better recall: the clips are
unlabeled, the counts include tracking behavior, and no match-to-ground-truth
was computed. No accuracy or model-superiority claim follows.

## One-pass YOLO26n resolution sweep

The same 60-frame CPU comparison was run at 320, 640 and 960 input pixels on
wide-plaza and MOT20. Settings were confidence 0.35, 3 warm-up inferences and 2
CPU threads. These are single-run observations, not an accuracy evaluation.

| Clip | Input size | Decode + infer/track FPS | p95 inference (ms) | Peak RSS (MiB) | Person observations |
|---|---:|---:|---:|---:|---:|
| Wide plaza | 320 | 3.95 | 539.3 | 510 | 473 |
| Wide plaza | 640 | 9.64 | 116.4 | 527 | 738 |
| Wide plaza | 960 | 1.49 | 848.7 | 562 | 856 |
| MOT20 street | 320 | 12.21 | 101.5 | 480 | 40 |
| MOT20 street | 640 | 12.76 | 86.0 | 493 | 482 |
| MOT20 street | 960 | 2.70 | 457.7 | 500 | 1,022 |

Input size changed both processing time and tracked-observation counts. The
counts cannot determine which size detects more real people, and the wide-plaza
320 result was slower than its 640 run in this single pass. Do not infer recall
or select a deployment size from these unlabeled clips. The original reports
recorded warmed processing and peak RSS but not model-load or warm-up durations;
the `compare` command now records those timings for subsequent runs.

A second, rotated-order model pass was attempted but stopped after host CPU
contention made its first three wide-plaza results markedly slower than the
initial pass. Those partial results are excluded; the model comparison remains
one pass per model/clip and is not a repeatable ranking.

## Labeled MOT20 sequence evaluation

The official MOT20 training videos and `MOT20Labels.zip` were downloaded under
the confirmed non-commercial, local-only terms and converted outside Git at a
one-second sampling rate. The videos are half the dimensions recorded in
`seqinfo.ini`; conversion verifies aspect ratio and rescales boxes to the video
frames. The prepared person-only data has sequence-level splits:

| Split | MOT20 sequences | Sampled images | Active person boxes |
|---|---|---:|---:|
| Train | 02, 05 | 245 | 32,126 |
| Validation | 01 | 18 | 830 |
| Held-out test | 03 | 97 | 12,648 |

Sequence 03 is withheld from this experiment's training and validation, but it
is part of the official MOT20 training split; it is **not** the hidden official
challenge test set.

Label archive SHA-256:
`95decf629c332f80ace18024bf876996e6be89908ec593f05cda000270d6d9ad`. Per-video
hashes are retained in the generated `provenance.json`. Active MOT class 1 with
nonzero mark is positive. The evaluator ignores unmatched detections overlapping
marked MOT20 distractor classes 2, 6, 7, 8 or 12 at IoU >= 0.5. It uses
confidence-ordered greedy one-to-one matching and 101-point AP; it is a
transparent MOT20-style detection protocol, **not an official TrackEval score**.
It preserves the runtime `max_det=300` cap and reports box-height bins as pixel
scale, not physical distance.

One CPU pass per local checkpoint on validation sequence 01, 640 input,
confidence 0.35, 2 CPU threads:

| Checkpoint | Evaluation FPS | p95 inference ms | AP50 | mAP50-95 | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| YOLO26n | 11.82 | 126.9 | 0.542 | 0.240 | 0.993 | 0.165 |
| YOLO26s | 4.86 | 301.2 | 0.566 | 0.269 | 0.977 | 0.208 |
| YOLO26m | 2.05 | 570.2 | 0.610 | 0.292 | 0.994 | 0.206 |
| YOLO11n | 7.99 | 197.9 | 0.572 | 0.257 | 0.973 | 0.214 |

No model dominates both measured quality and speed. Confidence sweeps on YOLO26n
validation showed that lowering confidence from 0.35 to 0.10 increased recall
from 0.165 to 0.330 at 640 input (precision 0.870); this is a validation
tradeoff, not a deployment recommendation.

YOLO26n resolution comparison on the same validation images:

| Input | Evaluation FPS | p95 inference ms | AP50 | mAP50-95 | Precision @ 0.35 | Recall @ 0.35 | Recall @ 0.10 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 320 | 19.29 | 96.4 | 0.375 | 0.127 | 1.000 | 0.028 | 0.167 |
| 640 | 11.82 | 126.9 | 0.542 | 0.240 | 0.993 | 0.165 | 0.330 |
| 960 | 7.16 | 211.8 | 0.586 | 0.262 | 0.965 | 0.296 | 0.466 |

The validation sequence has only one active person box below 32 pixels high;
its size-bin estimate is not meaningful. At 960, recall was 0 for that box and
0.018 for 32-64px boxes, versus 0.369 for boxes >=64px. Thus the apparent gain
is concentrated on larger visible people; small/distant-person performance
remains unproven and weak. These MOT20 scenes are far denser than typical border
perimeter footage, and local camera footage still has no human labels.

One frozen pass on the internal held-out MOT20 sequence 03 comparison:

| Checkpoint | Input | Evaluation FPS | p95 inference ms | AP50 | mAP50-95 | Precision / recall @ 0.35 | Precision / recall @ 0.10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO26n | 640 | 9.96 | 179.7 | 0.544 | 0.189 | 0.808 / 0.029 | 0.877 / 0.210 |
| YOLO26n | 960 | 5.30 | 390.3 | 0.578 | 0.196 | 0.891 / 0.177 | 0.833 / 0.417 |
| YOLO26m | 640 | 1.26 | 1,270.5 | 0.606 | 0.216 | 0.785 / 0.019 | 0.868 / 0.174 |
| YOLO11n | 640 | 6.76 | 413.7 | 0.528 | 0.180 | 0.914 / 0.098 | 0.843 / 0.331 |

At confidence 0.35, YOLO26n 960 recall by person-box height was 0.028 below
32px, 0.159 at 32-64px and 0.503 at >=64px; the corresponding 640 recalls were
0.003, 0.018 and 0.152. Higher resolution materially improved recall on this
held-out sequence but remained weak for the smallest people and ran slower. The
confidence 0.10 column is a prespecified sweep point, not a threshold selected
from the held-out results. Each model/input result is one pass; the unusually
slow YOLO26m result is not a stable benchmark. No runtime policy change follows.

The five-epoch YOLO26n transfer-learning pilot was not run because the execution
permission gate denied the training action. No fine-tuned checkpoint exists.
Sequence 03 is from MOT20's published training split, withheld only within this
experiment; the hidden official challenge test labels are not available. The
result is not evidence of accuracy on BorderShield cameras or zone-entry alerts.

## Full-pipeline smoke check

The CLI processed 2 frames from the local wide-plaza clip with YOLO26n on CPU
and completed without an error. It reported 5.48 processing FPS and 20.72
seconds of startup; the first-run startup also created Ultralytics runtime
settings, so these figures are only a functional smoke check, not a steady-state
performance measurement. Video rendering was disabled for this bounded check.
