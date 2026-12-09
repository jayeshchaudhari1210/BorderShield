import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .geometry import Zone
from .records import Settings


def parser():
    root = argparse.ArgumentParser(description="BorderShield offline perimeter assessment")
    commands = root.add_subparsers(dest="command", required=True)
    simulation = commands.add_parser("simulate", help="Replay synthetic tracks with known crossings and injected failures")
    simulation.add_argument("--output-dir", help="Fresh output directory; default is a unique directory under data/simulations")
    simulation.add_argument("--baseline", action="store_true", help="Disable continuity recovery for comparison")
    run = commands.add_parser("run", help="Process a local clip or camera")
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--video")
    source.add_argument("--camera", type=int)
    run.add_argument("--weights", required=True, help="Existing local .pt weights")
    run.add_argument("--zone", required=True, help="JSON polygon or multi-zone configuration")
    run.add_argument("--data-dir", default="data")
    run.add_argument("--confidence", type=float, default=0.35)
    run.add_argument("--image-size", type=int, default=320)
    run.add_argument("--cpu-threads", type=int, default=2)
    run.add_argument("--device", default="cpu")
    run.add_argument("--fps", type=float)
    run.add_argument("--boundary-margin", type=float, default=0.005)
    run.add_argument("--track-expiry", type=float, default=1.0)
    run.add_argument("--recovery-seconds", type=float, default=3.0, help="Continuity window; 0 disables recovery")
    run.add_argument("--recovery-speed", type=float, default=0.75, help="Recovery motion in image short-sides per second")
    run.add_argument("--recovery-distance", type=float, default=0.6, help="Maximum recovery distance in image short-sides")
    run.add_argument("--max-frames", type=int)
    run.add_argument("--no-video", action="store_true")
    export = commands.add_parser("export", help="Export persisted event JSON")
    export.add_argument("--data-dir", default="data")
    export.add_argument("--session")
    export.add_argument("--event", action="append", dest="event_ids")
    score = commands.add_parser("score-events", help="Score exported alerts against labelled zone crossings")
    score.add_argument("--truth", required=True, help="CSV with zone_id,entry_time_seconds columns")
    score.add_argument("--events", required=True, help="JSON file produced by the export command")
    score.add_argument("--duration-seconds", type=float, required=True)
    score.add_argument("--window-seconds", type=float, default=0.5)
    score.add_argument("--output", required=True, help="New JSON report path; existing files are not overwritten")
    dataset = commands.add_parser("check-dataset", help="Validate YOLO person dataset labels and split structure")
    dataset.add_argument("--data", required=True, help="YOLO data.yaml with train, val and test image directories")
    extract = commands.add_parser("extract-frames", help="Extract video frames for manual person annotation")
    extract.add_argument("--video", required=True, help="Local source video")
    extract.add_argument("--output-dir", required=True, help="New directory for pending frames and manifest")
    extract.add_argument("--interval-seconds", type=float, default=1.0)
    extract.add_argument("--max-frames", type=int)
    annotate = commands.add_parser("annotate-frames", help="Manually draw person boxes on extracted frames")
    annotate.add_argument("--input-dir", required=True, help="Frame extraction directory containing manifest.csv")
    prepare = commands.add_parser("prepare-dataset", help="Build a YOLO dataset from complete annotated sessions")
    for split in ("train", "val", "test"):
        prepare.add_argument(f"--{split}", nargs="+", required=True, help=f"Annotated session directories for {split}")
    prepare.add_argument("--output-dir", required=True, help="New dataset output directory")
    evaluate = commands.add_parser("evaluate-models", help="Evaluate local checkpoints on the frozen test split")
    evaluate.add_argument("--data", required=True, help="Validated dataset YAML")
    evaluate.add_argument("--weights", nargs="+", required=True, help="One or more existing local .pt checkpoints")
    evaluate.add_argument("--image-size", type=int, default=640)
    evaluate.add_argument("--device", default="cpu")
    evaluate.add_argument("--split", choices=("val", "test"), default="test",
                          help="Use val while developing; hold test for final comparison")
    evaluate.add_argument("--output", required=True, help="New evaluation JSON path")
    train = commands.add_parser("train-model", help="Fine-tune a person detector from a pretrained local checkpoint")
    train.add_argument("--data", required=True, help="Validated dataset YAML")
    train.add_argument("--weights", required=True, help="Existing local pretrained .pt checkpoint")
    train.add_argument("--output-dir", required=True, help="New training run directory")
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument("--image-size", type=int, default=320)
    train.add_argument("--batch", type=int, default=2)
    train.add_argument("--device", default="cpu")
    menu = commands.add_parser("menu", help="Open the interactive local project workflow menu")
    compare = commands.add_parser("compare", help="Compare local models on identical unlabelled footage")
    compare.add_argument("--video", required=True)
    compare.add_argument("--weights", nargs="+", required=True)
    compare.add_argument("--frames", type=int, default=100)
    compare.add_argument("--warmup", type=int, default=3)
    compare.add_argument("--image-size", type=int, default=320)
    compare.add_argument("--cpu-threads", type=int, default=2)
    compare.add_argument("--confidence", type=float, default=0.35)
    compare.add_argument("--device", default="cpu")
    compare.add_argument("--fps", type=float)
    compare.add_argument("--output", required=True)
    return root


def main(argv=None) -> int:
    arguments = parser()
    args = arguments.parse_args(argv)
    try:
        if args.command == "simulate":
            from .simulation import run_simulation

            report = run_simulation(args.output_dir, recovery_seconds=0 if args.baseline else 3.0)
            print(json.dumps(report, indent=2))
            return 0 if report["summary"]["policy_checks_passed"] == report["summary"]["scenario_count"] else 1
        if args.command == "export":
            from .storage import EventRepository

            print(EventRepository(args.data_dir).export(args.session, args.event_ids))
            return 0
        if args.command == "score-events":
            from .event_evaluation import evaluate_events

            output = Path(args.output)
            if output.exists():
                raise FileExistsError("Evaluation output already exists; choose a new output filename")
            report = evaluate_events(args.truth, args.events, args.duration_seconds, args.window_seconds)
            with output.open("x", encoding="utf-8") as handle:
                handle.write(json.dumps(report, indent=2))
            print(json.dumps(report, indent=2))
            return 0
        if args.command == "check-dataset":
            from .dataset_validation import validate_dataset

            report = validate_dataset(args.data)
            print(json.dumps(report, indent=2))
            return 0 if report["valid"] else 1
        if args.command == "extract-frames":
            from .frame_extraction import extract_frames

            print(json.dumps(extract_frames(args.video, args.output_dir,
                                            args.interval_seconds, args.max_frames), indent=2))
            return 0
        if args.command == "annotate-frames":
            from .frame_annotation import annotate_frames

            print(json.dumps(annotate_frames(args.input_dir), indent=2))
            return 0
        if args.command == "prepare-dataset":
            from .dataset_preparation import prepare_dataset

            report = prepare_dataset(args.train, args.val, args.test, args.output_dir)
            print(json.dumps(report, indent=2))
            return 0
        if args.command == "evaluate-models":
            from .model_workflow import evaluate_models

            report = evaluate_models(args.data, args.weights, args.output,
                                     args.image_size, args.device, args.split)
            print(json.dumps(report, indent=2))
            return 0
        if args.command == "train-model":
            from .model_workflow import train_model

            report = train_model(args.data, args.weights, args.output_dir, args.epochs,
                                 args.image_size, args.batch, args.device)
            print(json.dumps(report, indent=2))
            return 0
        if args.command == "menu":
            from .workflow_menu import run_menu

            return run_menu()
        if args.command == "compare":
            from .benchmark import compare_models

            output = Path(args.output)
            if output.exists():
                raise FileExistsError("Benchmark output already exists; choose a new output filename")
            report = compare_models(args.video, args.weights, args.frames, args.warmup,
                                    args.image_size, args.confidence, args.device, args.fps, args.cpu_threads)
            with output.open("x", encoding="utf-8") as handle:
                handle.write(json.dumps(report, indent=2))
            print(json.dumps(report, indent=2))
            return 0
        from .controller import SessionController

        settings = Settings(source=args.camera if args.camera is not None else args.video,
                            weights=args.weights, data_dir=args.data_dir, confidence=args.confidence,
                            image_size=args.image_size, device=args.device, fps_override=args.fps,
                            boundary_margin=args.boundary_margin, track_expiry=args.track_expiry,
                            recovery_seconds=args.recovery_seconds, recovery_speed=args.recovery_speed,
                            recovery_distance=args.recovery_distance,
                            max_frames=args.max_frames, save_video=not args.no_video,
                            cpu_threads=args.cpu_threads)
        controller = SessionController(settings, Zone.load_many(args.zone))
        controller.start()
        try:
            status = controller.wait()
        except KeyboardInterrupt:
            controller.stop()
            status = controller.wait()
        print(json.dumps(asdict(status), indent=2))
        return 1 if status.state == "failed" else 0
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        arguments.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
