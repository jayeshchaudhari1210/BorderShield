import subprocess
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "src" / "bordershield" / "app.py"


def _ask(label: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default else ""
    answer = input(f"{label}{suffix}: ").strip()
    return answer or (default or "")


def _paths(label: str) -> list[str]:
    print("Enter full paths separated by semicolons. Use paths from separate recording sessions.")
    return [value.strip() for value in _ask(label).split(";") if value.strip()]


def _run_cli(*arguments: str) -> int:
    return subprocess.run([sys.executable, "-m", "bordershield", *arguments], cwd=ROOT).returncode


def _extract():
    video = _ask("Local permitted video path")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    default_dir = str(Path("datasets/frames") / f"{Path(video).stem}-{stamp}")
    output = _ask("New output directory", default_dir)
    interval = _ask("Sampling interval in seconds", "1")
    maximum = _ask("Maximum frames (blank for entire video)")
    args = ["extract-frames", "--video", video, "--output-dir", output,
            "--interval-seconds", interval]
    if maximum:
        args.extend(("--max-frames", maximum))
    _run_cli(*args)


def _prepare_dataset():
    split_sessions = {}
    for split in ("train", "val", "test"):
        paths = _paths(f"{split} session folders")
        if not paths:
            print(f"At least one {split} session is required.")
            return
        split_sessions[split] = paths
    output = _ask("New dataset output directory", "datasets/bordershield")
    args = ["prepare-dataset", "--output-dir", output]
    for split, paths in split_sessions.items():
        args.extend((f"--{split}", *paths))
    _run_cli(*args)


def _evaluate():
    data = _ask("Dataset YAML path", "datasets/bordershield/data.yaml")
    weights = _paths("Local .pt checkpoint paths to compare")
    if not weights:
        print("At least one local checkpoint is required.")
        return
    split = _ask("Split (val for development; test only for final comparison)", "val")
    image_size = _ask("Validation image size (multiple of 32)", "640")
    device = _ask("Device (cpu or available CUDA device)", "cpu")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output = _ask("New result JSON path", f"runs/bordershield/{split}-evaluation-{stamp}.json")
    _run_cli("evaluate-models", "--data", data, "--weights", *weights,
             "--image-size", image_size, "--device", device, "--split", split, "--output", output)


def _train():
    print("Use a separate validation session for tuning and keep the test session frozen.")
    print("Run menu option 5 on the pretrained checkpoint first to save your baseline.")
    data = _ask("Validated dataset YAML", "datasets/bordershield/data.yaml")
    weights = _ask("Existing local pretrained .pt checkpoint", "models/yolo26n.pt")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output = _ask("New training output directory", f"runs/bordershield/fine-tune-{stamp}")
    epochs = _ask("Epochs", "20")
    image_size = _ask("Training image size (multiple of 32)", "320")
    batch = _ask("Batch size", "2")
    device = _ask("Device (cpu or available CUDA device)", "cpu")
    _run_cli("train-model", "--data", data, "--weights", weights,
             "--output-dir", output, "--epochs", epochs, "--image-size", image_size,
             "--batch", batch, "--device", device)


def _run_demo():
    source = _ask("Demo clip path (blank to use dashboard Setup)")
    weights = _ask("Model weights path (blank to use dashboard Setup)")
    if not source or not weights:
        print(f"Starting the dashboard. Use Setup to choose the clip and local weights.\n{sys.executable} -m streamlit run {APP}")
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(APP)], cwd=ROOT)
        return
    zones = _ask("Zone JSON path", "config/zones.example.json")
    output = _ask("New evidence/output directory",
                  f"data/exam-demo-{datetime.now():%Y%m%d-%H%M%S}")
    _run_cli("run", "--video", source, "--weights", weights, "--zone", zones,
             "--data-dir", output)


def _run_container():
    if not (ROOT / "models").is_dir() or not (ROOT / "videos").is_dir():
        print("Create models/ and videos/ first, then place your local .pt weights and demo clip there.")
        return
    result = subprocess.run(["docker", "compose", "up", "--build", "-d"], cwd=ROOT)
    if result.returncode == 0:
        print("Container started. Open http://localhost:8501; stop it with: docker compose stop")


def run_menu() -> int:
    actions = {
        "1": ("Extract frames from a recording session", _extract),
        "2": ("Manually annotate extracted frames", lambda: _run_cli(
            "annotate-frames", "--input-dir", _ask("Frame session directory"))),
        "3": ("Build train/validation/test data from annotated sessions", _prepare_dataset),
        "4": ("Check dataset labels and split structure", lambda: _run_cli(
            "check-dataset", "--data", _ask("Dataset YAML", "datasets/bordershield/data.yaml"))),
        "5": ("Measure models on validation data or final test comparison", _evaluate),
        "6": ("Fine-tune a person detector", _train),
        "7": ("Score zone-entry alerts against labelled crossing times", lambda: _run_cli(
            "score-events", "--truth", _ask("Ground-truth CSV"),
            "--events", _ask("Event export JSON"),
            "--duration-seconds", _ask("Video duration in seconds"),
            "--window-seconds", _ask("Matching window in seconds", "0.5"),
            "--output", _ask("New report JSON path",
                             f"runs/bordershield/event-metrics-{datetime.now():%Y%m%d-%H%M%S}.json"))),
        "8": ("Run the exam demo/dashboard", _run_demo),
        "9": ("Run deterministic event-engine simulation", lambda: _run_cli("simulate")),
        "10": ("Build and start the local Docker demo", _run_container),
        "11": ("Run the test suite", lambda: subprocess.run(
            [sys.executable, "-m", "pytest", "-q"], cwd=ROOT).returncode),
    }
    while True:
        print("\nBorderShield — local project workflow")
        for key, (title, _) in actions.items():
            print(f"{key}. {title}")
        print("0. Exit")
        choice = input("Choose an action: ").strip()
        if choice == "0":
            return 0
        action = actions.get(choice)
        if action is None:
            print("Choose one of the listed numbers.")
            continue
        try:
            action[1]()
        except (KeyboardInterrupt, EOFError):
            print("\nAction cancelled.")
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"Action failed: {exc}")
