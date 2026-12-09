"""Launch with: python -m streamlit run src/bordershield/app.py"""
import base64
import hashlib
import logging
import re
import sqlite3
import tempfile
from pathlib import Path, PurePosixPath
from uuid import uuid4

import streamlit as st
from streamlit.components.v1 import declare_component

from bordershield.controller import ACTIVE, SessionController
from bordershield.geometry import Zone
from bordershield.records import DEFAULT_CLASS_NAMES, Settings
from bordershield.storage import EventRepository, configure_app_logging
from bordershield.vision import VideoInput

VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}
MODEL_EXTENSIONS = {".pt"}
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
DATA_DIR = Path("data")
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def preview(source):
    import cv2

    capture = VideoInput(source)
    try:
        frame = capture.read()
        if frame is None:
            raise ValueError("No preview frame available")
        ok, encoded = cv2.imencode(".png", frame.image)
        if not ok:
            raise OSError("Could not encode preview")
        return "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")
    finally:
        capture.close()


def _library_files(kind: str, data_dir: Path = DATA_DIR) -> dict[str, Path]:
    if kind == "video":
        roots = ((PROJECT_ROOT / "videos", "videos"), (data_dir / "uploads" / "videos", "uploads"))
        suffixes = VIDEO_EXTENSIONS
    elif kind == "model":
        roots = ((PROJECT_ROOT / "models", "models"), (data_dir / "uploads" / "models", "uploads"))
        suffixes = MODEL_EXTENSIONS
    else:
        raise ValueError(f"Unknown library type: {kind}")
    files = {}
    for root, label in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.iterdir(), key=lambda item: item.name.lower()):
            if path.is_file() and not path.is_symlink() and path.suffix.lower() in suffixes:
                files[f"{label}/{path.name}"] = path
    return files


def _store_upload(uploaded, kind: str, data_dir: Path = DATA_DIR) -> Path:
    if kind == "video":
        suffixes, directory = VIDEO_EXTENSIONS, data_dir / "uploads" / "videos"
    elif kind == "model":
        suffixes, directory = MODEL_EXTENSIONS, data_dir / "uploads" / "models"
    else:
        raise ValueError(f"Unknown upload type: {kind}")

    filename = PurePosixPath(uploaded.name.replace("\\", "/")).name
    suffix = Path(filename).suffix.lower()
    if not filename or suffix not in suffixes:
        choices = ", ".join(sorted(suffixes))
        raise ValueError(f"Choose a {kind} file with one of these extensions: {choices}")
    if uploaded.size > MAX_UPLOAD_BYTES:
        raise ValueError(f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit")
    content = uploaded.getvalue()
    if not content:
        raise ValueError("The selected file is empty")

    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", filename).strip(".-") or f"upload{suffix}"
    digest = hashlib.sha256(content).hexdigest()[:16]
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{digest}-{safe_name}"
    if not destination.exists():
        temporary_name = None
        try:
            with tempfile.NamedTemporaryFile(dir=directory, prefix=".upload-", delete=False) as temporary:
                temporary_name = temporary.name
                temporary.write(content)
            Path(temporary_name).replace(destination)
        finally:
            if temporary_name is not None:
                Path(temporary_name).unlink(missing_ok=True)
    return destination


def _select_file(kind: str, data_dir: Path) -> tuple[str | None, str | None]:
    files = _library_files(kind, data_dir)
    mode_key = f"{kind}_selection_mode"
    default_mode = "Local library" if files else "Upload"
    mode = st.radio(
        "Video source" if kind == "video" else "Model source",
        ["Local library", "Upload"],
        index=0 if default_mode == "Local library" else 1,
        horizontal=True,
        key=mode_key,
    )
    if mode == "Local library":
        if not files:
            st.info(f"No local {kind} files found. Upload one to continue.")
            return None, None
        options = list(files)
        preferred_model = next(
            (index for index, label in enumerate(options)
             if kind == "model" and Path(label).name == "yolo26n.pt"),
            0,
        )
        label = st.selectbox(
            "Choose a video" if kind == "video" else "Choose model weights",
            options,
            index=preferred_model,
            key=f"{kind}_library_selection",
        )
        selected = files[label]
        return str(selected), selected.name

    extensions = sorted(VIDEO_EXTENSIONS if kind == "video" else MODEL_EXTENSIONS)
    uploaded = st.file_uploader(
        "Upload one video" if kind == "video" else "Upload one local .pt model",
        type=[extension[1:] for extension in extensions],
        accept_multiple_files=False,
        key=f"{kind}_upload",
        help=f"Maximum size: {MAX_UPLOAD_BYTES // (1024 * 1024)} MB. The uploaded file is copied into ignored app storage.",
    )
    if uploaded is None:
        return None, None
    try:
        cache_key = f"{kind}_upload_cache"
        file_identity = (getattr(uploaded, "file_id", None), uploaded.name, uploaded.size)
        cached = st.session_state.get(cache_key)
        if cached and cached[0] == file_identity:
            destination = cached[1]
        else:
            destination = _store_upload(uploaded, kind, data_dir)
            st.session_state[cache_key] = (file_identity, destination)
    except (OSError, ValueError) as exc:
        st.error(str(exc))
        return None, None
    return str(destination), Path(uploaded.name.replace("\\", "/")).name


def _log_exception(data_dir: Path, context: str, exc: Exception) -> None:
    exc_info = (type(exc), exc, exc.__traceback__)
    try:
        logger = configure_app_logging(data_dir)
    except OSError:
        logging.getLogger(__name__).error(context, exc_info=exc_info)
    else:
        logger.error(context, exc_info=exc_info)


def _render_history(data_dir: Path, current_session_id: str | None):
    if not (data_dir / "events.sqlite3").is_file():
        st.info("Findings and proof snapshots will appear here as the session runs.")
        return
    try:
        repository = EventRepository(data_dir)
        sessions = repository.sessions()
        if not sessions:
            st.info("No saved sessions yet.")
            return

        session_by_id = {item["session_id"]: item for item in sessions}
        labels = {
            sid: f"{item['session_name']} · {item['created_at']} · {item['state']}"
            for sid, item in session_by_id.items()
        }
        options = [item["session_id"] for item in sessions]
        if (current_session_id in options
                and st.session_state.get("_review_auto_session") != current_session_id):
            st.session_state["review_session"] = current_session_id
            st.session_state["_review_auto_session"] = current_session_id
        default_index = options.index(current_session_id) if current_session_id in options else 0
        selected_id = st.selectbox(
            "Review session",
            options,
            index=default_index,
            format_func=lambda value: labels[value],
            key="review_session",
        )
        events = repository.events(selected_id, limit=100)
        if not events:
            st.info("No findings recorded for this session.")
        else:
            event_ids = [item["event_id"] for item in events]
            selected_event_id = st.selectbox(
                "Finding",
                event_ids,
                format_func=lambda event_id: next(
                    f"{row['created_at']} · {row.get('severity', 'LOW')} · "
                    f"{row.get('class_name', 'person')} · {row.get('event_type', '')}"
                    for row in events if row["event_id"] == event_id
                ),
                key="review_event",
            )
            event = next(row for row in events if row["event_id"] == selected_event_id)
            st.caption(
                f"Source {event.get('source_time', 0):.2f}s · "
                f"track {event.get('track_id', '—')} · zone {event.get('zone_id', '—')} · "
                f"confidence {event.get('confidence', 0):.2f}"
            )
            st.write(event.get("explanation", ""))
            if event.get("snapshot"):
                snapshot = repository.evidence_path(event["snapshot"])
                if snapshot.is_file():
                    st.image(str(snapshot), width="stretch")
                else:
                    st.error("The stored proof snapshot is missing")
            st.download_button(
                "Export finding",
                repository.export(event_ids=[selected_event_id]),
                file_name=f"{selected_event_id}.json",
                mime="application/json",
            )

        log_path = repository.evidence_path(f"sessions/{selected_id}/findings.json")
        if log_path.is_file():
            st.download_button(
                "Download session findings log",
                log_path.read_text(encoding="utf-8"),
                file_name=f"{Path(session_by_id[selected_id]['session_name']).stem}-findings.json",
                mime="application/json",
                key="download_session_findings",
            )
        st.download_button(
            "Export session events",
            repository.export(selected_id),
            file_name="bordershield-events.json",
            mime="application/json",
            key="export_session_events",
        )
    except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
        _log_exception(data_dir, "Could not read event history", exc)
        st.error(f"Could not read event history: {exc}")


def main():
    st.set_page_config(page_title="BorderShield", layout="wide")
    st.title("BorderShield")
    st.caption("Recorded-video perimeter monitoring · one video per evidence-backed session")

    data_dir = DATA_DIR
    controller = st.session_state.get("controller")
    current_status = controller.snapshot()[0] if controller is not None else None
    page_active = current_status is not None and current_status.state in ACTIVE

    with st.sidebar:
        st.subheader("Settings")
        with st.expander("Storage", expanded=False):
            data_dir = Path(st.text_input("Local data directory", value=str(DATA_DIR))).expanduser()
        model_path, _ = _select_file("model", data_dir)
        class_names = st.multiselect(
            "Object classes",
            DEFAULT_CLASS_NAMES,
            default=DEFAULT_CLASS_NAMES,
            key="object_classes",
        )
        device = st.selectbox("Inference device", ["auto", "cpu", "cuda"], index=0)
        confidence = st.slider("Detection confidence", 0.05, 0.95, 0.35)
        image_size = st.selectbox("Inference size", [320, 480, 640, 960], index=0)
        cpu_threads = int(st.number_input("CPU inference threads", 1, 32, 2))
        save_video = st.checkbox("Save annotated video", value=True)
        with st.expander("Entry rules"):
            margin = st.number_input(
                "Boundary margin (fraction of shorter image side)",
                min_value=0.0, max_value=0.1, value=0.005, format="%.3f",
            )
            expiry = st.number_input("Track state expiry (seconds)", min_value=0.1, value=1.0)
            recovery = st.number_input(
                "Continuity recovery window (seconds; 0 disables)",
                min_value=0.0, max_value=10.0, value=3.0,
            )
            medium_dwell = st.number_input("MEDIUM after in-zone seconds", min_value=0.1, value=5.0)
            high_dwell = st.number_input("HIGH after in-zone seconds", min_value=0.2, value=15.0)
            repeat_count = int(st.number_input("HIGH after repeated entries", min_value=2, value=3, step=1))
            repeat_window = st.number_input("Repeated-entry window (seconds)", min_value=1.0, value=60.0)
        st.caption(
            "Entry uses 3 of 5 bounding-box points inside. Animals stay LOW; "
            "people and vehicles may escalate."
        )

    st.subheader("1 · Select one video")
    video_path, video_name = _select_file("video", data_dir)
    if page_active:
        st.info("The active session keeps its selected video and settings. Changes here apply to the next session.")

    signature = video_path
    if "preview_for" not in st.session_state:
        st.session_state.preview_for = None
    if st.button("Load first frame and set zone", disabled=not video_path):
        try:
            st.session_state.preview_image = preview(video_path)
            st.session_state.preview_for = signature
            st.session_state.preview_generation = str(uuid4())
            st.session_state.pop("zone", None)
        except (OSError, RuntimeError, ValueError) as exc:
            _log_exception(data_dir, f"Could not load preview for {video_name}", exc)
            st.error(f"Could not open video: {exc}")

    if st.session_state.get("preview_for") == signature and video_path:
        component = declare_component(
            "bordershield_zone", path=str(Path(__file__).parent / "frontend")
        )
        response = component(
            image=st.session_state.preview_image,
            vertices=[],
            locked=False,
            key="zone_" + st.session_state.preview_generation,
            default=None,
        )
        if response is not None:
            st.session_state.pop("zone", None)
            if response.get("confirmed"):
                try:
                    zone = Zone(tuple(response["vertices"]))
                    data_dir.mkdir(parents=True, exist_ok=True)
                    zone.save(data_dir / "zone.json")
                    st.session_state.zone = zone
                except (ValueError, TypeError, KeyError, OSError) as exc:
                    st.error(f"Invalid zone: {exc}")
        if st.session_state.get("zone"):
            st.success("Restricted zone confirmed")
    elif not video_path:
        st.info("Choose or upload a video before setting the restricted zone.")

    zone_ready = (
        video_path is not None
        and st.session_state.get("preview_for") == signature
        and st.session_state.get("zone") is not None
    )
    if st.button(
        "Start session",
        type="primary",
        disabled=page_active or not zone_ready or not model_path,
    ):
        try:
            settings = Settings(
                video_path,
                model_path,
                str(data_dir),
                confidence=confidence,
                image_size=image_size,
                device=device,
                class_names=tuple(class_names),
                boundary_margin=margin,
                track_expiry=expiry,
                save_video=save_video,
                recovery_seconds=recovery,
                cpu_threads=cpu_threads,
                medium_dwell_seconds=medium_dwell,
                high_dwell_seconds=high_dwell,
                repeat_entry_count=repeat_count,
                repeat_window_seconds=repeat_window,
                session_name=video_name,
            )
            controller = SessionController(settings, st.session_state.zone, lease_seconds=60)
            st.session_state.controller = controller
            controller.start()
        except (ValueError, OSError, RuntimeError) as exc:
            _log_exception(data_dir, f"Could not start session for {video_name}", exc)
            st.error(f"Could not start session: {exc}")

    st.divider()
    left, right = st.columns([1.5, 1], gap="large")
    with left:
        st.subheader("2 · Monitor")

        @st.fragment(run_every=0.5)
        def monitor_panel():
            current = st.session_state.get("controller")
            if current is None:
                if st.session_state.get("preview_for") == signature:
                    st.image(st.session_state.preview_image, width="stretch")
                else:
                    st.info("Load a first frame to preview the selected video.")
                return

            current.touch()
            status, frame = current.snapshot()
            st.markdown(f"**{status.session_name}** · {status.state.capitalize()}")
            st.caption(f"{status.phase} · effective device: {status.selected_device}")
            controls = st.columns(3)
            if controls[0].button("Pause", disabled=status.state != "running"):
                current.pause()
            if controls[1].button("Resume", disabled=status.state not in {"paused", "pausing"}):
                current.resume()
            if controls[2].button("Stop", disabled=status.state not in ACTIVE):
                current.stop(timeout=0.1)
            metrics = st.columns(4)
            metrics[0].metric("Frames", status.frames)
            metrics[1].metric("Processing FPS", f"{status.processing_fps:.2f}")
            metrics[2].metric("Findings", status.events)
            metrics[3].metric("RAM / CPU cores", f"{status.ram_mb:.0f} MB / {status.cpu_percent / 100:.1f}")
            if status.frames:
                st.caption(
                    f"Latest frame: {status.frame_latency_ms:.0f} ms · "
                    f"startup: {status.startup_seconds:.1f}s"
                )
                if status.source_fps and status.processing_fps < status.source_fps * 0.9:
                    st.info(
                        f"Processing below source rate ({status.source_fps:.1f} FPS). "
                        "Recorded frames are preserved; playback can lag."
                    )
            if status.last_error:
                st.error(status.last_error)
            if status.latest_event:
                st.warning(
                    f"{status.latest_event.get('severity', 'LOW')} · "
                    f"{status.latest_event.get('class_name', 'person')} · "
                    f"{status.latest_event['explanation']}"
                )
                st.caption(
                    f"Track {status.latest_event['track_id']} · "
                    f"source time {status.latest_event['source_time']:.2f}s"
                )
            if frame is not None:
                st.image(frame, channels="BGR", width="stretch")
            st.caption(
                f"Session ID {status.session_id}. Closing this page stops unattended "
                "monitoring after 60 seconds."
            )

        monitor_panel()

    with right:
        st.subheader("3 · Findings and proof")

        @st.fragment(run_every=1)
        def findings_panel():
            active = st.session_state.get("controller")
            active_status = active.snapshot()[0] if active is not None else None
            active_id = (
                active_status.session_id
                if active_status is not None and active_status.state in ACTIVE
                else None
            )
            _render_history(data_dir, active_id)

        findings_panel()


if __name__ == "__main__":
    main()
