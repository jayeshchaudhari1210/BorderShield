"""Launch with: python -m streamlit run src/bordershield/app.py"""
import base64
import csv
import hashlib
import ipaddress
import io
import json
import logging
import re
import socket
import sqlite3
import tempfile
from email.message import Message
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4

import streamlit as st
from streamlit.components.v1 import declare_component

from bordershield.app_settings import default_settings, load_settings, save_settings
from bordershield.camera_preview import LiveCameraPreview
from bordershield.controller import ACTIVE, SessionController
from bordershield.geometry import MAX_ZONES, Zone
from bordershield.records import DEFAULT_CLASS_NAMES, Settings
from bordershield.storage import EventRepository, configure_app_logging
from bordershield.vision import VideoInput

VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}
MODEL_EXTENSIONS = {".pt"}
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
MAX_URL_VIDEO_BYTES = 200 * 1024 * 1024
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


def _validate_video_url(url: str) -> str:
    parsed = urlsplit(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Enter a direct http:// or https:// video URL.")
    if parsed.username or parsed.password:
        raise ValueError("Video URLs with embedded usernames or passwords are not supported.")
    hostname = parsed.hostname.rstrip(".").lower()
    if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith(".local"):
        raise ValueError("Local and private-network URLs are not supported.")
    try:
        addresses = {ipaddress.ip_address(hostname)}
    except ValueError:
        try:
            addresses = {
                ipaddress.ip_address(item[4][0].split("%", 1)[0])
                for item in socket.getaddrinfo(
                    hostname, parsed.port or (443 if parsed.scheme == "https" else 80),
                    type=socket.SOCK_STREAM,
                )
            }
        except OSError as exc:
            raise ValueError(f"Could not resolve video host: {exc}") from exc
    if not addresses or any(not address.is_global for address in addresses):
        raise ValueError("Video URL must resolve to a public internet address.")
    return parsed.geturl()


class _PublicVideoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _validate_video_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download_video_url(url: str, data_dir: Path = DATA_DIR) -> Path:
    safe_url = _validate_video_url(url)
    request = Request(safe_url, headers={"User-Agent": "BorderShield/1.0", "Accept": "video/*,application/octet-stream"})
    opener = build_opener(_PublicVideoRedirect())
    directory = data_dir / "uploads" / "videos"
    directory.mkdir(parents=True, exist_ok=True)
    temporary_name = None
    destination = None
    try:
        with opener.open(request, timeout=20) as response:
            content_type = response.headers.get_content_type().lower()
            if content_type == "text/html" or content_type.startswith("text/"):
                raise ValueError("That URL returned a web page, not a directly downloadable video file.")
            declared_size = response.headers.get("Content-Length")
            if declared_size and int(declared_size) > MAX_URL_VIDEO_BYTES:
                raise ValueError("Video URL exceeds the 200 MB download limit.")

            disposition = Message()
            disposition["content-disposition"] = response.headers.get("Content-Disposition", "")
            filename = disposition.get_filename()
            if not filename:
                filename = unquote(Path(urlsplit(response.geturl()).path).name)
            suffix = Path(filename).suffix.lower()
            if suffix not in VIDEO_EXTENSIONS:
                if not content_type.startswith("video/"):
                    raise ValueError("URL is not a direct video download. Use a direct video file link.")
                suffix = {"video/quicktime": ".mov", "video/x-msvideo": ".avi",
                          "video/webm": ".webm", "video/x-matroska": ".mkv"}.get(content_type, ".mp4")
            safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(filename).name).strip(".-") or f"video{suffix}"
            safe_name = f"{Path(safe_name).stem}{suffix}"
            digest = hashlib.sha256(safe_url.encode("utf-8")).hexdigest()[:16]
            destination = directory / f"{digest}-{safe_name}"
            if not destination.is_file():
                total = 0
                with tempfile.NamedTemporaryFile(dir=directory, prefix=".url-video-", delete=False) as temporary:
                    temporary_name = temporary.name
                    while chunk := response.read(1024 * 1024):
                        total += len(chunk)
                        if total > MAX_URL_VIDEO_BYTES:
                            raise ValueError("Video URL exceeds the 200 MB download limit.")
                        temporary.write(chunk)
                if total == 0:
                    raise ValueError("The URL returned an empty file.")
                Path(temporary_name).replace(destination)
                temporary_name = None
                try:
                    preview(destination)
                except (OSError, RuntimeError, ValueError) as exc:
                    destination.unlink(missing_ok=True)
                    raise ValueError(f"The downloaded file is not a readable video: {exc}") from exc
        return destination
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def _select_file(kind: str, data_dir: Path, preferred_path: str = "",
                 disabled: bool = False) -> tuple[str | None, str | None]:
    files = _library_files(kind, data_dir)
    mode_key = f"{kind}_selection_mode"
    modes = ["Local library", "Browse local file", "Enter local path", "Video URL"] if kind == "video" else [
        "Local library", "Upload",
    ]
    default_mode = "Local library" if files else ("Browse local file" if kind == "video" else "Upload")
    mode = st.radio(
        "Video source" if kind == "video" else "Model source",
        modes,
        index=modes.index(default_mode),
        horizontal=True,
        key=mode_key,
        disabled=disabled,
    )
    if mode == "Local library":
        if not files:
            st.info(f"No local {kind} files found. Upload one to continue.")
            return None, None
        options = list(files)
        preferred_model = 0
        if kind == "model":
            preferred_model = next(
                (index for index, label in enumerate(options)
                 if preferred_path and str(files[label].resolve()) == str(Path(preferred_path).expanduser().resolve())),
                next((index for index, label in enumerate(options)
                      if Path(label).name == "yolo26n.pt"), 0),
            )
        label = st.selectbox(
            "Choose a video" if kind == "video" else "Choose model weights",
            options,
            index=preferred_model,
            key=f"{kind}_library_selection",
            disabled=disabled,
        )
        selected = files[label]
        return str(selected), selected.name

    if kind == "video" and mode == "Enter local path":
        local_path = st.text_input(
            "Local video path (referenced in place)", key="video_local_path", disabled=disabled,
            placeholder="/path/to/video.mp4",
            help="The app reads this file directly and does not copy it. In Docker, enter a path mounted into the container.",
        ).strip()
        if not local_path:
            return None, None
        path = Path(local_path).expanduser()
        if path.suffix.lower() not in VIDEO_EXTENSIONS:
            st.error("Choose a video file with a supported extension.")
            return None, None
        if not path.is_file():
            st.error("That local video path does not exist or cannot be read.")
            return None, None
        return str(path.resolve()), path.name

    if kind == "video" and mode == "Video URL":
        url = st.text_input(
            "Direct video URL", key="video_url", disabled=disabled,
            placeholder="https://example.com/security-clip.mp4",
            help="Direct HTTP or HTTPS video file links only; web pages and streaming pages are not downloadable video files.",
        ).strip()
        cached = st.session_state.get("video_url_cache")
        if st.button("Download and verify video", key="download_video_url", disabled=disabled or not url):
            try:
                with st.spinner("Downloading and checking the video…"):
                    local_video = _download_video_url(url, data_dir)
                st.session_state.video_url_cache = (url, str(local_video))
                st.session_state.video_url_error = None
                st.success("Video downloaded and checked. BorderShield will use its local copy.")
            except (OSError, RuntimeError, ValueError) as exc:
                st.session_state.video_url_cache = None
                st.session_state.video_url_error = (url, str(exc))
                _log_exception(data_dir, "Could not download video URL", exc)
        cached = st.session_state.get("video_url_cache")
        if cached and cached[0] == url and Path(cached[1]).is_file():
            local_video = Path(cached[1])
            st.caption(f"Ready from local copy · {local_video.name}")
            return str(local_video), local_video.name
        error = st.session_state.get("video_url_error")
        if error and error[0] == url:
            st.error(f"Could not use this video URL · {error[1]}")
        elif url:
            st.caption("Download and verify the video before starting monitoring.")
        return None, None

    extensions = sorted(VIDEO_EXTENSIONS if kind == "video" else MODEL_EXTENSIONS)
    uploaded = st.file_uploader(
        "Browse for a video file" if kind == "video" else "Upload one local .pt model",
        type=[extension[1:] for extension in extensions],
        accept_multiple_files=False,
        key=f"{kind}_upload",
        disabled=disabled,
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


def _encode_image(image) -> str:
    import cv2

    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError("Could not encode preview frame")
    return "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")


def _event_zone_ids(event: dict) -> list[str]:
    ids = event.get("zone_ids") or [event.get("zone_id")]
    return [zone_id for zone_id in ids if isinstance(zone_id, str) and zone_id]


def _event_zone_names(event: dict, session_zones: dict[str, str]) -> list[str]:
    ids = _event_zone_ids(event)
    stored_names = event.get("zone_names")
    if isinstance(stored_names, list) and len(stored_names) == len(ids):
        return [str(name) for name in stored_names]
    return [session_zones.get(zone_id, zone_id) for zone_id in ids]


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
        options = [item["session_id"] for item in sessions]
        if (current_session_id in options
                and st.session_state.get("_review_auto_session") != current_session_id):
            st.session_state["review_session"] = current_session_id
            st.session_state["_review_auto_session"] = current_session_id
        default_index = options.index(current_session_id) if current_session_id in options else 0
        saved_index = st.session_state.get("findings_session_index", default_index)
        if not isinstance(saved_index, int) or not 0 <= saved_index < len(options):
            saved_index = default_index
        selected_id = st.selectbox(
            "Review session",
            options,
            index=saved_index,
            format_func=lambda value: (
                f"{session_by_id[value]['session_name']} · "
                f"{session_by_id[value]['created_at']} · {session_by_id[value]['state']}"
            ),
            key="review_session",
        )
        st.session_state["findings_session_index"] = options.index(selected_id)
        selected_session = session_by_id[selected_id]
        session_zones = {
            item.get("zone_id"): item.get("name", item.get("zone_id"))
            for item in selected_session["details"].get("zones", [])
            if isinstance(item, dict) and item.get("zone_id")
        }
        if not session_zones and selected_session["details"].get("zone"):
            old_zone = selected_session["details"]["zone"]
            session_zones[old_zone.get("zone_id", "restricted")] = old_zone.get("name", "Restricted zone")
        events = repository.events(selected_id, limit=None)
        summary = st.columns(4)
        summary[0].metric("Findings", len(events))
        summary[1].metric("High", sum(row.get("severity") == "HIGH" for row in events))
        summary[2].metric("Medium", sum(row.get("severity") == "MEDIUM" for row in events))
        summary[3].metric("Low", sum(row.get("severity", "LOW") == "LOW" for row in events))
        if not events:
            st.info("No findings recorded for this session.")
        else:
            filters = st.columns(4)
            severities = sorted({row.get("severity", "LOW") for row in events})
            classes = sorted({row.get("class_name", "person") for row in events})
            zone_names = sorted({name for row in events
                                 for name in _event_zone_names(row, session_zones)})
            event_types = sorted({row.get("event_type", "zone_entry") for row in events})
            selected_severities = filters[0].multiselect("Severity", severities, default=severities)
            selected_classes = filters[1].multiselect("Class", classes, default=classes)
            selected_zones = filters[2].multiselect("Zone", zone_names, default=zone_names)
            selected_types = filters[3].multiselect("Finding type", event_types, default=event_types)
            source_times = [float(row.get("source_time", 0)) for row in events]
            time_range = None
            if min(source_times) < max(source_times):
                time_range = st.slider(
                    "Source time range (seconds)", min_value=min(source_times),
                    max_value=max(source_times), value=(min(source_times), max(source_times)),
                )
            query = st.text_input("Search findings", placeholder="Search event details, object, or track ID")
            filtered = []
            for row in events:
                row_zones = _event_zone_names(row, session_zones)
                text = " ".join(str(value) for value in (
                    row.get("explanation", ""), row.get("class_name", ""), row.get("event_type", ""),
                    row.get("track_id", ""), *row_zones,
                )).casefold()
                source_time = float(row.get("source_time", 0))
                if (row.get("severity", "LOW") not in selected_severities
                        or row.get("class_name", "person") not in selected_classes
                        or row.get("event_type", "zone_entry") not in selected_types
                        or not set(row_zones).intersection(selected_zones)
                        or (time_range and not time_range[0] <= source_time <= time_range[1])
                        or (query and query.casefold() not in text)):
                    continue
                filtered.append(row)
            st.caption(f"Showing {len(filtered)} of {len(events)} findings")
            table = [{
                "Time": row.get("created_at", ""),
                "Severity": row.get("severity", "LOW"),
                "Object": row.get("class_name", "person"),
                "Finding": row.get("event_type", "zone_entry").replace("_", " ").title(),
                "Zone(s)": ", ".join(_event_zone_names(row, session_zones)),
                "Track": row.get("track_id", ""),
                "Confidence": round(float(row.get("confidence", 0)), 2),
                "Video time (s)": round(float(row.get("source_time", 0)), 2),
            } for row in filtered]
            st.dataframe(table, hide_index=True)
            if not filtered:
                st.info("No findings match these filters.")
                return

            event_ids = [item["event_id"] for item in filtered]
            selected_event_id = st.selectbox(
                "Finding",
                event_ids,
                format_func=lambda event_id: next(
                    f"{row.get('severity', 'LOW')} · {row.get('class_name', 'person')} · "
                    f"{', '.join(_event_zone_names(row, session_zones))} · {row.get('created_at', '')}"
                    for row in filtered if row["event_id"] == event_id
                ),
                key="review_event",
            )
            event = next(row for row in filtered if row["event_id"] == selected_event_id)
            st.markdown("#### Finding details")
            st.caption(
                f"Source {event.get('source_time', 0):.2f}s · "
                f"track {event.get('track_id', '—')} · "
                f"zone {', '.join(_event_zone_names(event, session_zones))} · "
                f"confidence {event.get('confidence', 0):.2f}"
            )
            st.write(event.get("explanation", ""))
            if event.get("snapshot"):
                snapshot = repository.evidence_path(event["snapshot"])
                if snapshot.is_file():
                    st.image(str(snapshot), width="stretch")
                else:
                    st.error("The stored proof snapshot is missing")
            downloads = st.columns(2)
            downloads[0].download_button(
                "Export filtered JSON",
                json.dumps({"schema_version": 1, "events": filtered}, indent=2),
                file_name="bordershield-findings.json",
                mime="application/json",
            )
            csv_buffer = io.StringIO(newline="")
            csv_writer = csv.DictWriter(csv_buffer, fieldnames=list(table[0]))
            csv_writer.writeheader()
            csv_writer.writerows(table)
            downloads[1].download_button(
                "Export filtered CSV", csv_buffer.getvalue(),
                file_name="bordershield-findings.csv", mime="text/csv",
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


def _sync_zone_source(source_signature: str | None):
    if st.session_state.get("zone_source_signature") == source_signature:
        return
    preview_worker = st.session_state.pop("camera_preview", None)
    if preview_worker is not None:
        preview_worker.close()
    st.session_state.zone_source_signature = source_signature
    st.session_state.zone_drafts = []
    st.session_state.active_zone_id = None
    st.session_state.zone_editing = False
    st.session_state.frozen_live_image = None
    st.session_state.video_preview_signature = None
    st.session_state.video_preview_image = None
    st.session_state.preview_generation = str(uuid4())


def _new_zone_record(index: int) -> dict:
    return {"zone_id": str(uuid4()), "name": f"Zone {index}", "vertices": [], "confirmed": False}


def _confirm_zone_draft(drafts: list[dict], active: dict) -> None:
    if active["confirmed"]:
        return
    active["name"] = active["name"].strip()
    if not active["name"]:
        raise ValueError("Give this zone a name before adding it.")
    if any(item["zone_id"] != active["zone_id"]
           and item["name"].casefold() == active["name"].casefold() for item in drafts):
        raise ValueError("Zone names must be unique.")
    zone = Zone(tuple(tuple(point) for point in active["vertices"]),
                active["zone_id"], active["name"])
    active["vertices"] = [list(point) for point in zone.vertices]
    active["confirmed"] = True


def _render_zone_editor(image_data: str, drafts: list[dict], active: dict, generation: str) -> str | None:
    component = declare_component(
        "bordershield_zone", path=str(Path(__file__).parent / "frontend")
    )
    response = component(
        image=image_data,
        zone_id=active["zone_id"],
        zone_name=active["name"],
        vertices=active["vertices"],
        other_zones=[
            {"zone_id": item["zone_id"], "name": item["name"], "vertices": item["vertices"]}
            for item in drafts if item["zone_id"] != active["zone_id"] and item["confirmed"]
        ],
        confirmed=active["confirmed"],
        locked=active["confirmed"],
        key=f"zone-editor-{generation}-{active['zone_id']}",
        default=None,
    )
    if not isinstance(response, dict):
        return None
    vertices = response.get("vertices")
    if not isinstance(vertices, list):
        return "Zone editor returned invalid points. Clear the polygon and try again."
    if active["confirmed"]:
        return None
    active["vertices"] = vertices
    active["confirmed"] = False
    return None


def main():
    st.set_page_config(page_title="BorderShield", layout="wide", initial_sidebar_state="collapsed")
    st.markdown("""<style>
      .block-container{padding-top:1.25rem;padding-bottom:2rem;max-width:1500px}
      [data-testid="stMetric"]{background:#101b29;border:1px solid #26384d;padding:14px 16px;border-radius:12px}
      [data-testid="stMetricLabel"]{color:#9fb0c4}
      div[data-testid="stAlert"]{border-radius:10px}
      button[kind="primary"]{background:#176b64;border-color:#176b64}
      div[data-baseweb="tab-list"]{gap:12px}
      div[data-baseweb="tab"]{height:48px;padding:0 20px}
    </style>""", unsafe_allow_html=True)
    st.title("BorderShield")
    st.caption("Local perimeter monitoring · live camera or recorded video · evidence-backed findings")

    if "dashboard_settings" not in st.session_state:
        saved, load_error = load_settings(DATA_DIR)
        st.session_state.dashboard_settings = saved
        st.session_state.settings_load_error = load_error
    preferences = st.session_state.dashboard_settings
    data_dir = Path(preferences.get("data_dir", str(DATA_DIR))).expanduser()
    controller = st.session_state.get("controller")
    current_status = controller.snapshot()[0] if controller is not None else None
    page_active = current_status is not None and current_status.state in ACTIVE

    if st.session_state.get("settings_load_error"):
        st.warning(st.session_state.settings_load_error)
    monitor_tab, findings_tab, configuration_tab = st.tabs(["Monitor", "Findings", "Configuration"])

    with monitor_tab:
        st.header("Monitor")
        source_columns = st.columns([1, 2, 2])
        source_mode = source_columns[0].radio(
            "Input", ["Recorded video", "Live camera"], horizontal=False,
            key="source_mode", disabled=page_active,
        )
        camera_index = None
        video_path = video_name = None
        if source_mode == "Live camera":
            camera_index = int(source_columns[1].number_input(
                "Camera index", min_value=0, value=0, step=1, disabled=page_active,
            ))
            source_signature = f"camera:{camera_index}"
        else:
            video_path, video_name = _select_file("video", data_dir, disabled=page_active)
            source_columns[1].markdown("**Selected video**")
            source_columns[1].write(video_name or "Choose a video to preview")
            source_signature = f"video:{Path(video_path).expanduser().resolve()}" if video_path else None
        model_path, model_name = _select_file(
            "model", data_dir, preferences.get("model_weights", ""), disabled=page_active
        )
        source_columns[2].markdown("**Selected model**")
        source_columns[2].write(model_name or "Choose local weights")
        if not model_path:
            source_columns[2].caption("Select a local .pt model before starting.")

        _sync_zone_source(source_signature)
        if source_signature and not st.session_state.zone_drafts:
            st.session_state.zone_drafts = [_new_zone_record(1)]
            st.session_state.active_zone_id = st.session_state.zone_drafts[0]["zone_id"]

        if source_mode == "Live camera" and not page_active:
            preview_worker = st.session_state.get("camera_preview")
            if preview_worker is None or preview_worker.camera_index != camera_index:
                if preview_worker is not None:
                    preview_worker.close()
                preview_worker = LiveCameraPreview(camera_index)
                st.session_state.camera_preview = preview_worker
        else:
            preview_worker = st.session_state.get("camera_preview")
            if preview_worker is not None and page_active:
                preview_worker.close()
                st.session_state.pop("camera_preview", None)

        video_image = None
        video_preview_error = None
        if source_mode == "Recorded video" and video_path and not page_active:
            if st.session_state.get("video_preview_signature") != source_signature:
                try:
                    st.session_state.video_preview_image = preview(video_path)
                    st.session_state.video_preview_signature = source_signature
                    st.session_state.preview_generation = str(uuid4())
                except (OSError, RuntimeError, ValueError) as exc:
                    video_preview_error = f"Could not preview {video_name}: {exc}"
                    _log_exception(data_dir, "Could not load recorded-video preview", exc)
            video_image = st.session_state.get("video_preview_image")

        selected_source = camera_index if source_mode == "Live camera" else video_path
        selected_name = f"Camera {camera_index}" if source_mode == "Live camera" else (video_name or "Recorded video")

        with st.container(border=True):
            @st.fragment(run_every=0.25)
            def monitor_workspace():
                current = st.session_state.get("controller")
                status = current.snapshot()[0] if current is not None else None
                active_run = status is not None and status.state in ACTIVE
                if active_run:
                    current.touch()
                    status, frame = current.snapshot()
                    status_columns = st.columns([1, 1, 1, 1.4])
                    status_columns[0].metric("State", status.state.title())
                    status_columns[1].metric("Processing FPS", f"{status.processing_fps:.1f}")
                    status_columns[2].metric("Findings", status.events)
                    status_columns[3].metric("Effective device", status.selected_device)
                    controls = st.columns(3)
                    if controls[0].button("Pause", disabled=status.state != "running", key="monitor_pause"):
                        current.pause()
                    if controls[1].button(
                        "Resume", disabled=status.state not in {"paused", "pausing"}, key="monitor_resume",
                    ):
                        current.resume()
                    if controls[2].button("Stop", disabled=status.state not in ACTIVE, key="monitor_stop"):
                        current.stop(timeout=0.1)
                    if status.last_error:
                        st.error(f"Monitoring error · {status.last_error}")
                    if status.latest_event:
                        event = status.latest_event
                        zone_labels = ", ".join(event.get("zone_names", [])) or event.get("zone_id", "zone")
                        message = (
                            f"{event.get('severity', 'LOW')} · {event.get('class_name', 'person')} · "
                            f"{zone_labels} · {event.get('explanation', '')}"
                        )
                        if event.get("severity") == "HIGH":
                            st.error(message)
                        elif event.get("severity") == "MEDIUM":
                            st.warning(message)
                        else:
                            st.info(message)
                    if frame is not None:
                        st.image(frame, channels="BGR", width="stretch")
                    else:
                        st.info(f"{status.phase} · waiting for the first annotated frame")
                    st.caption(
                        f"{status.frames} frames · {status.frame_latency_ms:.0f} ms latest frame · "
                        f"{status.ram_mb:.0f} MB RAM · startup {status.startup_seconds:.1f}s"
                    )
                    return

                if status is not None and st.session_state.get("terminal_refresh_for") != status.session_id:
                    st.session_state.terminal_refresh_for = status.session_id
                    st.session_state.zone_drafts = []
                    st.session_state.active_zone_id = None
                    st.session_state.zone_editing = False
                    st.session_state.frozen_live_image = None
                    st.rerun()

                if (status is not None and current is not None
                        and status.session_id != st.session_state.get("terminal_summary_dismissed")
                        and current.settings.source == selected_source):
                    frame = current.snapshot()[1]
                    title = ("Recording finished" if status.state == "completed" and isinstance(selected_source, str)
                             else "Monitoring ended")
                    st.success(f"{title} · {status.frames} frames processed · {status.events} findings")
                    summary_columns = st.columns(3)
                    summary_columns[0].metric("Frames processed", status.frames)
                    summary_columns[1].metric("Findings", status.events)
                    summary_columns[2].metric("Effective device", status.selected_device)
                    if status.last_error:
                        st.error(f"Monitoring error · {status.last_error}")
                    elif not status.events:
                        st.info("No zone entry was recorded in this run. Check that the selected zone crosses the object's path.")
                    if status.latest_event:
                        event = status.latest_event
                        zone_labels = ", ".join(event.get("zone_names", [])) or event.get("zone_id", "zone")
                        message = (
                            f"Latest finding · {event.get('severity', 'LOW')} · "
                            f"{event.get('class_name', 'person')} · {zone_labels} · {event.get('explanation', '')}"
                        )
                        if event.get("severity") == "HIGH":
                            st.error(message)
                        elif event.get("severity") == "MEDIUM":
                            st.warning(message)
                        else:
                            st.info(message)
                    if frame is not None:
                        st.image(frame, channels="BGR", width="stretch")
                    st.caption("The complete recording has finished. Open Findings for the event table and saved snapshots.")
                    if st.button("Prepare another run", key=f"prepare-next-{status.session_id}"):
                        st.session_state.terminal_summary_dismissed = status.session_id
                        st.rerun()
                    return

                editing = bool(st.session_state.get("zone_editing"))
                preview_frame_data = None
                live_state = None
                live_frame = None
                live_error = None
                worker = st.session_state.get("camera_preview")
                if source_mode == "Live camera" and worker is not None:
                    live_state, live_frame, live_error = worker.snapshot()
                    if editing:
                        preview_frame_data = st.session_state.get("frozen_live_image")
                    elif live_frame is not None:
                        st.image(live_frame, channels="BGR", width="stretch")
                        st.caption("Live camera preview · model starts after you press Start monitoring")
                    elif live_state == "connecting":
                        st.info("Connecting to camera preview…")
                    if live_error:
                        st.error(f"Camera preview error · {live_error}")
                    preview_controls = st.columns(2)
                    if not editing and preview_controls[0].button(
                        "Pause preview to draw zones", key="pause_preview_for_zones",
                        disabled=live_state not in {"running", "paused"},
                    ):
                        if worker.pause():
                            _, frozen_frame, _ = worker.snapshot()
                            try:
                                st.session_state.frozen_live_image = _encode_image(frozen_frame)
                                st.session_state.zone_editing = True
                            except OSError as exc:
                                st.error(f"Could not prepare zone editor: {exc}")
                    elif editing and preview_controls[0].button(
                        "Resume live preview", key="resume_preview_after_zones",
                    ):
                        worker.resume()
                        st.session_state.zone_editing = False
                    if editing:
                        st.caption("Draw over the frozen frame; resume preview to check the camera scene.")
                elif source_mode == "Recorded video" and video_image:
                    preview_frame_data = video_image
                elif source_mode == "Recorded video" and video_preview_error:
                    st.error(video_preview_error)
                elif not status:
                    st.info("Choose a source to see its preview here.")

                zone_image = preview_frame_data if source_mode == "Recorded video" or editing else None
                drafts = st.session_state.get("zone_drafts", [])
                zone_ids = [item["zone_id"] for item in drafts]
                active_id = st.session_state.get("active_zone_id")
                if active_id not in zone_ids and drafts:
                    active_id = zone_ids[0]
                    st.session_state.active_zone_id = active_id
                active = next((item for item in drafts if item["zone_id"] == active_id), None)
                editor_error = None
                if active is not None:
                    zone_controls = st.columns([1.5, 1.5])
                    picker_key = "active-zone-picker-" + "-".join(zone_ids)
                    selected_zone_id = zone_controls[0].selectbox(
                        "Restricted zone", zone_ids, index=zone_ids.index(active_id),
                        format_func=lambda value: next(
                            f"{item['name']} · {'saved' if item['confirmed'] else 'draft'}"
                            for item in drafts if item["zone_id"] == value
                        ),
                        key=picker_key,
                    )
                    if selected_zone_id != active_id:
                        st.session_state.active_zone_id = selected_zone_id
                        active = next(item for item in drafts if item["zone_id"] == selected_zone_id)
                    active["name"] = zone_controls[1].text_input(
                        "Zone name", value=active["name"], key=f"zone-name-{active['zone_id']}", max_chars=64,
                    ).strip()
                    if zone_image:
                        editor_error = _render_zone_editor(
                            zone_image, drafts, active,
                            st.session_state.get("preview_generation", "preview"),
                        )
                    elif source_mode == "Live camera":
                        st.caption("Pause the live preview to draw or edit a zone.")
                    if editor_error:
                        st.error(f"Zone draft could not be read · {editor_error}")
                    elif active["confirmed"]:
                        st.success(f"{active['name']} saved · add another zone or start monitoring")
                    elif zone_image and len(active["vertices"]) < 3:
                        st.caption("Select at least three points on the image, then use Add zone below.")
                elif source_signature:
                    st.info("Add a restricted zone to start drawing.")

                source_ready = (
                    live_state in {"running", "paused"} and live_frame is not None and live_error is None
                    if source_mode == "Live camera"
                    else bool(video_path and video_image and not video_preview_error)
                )
                ready_zones = []
                validation_error = None
                try:
                    saved_drafts = [item for item in drafts if item.get("confirmed")]
                    pending_with_points = [item for item in drafts
                                           if not item.get("confirmed") and item.get("vertices")]
                    if pending_with_points:
                        raise ValueError("Add or discard the in-progress polygon before starting.")
                    if not saved_drafts:
                        raise ValueError("Draw at least three points and add one restricted zone.")
                    ready_zones = [Zone(tuple(tuple(point) for point in item["vertices"]),
                                        item["zone_id"], item["name"]) for item in saved_drafts]
                    if (len({item.name.casefold() for item in ready_zones}) != len(ready_zones)
                            or len({item.zone_id for item in ready_zones}) != len(ready_zones)):
                        raise ValueError("Restricted zone IDs and names must be unique.")
                except (TypeError, ValueError) as exc:
                    validation_error = str(exc)

                name_error = None
                if active is not None and not active["confirmed"]:
                    if not active["name"]:
                        name_error = "Give this zone a name."
                    elif any(item["zone_id"] != active["zone_id"]
                             and item["name"].casefold() == active["name"].casefold() for item in drafts):
                        name_error = "Zone names must be unique."

                actions = st.columns([1, 1, 1.25, 2.5])
                if active is not None and active["confirmed"]:
                    if actions[0].button(
                        "Add another zone", disabled=len(drafts) >= MAX_ZONES,
                        key=f"add_another_zone-{active['zone_id']}",
                    ):
                        new_zone = _new_zone_record(len(drafts) + 1)
                        drafts.append(new_zone)
                        st.session_state.active_zone_id = new_zone["zone_id"]
                        st.rerun()
                elif active is not None:
                    if actions[0].button(
                        "Add zone", disabled=len(active["vertices"]) < 3 or bool(name_error),
                        key=f"add_zone-{active['zone_id']}",
                    ):
                        try:
                            _confirm_zone_draft(drafts, active)
                            st.rerun()
                        except (TypeError, ValueError) as exc:
                            st.error(f"Zone not added · {exc}")

                if active is not None:
                    remove_label = "Delete zone" if active["confirmed"] else "Discard draft"
                    if actions[1].button(
                        remove_label, disabled=len(drafts) <= 1,
                        key=f"remove_zone-{active['zone_id']}",
                    ):
                        drafts.remove(active)
                        st.session_state.active_zone_id = drafts[0]["zone_id"]
                        st.rerun()

                start_clicked = actions[2].button(
                    "Start monitoring", type="primary", key="start_monitoring",
                    disabled=not source_ready or not model_path or bool(validation_error),
                )
                readiness = [
                    "Source ready" if source_ready else "Choose a working source and wait for its preview",
                    "Model selected" if model_path else "Select local model weights",
                    f"{len(ready_zones)} zone(s) saved" if ready_zones else "Save at least one zone",
                ]
                if validation_error:
                    readiness.append(validation_error)
                if name_error:
                    readiness.append(name_error)
                actions[3].caption(" · ".join(readiness))

                if start_clicked and source_ready and model_path and not validation_error:
                    try:
                        settings = Settings(
                            selected_source, model_path, str(data_dir),
                            confidence=preferences["confidence"], image_size=preferences["image_size"],
                            device=preferences["device"], class_names=tuple(preferences["class_names"]),
                            boundary_margin=preferences["boundary_margin"],
                            track_expiry=preferences["track_expiry"],
                            save_video=preferences["save_video"],
                            recovery_seconds=preferences["recovery_seconds"],
                            cpu_threads=preferences["cpu_threads"],
                            medium_dwell_seconds=preferences["medium_dwell_seconds"],
                            high_dwell_seconds=preferences["high_dwell_seconds"],
                            repeat_entry_count=preferences["repeat_entry_count"],
                            repeat_window_seconds=preferences["repeat_window_seconds"],
                            session_name=selected_name,
                        )
                        preview_worker = st.session_state.pop("camera_preview", None)
                        if preview_worker is not None and not preview_worker.close():
                            raise RuntimeError("Camera preview did not release the device; wait and try again.")
                        active_controller = SessionController(settings, tuple(ready_zones), lease_seconds=60)
                        st.session_state.controller = active_controller
                        st.session_state.dashboard_settings["model_weights"] = model_path
                        save_settings(DATA_DIR, st.session_state.dashboard_settings)
                        st.session_state.pop("terminal_refresh_for", None)
                        st.session_state.pop("terminal_summary_dismissed", None)
                        active_controller.start()
                        st.rerun()
                    except (ValueError, OSError, RuntimeError) as exc:
                        _log_exception(data_dir, f"Could not start session for {selected_name}", exc)
                        st.error(f"Could not start monitoring · {exc}")

            monitor_workspace()

    current_session_id = controller.status.session_id if controller is not None else None
    with findings_tab:
        st.header("Findings")
        _render_history(data_dir, current_session_id)

    with configuration_tab:
        st.header("Configuration")
        st.caption("Saved locally and applied the next time monitoring starts.")
        if page_active:
            st.info("Stop the current run before changing configuration.")
        with st.form("dashboard-configuration"):
            left, right = st.columns(2)
            with left:
                configured_data_dir = st.text_input("Evidence and history folder", preferences["data_dir"])
                class_names = st.multiselect(
                    "Object classes", DEFAULT_CLASS_NAMES,
                    default=preferences["class_names"], key="config_classes",
                )
                device = st.selectbox(
                    "Inference device", ["auto", "cpu", "cuda"],
                    index=("auto", "cpu", "cuda").index(
                        preferences["device"] if preferences["device"] in {"auto", "cpu", "cuda"}
                        else "cuda" if preferences["device"].startswith("cuda:") else "auto"
                    ),
                    key="config_device",
                )
                confidence = st.slider(
                    "Detection confidence", 0.05, 0.95,
                    float(preferences["confidence"]), key="config_confidence",
                )
                image_size = st.selectbox(
                    "Inference size", [320, 480, 640, 960],
                    index=[320, 480, 640, 960].index(preferences["image_size"]),
                    key="config_image_size",
                )
                cpu_threads = int(st.number_input(
                    "CPU inference threads", min_value=1, max_value=32,
                    value=int(preferences["cpu_threads"]), key="config_cpu_threads",
                ))
                save_video = st.checkbox(
                    "Save annotated video", value=preferences["save_video"], key="config_save_video",
                )
            with right:
                st.markdown("#### Entry and behavior rules")
                boundary_margin = st.number_input(
                    "Boundary uncertainty margin", 0.0, 0.1,
                    float(preferences["boundary_margin"]), format="%.3f", key="config_boundary_margin",
                )
                track_expiry = st.number_input(
                    "Track memory expiry (seconds)", min_value=0.1,
                    value=float(preferences["track_expiry"]), key="config_track_expiry",
                )
                recovery_seconds = st.number_input(
                    "Brief-gap recovery window (seconds; 0 disables)", min_value=0.0, max_value=10.0,
                    value=float(preferences["recovery_seconds"]), key="config_recovery_seconds",
                )
                medium_dwell = st.number_input(
                    "MEDIUM after in-zone seconds", min_value=0.1,
                    value=float(preferences["medium_dwell_seconds"]), key="config_medium_dwell",
                )
                high_dwell = st.number_input(
                    "HIGH after in-zone seconds", min_value=0.2,
                    value=float(preferences["high_dwell_seconds"]), key="config_high_dwell",
                )
                repeat_count = int(st.number_input(
                    "HIGH after repeated entries", min_value=2, step=1,
                    value=int(preferences["repeat_entry_count"]), key="config_repeat_count",
                ))
                repeat_window = st.number_input(
                    "Repeated-entry window (seconds)", min_value=1.0,
                    value=float(preferences["repeat_window_seconds"]), key="config_repeat_window",
                )
            save_clicked = st.form_submit_button("Save configuration", disabled=page_active)
        if save_clicked:
            values = {
                "schema_version": 1,
                "data_dir": configured_data_dir,
                "model_weights": model_path or preferences.get("model_weights", ""),
                "class_names": class_names,
                "device": device,
                "confidence": confidence,
                "image_size": image_size,
                "cpu_threads": cpu_threads,
                "save_video": save_video,
                "boundary_margin": boundary_margin,
                "track_expiry": track_expiry,
                "recovery_seconds": recovery_seconds,
                "medium_dwell_seconds": medium_dwell,
                "high_dwell_seconds": high_dwell,
                "repeat_entry_count": repeat_count,
                "repeat_window_seconds": repeat_window,
            }
            try:
                path = save_settings(DATA_DIR, values)
                st.session_state.dashboard_settings = values
                st.session_state["settings_load_error"] = None
                st.success(f"Configuration saved locally · {path}")
                st.rerun()
            except (OSError, ValueError) as exc:
                _log_exception(DATA_DIR, "Could not save dashboard configuration", exc)
                st.error(f"Could not save configuration · {exc}")


if __name__ == "__main__":
    main()
