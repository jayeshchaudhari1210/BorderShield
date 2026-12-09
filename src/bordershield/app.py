"""Launch with: python -m streamlit run src/bordershield/app.py"""
import base64
from pathlib import Path
from uuid import uuid4

import streamlit as st
from streamlit.components.v1 import declare_component

from bordershield.controller import ACTIVE, SessionController
from bordershield.geometry import Zone
from bordershield.records import DEFAULT_CLASS_NAMES, Settings
from bordershield.storage import EventRepository
from bordershield.vision import VideoInput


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


def main():
    st.set_page_config(page_title="BorderShield", layout="wide")
    st.title("BorderShield")
    st.caption("Local perimeter monitoring · one camera · evidence-backed entry alerts")
    controller = st.session_state.get("controller")
    page_active = controller is not None and controller.snapshot()[0].state in ACTIVE
    setup, monitoring, history = st.tabs(["Setup", "Monitor", "History"])
    with setup:
        left, right = st.columns([1, 2])
        with left:
            kind = st.selectbox("Source", ["Recorded video", "Local camera"], disabled=page_active)
            if kind == "Recorded video":
                source = st.text_input("Video path", disabled=page_active)
            else:
                source = int(st.number_input("Camera index", min_value=0, value=0, disabled=page_active))
            weights = st.text_input("Local model weights (.pt)", value="models/yolo26n.pt", disabled=page_active)
            data_dir = st.text_input("Local data directory", value="data", disabled=page_active)
            class_names = st.multiselect("Object classes", DEFAULT_CLASS_NAMES,
                                          default=DEFAULT_CLASS_NAMES, disabled=page_active)
            device = st.selectbox("Inference device", ["auto", "cpu", "cuda"],
                                  disabled=page_active)
            confidence = st.slider("Detection confidence", 0.05, 0.95, 0.35, disabled=page_active)
            image_size = st.selectbox("Inference size", [320, 480, 640, 960], index=0, disabled=page_active)
            st.caption("320 is the responsive CPU default. Higher sizes may detect smaller people but process more slowly.")
            cpu_threads = int(st.number_input("CPU inference threads", min_value=1, max_value=32,
                                              value=2, disabled=page_active))
            fps = st.number_input("FPS override (0 = source timing)", min_value=0.0, value=0.0, disabled=page_active)
            save_video = st.checkbox("Save annotated video", value=True, disabled=page_active)
            with st.expander("Entry rules"):
                margin = st.number_input("Boundary margin (fraction of shorter image side)",
                                         min_value=0.0, max_value=0.1, value=0.005, format="%.3f", disabled=page_active)
                expiry = st.number_input("Track state expiry (seconds)", min_value=0.1, value=1.0, disabled=page_active)
                recovery = st.number_input("Continuity recovery window (seconds; 0 disables)",
                                           min_value=0.0, max_value=10.0, value=3.0, disabled=page_active)
                medium_dwell = st.number_input("MEDIUM after in-zone seconds", min_value=0.1,
                                               value=5.0, disabled=page_active)
                high_dwell = st.number_input("HIGH after in-zone seconds", min_value=0.2,
                                             value=15.0, disabled=page_active)
                repeat_count = int(st.number_input("HIGH after repeated entries", min_value=2,
                                                   value=3, step=1, disabled=page_active))
                repeat_window = st.number_input("Repeated-entry window (seconds)", min_value=1.0,
                                               value=60.0, disabled=page_active)
            st.caption("Entry uses 3 of 5 bounding-box points inside. Animals stay LOW; people and vehicles may escalate.")
            signature = (kind, source)
            if st.button("Load first frame", disabled=page_active or source == ""):
                try:
                    st.session_state.preview_image = preview(source)
                    st.session_state.preview_for = signature
                    st.session_state.preview_generation = str(uuid4())
                    st.session_state.pop("zone", None)
                except Exception as exc:
                    st.error(str(exc))
        with right:
            if st.session_state.get("preview_for") == signature:
                image = st.session_state.preview_image
                component = declare_component("bordershield_zone", path=str(Path(__file__).parent / "frontend"))
                response = component(image=image, vertices=[], locked=page_active,
                                     key="zone_" + st.session_state.preview_generation, default=None)
                if response is not None and not page_active:
                    st.session_state.pop("zone", None)
                    if response.get("confirmed"):
                        try:
                            zone = Zone(tuple(response["vertices"]))
                            root = Path(data_dir)
                            root.mkdir(parents=True, exist_ok=True)
                            zone.save(root / "zone.json")
                            st.session_state.zone = zone
                        except (ValueError, TypeError, KeyError, OSError) as exc:
                            st.error(f"Invalid zone: {exc}")
                if st.session_state.get("zone"):
                    st.success("Restricted zone confirmed")
            else:
                st.info("Load the source's first frame, then click its restricted-zone corners.")
        ready = st.session_state.get("zone") is not None and st.session_state.get("preview_for") == signature
        if st.button("Start monitoring", type="primary", disabled=page_active or not ready):
            try:
                if not Path(weights).is_file():
                    raise FileNotFoundError("Choose existing local weights before starting")
                settings = Settings(source, weights, data_dir, confidence=confidence,
                                    image_size=image_size, device=device, class_names=tuple(class_names),
                                    fps_override=fps or None,
                                    boundary_margin=margin, track_expiry=expiry, save_video=save_video,
                                    recovery_seconds=recovery, cpu_threads=cpu_threads,
                                    medium_dwell_seconds=medium_dwell,
                                    high_dwell_seconds=high_dwell,
                                    repeat_entry_count=repeat_count,
                                    repeat_window_seconds=repeat_window)
                controller = SessionController(settings, st.session_state.zone, lease_seconds=60)
                st.session_state.controller = controller
                controller.start()
                st.rerun()
            except (ValueError, OSError) as exc:
                st.error(str(exc))
    with monitoring:
        @st.fragment(run_every=0.2)
        def monitor():
            current = st.session_state.get("controller")
            if current is None:
                st.info("Configure a source and zone in Setup.")
                return
            current.touch()
            status, frame = current.snapshot()
            if (status.state in ACTIVE) != page_active:
                st.rerun()
            st.subheader(status.state.capitalize())
            st.caption(f"{status.phase} · effective device: {status.selected_device}")
            a, b, c = st.columns(3)
            if a.button("Pause", disabled=status.state != "running"):
                current.pause()
            if b.button("Resume", disabled=status.state not in {"paused", "pausing"}):
                current.resume()
            if c.button("Stop", disabled=status.state not in ACTIVE):
                current.stop(timeout=0.1)
            metrics = st.columns(4)
            metrics[0].metric("Processed frames", status.frames)
            metrics[1].metric("Processing FPS", f"{status.processing_fps:.2f}")
            metrics[2].metric("Saved alerts", status.events)
            metrics[3].metric("RAM / CPU cores", f"{status.ram_mb:.0f} MB / {status.cpu_percent / 100:.1f}")
            if status.frames:
                st.caption(f"Latest frame: {status.frame_latency_ms:.0f} ms · startup: {status.startup_seconds:.1f}s")
                if status.source_fps and status.processing_fps < status.source_fps * .9:
                    st.info(f"Processing below source rate ({status.source_fps:.1f} FPS). Recorded frames are preserved; playback can lag.")
            if status.last_error:
                st.error(status.last_error)
            if status.latest_event:
                st.warning(f"{status.latest_event.get('severity', 'LOW')} · "
                           f"{status.latest_event.get('class_name', 'person')} · "
                           f"{status.latest_event['explanation']}")
                st.caption(f"Track {status.latest_event['track_id']} · source time "
                           f"{status.latest_event['source_time']:.2f}s")
            if frame is not None:
                st.image(frame, channels="BGR", width="stretch")
            st.caption(f"Session {status.session_id}. Closing this page stops unattended monitoring after 60 seconds.")
        monitor()
    with history:
        @st.fragment(run_every=2)
        def show_history():
            if not (Path(data_dir) / "events.sqlite3").is_file():
                st.info("No saved events yet.")
                return
            try:
                repository = EventRepository(data_dir)
                sessions = repository.sessions()
                selected = st.selectbox("Session", ["All sessions"] + [s["session_id"] for s in sessions])
                session_id = None if selected == "All sessions" else selected
                events = repository.events(session_id)
                classes = sorted({row.get("class_name", "person") for row in events})
                severities = sorted({row.get("severity", "LOW") for row in events})
                filters = st.columns(2)
                selected_classes = filters[0].multiselect("Classes", classes, default=classes)
                selected_severities = filters[1].multiselect("Severity", severities, default=severities)
                events = [row for row in events
                          if row.get("class_name", "person") in selected_classes
                          and row.get("severity", "LOW") in selected_severities]
                st.dataframe([{key: row.get(key, "person" if key == "class_name" else "LOW" if key == "severity" else "")
                               for key in ("created_at", "severity", "class_name", "event_type",
                                           "event_id", "source_time", "track_id", "zone_id", "explanation")}
                              for row in events], hide_index=True)
                st.download_button("Export session JSON", repository.export(session_id),
                                   file_name="bordershield-events.json", mime="application/json")
                if events:
                    chosen = st.selectbox("Review event", [row["event_id"] for row in events])
                    event = next(row for row in events if row["event_id"] == chosen)
                    if event["snapshot"]:
                        path = repository.evidence_path(event["snapshot"])
                        if path.is_file():
                            st.image(str(path))
                        else:
                            st.error("The stored snapshot is missing")
                    st.json(event)
                    st.download_button("Export selected event", repository.export(event_ids=[chosen]),
                                       file_name=f"{chosen}.json", mime="application/json")
            except Exception as exc:
                st.error(f"Could not read event history: {exc}")
        show_history()


if __name__ == "__main__":
    main()
