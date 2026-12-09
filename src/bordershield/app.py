"""Launch with: python -m streamlit run src/bordershield/app.py"""
import base64
from pathlib import Path
from uuid import uuid4

import streamlit as st
from streamlit.components.v1 import declare_component

from bordershield.controller import ACTIVE, SessionController
from bordershield.geometry import Zone, save_zones
from bordershield.records import Settings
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
            zone_name = st.text_input("Name for the next zone", value="restricted", disabled=page_active)
            confidence = st.slider("Person confidence", 0.05, 0.95, 0.35, disabled=page_active)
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
            signature = (kind, source)
            if st.button("Load first frame", disabled=page_active or source == ""):
                try:
                    st.session_state.preview_image = preview(source)
                    st.session_state.preview_for = signature
                    st.session_state.preview_generation = str(uuid4())
                    st.session_state.zones = []
                    st.session_state.zone_generation = 0
                except Exception as exc:
                    st.error(str(exc))
        with right:
            if st.session_state.get("preview_for") == signature:
                image = st.session_state.preview_image
                component = declare_component("bordershield_zone", path=str(Path(__file__).parent / "frontend"))
                zones = st.session_state.get("zones", [])
                generation = st.session_state.get("zone_generation", 0)
                response = component(image=image, vertices=[],
                                     zones=[zone.to_dict() for zone in zones], locked=page_active,
                                     key=f"zone_{st.session_state.preview_generation}_{generation}", default=None)
                if response is not None and not page_active:
                    if response.get("confirmed"):
                        try:
                            zone = Zone(tuple(response["vertices"]), zone_name.strip())
                            if any(existing.zone_id == zone.zone_id for existing in zones):
                                raise ValueError("Choose a zone name that is not already in use")
                            updated = [*zones, zone]
                            root = Path(data_dir)
                            root.mkdir(parents=True, exist_ok=True)
                            save_zones(updated, root / "zones.json")
                            st.session_state.zones = updated
                            st.session_state.zone_generation = generation + 1
                            st.rerun()
                        except (ValueError, TypeError, KeyError, OSError) as exc:
                            st.error(f"Could not add zone: {exc}")
                if zones:
                    st.success(f"{len(zones)} zone(s) configured")
                    for zone in zones:
                        col, remove = st.columns([4, 1])
                        col.write(f"**{zone.zone_id}** · {len(zone.vertices)} corners")
                        if remove.button("Remove", key=f"remove_{zone.zone_id}_{generation}",
                                         disabled=page_active):
                            updated = [item for item in zones if item.zone_id != zone.zone_id]
                            try:
                                if updated:
                                    save_zones(updated, Path(data_dir) / "zones.json")
                                else:
                                    (Path(data_dir) / "zones.json").unlink(missing_ok=True)
                                st.session_state.zones = updated
                                st.session_state.zone_generation = generation + 1
                                st.rerun()
                            except OSError as exc:
                                st.error(f"Could not remove zone: {exc}")
                st.caption("Draw a polygon and confirm it to add a zone. Each zone tracks entries independently.")
            else:
                st.info("Load the source's first frame, then click its restricted-zone corners.")
        ready = bool(st.session_state.get("zones")) and st.session_state.get("preview_for") == signature
        if st.button("Start monitoring", type="primary", disabled=page_active or not ready):
            try:
                if not Path(weights).is_file():
                    raise FileNotFoundError("Choose existing local weights before starting")
                settings = Settings(source, weights, data_dir, confidence=confidence,
                                    image_size=image_size, fps_override=fps or None,
                                    boundary_margin=margin, track_expiry=expiry, save_video=save_video,
                                    recovery_seconds=recovery, cpu_threads=cpu_threads)
                controller = SessionController(settings, tuple(st.session_state.zones), lease_seconds=60)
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
            st.caption(status.phase)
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
            metrics[2].metric("Entry events", status.events)
            metrics[3].metric("RAM / CPU cores", f"{status.ram_mb:.0f} MB / {status.cpu_percent / 100:.1f}")
            if status.frames:
                st.caption(f"Latest frame: {status.frame_latency_ms:.0f} ms · startup: {status.startup_seconds:.1f}s")
                if status.source_fps and status.processing_fps < status.source_fps * .9:
                    st.info(f"Processing below source rate ({status.source_fps:.1f} FPS). Recorded frames are preserved; playback can lag.")
            if status.last_error:
                st.error(status.last_error)
            if status.latest_event:
                st.warning(status.latest_event["explanation"])
                st.caption(f"Track {status.latest_event['track_id']} · source time {status.latest_event['source_time']:.2f}s")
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
                zone_ids = sorted({event["zone_id"] for event in events})
                event_types = sorted({event["event_type"] for event in events})
                filters = st.columns(2)
                selected_zones = filters[0].multiselect("Zones", zone_ids, default=zone_ids)
                selected_types = filters[1].multiselect("Alert types", event_types, default=event_types)
                events = [event for event in events
                          if event["zone_id"] in selected_zones and event["event_type"] in selected_types]
                st.dataframe([{key: row[key] for key in ("created_at", "event_type", "event_id",
                                                          "source_time", "track_id", "zone_id", "explanation")}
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
