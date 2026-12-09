import json
import hashlib
import logging
from importlib.metadata import version
from dataclasses import asdict, replace
from pathlib import Path
from threading import Condition, Thread
from time import monotonic
from uuid import uuid4
from collections import deque

from .assessment import MultiZoneIntrusionEngine
from .geometry import Zone
from .records import Settings, Status
from .storage import EventRepository, EvidenceManager, configure_app_logging
from .vision import AnnotatedVideo, VideoInput, YoloTracker, annotate

ACTIVE = {"starting", "running", "pausing", "paused", "stopping"}


class SessionController:
    def __init__(self, settings: Settings, zone: Zone | tuple[Zone, ...] | list[Zone], *, source_factory=VideoInput,
                 tracker_factory=YoloTracker, lease_seconds: float | None = None):
        self.settings = settings
        self.zones = (zone,) if isinstance(zone, Zone) else tuple(zone)
        if not 1 <= len(self.zones) <= 16:
            raise ValueError("A monitoring session must have 1 to 16 restricted zones")
        if (len({item.zone_id for item in self.zones}) != len(self.zones)
                or len({item.name.casefold() for item in self.zones}) != len(self.zones)):
            raise ValueError("Zone IDs and names must be unique")
        self.zone = self.zones[0]  # Legacy attribute for callers that used one zone.
        self.source_factory, self.tracker_factory = source_factory, tracker_factory
        self.lease_seconds = lease_seconds
        session_name = settings.session_name or (
            Path(settings.source).name if isinstance(settings.source, str)
            else f"Camera {settings.source}"
        )
        self.status = Status(str(uuid4()), session_name=session_name)
        self.lock = Condition()
        self.thread: Thread | None = None
        self._stop = self._pause = False
        self._latest = None
        self._heartbeat = monotonic()

    def start(self):
        with self.lock:
            if self.status.state != "idle":
                raise RuntimeError("Create a fresh controller for a new session")
            self.status.state = "starting"
            self.thread = Thread(target=self._run, name=f"bordershield-{self.status.session_id}", daemon=True)
            self.thread.start()

    def touch(self):
        with self.lock:
            self._heartbeat = monotonic()

    def snapshot(self) -> tuple[Status, object]:
        with self.lock:
            return replace(self.status), self._latest

    def pause(self):
        with self.lock:
            if self.status.state == "running":
                self._pause = True
                self.status.state = "pausing"
                self.lock.notify_all()

    def resume(self):
        with self.lock:
            if self.status.state in {"paused", "pausing"}:
                self._pause = False
                self.lock.notify_all()

    def stop(self, timeout: float = 10):
        with self.lock:
            if self.status.state in ACTIVE:
                self._stop = True
                self.status.state = "stopping"
                self.lock.notify_all()
        if self.thread is not None:
            self.thread.join(timeout)
        return self.thread is None or not self.thread.is_alive()

    def wait(self, timeout: float | None = None):
        if self.thread:
            self.thread.join(timeout)
        return self.snapshot()[0]

    def _expired(self):
        return self.lease_seconds is not None and monotonic() - self._heartbeat > self.lease_seconds

    def _run(self):
        source = tracker = writer = repository = None
        registered = False
        terminal = "completed"
        origin = monotonic()
        processing_seconds = 0.0
        recent_processing = deque(maxlen=30)
        resume_reset = False
        metadata = {}
        output = None
        logger = logging.getLogger(__name__)
        try:
            logger = configure_app_logging(self.settings.data_dir)
            import psutil

            process = psutil.Process()
            process.cpu_percent()
            repository = EventRepository(self.settings.data_dir)
            repository.create_session(self.status.session_id,
                                      {"session_name": self.status.session_name,
                                       "settings": asdict(self.settings), "zone": self.zone.to_dict(),
                                       "zones": [item.to_dict() for item in self.zones]})
            registered = True
            output = repository.root / "sessions" / self.status.session_id
            output.mkdir(parents=True, exist_ok=False)
            evidence = EvidenceManager(repository)
            engine = MultiZoneIntrusionEngine(
                self.status.session_id, self.zones,
                margin=self.settings.boundary_margin, expiry=self.settings.track_expiry,
                recovery_seconds=self.settings.recovery_seconds,
                recovery_speed=self.settings.recovery_speed,
                recovery_distance=self.settings.recovery_distance,
                medium_dwell_seconds=self.settings.medium_dwell_seconds,
                high_dwell_seconds=self.settings.high_dwell_seconds,
                repeat_entry_count=self.settings.repeat_entry_count,
                repeat_window_seconds=self.settings.repeat_window_seconds,
            )
            with self.lock:
                self.status.phase = "Opening video source"
            source = self.source_factory(self.settings.source, self.settings.fps_override)
            first_frame = source.read()
            with self.lock:
                if first_frame is not None:
                    self._latest = first_frame.image.copy()
                self.status.phase = "Loading local model"
            tracker = self.tracker_factory(self.settings)
            selected_device = getattr(
                tracker, "selected_device",
                "cpu" if self.settings.device == "auto" else self.settings.device,
            )
            metadata = {"schema_version": 1, "session_id": self.status.session_id,
                        "session_name": self.status.session_name,
                        "settings": asdict(self.settings), "zone": self.zone.to_dict(),
                        "zones": [item.to_dict() for item in self.zones],
                        "source_fps": source.fps, "selected_device": selected_device}
            with self.lock:
                self.status.selected_device = selected_device
            weights_path = Path(self.settings.weights)
            if weights_path.is_file():
                with weights_path.open("rb") as weights_file:
                    metadata["model_sha256"] = hashlib.file_digest(weights_file, "sha256").hexdigest()
            metadata["versions"] = {name: version(name) for name in ("ultralytics", "opencv-python", "streamlit")}
            if first_frame is not None and hasattr(tracker, "warmup"):
                with self.lock:
                    self.status.phase = "Warming detector; tracking resets before monitoring"
                    self._latest = first_frame.image.copy()
                tracker.warmup(first_frame.image)
                if isinstance(self.settings.source, int):
                    # Frames buffered while the detector warmed are stale for live use.
                    source.close()
                    source = self.source_factory(self.settings.source, self.settings.fps_override)
                    first_frame = source.read()
            with self.lock:
                self.status.startup_seconds = monotonic() - origin
                self.status.source_fps = source.fps
            first_pending = True
            while True:
                with self.lock:
                    if self._stop or self._expired():
                        terminal = "stopped"
                        break
                    if self._pause:
                        if isinstance(self.settings.source, int) and source is not None:
                            source.close()
                            source = None
                            resume_reset = True
                        self.status.state = "paused"
                        self.status.phase = "Paused"
                        self.lock.wait(timeout=0.25)
                        continue
                    self.status.state = "running"
                    self.status.phase = "Processing frames"
                if resume_reset:
                    source = self.source_factory(self.settings.source, self.settings.fps_override)
                    tracker.reset()
                    engine.reset()
                    first_pending = False
                    resume_reset = False
                frame = first_frame if first_pending else source.read()
                first_pending = False
                if frame is None:
                    break
                if isinstance(self.settings.source, int):
                    frame = replace(frame, index=self.status.frames, source_time=monotonic() - origin)
                started = monotonic()
                tracks = tracker.infer(frame.image)
                events = engine.update(frame, tracks)
                rendered = annotate(frame.image, tracks, self.zones, events)
                for event in events:
                    saved = evidence.persist(event, rendered)
                    with self.lock:
                        self.status.events += 1
                        self.status.latest_event = saved.to_dict()
                if self.settings.save_video:
                    if writer is None:
                        if source.fps is None:
                            raise ValueError("Annotated video needs FPS; set an override or disable video output")
                        writer = AnnotatedVideo(output / "annotated.mp4", source.fps, rendered)
                        metadata["output_fps"] = source.fps
                        metadata["dimensions"] = [rendered.shape[1], rendered.shape[0]]
                    writer.write(rendered)
                frame_seconds = monotonic() - started
                processing_seconds += frame_seconds
                recent_processing.append(frame_seconds)
                with self.lock:
                    self._latest = rendered
                    self.status.frames += 1
                    self.status.elapsed = monotonic() - origin
                    self.status.processing_fps = len(recent_processing) / max(sum(recent_processing), 1e-9)
                    self.status.frame_latency_ms = frame_seconds * 1000
                    self.status.cpu_percent = process.cpu_percent()
                    self.status.ram_mb = process.memory_info().rss / (1024 * 1024)
                    if self.settings.max_frames and self.status.frames >= self.settings.max_frames:
                        break
        except Exception as exc:
            terminal = "failed"
            logger.exception("Session %s (%s) failed",
                             self.status.session_id, self.status.session_name)
            with self.lock:
                self.status.last_error = f"{type(exc).__name__}: {exc}"
        finally:
            for resource in (writer, source, tracker):
                if resource is not None:
                    try:
                        resource.close()
                    except Exception as exc:
                        terminal = "failed"
                        logger.exception("Could not close session resource for %s",
                                         self.status.session_id)
                        with self.lock:
                            self.status.last_error = self.status.last_error or f"Cleanup failed: {exc}"
            with self.lock:
                self.status.elapsed = monotonic() - origin
                self.status.phase = terminal.capitalize()
                result = asdict(replace(self.status, state=terminal))
                metadata["processing_seconds"] = processing_seconds
            def finalization_failed(message):
                nonlocal terminal, result
                terminal = "failed"
                logger.error("Session %s (%s): %s", self.status.session_id,
                             self.status.session_name, message)
                with self.lock:
                    prior = self.status.last_error
                    self.status.last_error = f"{prior}; {message}" if prior else message
                    self.status.phase = "Failed"
                    result = asdict(replace(self.status, state=terminal))

            if registered:
                try:
                    repository.write_session_findings_log(self.status.session_id)
                except Exception as exc:
                    finalization_failed(f"Could not save session findings log: {exc}")

            # Metadata failure must be reflected in the authoritative session row.
            # A database failure is also reflected in metadata where writing is possible.
            if output is not None:
                try:
                    metadata["result"] = result
                    (output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                except Exception as exc:
                    finalization_failed(f"Could not save run metadata: {exc}")
            if registered:
                try:
                    repository.finish_session(self.status.session_id, terminal, result)
                except Exception as exc:
                    finalization_failed(f"Could not save session result: {exc}")
                    if output is not None:
                        try:
                            metadata["result"] = result
                            (output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                        except Exception as metadata_exc:
                            finalization_failed(f"Could not save failure metadata: {metadata_exc}")
            with self.lock:
                self.status.state = terminal
                self.lock.notify_all()
