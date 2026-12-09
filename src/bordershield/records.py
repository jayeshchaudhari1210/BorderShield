from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from math import isfinite
from typing import Any
from uuid import uuid4

Point = tuple[float, float]
DEFAULT_CLASS_NAMES = ("person", "car", "motorcycle", "bus", "truck", "dog")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class Frame:
    index: int
    source_time: float
    captured_at: str
    image: Any = field(repr=False, compare=False)


@dataclass(frozen=True)
class Track:
    track_id: int
    confidence: float
    box: tuple[float, float, float, float]
    class_id: int = 0
    class_name: str = "person"

    def __post_init__(self):
        x1, y1, x2, y2 = self.box
        if (self.track_id < 0 or self.class_id < 0
                or not isinstance(self.class_name, str) or not self.class_name.strip()
                or not all(isfinite(x) for x in (*self.box, self.confidence))
                or x2 <= x1 or y2 <= y1 or not 0 <= self.confidence <= 1):
            raise ValueError("Invalid tracked object observation")


@dataclass(frozen=True)
class Event:
    session_id: str
    source_time: float
    track_id: int
    zone_id: str
    confidence: float
    position: Point
    frame_index: int
    event_id: str = field(default_factory=lambda: str(uuid4()))
    created_at: str = field(default_factory=utc_now)
    event_type: str = "zone_entry"
    explanation: str = "Person entered restricted zone (outside-to-inside transition)."
    snapshot: str | None = None
    schema_version: int = 4
    continuity: dict | None = None
    class_name: str = "person"
    severity: str = "LOW"
    zone_ids: tuple[str, ...] = ()
    zone_names: tuple[str, ...] = ()

    def __post_init__(self):
        zone_ids = tuple(self.zone_ids) or (self.zone_id,)
        zone_names = tuple(self.zone_names) or (self.zone_id,)
        if (not zone_ids or any(not isinstance(item, str) or not item.strip() for item in zone_ids)
                or len(set(zone_ids)) != len(zone_ids)):
            raise ValueError("Event zone IDs must be unique, nonempty strings")
        if (len(zone_names) != len(zone_ids)
                or any(not isinstance(item, str) or not item.strip() for item in zone_names)):
            raise ValueError("Event zone names must match its zone IDs")
        if self.zone_id != zone_ids[0]:
            object.__setattr__(self, "zone_id", zone_ids[0])
        object.__setattr__(self, "zone_ids", zone_ids)
        object.__setattr__(self, "zone_names", zone_names)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Settings:
    source: str | int
    weights: str
    data_dir: str = "data"
    confidence: float = 0.35
    image_size: int = 320
    device: str = "auto"
    fps_override: float | None = None
    boundary_margin: float = 0.005
    track_expiry: float = 1.0
    max_frames: int | None = None
    save_video: bool = True
    recovery_seconds: float = 3.0
    recovery_speed: float = 0.75
    recovery_distance: float = 0.6
    cpu_threads: int = 2
    class_names: tuple[str, ...] = DEFAULT_CLASS_NAMES
    medium_dwell_seconds: float = 5.0
    high_dwell_seconds: float = 15.0
    repeat_entry_count: int = 3
    repeat_window_seconds: float = 60.0
    session_name: str | None = None

    def __post_init__(self):
        if self.session_name is not None and (
                not isinstance(self.session_name, str) or not self.session_name.strip()):
            raise ValueError("Session name must be a nonempty string")
        if type(self.cpu_threads) is not int or not 1 <= self.cpu_threads <= 32:
            raise ValueError("CPU threads must be an integer from 1 to 32")
        if (not isinstance(self.class_names, (tuple, list)) or not self.class_names
                or any(not isinstance(name, str) or not name.strip() for name in self.class_names)
                or len({name.strip().casefold() for name in self.class_names}) != len(self.class_names)):
            raise ValueError("Select one or more distinct class names")
        object.__setattr__(self, "class_names", tuple(name.strip() for name in self.class_names))
        if (not isinstance(self.device, str) or
                (self.device not in {"auto", "cpu", "cuda"}
                 and not (self.device.startswith("cuda:") and self.device[5:].isdigit()))):
            raise ValueError("Device must be auto, cpu, cuda, or cuda:<index>")
        if not 0 < self.confidence <= 1:
            raise ValueError("Confidence must be in (0, 1]")
        if self.image_size < 32 or self.image_size % 32:
            raise ValueError("Image size must be a positive multiple of 32")
        if not isfinite(self.boundary_margin) or not 0 <= self.boundary_margin < 0.5:
            raise ValueError("Invalid boundary margin")
        if not isfinite(self.track_expiry) or self.track_expiry <= 0:
            raise ValueError("Track expiry must be positive")
        if not isfinite(self.recovery_seconds) or self.recovery_seconds < 0:
            raise ValueError("Recovery window must be nonnegative (0 disables recovery)")
        if any(not isfinite(value) or value <= 0 for value in (self.recovery_speed, self.recovery_distance)):
            raise ValueError("Recovery speed and distance must be positive")
        if (not isfinite(self.medium_dwell_seconds) or self.medium_dwell_seconds <= 0
                or not isfinite(self.high_dwell_seconds)
                or self.high_dwell_seconds <= self.medium_dwell_seconds):
            raise ValueError("High dwell time must be greater than positive medium dwell time")
        if type(self.repeat_entry_count) is not int or self.repeat_entry_count < 2:
            raise ValueError("Repeated-entry count must be an integer of at least 2")
        if not isfinite(self.repeat_window_seconds) or self.repeat_window_seconds <= 0:
            raise ValueError("Repeated-entry window must be positive")
        if self.fps_override is not None and (
                not isfinite(self.fps_override) or self.fps_override <= 0):
            raise ValueError("FPS override must be positive")
        if self.max_frames is not None and self.max_frames < 1:
            raise ValueError("Frame limit must be positive")
        if isinstance(self.source, int) and self.source < 0:
            raise ValueError("Camera index must be nonnegative")


@dataclass
class Status:
    session_id: str
    state: str = "idle"
    frames: int = 0
    events: int = 0
    processing_fps: float = 0.0
    elapsed: float = 0.0
    cpu_percent: float = 0.0
    ram_mb: float = 0.0
    last_error: str | None = None
    latest_event: dict | None = None
    phase: str = "Idle"
    startup_seconds: float = 0.0
    frame_latency_ms: float = 0.0
    source_fps: float | None = None
    selected_device: str = "pending"
    session_name: str = "Unnamed session"
