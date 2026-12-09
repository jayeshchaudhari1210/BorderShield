from dataclasses import dataclass, field, replace
from math import hypot, isfinite

from .geometry import Zone, box_sample_points
from .records import Event, Frame, Point, Track

VEHICLE_CLASSES = {
    "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
}


@dataclass
class TrackState:
    side: str | None
    definite_time: float
    seen_time: float
    point: Point
    size: Point
    velocity: Point = (0.0, 0.0)
    recovery: dict | None = None
    inside_since: float | None = None
    medium_alerted: bool = False
    high_alerted: bool = False
    entry_times: list[float] = field(default_factory=list)


class IntrusionEngine:
    """Session-local geometric continuity; never identity recognition.

    Unknown-ID associations must be unique in both directions and survive a
    second observation. Recovery is recorded as an inference in each event.
    """

    def __init__(self, session_id: str, zone: Zone, margin: float = 0.005, expiry: float = 1.0,
                 recovery_seconds: float = 3.0, recovery_speed: float = 0.75,
                 recovery_distance: float = 0.6, medium_dwell_seconds: float = 5.0,
                 high_dwell_seconds: float = 15.0, repeat_entry_count: int = 3,
                 repeat_window_seconds: float = 60.0):
        if (not all(isfinite(v) for v in (margin, expiry, recovery_seconds, recovery_speed,
                                          recovery_distance, medium_dwell_seconds,
                                          high_dwell_seconds, repeat_window_seconds))
                or not 0 <= margin < .5 or expiry <= 0 or recovery_seconds < 0
                or recovery_speed <= 0 or recovery_distance <= 0
                or medium_dwell_seconds <= 0 or high_dwell_seconds <= medium_dwell_seconds
                or type(repeat_entry_count) is not int or repeat_entry_count < 2
                or repeat_window_seconds <= 0):
            raise ValueError("Invalid continuity settings")
        self.session_id, self.zone = session_id, zone
        self.margin, self.expiry = margin, expiry
        self.recovery_seconds = recovery_seconds
        self.recovery_speed, self.recovery_distance = recovery_speed, recovery_distance
        self.medium_dwell_seconds = medium_dwell_seconds
        self.high_dwell_seconds = high_dwell_seconds
        self.repeat_entry_count = repeat_entry_count
        self.repeat_window_seconds = repeat_window_seconds
        self.membership: dict[int, TrackState] = {}
        self.last_time = -1.0

    def reset(self):
        self.membership.clear()
        self.last_time = -1.0

    def _distance(self, previous: TrackState, point: Point, size: Point, now: float,
                  width: int, height: int) -> float | None:
        dt = now - previous.seen_time
        if dt <= 0 or dt > self.recovery_seconds:
            return None
        if any(a <= 0 or b <= 0 or max(a / b, b / a) > 1.6 for a, b in zip(previous.size, size)):
            return None
        horizon = min(dt, .5)
        predicted = (previous.point[0] + previous.velocity[0] * horizon,
                     previous.point[1] + previous.velocity[1] * horizon)
        scale = min(width, height)
        distance = hypot((point[0] - predicted[0]) * width / scale,
                         (point[1] - predicted[1]) * height / scale)
        limit = min(self.recovery_distance, .05 + self.recovery_speed * dt)
        return distance if distance <= limit else None

    @staticmethod
    def _observation(track: Track, width: int, height: int):
        x1, y1, x2, y2 = track.box
        return ((x1 + x2) / (2 * width), y2 / height), ((x2 - x1) / width, (y2 - y1) / height)

    def _classify_track(self, track: Track, width: int, height: int) -> str:
        samples = box_sample_points(track.box, width, height)
        sides = [self.zone.classify(point, width, height, self.margin) for point in samples]
        if sides.count("inside") >= 3:
            return "inside"
        if sides.count("outside") >= 3:
            return "outside"
        return "boundary"

    def _event(self, frame: Frame, track: Track, point: Point, recovery: dict | None = None):
        object_name = track.class_name.replace("_", " ")
        event = Event(self.session_id, frame.source_time, track.track_id,
                      self.zone.zone_id, track.confidence, point, frame.index,
                      explanation=f"{object_name.capitalize()} entered {self.zone.name} (outside-to-inside transition).",
                      continuity=recovery, class_name=track.class_name,
                      zone_ids=(self.zone.zone_id,), zone_names=(self.zone.name,))
        if recovery:
            kind = "track ID change" if recovery["method"] == "spatial_handoff" else "observation gap"
            event = replace(event, event_type="possible_zone_entry",
                            explanation=f"{object_name.capitalize()} entry into {self.zone.name} inferred after {kind}; bounded geometric continuity confirmed by at least two observations.")
        return event

    @staticmethod
    def _can_escalate(track: Track) -> bool:
        name = track.class_name.casefold()
        return name == "person" or name in VEHICLE_CLASSES

    def _behavior_event(self, frame: Frame, track: Track, point: Point,
                        event_type: str, severity: str, explanation: str) -> Event:
        return Event(self.session_id, frame.source_time, track.track_id, self.zone.zone_id,
                     track.confidence, point, frame.index, event_type=event_type,
                     explanation=explanation, class_name=track.class_name, severity=severity,
                     zone_ids=(self.zone.zone_id,), zone_names=(self.zone.name,))

    def _apply_alert_rules(self, frame: Frame, tracks: list[Track],
                           events: list[Event]) -> list[Event]:
        by_id = {track.track_id: track for track in tracks}
        output = []
        for event in events:
            state = self.membership.get(event.track_id)
            track = by_id.get(event.track_id)
            if state is not None and track is not None:
                state.entry_times = [t for t in state.entry_times
                                     if frame.source_time - t <= self.repeat_window_seconds]
                state.entry_times.append(frame.source_time)
                if self._can_escalate(track) and len(state.entry_times) >= self.repeat_entry_count:
                    suffix = "repeated zone entry"
                    if event.continuity:
                        event = replace(event, event_type="possible_repeated_entry",
                                        severity="HIGH",
                                        explanation=f"Possible {suffix}; continuity remains inferred.")
                    else:
                        event = replace(event, event_type="repeated_entry", severity="HIGH",
                                        explanation=f"{track.class_name.capitalize()} made {len(state.entry_times)} zone entries within {self.repeat_window_seconds:g} seconds.")
            output.append(event)

        for track in tracks:
            state = self.membership.get(track.track_id)
            if state is None:
                continue
            width, height = frame.image.shape[1], frame.image.shape[0]
            observed_side = self._classify_track(track, width, height)
            if state.side != "inside" or observed_side != "inside":
                state.inside_since = None
                state.medium_alerted = False
                state.high_alerted = False
                continue
            if state.inside_since is None:
                state.inside_since = frame.source_time
            if not self._can_escalate(track):
                continue
            dwell = frame.source_time - state.inside_since
            point, _ = self._observation(track, *frame.image.shape[1::-1])
            if dwell >= self.high_dwell_seconds and not state.high_alerted:
                output.append(self._behavior_event(
                    frame, track, point, "sustained_intrusion", "HIGH",
                    f"{track.class_name.capitalize()} remained in the restricted zone for {dwell:.1f} seconds.",
                ))
                state.medium_alerted = True
                state.high_alerted = True
            elif dwell >= self.medium_dwell_seconds and not state.medium_alerted:
                output.append(self._behavior_event(
                    frame, track, point, "loitering", "MEDIUM",
                    f"{track.class_name.capitalize()} remained in the restricted zone for {dwell:.1f} seconds.",
                ))
                state.medium_alerted = True
        return output

    def update(self, frame: Frame, tracks: list[Track]) -> list[Event]:
        now = frame.source_time
        if not isfinite(now) or now < self.last_time:
            raise ValueError("Source time must be finite and must not go backwards")
        ids = [track.track_id for track in tracks]
        if len(ids) != len(set(ids)):
            raise ValueError("A frame cannot contain duplicate track IDs")
        self.last_time = now
        retention = max(self.expiry, self.recovery_seconds)
        self.membership = {key: value for key, value in self.membership.items()
                           if now - value.seen_time <= retention}
        height, width = frame.image.shape[:2]
        observed = {track.track_id: self._observation(track, width, height) for track in tracks}
        visible = set(ids)
        # An original ID returning invalidates its tentative handoff, not its
        # original history. A one-frame ghost must not steal a real track.
        for track_id, state in self.membership.items():
            if state.recovery:
                old_id = state.recovery["previous_track_id"]
                if old_id != track_id and old_id in visible:
                    state.side, state.recovery = None, None
        reserved = {state.recovery["previous_track_id"] for track_id, state in self.membership.items()
                    if state.recovery and state.recovery["previous_track_id"] != track_id}
        candidates: dict[int, list[tuple[int, float]]] = {}
        for track in tracks:
            existing = self.membership.get(track.track_id)
            if existing and now - existing.seen_time <= self.expiry:
                continue
            point, size = observed[track.track_id]
            possible = []
            if self.recovery_seconds > 0 and track.confidence >= .5:
                for old_id, state in self.membership.items():
                    if old_id != track.track_id and old_id in visible:
                        continue
                    if state.side is None or state.recovery or now - state.definite_time > self.recovery_seconds:
                        continue
                    if existing is not None and old_id != track.track_id:
                        continue
                    if old_id in reserved:
                        continue
                    if old_id != track.track_id:
                        # A nearby new person is not evidence of an ID switch.
                        vx, vy = state.velocity
                        moving = hypot(vx * width, vy * height) / min(width, height)
                        forward = (point[0] - state.point[0]) * vx + (point[1] - state.point[1]) * vy
                        if moving < .02 or forward < 0:
                            continue
                    distance = self._distance(state, point, size, now, width, height)
                    if distance is not None:
                        possible.append((old_id, distance))
            candidates[track.track_id] = possible
        claimed = {}
        for possible in candidates.values():
            for old_id, _ in possible:
                claimed[old_id] = claimed.get(old_id, 0) + 1
        transfers = {}
        for new_id, possible in candidates.items():
            if len(possible) == 1 and claimed[possible[0][0]] == 1:
                old_id, distance = possible[0]
                old = self.membership[old_id]
                transfers[new_id] = TrackState(old.side, old.definite_time, old.seen_time,
                                               old.point, old.size, old.velocity,
                                               {"method": "same_track_gap" if old_id == new_id else "spatial_handoff",
                                                "previous_track_id": old_id,
                                                "gap_seconds": now - old.seen_time,
                                                "distance_short_side": distance,
                                                "started_source_time": now,
                                                "confirmed_observations": 0,
                                                "inferred": True},
                                               old.inside_since, old.medium_alerted,
                                               old.high_alerted, list(old.entry_times))
        events = []
        for track in tracks:
            point, size = observed[track.track_id]
            side = self._classify_track(track, width, height)
            previous = transfers.get(track.track_id) or self.membership.get(track.track_id)
            if previous is not None and track.track_id not in transfers:
                if now - previous.seen_time > self.expiry:
                    previous = None
            if previous is None:
                self.membership[track.track_id] = TrackState(
                    None if side == "boundary" else side, now, now, point, size)
                continue
            recovery = previous.recovery
            if recovery:
                if (now - previous.definite_time > self.recovery_seconds or track.confidence < .5
                        or now - recovery["started_source_time"] > self.expiry
                        or (recovery["confirmed_observations"] > 0
                            and self._distance(previous, point, size, now, width, height) is None)):
                    self.membership[track.track_id] = TrackState(
                        None if side == "boundary" else side, now, now, point, size)
                    continue
                recovery = dict(recovery)
                recovery["confirmed_observations"] += 1
                if recovery["confirmed_observations"] >= 2 and side != "boundary":
                    if previous.side == "outside" and side == "inside":
                        events.append(self._event(frame, track, point, recovery))
                    old_id = recovery["previous_track_id"]
                    if old_id != track.track_id:
                        self.membership.pop(old_id, None)
                    previous.side, previous.definite_time = side, now
                    recovery = None
            else:
                if now - previous.definite_time > self.expiry:
                    previous.side = None
                if side != "boundary":
                    if previous.side == "outside" and side == "inside":
                        events.append(self._event(frame, track, point))
                    previous.side, previous.definite_time = side, now
            dt = now - previous.seen_time
            velocity = (0.0, 0.0)
            if dt > 0:
                velocity = ((point[0] - previous.point[0]) / dt,
                            (point[1] - previous.point[1]) / dt)
                speed = hypot(velocity[0] * width / min(width, height),
                              velocity[1] * height / min(width, height))
                if speed > self.recovery_speed:
                    velocity = (0.0, 0.0)
            self.membership[track.track_id] = TrackState(previous.side, previous.definite_time,
                                                       now, point, size, velocity, recovery,
                                                       previous.inside_since, previous.medium_alerted,
                                                       previous.high_alerted, list(previous.entry_times))
        active = set(self.membership)
        self.membership = {key: value for key, value in self.membership.items() if key in active}
        return self._apply_alert_rules(frame, tracks, events)


class MultiZoneIntrusionEngine:
    """Run independent assessment state per zone and combine same-frame alerts."""

    def __init__(self, session_id: str, zones: tuple[Zone, ...] | list[Zone], **settings):
        if not 1 <= len(zones) <= 16:
            raise ValueError("A monitoring session must have 1 to 16 zones")
        ids = [zone.zone_id for zone in zones]
        names = [zone.name.casefold() for zone in zones]
        if len(ids) != len(set(ids)) or len(names) != len(set(names)):
            raise ValueError("Zone IDs and names must be unique")
        self.zones = tuple(zones)
        self.engines = [IntrusionEngine(session_id, zone, **settings) for zone in self.zones]

    def reset(self):
        for engine in self.engines:
            engine.reset()

    def update(self, frame: Frame, tracks: list[Track]) -> list[Event]:
        grouped: dict[tuple, list[Event]] = {}
        for engine in self.engines:
            for event in engine.update(frame, tracks):
                key = (event.track_id, event.frame_index, event.event_type, event.severity)
                grouped.setdefault(key, []).append(event)

        combined = []
        for events in grouped.values():
            if len(events) == 1:
                combined.append(events[0])
                continue
            first = events[0]
            zone_ids = tuple(event.zone_id for event in events)
            zone_names = tuple(event.zone_names[0] for event in events)
            explanation = "; ".join(
                f"{event.zone_names[0]}: {event.explanation}" for event in events
            )
            combined.append(replace(first, zone_id=zone_ids[0], zone_ids=zone_ids,
                                    zone_names=zone_names, explanation=explanation))
        return combined
