from dataclasses import dataclass, replace
from math import hypot, isfinite

from .geometry import MAX_ZONES, Zone
from .records import Event, Frame, Point, Track


@dataclass
class TrackState:
    side: str | None
    definite_time: float
    seen_time: float
    point: Point
    size: Point
    velocity: Point = (0.0, 0.0)
    recovery: dict | None = None


class IntrusionEngine:
    """Session-local geometric continuity; never identity recognition.

    Unknown-ID associations must be unique in both directions and survive a
    second observation. Recovery is recorded as an inference in each event.
    """

    def __init__(self, session_id: str, zone: Zone, margin: float = 0.005, expiry: float = 1.0,
                 recovery_seconds: float = 3.0, recovery_speed: float = 0.75,
                 recovery_distance: float = 0.6):
        if (not all(isfinite(v) for v in (margin, expiry, recovery_seconds, recovery_speed, recovery_distance))
                or not 0 <= margin < .5 or expiry <= 0 or recovery_seconds < 0
                or recovery_speed <= 0 or recovery_distance <= 0):
            raise ValueError("Invalid continuity settings")
        self.session_id, self.zone = session_id, zone
        self.margin, self.expiry = margin, expiry
        self.recovery_seconds = recovery_seconds
        self.recovery_speed, self.recovery_distance = recovery_speed, recovery_distance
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

    def _event(self, frame: Frame, track: Track, point: Point, recovery: dict | None = None):
        event = Event(self.session_id, frame.source_time, track.track_id,
                      self.zone.zone_id, track.confidence, point, frame.index, continuity=recovery)
        if recovery:
            kind = "track ID change" if recovery["method"] == "spatial_handoff" else "observation gap"
            event = replace(event, event_type="possible_zone_entry",
                            explanation=f"Person entry inferred after {kind}; bounded geometric continuity confirmed by at least two observations.")
        return event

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
                                                "inferred": True})
        events = []
        for track in tracks:
            point, size = observed[track.track_id]
            side = self.zone.classify(point, width, height, self.margin)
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
                                                       now, point, size, velocity, recovery)
        return events


class MultiZoneIntrusionEngine:
    """Run independent entry-state machines for each configured zone."""

    def __init__(self, session_id: str, zones: tuple[Zone, ...] | list[Zone], margin: float = 0.005,
                 expiry: float = 1.0, recovery_seconds: float = 3.0,
                 recovery_speed: float = 0.75, recovery_distance: float = 0.6):
        if not 1 <= len(zones) <= MAX_ZONES or len({zone.zone_id for zone in zones}) != len(zones):
            raise ValueError(f"Configure 1 to {MAX_ZONES} zones with unique identifiers")
        self.engines = tuple(IntrusionEngine(session_id, zone, margin, expiry, recovery_seconds,
                                             recovery_speed, recovery_distance) for zone in zones)

    def reset(self):
        for engine in self.engines:
            engine.reset()

    def update(self, frame: Frame, tracks: list[Track]) -> list[Event]:
        events = []
        for engine in self.engines:
            events.extend(engine.update(frame, tracks))
        return events
