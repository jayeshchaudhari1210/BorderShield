import json
from dataclasses import dataclass
from math import hypot, isfinite
from pathlib import Path

from .records import Point

MAX_VERTICES = 64
MAX_ZONE_BYTES = 64 * 1024
MAX_ZONES = 16


def box_sample_points(box: tuple[float, float, float, float],
                      width: int, height: int) -> tuple[Point, ...]:
    if width <= 0 or height <= 0:
        raise ValueError("Invalid image dimensions")
    x1, y1, x2, y2 = box
    return (
        (x1 / width, y1 / height),
        (x2 / width, y1 / height),
        (x1 / width, y2 / height),
        (x2 / width, y2 / height),
        ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height)),
    )


def cross(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def on_segment(a: Point, b: Point, p: Point) -> bool:
    return (abs(cross(a, b, p)) < 1e-12
            and min(a[0], b[0]) - 1e-12 <= p[0] <= max(a[0], b[0]) + 1e-12
            and min(a[1], b[1]) - 1e-12 <= p[1] <= max(a[1], b[1]) + 1e-12)


def intersects(a: Point, b: Point, c: Point, d: Point) -> bool:
    return ((cross(a, b, c) * cross(a, b, d) < 0
             and cross(c, d, a) * cross(c, d, b) < 0)
            or on_segment(a, b, c) or on_segment(a, b, d)
            or on_segment(c, d, a) or on_segment(c, d, b))


def distance(p: Point, a: Point, b: Point) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)))
    return hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


@dataclass(frozen=True)
class Zone:
    vertices: tuple[Point, ...]
    zone_id: str = "restricted"
    name: str = "Restricted zone"

    def __post_init__(self):
        if not isinstance(self.vertices, (tuple, list)) or not 3 <= len(self.vertices) <= MAX_VERTICES:
            raise ValueError(f"Zone must contain 3 to {MAX_VERTICES} vertices")
        for point in self.vertices:
            if not isinstance(point, (tuple, list)) or len(point) != 2:
                raise ValueError("Each zone vertex must contain two numeric coordinates")
            if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in point):
                raise ValueError("Zone coordinates must be numbers")
            if any(not 0 <= value <= 1 for value in point):
                raise ValueError("Zone coordinates must be finite values from 0 to 1")
        points = tuple(tuple(map(float, p)) for p in self.vertices)
        object.__setattr__(self, "vertices", points)
        if not isinstance(self.zone_id, str) or not self.zone_id.strip() or len(self.zone_id) > 128:
            raise ValueError("Zone identifier must be a nonempty string of at most 128 characters")
        if not isinstance(self.name, str) or not self.name.strip() or len(self.name) > 64:
            raise ValueError("Zone name must contain 1 to 64 characters")
        if len(points) < 3 or len(set(points)) != len(points):
            raise ValueError("Use at least three distinct vertices, without repeats")
        if any(len(p) != 2 or any(not isfinite(v) or not 0 <= v <= 1 for v in p) for p in points):
            raise ValueError("Zone coordinates must be finite values from 0 to 1")
        if abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in self.edges)) < 1e-10:
            raise ValueError("Zone must have nonzero area")
        n = len(points)
        for i, (a, b) in enumerate(self.edges):
            for j, (c, d) in enumerate(self.edges):
                if j > i and j != i + 1 and not (i == 0 and j == n - 1):
                    if intersects(a, b, c, d):
                        raise ValueError("Zone edges must not intersect")
            prev, nxt = points[(i - 1) % n], points[(i + 1) % n]
            if on_segment(prev, a, nxt) or on_segment(a, nxt, prev):
                raise ValueError("Adjacent zone edges must not overlap")

    @property
    def edges(self):
        return tuple(zip(self.vertices, self.vertices[1:] + self.vertices[:1]))

    def classify(self, p: Point, width: int, height: int, margin: float) -> str:
        if width <= 0 or height <= 0:
            raise ValueError("Invalid image dimensions")
        pixel = (p[0] * width, p[1] * height)
        for a, b in self.edges:
            if distance(pixel, (a[0] * width, a[1] * height),
                        (b[0] * width, b[1] * height)) <= margin * min(width, height) + 1e-9:
                return "boundary"
        inside = False
        for a, b in self.edges:
            if (a[1] > p[1]) != (b[1] > p[1]):
                if p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]:
                    inside = not inside
        return "inside" if inside else "outside"

    def to_dict(self) -> dict:
        return {"zone_id": self.zone_id, "name": self.name, "vertices": self.vertices}

    def save(self, path: str | Path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path):
        with Path(path).open("rb") as handle:
            content = handle.read(MAX_ZONE_BYTES + 1)
        if len(content) > MAX_ZONE_BYTES:
            raise ValueError("Zone JSON must not exceed 64 KiB")
        data = json.loads(content)
        if not isinstance(data, dict) or "vertices" not in data:
            raise ValueError("Zone JSON must be an object containing vertices")
        return cls(data["vertices"], data.get("zone_id", "restricted"),
                   data.get("name", "Restricted zone"))


def load_zones(path: str | Path) -> tuple[Zone, ...]:
    """Load the legacy one-zone object or the new multi-zone JSON envelope."""
    with Path(path).open("rb") as handle:
        content = handle.read(MAX_ZONE_BYTES + 1)
    if len(content) > MAX_ZONE_BYTES:
        raise ValueError("Zone JSON must not exceed 64 KiB")
    data = json.loads(content)
    if isinstance(data, dict) and "vertices" in data:
        zones = (Zone(data["vertices"], data.get("zone_id", "restricted"),
                      data.get("name", "Restricted zone")),)
    elif isinstance(data, dict) and isinstance(data.get("zones"), list):
        if not 1 <= len(data["zones"]) <= MAX_ZONES:
            raise ValueError(f"Zone configuration must contain 1 to {MAX_ZONES} zones")
        zones = tuple(Zone(item["vertices"], item.get("zone_id", f"zone-{i + 1}"),
                           item.get("name", f"Zone {i + 1}"))
                      for i, item in enumerate(data["zones"]) if isinstance(item, dict))
        if len(zones) != len(data["zones"]):
            raise ValueError("Each zone entry must be an object")
    else:
        raise ValueError("Zone JSON must be a zone object or an object containing a zones array")
    if len({zone.zone_id for zone in zones}) != len(zones):
        raise ValueError("Zone IDs must be unique")
    if len({zone.name.casefold() for zone in zones}) != len(zones):
        raise ValueError("Zone names must be unique")
    return zones
