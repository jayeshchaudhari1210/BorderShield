from dataclasses import replace

import numpy as np
import pytest

from bordershield.assessment import IntrusionEngine, MultiZoneIntrusionEngine
from bordershield.geometry import Zone, box_sample_points, load_zones
from bordershield.records import DEFAULT_CLASS_NAMES, Frame, Settings, Track


def frame(time, width=100, height=100):
    return Frame(round(time * 10), time, "test", np.zeros((height, width, 3), np.uint8))


def person(x, tid=1):
    return Track(tid, 0.9, (x - 2, 10, x + 2, 60))


@pytest.mark.parametrize("vertices", [[], [(0, 0), (1, 1)],
    [(0, 0), (1, 0), (0, 0)], [(0, 0), (0.5, 0), (1, 0)],
    [(0, 0), (1, 1), (1, 0), (0, 1)], [(0, 0), (2, 0), (1, 1)],
    [(0, 0), (float('nan'), 0), (1, 1)],
    [(0, 0), (1, 0), (0.5, 0), (1, 1), (0, 1)]])
def test_invalid_polygon(vertices):
    with pytest.raises(ValueError):
        Zone(tuple(vertices))


def test_concave_polygon_roundtrip(tmp_path):
    zone = Zone(((0, 0), (1, 0), (1, 1), (0.5, 0.5), (0, 1)))
    assert zone.classify((0.5, 0.25), 100, 100, 0) == "inside"
    assert zone.classify((0.5, 0.9), 100, 100, 0) == "outside"
    path = tmp_path / "zone.json"
    zone.save(path)
    assert Zone.load(path) == zone


def test_load_zones_accepts_legacy_and_named_zone_envelopes(tmp_path, zone):
    legacy = tmp_path / "legacy.json"
    zone.save(legacy)
    assert load_zones(legacy) == (zone,)

    multi = tmp_path / "multi.json"
    second = Zone(zone.vertices, "zone-2", "Gate 2")
    multi.write_text(__import__("json").dumps({"zones": [
        zone.to_dict(), second.to_dict(),
    ]}))
    assert load_zones(multi) == (zone, second)


@pytest.mark.parametrize("width,height", [(100, 100), (1000, 500), (500, 1000)])
def test_scaled_boundary(zone, width, height):
    assert zone.classify((0.5, 0.6), width, height, .005) == "boundary"
    assert zone.classify((0.7, 0.6), width, height, .005) == "inside"
    assert zone.classify((0.3, 0.6), width, height, .005) == "outside"


def test_entry_exit_reentry_and_initial_presence(zone):
    engine = IntrusionEngine("session", zone)
    assert not engine.update(frame(0), [person(60)])
    assert not engine.update(frame(.1), [person(60)])
    assert not engine.update(frame(.2), [person(40)])
    events = engine.update(frame(.3), [person(60)])
    assert len(events) == 1
    assert events[0].position == (.6, .6)
    assert not engine.update(frame(.4), [person(70)])
    engine.update(frame(.5), [person(40)])
    assert len(engine.update(frame(.6), [person(60)])) == 1


def test_multi_zone_engine_deduplicates_same_frame_overlap(zone):
    overlapping = Zone(zone.vertices, "yard", "Yard")
    gate = Zone(zone.vertices, "gate", "Gate")
    engine = MultiZoneIntrusionEngine("session", (overlapping, gate))
    assert not engine.update(frame(0), [person(40)])
    events = engine.update(frame(.1), [person(60)])
    assert len(events) == 1
    assert events[0].zone_id == "yard"
    assert events[0].zone_ids == ("yard", "gate")
    assert events[0].zone_names == ("Yard", "Gate")


def test_multi_zone_engine_keeps_entry_history_independent():
    left = Zone(((.3, .1), (.5, .1), (.5, .9), (.3, .9)), "left", "Left")
    right = Zone(((.5, .1), (.7, .1), (.7, .9), (.5, .9)), "right", "Right")
    engine = MultiZoneIntrusionEngine("session", (left, right))
    engine.update(frame(0), [person(20)])
    first = engine.update(frame(.1), [person(40)])
    assert [event.zone_ids for event in first] == [("left",)]
    second = engine.update(frame(.2), [person(60)])
    assert [event.zone_ids for event in second] == [("right",)]


def test_five_box_sample_points():
    assert box_sample_points((10, 20, 30, 60), 100, 200) == (
        (0.1, 0.1), (0.3, 0.1), (0.1, 0.3), (0.3, 0.3), (0.2, 0.2),
    )


def test_dwell_escalates_once_at_each_threshold(zone):
    engine = IntrusionEngine("session", zone)
    assert not engine.update(frame(0), [person(40)])
    entry = engine.update(frame(0.1), [person(60)])
    assert len(entry) == 1 and entry[0].severity == "LOW"
    for time in (1, 2, 3, 4, 5):
        assert not engine.update(frame(time), [person(60)])
    assert not engine.update(frame(5.099), [person(60)])
    medium = engine.update(frame(5.101), [person(60)])
    assert len(medium) == 1 and medium[0].severity == "MEDIUM"
    assert medium[0].event_type == "loitering"
    for time in range(6, 15):
        assert not engine.update(frame(time), [person(60)])
    assert not engine.update(frame(15.099), [person(60)])
    high = engine.update(frame(15.101), [person(60)])
    assert len(high) == 1 and high[0].severity == "HIGH"
    assert high[0].event_type == "sustained_intrusion"
    assert not engine.update(frame(16), [person(60)])


def test_third_entry_escalates_but_dog_stays_low(zone):
    engine = IntrusionEngine("session", zone)
    engine.update(frame(0), [person(40)])
    assert engine.update(frame(0.1), [person(60)])[0].severity == "LOW"
    engine.update(frame(0.2), [person(40)])
    assert engine.update(frame(0.3), [person(60)])[0].severity == "LOW"
    engine.update(frame(0.4), [person(40)])
    repeated = engine.update(frame(0.5), [person(60)])
    assert len(repeated) == 1
    assert repeated[0].severity == "HIGH"
    assert repeated[0].event_type == "repeated_entry"

    animal_engine = IntrusionEngine("animal-session", zone)
    dog_outside = Track(1, 0.9, (38, 10, 42, 60), class_id=16, class_name="dog")
    dog_inside = Track(1, 0.9, (58, 10, 62, 60), class_id=16, class_name="dog")
    assert not animal_engine.update(frame(0), [dog_outside])
    animal_entry = animal_engine.update(frame(0.1), [dog_inside])
    assert len(animal_entry) == 1 and animal_entry[0].severity == "LOW"
    assert not animal_engine.update(frame(20.1), [dog_inside])


def test_boundary_observations_do_not_accumulate_dwell(zone):
    engine = IntrusionEngine("session", zone)
    engine.update(frame(0), [person(40)])
    assert engine.update(frame(0.1), [person(60)])[0].severity == "LOW"
    for time in (1, 2, 3, 4, 5, 6):
        assert not engine.update(frame(time), [person(50)])


def test_settings_normalize_selected_classes_and_device():
    settings = Settings("clip.avi", "local.pt", class_names=[" Person ", "dog"], device="auto")
    assert settings.class_names == ("Person", "dog")
    assert settings.device == "auto"
    assert DEFAULT_CLASS_NAMES == ("person", "car", "motorcycle", "bus", "truck", "dog")


def test_boundary_jitter_and_expiry(zone):
    engine = IntrusionEngine("session", zone)
    engine.update(frame(0), [person(40)])
    assert not engine.update(frame(.1), [person(50)])
    assert not engine.update(frame(.2), [person(49.9)])
    assert len(engine.update(frame(.3), [person(60)])) == 1
    engine.update(frame(.4), [person(40)])
    assert not engine.update(frame(1.5), [person(60)])


def test_prolonged_boundary_clears_history(zone):
    engine = IntrusionEngine("session", zone)
    engine.update(frame(0), [person(40)])
    for t in [.2, .5, .9, 1.1]:
        assert not engine.update(frame(t), [person(50)])
    assert not engine.update(frame(1.2), [person(60)])


def test_missing_frames_multiple_people_reset(zone):
    engine = IntrusionEngine("session", zone)
    engine.update(frame(0), [person(40), person(40, 2)])
    engine.update(frame(.1), [])
    assert len(engine.update(frame(.2), [person(60), person(60, 2)])) == 2
    engine.reset()
    assert not engine.update(frame(0), [person(60)])
    with pytest.raises(ValueError):
        engine.update(frame(-1), [])


@pytest.mark.parametrize("kwargs", [{"confidence":float('nan')}, {"track_expiry":0},
    {"boundary_margin":float('inf')}, {"fps_override":0}, {"max_frames":0}, {"image_size":100},
    {"recovery_seconds":-1}, {"recovery_seconds":float('nan')}, {"recovery_speed":0},
    {"recovery_distance":float('inf')}, {"cpu_threads":0}, {"cpu_threads":33},
    {"cpu_threads":1.5}, {"cpu_threads":True}])
def test_settings_reject_invalid(kwargs):
    with pytest.raises(ValueError):
        Settings("clip.avi", "local.pt", **kwargs)
