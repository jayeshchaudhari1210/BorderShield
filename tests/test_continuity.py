import random

import pytest

from bordershield.assessment import IntrusionEngine
from bordershield.records import Track
from test_geometry_assessment import frame, person


def moving_outside(engine):
    engine.update(frame(0), [person(40)])
    engine.update(frame(.1), [person(42)])


def test_smooth_id_change_requires_confirmation_and_deduplicates(zone):
    engine = IntrusionEngine("session", zone)
    moving_outside(engine)
    assert not engine.update(frame(.2), [person(52, 2)])
    events = engine.update(frame(.3), [person(54, 2)])
    assert len(events) == 1
    event = events[0]
    assert event.track_id == 2 and event.continuity["previous_track_id"] == 1
    assert event.continuity["confirmed_observations"] == 2
    assert event.event_type == "possible_zone_entry"
    assert "inferred" in event.explanation
    assert not engine.update(frame(.4), [person(56, 2)])
    assert not engine.update(frame(.5), [person(40, 2)])
    assert len(engine.update(frame(.6), [person(60, 2)])) == 1


def test_known_id_gap_recovers_but_hard_timeout_does_not(zone):
    engine = IntrusionEngine("session", zone)
    engine.update(frame(0), [person(40)])
    assert not engine.update(frame(1.2), [person(60)])
    events = engine.update(frame(1.3), [person(60)])
    assert len(events) == 1
    assert events[0].continuity["method"] == "same_track_gap"
    engine.reset()
    engine.update(frame(0), [person(40)])
    assert not engine.update(frame(3.1), [person(60)])
    assert not engine.update(frame(3.2), [person(60)])


@pytest.mark.parametrize("reason", ["stationary", "visible", "size", "confidence", "distance", "backwards"])
def test_rejects_unsupported_handoffs(zone, reason):
    engine = IntrusionEngine("session", zone)
    if reason == "stationary":
        engine.update(frame(0), [person(42)])
        engine.update(frame(.1), [person(42)])
    elif reason == "backwards":
        engine.update(frame(0), [person(44)])
        engine.update(frame(.1), [person(42)])
    else:
        moving_outside(engine)
    for time in [.2, .3, .4]:
        x = 90 if reason == "distance" else 52
        observation = person(x, 2)
        if reason == "size":
            observation = Track(2, .9, (x - 15, 10, x + 15, 60))
        if reason == "confidence":
            observation = Track(2, .49, observation.box)
        tracks = [observation]
        if reason == "visible":
            tracks.append(person(42))
        assert not engine.update(frame(time), tracks)


@pytest.mark.parametrize("reverse", [False, True])
def test_ambiguous_many_to_one_and_one_to_many(zone, reverse):
    engine = IntrusionEngine("session", zone)
    engine.update(frame(0), [person(40), person(38, 2)])
    engine.update(frame(.1), [person(42), person(40, 2)])
    assert not engine.update(frame(.2), [person(52, 3)])
    assert not engine.update(frame(.3), [person(54, 3)])
    engine.reset()
    moving_outside(engine)
    tracks = [person(52, 2), person(53, 3)]
    if reverse:
        tracks.reverse()
    assert not engine.update(frame(.2), tracks)
    assert not engine.update(frame(.3), tracks)


def test_one_frame_ghost_cannot_steal_original_history(zone):
    engine = IntrusionEngine("session", zone)
    moving_outside(engine)
    assert not engine.update(frame(.2), [person(52, 2)])
    events = engine.update(frame(.3), [person(54)])
    assert len(events) == 1
    assert events[0].track_id == 1
    assert events[0].continuity is None


def test_second_candidate_cannot_claim_pending_history(zone):
    engine = IntrusionEngine("session", zone)
    moving_outside(engine)
    assert not engine.update(frame(.2), [person(52, 2)])
    assert not engine.update(frame(.3), [person(54, 3)])
    assert not engine.update(frame(.4), [person(56, 3)])


def test_boundary_ambiguity_and_session_reset_do_not_create_entries(zone):
    engine = IntrusionEngine("session", zone)
    moving_outside(engine)
    assert not engine.update(frame(.2), [person(50, 2)])
    for time in [.3, .7, 1.0, 1.3]:
        assert not engine.update(frame(time), [person(50, 2)])
    assert not engine.update(frame(1.4), [person(60, 2)])
    engine.reset()
    assert not engine.update(frame(0), [person(60, 3)])


def test_baseline_can_be_selected_and_duplicate_ids_rejected(zone):
    engine = IntrusionEngine("session", zone, recovery_seconds=0)
    moving_outside(engine)
    assert not engine.update(frame(.2), [person(52, 2)])
    assert not engine.update(frame(.3), [person(54, 2)])
    with pytest.raises(ValueError, match="duplicate"):
        engine.update(frame(.4), [person(40), person(60)])


@pytest.mark.parametrize("seed", range(20))
def test_varied_smooth_crossings_with_id_switch(zone, seed):
    rng = random.Random(seed)
    dt, switch = rng.uniform(.08, .15), rng.randint(10, 26)
    engine = IntrusionEngine("session", zone)
    events = []
    for index in range(35):
        x = 25 + index
        tid = 1 if index < switch else 2
        events.extend(engine.update(frame(index * dt), [person(x, tid)]))
    assert len(events) == 1
    assert 0 <= events[0].source_time - 27 * dt <= dt + 1e-9
