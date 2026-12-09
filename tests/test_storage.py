import json
import sqlite3
from dataclasses import replace

import cv2
import numpy as np
import pytest

from bordershield.records import Event
from bordershield.storage import EventRepository, EvidenceManager


def event():
    return Event("session", .2, 1, "restricted", .9, (.6, .6), 2)


def repository(tmp_path):
    repo = EventRepository(tmp_path)
    repo.create_session("session", {"zone": "restricted"})
    return repo


def test_event_snapshot_restart_export(tmp_path):
    repo = repository(tmp_path)
    saved = EvidenceManager(repo).persist(event(), np.zeros((120, 160, 3), np.uint8))
    path = repo.evidence_path(saved.snapshot)
    assert cv2.imread(str(path)).shape == (120, 160, 3)
    reopened = EventRepository(tmp_path)
    rows = reopened.events("session")
    assert len(rows) == 1
    assert rows[0] == json.loads(json.dumps(saved.to_dict()))
    assert json.loads(reopened.export("session"))["events"] == rows
    assert reopened.events(event_ids=[]) == []
    assert json.loads(reopened.export(event_ids=[saved.event_id]))["events"] == rows
    with pytest.raises(FileExistsError):
        EvidenceManager(repo).persist(saved, np.zeros((120, 160, 3), np.uint8))
    assert path.is_file()
    with pytest.raises(sqlite3.IntegrityError):
        repo.insert(saved)
    assert len(repo.events()) == 1


def test_failed_snapshot_has_no_record(tmp_path, monkeypatch):
    repo = repository(tmp_path)
    monkeypatch.setattr(cv2, "imwrite", lambda *args: False)
    with pytest.raises(OSError):
        EvidenceManager(repo).persist(event(), np.zeros((120, 160, 3), np.uint8))
    assert repo.events() == []
    assert not list(tmp_path.rglob("*.jpg"))


def test_failed_insert_cleans_evidence(tmp_path, monkeypatch):
    repo = repository(tmp_path)
    def fail(*args):
        raise sqlite3.OperationalError("disk full")
    monkeypatch.setattr(repo, "insert", fail)
    with pytest.raises(sqlite3.OperationalError):
        EvidenceManager(repo).persist(event(), np.zeros((120, 160, 3), np.uint8))
    assert not list(tmp_path.rglob("*.jpg"))


def test_path_escape_and_session_state(tmp_path):
    repo = repository(tmp_path)
    with pytest.raises(ValueError):
        repo.evidence_path("../escape.jpg")
    repo.finish_session("session", "failed", {"last_error":"test"})
    saved = repo.sessions()[0]
    assert saved["state"] == "failed"
    assert saved["details"]["result"]["last_error"] == "test"


def test_session_name_and_findings_log_include_snapshot_metadata(tmp_path):
    repo = EventRepository(tmp_path)
    repo.create_session("session", {
        "session_name": "presentation.mp4",
        "settings": {"source": "/private/source/presentation.mp4"},
    })
    saved = EvidenceManager(repo).persist(event(), np.zeros((120, 160, 3), np.uint8))
    path = repo.write_session_findings_log("session")

    session = repo.sessions()[0]
    log = json.loads(path.read_text(encoding="utf-8"))
    assert session["session_name"] == "presentation.mp4"
    assert path == tmp_path / "sessions" / "session" / "findings.json"
    assert log["events"] == [json.loads(json.dumps(saved.to_dict()))]
    assert log["events"][0]["snapshot"] == saved.snapshot


def test_old_and_new_event_payloads_coexist_without_migration(tmp_path):
    repo = repository(tmp_path)
    old = replace(event(), schema_version=1)
    repo.insert(old)
    original_payload = old.to_dict()
    original_payload.pop("continuity")
    with repo.connect() as db:
        db.execute("UPDATE events SET payload=? WHERE event_id=?",
                   (json.dumps(original_payload), old.event_id))
    recovered = replace(event(), event_type="possible_zone_entry",
                        continuity={"method": "spatial_handoff", "previous_track_id": 7,
                                    "inferred": True, "confirmed_observations": 2})
    repo.insert(recovered)
    rows = {row["event_id"]: row for row in EventRepository(tmp_path).events()}
    assert rows[old.event_id] == json.loads(json.dumps(original_payload))
    assert rows[recovered.event_id]["schema_version"] == 3
    assert rows[recovered.event_id]["continuity"] == recovered.continuity
