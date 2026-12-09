import json
import sqlite3
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from .records import Event, utc_now


class EventRepository:
    """Short-lived connections allow the worker and UI to own their connections."""

    def __init__(self, data_dir: str | Path):
        self.root = Path(data_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.database = self.root / "events.sqlite3"
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY, created_at TEXT NOT NULL,
                    state TEXT NOT NULL, payload TEXT NOT NULL CHECK(json_valid(payload))
                );
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions,
                    created_at TEXT NOT NULL, source_time REAL NOT NULL,
                    event_type TEXT NOT NULL, zone_id TEXT NOT NULL, track_id INTEGER NOT NULL,
                    payload TEXT NOT NULL CHECK(json_valid(payload))
                );
                CREATE INDEX IF NOT EXISTS events_session_time ON events(session_id, source_time);
                CREATE INDEX IF NOT EXISTS events_created ON events(created_at);
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.database, timeout=5)
        try:
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db
        finally:
            db.close()

    def create_session(self, session_id: str, payload: dict):
        with self.connect() as db:
            db.execute("INSERT INTO sessions VALUES (?, ?, ?, ?)",
                       (session_id, utc_now(), "starting", json.dumps(payload, allow_nan=False)))

    def finish_session(self, session_id: str, state: str, status: dict):
        with self.connect() as db:
            row = db.execute("SELECT payload FROM sessions WHERE session_id=?", (session_id,)).fetchone()
            if row is None:
                raise ValueError("Unknown session")
            payload = json.loads(row[0])
            payload["result"] = status
            db.execute("UPDATE sessions SET state=?, payload=? WHERE session_id=?",
                       (state, json.dumps(payload, allow_nan=False), session_id))

    def insert(self, event: Event):
        with self.connect() as db:
            db.execute("INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                       (event.event_id, event.session_id, event.created_at, event.source_time,
                        event.event_type, event.zone_id, event.track_id,
                        json.dumps(event.to_dict(), allow_nan=False)))

    def sessions(self) -> list[dict]:
        with self.connect() as db:
            return [{"session_id": sid, "created_at": created, "state": state,
                     "details": json.loads(payload)} for sid, created, state, payload in
                    db.execute("SELECT * FROM sessions ORDER BY created_at DESC")]

    def events(self, session_id: str | None = None, limit: int | None = 100,
               event_ids: list[str] | None = None) -> list[dict]:
        query, parameters, conditions = "SELECT payload FROM events", [], []
        if session_id is not None:
            conditions.append("session_id=?")
            parameters.append(session_id)
        if event_ids is not None:
            if not event_ids:
                return []
            conditions.append("event_id IN (" + ",".join("?" for _ in event_ids) + ")")
            parameters.extend(event_ids)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY created_at DESC, source_time DESC, event_id DESC"
        if limit is not None:
            if limit < 1:
                raise ValueError("Limit must be positive")
            query += " LIMIT ?"
            parameters.append(limit)
        with self.connect() as db:
            return [json.loads(row[0]) for row in db.execute(query, parameters)]

    def export(self, session_id: str | None = None, event_ids: list[str] | None = None) -> str:
        return json.dumps({"schema_version": 1, "events": self.events(session_id, None, event_ids)}, indent=2)

    def evidence_path(self, relative: str) -> Path:
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Evidence path escapes the data directory")
        return path


class EvidenceManager:
    def __init__(self, repository: EventRepository):
        self.repository = repository

    def persist(self, event: Event, annotated_image) -> Event:
        import cv2

        relative = f"sessions/{event.session_id}/snapshots/{event.event_id}.jpg"
        destination = self.repository.evidence_path(relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".tmp.jpg")
        saved = replace(event, snapshot=relative)
        # Refuse replacement of existing evidence, even if an event is retried.
        if destination.exists():
            raise FileExistsError(f"Evidence already exists: {event.event_id}")
        moved = False
        try:
            if not cv2.imwrite(str(temporary), annotated_image):
                raise OSError("Could not encode event snapshot")
            temporary.replace(destination)
            moved = True
            self.repository.insert(saved)
        except Exception:
            temporary.unlink(missing_ok=True)
            if moved:
                destination.unlink(missing_ok=True)
            raise
        return saved
