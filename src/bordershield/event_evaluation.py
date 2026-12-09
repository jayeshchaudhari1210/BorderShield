import csv
import json
from math import isfinite
from pathlib import Path

ENTRY_EVENT_TYPES = {
    "zone_entry", "possible_zone_entry", "repeated_entry", "possible_repeated_entry",
}


def _metric_row(truth: list[float], alerts: list[float], window: float, duration: float) -> dict:
    unmatched = sorted(truth)
    delays = []
    for alert in sorted(alerts):
        candidates = [(alert - entry, index) for index, entry in enumerate(unmatched)
                      if -1e-9 <= alert - entry <= window + 1e-9]
        if candidates:
            delay, index = min(candidates)
            delays.append(max(0.0, delay))
            unmatched.pop(index)
    true_positives = len(delays)
    false_positives = len(alerts) - true_positives
    false_negatives = len(unmatched)
    precision = true_positives / (true_positives + false_positives) if alerts else None
    recall = true_positives / (true_positives + false_negatives) if truth else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and precision + recall else None)
    return {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_alerts_per_hour": false_positives * 3600 / duration,
        "mean_alert_delay_seconds": sum(delays) / len(delays) if delays else None,
    }


def evaluate_events(truth_path: str | Path, events_path: str | Path,
                    duration_seconds: float, window_seconds: float = 0.5) -> dict:
    if not isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("Clip duration must be finite and positive")
    if not isfinite(window_seconds) or window_seconds < 0:
        raise ValueError("Matching window must be finite and nonnegative")
    with Path(truth_path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not {"zone_id", "entry_time_seconds"}.issubset(reader.fieldnames or ()):
            raise ValueError("Ground-truth CSV needs zone_id and entry_time_seconds columns")
        truth_rows = list(reader)
    with Path(events_path).open(encoding="utf-8") as handle:
        exported = json.load(handle)
    if not isinstance(exported, dict) or not isinstance(exported.get("events"), list):
        raise ValueError("Event export must be a JSON object containing an events array")

    truth: dict[str, list[float]] = {}
    for row in truth_rows:
        zone_id = row["zone_id"]
        try:
            timestamp = float(row["entry_time_seconds"])
        except (TypeError, ValueError) as exc:
            raise ValueError("Ground-truth event times must be numeric") from exc
        if not zone_id or not isfinite(timestamp) or not 0 <= timestamp <= duration_seconds:
            raise ValueError("Ground-truth rows need a zone ID and an in-range finite time")
        truth.setdefault(zone_id, []).append(timestamp)

    alerts: dict[str, list[float]] = {}
    for event in exported["events"]:
        if not isinstance(event, dict):
            raise ValueError("Each event must be an object")
        event_zones = event.get("zone_ids") or [event.get("zone_id")]
        if (not isinstance(event_zones, list) or not event_zones
                or any(not isinstance(zone_id, str) or not zone_id.strip()
                       for zone_id in event_zones)
                or len(set(event_zones)) != len(event_zones)):
            raise ValueError("Each event needs one or more unique zone IDs")
        try:
            timestamp = float(event["source_time"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Each event needs a numeric source_time") from exc
        if not isfinite(timestamp) or not 0 <= timestamp <= duration_seconds:
            raise ValueError("Event times must be finite and within the clip duration")
        event_type = event.get("event_type", "zone_entry")
        if not isinstance(event_type, str):
            raise ValueError("Event event_type must be a string")
        if event_type in ENTRY_EVENT_TYPES:
            for zone_id in event_zones:
                alerts.setdefault(zone_id, []).append(timestamp)

    zone_ids = sorted(truth.keys() | alerts.keys())
    by_zone = {
        zone_id: _metric_row(truth.get(zone_id, []), alerts.get(zone_id, []),
                             window_seconds, duration_seconds)
        for zone_id in zone_ids
    }
    true_positives = sum(row["true_positives"] for row in by_zone.values())
    false_positives = sum(row["false_positives"] for row in by_zone.values())
    false_negatives = sum(row["false_negatives"] for row in by_zone.values())
    precision = true_positives / (true_positives + false_positives) if alerts else None
    recall = true_positives / (true_positives + false_negatives) if truth else None
    delay_count = true_positives
    mean_delay = (
        sum(row["mean_alert_delay_seconds"] * row["true_positives"]
            for row in by_zone.values() if row["mean_alert_delay_seconds"] is not None) / delay_count
        if delay_count else None
    )
    summary = {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": (2 * precision * recall / (precision + recall)
               if precision is not None and recall is not None and precision + recall else None),
        "false_alerts_per_hour": false_positives * 3600 / duration_seconds,
        "mean_alert_delay_seconds": mean_delay,
    }
    return {
        "duration_seconds": duration_seconds,
        "matching_window_seconds": window_seconds,
        "ground_truth_entries": sum(map(len, truth.values())),
        "alerts": sum(map(len, alerts.values())),
        "summary": summary,
        "by_zone": by_zone,
        "limitations": [
            "Results measure only the supplied clip and manually labelled crossings.",
            "Alerts are matched by zone ID and source time; detection accuracy and identity are not measured.",
        ],
    }
