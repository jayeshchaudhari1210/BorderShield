from math import isfinite
import os
from pathlib import Path
from time import monotonic

from .records import Frame, Settings, Track, utc_now


class VideoInput:
    def __init__(self, source: str | int, fps_override: float | None = None):
        import cv2

        self.cv = cv2
        self.source = source
        self.camera = isinstance(source, int)
        self.fps_override = fps_override
        if not self.camera and not Path(source).is_file():
            raise FileNotFoundError(f"Video not found: {source}")
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            self.cap.release()
            raise OSError("Could not open video source")
        raw_fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps_override or (raw_fps if isfinite(raw_fps) and raw_fps > 0 else None)
        self.index, self.last_time, self.origin = 0, -1.0, monotonic()
        self.closed = False

    def read(self) -> Frame | None:
        ok, image = self.cap.read()
        if not ok:
            if self.camera:
                raise OSError("Camera disconnected or frame acquisition failed")
            if self.index == 0:
                raise OSError("Video contains no decodable frames")
            return None
        if self.camera:
            timestamp = monotonic() - self.origin
        elif self.fps_override is not None:
            timestamp = self.index / self.fps_override
        else:
            timestamp = self.cap.get(self.cv.CAP_PROP_POS_MSEC) / 1000
            if not isfinite(timestamp) or timestamp < 0 or timestamp <= self.last_time:
                if self.fps is None:
                    raise ValueError("Video has no usable timing; supply an FPS override")
                timestamp = self.index / self.fps
                if timestamp <= self.last_time:
                    timestamp = self.last_time + 1 / self.fps
        self.last_time = timestamp
        frame = Frame(self.index, timestamp, utc_now(), image)
        self.index += 1
        return frame

    def close(self):
        if not self.closed:
            self.cap.release()
            self.closed = True


class YoloTracker:
    def __init__(self, settings: Settings):
        weights = Path(settings.weights).expanduser().resolve()
        if not weights.is_file() or weights.suffix != ".pt":
            raise FileNotFoundError("Supply an existing local .pt model file; automatic downloads are disabled")
        os.environ["YOLO_AUTOINSTALL"] = "false"
        os.environ["YOLO_OFFLINE"] = "true"
        runtime = Path(settings.data_dir).resolve() / "runtime"
        runtime.mkdir(parents=True, exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = str(runtime)
        from ultralytics import YOLO

        self.settings = settings
        self.model = YOLO(str(weights))
        self.model.add_callback("on_predict_start", self._configure_cpu)
        names = self.model.names
        self.person_ids = [int(key) for key, value in names.items() if value == "person"]
        if not self.person_ids:
            raise ValueError("Selected model has no person class")

    def _configure_cpu(self, predictor):
        if predictor.device.type == "cpu":
            import torch

            # Device setup resets the library's thread count. Apply our budget
            # after setup, before warm-up/forward, without clearing caches per frame.
            if torch.get_num_threads() != self.settings.cpu_threads:
                torch.set_num_threads(self.settings.cpu_threads)

    def warmup(self, image):
        self.infer(image)
        self.reset()  # Warm-up observations must not become session track history.

    def infer(self, image) -> list[Track]:
        results = self.model.track(image, persist=True, tracker="bytetrack.yaml",
                                  classes=self.person_ids, conf=self.settings.confidence,
                                  imgsz=self.settings.image_size, device=self.settings.device,
                                  verbose=False)
        boxes = results[0].boxes
        if boxes is None or not boxes.is_track or boxes.id is None:
            return []
        return [Track(int(tid), float(confidence), tuple(map(float, box)))
                for tid, confidence, box in zip(boxes.id.cpu().tolist(),
                                               boxes.conf.cpu().tolist(), boxes.xyxy.cpu().tolist())]

    def reset(self):
        predictor = getattr(self.model, "predictor", None)
        for tracker in getattr(predictor, "trackers", []):
            tracker.reset()

    def close(self):
        self.reset()


def annotate(image, tracks: list[Track], zones, events):
    import cv2
    import numpy as np

    if not isinstance(zones, (tuple, list)):
        zones = (zones,)
    canvas = image.copy()
    height, width = canvas.shape[:2]
    colors = ((0, 200, 240), (240, 150, 40), (160, 90, 240), (60, 220, 100),
              (240, 80, 120), (80, 180, 240))
    for index, zone in enumerate(zones):
        color = colors[index % len(colors)]
        points = np.array([(round(x * (width - 1)), round(y * (height - 1)))
                           for x, y in zone.vertices], dtype=np.int32)
        cv2.polylines(canvas, [points], True, color, 2)
        x, y = points[0]
        cv2.putText(canvas, zone.zone_id[:32], (int(x), max(14, int(y) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, min(0.5, max(0.15, width / 500)),
                    color, 1, cv2.LINE_AA)
    event_ids = {event.track_id for event in events}
    occupied = []
    header_height = 0
    if events:
        event = events[-1]
        title = (f"POSSIBLE ENTRY: {event.zone_id} - INFERRED" if event.continuity
                 else f"ENTRY ALERT: {event.zone_id}")
        scale = min(0.6, max(0.15, (width - 16) / 650))
        (_, text_height), baseline = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        header_height = text_height + baseline + 12
        cv2.rectangle(canvas, (0, 0), (width - 1, header_height), (20, 20, 30), -1)
        cv2.putText(canvas, title, (6, text_height + 5), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (100, 130, 255), 1, cv2.LINE_AA)
    for track in tracks:
        x1, y1, x2, y2 = map(round, track.box)
        color = (40, 40, 240) if track.track_id in event_ids else (100, 220, 100)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"Person #{track.track_id} {track.confidence:.2f}"
        scale = min(0.5, max(0.15, width / 400))
        (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        label_width, label_height = text_width + 8, text_height + baseline + 8
        if label_width >= width or label_height >= height:
            continue
        left = max(0, min(x1, width - label_width - 1))
        candidates = [y1 - label_height, y2 + 2]
        candidates.extend(range(header_height + 2, height - label_height, label_height + 2))
        for top in candidates:
            rect = (left, top, left + label_width, top + label_height)
            if top <= header_height or top + label_height >= height:
                continue
            if any(rect[0] < r[2] and rect[2] > r[0] and rect[1] < r[3] and rect[3] > r[1]
                   for r in occupied):
                continue
            occupied.append(rect)
            cv2.rectangle(canvas, (left, top), (rect[2], rect[3]), (20, 20, 20), -1)
            cv2.putText(canvas, label, (left + 4, top + text_height + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
            break
    return canvas


class AnnotatedVideo:
    def __init__(self, path: Path, fps: float, image):
        import cv2

        self.shape = image.shape[:2]
        height, width = self.shape
        if width % 2 or height % 2:
            raise ValueError("MP4 output requires even frame dimensions; disable video output for this source")
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not self.writer.isOpened():
            self.writer.release()
            raise OSError("Could not open annotated-video encoder")

    def write(self, image):
        if image.shape[:2] != self.shape:
            raise ValueError("Source dimensions changed during processing")
        self.writer.write(image)

    def close(self):
        self.writer.release()
