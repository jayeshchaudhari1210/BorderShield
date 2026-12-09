import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from bordershield.cli import main
from bordershield.dataset_validation import validate_dataset
from bordershield.mot20 import prepare_mot20_dataset


SEQUENCES = ("MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05")


class SyntheticCapture:
    def __init__(self, _path):
        sequence_index = int(_path.split("MOT20-0")[-1][0])
        self.frames = [
            np.full((48, 64, 3), (sequence_index * 40 + frame * 15), dtype=np.uint8)
            for frame in (1, 2)
        ]
        self.position = 0
        self.released = False

    def isOpened(self):
        return True

    def get(self, property_id):
        return {
            cv2.CAP_PROP_FRAME_WIDTH: 64,
            cv2.CAP_PROP_FRAME_HEIGHT: 48,
            cv2.CAP_PROP_FRAME_COUNT: 2,
        }.get(property_id, 0)

    def read(self):
        if self.position >= len(self.frames):
            return False, None
        frame = self.frames[self.position]
        self.position += 1
        return True, frame

    def release(self):
        self.released = True


def _create_source(root: Path):
    (root / "videos").mkdir(parents=True)
    (root / "labels").mkdir()
    with zipfile.ZipFile(root / "labels" / "MOT20Labels.zip", "w") as archive:
        for sequence in SEQUENCES:
            archive.writestr(
                f"MOT20Labels/train/{sequence}/seqinfo.ini",
                "[Sequence]\nseqLength=2\nimWidth=128\nimHeight=96\n",
            )
            archive.writestr(
                f"MOT20Labels/train/{sequence}/gt/gt.txt",
                "1,1,20,16,24,48,1,1,1\n"
                "1,2,60,16,20,40,0,1,1\n"
                "1,3,40,16,20,40,1,7,1\n"
                "1,4,0,48,20,48,1,1,1\n",
            )
            (root / "videos" / f"{sequence}-raw.mp4").write_bytes(sequence.encode())


def test_prepare_mot20_converts_active_person_rows_and_keeps_sequence_splits(tmp_path, monkeypatch):
    source = tmp_path / "source"
    output = tmp_path / "dataset"
    _create_source(source)
    captures = []

    def create_capture(path):
        capture = SyntheticCapture(path)
        captures.append(capture)
        return capture

    monkeypatch.setattr(cv2, "VideoCapture", create_capture)
    report = prepare_mot20_dataset(
        source, output, frame_step=1,
        train_sequences=("MOT20-02",),
        val_sequences=("MOT20-01",),
        test_sequences=("MOT20-03",),
    )

    assert report["splits"]["train"]["images"] == 2
    assert report["splits"]["val"]["images"] == 2
    assert report["splits"]["test"]["images"] == 2
    assert report["splits"]["train"]["person_boxes"] == 2
    assert all(capture.released for capture in captures)
    labels = (output / "labels/train/MOT20-02/frame_000001.txt").read_text().splitlines()
    assert labels[0].split() == [
        "0", "0.25000000", "0.41666667", "0.18750000", "0.50000000",
    ]
    assert max(map(float, labels[1].split()[1:])) < 1
    assert (output / "labels/train/MOT20-02/frame_000002.txt").read_text() == ""
    assert validate_dataset(output / "data.yaml")["valid"] is True
    provenance = json.loads((output / "provenance.json").read_text())
    assert provenance["sequence_splits"]["test"] == ["MOT20-03"]
    assert set(provenance["source_sha256"]) == {
        "MOT20Labels.zip", "MOT20-01-raw.mp4", "MOT20-02-raw.mp4", "MOT20-03-raw.mp4",
    }


def test_prepare_mot20_rejects_reused_sequence_and_existing_output(tmp_path):
    source = tmp_path / "source"
    _create_source(source)
    with pytest.raises(ValueError, match="distinct"):
        prepare_mot20_dataset(
            source, tmp_path / "dataset", train_sequences=("MOT20-02",),
            val_sequences=("MOT20-02",), test_sequences=("MOT20-03",),
        )
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        prepare_mot20_dataset(source, existing)


def test_prepare_mot20_cli_registers_local_conversion_command(tmp_path, monkeypatch, capsys):
    source = tmp_path / "source"
    _create_source(source)
    monkeypatch.setattr(cv2, "VideoCapture", SyntheticCapture)
    assert main([
        "prepare-mot20", "--source-dir", str(source), "--output-dir", str(tmp_path / "dataset"),
        "--frame-step", "1",
    ]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["data_yaml"] == str(tmp_path / "dataset/data.yaml")


def test_prepare_mot20_rejects_invalid_frame_step(tmp_path):
    with pytest.raises(ValueError, match="positive integer"):
        prepare_mot20_dataset(tmp_path, tmp_path / "dataset", frame_step=0)
