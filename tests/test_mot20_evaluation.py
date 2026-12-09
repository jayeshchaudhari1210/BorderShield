import json

from bordershield.cli import main
from bordershield.mot20_evaluation import _person_class_id, detection_metrics


def test_detection_metrics_apply_one_to_one_matching_and_distractor_filtering():
    frame = {
        "persons": [
            {"box": (10, 10, 20, 30)},
            {"box": (40, 20, 55, 100)},
        ],
        "ignored": [(70, 0, 90, 30)],
        "predictions": [
            {"box": (10, 10, 20, 30), "score": 0.9},
            {"box": (10, 10, 20, 30), "score": 0.8},
            {"box": (40, 20, 55, 100), "score": 0.3},
            {"box": (70, 0, 90, 30), "score": 0.6},
            {"box": (95, 10, 110, 30), "score": 0.5},
        ],
    }

    metrics = detection_metrics([frame], confidence_threshold=0.35)

    assert metrics["ground_truth_persons"] == 2
    assert metrics["true_positives"] == 1
    assert metrics["false_positives"] == 2
    assert metrics["ignored_detections"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["precision"] == 1 / 3
    assert metrics["recall"] == 0.5
    assert metrics["person_recall_by_box_height_px"]["small_lt_32px"]["recall"] == 1.0
    assert metrics["confidence_sweep"]["0.10"]["recall"] == 1.0
    assert metrics["confidence_sweep"]["0.10"]["person_recall_by_box_height_px"]["large_ge_64px"]["recall"] == 1.0
    assert 0.7 < metrics["ap50"] < 1.0


def test_person_class_name_resolves_for_list_and_mapping():
    assert _person_class_id({0: "car", 4: "person"}) == 4
    assert _person_class_id(["car", "person"]) == 1


def test_mot20_evaluation_cli_is_registered(monkeypatch, tmp_path, capsys):
    seen = {}

    def fake_evaluation(*args):
        seen["args"] = args
        return {"split": "val"}

    monkeypatch.setattr("bordershield.mot20_evaluation.evaluate_mot20", fake_evaluation)
    assert main([
        "evaluate-mot20", "--source-dir", str(tmp_path / "source"),
        "--dataset-dir", str(tmp_path / "dataset"), "--weights", "model.pt",
        "--output", str(tmp_path / "metrics.json"),
    ]) == 0
    assert seen["args"][4] == "val"
    assert json.loads(capsys.readouterr().out) == {"split": "val"}
