import json

import pytest

from bordershield.app_settings import (
    default_settings,
    load_settings,
    save_settings,
    settings_path,
    validate_settings,
)


def test_settings_save_and_reload(tmp_path):
    values = default_settings()
    values.update({"device": "cuda", "confidence": 0.42, "repeat_entry_count": 4})

    saved_path = save_settings(tmp_path, values)
    reloaded, error = load_settings(tmp_path)

    assert saved_path == settings_path(tmp_path)
    assert reloaded["device"] == "cuda"
    assert reloaded["confidence"] == 0.42
    assert reloaded["repeat_entry_count"] == 4
    assert error is None


def test_invalid_saved_settings_fall_back_with_message(tmp_path):
    settings_path(tmp_path).write_text("{not json", encoding="utf-8")

    values, error = load_settings(tmp_path)

    assert values == default_settings()
    assert error and "Defaults are in use" in error


@pytest.mark.parametrize("change", [
    {"confidence": 0},
    {"image_size": 333},
    {"device": "tpu"},
    {"class_names": []},
    {"high_dwell_seconds": 1},
])
def test_invalid_settings_are_rejected(change):
    values = default_settings()
    values.update(change)
    with pytest.raises(ValueError, match="Invalid dashboard settings"):
        validate_settings(values)


def test_save_is_atomic_and_does_not_leave_temporary_files(tmp_path):
    save_settings(tmp_path, default_settings())
    assert json.loads(settings_path(tmp_path).read_text()) == default_settings()
    assert not list(tmp_path.glob(".app-settings-*.tmp"))
