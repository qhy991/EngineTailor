"""CPU regression checks for replay input and diagnostic-only comparison."""
import numpy as np
import pytest

from enginetailor.models.qwen3_tts.mlx.runtime import read_teacher
from enginetailor.models.qwen3_tts.gate_mlx import compare


def test_uint8_codec_normalizes_before_eos_append(tmp_path):
    path = tmp_path / "codec.npy"
    np.save(path, np.zeros((1, 3, 16), dtype=np.uint8))
    teacher = read_teacher(path)
    assert teacher.dtype == np.int32
    assert teacher.shape == (4, 16)
    assert np.all(teacher[:3] == 0)
    assert np.all(teacher[-1] == 2150)


@pytest.mark.parametrize("value", [np.zeros((3, 15), dtype=np.int32),
    np.zeros((3, 16), dtype=np.float32), np.full((3, 16), 2048, dtype=np.int32),
    np.array([[2150] * 16, [0] * 16], dtype=np.int32)])
def test_invalid_teacher_fails_closed(tmp_path, value):
    path = tmp_path / "codec.npy"
    np.save(path, value)
    with pytest.raises(ValueError):
        read_teacher(path)


def test_identical_artifacts_stay_diagnostic_and_controls_differ(tmp_path):
    for directory in (tmp_path / "a", tmp_path / "b"):
        directory.mkdir()
        for name in ("talker_logits", "predictor_logits"):
            np.save(directory / (name + ".npy"), np.eye(4, dtype=np.float32))
        np.save(directory / "waveform.npy", np.array([0.1, -0.3, 0.2], dtype=np.float32))
    report = compare(tmp_path / "a", tmp_path / "b")
    assert report["status"] == "diagnostic_only"
    assert report["audio_semantics"] == "unreviewed"
    assert report["metrics"]["predictor_logits"]["exact"]
    assert report["corruption_sensitivity"]["predictor_logits"]["top1_agreement"] == 0
    assert report["corruption_sensitivity"]["waveform"]["relative_l2"] == pytest.approx(2)
