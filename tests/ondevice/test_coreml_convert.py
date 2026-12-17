"""convert.py's checks before any conversion: the encoder windows and the output
directories. No model file needed."""

from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from ondevice.coreml.convert import DEFAULT_WINDOWS, FrameGrid, convert, window_frames


def _ref(hop: int = 160, pad_to: int | None = None, subsampling: int = 8):
    """The parts of a reference model the checks read."""
    preprocessor = {"sample_rate": 16000} | ({} if pad_to is None else {"pad_to": pad_to})
    config = OmegaConf.create(
        {"preprocessor": preprocessor, "encoder": {"subsampling_factor": subsampling}}
    )
    featurizer = SimpleNamespace(hop_length=hop)
    return SimpleNamespace(config=config, preprocessor=SimpleNamespace(featurizer=featurizer))


def test_windows_follow_the_models_frames():
    grid = FrameGrid.of(_ref())
    assert grid == FrameGrid(sample_rate=16000, hop=160, multiple=16)  # NeMo's pad_to 16
    assert window_frames(list(DEFAULT_WINDOWS), grid) == [512, 1008, 2000, 3008]
    # A coarser hop and padding to 32 frames.
    assert window_frames([10.0], FrameGrid.of(_ref(hop=320, pad_to=32))) == [512]


@pytest.mark.parametrize("windows", [[], [0.0, 10.0], [2.0]])
def test_windows_without_a_long_audio_chunk_are_refused(windows):
    with pytest.raises(ValueError):
        window_frames(windows, FrameGrid.of(_ref()))


def test_a_non_empty_model_directory_is_refused(tmp_path):
    target = tmp_path / "Haas-test-fp16"
    target.mkdir()
    (target / "encoder.mlmodelc").mkdir()  # from an earlier conversion
    with pytest.raises(FileExistsError, match="--overwrite"):
        convert(_ref(), "Haas-test", tmp_path, ["fp16"], [10.0])
    assert (target / "encoder.mlmodelc").is_dir()  # left as it is


def test_compiled_models_are_refused_off_macos(tmp_path, monkeypatch):
    monkeypatch.setattr("ondevice.coreml.convert.sys.platform", "linux")
    with pytest.raises(ValueError, match="macOS"):
        convert(_ref(), "Haas-test", tmp_path, ["fp16"], [10.0], compile_models=True)
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["", "..", "a/b"])
def test_a_model_name_that_is_a_path_is_refused(tmp_path, name):
    with pytest.raises(ValueError, match="plain name"):
        convert(_ref(), name, tmp_path, ["fp16"], [10.0])


def test_a_target_that_is_not_a_directory_is_refused(tmp_path):
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "Haas-test-fp16").symlink_to(tmp_path / "elsewhere")
    (tmp_path / "Haas-test-int8").write_text("")
    with pytest.raises(FileExistsError, match="not a directory"):
        convert(_ref(), "Haas-test", tmp_path, ["fp16", "int8"], [10.0], overwrite=True)
