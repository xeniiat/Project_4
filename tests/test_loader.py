from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.audio.loader import (
    AudioData,
    AudioFileNotFoundError,
    AudioLoader,
    CorruptedAudioError,
    LowBitrateError,
    UnsupportedFormatError,
)

@pytest.fixture
def loader() -> AudioLoader:
    return AudioLoader()


@pytest.fixture
def valid_wav(tmp_path: Path) -> Path:
    """Валидный стерео-WAV: 44.1 кГц, 2 с, PCM_16, битрейт выше рекомендуемого."""
    path = tmp_path / "valid.wav"
    sf.write(
        path,
        np.zeros((44100 * 2, 2), dtype=np.float32),
        44100,
        subtype="PCM_16",
    )
    return path


@pytest.fixture
def empty_wav(tmp_path: Path) -> Path:
    """Валидный WAV с нулем кадров."""
    path = tmp_path / "empty.wav"
    sf.write(
        path,
        np.zeros((0, 2), dtype=np.float32),
        44100,
        subtype="PCM_16",
    )
    return path


@pytest.fixture
def low_bitrate_wav(tmp_path: Path) -> Path:
    """WAV с битрейтом ниже MIN_BITRATE_KBPS."""
    path = tmp_path / "low.wav"
    sf.write(
        path,
        np.zeros((200, 1), dtype=np.float32),
        4000,
        subtype="PCM_U8",
    )
    return path


@pytest.fixture
def mid_bitrate_wav(tmp_path: Path) -> Path:
    """WAV с битрейтом между MIN и RECOMMENDED (40–192 Кбит/с)."""
    path = tmp_path / "mid.wav"
    sf.write(
        path,
        np.zeros((8000 * 10, 1), dtype=np.float32),
        8000,
        subtype="PCM_U8",
    )
    return path

def test_load_valid_wav_returns_audio_data(
    loader: AudioLoader,
    valid_wav: Path,
) -> None:
    audio = loader.load(valid_wav)

    assert isinstance(audio, AudioData)
    assert audio.path == valid_wav
    assert audio.sample_rate == 44100
    assert audio.samples.shape == (44100 * 2, 2)

def test_missing_file_raises(loader: AudioLoader, tmp_path: Path) -> None:
    with pytest.raises(AudioFileNotFoundError):
        loader.load(tmp_path / "nope.wav")

def test_unsupported_extension_raises(loader: AudioLoader, tmp_path: Path) -> None:
    path = tmp_path / "file.txt"
    path.write_text("not audio")
    with pytest.raises(UnsupportedFormatError):
        loader.load(path)

def test_corrupted_file_raises(loader: AudioLoader, tmp_path: Path) -> None:
    path = tmp_path / "broken.mp3"
    path.write_bytes(b"not a real mp3")
    with pytest.raises(CorruptedAudioError):
        loader.load(path)

def test_empty_audio_raises(loader: AudioLoader, empty_wav: Path) -> None:
    with pytest.raises(CorruptedAudioError):
        loader.load(empty_wav)

def test_low_bitrate_raises(loader: AudioLoader, low_bitrate_wav: Path) -> None:
    with pytest.raises(LowBitrateError):
        loader.load(low_bitrate_wav)

def test_low_recommended_bitrate_logs_warning(
    loader: AudioLoader,
    mid_bitrate_wav: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="src.audio.loader"):
        loader.load(mid_bitrate_wav)

    assert any("ниже рекомендуемого" in r.message for r in caplog.records)

def test_custom_supported_extensions(tmp_path: Path) -> None:
    loader = AudioLoader(supported_extensions={".flac"})
    path = tmp_path / "valid.wav"
    sf.write(path, np.zeros((44100, 1), dtype=np.float32), 44100, subtype="PCM_16")

    with pytest.raises(UnsupportedFormatError):
        loader.load(path)