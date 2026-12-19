"""Юнит-тесты для src/audio/loader.py."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf

from src.audio.loader import (
    AudioData,
    AudioFileNotFoundError,
    AudioLoader,
    InvalidAudioError,
    MAX_FILE_SIZE,
    UnsupportedFormatError,
)


def _fake_tag() -> MagicMock:
    """Мок TinyTag с длительностью аудиофайла."""
    tag = MagicMock()
    tag.duration = 2.0
    return tag


@pytest.fixture
def loader() -> AudioLoader:
    """Загрузчик для теста."""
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


def test_load_valid_wav_returns_audio_data(
        loader: AudioLoader,
        valid_wav: Path,
) -> None:
    """Основной сценарий: валидный WAV загружается и возвращает AudioData."""
    with patch("src.audio.loader.TinyTag.get", return_value=_fake_tag()):
        audio = loader.load(valid_wav)

    assert isinstance(audio, AudioData)
    assert audio.path == valid_wav
    assert audio.sample_rate == 44100
    assert audio.samples.shape == (44100 * 2, 2)


def test_file_size_exactly_at_limit_passes(
    loader: AudioLoader,
    valid_wav: Path,
) -> None:
    """Граница: файл ровно 200 МБ должен проходить."""
    real_stat = valid_wav.stat()
    fake_stat = MagicMock()
    fake_stat.st_size = MAX_FILE_SIZE
    fake_stat.st_mode = real_stat.st_mode

    with patch.object(Path, "stat", return_value=fake_stat):
        with patch("src.audio.loader.TinyTag.get", return_value=_fake_tag()):
            audio = loader.load(valid_wav)

    assert isinstance(audio, AudioData)



def test_file_size_one_byte_over_limit_raises(
    loader: AudioLoader,
    valid_wav: Path,
) -> None:
    """Граница: файл на 1 байт больше 200 МБ должен отклоняться."""
    real_stat = valid_wav.stat()
    fake_stat = MagicMock()
    fake_stat.st_size = MAX_FILE_SIZE + 1
    fake_stat.st_mode = real_stat.st_mode

    with patch.object(Path, "stat", return_value=fake_stat):
        with pytest.raises(InvalidAudioError):
            loader.load(valid_wav)


def test_missing_file_raises(loader: AudioLoader, tmp_path: Path) -> None:
    """Обработка ошибки: файла не существует."""
    with pytest.raises(AudioFileNotFoundError):
        loader.load(tmp_path / "nope.wav")


def test_unsupported_extension_raises(loader: AudioLoader, tmp_path: Path) -> None:
    """Обработка ошибки: расширение не входит в поддерживаемый список."""
    path = tmp_path / "file.txt"
    path.write_text("not audio")
    with pytest.raises(UnsupportedFormatError):
        loader.load(path)


def test_corrupted_file_raises(loader: AudioLoader, tmp_path: Path) -> None:
    """Обработка ошибки: файл с аудио-расширением, но битым содержимым."""
    path = tmp_path / "broken.mp3"
    path.write_bytes(b"not a real mp3")
    with pytest.raises(InvalidAudioError):
        loader.load(path)


def test_empty_audio_raises(loader: AudioLoader, empty_wav: Path) -> None:
    """Обработка ошибки: валидный WAV, но без аудиоданных (0 кадров)."""
    with pytest.raises(InvalidAudioError):
        loader.load(empty_wav)


def test_zero_channels_are_rejected() -> None:
    """Обработка ошибки: 0 каналов."""
    samples = np.empty((1, 0), dtype=np.float32)

    with pytest.raises(InvalidAudioError):
        AudioLoader._validate_audio_data(
            samples=samples,
            sample_rate=44_100,
            filename='empty.wav',
        )