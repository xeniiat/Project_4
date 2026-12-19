"""Юнит-тесты для src/audio/metadata.py.

Покрывают основной сценарий чтения метаданных, граничный случай с
отсутствующими полями tinytag и обработку ошибки чтения заголовка.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf
from tinytag import TinyTagException

from src.audio.loader import AudioData
from src.audio.metadata import (
    AudioMetadata,
    MetadataExtractor,
    MetadataReadError,
    TinyTagMetadataReader,
)


@pytest.fixture
def audio_with_file(tmp_path: Path) -> AudioData:
    """Создаёт AudioData с реальным WAV-файлом на 2 секунды (стерео, 44.1 кГц)."""
    path = tmp_path / "real.wav"
    sf.write(
        path,
        np.zeros((44100 * 2, 2), dtype=np.float32),
        44100,
        subtype="PCM_16",
    )
    samples = np.zeros((44100 * 2, 2), dtype=np.float32)
    return AudioData(samples=samples, sample_rate=44100, path=path)


def _fake_tag(bitdepth: int | None = 16, bitrate: float | None = None) -> MagicMock:
    """Возвращает мок-объект тега tinytag с заданной битностью."""
    tag = MagicMock()
    tag.bitdepth = bitdepth
    tag.bitrate = bitrate
    return tag


def test_read_returns_metadata(audio_with_file: AudioData) -> None:
    """Основной сценарий: чтение метаданных уже загруженного файла."""
    with patch(
        "src.audio.metadata.TinyTag.get",
        return_value=_fake_tag(bitdepth=24, bitrate=128.0),
    ):
        meta = TinyTagMetadataReader().read(audio_with_file)

    assert isinstance(meta, AudioMetadata)
    assert meta.file_size > 0
    assert meta.duration == pytest.approx(2.0)
    assert meta.channels == 2
    assert meta.bit_depth == 24
    assert meta.bitrate == 128


def test_extractor_delegates_to_reader(audio_with_file: AudioData) -> None:
    """MetadataExtractor.extract делегирует чтение в переданный reader."""
    fake_reader = MagicMock()
    fake_reader.read.return_value = MagicMock(spec=AudioMetadata)

    extractor = MetadataExtractor(reader=fake_reader)
    extractor.extract(audio_with_file)

    fake_reader.read.assert_called_once_with(audio_with_file)


def test_bitdepth_none_when_tinytag_does_not_report(
    audio_with_file: AudioData,
) -> None:
    """Граничный случай: tinytag не сообщает bitdepth — поле None."""
    with patch(
        "src.audio.metadata.TinyTag.get",
        return_value=_fake_tag(bitdepth=None),
    ):
        meta = TinyTagMetadataReader().read(audio_with_file)

    assert meta.bit_depth is None


def test_bitrate_none_when_tinytag_does_not_report(
    audio_with_file: AudioData,
) -> None:
    """Если tinytag не сообщает битрейт, поле остаётся None."""
    with patch(
        "src.audio.metadata.TinyTag.get",
        return_value=_fake_tag(bitrate=None),
    ):
        meta = TinyTagMetadataReader().read(audio_with_file)

    assert meta.bitrate is None


def test_tinytag_error_raises(audio_with_file: AudioData) -> None:
    """Обработка ошибки: tinytag не смог прочитать заголовок файла."""
    with patch(
        "src.audio.metadata.TinyTag.get",
        side_effect=TinyTagException("boom"),
    ):
        with pytest.raises(MetadataReadError):
            TinyTagMetadataReader().read(audio_with_file)