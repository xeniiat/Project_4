"""
Извлечение метаданных аудиофайлов.
Модуль читает заголовочную информацию (размер, длительность, частоту
дискретизации, битность) из файла, который уже прошёл проверку
требований.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from tinytag import TinyTag

from .loader import AudioData, AudioLoadError

logger = logging.getLogger(__name__)

ALLOWED_CHANNELS = frozenset({1, 2})


class MetadataReadError(AudioLoadError):
    """Не удалось прочитать или разобрать метаданные аудиофайла."""


@dataclass(frozen=True)
class AudioMetadata:
    """Метаданные аудиофайла.

    Attributes:
        file_size: Размер файла в байтах.
        duration: Длительность в секундах.
        bit_depth: Битность; для сжатых форматов может быть ``None``,
        channels: Число аудиоканалов.
    """

    file_size: int
    duration: float
    bit_depth: Optional[int]
    channels: int


class TinyTagMetadataReader:
    """Читает метаданные через ``tinytag`` (MP3, FLAC, WAV, OGG)."""

    def read(self, audio: AudioData) -> AudioMetadata:
        """Читает параметры аудиофайла.

        Args:
            audio: Путь к аудиофайлу (уже проверенному).

        Returns:
            Заполненный объект ``AudioMetadata``.

        Raises:
            MetadataReadError: если файл не удаётся разобрать
        """
        path = audio.path

        try:
            tag = TinyTag.get(str(path))
        except Exception as exc:
            logger.error("Не удалось прочитать метаданные %s: %s", path, exc)
            raise MetadataReadError(f"Не удалось прочитать метаданные: {path}") from exc

        frames, channels = audio.samples.shape

        if channels not in ALLOWED_CHANNELS:
            logger.error(
                "Ожидается моно или стерео, получено каналов %s: %s",
                channels,
                path,
            )
            raise MetadataReadError(
                f"Ожидается моно или стерео, получено каналов {channels}: {path}"
            )

        return AudioMetadata(
            file_size=path.stat().st_size,
            duration=frames / audio.sample_rate,
            bit_depth=getattr(tag, "bitdepth", None),
            channels=channels,
        )


class MetadataExtractor:
    """Извлекает метаданные из уже загруженного аудиофайла."""

    def __init__(self, reader: TinyTagMetadataReader | None = None) -> None:
        self._reader = reader or TinyTagMetadataReader()

    def extract(self, audio: AudioData) -> AudioMetadata:
        """Извлекает метаданные аудиофайла.

        Args:
            audio: Уже загруженный и проверенный аудиофайл.

        Returns:
            Заполненный объект ``AudioMetadata``.

        Raises:
            MetadataReadError: если файл не удалось разобрать.
        """
        logger.info("Метаданные %s", audio.path)
        return self._reader.read(audio)
