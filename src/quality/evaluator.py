"""Оценка соответствия аудиофайла требованиям площадки.

Модуль принимает уже загруженное аудио, его метаданные и метрики громкости,
проверяет требования площадки и возвращает результат проверки.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from ..audio.loader import AudioData
from ..audio.metadata import AudioMetadata

logger = logging.getLogger(__name__)

PLATFORM_EXTENSIONS = frozenset(
    {'.mp3', '.mp4', '.mov', '.m4a', '.m4v', '.aac', '.flac'}
)
PLATFORM_MAX_FILE_SIZE = 200 * 1024 * 1024
PLATFORM_MAX_DURATION_SECONDS = 120 * 60
PLATFORM_MIN_SAMPLE_RATE = 44_100  # Гц
PLATFORM_SUPPORTED_CHANNELS = frozenset({1, 2})  # Моно или стерео
MIN_BITRATE_KBPS = 40
RECOMMENDED_BITRATE_KBPS = 192


@dataclass(frozen=True)
class Verdict:
    """Вердикт по результатам проверки.

    Attributes:
        status: «Файл соответствует требованиям» / «Файл соответствует
            требованиям с замечаниями» / «Файл не соответствует требованиям».
    """

    status: str

    @property
    def is_valid(self) -> bool:
        """Возвращает ``True``, если файл соответствует требованиям."""
        return self.status != 'Файл не соответствует требованиям'


class AudioEvaluator:
    """Проверяет аудио на соответствие требованиям площадки."""

    def evaluate(
        self,
        audio: AudioData,
        metadata: AudioMetadata,
    ) -> Verdict:
        """Оценивает аудиофайл по требованиям площадки.

        Args:
            audio: Загруженное аудио.
            metadata: Метаданные файла.

        Returns:
            Трансляция статуса.
        """
        if self._has_mandatory_violations(audio, metadata):
            status = 'Файл не соответствует требованиям'
        elif self._has_warnings(metadata):
            status = 'Файл соответствует требованиям с замечаниями'
        else:
            status = 'Файл соответствует требованиям'

        logger.info('Вердикт: %s', status)
        return Verdict(status=status)

    def _has_mandatory_violations(
        self,
        audio: AudioData,
        metadata: AudioMetadata,
    ) -> bool:
        """Возвращает ``True``, если есть обязательные нарушения."""
        if audio.path.suffix.lower() not in PLATFORM_EXTENSIONS:
            return True
        if metadata.file_size > PLATFORM_MAX_FILE_SIZE:
            return True
        if metadata.duration > PLATFORM_MAX_DURATION_SECONDS:
            return True
        if audio.sample_rate < PLATFORM_MIN_SAMPLE_RATE:
            return True
        if audio.samples.shape[1] not in PLATFORM_SUPPORTED_CHANNELS:
            return True

        bitrate = self._estimate_bitrate(metadata)
        return bitrate is not None and bitrate < MIN_BITRATE_KBPS

    @staticmethod
    def _estimate_bitrate(metadata: AudioMetadata) -> float | None:
        """Оценивает битрейт по размеру файла и длительности.

        Args:
            metadata: Метаданные аудиофайла.

        Returns:
            Битрейт в Кбит/с или ``None``, если длительность неизвестна.
        """
        if metadata.duration <= 0:
            return None
        return metadata.file_size * 8 / metadata.duration / 1000

    def _has_warnings(self, metadata: AudioMetadata) -> bool:
        """Возвращает ``True``, если есть замечания (битрейт 40–192)."""
        bitrate = self._estimate_bitrate(metadata)
        return (
            bitrate is not None
            and MIN_BITRATE_KBPS <= bitrate < RECOMMENDED_BITRATE_KBPS
        )
