"""Оценка соответствия аудиофайла требованиям качества."""

import logging
from dataclasses import dataclass

from src.audio.metadata import AudioMetadata

logger = logging.getLogger(__name__)

MIN_BITRATE = 40
RECOMMENDED_BITRATE = 192


@dataclass(frozen=True)
class QualityResult:
    """Результат оценки качества аудиофайла."""

    verdict: str
    bitrate_passed: bool | None
    bitrate_message: str


class QualityChecker:
    """Проверяет соответствие аудиофайла требованиям качества."""

    def evaluate(self, metadata: AudioMetadata) -> QualityResult:
        """Оценивает качество аудиофайла по его метаданным."""
        bitrate = metadata.bitrate

        if bitrate is None:
            logger.warning('Не удалось определить битрейт аудиофайла.')

            return QualityResult(
                verdict='недостаточно данных',
                bitrate_passed=None,
                bitrate_message='Не удалось определить битрейт файла.',
            )

        if bitrate < MIN_BITRATE:
            return QualityResult(
                verdict='не годен',
                bitrate_passed=False,
                bitrate_message=(
                    f'Битрейт {bitrate:.1f} Кбит/с ниже '
                    f'минимального значения - {MIN_BITRATE} Кбит/с.'
                ),
            )

        if bitrate < RECOMMENDED_BITRATE:
            return QualityResult(
                verdict='годен с замечаниями',
                bitrate_passed=True,
                bitrate_message=(
                    f'Битрейт {bitrate:.1f} Кбит/с соответствует '
                    f'минимальному значению {MIN_BITRATE} Кбит/с, '
                    f'но ниже рекомендуемых {RECOMMENDED_BITRATE} Кбит/с.'
                ),
            )

        return QualityResult(
            verdict='годен',
            bitrate_passed=True,
            bitrate_message=(
                f'Битрейт {bitrate:.1f} Кбит/с соответствует '
                f'рекомендуемому значению {RECOMMENDED_BITRATE} Кбит/с.'
            ),
        )
