
"""Оценка соответствия аудиофайла требованиям качества."""

import logging
from dataclasses import dataclass

from src.audio.metadata import AudioMetadata

logger = logging.getLogger(__name__)

MIN_BITRATE = 40
RECOMMENDED_BITRATE = 192
SUPPORTED_CHANNELS = frozenset({1, 2})


@dataclass(frozen=True)
class QualityResult:
    """Результат оценки качества аудиофайла."""

    verdict: str
    bitrate_status: bool | None
    bitrate_message: str
    channels_status: bool
    channels_message: str


class QualityChecker:
    """Проверяет соответствие аудиофайла требованиям качества."""

    def evaluate(self, metadata: AudioMetadata) -> QualityResult:
        """Оценивает качество аудиофайла по его метаданным."""
        bitrate = metadata.bitrate
        channels = metadata.channels

        channels_status = channels in SUPPORTED_CHANNELS
        if channels == 1:
            channels_message = 'Моно: 1 канал.'
        elif channels == 2:
            channels_message = 'Стерео: 2 канала.'
        else:
            channels_message = (
                f'Количество каналов ({channels}) не поддерживается. '
                'Допустимо: 1 (моно) или 2 (стерео).'
            )

        if bitrate is None:
            logger.warning('Не удалось определить битрейт аудиофайла.')
            bitrate_status = None
            bitrate_message = 'Не удалось определить битрейт файла.'
        elif bitrate < MIN_BITRATE:
            bitrate_status = False
            bitrate_message = (
                f'Битрейт {bitrate:.1f} Кбит/с ниже '
                f'минимального значения - {MIN_BITRATE} Кбит/с.'
            )
        elif bitrate < RECOMMENDED_BITRATE:
            bitrate_status = True
            if bitrate == MIN_BITRATE:
                minimum_description = (
                    f'равен минимальному значению ({MIN_BITRATE} Кбит/с)'
                )
            else:
                minimum_description = (
                    f'выше минимального значения ({MIN_BITRATE} Кбит/с)'
                )

            bitrate_message = (
                f'Битрейт {bitrate:.1f} Кбит/с {minimum_description}, '
                f'но ниже рекомендуемых {RECOMMENDED_BITRATE} Кбит/с.'
            )
        else:
            bitrate_status = True
            bitrate_message = (
                f'Битрейт {bitrate:.1f} Кбит/с соответствует '
                f'рекомендуемому значению {RECOMMENDED_BITRATE} Кбит/с.'
            )

        if not channels_status or bitrate_status is False:
            verdict = 'не годен'
        elif bitrate_status is None:
            verdict = 'недостаточно данных'
        elif bitrate is not None and bitrate < RECOMMENDED_BITRATE:
            verdict = 'годен с замечаниями'
        else:
            verdict = 'годен'

        return QualityResult(
            verdict=verdict,
            bitrate_status=bitrate_status,
            bitrate_message=bitrate_message,
            channels_status=channels_status,
            channels_message=channels_message,
        )