"""Загрузка аудиофайлов в numpy-массив.

Скрипт отвечает за загрузку файла, а также проверку требований платформы к файлу
(существование, формат, корректность данных, битрейт), по исполнении возвращает numpy-массив сэмплов.
"""

import logging
from pathlib import Path

import numpy as np
import soundfile as sf
from tinytag import TinyTag, TinyTagException

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = frozenset({'.mp3', '.wav'})  # убраны ".flac", ".ogg"

MAX_FILE_SIZE = 200 * 1024 * 1024  # 200 МБ
MAX_DURATION_SECONDS = 120 * 60  # 120 минут
# MIN_BITRATE_KBPS = 40
# RECOMMENDED_BITRATE_KBPS = 192


class AudioLoadError(Exception):
    """Базовое исключение при загрузке аудиофайлов."""


class AudioFileNotFoundError(AudioLoadError):
    """Файл не найден."""


class UnsupportedFormatError(AudioLoadError):
    """Формат файла не поддерживается."""


class CorruptedAudioError(AudioLoadError):
    """Файл повреждён или не содержит корректных аудиоданных."""


class FileTooLargeError(
    AudioLoadError
):  # убран class LowBitrateError, вместо него классы  AudioTooLongError и FileTooLargeError
    """Размер файла превышает максимально допустимый."""


class AudioTooLongError(AudioLoadError):
    """Длительность аудиофайла превышает максимально допустимую."""


class AudioData:
    """Загруженное аудио.

    Атрибуты:
        samples: массив float32 формы (frames, channels), значения в [-1, 1].
        sample_rate: частота дискретизации, Гц.
        path: путь к исходному файлу.
    """

    __slots__ = ('path', 'sample_rate', 'samples')

    def __init__(self, samples: np.ndarray, sample_rate: int, path: Path) -> None:
        """Инициализирует объект аудиоданных.

        Args:
        samples: Массив аудиосэмплов.
        sample_rate: Частота дискретизации.
        path: Путь к аудиофайлу.
        """
        self.samples = samples
        self.sample_rate = sample_rate
        self.path = path

    def __repr__(self) -> str:
        """Возвращает AudioData в строковом представлении."""
        return (
            f'AudioData(samples=<ndarray shape={self.samples.shape}>, '
            f'sample_rate={self.sample_rate!r}, path={self.path!r})'
        )


class AudioLoader:
    """Проверяет аудиофайл на соответствие требованиям и загружает его в память."""

    def __init__(
        self, supported_extensions: set[str] | frozenset[str] | None = None
    ) -> None:
        """Инициализирует загрузчик и настраивает допустимые расширения."""
        source = (
            SUPPORTED_EXTENSIONS
            if supported_extensions is None
            else supported_extensions
        )
        self._supported = frozenset(ext.lower() for ext in source)

    def load(self, path: str | Path) -> AudioData:
        """Проверяет и загружает файл.

        Поднимаются ошибки:
            AudioFileNotFoundError: файл не найден.
            UnsupportedFormatError: формат не поддерживается.
            CorruptedAudioError: файл повреждён или не содержит аудио.
            LowBitrateError: битрейт ниже минимально допустимого.
        """
        path = Path(path)
        self._validate(path)

        try:
            samples, sample_rate = sf.read(path, dtype='float32', always_2d=True)
        except sf.SoundFileError as exc:
            logger.error('Не удалось прочитать %s: %s', path.name, exc)
            raise CorruptedAudioError(
                f'Файл повреждён или не является аудио: {path.name}'
            ) from exc

        if sample_rate <= 0:
            logger.error(
                'Некорректная частота дискретизации (%s): %s', sample_rate, path.name
            )
            raise CorruptedAudioError(
                f'Некорректная частота дискретизации ({sample_rate}): {path.name}'
            )
        if samples.shape[0] == 0:
            logger.error('Файл не содержит аудиоданных: %s', path.name)
            raise CorruptedAudioError(f'Файл не содержит аудиоданных: {path.name}')

        logger.info('Файл загружен: %s', path.name)
        return AudioData(samples, sample_rate, path)

    def _validate(self, path: Path) -> None:
        if not path.is_file():
            logger.error('Файл не найден: %s', path)
            raise AudioFileNotFoundError(f'Файл не найден: {path}')
        if path.suffix.lower() not in self._supported:
            logger.error('Неподдерживаемый формат %r: %s', path.suffix, path.name)
            raise UnsupportedFormatError(
                f'Формат {path.suffix!r} не поддерживается. '
                f'Доступные: {", ".join(sorted(self._supported))}'
            )

        file_size = path.stat().st_size

        if file_size > MAX_FILE_SIZE:
            logger.error(
                'Размер файла %d байт превышает лимит %d байт: %s',
                file_size,
                MAX_FILE_SIZE,
                path.name,
            )
            raise FileTooLargeError(
                f'Размер файла превышает допустимые 200 МБ: {path.name}'
            )

    @staticmethod
    def _check_duration(path: Path) -> None:
        """Проверяет длительность файла через TinyTag."""
        try:
            tag = TinyTag.get(str(path))
        except (TinyTagException, OSError) as exc:
            logger.error(
                'Не удалось прочитать метаданные файла %s: %s',
                path.name,
                exc,
            )
            raise CorruptedAudioError(
                f'Не удалось прочитать метаданные файла: {path.name}'
            ) from exc

        if tag.duration is None or tag.duration <= 0:
            logger.error(
                'Не удалось определить длительность файла: %s',
                path.name,
            )
            raise CorruptedAudioError(
                f'Не удалось определить длительность файла: {path.name}'
            )

        if tag.duration > MAX_DURATION_SECONDS:
            logger.error(
                'Длительность %.2f сек. превышает лимит %d сек.: %s',
                tag.duration,
                MAX_DURATION_SECONDS,
                path.name,
            )
            raise AudioTooLongError(
                f'Длительность файла превышает 120 минут: {path.name}'
            )

        logger.info(
            'Длительность файла проверена: %.2f сек.',
            tag.duration,
        )
