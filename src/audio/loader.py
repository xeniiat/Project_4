"""Загрузка аудиофайла и преобразование его в numpy-массив.

Модуль проверяет технические требования к аудиофайлу
и загружает его в память.
"""

import logging
from pathlib import Path

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]
from tinytag import TinyTag, TinyTagException

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = frozenset({'.mp3', '.wav'})

MAX_FILE_SIZE = 200 * 1024 * 1024  # 200 МиБ
MAX_DURATION_SECONDS = 120 * 60  # 120 минут
MIN_SAMPLE_RATE = 44_100  # Гц
SUPPORTED_CHANNELS = frozenset({1, 2})


class AudioLoadError(Exception):
    """Базовое исключение при ошибке загрузки файла."""


class AudioFileNotFoundError(AudioLoadError):
    """Файл не найден."""


class UnsupportedFormatError(AudioLoadError):
    """Формат файла не поддерживается."""


class InvalidAudioError(AudioLoadError):
    """Аудиофайл не соответствует техническим требованиям."""


class AudioData:
    """Загруженное аудио.

    Attributes:
        samples: массив float32 формы (frames, channels).
        sample_rate: частота дискретизации в Гц.
        path: путь к исходному файлу.
    """

    __slots__ = ('path', 'sample_rate', 'samples')

    def __init__(
        self,
        samples: np.ndarray,
        sample_rate: int,
        path: Path,
    ) -> None:
        """Инициализация параметров заруженного аудио."""
        self.samples = samples
        self.sample_rate = sample_rate
        self.path = path

    def __repr__(self) -> str:
        """Возвращает объект AudioData строковом представлении."""
        return (
            f'AudioData(samples=<ndarray shape={self.samples.shape}>, '
            f'sample_rate={self.sample_rate!r}, path={self.path!r})'
        )


class AudioLoader:
    """Проверяет требования к аудиофайлу и загружает его."""

    def load(self, path: str | Path) -> AudioData:
        """Проверяет и загружает аудиофайл.

        Проверки размера и длительности выполняются до декодирования.

        Raises:
            AudioFileNotFoundError: файл не найден.
            UnsupportedFormatError: формат не поддерживается.
            InvalidAudioError: файл нарушает технические требования
                или повреждён.
        """
        path = Path(path)

        # Предварительные проверки до загрузки аудиоданных.
        self._validate_file(path)
        self._check_duration(path)

        # Декодирование выполняется только после успешных проверок.
        try:
            samples, sample_rate = sf.read(
                path,
                dtype='float32',
                always_2d=True,
            )
        except (sf.SoundFileError, OSError) as exc:
            logger.error(
                'Не удалось прочитать аудиофайл %s: %s',
                path.name,
                exc,
            )
            raise InvalidAudioError(
                f'Файл повреждён или не содержит корректных аудиоданных: {path.name}'
            ) from exc

        # Проверки характеристик после декодирования.
        self._validate_audio_data(
            samples=samples,
            sample_rate=sample_rate,
            filename=path.name,
        )

        logger.info('Файл успешно загружен: %s', path.name)

        return AudioData(samples, sample_rate, path)

    @staticmethod
    def _validate_file(path: Path) -> None:
        """Проверяет существование, формат и размер файла."""
        if not path.is_file():
            raise AudioFileNotFoundError(f'Файл не найден: {path}')

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise UnsupportedFormatError(
                f'Формат {path.suffix!r} не поддерживается. '
                f'Доступные: {", ".join(sorted(SUPPORTED_EXTENSIONS))}'
            )

        file_size = path.stat().st_size

        if file_size > MAX_FILE_SIZE:
            raise InvalidAudioError(
                f'Размер файла ({file_size} байт) превышает допустимые 200 МиБ.'
            )

    @staticmethod
    def _check_duration(path: Path) -> None:
        """Проверяет длительность аудиофайла через TinyTag."""
        try:
            tag = TinyTag.get(str(path))
        except (TinyTagException, OSError) as exc:
            logger.error(
                'Не удалось прочитать метаданные файла %s: %s',
                path.name,
                exc,
            )
            raise InvalidAudioError(
                f'Не удалось прочитать аудиофайл: {path.name}'
            ) from exc

        if tag.duration is None or tag.duration <= 0:
            raise InvalidAudioError(
                f'Не удалось определить длительность файла: {path.name}'
            )

        if tag.duration > MAX_DURATION_SECONDS:
            raise InvalidAudioError(
                f'Длительность файла ({tag.duration:.2f} сек.) '
                'превышает допустимые 120 минут.'
            )

    @staticmethod
    def _validate_audio_data(
        samples: np.ndarray,
        sample_rate: int,
        filename: str,
    ) -> None:
        """Проверяет частоту дискретизации и количество каналов."""
        if sample_rate < MIN_SAMPLE_RATE:
            raise InvalidAudioError(
                f'Частота дискретизации ({sample_rate} Гц) ниже '
                f'допустимых {MIN_SAMPLE_RATE} Гц: {filename}'
            )

        if samples.ndim != 2 or samples.shape[0] == 0:
            raise InvalidAudioError(
                f'Файл не содержит корректных аудиоданных: {filename}'
            )

        channels = samples.shape[1]

        if channels not in SUPPORTED_CHANNELS:
            raise InvalidAudioError(
                f'Количество каналов ({channels}) не поддерживается. '
                f'Допустимо: 1 (моно) или 2 (стерео): {filename}'
            )
