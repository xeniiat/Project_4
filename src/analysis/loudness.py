"""Модуль для расчёта метрик громкости аудиофайла."""

import logging

import numpy as np
import pyloudnorm as pyln  # type: ignore[import-untyped]
from pydantic import BaseModel
from scipy.signal import resample_poly  # type: ignore[import-untyped]

from ..audio.loader import AudioData

logger = logging.getLogger(__name__)


class LoudnessMetrics(BaseModel):
    """Метрики громкости аудиофайла."""

    integrated_lufs: float | None
    short_term_lufs: list[float | None]
    true_peak_dbtp: float | None
    sample_peak: float
    sample_peak_db: float | None
    rms: float


SHORT_TERM_WINDOW = 3  # Длина окна в секундах
SHORT_TERM_STEP = 1  # Шаг между окнами в секундах


def _calculate_short_term_lufs(
    samples: np.ndarray,
    sample_rate: int,
) -> list[float | None]:
    """Приближенно рассчитывает Short-term LUFS по 3-секундным окнам."""
    window_size = SHORT_TERM_WINDOW * sample_rate
    step = SHORT_TERM_STEP * sample_rate

    if len(samples) < window_size:
        return []

    meter = pyln.Meter(sample_rate)
    results = []

    for start in range(0, len(samples) - window_size + 1, step):
        window = samples[start : start + window_size]
        loudness = meter.integrated_loudness(window)

        results.append(float(loudness) if np.isfinite(loudness) else None)

    return results


def _amplitude_to_db(peak: float) -> float | None:
    """Переводит линейную амплитуду в децибелы (dB)."""
    return float(20 * np.log10(peak)) if peak > 0 else None


def analyze_loudness(audio: AudioData) -> LoudnessMetrics:
    """Рассчитывает основные метрики громкости аудиофайла.

    Args:
        audio: Объект с аудиосэмплами и частотой дискретизации.

    Returns:
        Объект LoudnessMetrics:
        - integrated_lufs: интегральная громкость записи;
        - short_term_lufs: приближенная оценка громкости на 3-секундных окнах;
        - true_peak_dbtp: оценка максимального пика с передискретизацией в dBTP;
        - sample_peak_db: максимальная амплитуда исходных сэмплов в dB;
        - rms: среднеквадратичная амплитуда.
    """
    logger.info('Начинаем анализ громкости: %s', audio.path.name)

    samples = np.asarray(audio.samples, dtype=np.float64)
    sample_rate = audio.sample_rate

    if sample_rate <= 0 or samples.ndim != 2 or samples.shape[0] == 0:
        raise ValueError('Некорректные аудиоданные.')

    if not np.all(np.isfinite(samples)):
        raise ValueError('Аудиоданные содержат некорректные значения.')

    # Integrated LUFS
    if len(samples) < sample_rate * 0.4:
        integrated_lufs = None
        logger.warning(
            'Аудиофайл слишком короткий для расчета Integrated LUFS (< 400 мс)'
        )
    else:
        meter = pyln.Meter(sample_rate)
        loudness = meter.integrated_loudness(samples)
        integrated_lufs = float(loudness) if np.isfinite(loudness) else None

    # Short-term LUFS
    short_term_lufs = _calculate_short_term_lufs(samples, sample_rate)

    # Sample Peak
    sample_peak_linear = float(np.max(np.abs(samples)))
    sample_peak_db = _amplitude_to_db(sample_peak_linear)

    # True Peak (передискретизация в 4 раза)
    oversampled = resample_poly(samples, 4, 1, axis=0)
    true_peak_linear = float(np.max(np.abs(oversampled)))
    true_peak_dbtp = _amplitude_to_db(true_peak_linear)

    # RMS
    rms = float(np.sqrt(np.mean(samples**2)))

    logger.info('Анализ громкости завершён: %s', audio.path.name)

    return LoudnessMetrics(
        integrated_lufs=integrated_lufs,
        short_term_lufs=short_term_lufs,
        true_peak_dbtp=true_peak_dbtp,
        sample_peak=sample_peak_linear,
        sample_peak_db=sample_peak_db,
        rms=rms,
    )
