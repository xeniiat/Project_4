"""Юнит-тесты для src/analysis/loudness.py.

Покрывают основной сценарий расчёта метрик, граничные случаи
(короткое аудио, тишина) и обработку некорректного ввода.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.analysis.loudness import (
    _calculate_short_term_lufs,
    analyze_loudness,
)
from src.audio.loader import AudioData


def _make_audio(samples: np.ndarray, sample_rate: int = 44100) -> AudioData:
    """Создаёт AudioData из массива сэмплов без реального файла."""
    return AudioData(samples=samples, sample_rate=sample_rate, path=Path("test.wav"))


def _sine(freq: float, duration: float, rate: int = 44100) -> np.ndarray:
    """Генерирует синусоиду заданной частоты и длительности."""
    t = np.linspace(0, duration, int(rate * duration), endpoint=False)
    return np.sin(2 * np.pi * freq * t).astype(np.float32)


def test_analyze_loudness_returns_expected_keys() -> None:
    """Основной сценарий: функция возвращает ровно пять ожидаемых ключей."""
    samples = np.stack([_sine(440, 2), _sine(440, 2)], axis=1)
    metrics = analyze_loudness(_make_audio(samples))
    assert set(metrics.keys()) == {
        "integrated_lufs",
        "short_term_lufs",
        "true_peak",
        "sample_peak",
        "rms",
    }


def test_sample_peak_and_rms_on_known_signal() -> None:
    """Основной сценарий: на синусоиде амплитуды 1 peak ≈ 1, rms ≈ 1/√2."""
    samples = np.stack([_sine(440, 1), _sine(440, 1)], axis=1)
    metrics = analyze_loudness(_make_audio(samples))
    assert metrics["sample_peak"] == pytest.approx(1.0, abs=0.01)
    assert metrics["rms"] == pytest.approx(1 / np.sqrt(2), abs=0.02)


def test_short_term_lufs_returns_values_for_long_audio() -> None:
    """Основной сценарий: на 10-секундном аудио short-term возвращает значения."""
    samples = np.stack([_sine(440, 10), _sine(440, 10)], axis=1)
    result = _calculate_short_term_lufs(samples, 44100)
    assert len(result) > 0


def test_short_term_lufs_empty_when_audio_shorter_than_window() -> None:
    """Граничный случай: аудио короче окна (3 с) — список пустой."""
    samples = np.stack([_sine(440, 2), _sine(440, 2)], axis=1)
    result = _calculate_short_term_lufs(samples, 44100)
    assert result == []


def test_short_term_lufs_none_on_silence() -> None:
    """Граничный случай: тишина — integrated_loudness даёт -inf, код ставит None."""
    samples = np.zeros((44100 * 10, 2), dtype=np.float32)
    result = _calculate_short_term_lufs(samples, 44100)
    assert len(result) > 0
    assert all(v is None for v in result)


def test_invalid_sample_rate_raises() -> None:
    """Обработка ошибки: sample_rate = 0 — некорректные данные."""
    samples = np.zeros((100, 2), dtype=np.float32)
    audio = AudioData(samples=samples, sample_rate=0, path=Path("x.wav"))
    with pytest.raises(ValueError):
        analyze_loudness(audio)


def test_empty_samples_raises() -> None:
    """Обработка ошибки: пустой массив сэмплов."""
    samples = np.zeros((0, 2), dtype=np.float32)
    audio = AudioData(samples=samples, sample_rate=44100, path=Path("x.wav"))
    with pytest.raises(ValueError):
        analyze_loudness(audio)


def test_non_finite_samples_raises() -> None:
    """Обработка ошибки: None в сэмплах."""
    samples = np.zeros((44100, 2), dtype=np.float32)
    samples[0, 0] = np.nan
    audio = AudioData(samples=samples, sample_rate=44100, path=Path("x.wav"))
    with pytest.raises(ValueError):
        analyze_loudness(audio)