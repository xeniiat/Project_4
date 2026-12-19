"""Юнит-тесты для src/quality/evaluator.py.

Три теста: основной сценарий (битрейт выше рекомендуемого),
граница минимального битрейта и обработка отсутствия данных.
"""

from __future__ import annotations

import pytest

from src.audio.metadata import AudioMetadata
from src.quality.evaluator import (
    MIN_BITRATE,
    QualityChecker,
    QualityResult,
)


def _metadata(bitrate: float | None) -> AudioMetadata:
    """Создаёт AudioMetadata с заданным битрейтом.

    Остальные поля — произвольные значения, достаточные для создания
    объекта: AudioMetadata — это frozen dataclass без валидации,
    а QualityChecker.evaluate() читает только bitrate.
    """
    return AudioMetadata(
        file_size=1_000_000,
        duration=10.0,
        sample_rate=44100,
        bit_depth=16,
        channels=2,
        bitrate=bitrate,
    )


@pytest.fixture
def checker() -> QualityChecker:
    """Возвращает свежий QualityChecker для каждого теста."""
    return QualityChecker()


def test_above_recommended_verdict_valid(checker: QualityChecker) -> None:
    """Основной сценарий: битрейт ≥ 192, соответственно, годен."""
    result = checker.evaluate(_metadata(320.0))

    assert isinstance(result, QualityResult)
    assert result.verdict == 'годен'
    assert result.bitrate_passed is True


def test_exactly_minimum_verdict_valid_with_notes(checker: QualityChecker) -> None:
    """Граница: ровно 40, соответственно, годен с замечаниями."""
    result = checker.evaluate(_metadata(float(MIN_BITRATE)))

    assert result.verdict == 'годен с замечаниями'
    assert result.bitrate_passed is True


def test_bitrate_none_verdict_insufficient_data(checker: QualityChecker) -> None:
    """Обработка ошибки: bitrate = None, соответственно, недостаточно данных."""
    result = checker.evaluate(_metadata(None))

    assert result.verdict == 'недостаточно данных'
    assert result.bitrate_passed is None