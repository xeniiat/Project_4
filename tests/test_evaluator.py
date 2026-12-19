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


def _metadata(bitrate: float | None, channels: int) -> AudioMetadata:
    """Создаёт AudioMetadata с заданным битрейтом и количеством каналов.

    Остальные поля — произвольные значения, достаточные для создания
    объекта: AudioMetadata — это frozen dataclass без валидации,
    а QualityChecker.evaluate() читает только bitrate.
    """
    return AudioMetadata(
        file_size=1_000_000,
        duration=10.0,
        sample_rate=44100,
        bit_depth=16,
        channels=channels,
        bitrate=bitrate,
    )


@pytest.fixture
def checker() -> QualityChecker:
    """Возвращает свежий QualityChecker для каждого теста."""
    return QualityChecker()


def test_above_recommended_verdict_valid(checker: QualityChecker) -> None:
    """Основной сценарий: битрейт ≥ 192, соответственно, годен."""
    result = checker.evaluate(_metadata(320.0, channels=2))

    assert isinstance(result, QualityResult)
    assert result.verdict == 'годен'
    assert result.bitrate_status is True


def test_exactly_minimum_verdict_valid_with_notes(checker: QualityChecker) -> None:
    """Граница: ровно 40, соответственно, годен с замечаниями."""
    result = checker.evaluate(_metadata(float(MIN_BITRATE), channels=2))

    assert result.verdict == 'годен с замечаниями'
    assert result.bitrate_status is True


def test_bitrate_none_verdict_insufficient_data(checker: QualityChecker) -> None:
    """Обработка ошибки: bitrate = None, соответственно, недостаточно данных."""
    result = checker.evaluate(_metadata(None, channels=2))

    assert result.verdict == 'недостаточно данных'
    assert result.bitrate_status is None


def test_one_channel_is_mono(checker: QualityChecker) -> None:
    result = checker.evaluate(_metadata(320.0, channels=1))

    assert result.channels_status is True
    assert result.channels_message == "Моно: 1 канал."


def test_two_channels_are_stereo(checker: QualityChecker) -> None:
    result = checker.evaluate(_metadata(320.0, channels=2))

    assert result.channels_status is True
    assert result.channels_message == "Стерео: 2 канала."


def test_below_minimum_bitrate_is_invalid(checker: QualityChecker) -> None:
    result = checker.evaluate(
        _metadata(float(MIN_BITRATE - 1), channels=2)
    )

    assert result.bitrate_status is False
    assert result.channels_status is True
    assert result.verdict == 'не годен'


def test_unsupported_channels_are_invalid(checker: QualityChecker) -> None:
    result = checker.evaluate(_metadata(320.0, channels=3))

    assert result.bitrate_status is True
    assert result.channels_status is False
    assert result.verdict == 'не годен'


def test_invalid_bitrate_and_channels_are_invalid(
    checker: QualityChecker,
    ) -> None:
    result = checker.evaluate( _metadata(float(MIN_BITRATE - 1), channels=3))

    assert result.bitrate_status is False
    assert result.channels_status is False
    assert result.verdict == 'не годен'