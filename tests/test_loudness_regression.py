"""Регрессионный тест на обработку коротких аудиофайлов (< 400 мс)."""

from pathlib import Path

import numpy as np

from src.analysis.loudness import analyze_loudness
from src.audio.loader import AudioData


def test_short_audio_returns_none_integrated_lufs() -> None:
    """Проверяет, что для аудио короче 400 мс integrated_lufs возвращается как None."""
    # 0.1 с при 44,1 кГц заведомо короче 400 мс
    samples = np.zeros((4410, 1), dtype=np.float32)
    audio = AudioData(
        samples=samples,
        sample_rate=44100,
        path=Path("short.wav"),
    )

    result = analyze_loudness(audio)

    assert result.integrated_lufs is None
