"""Интеграционный тест для src/main.py."""

import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.main import app


@pytest.fixture
def client() -> TestClient:
    """Тестовый клиент FastAPI."""
    return TestClient(app)


def create_wav(path: Path) -> Path:
    """Стереофайл WAV в 1 секунду."""
    sample_rate = 44_100

    with wave.open(str(path), 'wb') as wav_file:
        wav_file.setnchannels(2)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b'\x00\x00\x00\x00' * sample_rate)

    return path


def test_analyze_audio_success(
    client: TestClient,
    tmp_path: Path,
) -> None:
    """Основной сценарий: анализ WAV и формирование отчёта."""
    audio_path = create_wav(tmp_path / 'sample.wav')

    with audio_path.open('rb') as audio_file:
        response = client.post(
            '/analyze',
            files={'file': ('sample.wav', audio_file, 'audio/wav')},
        )

    assert response.status_code == 200

    body = response.json()
    assert body['file'] == 'sample.wav'

    assert set(body['metadata']) == {
        'file_size',
        'duration',
        'sample_rate',
        'channels',
        'bit_depth',
        'bitrate',
    }
    assert body['metadata']['sample_rate'] == 44_100
    assert body['metadata']['channels'] == 2

    assert body['quality']['verdict'] in {
        'годен',
        'годен с замечаниями',
        'не годен',
        'недостаточно данных',
    }
    assert set(body['quality']['checks']) == {'bitrate', 'channels'}
    assert isinstance(body['quality']['checks']['bitrate'], str)
    assert body['quality']['checks']['channels'] == 'Стерео: 2 канала.'

    assert set(body['loudness']) == {
        'integrated_lufs',
        'true_peak_dbtp',
        'sample_peak',
        'rms',
    }
    assert body['loudness']['sample_peak'] == 0.0
    assert body['loudness']['rms'] == 0.0

    assert body['status'] in {
        'Файл соответствует требованиям.',
        'Файл соответствует требованиям с замечаниями.',
        'Файл не соответствует требованиям.',
        'Недостаточно данных для оценки файла.',
    }


def test_analyze_without_file_returns_422(client: TestClient) -> None:
    """Обработка ошибки: запрос без аудио."""
    response = client.post('/analyze')

    assert response.status_code == 422
    assert 'detail' in response.json()


def test_analyze_unsupported_format_returns_415(client: TestClient) -> None:
    """Обработка ошибки: файлы с неподдерживаемыми расширениеми."""
    response = client.post(
        '/analyze',
        files={'file': ('notes.txt', b'not an audio file', 'text/plain')},
    )

    assert response.status_code == 415
    assert 'detail' in response.json()
    assert response.json()['status'] == 'Файл не соответствует требованиям.'