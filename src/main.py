"""Точка входа в анализатор.

В этом скрипте очка входа в анализатор аудиофайлов.
"""

# src/run_load.py

import logging
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from src.audio.loader import (
    MAX_FILE_SIZE,
    AudioFileNotFoundError,
    AudioLoader,
    AudioLoadError,
    UnsupportedFormatError,
)
from src.audio.metadata import MetadataExtractor
from src.quality.evaluator import QualityChecker

# ROOT_DIR = Path(__file__).resolve().parent
# audio = AudioLoader().load(ROOT_DIR / 'example.mp3')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

audio_loader = AudioLoader()
metadata_extractor = MetadataExtractor()
quality_checker = QualityChecker()


# Pydantic-схемы ответов API
class AvailabilityResponse(BaseModel):
    """Ответ проверки доступности API."""

    message: str


class MetadataResponse(BaseModel):
    """Метаданные аудиофайла."""

    file_size: int
    duration: float
    sample_rate: int
    channels: int
    bit_depth: int | None
    bitrate: float | None


class QualityCheckResponse(BaseModel):
    """Результат отдельной проверки качества."""

    status: bool | None
    message: str


class QualityChecksResponse(BaseModel):
    """Результаты проверок качества."""

    bitrate: QualityCheckResponse
    channels: QualityCheckResponse


class QualityResponse(BaseModel):
    """Результат оценки качества аудиофайла."""

    verdict: str
    checks: QualityChecksResponse


class AnalyzeResponse(BaseModel):
    """Ответ API с результатами анализа аудиофайла."""

    file: str
    metadata: MetadataResponse
    quality: QualityResponse


@app.get('/', response_model=AvailabilityResponse)
def root() -> AvailabilityResponse:
    """Проверка доступности API."""
    return AvailabilityResponse(message='Анализатор работает')


@app.post('/analyze', response_model=AnalyzeResponse)
def analyze_audio(
    file: UploadFile = File(...),  # noqa: B008
) -> AnalyzeResponse:
    """Принимает аудиофайл и возвращает его метаданные и оценку качества."""
    filename = Path(file.filename or 'audio').name
    extension = Path(filename).suffix.lower()

    logger.info('Получен файл: %s', filename)

    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir) / f'uploaded{extension}'
            file_size = 0

            with temp_path.open('wb') as temp_file:
                while True:
                    chunk = file.file.read(1024 * 1024)

                    if not chunk:
                        break

                    file_size += len(chunk)

                    if file_size > MAX_FILE_SIZE:
                        raise HTTPException(
                            status_code=413,
                            detail='Размер файла превышает допустимые 200 МиБ.',
                        )
                    temp_file.write(chunk)

            logger.info(
                'Файл сохранён: %s (%s байт)',
                filename,
                file_size,
            )

            audio = audio_loader.load(temp_path)
            metadata = metadata_extractor.extract(audio)
            quality = quality_checker.evaluate(metadata)

            response = AnalyzeResponse(
                file=filename,
                metadata=MetadataResponse(
                    file_size=metadata.file_size,
                    duration=round(metadata.duration, 2),
                    sample_rate=metadata.sample_rate,
                    channels=metadata.channels,
                    bit_depth=metadata.bit_depth,
                    bitrate=metadata.bitrate,
                ),
                quality=QualityResponse(
                    verdict=quality.verdict,
                    checks=QualityChecksResponse(
                        bitrate=QualityCheckResponse(
                            status=quality.bitrate_status,
                            message=quality.bitrate_message,
                        ),
                        channels=QualityCheckResponse(
                            status=quality.channels_status,
                            message=quality.channels_message,
                        ),
                    ),
                ),
            )

            logger.info('Обработка файла завершена: %s', filename)
            return response

    except HTTPException:
        raise

    except AudioFileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except UnsupportedFormatError as exc:
        raise HTTPException(
            status_code=415,
            detail=str(exc),
        ) from exc

    except AudioLoadError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception(
            'Ошибка при обработке файла %s',
            filename,
        )
        raise HTTPException(
            status_code=500,
            detail='Внутренняя ошибка при обработке аудиофайла.',
        ) from exc
