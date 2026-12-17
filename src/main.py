"""Точка входа в анализатор.

В этом скрипте очка входа в анализатор аудиофайлов.
"""

# src/run_load.py

import logging
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from src.audio.loader import (
    MAX_FILE_SIZE,
    AudioFileNotFoundError,
    AudioLoader,
    AudioLoadError,
    UnsupportedFormatError,
)
from src.audio.metadata import MetadataExtractor
from src.audio.quality import QualityChecker

# ROOT_DIR = Path(__file__).resolve().parent
# audio = AudioLoader().load(ROOT_DIR / 'example.mp3')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

audio_loader = AudioLoader()
metadata_extractor = MetadataExtractor()
quality_checker = QualityChecker()


@app.get('/')
def root():
    """Проверка доступности API."""
    return {'message': 'Анализатор работает'}


@app.post('/analyze')
def analyze_audio(
    file: UploadFile = File(...),  # noqa: B008
):
    """Принимает аудиофайл и извлекает его метаданные."""
    filename = Path(file.filename or 'audio').name
    extension = Path(filename).suffix.lower()

    logger.info('Получен файл: %s', filename)

    try:
        # временная папку для загруженного файла.
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir) / f'uploaded{extension}'

            # Сохраняем файл частями.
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

            # Формируем ответ.
            response = {
                'file': filename,
                'metadata': {
                    'file_size': metadata.file_size,
                    'duration': round(metadata.duration, 2),
                    'sample_rate': metadata.sample_rate,
                    'channels': metadata.channels,
                    'bit_depth': metadata.bit_depth,
                    'bitrate': metadata.bitrate,
                },
                'quality': {
                    'verdict': quality.verdict,
                    'checks': {
                        'bitrate': {
                            'passed': quality.bitrate_passed,
                            'message': quality.bitrate_message,
                        },
                    },
                },
            }

            logger.info('Обработка файла завершена: %s', filename)

            return response

    except HTTPException:
        raise

    except UnsupportedFormatError as exc:
        raise HTTPException(
            status_code=415,
            detail=str(exc),
        ) from exc

    except AudioFileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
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
