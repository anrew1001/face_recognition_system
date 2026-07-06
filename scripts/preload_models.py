#!/usr/bin/env python3
"""
InsightFace Models Preloader
Manually downloads and installs buffalo family models

Модели (доступные в v0.7):
- buffalo_sc: ~14MB (супер компактная, базовая точность)
- buffalo_s: ~122MB (быстрая, хорошая точность)
- buffalo_l: ~275MB (медленная, высокая точность)

Примечание: buffalo_m была удалена из v0.7 релиза
"""

import sys
import os
import argparse
import shutil
import zipfile
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import requests
from tqdm import tqdm

# Добавляем корневую директорию проекта в sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Model configurations
# Based on InsightFace v0.7 release: https://github.com/deepinsight/insightface/releases/tag/v0.7
MODELS = {
    'buffalo_sc': {
        'url': 'https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip',
        'size_mb': 14,
        'description': 'Super compact - fastest, basic accuracy'
    },
    'buffalo_s': {
        'url': 'https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip',
        'size_mb': 122,
        'description': 'Small - good balance of speed and accuracy'
    },
    'buffalo_l': {
        'url': 'https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip',
        'size_mb': 275,
        'description': 'Large - slowest, highest accuracy'
    }
}

# Installation directory
MODELS_DIR = Path.home() / '.insightface' / 'models'

# Log file
LOG_DIR = Path(__file__).parent.parent / 'data'
LOG_FILE = LOG_DIR / 'model_installation.log'

# Retry configuration
MAX_RETRIES = 3
CHUNK_SIZE = 8192


def log_message(message: str):
    """Записывает сообщение в лог и выводит на экран."""
    print(message)

    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, 'a', encoding='utf-8') as f:
            f.write(f"{message}\n")
    except Exception as e:
        print(f"Предупреждение: не удалось записать в лог: {e}")


def check_disk_space(required_mb: int) -> bool:
    """
    Проверяет доступное место на диске.

    Args:
        required_mb: Требуемое место в МБ

    Returns:
        True если места достаточно
    """
    try:
        stat = shutil.disk_usage(MODELS_DIR.parent)
        available_mb = stat.free / (1024 * 1024)

        # Требуем дополнительно 100MB для распаковки
        needed_mb = required_mb + 100

        if available_mb < needed_mb:
            log_message(f"  [ERROR] Недостаточно места на диске: доступно {available_mb:.1f} MB, требуется {needed_mb:.1f} MB")
            return False

        return True

    except Exception as e:
        log_message(f"  WARNING Не удалось проверить место на диске: {e}")
        return True  # Продолжаем попытку


def download_file(url: str, dest_path: Path, size_mb: int) -> bool:
    """
    Скачивает файл с прогресс-баром и поддержкой повторных попыток.

    Args:
        url: URL для скачивания
        dest_path: Путь для сохранения файла
        size_mb: Ожидаемый размер в МБ (для прогресс-бара)

    Returns:
        True если успешно
    """
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            log_message(f"  -> Попытка {attempt}/{MAX_RETRIES}...")

            # Создаем директорию если не существует
            dest_path.parent.mkdir(parents=True, exist_ok=True)

            # Скачиваем с прогресс-баром
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()

            total_size = int(response.headers.get('content-length', 0))

            with open(dest_path, 'wb') as f, tqdm(
                total=total_size,
                unit='B',
                unit_scale=True,
                unit_divisor=1024,
                desc=f"  Скачивание",
                ncols=80
            ) as pbar:
                for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))

            # Проверяем размер скачанного файла
            actual_size = dest_path.stat().st_size
            if actual_size == 0:
                raise Exception("Скачан пустой файл")

            return True

        except requests.exceptions.RequestException as e:
            log_message(f"  [ERROR] Ошибка сети: {e}")
            if attempt < MAX_RETRIES:
                log_message(f"   Повторная попытка через 2 секунды...")
                import time
                time.sleep(2)
            else:
                log_message(f"  [ERROR] Не удалось скачать после {MAX_RETRIES} попыток")
                return False

        except Exception as e:
            log_message(f"  [ERROR] Ошибка: {e}")
            return False

    return False


def extract_zip(zip_path: Path, extract_to: Path, model_name: str) -> bool:
    """
    Извлекает ZIP архив.

    Args:
        zip_path: Путь к ZIP файлу
        extract_to: Директория для извлечения
        model_name: Название модели

    Returns:
        True если успешно
    """
    try:
        log_message(f"  -> Извлечение...")

        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            # Извлекаем в целевую директорию
            model_dir = extract_to / model_name
            model_dir.mkdir(parents=True, exist_ok=True)
            zip_ref.extractall(model_dir)

        log_message(f"  [OK] Извлечено в {model_dir}")
        return True

    except Exception as e:
        log_message(f"  [ERROR] Ошибка извлечения: {e}")
        return False


def verify_model(model_name: str) -> bool:
    """
    Проверяет установленную модель.

    Args:
        model_name: Название модели

    Returns:
        True если модель валидна
    """
    try:
        log_message(f"  -> Проверка модели...")

        model_dir = MODELS_DIR / model_name

        if not model_dir.exists():
            log_message(f"  [ERROR] Директория модели не найдена: {model_dir}")
            return False

        # Проверяем наличие .onnx файлов
        onnx_files = list(model_dir.rglob('*.onnx'))

        if len(onnx_files) == 0:
            log_message(f"  [ERROR] Не найдены .onnx файлы в {model_dir}")
            return False

        log_message(f"  [OK] Найдено {len(onnx_files)} .onnx файлов")

        # Пробуем загрузить модель через InsightFace
        try:
            from insightface.app import FaceAnalysis

            log_message(f"  -> Тестирование загрузки модели...")
            app = FaceAnalysis(name=model_name, providers=['CPUExecutionProvider'])
            app.prepare(ctx_id=-1, det_size=(640, 640))

            log_message(f"  [OK] Модель успешно загружается через InsightFace")
            return True

        except Exception as e:
            log_message(f"  WARNING: Предупреждение: не удалось загрузить модель через InsightFace: {e}")
            # Все равно считаем успешным если файлы присутствуют
            return True

    except Exception as e:
        log_message(f"  [ERROR] Ошибка проверки: {e}")
        return False


def model_exists(model_name: str) -> bool:
    """
    Проверяет, установлена ли уже модель.

    Args:
        model_name: Название модели

    Returns:
        True если модель уже установлена
    """
    model_dir = MODELS_DIR / model_name

    if not model_dir.exists():
        return False

    # Проверяем наличие .onnx файлов
    onnx_files = list(model_dir.rglob('*.onnx'))
    return len(onnx_files) > 0


def check_installed_models():
    """Показывает какие модели уже установлены."""
    print("\n" + "="*60)
    print("Статус установленных моделей")
    print("="*60)

    for model_name in MODELS.keys():
        exists = model_exists(model_name)
        status = "[OK] Установлена" if exists else "[ERROR] Не установлена"
        print(f"  {model_name:12} {status}")

        if exists:
            model_dir = MODELS_DIR / model_name
            onnx_files = list(model_dir.rglob('*.onnx'))
            print(f"               ({len(onnx_files)} .onnx файлов в {model_dir})")

    print("="*60 + "\n")


def print_manual_fallback(model_name: str, url: str):
    """Печатает инструкции для ручной установки."""
    print("\n" + "="*60)
    print("Автоматическая загрузка не удалась")
    print("="*60)
    print("\nАльтернативный способ (ручная установка):")
    print(f"1. Скачайте модель вручную с:")
    print(f"   {url}")
    print(f"2. Распакуйте ZIP архив")
    print(f"3. Переместите содержимое в:")
    print(f"   {MODELS_DIR / model_name}")
    print("\nИли попробуйте:")
    print(f"  - Проверьте подключение к интернету")
    print(f"  - Повторите попытку позже (возможны ограничения GitHub)")
    print(f"  - Используйте VPN если доступ к GitHub ограничен")
    print("="*60 + "\n")


def download_model(model_name: str, config: dict, force: bool = False) -> bool:
    """
    Скачивает и устанавливает модель.

    Args:
        model_name: Название модели
        config: Конфигурация модели
        force: Принудительная переустановка

    Returns:
        True если успешно
    """
    url = config['url']
    size_mb = config['size_mb']

    log_message(f"\n{'='*60}")
    log_message(f"Модель: {model_name} ({size_mb} MB)")
    log_message(f"{'='*60}")

    # Проверяем существующую установку
    if not force and model_exists(model_name):
        log_message(f"  [OK] Модель {model_name} уже установлена (используйте --force для переустановки)")
        return True

    # Проверяем место на диске
    if not check_disk_space(size_mb):
        return False

    # Создаем временную директорию
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        zip_path = temp_path / f"{model_name}.zip"

        # Скачиваем
        if not download_file(url, zip_path, size_mb):
            print_manual_fallback(model_name, url)
            return False

        log_message(f"  [OK] Скачивание завершено ({zip_path.stat().st_size / (1024*1024):.1f} MB)")

        # Извлекаем
        if not extract_zip(zip_path, MODELS_DIR, model_name):
            return False

        log_message(f"  [OK] Извлечение завершено")

    # Проверяем установку
    if verify_model(model_name):
        log_message(f"  [OK] {model_name} успешно установлена")
        return True
    else:
        log_message(f"  [ERROR] {model_name} установлена с ошибками")
        return False


def main():
    """Главная функция."""
    parser = argparse.ArgumentParser(
        description='Загрузка моделей InsightFace buffalo family',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры использования:
  python scripts/preload_models.py                    # Загрузить все модели
  python scripts/preload_models.py --model buffalo_s  # Загрузить только buffalo_s
  python scripts/preload_models.py --force            # Принудительная переустановка
        """
    )

    parser.add_argument(
        '--model',
        choices=list(MODELS.keys()),
        help='Конкретная модель для загрузки (по умолчанию: все)'
    )

    parser.add_argument(
        '--force',
        action='store_true',
        help='Принудительная переустановка существующих моделей'
    )

    args = parser.parse_args()

    # Определяем какие модели загружать
    if args.model:
        models_to_download = [(args.model, MODELS[args.model])]
    else:
        models_to_download = list(MODELS.items())

    # Заголовок
    log_message("\n" + "="*60)
    log_message("InsightFace Models Preloader")
    log_message("="*60)
    log_message(f"Директория установки: {MODELS_DIR}")

    # Показываем текущий статус моделей
    check_installed_models()

    log_message(f"Моделей к загрузке: {len(models_to_download)}")

    # Создаем директорию моделей
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Загружаем модели
    results = {}
    for i, (model_name, config) in enumerate(models_to_download, 1):
        log_message(f"\n[{i}/{len(models_to_download)}] {model_name}")
        success = download_model(model_name, config, force=args.force)
        results[model_name] = success

    # Итоговый отчет
    log_message("\n" + "="*60)
    log_message("Итоговый отчет")
    log_message("="*60)

    for model_name, success in results.items():
        status = "[OK] Успешно" if success else "[ERROR] Ошибка"
        log_message(f"  {model_name}: {status}")

    successful = sum(1 for s in results.values() if s)
    total = len(results)

    log_message(f"\nУстановлено: {successful}/{total}")
    log_message(f"Лог сохранен в: {LOG_FILE}")

    # Возвращаем код выхода
    sys.exit(0 if successful == total else 1)


if __name__ == '__main__':
    main()
