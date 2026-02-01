"""
Sync Client - HTTP клиент для взаимодействия с Sync Server
Обеспечивает синхронизацию базы данных и конфигурации между Admin и Client приложениями
"""

import logging
from typing import Dict, Any, Optional, Tuple
from pathlib import Path

import requests

logger = logging.getLogger(__name__)


class SyncClient:
    """
    Клиент для взаимодействия с Sync Server.

    Функциональность:
    - Отправка базы данных (identities.npz.enc)
    - Отправка конфигурации (JSON)
    - Получение базы данных
    - Получение конфигурации
    - Проверка статуса сервера
    """

    DEFAULT_SERVER_URL = "http://localhost:5001"
    DEFAULT_TIMEOUT = 10  # секунд

    def __init__(self, server_url: Optional[str] = None, timeout: int = DEFAULT_TIMEOUT):
        """
        Инициализация клиента синхронизации.

        Args:
            server_url: URL сервера синхронизации (по умолчанию http://localhost:5001)
            timeout: Таймаут для HTTP запросов в секундах
        """
        self.server_url = server_url or self.DEFAULT_SERVER_URL
        self.timeout = timeout
        logger.info(f"SyncClient initialized with server: {self.server_url}")

    def check_status(self) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
        """
        Проверка статуса сервера синхронизации.

        Returns:
            (success, response_data, error_message)
        """
        try:
            url = f"{self.server_url}/api/status"
            logger.info(f"Checking server status: {url}")

            response = requests.get(url, timeout=self.timeout)
            response.raise_for_status()

            data = response.json()
            logger.info("Server status check successful")
            return True, data, None

        except requests.exceptions.ConnectionError:
            error_msg = "Сервер синхронизации недоступен. Убедитесь, что sync_server.py запущен."
            logger.error(f"Connection error: {error_msg}")
            return False, None, error_msg

        except requests.exceptions.Timeout:
            error_msg = "Превышено время ожидания ответа от сервера"
            logger.error(f"Timeout error: {error_msg}")
            return False, None, error_msg

        except requests.exceptions.HTTPError as e:
            error_msg = f"Ошибка HTTP: {e.response.status_code}"
            logger.error(f"HTTP error: {error_msg}")
            return False, None, error_msg

        except Exception as e:
            error_msg = f"Неожиданная ошибка: {str(e)}"
            logger.error(f"Unexpected error: {error_msg}", exc_info=True)
            return False, None, error_msg

    def upload_database(self, db_file_path: str) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
        """
        Отправка базы данных на сервер.

        Args:
            db_file_path: Путь к файлу базы данных (identities.npz.enc)

        Returns:
            (success, response_data, error_message)
        """
        try:
            db_path = Path(db_file_path)

            # Проверка существования файла
            if not db_path.exists():
                error_msg = f"Файл базы данных не найден: {db_file_path}"
                logger.error(error_msg)
                return False, None, error_msg

            # Проверка размера файла
            file_size = db_path.stat().st_size
            if file_size == 0:
                error_msg = "Файл базы данных пуст"
                logger.error(error_msg)
                return False, None, error_msg

            # Отправка файла
            url = f"{self.server_url}/api/sync/database"
            logger.info(f"Uploading database to {url} (size: {file_size} bytes)")

            with open(db_path, 'rb') as f:
                files = {'file': (db_path.name, f, 'application/octet-stream')}
                response = requests.post(url, files=files, timeout=self.timeout)
                response.raise_for_status()

            data = response.json()

            if data.get('success'):
                logger.info(f"Database uploaded successfully: {file_size} bytes")
                return True, data, None
            else:
                error_msg = data.get('error', 'Unknown error')
                logger.error(f"Database upload failed: {error_msg}")
                return False, data, error_msg

        except requests.exceptions.ConnectionError:
            error_msg = "Сервер синхронизации недоступен. Убедитесь, что sync_server.py запущен."
            logger.error(f"Connection error: {error_msg}")
            return False, None, error_msg

        except requests.exceptions.Timeout:
            error_msg = "Превышено время ожидания ответа от сервера"
            logger.error(f"Timeout error: {error_msg}")
            return False, None, error_msg

        except requests.exceptions.HTTPError as e:
            try:
                error_data = e.response.json()
                error_msg = error_data.get('error', f'HTTP {e.response.status_code}')
            except:
                error_msg = f"Ошибка HTTP: {e.response.status_code}"

            logger.error(f"HTTP error: {error_msg}")
            return False, None, error_msg

        except Exception as e:
            error_msg = f"Неожиданная ошибка: {str(e)}"
            logger.error(f"Unexpected error: {error_msg}", exc_info=True)
            return False, None, error_msg

    def upload_config(self, config: Dict[str, Any]) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
        """
        Отправка конфигурации на сервер.

        Args:
            config: Словарь с конфигурацией. Обязательные поля:
                - model_name: str (buffalo_sc/buffalo_s/buffalo_l)
                - detection_threshold: float (0.0-1.0)
                - recognition_threshold: float (0.0-1.0)
                - liveness_enabled: bool
                - ear_threshold: float (0.0-1.0)

        Returns:
            (success, response_data, error_message)
        """
        try:
            # Валидация конфигурации
            required_fields = [
                'model_name',
                'detection_threshold',
                'recognition_threshold',
                'liveness_enabled',
                'ear_threshold'
            ]

            for field in required_fields:
                if field not in config:
                    error_msg = f"Отсутствует обязательное поле конфигурации: {field}"
                    logger.error(error_msg)
                    return False, None, error_msg

            # Валидация диапазонов
            for threshold_key in ['detection_threshold', 'recognition_threshold', 'ear_threshold']:
                value = config[threshold_key]
                if not (0.0 <= float(value) <= 1.0):
                    error_msg = f"{threshold_key} должен быть в диапазоне 0.0-1.0"
                    logger.error(error_msg)
                    return False, None, error_msg

            # Валидация model_name
            # Note: buffalo_m was removed in InsightFace v0.7
            valid_models = ['buffalo_sc', 'buffalo_s', 'buffalo_l']
            if config['model_name'] not in valid_models:
                error_msg = f"model_name должен быть одним из: {', '.join(valid_models)}"
                logger.error(error_msg)
                return False, None, error_msg

            # Отправка конфигурации
            url = f"{self.server_url}/api/sync/config"
            logger.info(f"Uploading config to {url}: {config}")

            response = requests.post(
                url,
                json=config,
                headers={'Content-Type': 'application/json'},
                timeout=self.timeout
            )
            response.raise_for_status()

            data = response.json()

            if data.get('success'):
                logger.info("Config uploaded successfully")
                return True, data, None
            else:
                error_msg = data.get('error', 'Unknown error')
                logger.error(f"Config upload failed: {error_msg}")
                return False, data, error_msg

        except requests.exceptions.ConnectionError:
            error_msg = "Сервер синхронизации недоступен. Убедитесь, что sync_server.py запущен."
            logger.error(f"Connection error: {error_msg}")
            return False, None, error_msg

        except requests.exceptions.Timeout:
            error_msg = "Превышено время ожидания ответа от сервера"
            logger.error(f"Timeout error: {error_msg}")
            return False, None, error_msg

        except requests.exceptions.HTTPError as e:
            try:
                error_data = e.response.json()
                error_msg = error_data.get('error', f'HTTP {e.response.status_code}')
            except:
                error_msg = f"Ошибка HTTP: {e.response.status_code}"

            logger.error(f"HTTP error: {error_msg}")
            return False, None, error_msg

        except ValueError as e:
            error_msg = f"Ошибка валидации: {str(e)}"
            logger.error(error_msg)
            return False, None, error_msg

        except Exception as e:
            error_msg = f"Неожиданная ошибка: {str(e)}"
            logger.error(f"Unexpected error: {error_msg}", exc_info=True)
            return False, None, error_msg

    def download_database(self, save_path: str) -> Tuple[bool, Optional[str], Optional[str]]:
        """
        Скачивание базы данных с сервера.

        Args:
            save_path: Путь для сохранения файла базы данных

        Returns:
            (success, saved_file_path, error_message)
        """
        try:
            url = f"{self.server_url}/api/sync/database"
            logger.info(f"Downloading database from {url}")

            response = requests.get(url, timeout=self.timeout, stream=True)
            response.raise_for_status()

            # Сохранение файла
            save_file = Path(save_path)
            save_file.parent.mkdir(parents=True, exist_ok=True)

            with open(save_file, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)

            file_size = save_file.stat().st_size
            logger.info(f"Database downloaded successfully: {file_size} bytes")
            return True, str(save_file), None

        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 404:
                error_msg = "База данных на сервере не найдена"
            else:
                error_msg = f"Ошибка HTTP: {e.response.status_code}"

            logger.error(error_msg)
            return False, None, error_msg

        except Exception as e:
            error_msg = f"Ошибка скачивания: {str(e)}"
            logger.error(error_msg, exc_info=True)
            return False, None, error_msg

    def download_config(self) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
        """
        Получение конфигурации с сервера.

        Returns:
            (success, config_data, error_message)
        """
        try:
            url = f"{self.server_url}/api/sync/config"
            logger.info(f"Downloading config from {url}")

            response = requests.get(url, timeout=self.timeout)
            response.raise_for_status()

            data = response.json()

            if data.get('success'):
                config = data.get('config')
                logger.info(f"Config downloaded successfully: {config}")
                return True, config, None
            else:
                error_msg = data.get('error', 'Unknown error')
                logger.error(f"Config download failed: {error_msg}")
                return False, None, error_msg

        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 404:
                error_msg = "Конфигурация на сервере не найдена"
            else:
                error_msg = f"Ошибка HTTP: {e.response.status_code}"

            logger.error(error_msg)
            return False, None, error_msg

        except Exception as e:
            error_msg = f"Ошибка получения конфигурации: {str(e)}"
            logger.error(error_msg, exc_info=True)
            return False, None, error_msg
