"""
Client Sync Manager
Управление синхронизацией с Sync Server для клиентского приложения

Обеспечивает загрузку базы данных и конфигурации с сервера,
а также фоновую проверку обновлений
"""

import json
import logging
import threading
import time
from pathlib import Path
from typing import Optional, Callable, Dict, Any, Tuple

from core.sync_client import SyncClient

logger = logging.getLogger(__name__)


class ClientSyncManager:
    """
    Менеджер синхронизации для клиентского приложения.

    Функциональность:
    - Загрузка базы данных и конфигурации с Sync Server
    - Фоновая проверка обновлений каждые N минут
    - Автоматическая загрузка изменений
    - Поддержка автономного режима
    """

    DB_FILE_PATH = "data/client/identities.npz.enc"
    CONFIG_FILE_PATH = "data/client/sync_config.json"

    def __init__(
        self,
        server_url: str,
        sync_interval_minutes: int = 10,
        on_sync_complete: Optional[Callable[[bool, str], None]] = None,
        on_model_changed: Optional[Callable[[str], None]] = None
    ):
        """
        Инициализация менеджера синхронизации.

        Args:
            server_url: URL Sync Server (например http://192.168.1.100:5001)
            sync_interval_minutes: Интервал проверки обновлений в минутах
            on_sync_complete: Callback при завершении синхронизации (success, message)
            on_model_changed: Callback при изменении модели распознавания (model_name)
        """
        self.sync_client = SyncClient(server_url=server_url)
        self.sync_interval_minutes = sync_interval_minutes
        self.on_sync_complete = on_sync_complete
        self.on_model_changed = on_model_changed

        # Состояние
        self.is_connected = False
        self.last_db_size = 0
        self.last_config_size = 0
        self.current_model_name: Optional[str] = None

        # Фоновый поток
        self._sync_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._is_running = False

        logger.info(f"ClientSyncManager initialized: server={server_url}, interval={sync_interval_minutes}min")

    def check_server_status(self) -> Tuple[bool, Optional[str]]:
        """
        Проверяет доступность Sync Server.

        Returns:
            (is_available, error_message)
        """
        success, data, error = self.sync_client.check_status()

        if success:
            self.is_connected = True

            # Сохраняем размеры файлов для последующих проверок обновлений
            if data and "status" in data:
                status = data["status"]
                self.last_db_size = status.get("database", {}).get("size_bytes", 0)
                self.last_config_size = status.get("config", {}).get("size_bytes", 0)

            logger.info("Sync Server is available")
            return True, None
        else:
            self.is_connected = False
            logger.warning(f"Sync Server unavailable: {error}")
            return False, error

    def download_config(self) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
        """
        Скачивает конфигурацию с Sync Server.

        Returns:
            (success, config_dict, error_message)
        """
        success, config_data, error = self.sync_client.download_config()

        if success and config_data:
            try:
                # Сохраняем конфигурацию локально
                config_path = Path(self.CONFIG_FILE_PATH)
                config_path.parent.mkdir(parents=True, exist_ok=True)

                with open(config_path, 'w', encoding='utf-8') as f:
                    json.dump(config_data, f, indent=2, ensure_ascii=False)

                logger.info(f"Config downloaded and saved: {config_path}")

                # Проверяем изменение модели
                new_model_name = config_data.get("model_name")
                if new_model_name and new_model_name != self.current_model_name:
                    logger.info(f"Model changed: {self.current_model_name} -> {new_model_name}")
                    self.current_model_name = new_model_name

                    # Вызываем callback если модель изменилась
                    if self.on_model_changed:
                        self.on_model_changed(new_model_name)

                return True, config_data, None

            except Exception as e:
                error_msg = f"Failed to save config: {e}"
                logger.error(error_msg)
                return False, None, error_msg
        else:
            return False, None, error

    def download_encryption_key(self) -> Tuple[bool, Optional[str], Optional[str]]:
        """
        Скачивает ключ шифрования с Sync Server (упрощенная версия для демо).

        Returns:
            (success, encryption_key, error_message)
        """
        import requests

        try:
            key_url = f"{self.sync_client.server_url}/api/sync/encryption-key"
            logger.info(f"Downloading encryption key from: {key_url}")

            # Для демо используем упрощенную версию без аутентификации
            # В продакшене нужно использовать retrieve_encryption_key() с токеном
            response = requests.get(key_url, timeout=self.sync_client.timeout)

            # Проверяем код ответа
            if response.status_code == 404:
                error_msg = "Ключ шифрования не найден на сервере. Сначала синхронизируйте БД из Admin приложения."
                logger.warning(error_msg)
                return False, None, error_msg

            if response.status_code == 401:
                # Для демо без аутентификации это не должно происходить,
                # но если происходит - значит сервер требует токен
                error_msg = "Требуется аутентификация для загрузки ключа"
                logger.error(error_msg)
                return False, None, error_msg

            response.raise_for_status()

            # Парсим JSON ответ
            data = response.json()

            if not data.get('success'):
                error_msg = data.get('error', 'Неизвестная ошибка')
                logger.error(f"Key download failed: {error_msg}")
                return False, None, error_msg

            # Получаем ключ (может быть в base64 или plain text)
            encryption_key = data.get('encryption_key') or data.get('key')
            encoding = data.get('encoding', 'plain')

            # Декодируем если нужно
            if encoding == 'base64':
                import base64
                encryption_key = base64.b64decode(encryption_key).decode()

            if not encryption_key:
                error_msg = "Ключ отсутствует в ответе сервера"
                logger.error(error_msg)
                return False, None, error_msg

            # Сохраняем ключ локально
            key_path = Path("data/client/.face_db_key")
            key_path.parent.mkdir(parents=True, exist_ok=True)

            with open(key_path, 'w') as f:
                f.write(encryption_key)

            # Устанавливаем права доступа (только для Unix-систем)
            import os
            if os.name != 'nt':  # Not Windows
                os.chmod(key_path, 0o600)  # rw-------

            logger.info(f"Encryption key downloaded and saved to: {key_path}")
            return True, encryption_key, None

        except requests.exceptions.ConnectionError:
            error_msg = "Не удалось подключиться к Sync Server"
            logger.error(error_msg)
            return False, None, error_msg

        except requests.exceptions.Timeout:
            error_msg = "Timeout при загрузке ключа"
            logger.error(error_msg)
            return False, None, error_msg

        except Exception as e:
            error_msg = f"Ошибка при загрузке ключа: {str(e)}"
            logger.error(error_msg, exc_info=True)
            return False, None, error_msg

    def download_database(self) -> Tuple[bool, Optional[str]]:
        """
        Скачивает базу данных с Sync Server.

        Returns:
            (success, error_message)
        """
        db_path = Path(self.DB_FILE_PATH)
        db_path.parent.mkdir(parents=True, exist_ok=True)

        success, saved_path, error = self.sync_client.download_database(str(db_path))

        if success:
            logger.info(f"Database downloaded: {saved_path}")
            return True, None
        else:
            logger.error(f"Database download failed: {error}")
            return False, error

    def perform_full_sync(self) -> Tuple[bool, str]:
        """
        Выполняет полную синхронизацию (ключ + конфигурация + база данных).

        Returns:
            (success, status_message)
        """
        logger.info("Starting full synchronization...")

        # 1. Проверяем доступность сервера
        is_available, error = self.check_server_status()
        if not is_available:
            msg = f"Sync Server недоступен: {error}"
            logger.error(msg)
            if self.on_sync_complete:
                self.on_sync_complete(False, msg)
            return False, msg

        # 2. Загружаем ключ шифрования (КРИТИЧНО: должно быть ПЕРВЫМ!)
        logger.info("Step 1/3: Downloading encryption key...")
        key_success, encryption_key, key_error = self.download_encryption_key()
        if not key_success:
            msg = f"Ошибка загрузки ключа шифрования: {key_error}"
            logger.error(msg)
            if self.on_sync_complete:
                self.on_sync_complete(False, msg)
            return False, msg

        logger.info("[OK] Encryption key downloaded successfully")

        # 3. Загружаем конфигурацию
        logger.info("Step 2/3: Downloading configuration...")
        config_success, config_data, config_error = self.download_config()
        if not config_success:
            msg = f"Ошибка загрузки конфигурации: {config_error}"
            logger.error(msg)
            if self.on_sync_complete:
                self.on_sync_complete(False, msg)
            return False, msg

        logger.info("[OK] Configuration downloaded successfully")

        # 4. Загружаем базу данных
        logger.info("Step 3/3: Downloading database...")
        db_success, db_error = self.download_database()
        if not db_success:
            msg = f"Ошибка загрузки базы данных: {db_error}"
            logger.error(msg)
            if self.on_sync_complete:
                self.on_sync_complete(False, msg)
            return False, msg

        logger.info("[OK] Database downloaded successfully")

        # Синхронизация успешна
        msg = "Синхронизация завершена успешно (ключ + конфигурация + БД)"
        logger.info(msg)
        if self.on_sync_complete:
            self.on_sync_complete(True, msg)

        return True, msg

    def check_for_updates(self) -> bool:
        """
        Проверяет наличие обновлений на сервере.

        Returns:
            True если обнаружены обновления, False если нет
        """
        success, data, error = self.sync_client.check_status()

        if not success:
            logger.debug("Cannot check for updates: server unavailable")
            return False

        # Получаем текущие размеры файлов на сервере
        if data and "status" in data:
            status = data["status"]
            current_db_size = status.get("database", {}).get("size_bytes", 0)
            current_config_size = status.get("config", {}).get("size_bytes", 0)

            # Проверяем изменения размеров
            db_changed = current_db_size != self.last_db_size
            config_changed = current_config_size != self.last_config_size

            if db_changed or config_changed:
                logger.info(
                    f"Updates detected: db={db_changed} "
                    f"(size: {self.last_db_size} -> {current_db_size}), "
                    f"config={config_changed} "
                    f"(size: {self.last_config_size} -> {current_config_size})"
                )
                return True

        return False

    def _background_sync_loop(self):
        """
        Фоновый цикл проверки обновлений.
        Выполняется в отдельном потоке.
        """
        logger.info("Background sync thread started")

        while not self._stop_event.is_set():
            try:
                # Ждем интервал (с возможностью прерывания)
                if self._stop_event.wait(timeout=self.sync_interval_minutes * 60):
                    break

                # Проверяем обновления
                logger.debug("Checking for updates...")
                if self.check_for_updates():
                    logger.info("Updates found, performing sync...")
                    self.perform_full_sync()

            except Exception as e:
                logger.error(f"Error in background sync loop: {e}", exc_info=True)

        logger.info("Background sync thread stopped")

    def start_background_sync(self):
        """Запускает фоновую проверку обновлений."""
        if self._is_running:
            logger.warning("Background sync already running")
            return

        self._stop_event.clear()
        self._sync_thread = threading.Thread(
            target=self._background_sync_loop,
            daemon=True,
            name="ClientSyncThread"
        )
        self._sync_thread.start()
        self._is_running = True

        logger.info(f"Background sync started (interval: {self.sync_interval_minutes} minutes)")

    def stop_background_sync(self):
        """Останавливает фоновую проверку обновлений."""
        if not self._is_running:
            return

        logger.info("Stopping background sync...")
        self._stop_event.set()

        if self._sync_thread:
            self._sync_thread.join(timeout=5)
            self._sync_thread = None

        self._is_running = False
        logger.info("Background sync stopped")

    def load_local_config(self) -> Optional[Dict[str, Any]]:
        """
        Загружает локально сохраненную конфигурацию.

        Returns:
            Словарь с конфигурацией или None если файл не найден
        """
        config_path = Path(self.CONFIG_FILE_PATH)

        if not config_path.exists():
            logger.warning(f"Local config not found: {config_path}")
            return None

        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
                logger.info(f"Loaded local config: {config_path}")

                # Сохраняем текущую модель
                self.current_model_name = config.get("model_name")

                return config

        except Exception as e:
            logger.error(f"Failed to load local config: {e}")
            return None

    def has_local_data(self) -> bool:
        """
        Проверяет наличие локально сохраненных данных.

        Returns:
            True если есть и конфигурация, и база данных
        """
        config_exists = Path(self.CONFIG_FILE_PATH).exists()
        db_exists = Path(self.DB_FILE_PATH).exists()

        return config_exists and db_exists

    def retrieve_encryption_key(self, client_token: str) -> Tuple[bool, Optional[str], Optional[str]]:
        """
        Retrieves the master encryption key from Sync Server.

        Args:
            client_token: Client authentication token (format: client_id:token_secret)

        Returns:
            (success, encryption_key, error_message)
        """
        import base64
        import requests

        try:
            url = f"{self.sync_client.server_url}/api/sync/encryption-key"
            headers = {
                'Authorization': f'Bearer {client_token}'
            }

            logger.info(f"Retrieving encryption key from: {url}")

            response = requests.get(
                url,
                headers=headers,
                timeout=self.sync_client.timeout
            )

            # Check for rate limiting
            if response.status_code == 429:
                error_data = response.json()
                retry_after = error_data.get('retry_after_seconds', 3600)
                error_msg = f"Rate limit exceeded. Retry after {retry_after} seconds."
                logger.error(error_msg)
                return False, None, error_msg

            # Check for authentication failure
            if response.status_code == 401:
                error_data = response.json()
                error_msg = f"Authentication failed: {error_data.get('error', 'Invalid token')}"
                logger.error(error_msg)
                return False, None, error_msg

            response.raise_for_status()

            data = response.json()

            if not data.get('success'):
                error_msg = data.get('error', 'Unknown error')
                logger.error(f"Key retrieval failed: {error_msg}")
                return False, None, error_msg

            # Decode key (Phase 1: Base64)
            encoded_key = data.get('key')
            encoding = data.get('encoding', 'base64')

            if encoding == 'base64':
                encryption_key = base64.b64decode(encoded_key).decode()
            else:
                error_msg = f"Unsupported key encoding: {encoding}"
                logger.error(error_msg)
                return False, None, error_msg

            # Save key locally
            key_path = Path(self.DB_FILE_PATH).parent / ".face_db_key"
            key_path.parent.mkdir(parents=True, exist_ok=True)

            with open(key_path, 'w') as f:
                f.write(encryption_key)

            # Set file permissions (Unix-like systems)
            import os
            if os.name != 'nt':  # Not Windows
                os.chmod(key_path, 0o600)  # rw-------

            logger.info(f"Encryption key retrieved and saved to: {key_path}")

            return True, encryption_key, None

        except requests.exceptions.ConnectionError:
            error_msg = "Cannot connect to Sync Server"
            logger.error(error_msg)
            return False, None, error_msg

        except requests.exceptions.Timeout:
            error_msg = "Server timeout"
            logger.error(error_msg)
            return False, None, error_msg

        except Exception as e:
            error_msg = f"Unexpected error: {str(e)}"
            logger.error(error_msg, exc_info=True)
            return False, None, error_msg

    def cleanup(self):
        """Очистка ресурсов (останавливает фоновые потоки)."""
        self.stop_background_sync()
