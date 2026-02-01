"""
Client Configuration Manager
Управление настройками клиентского приложения для точки доступа

Конфигурация сохраняется в JSON файл data/client/config.json
"""

import json
import logging
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime, timezone

logger = logging.getLogger(__name__)


class ClientConfig:
    """
    Менеджер конфигурации клиентского приложения.

    Хранит настройки подключения к Sync Server и локальное состояние синхронизации.
    """

    DEFAULT_CONFIG_PATH = "data/client/config.json"
    DEFAULT_SERVER_URL = "http://localhost:5001"
    DEFAULT_SYNC_INTERVAL = 10  # минут

    def __init__(self, config_path: Optional[str] = None):
        """
        Инициализация менеджера конфигурации.

        Args:
            config_path: Путь к файлу конфигурации (по умолчанию data/client/config.json)
        """
        self.config_path = Path(config_path or self.DEFAULT_CONFIG_PATH)
        self.config: Dict[str, Any] = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        """
        Загружает конфигурацию из файла или создает по умолчанию.

        Returns:
            Словарь с конфигурацией
        """
        if self.config_path.exists():
            try:
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                    logger.info(f"Loaded config from {self.config_path}")
                    return config
            except Exception as e:
                logger.error(f"Failed to load config: {e}, using defaults")

        # Конфигурация по умолчанию
        default_config = {
            "sync_server_url": self.DEFAULT_SERVER_URL,
            "auto_sync_enabled": True,
            "sync_interval_minutes": self.DEFAULT_SYNC_INTERVAL,
            "last_sync_timestamp": None,
            "last_config_hash": None,
            "last_db_hash": None,
            "camera_id": 0,
            "display_fps": True,
            "fullscreen": False
        }

        logger.info("Created default config")
        return default_config

    def save(self) -> bool:
        """
        Сохраняет текущую конфигурацию в файл.

        Returns:
            True если успешно, False при ошибке
        """
        try:
            # Создаем директорию если не существует
            self.config_path.parent.mkdir(parents=True, exist_ok=True)

            # Сохраняем с красивым форматированием
            with open(self.config_path, 'w', encoding='utf-8') as f:
                json.dump(self.config, f, indent=2, ensure_ascii=False)

            logger.info(f"Config saved to {self.config_path}")
            return True

        except Exception as e:
            logger.error(f"Failed to save config: {e}")
            return False

    def get(self, key: str, default: Any = None) -> Any:
        """
        Получает значение из конфигурации.

        Args:
            key: Ключ параметра
            default: Значение по умолчанию если ключ не найден

        Returns:
            Значение параметра или default
        """
        return self.config.get(key, default)

    def set(self, key: str, value: Any) -> None:
        """
        Устанавливает значение в конфигурации.

        Args:
            key: Ключ параметра
            value: Новое значение
        """
        self.config[key] = value
        logger.debug(f"Config updated: {key} = {value}")

    def get_server_url(self) -> str:
        """Получает URL Sync Server."""
        return self.get("sync_server_url", self.DEFAULT_SERVER_URL)

    def set_server_url(self, url: str) -> None:
        """
        Устанавливает URL Sync Server.

        Args:
            url: URL в формате http://host:port
        """
        self.set("sync_server_url", url)
        self.save()

    def update_sync_timestamp(self) -> None:
        """Обновляет временную метку последней синхронизации."""
        timestamp = datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')
        self.set("last_sync_timestamp", timestamp)
        logger.debug(f"Sync timestamp updated: {timestamp}")

    def get_last_sync_timestamp(self) -> Optional[str]:
        """Получает временную метку последней синхронизации."""
        return self.get("last_sync_timestamp")

    def is_auto_sync_enabled(self) -> bool:
        """Проверяет, включена ли автоматическая синхронизация."""
        return self.get("auto_sync_enabled", True)

    def get_sync_interval_minutes(self) -> int:
        """Получает интервал автосинхронизации в минутах."""
        return self.get("sync_interval_minutes", self.DEFAULT_SYNC_INTERVAL)

    def get_client_token(self) -> Optional[str]:
        """
        Get client authentication token for Sync Server.

        Priority:
        1. Environment variable CLIENT_TOKEN
        2. Config file setting
        3. Return None if not configured

        Returns:
            Token string (format: client_id:token_secret) or None
        """
        import os

        # Check environment variable first (higher priority)
        token = os.getenv('CLIENT_TOKEN')
        if token:
            logger.info("Using CLIENT_TOKEN from environment variable")
            return token

        # Check config file
        token = self.get('client_token')
        if token:
            logger.info("Using client_token from config file")
            return token

        logger.warning("Client token not configured (set CLIENT_TOKEN env var or client_token in config)")
        return None

    def get_camera_id(self) -> int:
        """Получает ID камеры."""
        return self.get("camera_id", 0)

    def is_fullscreen(self) -> bool:
        """Проверяет, включен ли полноэкранный режим."""
        return self.get("fullscreen", False)

    def should_display_fps(self) -> bool:
        """Проверяет, нужно ли отображать FPS."""
        return self.get("display_fps", True)

    def check_encryption_key_setup(self) -> tuple[bool, Optional[str]]:
        """
        Проверяет наличие ключа шифрования для Client приложения.

        Эта функция проверяет все возможные расположения ключа и возвращает
        статус конфигурации вместе с понятным сообщением об ошибке, если ключ отсутствует.

        Returns:
            Кортеж (is_configured, error_message):
            - is_configured: True если ключ найден, False если отсутствует
            - error_message: None если ключ найден, иначе инструкции по настройке

        Example:
            >>> config = ClientConfig()
            >>> is_ok, msg = config.check_encryption_key_setup()
            >>> if not is_ok:
            >>>     print(msg)
        """
        # Возможные расположения ключа в порядке приоритета
        key_locations = [
            Path("data/client/.face_db_key"),  # Рекомендуемое
            Path("client/.face_db_key"),       # Альтернативное
            Path(".face_db_key")               # Резервное
        ]

        # Проверяем каждое расположение
        for key_path in key_locations:
            if key_path.exists():
                try:
                    # Проверяем, что файл можно прочитать и он не пустой
                    with open(key_path, 'r') as f:
                        content = f.read().strip()
                        if content:
                            logger.info(f"Encryption key found at: {key_path}")
                            return (True, None)
                except Exception as e:
                    logger.warning(f"Found key at {key_path} but failed to read: {e}")

        # Ключ не найден - формируем сообщение с инструкциями
        import platform
        is_windows = platform.system() == "Windows"

        if is_windows:
            copy_cmd = "copy data\\.face_db_key data\\client\\.face_db_key"
            mkdir_cmd = "mkdir data\\client"
        else:
            copy_cmd = "cp data/.face_db_key data/client/.face_db_key"
            mkdir_cmd = "mkdir -p data/client"

        error_message = f"""
Ключ шифрования не найден!

Клиентское приложение требует ключ шифрования для расшифровки базы данных.
Ключ должен быть скопирован с компьютера с Admin приложением.

Проверенные расположения:
  - {key_locations[0]}
  - {key_locations[1]}
  - {key_locations[2]}

Инструкции по настройке:

1. На компьютере с Admin приложением найдите файл:
   data/.face_db_key  или  .face_db_key

2. Скопируйте файл на этот Client компьютер

3. Выполните команды:
   {mkdir_cmd}
   {copy_cmd}

4. Перезапустите Client приложение
"""

        logger.error("Encryption key setup check failed - key not found")
        return (False, error_message.strip())

    def get_encryption_key_path(self) -> Optional[Path]:
        """
        Возвращает путь к найденному ключу шифрования или None.

        Returns:
            Path объект с расположением ключа или None если ключ не найден
        """
        key_locations = [
            Path("data/client/.face_db_key"),
            Path("client/.face_db_key"),
            Path(".face_db_key")
        ]

        for key_path in key_locations:
            if key_path.exists():
                return key_path

        return None
