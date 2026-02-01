"""
Менеджер пользовательских настроек приложения.
Реализует Singleton паттерн для централизованного управления настройками.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict

logger = logging.getLogger(__name__)


class SettingsManager:
    """
    Singleton класс для управления пользовательскими настройками.

    Хранит настройки в JSON файле и предоставляет API для чтения/записи.
    Автоматически создает файл настроек с дефолтными значениями при первом запуске.
    """

    _instance = None
    CONFIG_FILE = "config/user_settings.json"

    # Дефолтные значения настроек
    DEFAULT_SETTINGS = {
        "liveness_enabled": False,  # По умолчанию выключено для производительности
        "detection_threshold": 0.6,  # Порог уверенности детекции лица
        "similarity_threshold": 0.5,  # Порог сходства для распознавания
        "recognition_display_mode": "full",  # "full", "mesh_id", "minimal"
        "show_similarity_score": True,  # Показывать коэффициент сходства
        "model_name": "buffalo_l",  # Модель распознавания для клиентов
        "ear_threshold": 0.21,  # Порог EAR для liveness detection
    }

    def __new__(cls):
        """Реализация Singleton паттерна."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        """Инициализация менеджера настроек."""
        if self._initialized:
            return

        self._initialized = True
        self._settings: Dict[str, Any] = {}
        self._config_path = Path(self.CONFIG_FILE)

        # Загружаем настройки при инициализации
        self.load()

        logger.info(f"SettingsManager initialized with config: {self._config_path}")

    def get(self, key: str, default: Any = None) -> Any:
        """
        Получить значение настройки по ключу.

        Args:
            key: Ключ настройки
            default: Значение по умолчанию, если ключ не найден

        Returns:
            Значение настройки или default
        """
        return self._settings.get(key, default)

    def set(self, key: str, value: Any) -> None:
        """
        Установить значение настройки.

        Args:
            key: Ключ настройки
            value: Новое значение
        """
        self._settings[key] = value
        logger.debug(f"Setting updated: {key} = {value}")

    def save(self) -> None:
        """
        Сохранить настройки в JSON файл.
        Автоматически создает директорию, если её нет.
        """
        try:
            # Создаем директорию, если её нет
            self._config_path.parent.mkdir(parents=True, exist_ok=True)

            # Сохраняем настройки в JSON
            with open(self._config_path, 'w', encoding='utf-8') as f:
                json.dump(self._settings, f, indent=2, ensure_ascii=False)

            logger.info(f"Settings saved to {self._config_path}")

        except Exception as e:
            logger.error(f"Failed to save settings: {e}")

    def load(self) -> None:
        """
        Загрузить настройки из JSON файла.
        Если файл не существует, создает новый с дефолтными значениями.
        """
        try:
            if self._config_path.exists():
                # Загружаем существующие настройки
                with open(self._config_path, 'r', encoding='utf-8') as f:
                    self._settings = json.load(f)
                logger.info(f"Settings loaded from {self._config_path}")
            else:
                # Используем дефолтные настройки
                self._settings = self.DEFAULT_SETTINGS.copy()
                logger.info("Using default settings")

                # Сохраняем дефолтные настройки в файл
                self.save()

        except Exception as e:
            logger.error(f"Failed to load settings: {e}. Using defaults.")
            self._settings = self.DEFAULT_SETTINGS.copy()

    def reset_to_defaults(self) -> None:
        """
        Сбросить все настройки к дефолтным значениям.
        """
        self._settings = self.DEFAULT_SETTINGS.copy()
        self.save()
        logger.info("Settings reset to defaults")

    def get_all(self) -> Dict[str, Any]:
        """
        Получить все настройки.

        Returns:
            Копия всех настроек
        """
        return self._settings.copy()


# Глобальный экземпляр менеджера настроек
settings = SettingsManager()
