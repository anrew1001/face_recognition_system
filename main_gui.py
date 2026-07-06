#!/usr/bin/env python3
"""
Точка входа для GUI приложения системы распознавания лиц.
"""

import logging
import sys

# Настройка логирования ДО всех импортов
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)
logger.info("=" * 60)
logger.info("ЗАПУСК ПРИЛОЖЕНИЯ")
logger.info("=" * 60)

# REMOVED: Hardcoded passphrase (now using automatic key generation from data/.face_db_key)
# The encryption key is now auto-generated and synchronized across Admin/Client via Sync Server
# See: config/encryption_config.py and ENCRYPTION_KEY_SYNC_IMPLEMENTATION.md

try:
    logger.info("Импортирую MainWindow...")
    from gui.main_window import MainWindow

    logger.info("[OK] MainWindow импортирован")

    logger.info("Импортирую MainMenuScreen...")
    from gui.screens.main_menu import MainMenuScreen

    logger.info("[OK] MainMenuScreen импортирован")

    logger.info("Импортирую RecognitionScreen...")
    from gui.screens.recognition_screen import RecognitionScreen

    logger.info("[OK] RecognitionScreen импортирован")

    logger.info("Импортирую RegistrationMethodScreen...")
    from gui.screens.registration_method import RegistrationMethodScreen

    logger.info("[OK] RegistrationMethodScreen импортирован")

    logger.info("Импортирую RegistrationScreen...")
    from gui.screens.registration_screen import RegistrationScreen

    logger.info("[OK] RegistrationScreen импортирован")

    logger.info("Импортирую DatabaseScreen...")
    from gui.screens.database_screen import DatabaseScreen

    logger.info("[OK] DatabaseScreen импортирован")

    logger.info("Импортирую SettingsScreen...")
    from gui.screens.settings_screen import SettingsScreen

    logger.info("[OK] SettingsScreen импортирован")

    # Phase 3: Импортируем экраны ZIP и ручной регистрации
    logger.info("Импортирую ZIPRegistrationScreen...")
    from gui.screens.zip_registration import ZIPRegistrationScreen

    logger.info("[OK] ZIPRegistrationScreen импортирован")

    logger.info("Импортирую ManualRegistrationScreen...")
    from gui.screens.manual_registration import ManualRegistrationScreen

    logger.info("[OK] ManualRegistrationScreen импортирован")

except Exception as e:
    logger.error(f"[ERROR] ОШИБКА ИМПОРТА: {e}", exc_info=True)
    sys.exit(1)


def main():
    """
    Главная функция приложения.
    Инициализирует главное окно и запускает приложение.
    """
    try:
        # Создаем главное окно
        logger.info("Создаю главное окно...")
        app = MainWindow()
        logger.info("[OK] Главное окно создано")

        # Обновляем геометрию окна для корректного расчета размеров виджетов
        logger.info("Обновляю геометрию окна...")
        app.update_idletasks()
        logger.info("[OK] Геометрия обновлена")

        # Создаем и добавляем главное меню
        logger.info("Создаю MainMenuScreen...")
        main_menu = MainMenuScreen(app.screen_container, app)
        logger.info("[OK] MainMenuScreen создан")

        logger.info("Добавляю экран в app...")
        app.add_screen("main_menu", main_menu)
        logger.info("[OK] Экран добавлен")

        # Создаем и добавляем экран распознавания
        logger.info("Создаю RecognitionScreen...")
        recognition_screen = RecognitionScreen(app.screen_container, app)
        logger.info("[OK] RecognitionScreen создан")

        logger.info("Добавляю RecognitionScreen в app...")
        app.add_screen("recognition", recognition_screen)
        logger.info("[OK] RecognitionScreen добавлен")

        # Phase 2: Создаем и добавляем экран выбора метода регистрации
        logger.info("Создаю RegistrationMethodScreen...")
        registration_method_screen = RegistrationMethodScreen(app.screen_container, app)
        logger.info("[OK] RegistrationMethodScreen создан")

        logger.info("Добавляю RegistrationMethodScreen в app...")
        app.add_screen("registration_method", registration_method_screen)
        logger.info("[OK] RegistrationMethodScreen добавлен")

        # Создаем и добавляем экран регистрации
        logger.info("Создаю RegistrationScreen...")
        registration_screen = RegistrationScreen(app.screen_container, app)
        logger.info("[OK] RegistrationScreen создан")

        logger.info("Добавляю RegistrationScreen в app...")
        app.add_screen("registration", registration_screen)
        logger.info("[OK] RegistrationScreen добавлен")

        # Создаем и добавляем экран базы данных
        logger.info("Создаю DatabaseScreen...")
        database_screen = DatabaseScreen(app.screen_container, app)
        logger.info("[OK] DatabaseScreen создан")

        logger.info("Добавляю DatabaseScreen в app...")
        app.add_screen("database", database_screen)
        logger.info("[OK] DatabaseScreen добавлен")

        # Создаем и добавляем экран настроек
        logger.info("Создаю SettingsScreen...")
        settings_screen = SettingsScreen(app.screen_container, app)
        logger.info("[OK] SettingsScreen создан")

        logger.info("Добавляю SettingsScreen в app...")
        app.add_screen("settings", settings_screen)
        logger.info("[OK] SettingsScreen добавлен")

        # Phase 3: Создаем и добавляем экран ZIP регистрации
        logger.info("Создаю ZIPRegistrationScreen...")
        zip_registration_screen = ZIPRegistrationScreen(app.screen_container, app)
        logger.info("[OK] ZIPRegistrationScreen создан")

        logger.info("Добавляю ZIPRegistrationScreen в app...")
        app.add_screen("zip_registration", zip_registration_screen)
        logger.info("[OK] ZIPRegistrationScreen добавлен")

        # Phase 3: Создаем и добавляем экран ручной регистрации
        logger.info("Создаю ManualRegistrationScreen...")
        manual_registration_screen = ManualRegistrationScreen(app.screen_container, app)
        logger.info("[OK] ManualRegistrationScreen создан")

        logger.info("Добавляю ManualRegistrationScreen в app...")
        app.add_screen("manual_registration", manual_registration_screen)
        logger.info("[OK] ManualRegistrationScreen добавлен")

        # Показываем главное меню
        logger.info("Показываю главное меню...")
        app.show_screen("main_menu")
        logger.info("[OK] Главное меню показано")

        logger.info("=" * 60)
        logger.info("ЗАПУСК MAINLOOP")
        logger.info("=" * 60)

        # Запускаем приложение
        app.run()

    except Exception as e:
        logger.error("=" * 60)
        logger.error("КРИТИЧЕСКАЯ ОШИБКА")
        logger.error("=" * 60)
        logger.error(f"Ошибка: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()