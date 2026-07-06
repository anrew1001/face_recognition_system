"""
Face Recognition Client Application
Облегченное приложение для точек доступа

Функциональность:
- Синхронизация с Sync Server
- Распознавание лиц в режиме реального времени
- Автономный режим работы
- Минималистичный интерфейс
Запуск: python client/client_app.py
"""

import logging
import sys
from pathlib import Path
from typing import Optional

import cv2
import customtkinter as ctk
from PIL import Image, ImageTk
# from client.client_recognition import ClientRecognitionEngine

# Добавляем корневую директорию в PYTHONPATH
sys.path.insert(0, str(Path(__file__).parent.parent))

from client.client_config import ClientConfig
from client.client_sync import ClientSyncManager
from client.client_recognition import ClientRecognitionEngine
from config.colors import *
from config.spacing import *
from config.typography import *
from config.encryption_config import get_passphrase

# Создаем директорию для данных и логов
CLIENT_DATA_DIR = Path(__file__).parent.parent / "data" / "client"
CLIENT_DATA_DIR.mkdir(parents=True, exist_ok=True)

# Настройка логирования
LOG_FILE = CLIENT_DATA_DIR / "client_app.log"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class ClientApp(ctk.CTk):
    """
    Главное окно клиентского приложения.

    Три основных состояния:
    1. Инициализация - подключение к серверу и загрузка данных
    2. Распознавание - полноэкранный видеопоток с результатами
    3. Ошибка - информация о проблемах с восстановлением
    """

    WINDOW_WIDTH = 1280
    WINDOW_HEIGHT = 720
    UPDATE_INTERVAL = 33  # ~30 FPS

    def __init__(self):
        super().__init__()

        # Настройка окна
        self.title("Face Recognition Client")
        self.geometry(f"{self.WINDOW_WIDTH}x{self.WINDOW_HEIGHT}")

        # Тёмная тема Graphite-Amber
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        # Компоненты
        self.config = ClientConfig()
        self.sync_manager: Optional[ClientSyncManager] = None
        self.recognition_engine: Optional[ClientRecognitionEngine] = None

        # Состояние
        self.current_state = "init"  # init, recognition, error
        self.is_running = False
        self.cap: Optional[cv2.VideoCapture] = None
        self.update_id: Optional[str] = None
        self.is_offline_mode = False

        # GUI элементы
        self.main_container: Optional[ctk.CTkFrame] = None
        self.video_canvas: Optional[ctk.CTkCanvas] = None
        self.status_label: Optional[ctk.CTkLabel] = None
        self.info_panel: Optional[ctk.CTkFrame] = None

        # Создаем GUI
        self._create_gui()

        # Запускаем инициализацию
        self.after(500, self._start_initialization)

        logger.info("ClientApp initialized")

    def _create_gui(self):
        """Создает основной интерфейс приложения."""
        # Главный контейнер
        self.main_container = ctk.CTkFrame(self, fg_color=SURFACE_DEEPEST)
        self.main_container.pack(fill="both", expand=True)

        # Создаем экран инициализации (будет показан первым)
        self._create_init_screen()

    def _create_init_screen(self):
        """Создает экран инициализации с прогрессом загрузки."""
        # Очищаем контейнер
        for widget in self.main_container.winfo_children():
            widget.destroy()

        # Центральный контейнер
        center_frame = ctk.CTkFrame(
            self.main_container,
            fg_color=TRANSPARENT
        )
        center_frame.place(relx=0.5, rely=0.5, anchor="center")

        # Логотип/заголовок
        title_label = ctk.CTkLabel(
            center_frame,
            text="Face Recognition",
            font=("Helvetica", 36, "bold"),
            text_color=TEXT_PRIMARY
        )
        title_label.pack(pady=(0, 10))

        subtitle_label = ctk.CTkLabel(
            center_frame,
            text="Client Application",
            font=("Helvetica", 20),
            text_color=TEXT_SECONDARY
        )
        subtitle_label.pack(pady=(0, 40))

        # Прогресс-бар
        self.progress_bar = ctk.CTkProgressBar(
            center_frame,
            width=400,
            height=8,
            fg_color=SURFACE_RAISED,
            progress_color=ACCENT_PRIMARY
        )
        self.progress_bar.pack(pady=(0, 20))
        self.progress_bar.set(0)

        # Статус
        self.status_label = ctk.CTkLabel(
            center_frame,
            text="Инициализация...",
            font=("Helvetica", 14),
            text_color=TEXT_SECONDARY
        )
        self.status_label.pack()

    def _create_recognition_screen(self):
        """Создает экран распознавания с видеопотоком."""
        # Очищаем контейнер
        for widget in self.main_container.winfo_children():
            widget.destroy()

        # Контейнер для видео и информационной панели
        content_frame = ctk.CTkFrame(
            self.main_container,
            fg_color=TRANSPARENT
        )
        content_frame.pack(fill="both", expand=True, padx=20, pady=20)

        # Видео Canvas (занимает большую часть экрана)
        video_container = ctk.CTkFrame(
            content_frame,
            fg_color=SURFACE_BASE,
            corner_radius=12
        )
        video_container.pack(side="left", fill="both", expand=True, padx=(0, 10))

        self.video_canvas = ctk.CTkCanvas(
            video_container,
            bg=SURFACE_DEEPEST,
            highlightthickness=0
        )
        self.video_canvas.pack(fill="both", expand=True, padx=2, pady=2)

        # Информационная панель (справа)
        self.info_panel = ctk.CTkFrame(
            content_frame,
            fg_color=SURFACE_RAISED,
            width=300,
            corner_radius=12
        )
        self.info_panel.pack(side="right", fill="y")
        self.info_panel.pack_propagate(False)

        # Заголовок панели
        info_title = ctk.CTkLabel(
            self.info_panel,
            text="Информация",
            font=("Helvetica", 20, "bold"),
            text_color=TEXT_PRIMARY
        )
        info_title.pack(pady=(20, 15), padx=20)

        # Статистика
        stats_card = ctk.CTkFrame(
            self.info_panel,
            fg_color=SURFACE_ELEVATED,
            corner_radius=10
        )
        stats_card.pack(fill="x", padx=15, pady=(0, 15))

        # FPS
        self.fps_label = ctk.CTkLabel(
            stats_card,
            text="FPS: 0",
            font=("Helvetica", 14),
            text_color=TEXT_SECONDARY,
            anchor="w"
        )
        self.fps_label.pack(pady=(15, 5), padx=15, anchor="w")

        # Faces detected
        self.faces_label = ctk.CTkLabel(
            stats_card,
            text="Лиц обнаружено: 0",
            font=("Helvetica", 14),
            text_color=TEXT_SECONDARY,
            anchor="w"
        )
        self.faces_label.pack(pady=5, padx=15, anchor="w")

        # Database count
        self.db_count_label = ctk.CTkLabel(
            stats_card,
            text="Записей в БД: 0",
            font=("Helvetica", 14),
            text_color=TEXT_SECONDARY,
            anchor="w"
        )
        self.db_count_label.pack(pady=5, padx=15, anchor="w")

        # Model name (динамически загружается из конфига)
        self.model_label = ctk.CTkLabel(
            stats_card,
            text="Модель: загрузка...",
            font=("Helvetica", 14),
            text_color=TEXT_SECONDARY,
            anchor="w"
        )
        self.model_label.pack(pady=(5, 15), padx=15, anchor="w")

        # Статус подключения
        connection_card = ctk.CTkFrame(
            self.info_panel,
            fg_color=SURFACE_ELEVATED,
            corner_radius=10
        )
        connection_card.pack(fill="x", padx=15, pady=(0, 15))

        connection_title = ctk.CTkLabel(
            connection_card,
            text="Подключение",
            font=("Helvetica", 14, "bold"),
            text_color=TEXT_PRIMARY,
            anchor="w"
        )
        connection_title.pack(pady=(15, 5), padx=15, anchor="w")

        self.connection_status_label = ctk.CTkLabel(
            connection_card,
            text="[] Подключено",
            font=("Helvetica", 12),
            text_color=SUCCESS,
            anchor="w"
        )
        self.connection_status_label.pack(pady=5, padx=15, anchor="w")

        # [OK] НОВОЕ: Метка последней синхронизации
        self.last_sync_label = ctk.CTkLabel(
            connection_card,
            text="Последняя синх.: -",
            font=("Helvetica", 11),
            text_color=TEXT_SECONDARY,
            anchor="w"
        )
        self.last_sync_label.pack(pady=(0, 15), padx=15, anchor="w")

        # Кнопка меню (заменяет ESC)
        # menu_button = ctk.CTkButton(
        #     self.info_panel,
        #     text="[ МЕНЮ ]",
        #     font=("Helvetica", 16, "bold"),
        #     fg_color=ACCENT_PRIMARY,
        #     hover_color=ACCENT_HOVER,
        #     command=self._toggle_menu,
        #     width=260,
        #     height=45
        # )
        # menu_button.pack(fill="x", padx=15, pady=(0, 15))

        # Скрытая панель меню (появляется при нажатии на кнопку)
        # self.menu_panel = ctk.CTkFrame(
        #     self.info_panel,
        #     fg_color=SURFACE_ELEVATED,
        #     corner_radius=10
        # )
        # Не отображаем панель изначально (она скрыта)

        # Кнопки в меню
        # sync_menu_btn = ctk.CTkButton(
        #     self.menu_panel,
        #     text="[refresh] Синхронизировать",
        #     font=("Helvetica", 14),
        #     fg_color=ACCENT_PRIMARY,
        #     hover_color=ACCENT_HOVER,
        #     command=self._force_sync_inline,
        #     width=230,
        #     height=40
        # )
        # sync_menu_btn.pack(padx=15, pady=(15, 5))
        #
        # stats_menu_btn = ctk.CTkButton(
        #     self.menu_panel,
        #     text="[i] Статистика",
        #     font=("Helvetica", 14),
        #     fg_color=ACCENT_PRIMARY,
        #     hover_color=ACCENT_HOVER,
        #     command=self._show_stats_inline,
        #     width=230,
        #     height=40
        # )
        # stats_menu_btn.pack(padx=15, pady=5)
        #
        # exit_menu_btn = ctk.CTkButton(
        #     self.menu_panel,
        #     text="[X] Выход",
        #     font=("Helvetica", 14),
        #     fg_color=WARNING,
        #     hover_color=ACCENT_HOVER,
        #     command=self._on_closing,
        #     width=230,
        #     height=40
        # )
        # exit_menu_btn.pack(padx=15, pady=(5, 15))

        # Отслеживаем состояние меню
        self.menu_visible = False

    def _create_error_screen(self, error_message: str):
        """
        Создает экран ошибки с возможностью повтора.

        Args:
            error_message: Сообщение об ошибке
        """
        # Очищаем контейнер
        for widget in self.main_container.winfo_children():
            widget.destroy()

        # Центральный контейнер
        center_frame = ctk.CTkFrame(
            self.main_container,
            fg_color=TRANSPARENT
        )
        center_frame.place(relx=0.5, rely=0.5, anchor="center")

        # Иконка ошибки
        error_icon = ctk.CTkLabel(
            center_frame,
            text="WARNING",
            font=("Helvetica", 72),
            text_color=ERROR
        )
        error_icon.pack(pady=(0, 20))

        # Заголовок
        title_label = ctk.CTkLabel(
            center_frame,
            text="Ошибка подключения",
            font=("Helvetica", 28, "bold"),
            text_color=TEXT_PRIMARY
        )
        title_label.pack(pady=(0, 10))

        # Сообщение об ошибке
        error_label = ctk.CTkLabel(
            center_frame,
            text=error_message,
            font=("Helvetica", 14),
            text_color=TEXT_SECONDARY,
            wraplength=600
        )
        error_label.pack(pady=(0, 40))

        # Кнопки
        button_frame = ctk.CTkFrame(center_frame, fg_color=TRANSPARENT)
        button_frame.pack()

        retry_button = ctk.CTkButton(
            button_frame,
            text="Повторить",
            font=("Helvetica", 14, "bold"),
            fg_color=ACCENT_PRIMARY,
            hover_color=ACCENT_HOVER,
            command=self._retry_initialization,
            width=150,
            height=40
        )
        retry_button.pack(side="left", padx=10)

        settings_button = ctk.CTkButton(
            button_frame,
            text="Настройки",
            font=("Helvetica", 14),
            fg_color=SURFACE_RAISED,
            hover_color=SURFACE_ELEVATED,
            command=self._show_settings,
            width=150,
            height=40
        )
        settings_button.pack(side="left", padx=10)

        # Проверяем наличие локальных данных для автономного режима
        if self.sync_manager and self.sync_manager.has_local_data():
            offline_button = ctk.CTkButton(
                button_frame,
                text="Автономный режим",
                font=("Helvetica", 14),
                fg_color=WARNING,
                hover_color=ACCENT_HOVER,
                command=self._start_offline_mode,
                width=180,
                height=40
            )
            offline_button.pack(side="left", padx=10)

    def _create_key_setup_error_screen(self):
        """
        Создает специальный экран ошибки для отсутствующего ключа шифрования.

        Показывает понятные инструкции по настройке ключа с возможностью повтора.
        """
        # Очищаем контейнер
        for widget in self.main_container.winfo_children():
            widget.destroy()

        # Центральный контейнер
        center_frame = ctk.CTkFrame(
            self.main_container,
            fg_color=TRANSPARENT
        )
        center_frame.place(relx=0.5, rely=0.5, anchor="center")

        # Иконка ключа
        key_icon = ctk.CTkLabel(
            center_frame,
            text="",
            font=("Helvetica", 72)
        )
        key_icon.pack(pady=(0, 20))

        # Заголовок
        title_label = ctk.CTkLabel(
            center_frame,
            text="Требуется ключ шифрования",
            font=("Helvetica", 28, "bold"),
            text_color=TEXT_PRIMARY
        )
        title_label.pack(pady=(0, 10))

        # Описание проблемы
        description_label = ctk.CTkLabel(
            center_frame,
            text="Клиентское приложение не может запуститься без ключа шифрования.\n"
                 "Ключ должен быть скопирован с компьютера с Admin приложением.",
            font=("Helvetica", 14),
            text_color=TEXT_SECONDARY,
            wraplength=700,
            justify="center"
        )
        description_label.pack(pady=(0, 30))

        # Инструкция (в рамке)
        instruction_card = ctk.CTkFrame(
            center_frame,
            fg_color=SURFACE_RAISED,
            corner_radius=10
        )
        instruction_card.pack(pady=(0, 30), padx=40)

        instruction_title = ctk.CTkLabel(
            instruction_card,
            text="Как настроить:",
            font=("Helvetica", 16, "bold"),
            text_color=ACCENT_PRIMARY,
            anchor="w"
        )
        instruction_title.pack(pady=(20, 10), padx=20, anchor="w")

        # Шаги настройки
        import platform
        is_windows = platform.system() == "Windows"

        step1_text = "1. На компьютере с Admin приложением найдите файл ключа:"
        step1_path = "   data/.face_db_key  или  .face_db_key"

        step2_text = "2. Скопируйте этот файл на Client компьютер в одну из папок:"
        step2_path1 = "   data/client/.face_db_key  (рекомендуется)"
        step2_path2 = "   client/.face_db_key  (альтернатива)"

        step3_text = "3. Команда для копирования:"
        if is_windows:
            step3_cmd = "   copy data\\.face_db_key data\\client\\.face_db_key"
        else:
            step3_cmd = "   cp data/.face_db_key data/client/.face_db_key"

        step4_text = "4. Нажмите 'Повторить' для перезапуска инициализации"

        steps_text = f"{step1_text}\n{step1_path}\n\n{step2_text}\n{step2_path1}\n{step2_path2}\n\n{step3_text}\n{step3_cmd}\n\n{step4_text}"

        steps_label = ctk.CTkLabel(
            instruction_card,
            text=steps_text,
            font=("Courier", 12),
            text_color=TEXT_SECONDARY,
            anchor="w",
            justify="left"
        )
        steps_label.pack(pady=(0, 20), padx=20, anchor="w")

        # Кнопки
        button_frame = ctk.CTkFrame(center_frame, fg_color=TRANSPARENT)
        button_frame.pack()

        retry_button = ctk.CTkButton(
            button_frame,
            text="Повторить",
            font=("Helvetica", 14, "bold"),
            fg_color=ACCENT_PRIMARY,
            hover_color=ACCENT_HOVER,
            command=self._retry_initialization,
            width=150,
            height=40
        )
        retry_button.pack(side="left", padx=10)

        quit_button = ctk.CTkButton(
            button_frame,
            text="Выход",
            font=("Helvetica", 14),
            fg_color=SURFACE_RAISED,
            hover_color=SURFACE_ELEVATED,
            command=self._on_closing,
            width=150,
            height=40
        )
        quit_button.pack(side="left", padx=10)

    def _update_status(self, message: str, progress: float = None):
        """
        Обновляет статус на экране инициализации.

        Args:
            message: Сообщение статуса
            progress: Прогресс (0.0-1.0) или None
        """
        if self.status_label:
            self.status_label.configure(text=message)

        if progress is not None and hasattr(self, 'progress_bar'):
            self.progress_bar.set(progress)

        self.update()

    def _start_initialization(self):
        """Запускает процесс инициализации приложения."""
        logger.info("Starting initialization...")

        try:
            # Этап 1: Инициализация менеджера синхронизации
            self._update_status("Подключение к Sync Server...", 0.1)
            server_url = self.config.get_server_url()

            self.sync_manager = ClientSyncManager(
                server_url=server_url,
                sync_interval_minutes=self.config.get_sync_interval_minutes(),
                on_sync_complete=self._on_sync_complete,
                on_model_changed=self._on_model_changed
            )

            # Этап 2: Проверка подключения к серверу
            self._update_status("Проверка доступности сервера...", 0.2)
            is_available, error = self.sync_manager.check_server_status()

            if not is_available:
                # Сервер недоступен - проверяем локальные данные
                if self.sync_manager.has_local_data():
                    logger.warning(f"Server unavailable, using local data: {error}")
                    self._start_offline_mode()
                    return
                else:
                    raise Exception(f"Sync Server недоступен и локальные данные отсутствуют:\n{error}")

            # Этап 3: Проверка наличия ключа шифрования
            # Simplified key management: Client requires pre-distributed key file
            # No automatic server retrieval - key must be manually copied from Admin app
            self._update_status("Проверка ключа шифрования...", 0.3)
            passphrase = get_passphrase()

            if not passphrase:
                # Key not found - show friendly error with setup instructions
                logger.error("Encryption key not found in Client context")
                self._create_key_setup_error_screen()
                return

            # Этап 4: Синхронизация данных
            self._update_status("Загрузка конфигурации...", 0.4)
            success, message = self.sync_manager.perform_full_sync()

            if not success:
                raise Exception(message)

            # Этап 5: Загрузка конфигурации
            self._update_status("Чтение конфигурации...", 0.6)
            config_data = self.sync_manager.load_local_config()
            if not config_data:
                raise Exception("Не удалось загрузить конфигурацию")

            model_name = config_data.get("model_name", "buffalo_l")
            similarity_threshold = config_data.get("recognition_threshold", 0.5)
            liveness_enabled = config_data.get("liveness_enabled", False)

            # Store model name for UI update after screen creation
            self.current_model_name = model_name

            # Этап 6: Инициализация движка распознавания
            self._update_status("Загрузка модели распознавания...", 0.7)
            self.recognition_engine = ClientRecognitionEngine(
                model_name=model_name,
                similarity_threshold=similarity_threshold,
                liveness_enabled=liveness_enabled
            )

            if not self.recognition_engine.load_model():
                raise Exception("Не удалось загрузить модель распознавания")

            # Этап 7: Загрузка базы данных
            self._update_status("Загрузка базы данных...", 0.85)
            db_path = ClientSyncManager.DB_FILE_PATH
            if not self.recognition_engine.load_database(db_path, passphrase):
                raise Exception("Не удалось загрузить базу данных")

            # Этап 8: Запуск фоновой синхронизации
            self._update_status("Запуск фоновой синхронизации...", 0.95)
            if self.config.is_auto_sync_enabled():
                self.sync_manager.start_background_sync()

            # Инициализация завершена - переходим к распознаванию
            self._update_status("Готово!", 1.0)
            self.after(500, self._start_recognition)

        except Exception as e:
            logger.error(f"Initialization failed: {e}", exc_info=True)
            self._create_error_screen(str(e))

    def _start_offline_mode(self):
        """Запускает приложение в автономном режиме с локальными данными."""
        logger.info("Starting in OFFLINE mode...")
        self.is_offline_mode = True

        try:
            # Получаем кодовую фразу
            passphrase = get_passphrase()
            if not passphrase:
                raise Exception("Не удалось получить кодовую фразу")

            # Загружаем локальную конфигурацию
            config_data = self.sync_manager.load_local_config()
            if not config_data:
                raise Exception("Локальная конфигурация не найдена")

            model_name = config_data.get("model_name", "buffalo_l")
            similarity_threshold = config_data.get("recognition_threshold", 0.5)
            liveness_enabled = config_data.get("liveness_enabled", False)

            # Инициализируем распознавание
            self.recognition_engine = ClientRecognitionEngine(
                model_name=model_name,
                similarity_threshold=similarity_threshold,
                liveness_enabled=liveness_enabled
            )

            if not self.recognition_engine.load_model():
                raise Exception("Не удалось загрузить модель")

            db_path = ClientSyncManager.DB_FILE_PATH
            if not self.recognition_engine.load_database(db_path, passphrase):
                raise Exception("Не удалось загрузить базу данных")

            # Переходим к распознаванию
            self._start_recognition()

        except Exception as e:
            logger.error(f"Offline mode failed: {e}", exc_info=True)
            self._create_error_screen(f"Ошибка автономного режима:\n{str(e)}")

    def _start_recognition(self):
        """Запускает экран распознавания с видеопотоком."""
        logger.info("Starting recognition...")
        self.current_state = "recognition"

        # Создаем экран распознавания
        self._create_recognition_screen()

        # ИСПРАВЛЕНИЕ: Обновляем model label с текущей моделью
        if hasattr(self, 'current_model_name') and self.model_label:
            self.model_label.configure(text=f"Модель: {self.current_model_name}")
            logger.info(f"Model label updated to: {self.current_model_name}")

        # Обновляем статус подключения
        if self.is_offline_mode:
            self.connection_status_label.configure(
                text="Автономный режим",
                text_color=WARNING
            )
        else:
            self.connection_status_label.configure(
                text="[] Подключено",
                text_color=SUCCESS
            )

        # Открываем камеру
        camera_id = self.config.get_camera_id()
        self.cap = cv2.VideoCapture(camera_id)

        if not self.cap.isOpened():
            logger.error(f"Failed to open camera {camera_id}")
            self._create_error_screen(f"Не удалось открыть камеру #{camera_id}")
            return

        # Устанавливаем разрешение
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        self.is_running = True

        # Запускаем цикл обновления кадров
        self._update_frame()

        # Обновляем счетчик БД
        self._update_db_count()

        logger.info("Recognition started")

    def _update_frame(self):
        """Главный цикл обработки видеопотока."""
        if not self.is_running or self.cap is None:
            return

        try:
            ret, frame = self.cap.read()
            if not ret:
                logger.error("Failed to read frame from camera")
                self._stop_recognition()
                return

            # Обработка кадра (распознавание + отрисовка)
            processed_frame, faces_count, fps = self.recognition_engine.process_frame(frame)

            # Обновляем статистику
            if self.config.should_display_fps():
                self.fps_label.configure(text=f"FPS: {fps:.1f}")
            self.faces_label.configure(text=f"Лиц обнаружено: {faces_count}")

            # Конвертируем BGR -> RGB
            frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)

            # Масштабируем для Canvas
            canvas_width = self.video_canvas.winfo_width()
            canvas_height = self.video_canvas.winfo_height()

            if canvas_width <= 1:
                canvas_width = 800
            if canvas_height <= 1:
                canvas_height = 600

            # Вычисляем aspect ratio
            frame_h, frame_w = frame_rgb.shape[:2]
            aspect_ratio = frame_w / frame_h
            canvas_aspect_ratio = canvas_width / canvas_height

            if aspect_ratio > canvas_aspect_ratio:
                new_width = canvas_width
                new_height = int(new_width / aspect_ratio)
            else:
                new_height = canvas_height
                new_width = int(new_height * aspect_ratio)

            # Resize
            frame_resized = cv2.resize(
                frame_rgb,
                (new_width, new_height),
                interpolation=cv2.INTER_LINEAR
            )

            # Конвертируем в PIL Image
            img = Image.fromarray(frame_resized)
            photo = ImageTk.PhotoImage(image=img)

            # Обновляем Canvas
            self.video_canvas.delete("all")
            x_offset = (canvas_width - new_width) // 2
            y_offset = (canvas_height - new_height) // 2
            self.video_canvas.create_image(
                x_offset,
                y_offset,
                anchor="nw",
                image=photo
            )
            self.video_canvas.image = photo

        except Exception as e:
            logger.error(f"Error in _update_frame: {e}", exc_info=True)

        finally:
            # Планируем следующее обновление
            if self.is_running:
                self.update_id = self.after(self.UPDATE_INTERVAL, self._update_frame)

    def _update_db_count(self):
        """Обновляет счетчик записей в базе данных."""
        if self.recognition_engine:
            count = self.recognition_engine.get_database_count()
            self.db_count_label.configure(text=f"Записей в БД: {count}")

    def _stop_recognition(self):
        """Останавливает распознавание и освобождает камеру."""
        self.is_running = False

        if self.update_id:
            self.after_cancel(self.update_id)
            self.update_id = None

        if self.cap:
            self.cap.release()
            self.cap = None

        # ИСПРАВЛЕНИЕ: Проверяем что canvas существует перед очисткой
        if self.video_canvas:
            try:
                self.video_canvas.delete("all")
            except Exception as e:
                logger.debug(f"Error clearing canvas (already destroyed): {e}")

        logger.info("Recognition stopped")

    def _on_sync_complete(self, success: bool, message: str):
        """
        Callback при завершении синхронизации.

        Args:
            success: Успешность синхронизации
            message: Сообщение о результате
        """
        logger.info(f"Sync complete: success={success}, message={message}")

        # [OK] НОВОЕ: Обновляем метку последней синхронизации
        if success:
            from datetime import datetime
            now = datetime.now()
            time_str = now.strftime("%H:%M:%S")
            if hasattr(self, 'last_sync_label') and self.last_sync_label:
                self.last_sync_label.configure(text=f"Последняя синх.: {time_str}")

        if success and self.current_state == "recognition":
            # Перезагружаем базу данных
            passphrase = get_passphrase()
            if passphrase and self.recognition_engine:
                db_path = ClientSyncManager.DB_FILE_PATH
                self.recognition_engine.load_database(db_path, passphrase)
                self._update_db_count()

    def _on_model_changed(self, new_model_name: str):
        """
        Callback при изменении модели распознавания.

        Args:
            new_model_name: Новое название модели
        """
        logger.info(f"Model changed to: {new_model_name}")

        if self.recognition_engine:
            # Горячая замена модели
            success = self.recognition_engine.reload_model(new_model_name)

            if success:
                logger.info(f"Model reloaded successfully, now reloading database...")

                # КРИТИЧНО: После смены модели нужно перезагрузить БД!
                # Embeddings от разных моделей несовместимы
                passphrase = get_passphrase()
                db_path = ClientSyncManager.DB_FILE_PATH

                if self.recognition_engine.load_database(db_path, passphrase):
                    logger.info("Database reloaded successfully with new model")
                else:
                    logger.error("Failed to reload database after model change")

                # ИСПРАВЛЕНИЕ: Обновляем сохраненное имя модели
                self.current_model_name = new_model_name

                # Обновляем UI
                if hasattr(self, 'model_label') and self.model_label:
                    self.model_label.configure(text=f"Модель: {new_model_name}")
                    logger.info(f"UI updated: model label = {new_model_name}")

                # Обновляем счетчик БД
                self._update_db_count()
            else:
                logger.error(f"Failed to reload model to {new_model_name}")

    def _toggle_menu(self):
        """Переключает видимость выпадающего меню."""
        if self.menu_visible:
            # Скрыть меню
            self.menu_panel.pack_forget()
            self.menu_visible = False
            logger.info("Menu hidden")
        else:
            # Показать меню
            self.menu_panel.pack(fill="x", padx=15, pady=(0, 15))
            self.menu_visible = True
            logger.info("Menu shown")

    def _force_sync_inline(self):
        """Принудительная синхронизация с сервером (inline версия)."""
        logger.info("Force sync requested from inline menu")

        # Проверяем наличие sync_manager
        if not self.sync_manager:
            self._update_status("Ошибка: синхронизация недоступна в автономном режиме")
            return

        # Обновляем статус
        self._update_status("Синхронизация с сервером...")

        # Выполняем синхронизацию
        success, message = self.sync_manager.perform_full_sync()

        if success:
            logger.info("Force sync completed successfully")
        else:
            logger.warning(f"Force sync failed: {message}")

        # Обновляем статус
        self._update_status(message)

    def _show_stats_inline(self):
        """Показывает статистику сессии (inline версия)."""
        logger.info("Statistics requested from inline menu")

        # Создаем окно статистики
        stats_dialog = ctk.CTkToplevel(self)
        stats_dialog.title("Статистика")
        stats_dialog.geometry("500x400")

        # Центрируем окно
        stats_dialog.update_idletasks()
        x = self.winfo_x() + (self.winfo_width() // 2) - (500 // 2)
        y = self.winfo_y() + (self.winfo_height() // 2) - (400 // 2)
        stats_dialog.geometry(f"+{x}+{y}")

        # Делаем окно модальным
        stats_dialog.transient(self)
        stats_dialog.grab_set()

        # Получаем статистику из recognition_engine
        if self.recognition_engine:
            fps = self.recognition_engine.fps
            total_faces = self.recognition_engine.total_faces_detected
            processing_time = self.recognition_engine.total_processing_time
        else:
            fps = 0
            total_faces = 0
            processing_time = 0

        # Контейнер для статистики
        stats_container = ctk.CTkFrame(stats_dialog, fg_color=TRANSPARENT)
        stats_container.pack(expand=True, fill="both", padx=20, pady=20)

        # Заголовок
        title_label = ctk.CTkLabel(
            stats_container,
            text="Статистика сессии",
            font=("Helvetica", 20, "bold"),
            text_color=TEXT_PRIMARY
        )
        title_label.pack(pady=(0, 20))

        # Статистика
        stats_frame = ctk.CTkFrame(stats_container, fg_color=SURFACE_RAISED, corner_radius=10)
        stats_frame.pack(fill="both", expand=True)

        stats_text = [
            f"FPS: {fps:.1f}",
            f"Всего обнаружено лиц: {total_faces}",
            f"Общее время обработки: {processing_time:.2f}s",
        ]

        for stat in stats_text:
            stat_label = ctk.CTkLabel(
                stats_frame,
                text=stat,
                font=("Helvetica", 14),
                text_color=TEXT_SECONDARY,
                anchor="w"
            )
            stat_label.pack(pady=10, padx=20, anchor="w")

        # Кнопка закрыть
        close_button = ctk.CTkButton(
            stats_container,
            text="Закрыть",
            font=("Helvetica", 14),
            fg_color=ACCENT_PRIMARY,
            hover_color=ACCENT_HOVER,
            command=stats_dialog.destroy,
            width=200,
            height=40
        )
        close_button.pack(pady=(20, 0))

    def _show_menu(self, event=None):
        """Показывает меню приложения (вызывается по ESC) - DEPRECATED, используйте _toggle_menu."""
        logger.info("Menu requested (deprecated ESC handler)")

        # Создаем модальное окно
        menu_dialog = ctk.CTkToplevel(self)
        menu_dialog.title("Меню клиента")
        menu_dialog.geometry("400x300")

        # Центрируем окно
        menu_dialog.update_idletasks()
        x = self.winfo_x() + (self.winfo_width() // 2) - (400 // 2)
        y = self.winfo_y() + (self.winfo_height() // 2) - (300 // 2)
        menu_dialog.geometry(f"+{x}+{y}")

        # Делаем окно модальным
        menu_dialog.transient(self)
        menu_dialog.grab_set()
        menu_dialog.focus_set()

        # Контейнер для кнопок
        button_container = ctk.CTkFrame(menu_dialog, fg_color=TRANSPARENT)
        button_container.pack(expand=True, fill="both", padx=20, pady=20)

        # Заголовок
        title_label = ctk.CTkLabel(
            button_container,
            text="Меню клиента",
            font=("Helvetica", 20, "bold"),
            text_color=TEXT_PRIMARY
        )
        title_label.pack(pady=(0, 20))

        # Кнопки меню
        button_width = 250
        button_height = 40
        button_padding = 10

        # Кнопка синхронизации
        sync_button = ctk.CTkButton(
            button_container,
            text="Синхронизировать данные",
            font=("Helvetica", 14),
            fg_color=ACCENT_PRIMARY,
            hover_color=ACCENT_HOVER,
            command=lambda: self._force_sync(menu_dialog),
            width=button_width,
            height=button_height
        )
        sync_button.pack(pady=button_padding)

        # Кнопка статистики
        stats_button = ctk.CTkButton(
            button_container,
            text="Статистика",
            font=("Helvetica", 14),
            fg_color=ACCENT_PRIMARY,
            hover_color=ACCENT_HOVER,
            command=lambda: self._show_stats(menu_dialog),
            width=button_width,
            height=button_height
        )
        stats_button.pack(pady=button_padding)

        # Кнопка выхода
        exit_button = ctk.CTkButton(
            button_container,
            text="Выход",
            font=("Helvetica", 14),
            fg_color=WARNING,
            hover_color=ACCENT_HOVER,
            command=lambda: self._exit_from_menu(menu_dialog),
            width=button_width,
            height=button_height
        )
        exit_button.pack(pady=button_padding)

        # Кнопка закрыть меню
        close_button = ctk.CTkButton(
            button_container,
            text="Закрыть меню",
            font=("Helvetica", 14),
            fg_color=SURFACE_RAISED,
            hover_color=ACCENT_HOVER,
            command=menu_dialog.destroy,
            width=button_width,
            height=button_height
        )
        close_button.pack(pady=button_padding)

        # Обработка ESC для закрытия меню
        menu_dialog.bind("<Escape>", lambda e: menu_dialog.destroy())

    def _force_sync(self, dialog):
        """
        Принудительная синхронизация с сервером.

        Args:
            dialog: Окно меню для закрытия
        """
        # Закрываем меню
        dialog.destroy()

        logger.info("Force sync requested from menu")

        # Проверяем наличие sync_manager
        if not self.sync_manager:
            self._update_status("Ошибка: синхронизация недоступна в автономном режиме")
            return

        # Обновляем статус
        self._update_status("Синхронизация с сервером...")

        # Выполняем синхронизацию
        success, message = self.sync_manager.perform_full_sync()

        if success:
            logger.info("Force sync completed successfully")

            # Перезагружаем базу данных
            try:
                passphrase = get_passphrase()
                db_path = ClientSyncManager.DB_FILE_PATH

                if self.recognition_engine:
                    self.recognition_engine.load_database(db_path, passphrase)

                    # Обновляем счетчик записей
                    count = self.recognition_engine.get_database_count()
                    if hasattr(self, 'db_count_label') and self.db_count_label:
                        self.db_count_label.configure(text=f"Записей в БД: {count}")

                    self._update_status(f"Синхронизация завершена: {count} записей")
                else:
                    self._update_status("Синхронизация завершена")

            except Exception as e:
                logger.error(f"Failed to reload database after sync: {e}")
                self._update_status(f"Ошибка перезагрузки БД: {e}")

        else:
            logger.error(f"Force sync failed: {message}")
            self._update_status(f"Ошибка синхронизации: {message}")

    def _show_stats(self, dialog):
        """
        Показывает статистику сессии.

        Args:
            dialog: Окно меню для закрытия
        """
        # Закрываем меню
        dialog.destroy()

        logger.info("Statistics requested from menu")

        # Создаем окно статистики
        stats_dialog = ctk.CTkToplevel(self)
        stats_dialog.title("Статистика")
        stats_dialog.geometry("500x400")

        # Центрируем окно
        stats_dialog.update_idletasks()
        x = self.winfo_x() + (self.winfo_width() // 2) - (500 // 2)
        y = self.winfo_y() + (self.winfo_height() // 2) - (400 // 2)
        stats_dialog.geometry(f"+{x}+{y}")

        # Делаем окно модальным
        stats_dialog.transient(self)
        stats_dialog.grab_set()
        stats_dialog.focus_set()

        # Контейнер для статистики
        stats_container = ctk.CTkFrame(stats_dialog, fg_color=TRANSPARENT)
        stats_container.pack(expand=True, fill="both", padx=30, pady=30)

        # Заголовок
        title_label = ctk.CTkLabel(
            stats_container,
            text="Статистика сессии",
            font=("Helvetica", 22, "bold"),
            text_color=TEXT_PRIMARY
        )
        title_label.pack(pady=(0, 20))

        # Собираем статистику
        stats_data = []

        # Записи в базе данных
        if self.recognition_engine:
            db_count = self.recognition_engine.get_database_count()
            stats_data.append(("Записей в базе данных:", str(db_count)))

            # Модель
            model_name = self.recognition_engine.model_name
            stats_data.append(("Модель распознавания:", model_name))

            # Порог схожести
            threshold = self.recognition_engine.similarity_threshold
            stats_data.append(("Порог схожести:", f"{threshold:.2f}"))

            # FPS
            current_fps = self.recognition_engine.current_fps
            if current_fps > 0:
                stats_data.append(("FPS:", f"{current_fps:.1f}"))
        else:
            stats_data.append(("Движок распознавания:", "Не загружен"))

        # Режим работы
        mode = "Автономный" if self.is_offline_mode else "Онлайн"
        stats_data.append(("Режим работы:", mode))

        # Сервер синхронизации
        if self.sync_manager and not self.is_offline_mode:
            server_url = self.config.get_server_url()
            stats_data.append(("Сервер:", server_url))

        # Отображаем статистику
        for label_text, value_text in stats_data:
            row_frame = ctk.CTkFrame(stats_container, fg_color=SURFACE_RAISED)
            row_frame.pack(fill="x", pady=5)

            label = ctk.CTkLabel(
                row_frame,
                text=label_text,
                font=("Helvetica", 14, "bold"),
                text_color=TEXT_SECONDARY,
                anchor="w"
            )
            label.pack(side="left", padx=15, pady=10)

            value = ctk.CTkLabel(
                row_frame,
                text=value_text,
                font=("Helvetica", 14),
                text_color=TEXT_PRIMARY,
                anchor="e"
            )
            value.pack(side="right", padx=15, pady=10)

        # Кнопка закрытия
        close_button = ctk.CTkButton(
            stats_container,
            text="Закрыть",
            font=("Helvetica", 14),
            fg_color=ACCENT_PRIMARY,
            hover_color=ACCENT_HOVER,
            command=stats_dialog.destroy,
            width=200,
            height=40
        )
        close_button.pack(pady=(20, 0))

        # Обработка ESC для закрытия
        stats_dialog.bind("<Escape>", lambda e: stats_dialog.destroy())

    def _exit_from_menu(self, dialog):
        """
        Выход из приложения через меню.

        Args:
            dialog: Окно меню для закрытия
        """
        logger.info("Exit requested from menu")
        dialog.destroy()
        self._on_closing()

    def _show_settings(self):
        """Показывает окно настроек."""
        # TODO: Реализовать окно настроек
        logger.info("Settings requested")

    def _retry_initialization(self):
        """Повторяет инициализацию после ошибки."""
        logger.info("Retrying initialization...")
        self.is_offline_mode = False
        self._create_init_screen()
        self.after(500, self._start_initialization)

    def cleanup(self):
        """Очистка ресурсов при закрытии приложения."""
        logger.info("Cleaning up...")

        self._stop_recognition()

        if self.sync_manager:
            self.sync_manager.cleanup()

        if self.recognition_engine:
            self.recognition_engine.cleanup()

        logger.info("Cleanup complete")

    def run(self):
        """Запускает главный цикл приложения."""
        try:
            self.protocol("WM_DELETE_WINDOW", self._on_closing)
            self.mainloop()
        except Exception as e:
            logger.error(f"Application error: {e}", exc_info=True)
        finally:
            self.cleanup()

    def _on_closing(self):
        """Обработчик закрытия окна."""
        logger.info("Application closing...")
        self.cleanup()
        self.destroy()


def main():
    """Точка входа в приложение."""
    logger.info("=" * 60)
    logger.info("Face Recognition Client Application")
    logger.info("=" * 60)

    app = ClientApp()
    app.run()


if __name__ == "__main__":
    main()
