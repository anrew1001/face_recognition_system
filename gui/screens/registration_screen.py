"""
Экран регистрации новых лиц в систему распознавания.
Позволяет захватывать несколько фотографий одного человека и добавлять их в базу данных.
"""

import logging
import os
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Optional, List
from tkinter import messagebox

import cv2
import numpy as np
import customtkinter as ctk
from PIL import Image, ImageTk

# Подавляем warning от customtkinter о том, что ImageTk.PhotoImage не поддерживает HiDPI
# Это ожидаемое поведение для Canvas - CTkImage не работает с Canvas
warnings.filterwarnings('ignore', message='.*CTkImage.*', category=UserWarning)

from gui.screens.base_screen import BaseScreen
from gui.components.status_bar import StatusBar
from gui.components.loading import LoadingOverlay
from gui.utils.opencv_text import put_cyrillic_text
from config.colors import *
from config.spacing import *
from config.typography import *
from database import IdentityDatabase
from config.encryption_config import get_passphrase
from config.settings_manager import settings

logger = logging.getLogger(__name__)


class RegistrationScreen(BaseScreen):
    """
    Экран регистрации новых лиц.

    Workflow:
    1. Пользователь вводит имя
    2. Наводит камеру на лицо (видит preview с рамкой)
    3. Нажимает "Захватить кадр" до 5 раз
    4. Нажимает "Сохранить в базу"

    При сохранении:
    - Создается папка known/personN/
    - Сохраняются фото как person_N_1.jpg, person_N_2.jpg и т.д.
    - Запускается scripts/build_database.py
    - Папка known/ очищается после успеха
    """

    # Константы для обработки видео
    MAX_PROCESS_DIM = 480  # Downscale до 480px для обработки
    UPDATE_INTERVAL = 30  # Интервал обновления GUI в мс

    # Константы InsightFace
    DETECTION_SIZE = (320, 320)  # Оптимизировано для M1
    CTX_ID = -1  # CPU inference

    # Константы регистрации
    MAX_PHOTOS = 3  # Максимум фотографий для одного человека
    MIN_PHOTOS = 1  # Минимум фотографий для регистрации

    # Цвета для bounding boxes (BGR format для OpenCV)
    COLOR_GOOD = (69, 167, 40)  # Зеленый - одно лицо обнаружено
    COLOR_WARN = (20, 126, 253)  # Оранжевый - предупреждение
    COLOR_ERROR = (69, 53, 220)  # Красный - ошибка

    # Размеры UI
    SIDEBAR_WIDTH = 360  # Увеличена ширина для лучшей читаемости
    THUMBNAIL_SIZE = 80

    def __init__(self, parent, main_window):
        """
        Инициализация экрана регистрации.

        Args:
            parent: Родительский виджет
            main_window: Ссылка на главное окно приложения
        """
        super().__init__(parent, main_window)

        # Состояние видео
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_running = False
        self.update_id: Optional[str] = None

        # Компоненты распознавания
        self.model = None  # InsightFace FaceAnalysis
        self.db = IdentityDatabase(max_embeddings_per_identity=5)

        # Настройки камеры
        self.camera_id = 0
        self.db_path = "data/identities.npz"

        # Состояние регистрации
        self.captured_photos: List[np.ndarray] = []  # Список захваченных фотографий (BGR format)
        self.current_frame: Optional[np.ndarray] = None  # Текущий кадр с камеры
        self.detected_faces_count = 0  # Количество обнаруженных лиц на текущем кадре

        # Создание GUI
        self._create_widgets()

        logger.info("RegistrationScreen initialized")

    def _create_widgets(self):
        """Создает виджеты экрана."""
        # Основной контейнер с двумя панелями (видео слева, управление справа)
        main_container = ctk.CTkFrame(self, fg_color=DARK_BG)
        main_container.pack(fill="both", expand=True)

        # Левая панель - видео
        self._create_video_panel(main_container)

        # Правая панель - управление
        self._create_control_panel(main_container)

        # StatusBar снизу
        self.status_bar = StatusBar(self)
        self.status_bar.pack(side="bottom", fill="x")

    def _create_video_panel(self, parent):
        """
        Создает левую панель с видео и кнопкой "Назад".

        Args:
            parent: Родительский виджет
        """
        video_panel = ctk.CTkFrame(parent, fg_color=TRANSPARENT)
        video_panel.pack(side="left", fill="both", expand=True, padx=(20, 10), pady=20)

        # Верхняя панель с кнопкой "Назад"
        header_frame = ctk.CTkFrame(video_panel, fg_color=TRANSPARENT)
        header_frame.pack(fill="x", pady=(0, 10))

        back_button = ctk.CTkButton(
            header_frame,
            text="Назад",
            font=("Roboto", 14),
            fg_color=ACCENT_PRIMARY,
            hover_color=ACCENT_HOVER,
            command=self._on_back_clicked,
            width=150,
            height=40,
            corner_radius=8
        )
        back_button.pack(side="left", padx=(0, 5))

        # Canvas для видео с рамкой
        video_container = ctk.CTkFrame(video_panel, fg_color=BG_SECONDARY, corner_radius=12)
        video_container.pack(fill="both", expand=True, padx=2, pady=2)

        self.video_canvas = ctk.CTkCanvas(
            video_container,
            bg=DARK_BG,
            highlightthickness=0
        )
        self.video_canvas.pack(fill="both", expand=True)

    def _create_control_panel(self, parent):
        """
        Создает правую панель с элементами управления.

        Args:
            parent: Родительский виджет
        """
        control_panel = ctk.CTkFrame(
            parent,
            fg_color=BG_SECONDARY,
            width=self.SIDEBAR_WIDTH,
            corner_radius=12
        )
        control_panel.pack(side="right", fill="y", padx=(10, 20), pady=20)
        control_panel.pack_propagate(False)  # Фиксированная ширина

        # Заголовок
        title_label = ctk.CTkLabel(
            control_panel,
            text="Регистрация\nнового лица",
            font=("Roboto", 22, "bold"),
            text_color=TEXT_PRIMARY,
            justify="center"
        )
        title_label.pack(pady=(24, 20))

        # Поле ввода имени
        name_label = ctk.CTkLabel(
            control_panel,
            text="Имя:",
            font=("Roboto", 14),
            text_color=TEXT_PRIMARY
        )
        name_label.pack(anchor="w", padx=20, pady=(0, 5))

        self.name_entry = ctk.CTkEntry(
            control_panel,
            font=("Roboto", 14),
            height=48,
            placeholder_text="Введите имя...",
            corner_radius=8,
            border_width=2,
            border_color=BORDER_DEFAULT
        )
        self.name_entry.pack(fill="x", padx=20, pady=(0, 20))

        # Обработчик для обновления состояния кнопки при вводе имени
        self.name_entry.bind("<KeyRelease>", lambda e: self._update_save_button_state())

        # Метка счетчика фотографий
        self.photo_count_label = ctk.CTkLabel(
            control_panel,
            text=f"Фотографий: 0/{self.MAX_PHOTOS}",
            font=("Roboto", 13),
            text_color=TEXT_SECONDARY
        )
        self.photo_count_label.pack(pady=(0, 12))

        # Кнопка захвата кадра
        self.capture_button = ctk.CTkButton(
            control_panel,
            text="Захватить кадр",
            font=("Roboto", 15, "bold"),
            fg_color=ACCENT_PRIMARY,
            hover_color=ACCENT_HOVER,
            command=self._capture_photo,
            height=50,
            corner_radius=10
        )
        self.capture_button.pack(fill="x", padx=20, pady=(0, 20))

        # Рамка для превью захваченных фото
        thumbnails_frame = ctk.CTkFrame(control_panel, fg_color=TRANSPARENT)
        thumbnails_frame.pack(fill="both", expand=True, padx=20, pady=(0, 20))

        # Создаем слоты для thumbnail
        self.thumbnail_labels: List[ctk.CTkLabel] = []
        for i in range(self.MAX_PHOTOS):
            # Создаем рамку для каждого thumbnail с номером
            thumb_container = ctk.CTkFrame(thumbnails_frame, fg_color=TRANSPARENT)
            thumb_container.pack(pady=5)

            # Номер слота
            number_label = ctk.CTkLabel(
                thumb_container,
                text=f"{i+1}.",
                font=("Roboto", 13),
                text_color=TEXT_TERTIARY,
                width=20
            )
            number_label.pack(side="left", padx=(0, 8))

            # Thumbnail
            thumb_label = ctk.CTkLabel(
                thumb_container,
                text="",
                width=self.THUMBNAIL_SIZE,
                height=self.THUMBNAIL_SIZE,
                fg_color=BG_TERTIARY,
                corner_radius=8
            )
            thumb_label.pack(side="left")
            self.thumbnail_labels.append(thumb_label)

        # Кнопка сохранения в базу
        self.save_button = ctk.CTkButton(
            control_panel,
            text="Сохранить в базу",
            font=("Roboto", 15, "bold"),
            fg_color=SUCCESS,
            hover_color="#3DB8B0",
            command=self._save_to_database,
            height=50,
            corner_radius=10,
            state="disabled"  # Изначально неактивна
        )
        self.save_button.pack(fill="x", padx=20, pady=(0, 20))

    def _setup_model(self) -> bool:
        """
        Инициализация модели InsightFace для детекции лиц.

        Returns:
            True если успешно, False при ошибке
        """
        try:
            # КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ: Используем model_name из настроек
            logger.info(f"=== SETUP MODEL DEBUG ===")
            logger.info(f"Settings file path: {settings._config_path}")
            logger.info(f"All settings: {settings.get_all()}")
            model_name = settings.get("model_name", "buffalo_l")
            logger.info(f"Loading InsightFace model: {model_name}")
            logger.info(f"========================")
            from insightface.app import FaceAnalysis

            self.model = FaceAnalysis(
                name=model_name,  # [OK] ИСПРАВЛЕНО: Теперь используем настройку, а не хардкод
                allowed_modules=['detection', 'recognition']
            )
            self.model.prepare(
                ctx_id=self.CTX_ID,
                det_size=self.DETECTION_SIZE
            )

            logger.info(
                f"[OK] InsightFace loaded: model={model_name}, det_size={self.DETECTION_SIZE}, "
                f"ctx_id={self.CTX_ID}"
            )

            # Обновление StatusBar
            self.status_bar.update_model_name(model_name)

            return True

        except Exception as e:
            logger.error(f"Model setup failed: {e}")
            self._show_error_message(f"Ошибка загрузки модели: {e}")
            return False

    def _downscale_frame(self, frame: np.ndarray) -> tuple:
        """
        Уменьшает кадр до MAX_PROCESS_DIM для обработки.

        Args:
            frame: Исходный кадр (HxWx3 BGR uint8)

        Returns:
            Tuple из (уменьшенный_кадр, scale_factor).
            scale_factor используется для масштабирования координат обратно.
        """
        h, w = frame.shape[:2]

        if max(h, w) > self.MAX_PROCESS_DIM:
            scale = self.MAX_PROCESS_DIM / float(max(h, w))
            proc_frame = cv2.resize(
                frame,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA
            )
            scale_factor = 1.0 / scale  # Масштаб от proc_frame к оригиналу
        else:
            proc_frame = frame
            scale_factor = 1.0

        return proc_frame, scale_factor

    def _process_frame(self, frame: np.ndarray, proc_frame: np.ndarray,
                      scale_factor: float) -> np.ndarray:
        """
        Обрабатывает кадр: детекция лиц и отрисовка рамок.

        Args:
            frame: Оригинальный кадр для отрисовки
            proc_frame: Уменьшенный кадр для обработки
            scale_factor: Коэффициент масштабирования

        Returns:
            Кадр с отрисованными bounding boxes и сообщениями
        """
        h, w = frame.shape[:2]

        # 1. Детекция лиц
        faces = self.model.get(proc_frame)
        self.detected_faces_count = len(faces)

        # 2. Определяем цвет рамки и сообщение
        if len(faces) == 0:
            bbox_color = self.COLOR_WARN
            message = "Лицо не обнаружено"
            message_color = self.COLOR_WARN
        elif len(faces) == 1:
            bbox_color = self.COLOR_GOOD
            message = "Лицо обнаружено - можно захватить"
            message_color = self.COLOR_GOOD
        else:
            bbox_color = self.COLOR_ERROR
            message = f"Обнаружено {len(faces)} лиц - должно быть одно"
            message_color = self.COLOR_ERROR

        # 3. Отрисовка bounding boxes
        for face in faces:
            # Получаем bbox и масштабируем к координатам оригинального кадра
            x1, y1, x2, y2 = [int(v * scale_factor) for v in face.bbox]

            # Гарантируем, что bbox внутри кадра
            x1 = max(0, min(x1, w))
            y1 = max(0, min(y1, h))
            x2 = max(0, min(x2, w))
            y2 = max(0, min(y2, h))

            # Рисуем bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                bbox_color,
                2,
            )

        # 4. Отображаем оверлей статуса с поддержкой кириллицы
        # Создаем полупрозрачный фон по центру кадра
        overlay = frame.copy()
        overlay_height = 120  # Увеличил высоту для PIL текста
        overlay_y = (h - overlay_height) // 2
        cv2.rectangle(overlay, (0, overlay_y), (w, overlay_y + overlay_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Определяем статус и текст
        if len(faces) == 0:
            status_text = "[!] Нет лица"
        elif len(faces) == 1:
            status_text = "[OK] Лицо обнаружено"
        else:
            status_text = f"[X] Несколько лиц ({len(faces)})"

        logger.debug(f"Registration status: {status_text}, faces: {len(faces)}")

        # Рисуем статус через PIL (с иконкой в тексте)
        # Приблизительное центрирование
        text_width_estimate = len(status_text) * 15
        text_x = (w - text_width_estimate) // 2
        text_y = overlay_y + 50  # Центрируем по вертикали

        logger.debug(f"Drawing text at ({text_x}, {text_y}): '{status_text}'")

        frame = put_cyrillic_text(
            frame,
            status_text,
            (text_x, text_y),
            font_size=36,
            color=message_color
        )

        logger.debug("[OK] Status text drawn successfully")

        # 5. Обновляем StatusBar
        self.status_bar.update_faces_count(len(faces))

        return frame

    def _update_frame(self):
        """
        Главный цикл обработки кадров.
        Вызывается периодически через after().
        """
        if not self.is_running or self.cap is None:
            return

        try:
            ret, frame = self.cap.read()
            if not ret:
                logger.error("Failed to read frame from camera")
                self._stop_camera()
                return

            # Сохраняем текущий кадр для захвата
            self.current_frame = frame.copy()

            # Уменьшаем кадр для обработки
            proc_frame, scale_factor = self._downscale_frame(frame)

            # Обрабатываем кадр (детекция + отрисовка)
            if self.model is not None:
                frame = self._process_frame(frame, proc_frame, scale_factor)

            # Конвертируем BGR -> RGB для отображения в tkinter
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Масштабируем для Canvas
            canvas_width = self.video_canvas.winfo_width()
            canvas_height = self.video_canvas.winfo_height()

            # Если Canvas еще не отрисовался, используем reqwidth/reqheight
            if canvas_width <= 1:
                canvas_width = self.video_canvas.winfo_reqwidth()
            if canvas_height <= 1:
                canvas_height = self.video_canvas.winfo_reqheight()

            # Минимальные размеры на случай если и reqwidth/reqheight не готовы
            if canvas_width <= 1:
                canvas_width = 640
            if canvas_height <= 1:
                canvas_height = 480

            # Вычисляем соотношение сторон
            frame_h, frame_w = frame_rgb.shape[:2]
            aspect_ratio = frame_w / frame_h
            canvas_aspect_ratio = canvas_width / canvas_height

            if aspect_ratio > canvas_aspect_ratio:
                # Кадр шире Canvas - масштабируем по ширине
                new_width = canvas_width
                new_height = int(canvas_width / aspect_ratio)
            else:
                # Кадр выше Canvas - масштабируем по высоте
                new_height = canvas_height
                new_width = int(canvas_height * aspect_ratio)

            # Изменяем размер для отображения
            # Используем INTER_LINEAR для лучшего качества при масштабировании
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

            # Сохраняем ссылку на изображение
            self.video_canvas.image = photo

        except Exception as e:
            logger.error(f"Error in _update_frame: {e}")

        finally:
            # Планируем следующее обновление
            if self.is_running:
                self.update_id = self.after(self.UPDATE_INTERVAL, self._update_frame)

    def _start_camera(self):
        """Запускает камеру и начинает обработку кадров."""
        if self.is_running:
            logger.warning("Camera already running")
            return

        try:
            # Инициализация модели
            if self.model is None:
                if not self._setup_model():
                    logger.error("Failed to setup model")
                    return

            # Открываем камеру
            self.cap = cv2.VideoCapture(self.camera_id)
            if not self.cap.isOpened():
                logger.error(f"Failed to open camera {self.camera_id}")
                self._show_error_message("Не удалось открыть камеру")
                return

            # Устанавливаем разрешение камеры (опционально)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

            self.is_running = True

            # Запускаем цикл обновления
            self._update_frame()

            logger.info("Camera started successfully")

        except Exception as e:
            logger.error(f"Failed to start camera: {e}")
            self._show_error_message(f"Ошибка запуска камеры: {e}")
            self.is_running = False

    def _stop_camera(self):
        """Останавливает камеру и обработку кадров."""
        if not self.is_running:
            return

        self.is_running = False

        # Отменяем запланированное обновление
        if self.update_id is not None:
            self.after_cancel(self.update_id)
            self.update_id = None

        # Освобождаем камеру
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        # Очищаем Canvas
        self.video_canvas.delete("all")

        logger.info("Camera stopped")

    def _capture_photo(self):
        """
        Захватывает текущий кадр как фотографию.
        Проверяет валидацию: ровно одно лицо, не превышен лимит фото.
        """
        # Проверка: камера работает
        if self.current_frame is None:
            self._show_error_message("Камера не активна")
            return

        # Проверка: ровно одно лицо
        if self.detected_faces_count != 1:
            if self.detected_faces_count == 0:
                self._show_error_message("Лицо не обнаружено")
            else:
                self._show_error_message(f"Обнаружено {self.detected_faces_count} лиц. Должно быть одно.")
            return

        # Проверка: не превышен лимит
        if len(self.captured_photos) >= self.MAX_PHOTOS:
            self._show_error_message(f"Достигнут лимит {self.MAX_PHOTOS} фотографий")
            return

        # Захватываем кадр
        captured_frame = self.current_frame.copy()
        self.captured_photos.append(captured_frame)

        # Обновляем UI
        self._update_photo_count()
        self._update_thumbnails()
        self._update_save_button_state()

        logger.info(f"Photo captured: {len(self.captured_photos)}/{self.MAX_PHOTOS}")

    def _update_photo_count(self):
        """Обновляет счетчик захваченных фотографий."""
        count = len(self.captured_photos)
        self.photo_count_label.configure(
            text=f"Фотографий захвачено: {count}/{self.MAX_PHOTOS}"
        )

    def _update_thumbnails(self):
        """Обновляет превью захваченных фотографий."""
        for i, thumb_label in enumerate(self.thumbnail_labels):
            if i < len(self.captured_photos):
                # Конвертируем BGR -> RGB
                photo_bgr = self.captured_photos[i]
                photo_rgb = cv2.cvtColor(photo_bgr, cv2.COLOR_BGR2RGB)

                # Изменяем размер для thumbnail
                photo_resized = cv2.resize(
                    photo_rgb,
                    (self.THUMBNAIL_SIZE, self.THUMBNAIL_SIZE),
                    interpolation=cv2.INTER_AREA
                )

                # Конвертируем в PIL и создаем PhotoImage
                img = Image.fromarray(photo_resized)
                photo = ImageTk.PhotoImage(image=img)

                # Обновляем label
                thumb_label.configure(image=photo, text="")
                thumb_label.image = photo  # Сохраняем ссылку
            else:
                # Пустой слот
                thumb_label.configure(image="", text="")
                thumb_label.image = None

    def _update_save_button_state(self):
        """Обновляет состояние кнопки "Сохранить в базу"."""
        # Кнопка активна если есть имя и минимум 1 фото
        name = self.name_entry.get().strip()
        has_photos = len(self.captured_photos) >= self.MIN_PHOTOS

        if name and has_photos:
            self.save_button.configure(state="normal")
        else:
            self.save_button.configure(state="disabled")

    def _validate_name(self, name: str) -> tuple:
        """
        Валидация имени.

        Args:
            name: Введенное имя

        Returns:
            Tuple (is_valid, error_message)
        """
        if not name:
            return False, "Имя не может быть пустым"

        if len(name) < 2:
            return False, "Имя должно содержать минимум 2 символа"

        # Проверка: только буквы, пробелы, дефисы
        if not all(c.isalpha() or c.isspace() or c == '-' for c in name):
            return False, "Имя должно содержать только буквы, пробелы и дефисы"

        return True, ""

    def _check_name_exists_in_database(self, name: str) -> bool:
        """
        Проверяет, существует ли имя в базе данных.

        Args:
            name: Имя для проверки

        Returns:
            True если имя существует, False если нет
        """
        try:
            # Проверяем существование файла базы данных
            if not Path(self.db_path).exists() and not Path(self.db_path + '.enc').exists():
                logger.info("Database file does not exist, name check passed")
                return False

            # Создаем временную копию базы для проверки
            temp_db = IdentityDatabase(max_embeddings_per_identity=5)

            # Получаем пароль для расшифровки
            passphrase = get_passphrase()

            # Загружаем базу данных
            temp_db.load(self.db_path, passphrase=passphrase)

            # Получаем список всех имен в базе
            existing_identities = temp_db.list_identities()

            # Проверяем наличие имени (регистронезависимая проверка)
            name_lower = name.lower()
            for existing_name in existing_identities.keys():
                if existing_name.lower() == name_lower:
                    logger.warning(f"Name '{name}' already exists in database as '{existing_name}'")
                    return True

            logger.info(f"Name '{name}' does not exist in database")
            return False

        except FileNotFoundError:
            # База данных не существует - имя точно не занято
            logger.info("Database file not found, name check passed")
            return False
        except Exception as e:
            # При ошибке загрузки базы - логируем и разрешаем регистрацию
            # (лучше разрешить, чем блокировать из-за технической ошибки)
            logger.error(f"Error checking name in database: {e}")
            logger.info("Allowing registration despite database check error")
            return False

    def _get_next_person_number(self) -> int:
        """
        Определяет следующий свободный номер персоны.

        Returns:
            Номер для новой персоны (1, 2, 3, ...)
        """
        known_dir = Path("known")
        known_dir.mkdir(exist_ok=True)

        existing = [
            d for d in known_dir.iterdir()
            if d.is_dir() and d.name.startswith("person")
        ]

        if not existing:
            return 1

        # Извлекаем номера из имен папок
        numbers = []
        for d in existing:
            try:
                num = int(d.name.replace("person", ""))
                numbers.append(num)
            except ValueError:
                continue

        if not numbers:
            return 1

        return max(numbers) + 1

    def _save_to_database(self):
        """
        Сохраняет захваченные фотографии в базу данных.

        Workflow:
        1. Валидация имени
        2. Проверка на дублирование имени
        3. Создание директории known/personN/
        4. Сохранение фотографий
        5. Запуск scripts/build_database.py с шифрованием
        6. Очистка папки known/
        7. Возврат в главное меню
        """
        # 1. Валидация имени
        name = self.name_entry.get().strip()
        is_valid, error_msg = self._validate_name(name)

        if not is_valid:
            self._show_error_message(error_msg)
            return

        # 2. Проверка на дублирование имени в базе данных
        if self._check_name_exists_in_database(name):
            self._show_error_message(
                f"Имя '{name}' уже существует в базе данных!\n"
                f"Пожалуйста, используйте другое имя."
            )
            return

        # 3. Проверка количества фотографий
        if len(self.captured_photos) < self.MIN_PHOTOS:
            self._show_error_message(
                f"Необходимо минимум {self.MIN_PHOTOS} фотографий"
            )
            return

        try:
            # 3. ОСТАНАВЛИВАЕМ КАМЕРУ для освобождения ресурсов
            logger.info("Stopping camera before database creation...")
            self._stop_camera()
            logger.info("Camera stopped successfully")

            # 4. Определяем номер персоны
            person_num = self._get_next_person_number()
            person_dir = Path(f"known/person{person_num}")

            # 5. Создаем директорию
            person_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Created directory: {person_dir}")

            # 6. Сохраняем имя в файл метаданных
            name_file = person_dir / "name.txt"
            with open(name_file, 'w', encoding='utf-8') as f:
                f.write(name)
            logger.info(f"Saved name to {name_file}: {name}")

            # 7. Сохраняем фотографии
            logger.info(f"Saving {len(self.captured_photos)} photos...")
            for i, photo in enumerate(self.captured_photos, 1):
                filename = f"person_{person_num}_{i}.jpg"
                filepath = person_dir / filename
                success = cv2.imwrite(str(filepath), photo)
                if success:
                    logger.info(f"Saved photo {i}/{len(self.captured_photos)}: {filepath}")
                else:
                    logger.error(f"Failed to save photo: {filepath}")
            logger.info("All photos saved successfully")

            # 8. Запускаем build_database.py
            logger.info("Starting build_database.py subprocess...")
            logger.info(f"Python executable: {sys.executable}")
            logger.info(f"Working directory: {os.getcwd()}")

            # Используем автоматическое шифрование
            env = os.environ.copy()
            passphrase = get_passphrase()

            if passphrase:
                env["FACE_DB_PASSPHRASE"] = passphrase
                logger.info("Using auto-generated passphrase for encryption")
            else:
                logger.warning("Encryption disabled - database will be saved unencrypted")

            # [OK] КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ: Передаем model_name из настроек в build_database.py
            # Это гарантирует, что база данных создается с правильной моделью
            logger.info(f"=== BUILD DATABASE DEBUG ===")
            logger.info(f"Reading settings file: {settings._config_path}")
            logger.info(f"Full settings content: {settings.get_all()}")
            model_name = settings.get("model_name", "buffalo_l")
            logger.info(f"Model from settings: {model_name}")
            logger.info(f"Calling build_database.py with --model {model_name}")
            logger.info(f"===========================")

            # Запускаем скрипт (используем sys.executable для правильного Python)
            logger.info("Executing subprocess...")
            result = subprocess.run(
                [sys.executable, "scripts/build_database.py", "--model", model_name],
                capture_output=True,
                text=True,
                env=env,
                timeout=120,  # Увеличен таймаут до 120 секунд
                cwd=os.getcwd()  # Явно указываем рабочую директорию
            )

            logger.info(f"Subprocess completed with return code: {result.returncode}")

            # Выводим ВЕСЬ stdout и stderr для диагностики
            logger.info(f"=== BUILD_DATABASE.PY OUTPUT ===")
            logger.info(f"STDOUT:\n{result.stdout}")
            if result.stderr:
                logger.info(f"STDERR:\n{result.stderr}")
            logger.info(f"================================")

            # 9. Проверяем результат
            if result.returncode == 0:
                logger.info("Database built successfully")
                logger.info(f"stdout: {result.stdout}")

                # 10. Очищаем папку known/
                logger.info("Cleaning up known/ directory...")
                shutil.rmtree("known")
                Path("known").mkdir(exist_ok=True)
                logger.info("Cleaned up known/ directory")

                # 11. Показываем сообщение об успехе
                logger.info(f"Registration completed successfully for '{name}'")
                self._show_success_message(f"Лицо '{name}' успешно добавлено в базу!")

                # 12. Возвращаемся в главное меню
                logger.info("Scheduling return to main menu...")
                self.after(2000, lambda: self.main_window.show_screen("main_menu"))
            else:
                # Ошибка при создании базы
                logger.error(f"build_database.py failed: {result.stderr}")
                self._show_error_message(
                    f"Ошибка создания базы данных:\n{result.stderr}"
                )

        except subprocess.TimeoutExpired:
            logger.error("build_database.py timed out")
            self._show_error_message("Превышено время ожидания создания базы")

        except PermissionError as e:
            logger.error(f"Permission error: {e}")
            self._show_error_message(
                "Недостаточно прав для создания файлов"
            )

        except Exception as e:
            logger.error(f"Failed to save to database: {e}", exc_info=True)
            self._show_error_message(f"Ошибка сохранения: {e}")

    def _show_error_message(self, message: str):
        """
        Показывает сообщение об ошибке во всплывающем окне.

        Args:
            message: Текст сообщения
        """
        logger.warning(f"Error message: {message}")
        messagebox.showerror("Ошибка регистрации", message)

    def _show_success_message(self, message: str):
        """
        Показывает сообщение об успехе во всплывающем окне.

        Args:
            message: Текст сообщения
        """
        logger.info(f"Success message: {message}")
        messagebox.showinfo("Успех", message)

    def _on_back_clicked(self):
        """Обработчик нажатия кнопки "Назад"."""
        # Останавливаем камеру
        self._stop_camera()

        # Очищаем захваченные фото
        self._reset_registration_state()

        # Переходим на главный экран
        self.main_window.show_screen("main_menu")

    def _reset_registration_state(self):
        """Сбрасывает состояние регистрации."""
        # Очищаем захваченные фото
        self.captured_photos.clear()

        # Очищаем поле ввода имени
        self.name_entry.delete(0, "end")

        # Обновляем UI
        self._update_photo_count()
        self._update_thumbnails()
        self._update_save_button_state()

        # Сбрасываем счетчик лиц
        self.detected_faces_count = 0

    def show(self):
        """
        Показывает экран и запускает камеру.
        Вызывается при переключении на этот экран.
        """
        super().show()

        # ВАЖНО: Обновляем геометрию виджетов перед запуском камеры
        # Это гарантирует что Canvas имеет правильные размеры для отрисовки
        self.update_idletasks()

        # Сбрасываем состояние при входе на экран
        self._reset_registration_state()

        # Запускаем камеру
        self._start_camera()

    def hide(self):
        """
        Скрывает экран и останавливает камеру.
        Вызывается при переключении на другой экран.
        """
        # Останавливаем камеру
        self._stop_camera()
        super().hide()

    def cleanup(self):
        """
        Очистка ресурсов экрана.
        Освобождает камеру и другие ресурсы.
        """
        self._stop_camera()
        self.captured_photos.clear()
        logger.info("RegistrationScreen cleanup completed")
