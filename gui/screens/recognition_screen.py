"""
Экран распознавания лиц в реальном времени.
Использует SimpleFaceRecognitionPipeline для детекции и распознавания.
"""

import logging
import os
import time
import warnings
from collections import deque
from pathlib import Path
from typing import Optional, Dict, Tuple, List

import cv2
import numpy as np
import customtkinter as ctk
from PIL import Image, ImageTk, ImageDraw, ImageFont

# Подавляем warning от customtkinter о том, что ImageTk.PhotoImage не поддерживает HiDPI
# Это ожидаемое поведение для Canvas - CTkImage не работает с Canvas
warnings.filterwarnings('ignore', message='.*CTkImage.*', category=UserWarning)

from gui.screens.base_screen import BaseScreen
from gui.components.status_bar import StatusBar
from gui.components.loading import LoadingOverlay
from config.colors import *
from config.spacing import *
from config.typography import *
from database import IdentityDatabase
from liveness import MediaPipeLivenessDetector
from config.encryption_config import get_passphrase
from config.settings_manager import settings

logger = logging.getLogger(__name__)


class RecognitionScreen(BaseScreen):
    """
    Экран распознавания лиц в реальном времени.

    Особенности:
    - Отображает видео с камеры в Canvas
    - Использует InsightFace для детекции и распознавания
    - Отрисовывает bounding boxes (зеленый = распознан, оранжевый = неизвестен)
    - FPS tracking и отображение в StatusBar
    - Оптимизации:
      * Downscale кадров до 320px для InsightFace
      * Уменьшенная детекция 240x240
      * Downscale до 160px для MediaPipe FaceMesh (ускорение ~4x)
    - Liveness detection на каждом кадре для точного обнаружения моргания
    - Требуется минимум 2 моргания для прохождения liveness проверки
    """

    # Константы для обработки видео
    MAX_PROCESS_DIM = 320  # Downscale до 320px для обработки (уменьшено с 480)
    UPDATE_INTERVAL = 33  # Интервал обновления GUI в мс (~30 FPS)
    PROCESS_EVERY_N_FRAMES = 3  # Обрабатывать каждый N-й кадр для распознавания (не для liveness!)

    # Константы InsightFace
    # ВАЖНО: det_size должен быть стандартным (320x320 или 640x640)
    # Нестандартные размеры типа 240x240 вызывают ошибку broadcast в RetinaFace
    DETECTION_SIZE = (320, 320)  # Стандартный размер для RetinaFace
    CTX_ID = -1  # CPU inference
    MODEL_FINGERPRINT = "212a5ec8dbd9c95e"

    # Пороги для фильтрации ложных детекций
    MIN_FACE_SIZE = 40  # Минимальный размер лица в пикселях (отфильтровывает лампочки)
    DET_CONFIDENCE_THRESHOLD = 0.6  # Порог уверенности детекции (выше = меньше ложных срабатываний)

    # Константы отображения
    DISPLAY_SCALE_FACTOR = 1.0  # Масштаб для отображения (1.0 = оригинал, 0.75 = 75%)

    # Цвета для bounding boxes (BGR format для OpenCV)
    COLOR_MATCH = (69, 167, 40)  # Зеленый BGR из GREEN_SUCCESS #28A745
    COLOR_UNKNOWN = (20, 126, 253)  # Оранжевый BGR из ORANGE_WARN #FD7E14
    COLOR_DEAD = (69, 53, 220)  # Красный BGR из RED_DANGER #DC3545

    # Текстовые константы для отображения
    TEXT_UNKNOWN = "НЕИЗВЕСТЕН"
    TEXT_EMPTY_DB = "База данных пуста"
    TEXT_EMPTY_DB_HINT = "Перейдите к регистрации"
    TEXT_LIVENESS_BLINK = "Моргните"
    TEXT_LIVENESS_CHECKING = "Проверка живости..."
    TEXT_LIVENESS_NO_EYES = "Глаза не видны"
    TEXT_LIVENESS_FAILED = "Проверка не пройдена"

    def __init__(self, parent, main_window):
        """
        Инициализация экрана распознавания.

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
        self._loaded_model_name = None  # Отслеживание текущей загруженной модели
        self.db = IdentityDatabase(max_embeddings_per_identity=5)

        # Загружаем настройку liveness из SettingsManager
        self.use_liveness = settings.get("liveness_enabled", False)

        # Динамически создаем MediaPipeLivenessDetector только если liveness включен
        if self.use_liveness:
            self.liveness_detector = MediaPipeLivenessDetector(
                ear_threshold=0.21,           # Порог для закрытия глаз
                blink_consecutive_frames=2,   # Минимум 2 кадра с закрытыми глазами
                live_timeout=5.0,             # 5 секунд на моргание
                min_blinks=2                  # Требуется минимум 2 моргания!
            )
            logger.info("Liveness detection ENABLED")
        else:
            self.liveness_detector = None
            logger.info("Liveness detection DISABLED")

        # Настройки (загружаем из SettingsManager)
        self.camera_id = 0
        self.similarity_threshold = settings.get("similarity_threshold", 0.5)
        self.db_path = "data/identities.npz"

        # ✅ УЛУЧШЕННЫЙ FPS tracking с скользящим средним
        self.fps_timestamps = deque(maxlen=30)  # Последние 30 кадров для точного подсчета
        self.current_fps = 0.0
        self.fps_update_counter = 0  # Обновляем UI каждые 10 кадров

        # Frame skipping для оптимизации
        self.frame_counter = 0

        # Кэшированное состояние (используется как fallback при ошибках и для frame skipping)
        self.cached_faces: List = []
        self.cached_is_alive = False
        self.cached_ear_value = 0.0
        self.cached_processed_frame: Optional[np.ndarray] = None
        self.cached_match_results: Dict[int, Tuple[str, Tuple]] = {}  # idx -> (text, color)
        self.cached_scale_factor: float = 1.0  # Масштаб для bbox координат

        # Создание GUI
        self._create_widgets()

        logger.info("RecognitionScreen initialized")

    def _create_widgets(self):
        """Создает виджеты экрана с новым layout (видео 70% + боковая панель 30%)."""
        # Заголовок и кнопка "Назад"
        header_frame = ctk.CTkFrame(self, fg_color=TRANSPARENT)
        header_frame.pack(fill="x", padx=20, pady=(20, 10))

        back_button = ctk.CTkButton(
            header_frame,
            text="◀ Назад",
            font=("Roboto", 14),
            fg_color=ACCENT_PRIMARY,
            hover_color=ACCENT_HOVER,
            command=self._on_back_clicked,
            width=150,
            height=40,
            corner_radius=8
        )
        back_button.pack(side="left", padx=5)

        title_label = ctk.CTkLabel(
            header_frame,
            text="Распознавание лиц",
            font=("Roboto", 24, "bold"),
            text_color=TEXT_PRIMARY
        )
        title_label.pack(side="left", padx=(20, 0))

        # Основной контейнер для видео и боковой панели
        content_frame = ctk.CTkFrame(self, fg_color=TRANSPARENT)
        content_frame.pack(fill="both", expand=True, padx=20, pady=10)

        # Левая панель - видео (70% ширины)
        video_panel = ctk.CTkFrame(content_frame, fg_color=TRANSPARENT)
        video_panel.pack(side="left", fill="both", expand=True, padx=(0, 10))

        # Canvas для видео с рамкой
        video_container = ctk.CTkFrame(video_panel, fg_color=BG_SECONDARY, corner_radius=12)
        video_container.pack(fill="both", expand=True, padx=2, pady=2)

        self.video_canvas = ctk.CTkCanvas(
            video_container,
            bg=DARK_BG,
            highlightthickness=0
        )
        self.video_canvas.pack(fill="both", expand=True)

        # Правая панель - информация (30% ширины, минимум 280px, максимум 400px)
        side_panel = ctk.CTkFrame(
            content_frame,
            fg_color=BG_SECONDARY,
            width=320,
            corner_radius=12
        )
        side_panel.pack(side="right", fill="y", padx=(10, 0))
        side_panel.pack_propagate(False)

        # Заголовок боковой панели
        side_title = ctk.CTkLabel(
            side_panel,
            text="Информация",
            font=("Roboto", 20, "bold"),
            text_color=TEXT_PRIMARY
        )
        side_title.pack(pady=(20, 15), padx=20)

        # Карточка статистики
        stats_card = ctk.CTkFrame(side_panel, fg_color=BG_TERTIARY, corner_radius=10)
        stats_card.pack(fill="x", padx=15, pady=(0, 15))

        # FPS label
        self.fps_label = ctk.CTkLabel(
            stats_card,
            text="FPS: 0",
            font=("Roboto", 14),
            text_color=TEXT_SECONDARY,
            anchor="w"
        )
        self.fps_label.pack(pady=(15, 5), padx=15, anchor="w")

        # Faces detected label
        self.faces_label = ctk.CTkLabel(
            stats_card,
            text="Лиц обнаружено: 0",
            font=("Roboto", 14),
            text_color=TEXT_SECONDARY,
            anchor="w"
        )
        self.faces_label.pack(pady=5, padx=15, anchor="w")

        # Database count label
        self.db_count_label = ctk.CTkLabel(
            stats_card,
            text="Записей в БД: 0",
            font=("Roboto", 14),
            text_color=TEXT_SECONDARY,
            anchor="w"
        )
        self.db_count_label.pack(pady=(5, 15), padx=15, anchor="w")

        # ✅ НОВОЕ: Справочная информация для демонстрации
        help_card = ctk.CTkFrame(side_panel, fg_color=BG_TERTIARY, corner_radius=10)
        help_card.pack(fill="both", expand=True, padx=15, pady=(0, 15))

        help_title = ctk.CTkLabel(
            help_card,
            text="Справка",
            font=("Roboto", 14, "bold"),
            text_color=TEXT_PRIMARY,
            anchor="w"
        )
        help_title.pack(pady=(15, 10), padx=15, anchor="w")

        # Цвета рамок
        colors_info = ctk.CTkLabel(
            help_card,
            text="Цвета рамок:",
            font=("Roboto", 12, "bold"),
            text_color=TEXT_SECONDARY,
            anchor="w"
        )
        colors_info.pack(pady=(0, 5), padx=15, anchor="w")

        green_label = ctk.CTkLabel(
            help_card,
            text="🟢 Зеленый - ученик распознан",
            font=("Roboto", 11),
            text_color=TEXT_SECONDARY,
            anchor="w"
        )
        green_label.pack(pady=(0, 3), padx=20, anchor="w")

        orange_label = ctk.CTkLabel(
            help_card,
            text="🟠 Оранжевый - неизвестен",
            font=("Roboto", 11),
            text_color=TEXT_SECONDARY,
            anchor="w"
        )
        orange_label.pack(pady=(0, 3), padx=20, anchor="w")

        red_label = ctk.CTkLabel(
            help_card,
            text="🔴 Красный - проверка живости",
            font=("Roboto", 11),
            text_color=TEXT_SECONDARY,
            anchor="w"
        )
        red_label.pack(pady=(0, 10), padx=20, anchor="w")

        # Liveness detection
        liveness_info = ctk.CTkLabel(
            help_card,
            text="Liveness Detection:",
            font=("Roboto", 12, "bold"),
            text_color=TEXT_SECONDARY,
            anchor="w"
        )
        liveness_info.pack(pady=(5, 5), padx=15, anchor="w")

        liveness_desc = ctk.CTkLabel(
            help_card,
            text="• Требуется 2 моргания\n• Таймаут: 5 секунд\n• Индикатор над именем",
            font=("Roboto", 11),
            text_color=TEXT_SECONDARY,
            anchor="w",
            justify="left"
        )
        liveness_desc.pack(pady=(0, 15), padx=20, anchor="w")

        # StatusBar
        self.status_bar = StatusBar(self)
        self.status_bar.pack(side="bottom", fill="x")

    def _update_stats_display(self):
        """Обновляет отображение статистики в боковой панели."""
        if hasattr(self, 'fps_label'):
            self.fps_label.configure(text=f"FPS: {self.current_fps:.1f}")

        if hasattr(self, 'faces_label'):
            faces_count = len(self.cached_faces)
            self.faces_label.configure(text=f"Лиц обнаружено: {faces_count}")

        if hasattr(self, 'db_count_label'):
            db_count = len(self.db.list_identities())
            self.db_count_label.configure(text=f"Записей в БД: {db_count}")

    def _setup_pipeline(self) -> bool:
        """
        Инициализация pipeline распознавания.

        Returns:
            True если успешно, False при ошибке
        """
        try:
            # КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ: Используем model_name из настроек
            model_name = settings.get("model_name", "buffalo_l")
            logger.info(f"Loading InsightFace model: {model_name}")
            from insightface.app import FaceAnalysis

            self.model = FaceAnalysis(
                name=model_name,  # ✅ ИСПРАВЛЕНО: Теперь используем настройку, а не хардкод
                allowed_modules=['detection', 'recognition']
            )
            self.model.prepare(
                ctx_id=self.CTX_ID,
                det_size=self.DETECTION_SIZE,
                det_thresh=self.DET_CONFIDENCE_THRESHOLD  # Порог уверенности детекции
            )

            logger.info(
                f"✓ InsightFace loaded: model={model_name}, det_size={self.DETECTION_SIZE}, "
                f"ctx_id={self.CTX_ID}"
            )

            # ✅ ИСПРАВЛЕНИЕ: Сохраняем имя загруженной модели для отслеживания изменений
            self._loaded_model_name = model_name
            logger.info(f"Loaded model name saved: {self._loaded_model_name}")

            # Обновление StatusBar
            self.status_bar.update_model_name(model_name)

            # Загружаем базу данных
            self._reload_database()

            return True

        except Exception as e:
            logger.error(f"Pipeline setup failed: {e}")
            return False

    def _reload_settings(self):
        """
        Перезагружает настройки из SettingsManager.
        Вызывается при каждом показе экрана для применения изменений.
        """
        # Загружаем текущие настройки
        new_liveness_enabled = settings.get("liveness_enabled", False)
        new_similarity_threshold = settings.get("similarity_threshold", 0.5)
        new_detection_threshold = settings.get("detection_threshold", 0.6)

        # Обновляем similarity threshold
        if self.similarity_threshold != new_similarity_threshold:
            logger.info(f"Similarity threshold updated: {self.similarity_threshold:.2f} -> {new_similarity_threshold:.2f}")
            self.similarity_threshold = new_similarity_threshold

        # Обновляем detection threshold
        if self.DET_CONFIDENCE_THRESHOLD != new_detection_threshold:
            logger.info(f"Detection threshold updated: {self.DET_CONFIDENCE_THRESHOLD:.2f} -> {new_detection_threshold:.2f}")
            self.DET_CONFIDENCE_THRESHOLD = new_detection_threshold
            # Пересоздаем модель с новым порогом детекции
            if self.model is not None:
                try:
                    self.model.prepare(
                        ctx_id=self.CTX_ID,
                        det_size=self.DETECTION_SIZE,
                        det_thresh=self.DET_CONFIDENCE_THRESHOLD
                    )
                    logger.info(f"Model re-prepared with new detection threshold: {self.DET_CONFIDENCE_THRESHOLD:.2f}")
                except Exception as e:
                    logger.error(f"Failed to re-prepare model: {e}")

        # Обновляем liveness detector
        if self.use_liveness != new_liveness_enabled:
            logger.info(f"Liveness detection updated: {self.use_liveness} -> {new_liveness_enabled}")
            self.use_liveness = new_liveness_enabled

            if self.use_liveness and self.liveness_detector is None:
                # Включаем liveness - создаем detector
                self.liveness_detector = MediaPipeLivenessDetector(
                    ear_threshold=0.21,
                    blink_consecutive_frames=2,
                    live_timeout=5.0,
                    min_blinks=2
                )
                logger.info("Liveness detector ENABLED")
            elif not self.use_liveness and self.liveness_detector is not None:
                # Выключаем liveness - удаляем detector
                self.liveness_detector = None
                logger.info("Liveness detector DISABLED")

    def _reload_database(self):
        """
        Перезагружает базу данных из файла.
        Вызывается при инициализации и при каждом показе экрана.
        """
        try:
            # Получаем passphrase для шифрования (автоматически)
            passphrase = get_passphrase()
            encryption_enabled = passphrase is not None

            if passphrase:
                logger.info("Encryption enabled (passphrase loaded)")

            # Загрузка базы данных
            db_path = Path(self.db_path)
            encrypted_path = db_path.with_suffix(db_path.suffix + '.enc')

            if encrypted_path.exists():
                # Зашифрованная база существует
                if not passphrase:
                    logger.error("Encrypted database found but no passphrase provided")
                    logger.error("Set FACE_DB_PASSPHRASE environment variable")
                    # Продолжаем работу с пустой базой
                    encryption_enabled = False
                else:
                    self.db.load(str(db_path), passphrase=passphrase)
                    logger.info(
                        f"Loaded encrypted database: {len(self.db.list_identities())} identities"
                    )
            elif db_path.exists():
                # Незашифрованная база существует
                self.db.load(str(db_path), passphrase=passphrase)
                logger.info(f"Loaded database: {len(self.db.list_identities())} identities")
            else:
                logger.info("Database not found, starting with empty DB")

            # Обновление StatusBar
            self.status_bar.update_encryption_status(encryption_enabled)
            self.status_bar.update_db_count(len(self.db.list_identities()))

        except Exception as e:
            logger.error(f"Failed to reload database: {e}")

    def _downscale_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, float]:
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

    def _draw_text_with_background(
        self,
        frame: np.ndarray,
        text: str,
        position: Tuple[int, int],
        font_scale: float = 0.6,
        color: Tuple[int, int, int] = (255, 255, 255),
        bg_color: Tuple[int, int, int] = (0, 0, 0),
        bg_opacity: float = 0.7,
        thickness: int = 2,
        padding: int = 5
    ) -> np.ndarray:
        """
        Отрисовывает текст с полупрозрачным фоном для улучшения читаемости.
        Использует PIL для поддержки кириллицы.

        Args:
            frame: Кадр для отрисовки (BGR numpy array)
            text: Текст для отображения (поддерживает кириллицу)
            position: (x, y) позиция текста (левый верхний угол)
            font_scale: Размер шрифта (используется для вычисления PIL font size)
            color: Цвет текста в BGR
            bg_color: Цвет фона в BGR
            bg_opacity: Прозрачность фона (0.0 - 1.0)
            thickness: Не используется (для совместимости с cv2.putText)
            padding: Отступ вокруг текста в пикселях

        Returns:
            Кадр с отрисованным текстом
        """
        x, y = position
        h, w = frame.shape[:2]

        # Конвертируем BGR -> RGB для PIL
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)
        draw = ImageDraw.Draw(pil_image)

        # Загружаем шрифт с поддержкой кириллицы
        # font_scale примерно соответствует размеру шрифта в пикселях
        # Для macOS используем системный шрифт Helvetica
        font_size = int(font_scale * 28)  # Масштабируем font_scale к PIL font size

        try:
            # Попробуем загрузить системный шрифт с поддержкой кириллицы
            # macOS: Helvetica поддерживает кириллицу
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", font_size)
        except OSError:
            try:
                # Fallback для Linux
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", font_size)
            except OSError:
                try:
                    # Fallback для Windows
                    font = ImageFont.truetype("arial.ttf", font_size)
                except OSError:
                    # Если системные шрифты не найдены, используем default
                    logger.warning("Could not load TrueType font, using default font")
                    font = ImageFont.load_default()

        # Вычисляем размеры текста
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        # Координаты фона (с учетом padding)
        bg_x1 = max(0, x - padding)
        bg_y1 = max(0, y - padding)
        bg_x2 = min(w, x + text_width + padding)
        bg_y2 = min(h, y + text_height + padding)

        # Рисуем полупрозрачный фон
        # Создаем временное изображение для фона
        overlay = Image.new('RGB', pil_image.size, bg_color)
        mask = Image.new('L', pil_image.size, 0)
        mask_draw = ImageDraw.Draw(mask)
        mask_draw.rectangle([bg_x1, bg_y1, bg_x2, bg_y2], fill=int(bg_opacity * 255))

        # Накладываем фон с учетом прозрачности
        pil_image = Image.composite(overlay, pil_image, mask)
        draw = ImageDraw.Draw(pil_image)

        # Рисуем текст (PIL использует RGB, конвертируем BGR -> RGB для цвета)
        text_color_rgb = (color[2], color[1], color[0])  # BGR -> RGB
        draw.text((x, y), text, font=font, fill=text_color_rgb)

        # Конвертируем обратно в BGR numpy array
        frame = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

        return frame

    def _format_recognition_text(self, mesh_id: str, metadata: dict, similarity: float) -> str:
        """
        Форматировать текст для отображения на основе настроек.

        Args:
            mesh_id: MESH ID ученика
            metadata: Метаданные из БД (full_name, class_name)
            similarity: Коэффициент сходства

        Returns:
            Отформатированный текст для отображения
        """
        # Загружаем настройки
        display_mode = settings.get("recognition_display_mode", "full")
        show_similarity = settings.get("show_similarity_score", True)

        # Формируем текст по режиму
        if display_mode == "full":
            # Полная информация: Имя + класс + сходство
            full_name = metadata.get("full_name", "Неизвестно")
            class_name = metadata.get("class_name", "—")

            if show_similarity:
                text = f"{full_name}\n{class_name} | {similarity:.3f}"
            else:
                text = f"{full_name}\n{class_name}"

        elif display_mode == "mesh_id":
            # Только MESH ID + сходство
            if show_similarity:
                text = f"MESH: {mesh_id}\n{similarity:.3f}"
            else:
                text = f"MESH: {mesh_id}"

        else:  # minimal
            # Минимальная информация (без спецсимволов)
            text = "[OK] Распознан"

        return text

    def _draw_cached_results(self, frame: np.ndarray) -> np.ndarray:
        """
        Отрисовывает кэшированные bounding boxes на текущем кадре.
        Используется для пропущенных кадров (frame skipping).

        Args:
            frame: Текущий кадр для отрисовки

        Returns:
            Кадр с отрисованными bounding boxes из кэша
        """
        h, w = frame.shape[:2]

        # Используем кэшированные результаты детекции
        for idx, face in enumerate(self.cached_faces):
            # ✅ ИСПРАВЛЕНИЕ: Масштабируем bbox к оригинальному кадру
            x1, y1, x2, y2 = [int(v * self.cached_scale_factor) for v in face.bbox]

            # Гарантируем, что bbox внутри кадра
            x1 = max(0, min(x1, w))
            y1 = max(0, min(y1, h))
            x2 = max(0, min(x2, w))
            y2 = max(0, min(y2, h))

            # ✅ ИСПРАВЛЕНИЕ: Используем кэшированные результаты сопоставления
            match_text, match_color = self.cached_match_results.get(
                idx, ("UNKNOWN", self.COLOR_UNKNOWN)
            )

            # Проверяем liveness
            bbox_color = match_color if self.cached_is_alive else self.COLOR_DEAD

            # Рисуем bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), bbox_color, 2)

            # Отображаем метку с полупрозрачным фоном (многострочный текст - кэшированный режим)
            # Позиция - левый верхний угол текста (над bbox)
            y_offset = max(0, y1 - 30)  # 30px над bbox
            for i, line in enumerate(match_text.split('\n')):
                frame = self._draw_text_with_background(
                    frame,
                    line,
                    (x1, y_offset + i * 25),
                    font_scale=0.6,
                    color=bbox_color,
                    bg_color=(0, 0, 0),
                    padding=5
                )

        return frame

    def _process_frame(self, frame: np.ndarray, proc_frame: np.ndarray,
                      scale_factor: float) -> np.ndarray:
        """
        Обрабатывает кадр: детекция, распознавание, отрисовка.

        Args:
            frame: Оригинальный кадр для отрисовки
            proc_frame: Уменьшенный кадр для обработки
            scale_factor: Коэффициент масштабирования

        Returns:
            Кадр с отрисованными bounding boxes и метками
        """
        h, w = frame.shape[:2]

        # 1. Детекция и распознавание (InsightFace делает оба за раз)
        faces = self.model.get(proc_frame)

        # ФИЛЬТРАЦИЯ: Убираем ложные детекции (лампочки, люстры, маленькие объекты)
        filtered_faces = []
        for face in faces:
            x1, y1, x2, y2 = [int(v * scale_factor) for v in face.bbox]

            # Вычисляем размер bbox
            face_width = abs(x2 - x1)
            face_height = abs(y2 - y1)
            face_size = min(face_width, face_height)

            # Проверяем минимальный размер
            if face_size >= self.MIN_FACE_SIZE:
                # Проверяем confidence (det_score)
                if hasattr(face, 'det_score') and face.det_score >= self.DET_CONFIDENCE_THRESHOLD:
                    filtered_faces.append(face)
                elif not hasattr(face, 'det_score'):
                    # Если нет det_score, пропускаем (старая версия?)
                    filtered_faces.append(face)

        faces = filtered_faces
        self.cached_faces = faces
        self.cached_scale_factor = scale_factor  # ✅ Сохраняем scale_factor для кэша

        # 2. Liveness detection (ОТКЛЮЧЕНО для производительности)
        # TODO: Можно включить позже с оптимизацией
        is_alive = True  # По умолчанию считаем живым
        ear_value = 0.0

        if self.use_liveness and self.liveness_detector and len(faces) > 0:
            # Проверяем liveness только если включено
            liveness_h, liveness_w = proc_frame.shape[:2]
            if max(liveness_h, liveness_w) > 160:
                liveness_scale = 160 / float(max(liveness_h, liveness_w))
                liveness_frame = cv2.resize(
                    proc_frame,
                    (int(liveness_w * liveness_scale), int(liveness_h * liveness_scale)),
                    interpolation=cv2.INTER_AREA
                )
            else:
                liveness_frame = proc_frame

            is_alive, ear_value = self.liveness_detector.process_frame(liveness_frame)

        self.cached_is_alive = is_alive
        self.cached_ear_value = ear_value

        # 3. Сопоставление с базой данных
        match_results = {}

        # Проверяем, есть ли записи в базе данных
        db_is_empty = len(self.db.list_identities()) == 0

        for idx, face in enumerate(faces):
            # Извлечение embedding (уже вычислен InsightFace)
            embedding = face.embedding.astype(np.float32)

            # Нормализация embedding
            norm = np.linalg.norm(embedding)
            if norm > 1e-10:
                embedding = embedding / norm
            else:
                logger.warning("Face embedding has near-zero norm")
                continue

            # Поиск в базе данных с получением metadata
            match_text = self.TEXT_UNKNOWN
            match_color = self.COLOR_UNKNOWN

            if not db_is_empty:
                # ✅ ИСПРАВЛЕНИЕ: Используем return_metadata=True для получения данных MESH
                match = self.db.find_match(
                    embedding,
                    threshold=self.similarity_threshold,
                    model_fingerprint=self.MODEL_FINGERPRINT,
                    return_metadata=True
                )
                if match:
                    name, score, metadata = match

                    # ✅ НОВОЕ: Форматируем текст на основе настроек
                    if metadata and "full_name" in metadata and "class_name" in metadata:
                        match_text = self._format_recognition_text(name, metadata, score)
                    else:
                        # Fallback: показываем MESH ID и score если metadata нет
                        match_text = f"{name} ({score:.3f})"

                    match_color = self.COLOR_MATCH

                    logger.info(f"Recognition match found: name='{name}', score={score:.3f}, metadata={metadata}")
                else:
                    logger.debug(f"No match found for face {idx}, using UNKNOWN")

            # Сохраняем результат сопоставления
            match_results[idx] = (match_text, match_color)
            logger.debug(f"Match result {idx}: text='{match_text}', color={match_color}")

        # Отрисовка результатов
        for idx, face in enumerate(faces):
            # Получаем bbox и масштабируем к координатам оригинального кадра
            x1, y1, x2, y2 = [int(v * scale_factor) for v in face.bbox]

            # Гарантируем, что bbox внутри кадра
            x1 = max(0, min(x1, w))
            y1 = max(0, min(y1, h))
            x2 = max(0, min(x2, w))
            y2 = max(0, min(y2, h))

            # Получаем результаты сопоставления
            match_text, match_color = match_results.get(
                idx, ("UNKNOWN", self.COLOR_UNKNOWN)
            )

            # Цвет bbox зависит от liveness и сопоставления
            bbox_color = match_color if is_alive else self.COLOR_DEAD

            # Рисуем bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                bbox_color,
                2,
            )

            # ✅ НОВОЕ: Визуальный индикатор liveness detection
            # Отображаем liveness индикатор ВЫШЕ имени
            current_y_offset = y1 - 30  # Начинаем на 30px над bbox

            if self.use_liveness and self.liveness_detector:
                # Определяем статус liveness для этого лица
                if is_alive:
                    liveness_text = "✓ ЖИВОЙ"
                    liveness_color = self.COLOR_MATCH
                else:
                    # Проверяем причину провала liveness
                    if ear_value < 0.01:
                        # Глаза не обнаружены
                        liveness_text = self.TEXT_LIVENESS_NO_EYES
                    else:
                        # Недостаточно морганий
                        liveness_text = self.TEXT_LIVENESS_BLINK
                    liveness_color = self.COLOR_DEAD

                # Отображаем индикатор liveness (самый верхний текст)
                liveness_y_offset = max(0, current_y_offset - 25)
                logger.debug(f"Drawing liveness label: '{liveness_text}' at ({x1}, {liveness_y_offset})")
                frame = self._draw_text_with_background(
                    frame, liveness_text, (x1, liveness_y_offset),
                    font_scale=0.5, color=liveness_color, thickness=1, padding=3
                )

            # Отображаем метку с именем (под liveness индикатором) - многострочный текст
            name_y_offset = max(0, current_y_offset)
            logger.debug(f"Drawing recognition label: '{match_text}' at ({x1}, {name_y_offset})")
            # Отрисовка многострочного текста
            for i, line in enumerate(match_text.split('\n')):
                frame = self._draw_text_with_background(
                    frame,
                    line,
                    (x1, name_y_offset + i * 25),  # Смещение по вертикали для каждой строки
                    font_scale=0.6,
                    color=bbox_color,
                    bg_color=(0, 0, 0),
                    padding=5
                )
            logger.debug("✓ Recognition label drawn")

        # ✅ НОВОЕ: Отображение сообщения о пустой базе данных
        if db_is_empty and len(faces) == 0:
            h, w = frame.shape[:2]
            # Центрируем сообщение (приблизительно, т.к. не знаем точный размер текста заранее)
            center_x = max(0, w // 2 - 150)
            center_y = max(0, h // 2 - 20)

            frame = self._draw_text_with_background(
                frame, self.TEXT_EMPTY_DB, (center_x, center_y),
                font_scale=0.8, color=(0, 165, 255), thickness=2, padding=10
            )

            frame = self._draw_text_with_background(
                frame, self.TEXT_EMPTY_DB_HINT, (center_x, center_y + 35),
                font_scale=0.6, color=(150, 150, 150), thickness=1, padding=8
            )

        # Обновляем StatusBar
        self.status_bar.update_faces_count(len(faces))

        # ✅ ИСПРАВЛЕНИЕ: Сохраняем результаты в кэш для frame skipping
        self.cached_match_results = match_results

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

            # ✅ УЛУЧШЕННЫЙ подсчет FPS с использованием cv2.getTickCount() для точности
            current_tick = cv2.getTickCount()
            self.fps_timestamps.append(current_tick)
            self.frame_counter += 1
            self.fps_update_counter += 1

            # Вычисляем FPS на основе скользящего окна (более точно и плавно)
            if len(self.fps_timestamps) >= 2:
                # Время между первым и последним кадром в очереди
                elapsed_ticks = self.fps_timestamps[-1] - self.fps_timestamps[0]
                elapsed_seconds = elapsed_ticks / cv2.getTickFrequency()

                if elapsed_seconds > 0:
                    # FPS = количество кадров / время
                    self.current_fps = (len(self.fps_timestamps) - 1) / elapsed_seconds

            # Обновляем UI каждые 10 кадров (чтобы не перегружать GUI)
            if self.fps_update_counter >= 10:
                self.fps_update_counter = 0
                # Обновляем StatusBar
                self.status_bar.update_fps(self.current_fps)
                # Обновляем статистику в боковой панели
                self._update_stats_display()

            # ✅ ОПТИМИЗАЦИЯ: Frame skipping только если liveness ОТКЛЮЧЕН
            # Если liveness включен - нужны ВСЕ кадры для детекции моргания (150-200мс = 3-6 кадров)
            # Если liveness отключен - можем пропускать кадры для производительности
            if self.use_liveness:
                # Liveness включен - обрабатываем каждый кадр
                should_process = True
            else:
                # Liveness отключен - обрабатываем каждый N-й кадр (экономим ~66% вычислений)
                should_process = (self.frame_counter % self.PROCESS_EVERY_N_FRAMES) == 0

            if should_process:
                # Уменьшаем кадр для обработки
                proc_frame, scale_factor = self._downscale_frame(frame)

                # Обрабатываем кадр (детекция + распознавание + отрисовка)
                if self.model is not None:
                    frame = self._process_frame(frame, proc_frame, scale_factor)
                    self.cached_processed_frame = frame.copy()
            else:
                # Используем кэшированные результаты для отрисовки
                if self.model is not None and self.cached_processed_frame is not None:
                    # Отрисовываем bounding boxes из кэша на текущий кадр
                    frame = self._draw_cached_results(frame)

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

            # ОПТИМИЗАЦИЯ: Ограничиваем максимальный размер для отображения
            # Это уменьшает нагрузку на рендеринг в больших окнах
            max_display_width = min(canvas_width, 1280)  # Не больше 1280px по ширине
            max_display_height = min(canvas_height, 720)  # Не больше 720px по высоте

            if aspect_ratio > canvas_aspect_ratio:
                # Кадр шире Canvas - масштабируем по ширине
                new_width = min(canvas_width, max_display_width)
                new_height = int(new_width / aspect_ratio)
            else:
                # Кадр выше Canvas - масштабируем по высоте
                new_height = min(canvas_height, max_display_height)
                new_width = int(new_height * aspect_ratio)

            # Изменяем размер для отображения
            # Используем INTER_LINEAR для хорошего качества и производительности
            # INTER_CUBIC дает лучшее качество, но медленнее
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
            logger.error(f"Error in _update_frame: {e}", exc_info=True)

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
            # Инициализация pipeline
            if self.model is None:
                if not self._setup_pipeline():
                    logger.error("Failed to setup recognition pipeline")
                    return

            # Открываем камеру
            self.cap = cv2.VideoCapture(self.camera_id)
            if not self.cap.isOpened():
                logger.error(f"Failed to open camera {self.camera_id}")
                return

            # Устанавливаем разрешение камеры (опционально)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

            self.is_running = True

            # ✅ Сбрасываем FPS tracking
            self.fps_timestamps.clear()
            self.current_fps = 0.0
            self.fps_update_counter = 0

            # Запускаем цикл обновления
            self._update_frame()

            logger.info("Camera started successfully")

        except Exception as e:
            logger.error(f"Failed to start camera: {e}")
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

        # Сбрасываем liveness detector (если включен)
        if self.liveness_detector:
            self.liveness_detector.reset()

        logger.info("Camera stopped")

    def _on_back_clicked(self):
        """Обработчик нажатия кнопки "Назад"."""
        # Останавливаем камеру перед переходом
        self._stop_camera()
        # Переходим на главный экран
        self.main_window.show_screen("main_menu")

    def show(self):
        """
        Показывает экран и запускает камеру.
        Вызывается при переключении на этот экран.
        """
        super().show()

        # ВАЖНО: Обновляем геометрию виджетов перед запуском камеры
        # Это гарантирует что Canvas имеет правильные размеры для отрисовки
        self.update_idletasks()

        # ИСПРАВЛЕНИЕ: Перезагружаем настройки при каждом показе экрана
        # Это гарантирует, что изменения настроек применяются без перезапуска
        self._reload_settings()

        # ✅ КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ: Проверяем, изменилась ли модель в настройках
        # Если изменилась - перезагружаем модель (эмбеддинги от разных моделей несовместимы!)
        settings_model_name = settings.get("model_name", "buffalo_l")
        if self.model is not None and self._loaded_model_name != settings_model_name:
            logger.warning(
                f"Model changed: {self._loaded_model_name} -> {settings_model_name}. "
                f"Reloading model to ensure correct recognition."
            )
            # Сбрасываем текущую модель
            self.model = None
            # Перезагружаем модель
            if not self._setup_pipeline():
                logger.error("Failed to reload model after settings change")
                return

        # ИСПРАВЛЕНИЕ: Перезагружаем базу данных при каждом показе экрана
        # Это гарантирует, что новые пользователи видны после регистрации
        if self.model is not None:
            self._reload_database()

        # ✅ НОВОЕ: Получаем модель из метаданных базы данных (не из настроек!)
        # Это показывает РЕАЛЬНО используемую модель для распознавания
        settings_model = settings.get("model_name", "buffalo_l")
        db_model = None

        # Проверяем что БД инициализирована
        if hasattr(self, 'db') and self.db:
            db_model = self.db.get_database_model_name()
            logger.info(f"Database model_name from metadata: {db_model}")
        else:
            logger.warning("Database not initialized")

        if db_model:
            # База данных содержит информацию о модели - используем её
            if hasattr(self, 'status_bar') and self.status_bar:
                # Проверяем совпадение с настройками и добавляем индикатор
                if db_model != settings_model:
                    # Несоответствие: показываем предупреждение
                    display_text = f"{db_model} [!] (настройки: {settings_model})"
                    self.status_bar.update_model_name(display_text)
                    logger.warning(f"Model mismatch: DB={db_model}, Settings={settings_model}")
                else:
                    # Соответствие: просто показываем модель
                    self.status_bar.update_model_name(db_model)
                    logger.info(f"Model match: DB and Settings both use {db_model}")

                logger.info(f"StatusBar updated with DB model display")
        else:
            # База данных не содержит информацию о модели (старый формат)
            # Показываем модель из настроек как fallback с пометкой
            logger.warning(f"Database does not contain model metadata, using settings fallback: {settings_model}")
            if hasattr(self, 'status_bar') and self.status_bar:
                display_text = f"{settings_model} [формат БД устарел]"
                self.status_bar.update_model_name(display_text)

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
        logger.info("RecognitionScreen cleanup completed")
