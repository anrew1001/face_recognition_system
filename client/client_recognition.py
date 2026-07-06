"""
Client Recognition Engine
Упрощенное ядро распознавания лиц для клиентского приложения

Адаптировано из recognition_screen.py с фокусом на производительность
и минималистичный интерфейс
"""

import logging
import time
from pathlib import Path
from typing import Optional, List, Tuple, Dict

import cv2
import numpy as np
import insightface
from insightface.app import FaceAnalysis
from PIL import Image, ImageDraw, ImageFont

from database.identity_db import IdentityDatabase
from liveness import MediaPipeLivenessDetector

logger = logging.getLogger(__name__)


def preload_all_models():
    """Предварительно загружает все модели buffalo family.

    Note: buffalo_m was removed in InsightFace v0.7.
    Available models: buffalo_sc (14MB), buffalo_s (122MB), buffalo_l (275MB)
    """
    models = ['buffalo_sc', 'buffalo_s', 'buffalo_l']
    for model_name in models:
        try:
            print(f"Загрузка модели {model_name}...")
            app = FaceAnalysis(name=model_name, providers=['CPUExecutionProvider'])
            app.prepare(ctx_id=0, det_size=(640, 640))
            print(f"Модель {model_name} успешно загружена")
        except Exception as e:
            print(f"Ошибка загрузки модели {model_name}: {e}")


class ClientRecognitionEngine:
    """
    Ядро распознавания для клиентского приложения.

    Функциональность:
    - Загрузка InsightFace модели (buffalo_sc/buffalo_s/buffalo_l)
    - Детекция и распознавание лиц
    - Сопоставление с зашифрованной базой данных
    - Отрисовка результатов на видеопотоке
    """

    # Константы для обработки видео
    MAX_PROCESS_DIM = 640
    DETECTION_SIZE = (320, 320)
    CTX_ID = -1
    MIN_FACE_SIZE = 40
    DET_CONFIDENCE_THRESHOLD = 0.6
    COLOR_MATCH = (69, 167, 40)
    COLOR_UNKNOWN = (20, 126, 253)
    COLOR_DEAD = (69, 53, 220)  # Красный BGR для провала liveness

    # Текстовые константы для liveness
    TEXT_LIVENESS_BLINK = "Моргните"
    TEXT_LIVENESS_NO_EYES = "Глаза не видны"
    TEXT_LIVENESS_PASS = "[OK] ЖИВОЙ"

    def __init__(self, model_name: str = "buffalo_l", similarity_threshold: float = 0.5,
                 liveness_enabled: bool = False):
        """
        Инициализация движка распознавания.

        Args:
            model_name: Название модели InsightFace (buffalo_sc/buffalo_s/buffalo_l)
            similarity_threshold: Порог схожести для распознавания (0.0-1.0)
            liveness_enabled: Включить liveness detection (по умолчанию False)
        """
        self.model_name = model_name
        self.similarity_threshold = similarity_threshold
        self.model = None
        self.db = IdentityDatabase(max_embeddings_per_identity=5)

        # Note: Fingerprint check disabled for client to allow model switching
        # Database is reloaded when model changes, so fingerprint mismatch is not an issue
        self.model_fingerprint = None

        # Liveness detection
        self.use_liveness = liveness_enabled
        self.liveness_detector = None
        if self.use_liveness:
            self.liveness_detector = MediaPipeLivenessDetector(
                ear_threshold=0.21,
                blink_consecutive_frames=2,
                live_timeout=5.0,
                min_blinks=2
            )
            logger.info("Liveness detection ENABLED")
        else:
            logger.info("Liveness detection DISABLED")

        self.fps_start_time = time.time()
        self.fps_frame_count = 0
        self.current_fps = 0.0

        logger.info(f"ClientRecognitionEngine initialized: model={model_name}, threshold={similarity_threshold}, liveness={liveness_enabled}")

    def load_model(self, model_name: Optional[str] = None) -> bool:
        """
        Загружает модель InsightFace.

        Args:
            model_name: Название модели (buffalo_sc/buffalo_s/buffalo_l).
                       Если None, использует self.model_name

        Returns:
            True если успешно, False при ошибке
        """
        try:
            if model_name:
                self.model_name = model_name

            logger.info(f"Loading InsightFace model: {self.model_name}")

            self.model = FaceAnalysis(
                name=self.model_name,
                allowed_modules=['detection', 'recognition']
            )
            self.model.prepare(
                ctx_id=self.CTX_ID,
                det_size=self.DETECTION_SIZE,
                det_thresh=self.DET_CONFIDENCE_THRESHOLD
            )

            logger.info(f"Model loaded successfully: {self.model_name}")
            return True

        except Exception as e:
            logger.error(f"Failed to load model: {e}", exc_info=True)
            return False

    def reload_model(self, new_model_name: str) -> bool:
        """
        Горячая замена модели распознавания.

        Args:
            new_model_name: Новое название модели

        Returns:
            True если успешно, False при ошибке
        """
        logger.info(f"Reloading model: {self.model_name} -> {new_model_name}")
        self.model = None
        success = self.load_model(new_model_name)

        if success:
            logger.info(f"Model reloaded successfully: {new_model_name}")
        else:
            logger.error(f"Failed to reload model: {new_model_name}")

        return success

    def load_database(self, db_path: str, passphrase: str) -> bool:
        """
        Загружает зашифрованную базу данных.

        Args:
            db_path: Путь к файлу базы данных (identities.npz.enc)
            passphrase: Кодовая фраза для расшифровки

        Returns:
            True если успешно, False при ошибке
        """
        try:
            db_file = Path(db_path)

            if not db_file.exists():
                logger.error(f"Database file not found: {db_path}")
                return False

            base_path = str(db_file).replace('.enc', '')
            self.db.load(base_path, passphrase=passphrase)

            identities_count = len(self.db.list_identities())
            logger.info(f"Database loaded: {identities_count} identities")

            return True

        except Exception as e:
            logger.error(f"Failed to load database: {e}", exc_info=True)
            return False

    def _downscale_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Уменьшает кадр для обработки.

        Args:
            frame: Исходный кадр

        Returns:
            (уменьшенный_кадр, scale_factor)
        """
        h, w = frame.shape[:2]

        if max(h, w) > self.MAX_PROCESS_DIM:
            scale = self.MAX_PROCESS_DIM / float(max(h, w))
            proc_frame = cv2.resize(
                frame,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA
            )
            scale_factor = 1.0 / scale
        else:
            proc_frame = frame
            scale_factor = 1.0

        return proc_frame, scale_factor

    def _draw_text_with_background(
        self,
        frame: np.ndarray,
        text: str,
        position: Tuple[int, int],
        font_scale: float = 0.7,
        color: Tuple[int, int, int] = (255, 255, 255),
        bg_color: Tuple[int, int, int] = (0, 0, 0),
        bg_opacity: float = 0.6,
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
            padding: Отступ вокруг текста в пикселях

        Returns:
            Кадр с отрисованным текстом
        """
        # DEBUG: Log what we're trying to draw
        logger.debug(f"_draw_text_with_background called with text: '{text}' (type: {type(text)}, len: {len(text)})")

        x, y = position
        h, w = frame.shape[:2]

        # Конвертируем BGR -> RGB для PIL
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)
        draw = ImageDraw.Draw(pil_image)

        # Загружаем шрифт с поддержкой кириллицы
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

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, int, float]:
        """
        Обрабатывает кадр: детекция, распознавание, отрисовка.

        Args:
            frame: Входной кадр (BGR)

        Returns:
            (обработанный_кадр, количество_лиц, fps)
        """
        if self.model is None:
            logger.warning("Model not loaded, skipping frame processing")
            return frame, 0, 0.0

        self.fps_frame_count += 1
        if self.fps_frame_count >= 30:
            fps_end_time = time.time()
            elapsed = fps_end_time - self.fps_start_time
            self.current_fps = self.fps_frame_count / elapsed if elapsed > 0 else 0.0
            self.fps_start_time = fps_end_time
            self.fps_frame_count = 0

        proc_frame, scale_factor = self._downscale_frame(frame)
        faces = self.model.get(proc_frame)

        filtered_faces = []
        for face in faces:
            x1, y1, x2, y2 = [int(v * scale_factor) for v in face.bbox]
            face_width = abs(x2 - x1)
            face_height = abs(y2 - y1)
            face_size = min(face_width, face_height)

            if face_size >= self.MIN_FACE_SIZE:
                if hasattr(face, 'det_score') and face.det_score >= self.DET_CONFIDENCE_THRESHOLD:
                    filtered_faces.append(face)

        faces = filtered_faces
        h, w = frame.shape[:2]
        db_is_empty = len(self.db.list_identities()) == 0

        # Liveness detection (если включено)
        is_alive = True  # По умолчанию считаем живым
        ear_value = 0.0

        if self.use_liveness and self.liveness_detector and len(faces) > 0:
            # Downscale frame для MediaPipe (ускорение)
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
            logger.debug(f"Liveness check: is_alive={is_alive}, ear={ear_value:.3f}")

        for face in faces:
            x1, y1, x2, y2 = [int(v * scale_factor) for v in face.bbox]
            x1 = max(0, min(x1, w))
            y1 = max(0, min(y1, h))
            x2 = max(0, min(x2, w))
            y2 = max(0, min(y2, h))

            embedding = face.embedding.astype(np.float32)
            norm = np.linalg.norm(embedding)
            if norm > 1e-10:
                embedding = embedding / norm
            else:
                continue

            match_text = "НЕИЗВЕСТЕН"
            match_color = self.COLOR_UNKNOWN

            if not db_is_empty:
                match = self.db.find_match(
                    embedding,
                    threshold=self.similarity_threshold,
                    model_fingerprint=self.model_fingerprint,
                    return_metadata=True
                )

                if match:
                    name, score, metadata = match

                    # ===== CRITICAL DEBUG INFO =====
                    logger.info(f"========== MATCH DEBUG START ==========")
                    logger.info(f"name type: {type(name)}")
                    logger.info(f"name repr: {repr(name)}")
                    logger.info(f"name value: '{name}'")
                    logger.info(f"name length: {len(name) if name else 0}")
                    try:
                        if isinstance(name, str):
                            logger.info(f"name bytes (UTF-8): {name.encode('utf-8')}")
                            logger.info(f"name is ASCII: {name.isascii()}")
                        else:
                            logger.info(f"name is not a string!")
                    except Exception as e:
                        logger.error(f"Error encoding name: {e}")

                    logger.info(f"metadata type: {type(metadata)}")
                    logger.info(f"metadata content: {metadata}")
                    logger.info(f"score: {score:.3f}")
                    logger.info(f"========== MATCH DEBUG END ==========")
                    # ===== END DEBUG INFO =====

                    # Build display text based on available data
                    display_lines = []

                    # Determine if this is a MESH or simple registration
                    is_mesh_user = metadata and "full_name" in metadata and "class_name" in metadata

                    if is_mesh_user:
                        # MESH user - show full info: "Full Name / Class"
                        full_name = metadata.get("full_name", "Неизвестно")
                        class_name = metadata.get("class_name", "")

                        logger.info(f"MESH user detected: full_name='{full_name}', class_name='{class_name}'")
                        display_lines.append(full_name)
                        if class_name:
                            display_lines.append(class_name)
                    else:
                        # Simple registration - identity key IS the name
                        # For simple registrations created via build_database.py,
                        # the identity key is the user's actual name (e.g., "Иван Иванов")
                        logger.info(f"Simple registration detected: using identity key as name: '{name}'")
                        display_lines.append(name)

                    # Always show similarity score
                    display_lines.append(f"{score:.3f}")

                    match_text = "\n".join(display_lines)
                    match_color = self.COLOR_MATCH

                    logger.info(f"Final match_text (before rendering): '{match_text}'")
                    logger.info(f"Match found: name='{name}', score={score:.3f}, is_mesh={is_mesh_user}")

            # Цвет bbox зависит от liveness
            bbox_color = match_color if is_alive else self.COLOR_DEAD
            cv2.rectangle(frame, (x1, y1), (x2, y2), bbox_color, 2)

            # Отрисовка liveness индикатора (если включено)
            current_y_offset = y1 - 30  # Начинаем на 30px над bbox

            if self.use_liveness and self.liveness_detector:
                # Определяем статус liveness
                if is_alive:
                    liveness_text = self.TEXT_LIVENESS_PASS
                    liveness_color = self.COLOR_MATCH
                else:
                    # Проверяем причину провала
                    if ear_value < 0.01:
                        liveness_text = self.TEXT_LIVENESS_NO_EYES
                    else:
                        liveness_text = self.TEXT_LIVENESS_BLINK
                    liveness_color = self.COLOR_DEAD

                # Отображаем индикатор liveness (самый верхний текст)
                liveness_y_offset = max(0, current_y_offset - 25)
                frame = self._draw_text_with_background(
                    frame,
                    liveness_text,
                    (x1, liveness_y_offset),
                    font_scale=0.5,
                    color=liveness_color,
                    bg_color=(0, 0, 0),
                    bg_opacity=0.6,
                    padding=3
                )

            # Draw name/info text with semi-transparent background using PIL (supports Cyrillic)
            name_y_offset = max(0, current_y_offset)
            for i, line in enumerate(match_text.split('\n')):
                text_x = x1
                text_y = name_y_offset + i * 30

                # Use PIL-based text rendering for Cyrillic support
                frame = self._draw_text_with_background(
                    frame,
                    line,
                    (text_x, text_y),
                    font_scale=0.7,
                    color=bbox_color,
                    bg_color=(0, 0, 0),
                    bg_opacity=0.6,
                    padding=5
                )

        return frame, len(faces), self.current_fps

    def get_database_count(self) -> int:
        """Возвращает количество записей в базе данных."""
        return len(self.db.list_identities())

    def cleanup(self):
        """Освобождение ресурсов."""
        self.model = None
        if self.liveness_detector:
            self.liveness_detector.reset()
            self.liveness_detector = None
        logger.info("Recognition engine cleaned up")