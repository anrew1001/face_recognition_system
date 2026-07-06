"""Helper для отрисовки Unicode/кириллицы в OpenCV через PIL."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# Кэш загруженных шрифтов
_font_cache = {}


def find_system_font():
    """Найти системный шрифт с поддержкой кириллицы."""
    font_paths = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",  # macOS
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",  # macOS
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",  # Linux
        "C:\\Windows\\Fonts\\arial.ttf",  # Windows
    ]

    for font_path in font_paths:
        if Path(font_path).exists():
            logger.info(f"[OK] Найден шрифт: {font_path}")
            return font_path

    logger.warning("WARNING: Системный шрифт не найден, используется default")
    return None


def put_cyrillic_text(
    img: np.ndarray,
    text: str,
    position: tuple,
    font_size: int = 24,
    color: tuple = (255, 255, 255),
    bg_color: tuple = None,
    padding: int = 5
) -> np.ndarray:
    """
    Отрисовать текст с поддержкой кириллицы.

    Args:
        img: OpenCV изображение (BGR)
        text: Текст для отрисовки
        position: (x, y) координаты
        font_size: Размер шрифта
        color: Цвет текста в BGR
        bg_color: Цвет фона (None = без фона)
        padding: Отступ фона

    Returns:
        Изображение с текстом
    """
    logger.debug(f"Отрисовка текста: '{text}' в позиции {position}")

    # Конвертируем BGR в RGB для PIL
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)

    # Загружаем шрифт (с кэшированием)
    cache_key = font_size
    if cache_key not in _font_cache:
        font_path = find_system_font()
        try:
            if font_path:
                _font_cache[cache_key] = ImageFont.truetype(font_path, font_size)
                logger.info(f"[OK] Шрифт загружен: {font_size}px")
            else:
                _font_cache[cache_key] = ImageFont.load_default()
                logger.warning("WARNING: Используется default шрифт")
        except Exception as e:
            logger.error(f"[ERROR] Ошибка загрузки шрифта: {e}")
            _font_cache[cache_key] = ImageFont.load_default()

    font = _font_cache[cache_key]

    # Конвертируем цвета BGR -> RGB
    text_color_rgb = (color[2], color[1], color[0])

    # Рисуем фон если нужен
    if bg_color is not None:
        # Вычисляем размер текста
        bbox = draw.textbbox(position, text, font=font)
        bg_color_rgb = (bg_color[2], bg_color[1], bg_color[0])

        # Рисуем прямоугольник с padding
        draw.rectangle(
            [bbox[0] - padding, bbox[1] - padding,
             bbox[2] + padding, bbox[3] + padding],
            fill=bg_color_rgb
        )

    # Рисуем текст
    draw.text(position, text, font=font, fill=text_color_rgb)

    logger.debug(f"[OK] Текст отрисован успешно")

    # Конвертируем обратно в BGR
    img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    return img_bgr
