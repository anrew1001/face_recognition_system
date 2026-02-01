"""
Типографическая система дизайн-системы
Определяет шрифты, размеры, веса и стили текста для всего приложения.
"""

from config.colors import TEXT_PRIMARY, TEXT_SECONDARY, TEXT_TERTIARY

# ============================================================================
# ШРИФТОВАЯ СЕМЬЯ
# ============================================================================

FONT_FAMILY = "-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif"
"""
System font stack для нативного ощущения и быстрой загрузки
Автоматически использует системный шрифт платформы
"""

# Для CustomTkinter используем просто название системного шрифта
CTK_FONT_FAMILY = "Helvetica"
"""
Шрифт для CustomTkinter (упрощенная версия для совместимости)
"""

# ============================================================================
# ЗАГОЛОВКИ
# ============================================================================

HEADING_MEGA = {
    "font": (CTK_FONT_FAMILY, 36),
    "text_color": TEXT_PRIMARY,
    "size": 36,
    "weight": "normal",  # 400
    "line_height": 1.2,
    "letter_spacing": -0.5
}
"""
Мега заголовок
Использование: главные заголовки экранов
Пример: "Система распознавания лиц"
"""

HEADING_LARGE = {
    "font": (CTK_FONT_FAMILY, 28, "bold"),
    "text_color": TEXT_PRIMARY,
    "size": 28,
    "weight": "bold",  # 600
    "line_height": 1.3,
    "letter_spacing": -0.3
}
"""
Большой заголовок
Использование: заголовки секций
Пример: "Настройки распознавания"
"""

HEADING_MEDIUM = {
    "font": (CTK_FONT_FAMILY, 24, "bold"),
    "text_color": TEXT_PRIMARY,
    "size": 24,
    "weight": "bold",  # 600
    "line_height": 1.3,
    "letter_spacing": 0
}
"""
Средний заголовок
Использование: подзаголовки, модальные окна
Пример: "Регистрация нового лица"
"""

HEADING_SMALL = {
    "font": (CTK_FONT_FAMILY, 20, "bold"),
    "text_color": TEXT_PRIMARY,
    "size": 20,
    "weight": "bold",  # 600
    "line_height": 1.4,
    "letter_spacing": 0
}
"""
Малый заголовок
Использование: карточки, панели
Пример: названия в навигационных кнопках
"""

# ============================================================================
# ОСНОВНОЙ ТЕКСТ
# ============================================================================

BODY_LARGE = {
    "font": (CTK_FONT_FAMILY, 16),
    "text_color": TEXT_PRIMARY,
    "size": 16,
    "weight": "normal",  # 400
    "line_height": 1.5,
    "letter_spacing": 0
}
"""
Крупный body текст
Использование: основной контент, важные описания
Пример: подзаголовки на главном экране
"""

BODY_DEFAULT = {
    "font": (CTK_FONT_FAMILY, 14),
    "text_color": TEXT_PRIMARY,
    "size": 14,
    "weight": "normal",  # 400
    "line_height": 1.5,
    "letter_spacing": 0
}
"""
Стандартный body текст
Использование: основной текст интерфейса, кнопки, labels
Пример: большинство текста в приложении
"""

BODY_SMALL = {
    "font": (CTK_FONT_FAMILY, 13),
    "text_color": TEXT_SECONDARY,
    "size": 13,
    "weight": "normal",  # 400
    "line_height": 1.4,
    "letter_spacing": 0
}
"""
Малый body текст
Использование: вторичная информация, подписи
Пример: описания под заголовками кнопок
"""

# ============================================================================
# ВСПОМОГАТЕЛЬНЫЙ ТЕКСТ
# ============================================================================

CAPTION = {
    "font": (CTK_FONT_FAMILY, 12),
    "text_color": TEXT_TERTIARY,
    "size": 12,
    "weight": "normal",  # 400
    "line_height": 1.3,
    "letter_spacing": 0
}
"""
Подписи и timestamps
Использование: метаданные, timestamps, очень мелкий текст
Пример: "2 минуты назад", счетчики
"""

LABEL = {
    "font": (CTK_FONT_FAMILY, 12, "bold"),
    "text_color": TEXT_SECONDARY,
    "size": 12,
    "weight": "medium",  # 500
    "line_height": 1.2,
    "letter_spacing": 0.5,
    "transform": "uppercase"
}
"""
Labels для полей формы
Использование: labels input полей, категории
Пример: "ИМЯ", "НАСТРОЙКИ"
"""

# ============================================================================
# СПЕЦИАЛИЗИРОВАННЫЕ СТИЛИ
# ============================================================================

BUTTON_TEXT_LARGE = {
    "font": (CTK_FONT_FAMILY, 16, "bold"),
    "text_color": TEXT_PRIMARY,
    "size": 16,
    "weight": "bold",
    "letter_spacing": 0
}
"""
Текст для больших кнопок
Использование: PRIMARY кнопки, главные CTA
"""

BUTTON_TEXT_DEFAULT = {
    "font": (CTK_FONT_FAMILY, 14, "bold"),
    "text_color": TEXT_PRIMARY,
    "size": 14,
    "weight": "bold",
    "letter_spacing": 0
}
"""
Текст для стандартных кнопок
Использование: SECONDARY кнопки, обычные действия
"""

CODE_TEXT = {
    "font": ("Courier New", 13),
    "text_color": TEXT_PRIMARY,
    "size": 13,
    "weight": "normal",
    "line_height": 1.5,
    "letter_spacing": 0
}
"""
Моноширинный текст
Использование: ID, технические данные, коды
"""

# ============================================================================
# HELPER ФУНКЦИИ
# ============================================================================

def get_font_tuple(style_dict: dict) -> tuple:
    """
    Извлекает font tuple из словаря стиля для использования в CustomTkinter

    Args:
        style_dict: словарь со стилем (HEADING_MEGA, BODY_DEFAULT, и т.д.)

    Returns:
        tuple: (font_family, size) или (font_family, size, weight)

    Examples:
        >>> get_font_tuple(HEADING_LARGE)
        ('Helvetica', 28, 'bold')
        >>> get_font_tuple(BODY_DEFAULT)
        ('Helvetica', 14)
    """
    return style_dict["font"]


def get_text_color(style_dict: dict) -> str:
    """
    Извлекает цвет текста из словаря стиля

    Args:
        style_dict: словарь со стилем

    Returns:
        str: цвет в формате HEX или rgba

    Examples:
        >>> get_text_color(HEADING_LARGE)
        '#E5E7EB'
    """
    return style_dict["text_color"]


def create_custom_style(base_style: dict, **overrides) -> dict:
    """
    Создает кастомный стиль на основе существующего с переопределениями

    Args:
        base_style: базовый стиль для наследования
        **overrides: параметры для переопределения

    Returns:
        dict: новый словарь стиля

    Examples:
        >>> custom = create_custom_style(BODY_DEFAULT, text_color="#FF0000")
        >>> custom["text_color"]
        '#FF0000'
    """
    style = base_style.copy()
    style.update(overrides)
    return style
