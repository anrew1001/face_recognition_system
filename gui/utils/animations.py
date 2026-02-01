"""
Система анимаций для дизайн-системы
Helper функции для создания плавных переходов и анимаций.
"""

import math
from typing import Callable, Optional, Any

# ============================================================================
# TIMING FUNCTIONS
# Определяют характер движения элементов
# ============================================================================

EASE_SMOOTH = "ease"  # Стандартная плавная анимация
EASE_LINEAR = "linear"  # Линейная анимация
EASE_IN = "ease_in"  # Ускорение в начале
EASE_OUT = "ease_out"  # Замедление в конце
EASE_IN_OUT = "ease_in_out"  # Ускорение в начале и замедление в конце

# ============================================================================
# DURATIONS
# Определяют длительность анимаций в миллисекундах
# ============================================================================

DURATION_INSTANT = 100  # Мгновенные feedback эффекты (button press)
DURATION_FAST = 200  # Быстрые переходы (hover states)
DURATION_NORMAL = 300  # Стандартные анимации (модальные окна)
DURATION_SLOW = 500  # Медленные, акцентированные переходы (screen transitions)

# ============================================================================
# EASING ФУНКЦИИ
# Математические функции для плавности анимаций
# ============================================================================

def ease_in_quad(t: float) -> float:
    """Квадратичное ускорение"""
    return t * t


def ease_out_quad(t: float) -> float:
    """Квадратичное замедление"""
    return t * (2 - t)


def ease_in_out_quad(t: float) -> float:
    """Квадратичное ускорение и замедление"""
    return 2 * t * t if t < 0.5 else -1 + (4 - 2 * t) * t


def ease_in_cubic(t: float) -> float:
    """Кубическое ускорение"""
    return t * t * t


def ease_out_cubic(t: float) -> float:
    """Кубическое замедление"""
    return (t - 1) ** 3 + 1


def ease_in_out_cubic(t: float) -> float:
    """Кубическое ускорение и замедление"""
    return 4 * t * t * t if t < 0.5 else (t - 1) * (2 * t - 2) * (2 * t - 2) + 1


def ease_smooth(t: float) -> float:
    """
    Плавная анимация (cubic-bezier эквивалент)
    Использование: большинство UI переходов
    """
    return ease_in_out_cubic(t)


# ============================================================================
# АНИМАЦИЯ ЧЕРЕЗ КОЛБЭКИ
# ============================================================================

class Animation:
    """
    Базовый класс для анимаций с использованием tkinter after callbacks.

    Attributes:
        widget: виджет, метод after которого используется для анимации
        duration: длительность анимации в миллисекундах
        easing_func: функция easing для плавности
        on_update: callback вызываемый каждый кадр с прогрессом (0.0 - 1.0)
        on_complete: callback вызываемый при завершении анимации
    """

    def __init__(
        self,
        widget: Any,
        duration: int,
        easing_func: Callable[[float], float] = ease_smooth,
        on_update: Optional[Callable[[float], None]] = None,
        on_complete: Optional[Callable[[], None]] = None
    ):
        self.widget = widget
        self.duration = duration
        self.easing_func = easing_func
        self.on_update = on_update
        self.on_complete = on_complete

        self._start_time = None
        self._is_running = False
        self._after_id = None

    def start(self):
        """Запускает анимацию"""
        if self._is_running:
            return

        import time
        self._start_time = time.time() * 1000  # в миллисекундах
        self._is_running = True
        self._animate()

    def stop(self):
        """Останавливает анимацию"""
        if self._after_id:
            self.widget.after_cancel(self._after_id)
            self._after_id = None
        self._is_running = False

    def _animate(self):
        """Внутренний метод для выполнения анимации"""
        if not self._is_running:
            return

        import time
        current_time = time.time() * 1000
        elapsed = current_time - self._start_time

        if elapsed >= self.duration:
            # Анимация завершена
            if self.on_update:
                self.on_update(1.0)
            self._is_running = False
            if self.on_complete:
                self.on_complete()
            return

        # Вычисляем прогресс с easing
        progress = elapsed / self.duration
        eased_progress = self.easing_func(progress)

        if self.on_update:
            self.on_update(eased_progress)

        # Планируем следующий кадр (~60 FPS)
        self._after_id = self.widget.after(16, self._animate)


def smooth_transition(
    widget: Any,
    start_value: float,
    end_value: float,
    duration: int,
    update_callback: Callable[[float], None],
    complete_callback: Optional[Callable[[], None]] = None,
    easing: str = "ease"
) -> Animation:
    """
    Создает плавную анимацию значения от start_value до end_value.

    Args:
        widget: виджет для использования метода after
        start_value: начальное значение
        end_value: конечное значение
        duration: длительность в миллисекундах
        update_callback: функция вызываемая с текущим значением
        complete_callback: функция вызываемая при завершении
        easing: тип easing ("ease", "ease_in", "ease_out", "ease_in_out", "linear")

    Returns:
        Animation: объект анимации (уже запущен)

    Example:
        >>> def update_opacity(value):
        ...     label.configure(fg_color=f"rgba(255, 255, 255, {value})")
        >>> smooth_transition(root, 0.0, 1.0, 300, update_opacity)
    """
    # Выбираем easing функцию
    easing_map = {
        "ease": ease_smooth,
        "ease_in": ease_in_cubic,
        "ease_out": ease_out_cubic,
        "ease_in_out": ease_in_out_cubic,
        "linear": lambda t: t
    }
    easing_func = easing_map.get(easing, ease_smooth)

    def on_update(progress: float):
        current_value = start_value + (end_value - start_value) * progress
        update_callback(current_value)

    animation = Animation(
        widget=widget,
        duration=duration,
        easing_func=easing_func,
        on_update=on_update,
        on_complete=complete_callback
    )
    animation.start()
    return animation


def fade_in(widget: Any, duration: int = DURATION_FAST, on_complete: Optional[Callable] = None):
    """
    Fade in анимация для виджета (если поддерживается платформой).
    Fallback: просто показывает виджет.

    Args:
        widget: виджет для анимации
        duration: длительность в миллисекундах
        on_complete: callback при завершении

    Note:
        CustomTkinter не поддерживает alpha transparency напрямую,
        поэтому используем fallback с instant появлением.
    """
    # Для CustomTkinter делаем instant show, так как alpha не поддерживается
    try:
        if hasattr(widget, 'grid'):
            widget.grid()
        elif hasattr(widget, 'pack'):
            widget.pack()
        elif hasattr(widget, 'place'):
            widget.place()
    except:
        pass

    if on_complete:
        widget.after(duration, on_complete)


def fade_out(widget: Any, duration: int = DURATION_FAST, on_complete: Optional[Callable] = None):
    """
    Fade out анимация для виджета (если поддерживается платформой).
    Fallback: прячет виджет после задержки.

    Args:
        widget: виджет для анимации
        duration: длительность в миллисекундах
        on_complete: callback при завершении
    """
    def hide_widget():
        try:
            if hasattr(widget, 'grid_forget'):
                widget.grid_forget()
            elif hasattr(widget, 'pack_forget'):
                widget.pack_forget()
            elif hasattr(widget, 'place_forget'):
                widget.place_forget()
        except:
            pass

        if on_complete:
            on_complete()

    # Прячем после задержки
    widget.after(duration, hide_widget)


def slide_in(
    widget: Any,
    direction: str = "right",
    duration: int = DURATION_NORMAL,
    distance: int = 100
):
    """
    Анимация slide in (заглушка для будущей реализации).

    Args:
        widget: виджет для анимации
        direction: направление ("left", "right", "top", "bottom")
        duration: длительность в миллисекундах
        distance: расстояние смещения в пикселях
    """
    # Заглушка - CustomTkinter ограничен в анимациях позиций
    # В будущем можно реализовать через place и изменение x/y координат
    pass


def pulse_effect(widget: Any, duration: int = DURATION_INSTANT):
    """
    Эффект пульсации (быстрое увеличение и уменьшение).
    Используется для feedback при клике.

    Args:
        widget: виджет для анимации
        duration: длительность одного цикла

    Note:
        Заглушка - требует поддержки scale трансформаций
    """
    # Заглушка для будущей реализации
    pass


# ============================================================================
# UTILITY ФУНКЦИИ
# ============================================================================

def delayed_call(widget: Any, delay: int, callback: Callable):
    """
    Вызывает callback после задержки.

    Args:
        widget: виджет для использования метода after
        delay: задержка в миллисекундах
        callback: функция для вызова

    Returns:
        str: ID от after для возможной отмены
    """
    return widget.after(delay, callback)


def cancel_delayed_call(widget: Any, after_id: str):
    """
    Отменяет отложенный вызов.

    Args:
        widget: виджет который создал вызов
        after_id: ID от after
    """
    try:
        widget.after_cancel(after_id)
    except:
        pass
