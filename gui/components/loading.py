"""
Компоненты индикаторов загрузки и feedback
LoadingOverlay, Spinner, ToastNotification для визуального feedback пользователю.
"""

import customtkinter as ctk
import math
from typing import Optional, Literal

from config.colors import *
from config.spacing import *
from config.typography import *


class Spinner(ctk.CTkCanvas):
    """
    Анимированный янтарный spinner для индикации загрузки.

    Attributes:
        size: размер spinner в пикселях (24 или 48)
        color: цвет spinner (по умолчанию ACCENT_PRIMARY)
        line_width: толщина линии spinner
    """

    def __init__(
        self,
        master,
        size: int = 48,
        color: str = ACCENT_PRIMARY,
        line_width: int = 4,
        **kwargs
    ):
        # Убираем параметры которые не поддерживаются CTkCanvas
        kwargs.pop('fg_color', None)

        super().__init__(
            master,
            width=size,
            height=size,
            bg=SURFACE_DEEPEST,
            highlightthickness=0,
            **kwargs
        )

        self.size = size
        self.color = color
        self.line_width = line_width
        self._angle = 0
        self._is_animating = False
        self._after_id = None

    def start(self):
        """Запускает анимацию вращения"""
        if self._is_animating:
            return

        self._is_animating = True
        self._animate()

    def stop(self):
        """Останавливает анимацию"""
        self._is_animating = False
        if self._after_id:
            self.after_cancel(self._after_id)
            self._after_id = None

    def _animate(self):
        """Внутренний метод для анимации вращения"""
        if not self._is_animating:
            return

        self.delete("all")  # Очищаем canvas

        # Рисуем частичную окружность с trailing эффектом
        center = self.size / 2
        radius = (self.size - self.line_width) / 2

        # Рисуем дугу (270 градусов для trailing эффекта)
        arc_extent = 270
        self.create_arc(
            self.line_width, self.line_width,
            self.size - self.line_width, self.size - self.line_width,
            start=self._angle,
            extent=arc_extent,
            outline=self.color,
            width=self.line_width,
            style="arc"
        )

        # Обновляем угол для следующего кадра
        self._angle = (self._angle + 10) % 360

        # Планируем следующий кадр (~60 FPS)
        self._after_id = self.after(16, self._animate)

    def destroy(self):
        """Очистка перед удалением"""
        self.stop()
        super().destroy()


class LoadingOverlay(ctk.CTkFrame):
    """
    Полноэкранный overlay с индикатором загрузки.

    Используется для модальных операций типа запуска камеры или сохранения в БД.

    Attributes:
        message: текст сообщения под spinner
        spinner_size: размер spinner (24 или 48)
    """

    def __init__(
        self,
        master,
        message: str = "Загрузка...",
        spinner_size: int = 48,
        **kwargs
    ):
        # Используем SURFACE_DEEPEST вместо OVERLAY_DARK (Tkinter не поддерживает rgba)
        super().__init__(
            master,
            fg_color=SURFACE_DEEPEST,
            corner_radius=0,
            **kwargs
        )

        # Центральный контейнер
        self.center_frame = ctk.CTkFrame(
            self,
            fg_color=SURFACE_RAISED,
            corner_radius=16
        )
        self.center_frame.place(relx=0.5, rely=0.5, anchor="center")

        # Внутренний контейнер с padding
        content_frame = ctk.CTkFrame(
            self.center_frame,
            fg_color=TRANSPARENT
        )
        content_frame.pack(padx=SPACE_XXL, pady=SPACE_XXL)

        # Spinner
        self.spinner = Spinner(
            content_frame,
            size=spinner_size,
            color=ACCENT_PRIMARY
        )
        self.spinner.pack(pady=(0, SPACE_LG))

        # Текст сообщения
        self.message_label = ctk.CTkLabel(
            content_frame,
            text=message,
            font=BODY_LARGE["font"],
            text_color=TEXT_PRIMARY
        )
        self.message_label.pack()

    def show(self):
        """Показывает overlay и запускает анимацию"""
        self.place(relx=0, rely=0, relwidth=1, relheight=1)
        self.lift()  # Поднимаем на передний план
        self.spinner.start()

    def hide(self):
        """Прячет overlay и останавливает анимацию"""
        self.spinner.stop()
        self.place_forget()

    def update_message(self, message: str):
        """Обновляет текст сообщения"""
        self.message_label.configure(text=message)

    def destroy(self):
        """Очистка перед удалением"""
        self.spinner.stop()
        super().destroy()


class ToastNotification(ctk.CTkFrame):
    """
    Всплывающее уведомление в правом верхнем углу.

    Auto-dismiss после заданного времени.

    Attributes:
        message: текст уведомления
        type: тип уведомления ("success", "warning", "error", "info")
        duration: время показа в миллисекундах
    """

    def __init__(
        self,
        master,
        message: str,
        type: Literal["success", "warning", "error", "info"] = "info",
        duration: int = 4000,
        **kwargs
    ):
        # Определяем цвета на основе типа
        type_colors = {
            "success": SUCCESS,
            "warning": WARNING,
            "error": ERROR,
            "info": INFO
        }
        accent_color = type_colors.get(type, INFO)

        super().__init__(
            master,
            fg_color=SURFACE_OVERLAY,
            corner_radius=12,
            border_width=0,
            width=360,
            height=64,
            **kwargs
        )

        # Фиксируем размер
        self.pack_propagate(False)

        # Цветная полоска слева
        color_bar = ctk.CTkFrame(
            self,
            fg_color=accent_color,
            width=3,
            corner_radius=0
        )
        color_bar.pack(side="left", fill="y")

        # Контент
        content_frame = ctk.CTkFrame(
            self,
            fg_color=TRANSPARENT
        )
        content_frame.pack(side="left", fill="both", expand=True, padx=SPACE_MD, pady=SPACE_SM)

        # Иконка типа (текстовый placeholder)
        type_icons = {
            "success": "[OK]",
            "warning": "WARNING",
            "error": "X",
            "info": "INFO"
        }
        icon_text = type_icons.get(type, "INFO")

        icon_label = ctk.CTkLabel(
            content_frame,
            text=icon_text,
            font=(CTK_FONT_FAMILY, 20),
            text_color=accent_color,
            width=24
        )
        icon_label.pack(side="left", padx=(0, SPACE_SM))

        # Текст сообщения
        message_label = ctk.CTkLabel(
            content_frame,
            text=message,
            font=BODY_DEFAULT["font"],
            text_color=TEXT_PRIMARY,
            anchor="w",
            justify="left"
        )
        message_label.pack(side="left", fill="both", expand=True)

        # Сохраняем ID для отложенного удаления
        self._dismiss_id = None
        self.duration = duration

    def show(self, x: int = None, y: int = None):
        """
        Показывает уведомление с анимацией slide in.

        Args:
            x: X координата (если None, показывается в правом верхнем углу)
            y: Y координата (если None, отступ 20px от верха)
        """
        if x is None or y is None:
            # Позиционируем в правом верхнем углу
            master_width = self.master.winfo_width()
            x = master_width - 360 - 20  # ширина toast + отступ
            y = 20

        # Начальная позиция (за пределами экрана справа)
        start_x = master_width if x is not None else 0

        # Показываем сразу в конечной позиции (упрощенная версия без анимации)
        self.place(x=x, y=y)
        self.lift()

        # Автоматическое исчезновение
        if self.duration > 0:
            self._dismiss_id = self.after(self.duration, self.dismiss)

    def dismiss(self):
        """Убирает уведомление"""
        if self._dismiss_id:
            self.after_cancel(self._dismiss_id)
            self._dismiss_id = None

        # Прячем с небольшой задержкой для плавности
        self.place_forget()

        # Полностью удаляем через короткое время
        self.after(100, self.destroy)


def show_toast(
    parent,
    message: str,
    type: Literal["success", "warning", "error", "info"] = "info",
    duration: int = 4000
):
    """
    Helper функция для быстрого показа toast уведомления.

    Args:
        parent: родительский виджет
        message: текст сообщения
        type: тип уведомления
        duration: длительность показа в миллисекундах

    Example:
        >>> show_toast(root, "Сохранено успешно!", "success")
    """
    toast = ToastNotification(parent, message=message, type=type, duration=duration)
    toast.show()
    return toast


class ProgressBar(ctk.CTkFrame):
    """
    Индикатор прогресса для длительных операций.

    Attributes:
        progress: текущий прогресс от 0.0 до 1.0
        show_percentage: показывать ли процент
    """

    def __init__(
        self,
        master,
        width: int = 300,
        height: int = 8,
        show_percentage: bool = True,
        **kwargs
    ):
        super().__init__(
            master,
            fg_color=BORDER_DEFAULT,
            corner_radius=height // 2,
            width=width,
            height=height,
            **kwargs
        )

        self.progress_width = width
        self.progress_height = height
        self._progress = 0.0

        # Полоска прогресса
        self.progress_fill = ctk.CTkFrame(
            self,
            fg_color=ACCENT_PRIMARY,
            corner_radius=height // 2,
            width=0,
            height=height
        )
        self.progress_fill.place(x=0, y=0)

        # Label с процентами (если нужен)
        self.percentage_label = None
        if show_percentage:
            self.percentage_label = ctk.CTkLabel(
                master,
                text="0%",
                font=CAPTION["font"],
                text_color=TEXT_SECONDARY
            )

    def set_progress(self, value: float):
        """
        Устанавливает прогресс.

        Args:
            value: значение от 0.0 до 1.0
        """
        self._progress = max(0.0, min(1.0, value))

        # Обновляем ширину полоски
        new_width = int(self.progress_width * self._progress)
        self.progress_fill.configure(width=new_width)

        # Обновляем текст процентов
        if self.percentage_label:
            percentage = int(self._progress * 100)
            self.percentage_label.configure(text=f"{percentage}%")

    def get_progress(self) -> float:
        """Возвращает текущий прогресс"""
        return self._progress
