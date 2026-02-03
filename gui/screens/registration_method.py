"""
Экран выбора метода регистрации учеников.
Промежуточный экран между главным меню и экранами регистрации.
Phase 2: МЭШ интеграция.
"""

import customtkinter as ctk
from gui.screens.base_screen import BaseScreen
from config.colors import *
from config.spacing import *
from config.typography import *


class RegistrationMethodScreen(BaseScreen):
    """
    Экран выбора метода регистрации.

    Предоставляет три способа регистрации учеников:
    1. Захват через камеру (Phase 2) - активен
    2. Загрузка ZIP архива (Phase 3) - в разработке
    3. Добавить одного ученика (Phase 3) - в разработке
    """

    def __init__(self, parent, main_window):
        super().__init__(parent, main_window)
        self.setup_ui()

    def setup_ui(self):
        """Настройка интерфейса экрана выбора метода регистрации."""
        # Content frame (центрированный контейнер)
        content_frame = ctk.CTkFrame(
            self,
            fg_color="transparent",
            width=600
        )
        content_frame.place(relx=0.5, rely=0.5, anchor="center")

        # Заголовок
        title = ctk.CTkLabel(
            content_frame,
            text="Выберите способ регистрации",
            font=HEADING_LARGE["font"],
            text_color=TEXT_PRIMARY
        )
        title.pack(pady=(0, SPACE_XS))

        # Подзаголовок
        subtitle = ctk.CTkLabel(
            content_frame,
            text="Добавьте учеников в систему",
            font=BODY_LARGE["font"],
            text_color=TEXT_SECONDARY
        )
        subtitle.pack(pady=(0, SPACE_XXL))

        # Карточки методов регистрации
        methods = [
            {
                "title": "Захват через камеру",
                "description": "Сделайте 3 фото: прямо в камеру, немного вверх, немного вниз",
                "command": self.select_camera_registration,
                "enabled": True
            },
            {
                "title": "Загрузка ZIP архива",
                "description": "Множественная регистрация учеников",
                "command": self.select_zip_registration,
                "enabled": True  # Phase 3 - реализовано
            },
            {
                "title": "Добавить одного ученика",
                "description": "Ручное добавление 3 фотографий",
                "command": self.select_manual_registration,
                "enabled": True  # Phase 3 - реализовано
            }
        ]

        for method in methods:
            card = self.create_method_card(content_frame, method)
            card.pack(pady=SPACE_MD, fill="x")

        # Кнопка "Назад"
        back_button = ctk.CTkButton(
            content_frame,
            text="Назад",
            height=48,
            corner_radius=12,
            fg_color=SURFACE_RAISED,
            hover_color=SURFACE_ELEVATED,
            text_color=TEXT_PRIMARY,
            font=(CTK_FONT_FAMILY, 16),
            command=self.go_back
        )
        back_button.pack(pady=(SPACE_XXL, 0))

    def create_method_card(self, parent, method_data):
        """
        Создать карточку метода регистрации.

        Args:
            parent: родительский виджет
            method_data: dict с ключами title, description, command, enabled
        """
        enabled = method_data.get("enabled", True)

        # Цвета в зависимости от статуса
        if enabled:
            fg_color = SURFACE_RAISED
            hover_color = SURFACE_ELEVATED
            border_color_normal = SURFACE_RAISED  # Тот же цвет что и фон для эффекта "невидимости"
            border_color_hover = ACCENT_PRIMARY
            text_color = TEXT_PRIMARY
        else:
            fg_color = SURFACE_BASE
            hover_color = SURFACE_BASE
            border_color_normal = BORDER_SUBTLE
            border_color_hover = BORDER_SUBTLE
            text_color = TEXT_DISABLED

        # Формируем текст карточки
        title_text = method_data["title"]
        # Убрали метку (Phase 3) - все методы реализованы

        # РЕШЕНИЕ: Используем встроенный многострочный текст кнопки (как в main_menu)
        # Это обеспечивает корректное отображение border без перекрытия
        button_text = f"{title_text}\n \n{method_data['description']}"

        # Создаем кнопку с встроенным текстом (БЕЗ внутренних виджетов!)
        card = ctk.CTkButton(
            parent,
            text=button_text,
            height=110,
            corner_radius=12,
            fg_color=fg_color,
            hover_color=hover_color,
            border_width=2,
            border_color=border_color_normal,
            text_color=text_color,
            font=(CTK_FONT_FAMILY, 14),
            anchor="center",
            cursor="hand2" if enabled else "arrow",
            command=method_data["command"] if enabled else None
        )

        # Hover эффект только для активных карточек
        if enabled:
            def on_enter(e):
                card.configure(border_color=border_color_hover)

            def on_leave(e):
                card.configure(border_color=border_color_normal)

            card.bind("<Enter>", on_enter)
            card.bind("<Leave>", on_leave)

        return card

    def bind_click_recursive(self, widget, command):
        """Рекурсивно привязать клик ко всем дочерним виджетам."""
        widget.bind("<Button-1>", lambda e: command())
        for child in widget.winfo_children():
            self.bind_click_recursive(child, command)

    def bind_hover_recursive(self, widget, on_enter_command, on_leave_command):
        """
        Рекурсивно привязать обработчики hover к виджету и всем его потомкам.

        Args:
            widget: Виджет для привязки событий
            on_enter_command: Функция-обработчик события наведения
            on_leave_command: Функция-обработчик события покидания
        """
        widget.bind("<Enter>", lambda e: on_enter_command())
        widget.bind("<Leave>", lambda e: on_leave_command())
        for child in widget.winfo_children():
            self.bind_hover_recursive(child, on_enter_command, on_leave_command)

    def select_camera_registration(self):
        """Переход к регистрации через камеру (Phase 2)."""
        self.main_window.show_screen("registration")

    def select_zip_registration(self):
        """Переход к загрузке ZIP (Phase 3)."""
        self.main_window.show_screen("zip_registration")

    def select_manual_registration(self):
        """Переход к ручному добавлению (Phase 3)."""
        self.main_window.show_screen("manual_registration")

    def go_back(self):
        """Возврат в главное меню."""
        self.main_window.show_screen("main_menu")
