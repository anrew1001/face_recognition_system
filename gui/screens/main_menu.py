"""
Главное меню приложения.
Профессиональный дизайн согласно дизайн-системе с янтарными акцентами.
"""

import customtkinter as ctk
from gui.screens.base_screen import BaseScreen
from gui.components.status_bar import StatusBar
from config.colors import *
from config.spacing import *
from config.typography import *
from config.settings_manager import settings


def bind_click_recursive(widget, command):
    """
    Рекурсивно привязывает обработчик клика ко всем дочерним виджетам.

    Решает проблему когда внутренние виджеты (labels, frames) блокируют
    события клика и не передают их родительской кнопке.

    Args:
        widget: Родительский виджет (обычно кнопка)
        command: Функция-обработчик клика
    """
    # Привязываем клик к самому виджету
    widget.bind("<Button-1>", lambda e: command())

    # Устанавливаем курсор pointer для визуального feedback
    try:
        widget.configure(cursor="hand2")
    except:
        pass  # Некоторые виджеты не поддерживают cursor

    # Рекурсивно применяем к всем дочерним виджетам
    for child in widget.winfo_children():
        bind_click_recursive(child, command)


class MainMenuScreen(BaseScreen):
    """
    Экран главного меню с современным премиум-дизайном.
    Использует теплую цветовую гамму и уютный стиль интерфейса.
    """

    def __init__(self, parent, main_window):
        super().__init__(parent, main_window)
        self._build_ui()

    def _build_ui(self):
        """Строит пользовательский интерфейс главного меню."""
        # Основной контейнер
        main_container = ctk.CTkFrame(self, fg_color=SURFACE_BASE)
        main_container.pack(fill="both", expand=True)

        # Центральная область с контентом
        self._create_center_panel(main_container)

        # Нижняя панель со статус-баром
        self._create_bottom_panel(main_container)

    def _create_center_panel(self, parent):
        """
        Создает центральную панель с заголовками и кнопками согласно дизайн-системе.

        Args:
            parent: Родительский виджет
        """
        # Основной контейнер с прозрачным фоном
        center_panel = ctk.CTkFrame(parent, fg_color=TRANSPARENT)
        center_panel.pack(fill="both", expand=True)

        # Wrapper для центрирования с ограничением ширины
        wrapper = ctk.CTkFrame(center_panel, fg_color=TRANSPARENT)
        wrapper.place(relx=0.5, rely=0.5, anchor="center")

        # Content frame с максимальной шириной 500px
        content_frame = ctk.CTkFrame(wrapper, fg_color=TRANSPARENT, width=500)
        content_frame.pack(padx=SPACE_LG, pady=SPACE_LG)

        # ====================================================================
        # ЗАГОЛОВОК И ПОДЗАГОЛОВОК
        # ====================================================================
        header_frame = ctk.CTkFrame(content_frame, fg_color=TRANSPARENT)
        header_frame.pack(pady=(SPACE_HUGE, SPACE_XXL))

        # Заголовок - HEADING_MEGA стиль
        title = ctk.CTkLabel(
            header_frame,
            text="Система распознавания лиц",
            font=HEADING_MEGA["font"],
            text_color=HEADING_MEGA["text_color"]
        )
        title.pack()

        # Подзаголовок - BODY_LARGE стиль
        subtitle = ctk.CTkLabel(
            header_frame,
            text="Выберите действие",
            font=BODY_LARGE["font"],
            text_color=TEXT_SECONDARY
        )
        subtitle.pack(pady=(SPACE_XS, 0))

        # ====================================================================
        # ГЛАВНАЯ КНОПКА - РАСПОЗНАВАНИЕ (PRIMARY стиль)
        # ====================================================================
        # Используем простой подход с встроенным многострочным текстом
        # Это обеспечивает единый янтарный фон и полную кликабельность
        recognition_button = ctk.CTkButton(
            content_frame,
            text="Распознавание\n \nНачать идентификацию лиц",
            command=self._on_recognition_click,
            height=130,
            fg_color=ACCENT_PRIMARY,
            hover_color=ACCENT_HOVER,
            text_color=TEXT_PRIMARY,
            font=HEADING_MEDIUM["font"],
            corner_radius=16,
            anchor="center",
            cursor="hand2"
        )
        recognition_button.pack(fill="x", pady=(0, SPACE_LG))

        # ====================================================================
        # ВТОРИЧНЫЕ КНОПКИ (SECONDARY стиль)
        # ====================================================================
        # Кнопка регистрации
        self._create_secondary_button(
            content_frame,
            text="Регистрация",
            icon="[+]",  # Текстовый placeholder
            command=self._on_registration_click
        )

        # Кнопка базы данных
        self._create_secondary_button(
            content_frame,
            text="База данных",
            icon="[DB]",  # Текстовый placeholder
            command=self._on_database_click
        )

        # Кнопка настроек
        self._create_secondary_button(
            content_frame,
            text="Настройки",
            icon="[⚙]",  # Текстовый placeholder
            command=self._on_settings_click,
            is_last=True
        )

    def _create_secondary_button(self, parent, text, icon, command, is_last=False):
        """
        Создает вторичную кнопку согласно SECONDARY стилю дизайн-системы.

        Args:
            parent: Родительский виджет
            text: Текст кнопки
            icon: Иконка (текстовый placeholder)
            command: Функция-обработчик нажатия
            is_last: Последняя кнопка в списке (без spacing снизу)
        """
        # Вычисляем spacing снизу
        bottom_spacing = 0 if is_last else SPACE_SM

        # Создаем кнопку с SECONDARY стилем (outlined)
        # Используем простой подход с текстом для избежания проблем с наложением
        button = ctk.CTkButton(
            parent,
            text=f"{icon}  {text}",
            height=85,
            fg_color=TRANSPARENT,
            hover_color=SURFACE_ELEVATED,
            text_color=TEXT_PRIMARY,
            border_width=2,
            border_color=BORDER_EMPHASIS,
            corner_radius=12,
            font=HEADING_SMALL["font"],
            anchor="center",
            cursor="hand2",
            command=command
        )
        button.pack(fill="x", pady=(0, bottom_spacing))

        # Hover эффекты согласно спецификации SECONDARY кнопки
        def on_enter(e):
            button.configure(
                border_color=ACCENT_PRIMARY,
                hover_color=SURFACE_ELEVATED
            )

        def on_leave(e):
            button.configure(border_color=BORDER_EMPHASIS)

        button.bind("<Enter>", on_enter)
        button.bind("<Leave>", on_leave)

    def _create_bottom_panel(self, parent):
        """
        Создает нижнюю панель со статус-баром.

        Args:
            parent: Родительский виджет
        """
        # Статус-бар
        self.status_bar = StatusBar(parent)
        self.status_bar.pack(side="bottom", fill="x")

    # ========================================================================
    # ОБРАБОТЧИКИ СОБЫТИЙ
    # ========================================================================

    def _on_recognition_click(self):
        """Обработчик нажатия кнопки распознавания."""
        self.main_window.show_screen("recognition")

    def _on_registration_click(self):
        """Обработчик нажатия кнопки регистрации."""
        # Phase 2: Переход на промежуточный экран выбора метода регистрации
        self.main_window.show_screen("registration_method")

    def _on_database_click(self):
        """Обработчик нажатия кнопки базы данных."""
        self.main_window.show_screen("database")

    def _on_settings_click(self):
        """Обработчик нажатия кнопки настроек."""
        self.main_window.show_screen("settings")

    # ========================================================================
    # МЕТОДЫ ЖИЗНЕННОГО ЦИКЛА ЭКРАНА
    # ========================================================================

    def hide(self):
        """Скрывает главное меню при переключении на другой экран."""
        super().hide()

    def show(self):
        """Показывает главное меню и обновляет статус-бар."""
        super().show()

        # ✅ ИСПРАВЛЕНО: Обновляем StatusBar при каждом показе главного меню
        # Это гарантирует, что модель всегда актуальная после изменений в настройках
        current_model = settings.get("model_name", "buffalo_l")
        self.status_bar.update_model_name(current_model)

        # Обновляем количество записей в БД
        try:
            from database import IdentityDatabase
            from config.encryption_config import get_passphrase
            from pathlib import Path

            db = IdentityDatabase()
            db_path = Path("data/identities.npz")

            if db_path.exists() or db_path.with_suffix(db_path.suffix + '.enc').exists():
                passphrase = get_passphrase()
                db.load(str(db_path), passphrase=passphrase)
                count = len(db.list_identities())
                self.status_bar.update_db_count(count)
        except Exception as e:
            # Если не удалось загрузить БД - не критично, просто не обновляем счетчик
            pass
