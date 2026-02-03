"""
Экран настроек приложения.
Позволяет пользователю управлять параметрами распознавания.
"""

import logging
import threading
import subprocess
import sys
from pathlib import Path
import customtkinter as ctk

from gui.screens.base_screen import BaseScreen
from gui.components.status_bar import StatusBar
from config.colors import *
from config.spacing import *
from config.typography import *
from config.settings_manager import settings
from config.encryption_config import get_passphrase
from database import IdentityDatabase
from core.sync_client import SyncClient

logger = logging.getLogger(__name__)


class SettingsScreen(BaseScreen):
    """
    Экран настроек приложения.

    Позволяет настроить:
    - Включение/выключение liveness detection (проверка живости через моргание)
    - Порог уверенности детекции лица (0.3-0.8)
    - Порог сходства для распознавания (0.3-0.7)
    """

    def __init__(self, parent, main_window):
        super().__init__(parent, main_window)

        # ✅ Флаг для контроля когда срабатывает callback изменения модели
        # Используется чтобы избежать рекурсии при программной установке значения
        self._ignore_model_change_callback = False

        # ✅ НОВОЕ: Управление Sync Server
        self.sync_server_process = None
        self.server_running = False

        self._create_widgets()
        self._load_settings()

        # Настраиваем плавную прокрутку колесиком мыши и тачпадом
        self._setup_mousewheel_scrolling()

        logger.info("SettingsScreen initialized")

    def _create_widgets(self):
        """Создает виджеты экрана настроек."""

        # Основной контейнер (заполняет весь экран)
        main_container = ctk.CTkFrame(self, fg_color=DARK_BG)
        main_container.pack(fill="both", expand=True)

        # Заголовок
        header_frame = ctk.CTkFrame(main_container, fg_color="transparent")
        header_frame.pack(fill="x", padx=20, pady=(20, 10))

        title_label = ctk.CTkLabel(
            header_frame,
            text="Настройки",
            font=("Roboto", 28, "bold"),
            text_color=LIGHT_TEXT
        )
        title_label.pack(side="left")

        # === КНОПКИ УПРАВЛЕНИЯ внизу (упаковываем ПЕРВЫМИ чтобы были видны) ===
        buttons_frame = ctk.CTkFrame(main_container, fg_color="transparent")
        buttons_frame.pack(side="bottom", fill="x", padx=40, pady=(10, 20))

        # Кнопка "Назад в меню" (слева)
        self.back_button = ctk.CTkButton(
            buttons_frame,
            text="◀ Назад в меню",
            font=("Roboto", 16),
            height=50,
            fg_color=CYAN_ACCENT,
            hover_color=CYAN_HOVER,
            text_color=LIGHT_TEXT,
            corner_radius=10,
            command=self._on_back_click
        )
        self.back_button.pack(side="left")

        # Кнопка "Синхронизировать настройки" (справа)
        self.sync_button = ctk.CTkButton(
            buttons_frame,
            text="📤 Синхронизировать",
            font=("Roboto", 14, "bold"),
            height=40,
            fg_color=CYAN_ACCENT,
            hover_color=CYAN_HOVER,
            text_color=LIGHT_TEXT,
            corner_radius=8,
            command=self._on_sync_config_click
        )
        self.sync_button.pack(side="right", padx=(10, 0))

        # Кнопка "Сбросить к дефолтным" (справа)
        self.reset_button = ctk.CTkButton(
            buttons_frame,
            text="Сбросить к дефолтным",
            font=("Roboto", 14),
            height=40,
            fg_color=TRANSPARENT,
            hover_color="#555555",
            text_color=LIGHT_TEXT,
            border_width=2,
            border_color="#555555",
            corner_radius=8,
            command=self._on_reset_click
        )
        self.reset_button.pack(side="right", padx=(10, 0))

        # Основная область с настройками (прокручиваемая)
        self.content_frame = ctk.CTkScrollableFrame(main_container, fg_color=DARK_BG)
        self.content_frame.pack(fill="both", expand=True, padx=40, pady=(0, 10))

        # === LIVENESS DETECTION ===
        liveness_frame = self._create_setting_frame(self.content_frame)
        liveness_frame.pack(fill="x", pady=(0, 30))

        # Заголовок настройки
        liveness_label = ctk.CTkLabel(
            liveness_frame,
            text="Liveness Detection",
            font=("Roboto", 18, "bold"),
            text_color=LIGHT_TEXT
        )
        liveness_label.pack(anchor="w", pady=(0, 5))

        # Описание
        liveness_desc = ctk.CTkLabel(
            liveness_frame,
            text="Проверка живости через моргание. Отключите для повышения FPS.",
            font=("Roboto", 12),
            text_color="#AAAAAA",
            wraplength=600,
            justify="left"
        )
        liveness_desc.pack(anchor="w", pady=(0, 10))

        # Switch для liveness
        self.liveness_switch = ctk.CTkSwitch(
            liveness_frame,
            text="Включить проверку живости",
            font=("Roboto", 14),
            text_color=LIGHT_TEXT,
            fg_color=CYAN_ACCENT,
            progress_color=CYAN_HOVER,
            button_color=LIGHT_TEXT,
            button_hover_color="#DDDDDD",
            command=self._on_liveness_toggle
        )
        self.liveness_switch.pack(anchor="w", pady=(0, 10))

        # === DETECTION THRESHOLD ===
        det_threshold_frame = self._create_setting_frame(self.content_frame)
        det_threshold_frame.pack(fill="x", pady=(0, 30))

        # Заголовок
        det_threshold_label = ctk.CTkLabel(
            det_threshold_frame,
            text="Порог уверенности детекции",
            font=("Roboto", 18, "bold"),
            text_color=LIGHT_TEXT
        )
        det_threshold_label.pack(anchor="w", pady=(0, 5))

        # Описание
        det_threshold_desc = ctk.CTkLabel(
            det_threshold_frame,
            text="Минимальная уверенность для детекции лица. Выше = меньше ложных срабатываний.",
            font=("Roboto", 12),
            text_color="#AAAAAA",
            wraplength=600,
            justify="left"
        )
        det_threshold_desc.pack(anchor="w", pady=(0, 10))

        # Контейнер для слайдера и значения
        det_slider_container = ctk.CTkFrame(det_threshold_frame, fg_color="transparent")
        det_slider_container.pack(fill="x", pady=(0, 10))

        # Слайдер
        self.det_threshold_slider = ctk.CTkSlider(
            det_slider_container,
            from_=0.3,
            to=0.8,
            number_of_steps=50,
            width=400,
            fg_color="#555555",
            progress_color=CYAN_ACCENT,
            button_color=CYAN_HOVER,
            button_hover_color=CYAN_ACCENT,
            command=self._on_det_threshold_change
        )
        self.det_threshold_slider.pack(side="left", padx=(0, 20))

        # Текущее значение
        self.det_threshold_value_label = ctk.CTkLabel(
            det_slider_container,
            text="0.60",
            font=("Roboto", 16, "bold"),
            text_color=CYAN_ACCENT,
            width=60
        )
        self.det_threshold_value_label.pack(side="left")

        # === SIMILARITY THRESHOLD ===
        sim_threshold_frame = self._create_setting_frame(self.content_frame)
        sim_threshold_frame.pack(fill="x", pady=(0, 30))

        # Заголовок
        sim_threshold_label = ctk.CTkLabel(
            sim_threshold_frame,
            text="Порог сходства",
            font=("Roboto", 18, "bold"),
            text_color=LIGHT_TEXT
        )
        sim_threshold_label.pack(anchor="w", pady=(0, 5))

        # Описание
        sim_threshold_desc = ctk.CTkLabel(
            sim_threshold_frame,
            text="Минимальное сходство для успешного распознавания. Выше = строже.",
            font=("Roboto", 12),
            text_color="#AAAAAA",
            wraplength=600,
            justify="left"
        )
        sim_threshold_desc.pack(anchor="w", pady=(0, 10))

        # Контейнер для слайдера и значения
        sim_slider_container = ctk.CTkFrame(sim_threshold_frame, fg_color="transparent")
        sim_slider_container.pack(fill="x", pady=(0, 10))

        # Слайдер
        self.sim_threshold_slider = ctk.CTkSlider(
            sim_slider_container,
            from_=0.3,
            to=0.7,
            number_of_steps=40,
            width=400,
            fg_color="#555555",
            progress_color=CYAN_ACCENT,
            button_color=CYAN_HOVER,
            button_hover_color=CYAN_ACCENT,
            command=self._on_sim_threshold_change
        )
        self.sim_threshold_slider.pack(side="left", padx=(0, 20))

        # Текущее значение
        self.sim_threshold_value_label = ctk.CTkLabel(
            sim_slider_container,
            text="0.50",
            font=("Roboto", 16, "bold"),
            text_color=CYAN_ACCENT,
            width=60
        )
        self.sim_threshold_value_label.pack(side="left")

        # === DISPLAY MODE SETTINGS ===
        self._create_display_mode_section(self.content_frame)

        # === MODEL SELECTION ===
        self._create_model_selection_section(self.content_frame)

        # === SYNC SERVER MANAGEMENT ===
        self._create_sync_server_section(self.content_frame)

        # Статус-бар (в главном фрейме)
        self.status_bar = StatusBar(self)
        self.status_bar.pack(side="bottom", fill="x")

        # ✅ Скрываем надпись модели в настройках (дублируется с настройками)
        self.status_bar.model_label.pack_forget()

    def _create_setting_frame(self, parent):
        """
        Создает фрейм для одной настройки.

        Args:
            parent: Родительский виджет

        Returns:
            CTkFrame для настройки
        """
        frame = ctk.CTkFrame(
            parent,
            fg_color="#1E1E1E",
            corner_radius=10
        )
        return frame

    def _create_model_selection_section(self, parent):
        """Создать секцию выбора модели распознавания для клиентов."""
        section_frame = self._create_setting_frame(parent)
        section_frame.pack(fill="x", pady=(0, 30))

        # Заголовок
        title_label = ctk.CTkLabel(
            section_frame,
            text="Модель распознавания для клиентов",
            font=("Roboto", 18, "bold"),
            text_color=LIGHT_TEXT
        )
        title_label.pack(anchor="w", pady=(15, 5), padx=15)

        # Описание
        desc_label = ctk.CTkLabel(
            section_frame,
            text="Выберите модель InsightFace buffalo family для всех клиентских устройств.\nБудет применена после синхронизации настроек.",
            font=("Roboto", 12),
            text_color="#AAAAAA",
            wraplength=600,
            justify="left"
        )
        desc_label.pack(anchor="w", pady=(0, 15), padx=15)

        # Контейнер для выпадающего списка
        model_container = ctk.CTkFrame(section_frame, fg_color="transparent")
        model_container.pack(fill="x", padx=15, pady=(0, 10))

        # Метка
        model_label = ctk.CTkLabel(
            model_container,
            text="Модель:",
            font=("Roboto", 14),
            text_color=LIGHT_TEXT
        )
        model_label.pack(side="left", padx=(0, 10))

        # Выпадающий список моделей
        # Note: buffalo_m was removed in InsightFace v0.7
        model_options = ["buffalo_sc", "buffalo_s", "buffalo_l"]
        self.model_option_menu = ctk.CTkOptionMenu(
            model_container,
            values=model_options,
            font=("Roboto", 14),
            fg_color=CYAN_ACCENT,
            button_color=CYAN_HOVER,
            button_hover_color=CYAN_ACCENT,
            dropdown_fg_color=BG_SECONDARY,
            dropdown_hover_color=CYAN_HOVER,
            command=self._on_model_change,
            width=200
        )
        self.model_option_menu.pack(side="left")

        # Описания моделей
        descriptions_frame = ctk.CTkFrame(section_frame, fg_color="transparent")
        descriptions_frame.pack(fill="x", padx=15, pady=(5, 15))

        model_descriptions = [
            ("buffalo_sc", "Супер компактная - самая быстрая, базовая точность (~14MB)"),
            ("buffalo_s", "Малая модель - быстрая работа, хорошая точность (~122MB)"),
            ("buffalo_l", "Большая модель - максимальная точность (по умолчанию, ~275MB)")
        ]

        for model, desc in model_descriptions:
            desc_label = ctk.CTkLabel(
                descriptions_frame,
                text=f"• {model}: {desc}",
                font=("Roboto", 11),
                text_color="#888888",
                anchor="w"
            )
            desc_label.pack(anchor="w", pady=2)

        # КРИТИЧЕСКОЕ ПРЕДУПРЕЖДЕНИЕ: Несовместимость моделей
        warning_frame = ctk.CTkFrame(section_frame, fg_color="#3A1F1F", corner_radius=8)
        warning_frame.pack(fill="x", padx=15, pady=(15, 15))

        warning_icon = ctk.CTkLabel(
            warning_frame,
            text="⚠️",
            font=("Roboto", 24),
            text_color="#FF9800"
        )
        warning_icon.pack(side="left", padx=(10, 5), pady=10)

        warning_text_frame = ctk.CTkFrame(warning_frame, fg_color="transparent")
        warning_text_frame.pack(side="left", fill="x", expand=True, padx=(5, 15), pady=10)

        warning_title = ctk.CTkLabel(
            warning_text_frame,
            text="ВАЖНО: Смена модели требует перерегистрации всех пользователей!",
            font=("Roboto", 13, "bold"),
            text_color="#FF9800",
            anchor="w",
            wraplength=500,
            justify="left"
        )
        warning_title.pack(anchor="w")

        warning_explanation = ctk.CTkLabel(
            warning_text_frame,
            text="Embeddings от разных моделей несовместимы между собой.\n"
                 "При смене модели база данных станет непригодной для распознавания.\n"
                 "Потребуется заново зарегистрировать всех учеников.",
            font=("Roboto", 11),
            text_color="#CCCCCC",
            anchor="w",
            wraplength=500,
            justify="left"
        )
        warning_explanation.pack(anchor="w", pady=(5, 0))

        # ✅ НОВОЕ: Информация о защите от несовместимости
        info_frame = ctk.CTkFrame(section_frame, fg_color="#1F3A3A", corner_radius=8)
        info_frame.pack(fill="x", padx=15, pady=(10, 0))

        info_icon = ctk.CTkLabel(
            info_frame,
            text="ℹ️",
            font=("Roboto", 20),
            text_color="#4CAF50"
        )
        info_icon.pack(side="left", padx=(10, 5), pady=8)

        info_text_frame = ctk.CTkFrame(info_frame, fg_color="transparent")
        info_text_frame.pack(side="left", fill="x", expand=True, padx=(5, 15), pady=8)

        info_title = ctk.CTkLabel(
            info_text_frame,
            text="Умная защита: Автоматическая проверка совместимости",
            font=("Roboto", 12, "bold"),
            text_color="#4CAF50",
            anchor="w",
            wraplength=500,
            justify="left"
        )
        info_title.pack(anchor="w")

        info_explanation = ctk.CTkLabel(
            info_text_frame,
            text="Система автоматически проверяет совместимость модели и базы данных.\n"
                 "Если вы измените модель в настройках, но база создана для другой модели,\n"
                 "система продолжит использовать модель базы данных до её пересоздания.\n"
                 "Это защищает от ошибок распознавания и некорректных результатов.",
            font=("Roboto", 10),
            text_color="#AAAAAA",
            anchor="w",
            wraplength=500,
            justify="left"
        )
        info_explanation.pack(anchor="w", pady=(3, 0))

    def _create_display_mode_section(self, parent):
        """Создать секцию настроек отображения распознавания."""
        section_frame = self._create_setting_frame(parent)
        section_frame.pack(fill="x", pady=(0, 30))

        # Заголовок
        title_label = ctk.CTkLabel(
            section_frame,
            text="Режим отображения при распознавании",
            font=("Roboto", 18, "bold"),
            text_color=LIGHT_TEXT
        )
        title_label.pack(anchor="w", pady=(15, 5), padx=15)

        # Описание
        desc_label = ctk.CTkLabel(
            section_frame,
            text="Выберите какую информацию показывать на экране распознавания",
            font=("Roboto", 12),
            text_color="#AAAAAA",
            wraplength=600,
            justify="left"
        )
        desc_label.pack(anchor="w", pady=(0, 15), padx=15)

        # Radio buttons для режима отображения
        self.display_mode_var = ctk.StringVar(value="full")

        modes = [
            ("full", "Полная информация", "Имя, класс, коэффициент сходства"),
            ("mesh_id", "MESH ID", "Только идентификатор ученика и сходство"),
            ("minimal", "Минимальный", "Только факт распознавания")
        ]

        for mode_value, mode_title, mode_desc in modes:
            mode_frame = ctk.CTkFrame(section_frame, fg_color="transparent")
            mode_frame.pack(fill="x", padx=15, pady=5)

            radio = ctk.CTkRadioButton(
                mode_frame,
                text=mode_title,
                variable=self.display_mode_var,
                value=mode_value,
                font=("Roboto", 14, "bold"),
                text_color=LIGHT_TEXT,
                fg_color=CYAN_ACCENT,
                hover_color=CYAN_HOVER,
                command=self._on_display_mode_change
            )
            radio.pack(anchor="w")

            desc = ctk.CTkLabel(
                mode_frame,
                text=mode_desc,
                font=("Roboto", 11),
                text_color="#888888"
            )
            desc.pack(anchor="w", padx=(30, 0))

        # Разделитель
        separator = ctk.CTkFrame(section_frame, fg_color="#333333", height=1)
        separator.pack(fill="x", padx=15, pady=15)

        # Switch для отображения сходства
        similarity_container = ctk.CTkFrame(section_frame, fg_color="transparent")
        similarity_container.pack(fill="x", padx=15, pady=(0, 10))

        self.show_similarity_switch = ctk.CTkSwitch(
            similarity_container,
            text="Показывать коэффициент сходства",
            font=("Roboto", 14),
            text_color=LIGHT_TEXT,
            fg_color=CYAN_ACCENT,
            progress_color=CYAN_HOVER,
            button_color=LIGHT_TEXT,
            button_hover_color="#DDDDDD",
            command=self._on_show_similarity_toggle
        )
        self.show_similarity_switch.pack(anchor="w")

        # Пояснение
        similarity_hint = ctk.CTkLabel(
            similarity_container,
            text="Применяется для режимов 'Полная информация' и 'MESH ID'",
            font=("Roboto", 10),
            text_color="#666666"
        )
        similarity_hint.pack(anchor="w", padx=(30, 0), pady=(2, 0))

    def _create_sync_server_section(self, parent):
        """Создать секцию управления Sync Server."""
        section_frame = self._create_setting_frame(parent)
        section_frame.pack(fill="x", pady=(0, 30))

        # Заголовок
        title_label = ctk.CTkLabel(
            section_frame,
            text="🌐 Управление Sync Server",
            font=("Roboto", 18, "bold"),
            text_color=LIGHT_TEXT
        )
        title_label.pack(anchor="w", pady=(15, 5), padx=15)

        # Описание
        desc_label = ctk.CTkLabel(
            section_frame,
            text="Локальный сервер для синхронизации базы данных между Admin и Client приложениями.\n"
                 "Запустите сервер для обмена данными через REST API.",
            font=("Roboto", 12),
            text_color="#AAAAAA",
            wraplength=600,
            justify="left"
        )
        desc_label.pack(anchor="w", pady=(0, 15), padx=15)

        # Статус сервера
        status_container = ctk.CTkFrame(section_frame, fg_color="transparent")
        status_container.pack(fill="x", padx=15, pady=(0, 10))

        status_label_text = ctk.CTkLabel(
            status_container,
            text="Статус:",
            font=("Roboto", 14, "bold"),
            text_color=LIGHT_TEXT
        )
        status_label_text.pack(side="left", padx=(0, 10))

        self.server_status_label = ctk.CTkLabel(
            status_container,
            text="● Не запущен",
            font=("Roboto", 14),
            text_color="#FF9800"
        )
        self.server_status_label.pack(side="left")

        # Информация о сервере
        info_container = ctk.CTkFrame(section_frame, fg_color=BG_TERTIARY, corner_radius=8)
        info_container.pack(fill="x", padx=15, pady=(0, 15))

        info_labels = [
            ("Адрес:", "http://localhost:5001"),
            ("Порт:", "5001"),
            ("API:", "/api/sync/*")
        ]

        for label_text, value_text in info_labels:
            row = ctk.CTkFrame(info_container, fg_color="transparent")
            row.pack(fill="x", padx=15, pady=5)

            label = ctk.CTkLabel(
                row,
                text=label_text,
                font=("Roboto", 12, "bold"),
                text_color=TEXT_SECONDARY
            )
            label.pack(side="left")

            value = ctk.CTkLabel(
                row,
                text=value_text,
                font=("Roboto", 12),
                text_color=CYAN_ACCENT
            )
            value.pack(side="left", padx=(10, 0))

        # Кнопки управления
        buttons_container = ctk.CTkFrame(section_frame, fg_color="transparent")
        buttons_container.pack(fill="x", padx=15, pady=(0, 15))

        self.start_server_btn = ctk.CTkButton(
            buttons_container,
            text="▶ Запустить сервер",
            font=("Roboto", 14, "bold"),
            fg_color=GREEN_SUCCESS,
            hover_color="#2E7D32",
            text_color=LIGHT_TEXT,
            command=self._start_sync_server,
            width=200,
            height=40
        )
        self.start_server_btn.pack(side="left", padx=(0, 10))

        self.stop_server_btn = ctk.CTkButton(
            buttons_container,
            text="⏹ Остановить сервер",
            font=("Roboto", 14),
            fg_color=ERROR,
            hover_color="#B71C1C",
            text_color=LIGHT_TEXT,
            command=self._stop_sync_server,
            width=200,
            height=40,
            state="disabled"
        )
        self.stop_server_btn.pack(side="left")

    def _load_settings(self):
        """Загружает текущие настройки и обновляет UI."""
        # Liveness
        liveness_enabled = settings.get("liveness_enabled", False)
        self.liveness_switch.select() if liveness_enabled else self.liveness_switch.deselect()

        # Detection threshold
        det_threshold = settings.get("detection_threshold", 0.6)
        self.det_threshold_slider.set(det_threshold)
        self.det_threshold_value_label.configure(text=f"{det_threshold:.2f}")

        # Similarity threshold
        sim_threshold = settings.get("similarity_threshold", 0.5)
        self.sim_threshold_slider.set(sim_threshold)
        self.sim_threshold_value_label.configure(text=f"{sim_threshold:.2f}")

        # Display mode settings
        display_mode = settings.get("recognition_display_mode", "full")
        self.display_mode_var.set(display_mode)

        show_similarity = settings.get("show_similarity_score", True)
        if show_similarity:
            self.show_similarity_switch.select()
        else:
            self.show_similarity_switch.deselect()

        # Управляем состоянием переключателя сходства при загрузке
        if display_mode == "minimal":
            self.show_similarity_switch.configure(state="disabled")
        else:
            self.show_similarity_switch.configure(state="normal")

        # Model selection
        model_name = settings.get("model_name", "buffalo_l")
        logger.info(f"=== SETTINGS LOAD DEBUG ===")
        logger.info(f"Loading model from settings: {model_name}")
        logger.info(f"Current dropdown value BEFORE set: {self.model_option_menu.get()}")

        # ✅ ИСПРАВЛЕНИЕ: Не вызываем callback при инициализации
        self._ignore_model_change_callback = True
        self.model_option_menu.set(model_name)
        self._ignore_model_change_callback = False

        logger.info(f"Current dropdown value AFTER set: {self.model_option_menu.get()}")
        logger.info(f"Settings file content: {settings.get_all()}")
        logger.info(f"==========================")

        logger.info("Display mode settings loaded into UI")
        logger.info("Settings loaded into UI")

    def _on_liveness_toggle(self):
        """Обработчик переключения liveness detection."""
        is_enabled = self.liveness_switch.get()
        settings.set("liveness_enabled", is_enabled)
        settings.save()

        status = "включена" if is_enabled else "выключена"
        self.status_bar.update_status(f"Проверка живости {status}")
        logger.info(f"Liveness detection toggled: {is_enabled}")

    def _on_det_threshold_change(self, value):
        """
        Обработчик изменения порога детекции.

        Args:
            value: Новое значение слайдера (float)
        """
        settings.set("detection_threshold", value)
        settings.save()

        self.det_threshold_value_label.configure(text=f"{value:.2f}")
        logger.debug(f"Detection threshold changed: {value:.2f}")

    def _on_sim_threshold_change(self, value):
        """
        Обработчик изменения порога сходства.

        Args:
            value: Новое значение слайдера (float)
        """
        settings.set("similarity_threshold", value)
        settings.save()

        self.sim_threshold_value_label.configure(text=f"{value:.2f}")
        logger.debug(f"Similarity threshold changed: {value:.2f}")

    def _on_display_mode_change(self):
        """Обработчик изменения режима отображения."""
        mode = self.display_mode_var.get()
        settings.set("recognition_display_mode", mode)
        settings.save()

        # Управляем состоянием переключателя сходства
        if mode == "minimal":
            # Для минимального режима - отключаем и снимаем галочку
            self.show_similarity_switch.configure(state="disabled")
            self.show_similarity_switch.deselect()
            settings.set("show_similarity_score", False)
            settings.save()
        else:
            # Для остальных режимов - включаем переключатель
            self.show_similarity_switch.configure(state="normal")

        mode_names = {
            "full": "Полная информация",
            "mesh_id": "MESH ID",
            "minimal": "Минимальный"
        }

        self.status_bar.update_status(f"Режим отображения: {mode_names.get(mode, mode)}")
        logger.info(f"Display mode changed: {mode}")

    def _on_show_similarity_toggle(self):
        """Обработчик переключения отображения сходства."""
        show = self.show_similarity_switch.get()
        settings.set("show_similarity_score", show)
        settings.save()

        status = "включено" if show else "выключено"
        self.status_bar.update_status(f"Отображение сходства {status}")
        logger.info(f"Show similarity toggled: {show}")

    def _show_model_change_protection_dialog(self, old_model: str, new_model: str, identities_count: int):
        """
        Показывает диалог защиты при попытке смены модели с непустой БД.

        Args:
            old_model: Текущая модель
            new_model: Новая модель
            identities_count: Количество идентичностей в БД
        """
        dialog = ctk.CTkToplevel(self)
        dialog.title("Защита от смены модели")
        dialog.geometry("550x380")
        dialog.transient(self)
        dialog.grab_set()
        dialog.resizable(False, False)

        # Центрируем окно
        dialog.update_idletasks()
        x = (dialog.winfo_screenwidth() // 2) - (550 // 2)
        y = (dialog.winfo_screenheight() // 2) - (380 // 2)
        dialog.geometry(f"+{x}+{y}")

        # Иконка предупреждения
        icon_label = ctk.CTkLabel(
            dialog,
            text="🔒",
            font=("Roboto", 48)
        )
        icon_label.pack(pady=(20, 10))

        # Заголовок
        title_label = ctk.CTkLabel(
            dialog,
            text="Невозможно изменить модель",
            font=("Roboto", 16, "bold"),
            text_color=RED_DANGER
        )
        title_label.pack(pady=(0, 10))

        # Описание проблемы
        desc_label = ctk.CTkLabel(
            dialog,
            text=f"База данных содержит {identities_count} пользователей,\nсозданных с моделью '{old_model}'.",
            font=("Roboto", 13),
            text_color=LIGHT_TEXT,
            justify="center"
        )
        desc_label.pack(pady=(0, 15))

        # Информация
        info_label = ctk.CTkLabel(
            dialog,
            text="Эмбеддинги от разных моделей\nнесовместимы и не будут распознаны.",
            font=("Roboto", 12),
            text_color=SECONDARY_TEXT,
            justify="center"
        )
        info_label.pack(pady=(0, 20))

        # Разделитель
        separator = ctk.CTkFrame(dialog, fg_color="#333333", height=1)
        separator.pack(fill="x", padx=20, pady=10)

        # Решение
        solution_label = ctk.CTkLabel(
            dialog,
            text="Решение:",
            font=("Roboto", 12, "bold"),
            text_color=LIGHT_TEXT
        )
        solution_label.pack(anchor="w", padx=25, pady=(10, 8))

        solution_steps = ctk.CTkLabel(
            dialog,
            text="1. Перейдите в 'Управление БД'\n"
                 "2. Нажмите кнопку 'Удалить всех'\n"
                 "3. Вернитесь сюда и измените модель",
            font=("Roboto", 11),
            text_color=SECONDARY_TEXT,
            justify="left"
        )
        solution_steps.pack(anchor="w", padx=40, pady=(0, 20))

        # Кнопки
        button_frame = ctk.CTkFrame(dialog, fg_color="transparent")
        button_frame.pack(fill="x", padx=20, pady=(0, 20))

        # Кнопка "Перейти в Управление БД"
        db_button = ctk.CTkButton(
            button_frame,
            text="📊 Управление БД",
            font=("Roboto", 12, "bold"),
            fg_color=CYAN_ACCENT,
            hover_color=CYAN_HOVER,
            command=lambda: self._go_to_database_screen(dialog),
            height=40
        )
        db_button.pack(fill="x", pady=(0, 10))

        # Кнопка "Отмена"
        cancel_button = ctk.CTkButton(
            button_frame,
            text="Отмена",
            font=("Roboto", 12),
            fg_color=BG_TERTIARY,
            hover_color="#444444",
            command=dialog.destroy,
            height=40
        )
        cancel_button.pack(fill="x")

    def _go_to_database_screen(self, dialog):
        """
        Переходит на экран управления БД и закрывает диалог.

        Args:
            dialog: Диалоговое окно для закрытия
        """
        dialog.destroy()
        logger.info("Navigating to Database Screen for cleanup")
        self.main_window.show_screen("database")

    def _on_model_change(self, model_name: str):
        """
        Обработчик изменения модели распознавания.
        Проверяет, может ли быть изменена модель (БД должна быть пуста).

        Args:
            model_name: Название выбранной модели
        """
        # ✅ Игнорируем callback если он вызван программно (при восстановлении старого значения)
        if self._ignore_model_change_callback:
            logger.debug("Model change callback ignored (flag set)")
            return

        old_model = settings.get('model_name', 'buffalo_l')

        logger.info(f"=== MODEL CHANGE CALLBACK TRIGGERED ===")
        logger.info(f"New model selected: {model_name}")
        logger.info(f"Old model in settings: {old_model}")

        # ✅ ЗАЩИТА: Проверяем, не пуста ли БД
        db = IdentityDatabase(max_embeddings_per_identity=5)
        db_path = Path("data/identities.npz")

        try:
            # Загружаем БД для проверки
            passphrase = get_passphrase()
            encrypted_path = db_path.with_suffix(db_path.suffix + '.enc')

            if encrypted_path.exists() or db_path.exists():
                db.load(str(db_path), passphrase=passphrase)
                logger.info(f"Database loaded for model check")
            else:
                logger.info(f"Database file does not exist - starting with empty DB")
        except Exception as e:
            logger.warning(f"Could not load database for model check: {e}")

        identities_count = len(db.list_identities())
        logger.info(f"🔍 Model change protection check: {identities_count} identities in DB")

        # Если БД не пуста И модель изменилась - показываем диалог защиты
        if identities_count > 0 and model_name != old_model:
            logger.warning(
                f"Model change blocked: DB not empty ({identities_count} identities). "
                f"Old={old_model}, New={model_name}"
            )
            # Отменяем смену модели в UI (возвращаем старое значение без вызова callback)
            self._ignore_model_change_callback = True
            self.model_option_menu.set(old_model)
            self._ignore_model_change_callback = False
            # Показываем диалог защиты
            self._show_model_change_protection_dialog(old_model, model_name, identities_count)
            return

        # БД пуста или модель не изменилась - разрешаем смену
        settings.set("model_name", model_name)
        settings.save()

        logger.info(f"Settings saved. New value: {settings.get('model_name')}")
        logger.info(f"Full settings after save: {settings.get_all()}")
        logger.info(f"======================================")

        self.status_bar.update_status(f"Модель изменена: {model_name}")
        logger.info(f"Recognition model changed: {model_name}")

    def _on_sync_config_click(self):
        """Обработчик нажатия кнопки синхронизации конфигурации."""
        # Блокируем кнопку во время синхронизации
        self.sync_button.configure(state="disabled", text="Синхронизация...")
        self.status_bar.update_status("Синхронизация настроек с сервером...")

        # Запускаем синхронизацию в отдельном потоке
        thread = threading.Thread(target=self._perform_sync_config, daemon=True)
        thread.start()

    def _perform_sync_config(self):
        """Выполняет синхронизацию конфигурации в отдельном потоке."""
        try:
            # Собираем текущую конфигурацию с ЯВНЫМ приведением типов
            config = {
                "model_name": str(settings.get("model_name", "buffalo_l")),
                "detection_threshold": float(settings.get("detection_threshold", 0.6)),
                "recognition_threshold": float(settings.get("similarity_threshold", 0.5)),
                "liveness_enabled": bool(settings.get("liveness_enabled", False)),  # ЯВНОЕ приведение к bool
                "ear_threshold": float(settings.get("ear_threshold", 0.21))
            }

            logger.info(f"Syncing config to server: {config}")

            # Создаем клиента и отправляем конфигурацию
            client = SyncClient()
            success, response_data, error_msg = client.upload_config(config)

            # Обновляем UI в главном потоке
            self.after(0, lambda: self._on_sync_config_complete(success, response_data, error_msg))

        except Exception as e:
            logger.error(f"Unexpected error during config sync: {e}", exc_info=True)
            self.after(0, lambda: self._on_sync_config_complete(False, None, str(e)))

    def _on_sync_config_complete(self, success: bool, response_data, error_msg):
        """
        Обработчик завершения синхронизации конфигурации.

        Args:
            success: Успешность операции
            response_data: Данные ответа
            error_msg: Сообщение об ошибке
        """
        # Разблокируем кнопку
        self.sync_button.configure(state="normal", text="📤 Синхронизировать")

        if success:
            # Получаем временную метку из ответа
            timestamp = response_data.get('timestamp', 'неизвестно')
            message = f"Конфигурация успешно синхронизирована ({timestamp})"
            self.status_bar.update_status(message)
            logger.info("Config sync completed successfully")

            # Показываем диалог успеха
            self._show_sync_success_dialog(timestamp)
        else:
            # Показываем ошибку
            error_message = error_msg or "Неизвестная ошибка"
            self.status_bar.update_status(f"Ошибка синхронизации: {error_message}")
            logger.error(f"Config sync failed: {error_message}")

            # Показываем диалог ошибки
            self._show_sync_error_dialog(error_message)

    def _show_sync_success_dialog(self, timestamp: str):
        """Показывает диалог успешной синхронизации."""
        dialog = ctk.CTkToplevel(self)
        dialog.title("Синхронизация выполнена")
        dialog.geometry("450x180")
        dialog.transient(self)
        dialog.grab_set()

        # Центрируем окно
        dialog.update_idletasks()
        x = (dialog.winfo_screenwidth() // 2) - (450 // 2)
        y = (dialog.winfo_screenheight() // 2) - (180 // 2)
        dialog.geometry(f"+{x}+{y}")

        # Иконка успеха
        icon_label = ctk.CTkLabel(
            dialog,
            text="✅",
            font=("Roboto", 48)
        )
        icon_label.pack(pady=(20, 10))

        # Сообщение
        message_label = ctk.CTkLabel(
            dialog,
            text="Конфигурация успешно применена на всех клиентах",
            font=("Roboto", 14, "bold"),
            text_color=LIGHT_TEXT
        )
        message_label.pack(pady=5)

        timestamp_label = ctk.CTkLabel(
            dialog,
            text=f"Время обновления: {timestamp}",
            font=("Roboto", 11),
            text_color=SECONDARY_TEXT
        )
        timestamp_label.pack(pady=(0, 15))

        # Кнопка OK
        ok_button = ctk.CTkButton(
            dialog,
            text="OK",
            font=("Roboto", 12),
            fg_color=CYAN_ACCENT,
            hover_color=CYAN_HOVER,
            command=dialog.destroy,
            width=100,
            height=35
        )
        ok_button.pack(pady=10)

    def _show_sync_error_dialog(self, error_message: str):
        """Показывает диалог ошибки синхронизации."""
        dialog = ctk.CTkToplevel(self)
        dialog.title("Ошибка синхронизации")
        dialog.geometry("450x200")
        dialog.transient(self)
        dialog.grab_set()

        # Центрируем окно
        dialog.update_idletasks()
        x = (dialog.winfo_screenwidth() // 2) - (450 // 2)
        y = (dialog.winfo_screenheight() // 2) - (200 // 2)
        dialog.geometry(f"+{x}+{y}")

        # Иконка ошибки
        icon_label = ctk.CTkLabel(
            dialog,
            text="❌",
            font=("Roboto", 48)
        )
        icon_label.pack(pady=(20, 10))

        # Сообщение
        message_label = ctk.CTkLabel(
            dialog,
            text="Не удалось синхронизировать настройки",
            font=("Roboto", 14, "bold"),
            text_color=LIGHT_TEXT
        )
        message_label.pack(pady=5)

        error_label = ctk.CTkLabel(
            dialog,
            text=error_message,
            font=("Roboto", 11),
            text_color=RED_DANGER,
            wraplength=400
        )
        error_label.pack(pady=(0, 15), padx=20)

        # Кнопка OK
        ok_button = ctk.CTkButton(
            dialog,
            text="OK",
            font=("Roboto", 12),
            fg_color=CYAN_ACCENT,
            hover_color=CYAN_HOVER,
            command=dialog.destroy,
            width=100,
            height=35
        )
        ok_button.pack(pady=10)

    def _on_reset_click(self):
        """Обработчик нажатия кнопки сброса настроек."""
        settings.reset_to_defaults()
        self._load_settings()
        self.status_bar.update_status("Настройки сброшены к дефолтным значениям")
        logger.info("Settings reset to defaults")

    def _on_back_click(self):
        """Обработчик нажатия кнопки возврата в меню."""
        self.main_window.show_screen("main_menu")

    def _setup_mousewheel_scrolling(self):
        """
        Настраивает плавную прокрутку колесиком мыши и тачпадом.

        Использует единую глобальную привязку для избежания множественных срабатываний.
        Оптимизировано для macOS тачпада с правильным масштабированием.
        """
        if not hasattr(self.content_frame, '_parent_canvas'):
            logger.warning("content_frame не имеет _parent_canvas")
            return

        canvas = self.content_frame._parent_canvas

        def _on_mousewheel(event):
            """Обработчик прокрутки с правильным масштабированием для всех платформ."""
            # Определяем величину прокрутки
            if hasattr(event, 'delta') and event.delta != 0:
                # Windows и macOS используют delta
                # Определяем платформу для правильного масштабирования
                import platform
                if platform.system() == 'Darwin':  # macOS
                    # Тачпад macOS: delta обычно 1-10, нужно масштабировать
                    # Умножаем на 3 для комфортной скорости
                    scroll_amount = -int(event.delta * 3)
                else:  # Windows
                    # Колесико Windows: delta = ±120 на щелчок
                    scroll_amount = -int(event.delta / 40)  # Делим на 40 вместо 120 для более быстрой прокрутки
            elif hasattr(event, 'num'):
                # Linux: Button-4 (вверх) и Button-5 (вниз)
                scroll_amount = -3 if event.num == 4 else 3
            else:
                return

            # Выполняем прокрутку
            canvas.yview_scroll(scroll_amount, "units")

        # ВАЖНО: Привязываем ТОЛЬКО к content_frame, НЕ рекурсивно ко всем детям
        self.content_frame.bind("<MouseWheel>", _on_mousewheel, add="+")
        self.content_frame.bind("<Button-4>", _on_mousewheel, add="+")
        self.content_frame.bind("<Button-5>", _on_mousewheel, add="+")

        # Для canvas тоже
        canvas.bind("<MouseWheel>", _on_mousewheel, add="+")
        canvas.bind("<Button-4>", _on_mousewheel, add="+")
        canvas.bind("<Button-5>", _on_mousewheel, add="+")

        logger.debug("Mousewheel scrolling configured for settings screen")

    def _start_sync_server(self):
        """Запустить Sync Server в отдельном процессе."""
        if self.server_running:
            logger.warning("Server already running")
            return

        try:
            # Путь к sync_server.py
            server_script = Path(__file__).parent.parent.parent / "sync_server.py"

            if not server_script.exists():
                logger.error(f"sync_server.py not found at {server_script}")
                self.status_bar.update_status("Ошибка: sync_server.py не найден")
                return

            # Запускаем сервер в отдельном процессе
            self.sync_server_process = subprocess.Popen(
                [sys.executable, str(server_script)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )

            self.server_running = True

            # Обновляем UI
            self.server_status_label.configure(
                text="● Запущен",
                text_color=GREEN_SUCCESS
            )
            self.start_server_btn.configure(state="disabled")
            self.stop_server_btn.configure(state="normal")
            self.status_bar.update_status("Sync Server запущен на порту 5001")

            logger.info(f"Sync Server started (PID: {self.sync_server_process.pid})")

        except Exception as e:
            logger.error(f"Failed to start Sync Server: {e}")
            self.status_bar.update_status(f"Ошибка запуска: {e}")
            self.server_running = False

    def _stop_sync_server(self):
        """Остановить Sync Server."""
        if not self.server_running or not self.sync_server_process:
            logger.warning("Server not running")
            return

        try:
            # Останавливаем процесс
            self.sync_server_process.terminate()
            self.sync_server_process.wait(timeout=5)

            self.server_running = False
            self.sync_server_process = None

            # Обновляем UI
            self.server_status_label.configure(
                text="● Не запущен",
                text_color="#FF9800"
            )
            self.start_server_btn.configure(state="normal")
            self.stop_server_btn.configure(state="disabled")
            self.status_bar.update_status("Sync Server остановлен")

            logger.info("Sync Server stopped")

        except subprocess.TimeoutExpired:
            # Если не остановился за 5 секунд - убиваем
            self.sync_server_process.kill()
            logger.warning("Sync Server killed (timeout)")
        except Exception as e:
            logger.error(f"Failed to stop Sync Server: {e}")
            self.status_bar.update_status(f"Ошибка остановки: {e}")

    def cleanup(self):
        """Очистка ресурсов при закрытии экрана."""
        # Останавливаем сервер если он запущен
        if self.server_running and self.sync_server_process:
            logger.info("Cleaning up: stopping Sync Server")
            try:
                self.sync_server_process.terminate()
                self.sync_server_process.wait(timeout=3)
            except:
                self.sync_server_process.kill()
            finally:
                self.server_running = False
                self.sync_server_process = None

    def hide(self):
        """Скрывает экран настроек при переключении на другой экран."""
        # НЕ останавливаем сервер при скрытии экрана - он должен работать в фоне
        super().hide()

    def show(self):
        """Переопределяем метод show для обновления настроек при показе."""
        super().show()
        self._load_settings()
        self.status_bar.update_status("Настройки приложения")
