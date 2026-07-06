"""
Экран управления базой данных идентичностей.
Предоставляет интерфейс для просмотра, управления и удаления зарегистрированных лиц.
"""

import logging
import os
import threading
from pathlib import Path
from typing import Optional, Dict

import customtkinter as ctk

from gui.screens.base_screen import BaseScreen
from gui.components.status_bar import StatusBar
from config.colors import *
from config.spacing import *
from config.typography import *
from database import IdentityDatabase
from config.encryption_config import get_passphrase
from core.sync_client import SyncClient

logger = logging.getLogger(__name__)


class DatabaseScreen(BaseScreen):
    """
    Экран управления базой данных.

    Функциональность:
    - Просмотр списка всех зарегистрированных идентичностей
    - Отображение детальной информации о выбранной идентичности
    - Удаление идентичностей с подтверждением
    - Отображение статистики базы данных

    Безопасность:
    - НЕ отображает исходные фотографии (только метаданные)
    - Работает с зашифрованной базой данных через AES-256-GCM
    - Показывает только математические представления (эмбеддинги)
    """

    # Константы UI
    LEFT_PANEL_WIDTH_RATIO = 0.35  # Левая панель занимает 35% ширины
    IDENTITY_ITEM_HEIGHT = 80  # Высота элемента списка идентичностей

    def __init__(self, parent, main_window):
        """
        Инициализация экрана управления базой данных.

        Args:
            parent: Родительский виджет
            main_window: Ссылка на главное окно приложения
        """
        super().__init__(parent, main_window)

        # База данных
        self.db = IdentityDatabase(max_embeddings_per_identity=5)
        self.db_path = "data/identities.npz"

        # Состояние UI
        self.selected_identity: Optional[str] = None
        self.identity_buttons: Dict[str, ctk.CTkButton] = {}

        # Создание GUI
        self._create_widgets()

        # Настраиваем плавную прокрутку для scrollable фреймов
        self._setup_mousewheel_scrolling()

        logger.info("DatabaseScreen initialized")

    def _create_widgets(self):
        """Создает виджеты экрана."""
        # Верхняя панель с кнопкой "Назад"
        self._create_header()

        # Основной контейнер с двумя панелями
        main_container = ctk.CTkFrame(self, fg_color=DARK_BG)
        main_container.pack(fill="both", expand=True, padx=20, pady=(0, 10))

        # Настраиваем grid для адаптивности
        main_container.grid_columnconfigure(0, weight=1, minsize=250)
        main_container.grid_columnconfigure(1, weight=2, minsize=400)
        main_container.grid_rowconfigure(0, weight=1)

        # Левая панель - список идентичностей
        self._create_identity_list_panel(main_container)

        # Правая панель - детальная информация
        self._create_detail_panel(main_container)

        # StatusBar снизу
        self.status_bar = StatusBar(self)
        self.status_bar.pack(side="bottom", fill="x")

    def _create_header(self):
        """Создает верхнюю панель с заголовком и кнопкой возврата."""
        header_frame = ctk.CTkFrame(self, fg_color="transparent")
        header_frame.pack(fill="x", padx=20, pady=(20, 10))

        # Кнопка "Назад в меню"
        back_button = ctk.CTkButton(
            header_frame,
            text="Назад в меню",
            font=("Roboto", 14),
            fg_color=CYAN_ACCENT,
            hover_color=CYAN_HOVER,
            command=self._on_back_clicked,
            width=150,
            height=40
        )
        back_button.pack(side="left")

        # Заголовок
        title_label = ctk.CTkLabel(
            header_frame,
            text="Управление базой данных",
            font=("Roboto", 24, "bold"),
            text_color=LIGHT_TEXT
        )
        title_label.pack(side="left", padx=20)

        # Кнопка удаления всех (справа, перед синхронизацией)
        self.delete_all_button = ctk.CTkButton(
            header_frame,
            text="Удалить всех",
            font=("Roboto", 14, "bold"),
            fg_color=RED_DANGER,
            hover_color="#A82835",
            command=self._on_delete_all_clicked,
            width=160,
            height=40
        )
        self.delete_all_button.pack(side="right", padx=(0, 10))

        # Кнопка синхронизации (справа)
        self.sync_db_button = ctk.CTkButton(
            header_frame,
            text="Синхронизировать БД",
            font=("Roboto", 14, "bold"),
            fg_color=CYAN_ACCENT,
            hover_color=CYAN_HOVER,
            command=self._on_sync_database_click,
            width=200,
            height=40
        )
        self.sync_db_button.pack(side="right")

    def _create_identity_list_panel(self, parent):
        """
        Создает левую панель со списком идентичностей.

        Args:
            parent: Родительский виджет
        """
        # Контейнер для левой панели
        left_panel = ctk.CTkFrame(parent, fg_color=BG_SECONDARY, corner_radius=10)
        left_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        # Заголовок панели
        list_header = ctk.CTkLabel(
            left_panel,
            text="Зарегистрированные лица",
            font=("Roboto", 16, "bold"),
            text_color=LIGHT_TEXT
        )
        list_header.pack(pady=(15, 10), padx=15)

        # Поле поиска по MESH ID
        search_frame = ctk.CTkFrame(left_panel, fg_color="transparent")
        search_frame.pack(fill="x", padx=15, pady=(0, 10))

        search_label = ctk.CTkLabel(
            search_frame,
            text="Поиск:",
            font=("Roboto", 12),
            text_color=SECONDARY_TEXT
        )
        search_label.pack(side="left", padx=(0, 8))

        self.search_entry = ctk.CTkEntry(
            search_frame,
            placeholder_text="Введите MESH ID...",
            font=("Roboto", 12),
            height=32
        )
        self.search_entry.pack(side="left", fill="x", expand=True, padx=(0, 8))

        # Привязываем событие изменения текста к фильтрации
        self.search_entry.bind("<KeyRelease>", lambda e: self._filter_identity_list())

        clear_button = ctk.CTkButton(
            search_frame,
            text="X",
            width=32,
            height=32,
            font=("Roboto", 14),
            fg_color=BG_TERTIARY,
            hover_color=CYAN_HOVER,
            command=self._clear_search
        )
        clear_button.pack(side="left")

        # Прокручиваемый список идентичностей
        self.identity_list = ctk.CTkScrollableFrame(
            left_panel,
            fg_color=BG_SECONDARY,
            corner_radius=0
        )
        self.identity_list.pack(fill="both", expand=True, padx=5, pady=(0, 5))

    def _create_detail_panel(self, parent):
        """
        Создает правую панель с детальной информацией.

        Args:
            parent: Родительский виджет
        """
        # Контейнер для правой панели
        right_panel = ctk.CTkFrame(parent, fg_color=BG_SECONDARY, corner_radius=10)
        right_panel.grid(row=0, column=1, sticky="nsew")

        # Заголовок панели
        detail_header = ctk.CTkLabel(
            right_panel,
            text="Детальная информация",
            font=("Roboto", 16, "bold"),
            text_color=LIGHT_TEXT
        )
        detail_header.pack(pady=(15, 20), padx=15)

        # Контейнер для содержимого (прокручиваемый)
        self.detail_content = ctk.CTkScrollableFrame(
            right_panel,
            fg_color=BG_SECONDARY,
            corner_radius=0
        )
        self.detail_content.pack(fill="both", expand=True, padx=15, pady=(0, 15))

        # Изначально показываем пустое состояние
        self._show_empty_detail_state()

    def _show_empty_detail_state(self):
        """Отображает пустое состояние в панели деталей."""
        # Очищаем содержимое
        for widget in self.detail_content.winfo_children():
            widget.destroy()

        # Центрированное сообщение
        empty_label = ctk.CTkLabel(
            self.detail_content,
            text="Выберите идентичность\nиз списка слева",
            font=("Roboto", 14),
            text_color=SECONDARY_TEXT,
            justify="center"
        )
        empty_label.pack(expand=True, pady=50)

    def _load_database(self) -> bool:
        """
        Загружает базу данных из файла.

        Returns:
            True если успешно, False при ошибке
        """
        try:
            # Получаем passphrase для шифрования
            passphrase = get_passphrase()
            encryption_enabled = passphrase is not None

            # Проверяем существование базы данных
            db_path = Path(self.db_path)
            encrypted_path = db_path.with_suffix(db_path.suffix + '.enc')

            if encrypted_path.exists():
                # Зашифрованная база существует
                if not passphrase:
                    logger.error("Encrypted database found but no passphrase provided")
                    self.status_bar.update_encryption_status(False)
                    return False

                self.db.load(str(db_path), passphrase=passphrase)
                logger.info(
                    f"Loaded encrypted database: {len(self.db.list_identities())} identities"
                )
            elif db_path.exists():
                # Незашифрованная база существует
                self.db.load(str(db_path), passphrase=passphrase)
                logger.info(f"Loaded database: {len(self.db.list_identities())} identities")
            else:
                # База данных не существует
                logger.info("Database not found, starting with empty DB")

            # Обновляем StatusBar
            self.status_bar.update_encryption_status(encryption_enabled)
            self.status_bar.update_db_count(len(self.db.list_identities()))

            return True

        except Exception as e:
            logger.error(f"Failed to load database: {e}", exc_info=True)
            return False

    def _filter_identity_list(self):
        """Фильтрует список идентичностей по поисковому запросу."""
        search_query = self.search_entry.get().strip().lower()

        # Очищаем список
        for widget in self.identity_list.winfo_children():
            widget.destroy()
        self.identity_buttons.clear()

        # Получаем все идентичности
        identities = self.db.list_identities()

        if not identities:
            self._show_empty_database_message()
            return

        # Фильтруем по MESH ID
        filtered_identities = {}
        for name, embedding_count in identities.items():
            if not search_query or search_query in name.lower():
                filtered_identities[name] = embedding_count

        # Если ничего не найдено
        if not filtered_identities:
            empty_label = ctk.CTkLabel(
                self.identity_list,
                text=f"Не найдено идентичностей\nс MESH ID содержащим '{search_query}'",
                font=("Roboto", 14),
                text_color=SECONDARY_TEXT,
                justify="center"
            )
            empty_label.pack(expand=True, pady=50)
            return

        # Создаем элементы для отфильтрованных результатов
        for name, embedding_count in sorted(filtered_identities.items()):
            self._create_identity_item(name, embedding_count)

    def _clear_search(self):
        """Очищает поле поиска и показывает все идентичности."""
        self.search_entry.delete(0, 'end')
        self._filter_identity_list()

    def _populate_identity_list(self):
        """Заполняет список идентичностей данными из базы."""
        # Очищаем поле поиска
        if hasattr(self, 'search_entry'):
            self.search_entry.delete(0, 'end')

        # Используем фильтрацию (с пустым запросом покажет все)
        if hasattr(self, 'search_entry'):
            self._filter_identity_list()
        else:
            # Fallback для случая когда search_entry еще не создан
            # (вызов до полной инициализации UI)
            for widget in self.identity_list.winfo_children():
                widget.destroy()
            self.identity_buttons.clear()

            identities = self.db.list_identities()
            if not identities:
                self._show_empty_database_message()
                return

            for name, embedding_count in sorted(identities.items()):
                self._create_identity_item(name, embedding_count)

    def _show_empty_database_message(self):
        """Отображает сообщение о пустой базе данных."""
        # Очищаем список
        for widget in self.identity_list.winfo_children():
            widget.destroy()

        # Сообщение о пустой базе
        empty_frame = ctk.CTkFrame(self.identity_list, fg_color="transparent")
        empty_frame.pack(expand=True, fill="both", pady=50)

        empty_label = ctk.CTkLabel(
            empty_frame,
            text="База данных пуста",
            font=("Roboto", 16, "bold"),
            text_color=SECONDARY_TEXT
        )
        empty_label.pack(pady=(0, 10))

        suggestion_label = ctk.CTkLabel(
            empty_frame,
            text="Перейдите в раздел\n'Регистрация'\nдля добавления\nновых лиц",
            font=("Roboto", 12),
            text_color=SECONDARY_TEXT,
            justify="center"
        )
        suggestion_label.pack()

    def _create_identity_item(self, name: str, embedding_count: int):
        """
        Создает элемент списка для идентичности.

        Args:
            name: Имя идентичности
            embedding_count: Количество эмбеддингов
        """
        # Контейнер для элемента (кликабельный)
        item_frame = ctk.CTkFrame(
            self.identity_list,
            fg_color=BG_TERTIARY,
            corner_radius=8,
            height=self.IDENTITY_ITEM_HEIGHT,
            cursor="hand2"
        )
        item_frame.pack(fill="x", padx=5, pady=5)
        item_frame.pack_propagate(False)

        # Внутренний контейнер для содержимого
        content_frame = ctk.CTkFrame(item_frame, fg_color="transparent")
        content_frame.pack(fill="both", expand=True, padx=15, pady=10)

        # Имя
        name_label = ctk.CTkLabel(
            content_frame,
            text=name,
            font=("Roboto", 14, "bold"),
            text_color=LIGHT_TEXT,
            anchor="w"
        )
        name_label.pack(fill="x", pady=(0, 5))

        # Метаданные
        metadata_text = f" Эмбеддингов: {embedding_count}  |   Дата: -"
        metadata_label = ctk.CTkLabel(
            content_frame,
            text=metadata_text,
            font=("Roboto", 11),
            text_color=SECONDARY_TEXT,
            anchor="w"
        )
        metadata_label.pack(fill="x")

        # Привязываем клик ко всему фрейму и всем его дочерним элементам
        def on_click(event):
            self._on_identity_selected(name)

        item_frame.bind("<Button-1>", on_click)
        content_frame.bind("<Button-1>", on_click)
        name_label.bind("<Button-1>", on_click)
        metadata_label.bind("<Button-1>", on_click)

        # Эффект hover
        def on_enter(event):
            if self.selected_identity != name:
                item_frame.configure(fg_color=CYAN_HOVER)

        def on_leave(event):
            if self.selected_identity != name:
                item_frame.configure(fg_color=BG_TERTIARY)

        item_frame.bind("<Enter>", on_enter)
        item_frame.bind("<Leave>", on_leave)

        # Сохраняем ссылку на фрейм
        self.identity_buttons[name] = item_frame

    def _on_identity_selected(self, name: str):
        """
        Обработчик выбора идентичности из списка.

        Args:
            name: Имя выбранной идентичности
        """
        # Обновляем выбранную идентичность
        self.selected_identity = name

        # Обновляем визуальное состояние фреймов
        for identity_name, frame in self.identity_buttons.items():
            if identity_name == name:
                frame.configure(fg_color=CYAN_ACCENT)
            else:
                frame.configure(fg_color=BG_TERTIARY)

        # Отображаем детальную информацию
        self._show_identity_details(name)

        logger.info(f"Selected identity: {name}")

    def _show_identity_details(self, name: str):
        """
        Отображает детальную информацию об идентичности.

        Args:
            name: Имя идентичности
        """
        # Очищаем содержимое панели деталей
        for widget in self.detail_content.winfo_children():
            widget.destroy()

        # Получаем статистику
        stats = self.db.get_identity_stats(name)
        if stats is None:
            self._show_empty_detail_state()
            return

        embedding_count = stats.get("embedding_count", 0)

        # Создаем карточку с информацией
        info_card = ctk.CTkFrame(
            self.detail_content,
            fg_color=BG_TERTIARY,
            corner_radius=10
        )
        info_card.pack(fill="x", padx=10, pady=10)

        # Заголовок карточки - имя
        name_label = ctk.CTkLabel(
            info_card,
            text=name,
            font=("Roboto", 20, "bold"),
            text_color=LIGHT_TEXT
        )
        name_label.pack(pady=(20, 15), padx=20)

        # Разделитель
        separator = ctk.CTkFrame(info_card, fg_color=SECONDARY_TEXT, height=1)
        separator.pack(fill="x", padx=20, pady=10)

        # Информация о количестве эмбеддингов
        self._create_info_row(
            info_card,
            "Количество эмбеддингов:",
            str(embedding_count)
        )

        # [OK] НОВОЕ: Информация о модели базы данных
        db_model = self.db.get_database_model_name()
        logger.info(f"=== IDENTITY CARD DEBUG ===")
        logger.info(f"Showing details for: {name}")
        logger.info(f"Database model_name: {db_model}")
        logger.info(f"Database metadata: {self.db._global_metadata}")
        logger.info(f"=========================")

        if db_model:
            self._create_info_row(
                info_card,
                "Модель распознавания:",
                db_model
            )

        # Информация о дате создания (недоступна)
        self._create_info_row(
            info_card,
            "Дата создания:",
            "-"
        )

        # Информация о дате обновления (недоступна)
        self._create_info_row(
            info_card,
            "Дата последнего обновления:",
            "-"
        )

        # Пояснение о безопасности
        security_note = ctk.CTkLabel(
            info_card,
            text="INFO Исходные фотографии недоступны для просмотра.\n"
                 "В базе хранятся только математические представления (эмбеддинги),\n"
                 "защищенные шифрованием AES-256-GCM.",
            font=("Roboto", 10),
            text_color=SECONDARY_TEXT,
            justify="center"
        )
        security_note.pack(pady=(15, 20), padx=20)

        # Кнопка удаления
        delete_button = ctk.CTkButton(
            self.detail_content,
            text="Удалить идентичность",
            font=("Roboto", 14, "bold"),
            fg_color=RED_DANGER,
            hover_color="#A82835",
            command=lambda: self._on_delete_clicked(name),
            height=45
        )
        delete_button.pack(fill="x", padx=10, pady=20)

    def _create_info_row(self, parent, label: str, value: str):
        """
        Создает строку с информацией.

        Args:
            parent: Родительский виджет
            label: Метка
            value: Значение
        """
        row_frame = ctk.CTkFrame(parent, fg_color="transparent")
        row_frame.pack(fill="x", padx=20, pady=8)

        label_widget = ctk.CTkLabel(
            row_frame,
            text=label,
            font=("Roboto", 12),
            text_color=SECONDARY_TEXT,
            anchor="w"
        )
        label_widget.pack(side="left")

        value_widget = ctk.CTkLabel(
            row_frame,
            text=value,
            font=("Roboto", 12, "bold"),
            text_color=LIGHT_TEXT,
            anchor="e"
        )
        value_widget.pack(side="right")

    def _on_delete_clicked(self, name: str):
        """
        Обработчик нажатия кнопки удаления.

        Args:
            name: Имя идентичности для удаления
        """
        # Показываем диалог подтверждения
        self._show_delete_confirmation_dialog(name)

    def _show_delete_confirmation_dialog(self, name: str):
        """
        Показывает диалог подтверждения удаления.

        Args:
            name: Имя идентичности для удаления
        """
        # Создаем диалоговое окно
        dialog = ctk.CTkToplevel(self)
        dialog.title("Подтверждение удаления")
        dialog.geometry("400x200")
        dialog.transient(self)
        dialog.grab_set()

        # Центрируем окно
        dialog.update_idletasks()
        x = (dialog.winfo_screenwidth() // 2) - (400 // 2)
        y = (dialog.winfo_screenheight() // 2) - (200 // 2)
        dialog.geometry(f"+{x}+{y}")

        # Сообщение
        message_label = ctk.CTkLabel(
            dialog,
            text=f"Вы уверены, что хотите удалить\nидентичность '{name}'?",
            font=("Roboto", 14),
            text_color=LIGHT_TEXT,
            justify="center"
        )
        message_label.pack(pady=(30, 20))

        warning_label = ctk.CTkLabel(
            dialog,
            text="Это действие необратимо!",
            font=("Roboto", 12, "bold"),
            text_color=RED_DANGER,
            justify="center"
        )
        warning_label.pack(pady=(0, 20))

        # Кнопки
        button_frame = ctk.CTkFrame(dialog, fg_color="transparent")
        button_frame.pack(pady=10)

        # Кнопка отмены
        cancel_button = ctk.CTkButton(
            button_frame,
            text="Отмена",
            font=("Roboto", 12),
            fg_color=CYAN_ACCENT,
            hover_color=CYAN_HOVER,
            command=dialog.destroy,
            width=120,
            height=40
        )
        cancel_button.pack(side="left", padx=10)

        # Кнопка подтверждения
        confirm_button = ctk.CTkButton(
            button_frame,
            text="Удалить",
            font=("Roboto", 12, "bold"),
            fg_color=RED_DANGER,
            hover_color="#A82835",
            command=lambda: self._perform_delete(name, dialog),
            width=120,
            height=40
        )
        confirm_button.pack(side="left", padx=10)

    def _perform_delete(self, name: str, dialog: ctk.CTkToplevel):
        """
        Выполняет удаление идентичности.

        Args:
            name: Имя идентичности
            dialog: Диалоговое окно для закрытия
        """
        try:
            # Удаляем из базы данных (используем внутренний API)
            with self.db._lock:
                if name in self.db._identities:
                    del self.db._identities[name]
                if name in self.db._fingerprints:
                    del self.db._fingerprints[name]

            logger.info(f"Deleted identity: {name}")

            # Сохраняем изменения в файл
            passphrase = get_passphrase()
            self.db.save(self.db_path, passphrase=passphrase)
            logger.info("Database saved after deletion")

            # Закрываем диалог
            dialog.destroy()

            # Обновляем UI
            self.selected_identity = None
            self._populate_identity_list()
            self._show_empty_detail_state()
            self._update_statistics()

            logger.info(f"Identity '{name}' deleted successfully")

        except Exception as e:
            logger.error(f"Failed to delete identity '{name}': {e}", exc_info=True)
            dialog.destroy()

    def _on_delete_all_clicked(self):
        """Обработчик нажатия кнопки удаления всех пользователей."""
        # Проверяем, есть ли пользователи для удаления
        identities = self.db.list_identities()
        if not identities:
            # База пуста - показываем информационное сообщение
            dialog = ctk.CTkToplevel(self)
            dialog.title("База данных пуста")
            dialog.geometry("350x150")
            dialog.transient(self)
            dialog.grab_set()

            # Центрируем окно
            dialog.update_idletasks()
            x = (dialog.winfo_screenwidth() // 2) - (350 // 2)
            y = (dialog.winfo_screenheight() // 2) - (150 // 2)
            dialog.geometry(f"+{x}+{y}")

            # Сообщение
            message_label = ctk.CTkLabel(
                dialog,
                text="База данных уже пуста.\nНет записей для удаления.",
                font=("Roboto", 14),
                text_color=LIGHT_TEXT,
                justify="center"
            )
            message_label.pack(pady=(30, 20))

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
            return

        # Показываем диалог подтверждения
        self._show_delete_all_confirmation_dialog(identities)

    def _show_delete_all_confirmation_dialog(self, identities: dict):
        """
        Показывает диалог подтверждения удаления всех пользователей.

        Args:
            identities: Словарь идентичностей (имя -> количество эмбеддингов)
        """
        identity_count = len(identities)
        total_embeddings = sum(identities.values())

        # Создаем диалоговое окно
        dialog = ctk.CTkToplevel(self)
        dialog.title("Подтверждение удаления всех")
        dialog.geometry("450x280")
        dialog.transient(self)
        dialog.grab_set()

        # Центрируем окно
        dialog.update_idletasks()
        x = (dialog.winfo_screenwidth() // 2) - (450 // 2)
        y = (dialog.winfo_screenheight() // 2) - (280 // 2)
        dialog.geometry(f"+{x}+{y}")

        # Заголовок с иконкой предупреждения
        header_label = ctk.CTkLabel(
            dialog,
            text="WARNING: ВНИМАНИЕ",
            font=("Roboto", 16, "bold"),
            text_color=RED_DANGER
        )
        header_label.pack(pady=(20, 10))

        # Сообщение
        message_label = ctk.CTkLabel(
            dialog,
            text=f"Вы уверены, что хотите удалить\nВСЕ {identity_count} пользователей из базы данных?",
            font=("Roboto", 14),
            text_color=LIGHT_TEXT,
            justify="center"
        )
        message_label.pack(pady=(0, 15))

        # Информация
        info_label = ctk.CTkLabel(
            dialog,
            text=f"Будет удалено:\n- {identity_count} пользователей\n- {total_embeddings} эмбеддингов",
            font=("Roboto", 12),
            text_color=SECONDARY_TEXT,
            justify="center"
        )
        info_label.pack(pady=(0, 15))

        # Warning
        warning_label = ctk.CTkLabel(
            dialog,
            text="Это действие необратимо!",
            font=("Roboto", 12, "bold"),
            text_color=RED_DANGER,
            justify="center"
        )
        warning_label.pack(pady=(0, 20))

        # Кнопки
        button_frame = ctk.CTkFrame(dialog, fg_color="transparent")
        button_frame.pack(pady=10)

        # Кнопка отмены
        cancel_button = ctk.CTkButton(
            button_frame,
            text="Отмена",
            font=("Roboto", 12),
            fg_color=CYAN_ACCENT,
            hover_color=CYAN_HOVER,
            command=dialog.destroy,
            width=120,
            height=40
        )
        cancel_button.pack(side="left", padx=10)

        # Кнопка подтверждения
        confirm_button = ctk.CTkButton(
            button_frame,
            text="Удалить всех",
            font=("Roboto", 12, "bold"),
            fg_color=RED_DANGER,
            hover_color="#A82835",
            command=lambda: self._perform_delete_all(dialog),
            width=140,
            height=40
        )
        confirm_button.pack(side="left", padx=10)

    def _perform_delete_all(self, dialog: ctk.CTkToplevel):
        """
        Выполняет удаление всех пользователей из базы данных.

        Args:
            dialog: Диалоговое окно для закрытия
        """
        try:
            # Получаем список всех идентичностей до удаления (для логирования)
            identities_to_delete = list(self.db._identities.keys())
            identity_count = len(identities_to_delete)

            logger.info(f"Deleting all {identity_count} identities from database...")

            # [OK] ИСПРАВЛЕНИЕ: Удаляем все из базы данных, включая метаданные
            with self.db._lock:
                self.db._identities.clear()
                self.db._fingerprints.clear()
                # ВАЖНО: Очищаем глобальные метаданные (включая model_name)
                # иначе они останутся в файле БД и будут помехой при загрузке ZIP
                self.db._global_metadata.clear()
                logger.info(f"Cleared global metadata to allow fresh model selection")

            logger.info(f"Cleared {identity_count} identities from memory")

            # Сохраняем изменения в файл
            passphrase = get_passphrase()
            self.db.save(self.db_path, passphrase=passphrase)
            logger.info("Database saved after clearing all identities")

            # Закрываем диалог
            dialog.destroy()

            # Обновляем UI
            self.selected_identity = None
            self._populate_identity_list()
            self._show_empty_detail_state()
            self._update_statistics()

            logger.info(f"All {identity_count} identities deleted successfully")

            # Показываем сообщение об успехе
            self._show_delete_all_success_dialog(identity_count)

        except Exception as e:
            logger.error(f"Failed to delete all identities: {e}", exc_info=True)
            dialog.destroy()

            # Показываем сообщение об ошибке
            error_dialog = ctk.CTkToplevel(self)
            error_dialog.title("Ошибка удаления")
            error_dialog.geometry("400x180")
            error_dialog.transient(self)
            error_dialog.grab_set()

            # Центрируем окно
            error_dialog.update_idletasks()
            x = (error_dialog.winfo_screenwidth() // 2) - (400 // 2)
            y = (error_dialog.winfo_screenheight() // 2) - (180 // 2)
            error_dialog.geometry(f"+{x}+{y}")

            # Сообщение об ошибке
            error_label = ctk.CTkLabel(
                error_dialog,
                text="[ERROR] Не удалось удалить все пользователей",
                font=("Roboto", 14, "bold"),
                text_color=RED_DANGER
            )
            error_label.pack(pady=(20, 10))

            error_msg_label = ctk.CTkLabel(
                error_dialog,
                text=str(e),
                font=("Roboto", 11),
                text_color=SECONDARY_TEXT,
                wraplength=350
            )
            error_msg_label.pack(pady=(0, 15), padx=20)

            # Кнопка OK
            ok_button = ctk.CTkButton(
                error_dialog,
                text="OK",
                font=("Roboto", 12),
                fg_color=CYAN_ACCENT,
                hover_color=CYAN_HOVER,
                command=error_dialog.destroy,
                width=100,
                height=35
            )
            ok_button.pack(pady=10)

    def _show_delete_all_success_dialog(self, count: int):
        """
        Показывает диалог успешного удаления всех пользователей.

        Args:
            count: Количество удаленных пользователей
        """
        dialog = ctk.CTkToplevel(self)
        dialog.title("Удаление выполнено")
        dialog.geometry("400x200")
        dialog.transient(self)
        dialog.grab_set()

        # Центрируем окно
        dialog.update_idletasks()
        x = (dialog.winfo_screenwidth() // 2) - (400 // 2)
        y = (dialog.winfo_screenheight() // 2) - (200 // 2)
        dialog.geometry(f"+{x}+{y}")

        # Иконка успеха
        icon_label = ctk.CTkLabel(
            dialog,
            text="[OK]",
            font=("Roboto", 48)
        )
        icon_label.pack(pady=(15, 10))

        # Сообщение об успехе
        message_label = ctk.CTkLabel(
            dialog,
            text=f"Все {count} пользователей удалены",
            font=("Roboto", 14, "bold"),
            text_color=LIGHT_TEXT
        )
        message_label.pack(pady=5)

        # Подтверждение
        info_label = ctk.CTkLabel(
            dialog,
            text="База данных теперь пуста",
            font=("Roboto", 12),
            text_color=SECONDARY_TEXT
        )
        info_label.pack(pady=(0, 20))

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

    def _update_statistics(self):
        """Обновляет статистику в StatusBar."""
        # Количество идентичностей
        identity_count = len(self.db.list_identities())
        self.status_bar.update_db_count(identity_count)

        # Общее количество эмбеддингов
        total_embeddings = sum(self.db.list_identities().values())

        # Размер файла базы данных
        db_path = Path(self.db_path)
        encrypted_path = db_path.with_suffix(db_path.suffix + '.enc')

        file_size_str = "-"
        if encrypted_path.exists():
            file_size = encrypted_path.stat().st_size
            file_size_str = self._format_file_size(file_size)
        elif db_path.exists():
            file_size = db_path.stat().st_size
            file_size_str = self._format_file_size(file_size)

        # Обновляем статус (можно добавить кастомный метод в StatusBar)
        # Пока используем существующие методы
        logger.info(
            f"Database statistics: {identity_count} identities, "
            f"{total_embeddings} embeddings, size: {file_size_str}"
        )

    def _format_file_size(self, size_bytes: int) -> str:
        """
        Форматирует размер файла в читаемый вид.

        Args:
            size_bytes: Размер в байтах

        Returns:
            Форматированная строка (например, "1.5 MB")
        """
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size_bytes < 1024.0:
                return f"{size_bytes:.1f} {unit}"
            size_bytes /= 1024.0
        return f"{size_bytes:.1f} TB"

    def _on_back_clicked(self):
        """Обработчик нажатия кнопки 'Назад в меню'."""
        self.main_window.show_screen("main_menu")

    def _on_sync_database_click(self):
        """Обработчик нажатия кнопки синхронизации базы данных."""
        # Блокируем кнопку во время синхронизации
        self.sync_db_button.configure(state="disabled", text="Отправка...")
        self.status_bar.update_status("Синхронизация базы данных с сервером...")

        # Запускаем синхронизацию в отдельном потоке
        thread = threading.Thread(target=self._perform_sync_database, daemon=True)
        thread.start()

    def _perform_sync_database(self):
        """Выполняет синхронизацию базы данных в отдельном потоке."""
        try:
            # Проверяем наличие зашифрованной базы данных
            db_path = Path(self.db_path)
            encrypted_path = db_path.with_suffix(db_path.suffix + '.enc')

            if not encrypted_path.exists():
                error_msg = "База данных не найдена. Сначала зарегистрируйте пользователей."
                logger.warning(error_msg)
                self.after(0, lambda: self._on_sync_database_complete(False, None, error_msg))
                return

            # Проверяем размер файла
            file_size = encrypted_path.stat().st_size
            if file_size == 0:
                error_msg = "Файл базы данных пуст"
                logger.warning(error_msg)
                self.after(0, lambda: self._on_sync_database_complete(False, None, error_msg))
                return

            # STEP 1: Получаем ключ шифрования
            logger.info("Getting encryption key for sync...")
            encryption_key = get_passphrase()

            if not encryption_key:
                error_msg = "Ключ шифрования не найден. База данных не может быть синхронизирована."
                logger.error(error_msg)
                self.after(0, lambda: self._on_sync_database_complete(False, None, error_msg))
                return

            logger.info(f"Encryption key obtained (length: {len(encryption_key)} chars)")

            # STEP 2: Загружаем ключ шифрования на сервер
            logger.info("Uploading encryption key to server...")
            self._update_sync_status("Синхронизация ключа шифрования...")

            client = SyncClient()

            # Отправляем ключ через POST запрос
            import requests
            try:
                key_url = f"{client.server_url}/api/sync/encryption-key"
                key_response = requests.post(
                    key_url,
                    json={'encryption_key': encryption_key},
                    timeout=client.timeout
                )

                if key_response.status_code != 201:
                    error_data = key_response.json() if key_response.headers.get('content-type') == 'application/json' else {}
                    error_msg = f"Не удалось синхронизировать ключ: {error_data.get('error', 'Неизвестная ошибка')}"
                    logger.error(f"Key upload failed: {key_response.status_code} - {error_msg}")
                    self.after(0, lambda: self._on_sync_database_complete(False, None, error_msg))
                    return

                logger.info("Encryption key uploaded successfully")

            except requests.exceptions.ConnectionError:
                error_msg = "Не удалось подключиться к Sync Server. Убедитесь, что сервер запущен."
                logger.error(error_msg)
                self.after(0, lambda: self._on_sync_database_complete(False, None, error_msg))
                return
            except requests.exceptions.Timeout:
                error_msg = "Timeout при загрузке ключа шифрования"
                logger.error(error_msg)
                self.after(0, lambda: self._on_sync_database_complete(False, None, error_msg))
                return
            except Exception as e:
                error_msg = f"Ошибка при загрузке ключа: {str(e)}"
                logger.error(error_msg, exc_info=True)
                self.after(0, lambda: self._on_sync_database_complete(False, None, error_msg))
                return

            # STEP 3: Загружаем базу данных на сервер
            logger.info(f"Uploading database to server: {encrypted_path} ({file_size} bytes)")
            self._update_sync_status("Синхронизация базы данных...")

            success, response_data, error_msg = client.upload_database(str(encrypted_path))

            # Обновляем UI в главном потоке
            self.after(0, lambda: self._on_sync_database_complete(success, response_data, error_msg))

        except Exception as e:
            logger.error(f"Unexpected error during database sync: {e}", exc_info=True)
            self.after(0, lambda: self._on_sync_database_complete(False, None, str(e)))

    def _update_sync_status(self, message: str):
        """Обновляет статус синхронизации в UI (вызывается из фонового потока)."""
        self.after(0, lambda: self.status_bar.update_status(message))

    def _on_sync_database_complete(self, success: bool, response_data, error_msg):
        """
        Обработчик завершения синхронизации базы данных.

        Args:
            success: Успешность операции
            response_data: Данные ответа
            error_msg: Сообщение об ошибке
        """
        # Разблокируем кнопку
        self.sync_db_button.configure(state="normal", text="Синхронизировать БД")

        if success:
            # Получаем размер файла из ответа
            file_size = response_data.get('file_size', 0)
            file_size_str = self._format_file_size(file_size)
            timestamp = response_data.get('timestamp', 'неизвестно')

            message = f"База данных и ключ шифрования синхронизированы ({file_size_str})"
            self.status_bar.update_status(message)
            logger.info("Database and encryption key sync completed successfully")

            # Показываем диалог успеха
            self._show_db_sync_success_dialog(file_size_str, timestamp)
        else:
            # Показываем ошибку
            error_message = error_msg or "Неизвестная ошибка"
            self.status_bar.update_status(f"Ошибка синхронизации: {error_message}")
            logger.error(f"Database sync failed: {error_message}")

            # Показываем диалог ошибки
            self._show_db_sync_error_dialog(error_message)

    def _show_db_sync_success_dialog(self, file_size: str, timestamp: str):
        """Показывает диалог успешной синхронизации базы данных."""
        dialog = ctk.CTkToplevel(self)
        dialog.title("Синхронизация выполнена")
        dialog.geometry("450x200")
        dialog.transient(self)
        dialog.grab_set()

        # Центрируем окно
        dialog.update_idletasks()
        x = (dialog.winfo_screenwidth() // 2) - (450 // 2)
        y = (dialog.winfo_screenheight() // 2) - (200 // 2)
        dialog.geometry(f"+{x}+{y}")

        # Иконка успеха
        icon_label = ctk.CTkLabel(
            dialog,
            text="[OK]",
            font=("Roboto", 48)
        )
        icon_label.pack(pady=(20, 10))

        # Сообщение
        message_label = ctk.CTkLabel(
            dialog,
            text="База данных и ключ шифрования успешно синхронизированы",
            font=("Roboto", 14, "bold"),
            text_color=LIGHT_TEXT
        )
        message_label.pack(pady=5)

        # Информация о размере
        size_label = ctk.CTkLabel(
            dialog,
            text=f"Размер файла: {file_size}",
            font=("Roboto", 12),
            text_color=SECONDARY_TEXT
        )
        size_label.pack(pady=(0, 5))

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

    def _show_db_sync_error_dialog(self, error_message: str):
        """Показывает диалог ошибки синхронизации базы данных."""
        dialog = ctk.CTkToplevel(self)
        dialog.title("Ошибка синхронизации")
        dialog.geometry("450x220")
        dialog.transient(self)
        dialog.grab_set()

        # Центрируем окно
        dialog.update_idletasks()
        x = (dialog.winfo_screenwidth() // 2) - (450 // 2)
        y = (dialog.winfo_screenheight() // 2) - (220 // 2)
        dialog.geometry(f"+{x}+{y}")

        # Иконка ошибки
        icon_label = ctk.CTkLabel(
            dialog,
            text="[ERROR]",
            font=("Roboto", 48)
        )
        icon_label.pack(pady=(20, 10))

        # Сообщение
        message_label = ctk.CTkLabel(
            dialog,
            text="Не удалось синхронизировать базу данных",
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
        error_label.pack(pady=(0, 5), padx=20)

        hint_label = ctk.CTkLabel(
            dialog,
            text="Убедитесь, что sync_server.py запущен",
            font=("Roboto", 10),
            text_color=SECONDARY_TEXT
        )
        hint_label.pack(pady=(0, 15))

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

    def _setup_mousewheel_scrolling(self):
        """
        Настраивает плавную прокрутку для scrollable фреймов.

        Оптимизировано для macOS тачпада с правильным масштабированием.
        """
        # Настраиваем прокрутку для списка идентичностей
        if hasattr(self, 'identity_list') and hasattr(self.identity_list, '_parent_canvas'):
            self._setup_scrolling_for_frame(self.identity_list)

        # Настраиваем прокрутку для панели деталей
        if hasattr(self, 'detail_content') and hasattr(self.detail_content, '_parent_canvas'):
            self._setup_scrolling_for_frame(self.detail_content)

        logger.debug("Mousewheel scrolling configured for database screen")

    def _setup_scrolling_for_frame(self, frame):
        """
        Настраивает прокрутку для конкретного scrollable frame.

        Args:
            frame: CTkScrollableFrame для настройки
        """
        canvas = frame._parent_canvas

        def _on_mousewheel(event):
            """Обработчик прокрутки с правильным масштабированием."""
            # Определяем величину прокрутки
            if hasattr(event, 'delta') and event.delta != 0:
                import platform
                if platform.system() == 'Darwin':  # macOS
                    # Тачпад macOS: умножаем на 3 для комфортной скорости
                    scroll_amount = -int(event.delta * 3)
                else:  # Windows
                    # Колесико Windows: более быстрая прокрутка
                    scroll_amount = -int(event.delta / 40)
            elif hasattr(event, 'num'):
                # Linux
                scroll_amount = -3 if event.num == 4 else 3
            else:
                return

            # Выполняем прокрутку
            canvas.yview_scroll(scroll_amount, "units")

        # Привязываем ТОЛЬКО к frame и canvas, НЕ рекурсивно
        frame.bind("<MouseWheel>", _on_mousewheel, add="+")
        frame.bind("<Button-4>", _on_mousewheel, add="+")
        frame.bind("<Button-5>", _on_mousewheel, add="+")

        canvas.bind("<MouseWheel>", _on_mousewheel, add="+")
        canvas.bind("<Button-4>", _on_mousewheel, add="+")
        canvas.bind("<Button-5>", _on_mousewheel, add="+")

    def show(self):
        """
        Показывает экран и загружает данные.
        Вызывается при переключении на этот экран.
        """
        super().show()

        # [OK] КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ: Принудительно перезагружаем базу данных при каждом show()
        # Это гарантирует, что мы всегда видим актуальную информацию после регистрации новых пользователей
        logger.info("=== DATABASE SCREEN SHOW() ===")
        logger.info("Reloading database to get fresh data...")

        # Загружаем базу данных
        if self._load_database():
            db_model = self.db.get_database_model_name()
            logger.info(f"Database loaded. Model: {db_model}")
            logger.info(f"Identities count: {len(self.db.list_identities())}")

            # Заполняем список идентичностей
            self._populate_identity_list()

            # Обновляем статистику
            self._update_statistics()

            # [OK] НОВОЕ: Отображаем модель базы данных в StatusBar
            if db_model:
                self.status_bar.update_model_name(db_model)
                self.status_bar.update_status(f"База данных создана с моделью: {db_model}")
                logger.info(f"StatusBar updated with model: {db_model}")
            else:
                self.status_bar.update_status("Информация о модели недоступна (старый формат базы)")
                logger.warning("Database has no model metadata!")
        else:
            # Ошибка загрузки базы данных
            logger.error("Failed to load database on show()")
            self._show_empty_database_message()

    def hide(self):
        """
        Скрывает экран.
        Вызывается при переключении на другой экран.
        """
        # Сбрасываем выбранную идентичность
        self.selected_identity = None

        # Очищаем списки для предотвращения проблем с отображением
        for widget in self.identity_list.winfo_children():
            widget.destroy()

        for widget in self.detail_content.winfo_children():
            widget.destroy()

        self.identity_buttons.clear()

        super().hide()

    def cleanup(self):
        """
        Очистка ресурсов экрана.
        """
        self.identity_buttons.clear()
        logger.info("DatabaseScreen cleanup completed")
