"""
Экран ручного добавления одного ученика через выбор 3 фотографий.
Phase 3: ZIP загрузка и ручное добавление.
"""

import customtkinter as ctk
from gui.screens.base_screen import BaseScreen
from config.colors import *
from config.spacing import *
from config.typography import *
from config.settings_manager import settings
from gui.components.loading import LoadingOverlay, show_toast
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)


class ManualRegistrationScreen(BaseScreen):
    """Экран ручного добавления ученика"""

    def __init__(self, parent, main_window):
        super().__init__(parent, main_window)

        self.current_mesh_id = None
        self.student_info = None
        self.selected_photos = [None, None, None]  # Пути к файлам
        self.photo_images = [None, None, None]     # Загруженные изображения (numpy arrays)
        self.photo_valid = [False, False, False]   # Статус валидации
        self.model = None  # InsightFace model
        self.loading_overlay = None

        self.setup_ui()

    def setup_ui(self):
        """Настройка интерфейса"""
        main_container = ctk.CTkScrollableFrame(
            self,
            fg_color="transparent"
        )
        main_container.pack(fill="both", expand=True, padx=SPACE_XXL, pady=SPACE_XL)

        # Заголовок
        title = ctk.CTkLabel(
            main_container,
            text="Добавить одного ученика",
            font=(CTK_FONT_FAMILY, 32, "bold"),
            text_color=TEXT_PRIMARY
        )
        title.pack(pady=(0, SPACE_XS))

        subtitle = ctk.CTkLabel(
            main_container,
            text="Ручное добавление 3 фотографий",
            font=(CTK_FONT_FAMILY, 16),
            text_color=TEXT_SECONDARY
        )
        subtitle.pack(pady=(0, SPACE_XXL))

        # Секция MESH ID
        self.create_mesh_id_section(main_container)

        # Секция фотографий (изначально скрыта)
        self.photos_section = self.create_photos_section(main_container)
        self.photos_section.pack_forget()

        # Кнопки действий
        self.create_action_buttons(main_container)

        # Loading overlay
        self.loading_overlay = LoadingOverlay(self)

    def create_mesh_id_section(self, parent):
        """Создать секцию ввода MESH ID"""
        mesh_frame = ctk.CTkFrame(
            parent,
            fg_color=SURFACE_RAISED,
            corner_radius=12
        )
        mesh_frame.pack(fill="x", pady=(0, SPACE_LG))

        # Поле ввода
        label = ctk.CTkLabel(
            mesh_frame,
            text="MESH ID ученика:",
            font=(CTK_FONT_FAMILY, 16, "bold"),
            text_color=TEXT_PRIMARY
        )
        label.pack(anchor="w", padx=SPACE_LG, pady=(SPACE_LG, SPACE_SM))

        input_frame = ctk.CTkFrame(mesh_frame, fg_color="transparent")
        input_frame.pack(fill="x", padx=SPACE_LG, pady=(0, SPACE_MD))

        self.mesh_input = ctk.CTkEntry(
            input_frame,
            height=48,
            corner_radius=12,
            font=(CTK_FONT_FAMILY, 14),
            placeholder_text="Введите MESH ID"
        )
        self.mesh_input.pack(side="left", fill="x", expand=True, padx=(0, SPACE_MD))

        check_button = ctk.CTkButton(
            input_frame,
            text="Проверить",
            width=120,
            height=48,
            corner_radius=12,
            fg_color=ACCENT_PRIMARY,
            hover_color=ACCENT_HOVER,
            command=self.validate_mesh_id
        )
        check_button.pack(side="left")

        # Информация об ученике (изначально скрыта)
        self.student_info_label = ctk.CTkLabel(
            mesh_frame,
            text="",
            font=(CTK_FONT_FAMILY, 14),
            text_color=SUCCESS
        )
        self.student_info_label.pack(anchor="w", padx=SPACE_LG, pady=(0, SPACE_LG))

    def create_photos_section(self, parent):
        """Создать секцию выбора фотографий"""
        photos_frame = ctk.CTkFrame(
            parent,
            fg_color=SURFACE_RAISED,
            corner_radius=12
        )

        section_title = ctk.CTkLabel(
            photos_frame,
            text="Выберите 3 фотографии:",
            font=(CTK_FONT_FAMILY, 16, "bold"),
            text_color=TEXT_PRIMARY
        )
        section_title.pack(anchor="w", padx=SPACE_LG, pady=(SPACE_LG, SPACE_MD))

        # Контейнер для 3 слотов фотографий
        slots_container = ctk.CTkFrame(photos_frame, fg_color="transparent")
        slots_container.pack(fill="x", padx=SPACE_LG, pady=(0, SPACE_LG))

        self.photo_slots = []
        photo_labels = ["Фото 1: Прямо в камеру", "Фото 2: Немного вверх", "Фото 3: Немного вниз"]

        for i in range(3):
            slot = self.create_photo_slot(slots_container, i, photo_labels[i])
            slot.pack(fill="x", pady=(0, SPACE_MD if i < 2 else 0))
            self.photo_slots.append(slot)

        return photos_frame

    def create_photo_slot(self, parent, index, label_text):
        """Создать слот для одной фотографии"""
        slot_frame = ctk.CTkFrame(
            parent,
            fg_color=SURFACE_BASE,
            corner_radius=12,
            height=100
        )

        # Левая часть: превью фото
        preview_frame = ctk.CTkFrame(
            slot_frame,
            fg_color=SURFACE_DEEPEST,
            corner_radius=8,
            width=100,
            height=100
        )
        preview_frame.pack(side="left", padx=SPACE_MD, pady=SPACE_MD)
        preview_frame.pack_propagate(False)

        preview_label = ctk.CTkLabel(
            preview_frame,
            text="Нет фото",
            font=(CTK_FONT_FAMILY, 12),
            text_color=TEXT_TERTIARY
        )
        preview_label.pack(expand=True)

        # Сохранить ссылку на preview_label
        slot_frame.preview_label = preview_label

        # Правая часть: информация и кнопка
        info_frame = ctk.CTkFrame(slot_frame, fg_color="transparent")
        info_frame.pack(side="left", fill="both", expand=True, padx=(0, SPACE_MD))

        # Метка фото
        label = ctk.CTkLabel(
            info_frame,
            text=label_text,
            font=(CTK_FONT_FAMILY, 14, "bold"),
            text_color=TEXT_PRIMARY
        )
        label.pack(anchor="w", pady=(SPACE_SM, SPACE_XS))

        # Статус валидации
        status_label = ctk.CTkLabel(
            info_frame,
            text="Ожидание выбора файла",
            font=(CTK_FONT_FAMILY, 13),
            text_color=TEXT_TERTIARY
        )
        status_label.pack(anchor="w", pady=(0, SPACE_SM))

        slot_frame.status_label = status_label

        # Кнопка выбора файла
        select_button = ctk.CTkButton(
            info_frame,
            text="Выбрать файл",
            height=36,
            corner_radius=8,
            fg_color=ACCENT_PRIMARY,
            hover_color=ACCENT_HOVER,
            command=lambda: self.select_photo(index)
        )
        select_button.pack(anchor="w")

        return slot_frame

    def create_action_buttons(self, parent):
        """Создать кнопки действий"""
        buttons_frame = ctk.CTkFrame(parent, fg_color="transparent")
        buttons_frame.pack(fill="x", pady=(SPACE_XL, 0))

        # Кнопка регистрации (изначально неактивна)
        self.register_button = ctk.CTkButton(
            buttons_frame,
            text="Зарегистрировать",
            height=56,
            corner_radius=12,
            fg_color=ACCENT_PRIMARY,
            hover_color=ACCENT_HOVER,
            font=(CTK_FONT_FAMILY, 18, "bold"),
            command=self.complete_registration,
            state="disabled"
        )
        self.register_button.pack(side="left", expand=True, fill="x", padx=(0, SPACE_MD))

        # Кнопка назад
        back_button = ctk.CTkButton(
            buttons_frame,
            text="Назад",
            height=56,
            corner_radius=12,
            fg_color=SURFACE_RAISED,
            hover_color=SURFACE_ELEVATED,
            font=(CTK_FONT_FAMILY, 18),
            command=self.go_back
        )
        back_button.pack(side="left", fill="x", padx=(SPACE_MD, 0))

    def validate_mesh_id(self):
        """Проверить MESH ID в реестре"""
        mesh_id = self.mesh_input.get().strip()

        if not mesh_id:
            messagebox.showerror("Ошибка", "Введите MESH ID")
            return

        from mesh.mesh_integration import MeshRegistry
        from database.identity_db import IdentityDatabase
        from config.encryption_config import get_passphrase
        from pathlib import Path

        try:
            mesh_registry = MeshRegistry()
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось загрузить МЭШ реестр: {e}")
            return

        # Проверить в реестре
        is_valid, result = mesh_registry.validate_mesh_id(mesh_id)

        if not is_valid:
            self.student_info_label.configure(
                text=f"[ERROR] MESH ID не найден в реестре МЭШ",
                text_color=ERROR
            )
            return

        # Проверить что не зарегистрирован
        db = IdentityDatabase()
        db_path = "data/identities.npz"
        passphrase = get_passphrase()

        # Попытаться загрузить существующую БД
        encrypted_path = Path(db_path).with_suffix('.npz.enc')
        try:
            if encrypted_path.exists():
                db.load(db_path, passphrase=passphrase)
            elif Path(db_path).exists():
                db.load(db_path, passphrase=passphrase)
        except Exception as e:
            logger.warning(f"Не удалось загрузить БД: {e}")

        if mesh_id in db.list_identities():
            self.student_info_label.configure(
                text="[ERROR] Ученик уже зарегистрирован в системе",
                text_color=ERROR
            )
            return

        # Успех
        self.current_mesh_id = mesh_id
        self.student_info = result

        self.student_info_label.configure(
            text=f"[OK] {result['full_name']}, {result['class_name']}",
            text_color=SUCCESS
        )

        # Показать секцию фотографий
        self.photos_section.pack(fill="x", pady=(0, SPACE_LG))

    def select_photo(self, index):
        """Выбрать фотографию для слота"""
        file_path = filedialog.askopenfilename(
            title=f"Выберите фото {index + 1}",
            filetypes=[
                ("Изображения", "*.jpg *.jpeg *.png"),
                ("Все файлы", "*.*")
            ]
        )

        if not file_path:
            return

        # Загрузить модель если нужно
        if self.model is None:
            self._load_model()

        # Загрузить и валидировать изображение
        try:
            image = cv2.imread(file_path)

            if image is None:
                raise ValueError("Не удалось загрузить изображение")

            # Валидация лица
            is_valid, error_msg = self.validate_photo(image)

            if not is_valid:
                self.photo_slots[index].status_label.configure(
                    text=f"[ERROR] {error_msg}",
                    text_color=ERROR
                )
                self.photo_valid[index] = False
                return

            # Сохранить данные
            self.selected_photos[index] = file_path
            self.photo_images[index] = image
            self.photo_valid[index] = True

            # Обновить UI
            self.update_photo_preview(index, image)
            self.photo_slots[index].status_label.configure(
                text="[OK] Лицо обнаружено",
                text_color=SUCCESS
            )

            # Проверить можно ли активировать кнопку регистрации
            if all(self.photo_valid):
                self.register_button.configure(state="normal")

        except Exception as e:
            logger.error(f"Ошибка при выборе фото {index}: {e}", exc_info=True)
            self.photo_slots[index].status_label.configure(
                text=f"[ERROR] Ошибка: {str(e)}",
                text_color=ERROR
            )
            self.photo_valid[index] = False

    def _load_model(self):
        """Загрузить InsightFace модель"""
        try:
            # КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ: Используем model_name из настроек
            model_name = settings.get("model_name", "buffalo_l")
            logger.info(f"Загрузка InsightFace модели: {model_name}")
            from insightface.app import FaceAnalysis

            self.model = FaceAnalysis(
                name=model_name,  # [OK] ИСПРАВЛЕНО: Теперь используем настройку, а не хардкод
                allowed_modules=['detection', 'recognition']
            )
            self.model.prepare(ctx_id=-1, det_size=(320, 320))
            logger.info(f"[OK] Модель {model_name} загружена")

        except Exception as e:
            logger.error(f"[ERROR] Ошибка загрузки модели: {e}", exc_info=True)
            messagebox.showerror("Ошибка", f"Не удалось загрузить модель распознавания: {e}")
            raise

    def update_photo_preview(self, index, image):
        """Обновить превью фотографии"""
        # Создать thumbnail
        thumbnail = cv2.resize(image, (90, 90))
        thumbnail_rgb = cv2.cvtColor(thumbnail, cv2.COLOR_BGR2RGB)

        # Преобразовать в PIL Image
        pil_image = Image.fromarray(thumbnail_rgb)
        photo = ImageTk.PhotoImage(pil_image)

        # Обновить label
        preview_label = self.photo_slots[index].preview_label
        preview_label.configure(image=photo, text="")
        preview_label.image = photo  # Сохранить ссылку

    def validate_photo(self, image):
        """Валидация фотографии"""
        try:
            faces = self.model.get(image)

            if len(faces) == 0:
                return False, "Лицо не обнаружено"

            if len(faces) > 1:
                return False, "Обнаружено несколько лиц"

            return True, "OK"

        except Exception as e:
            logger.error(f"Ошибка валидации фото: {e}")
            return False, f"Ошибка обработки: {str(e)}"

    def complete_registration(self):
        """Завершить регистрацию"""
        if not all(self.photo_valid):
            messagebox.showerror("Ошибка", "Не все фотографии валидны")
            return

        # [OK] КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ: Перезагружаем модель перед регистрацией
        # Это гарантирует что мы используем текущую модель из Settings, а не кешированную
        # (на случай если пользователь изменил модель после выбора фоток)
        current_model = settings.get("model_name", "buffalo_l")
        if self.model is None or (hasattr(self, '_loaded_model_name') and self._loaded_model_name != current_model):
            logger.info(f"Reloading model before registration: {current_model}")
            self._load_model()
        self._loaded_model_name = current_model

        # Финальная проверка на дубликат перед регистрацией
        from database.identity_db import IdentityDatabase
        from config.encryption_config import get_passphrase
        from pathlib import Path

        db_check = IdentityDatabase()
        db_path = "data/identities.npz"
        passphrase = get_passphrase()

        encrypted_path = Path(db_path).with_suffix('.npz.enc')
        try:
            if encrypted_path.exists():
                db_check.load(db_path, passphrase=passphrase)
            elif Path(db_path).exists():
                db_check.load(db_path, passphrase=passphrase)
        except Exception as e:
            logger.warning(f"Не удалось загрузить БД для проверки дубликата: {e}")

        if self.current_mesh_id in db_check.list_identities():
            messagebox.showerror(
                "Ошибка",
                f"Ученик с MESH ID {self.current_mesh_id} уже зарегистрирован в системе.\n"
                f"Невозможно выполнить повторную регистрацию."
            )
            return

        self.loading_overlay.update_message("Обработка фотографий...")
        self.loading_overlay.show()
        self.update_idletasks()

        try:

            # Генерация эмбеддингов
            embeddings = []
            for image in self.photo_images:
                faces = self.model.get(image)
                if len(faces) > 0:
                    # [OK] КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ: Используем тот же метод нормализации что и в build_database.py
                    # Нормализуем с float64 для точности, потом конвертируем в float32
                    # Это обеспечивает совместимость embeddings для matching
                    embedding = faces[0].embedding / np.linalg.norm(faces[0].embedding)
                    embeddings.append(embedding.astype(np.float32))
                else:
                    raise ValueError("Не удалось извлечь эмбеддинг из одной из фотографий")

            # Метаданные
            metadata = {
                "full_name": self.student_info["full_name"],
                "class_name": self.student_info["class_name"],
                "mesh_id": self.current_mesh_id,
                "registration_method": "manual",
                "photos_count": 3
            }

            # Загрузить существующую БД
            db = IdentityDatabase()
            db_path = "data/identities.npz"
            passphrase = get_passphrase()

            encrypted_path = Path(db_path).with_suffix('.npz.enc')
            try:
                if encrypted_path.exists():
                    db.load(db_path, passphrase=passphrase)
                elif Path(db_path).exists():
                    db.load(db_path, passphrase=passphrase)
            except Exception as e:
                logger.warning(f"Не удалось загрузить БД: {e}")

            # Добавить нового ученика
            db.add_identity(self.current_mesh_id, embeddings, metadata)

            # [OK] КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ: ВСЕГДА обновляем model_name при добавлении пользователей
            # Это гарантирует, что база данных отражает текущую модель из настроек
            current_model = settings.get("model_name", "buffalo_l")
            db_model = db.get_database_model_name()

            logger.info(f"=== MANUAL REGISTRATION: MODEL METADATA UPDATE ===")
            logger.info(f"Current settings model: {current_model}")
            logger.info(f"Database model before update: {db_model}")
            logger.info(f"Current DB global metadata: {db._global_metadata}")

            # Всегда обновляем model_name (не только для новых БД)
            db.set_global_metadata("model_name", current_model)
            logger.info(f"[OK] Set model_name to: {current_model}")

            # Устанавливаем created_at только для новой БД
            if not db.get_global_metadata("created_at"):
                from datetime import datetime
                db.set_global_metadata("created_at", datetime.now().isoformat())
                logger.info(f"[OK] Set created_at for new database")

            logger.info(f"Database model after update: {db.get_database_model_name()}")
            logger.info(f"DB global metadata after update: {db._global_metadata}")
            logger.info(f"==================================================")

            db.save(db_path, passphrase=passphrase)
            logger.info(f"[OK] Saved with model: {current_model}")

            self.loading_overlay.hide()

            messagebox.showinfo(
                "Успех",
                f"Ученик {self.student_info['full_name']} успешно зарегистрирован!"
            )

            # Показать toast
            show_toast(self, f"[OK] {self.student_info['full_name']} зарегистрирован", "success")

            # Вернуться
            self.after(1000, self.go_back)

        except Exception as e:
            self.loading_overlay.hide()
            logger.error(f"Ошибка при регистрации: {e}", exc_info=True)
            messagebox.showerror("Ошибка", f"Ошибка при регистрации: {str(e)}")

    def go_back(self):
        """Вернуться"""
        self.main_window.show_screen("registration_method")

    def cleanup(self):
        """Очистка ресурсов при скрытии экрана"""
        # Сброс состояния
        self.current_mesh_id = None
        self.student_info = None
        self.selected_photos = [None, None, None]
        self.photo_images = [None, None, None]
        self.photo_valid = [False, False, False]

        # Сброс UI
        if self.mesh_input.winfo_exists():
            self.mesh_input.delete(0, 'end')
        if self.student_info_label.winfo_exists():
            self.student_info_label.configure(text="")
        if self.photos_section.winfo_exists():
            self.photos_section.pack_forget()
        if self.register_button.winfo_exists():
            self.register_button.configure(state="disabled")

        # Сброс слотов фотографий
        for i, slot in enumerate(self.photo_slots):
            if slot.winfo_exists():
                slot.preview_label.configure(
                    text="Нет фото",
                    image=None
                )
                slot.status_label.configure(
                    text="Ожидание выбора файла",
                    text_color=TEXT_TERTIARY
                )
