"""
Экран загрузки ZIP архива для массовой регистрации учеников.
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
import zipfile
import os
from pathlib import Path
import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)


class ZIPRegistrationScreen(BaseScreen):
    """Экран загрузки ZIP архива для массовой регистрации учеников."""

    def __init__(self, parent, main_window):
        super().__init__(parent, main_window)
        self.selected_zip_path = None
        self.model = None  # InsightFace model
        self.loading_overlay = None
        self.setup_ui()

    def setup_ui(self):
        """Настройка интерфейса"""
        # Контейнер с центрированием
        main_container = ctk.CTkFrame(self, fg_color="transparent")
        main_container.pack(fill="both", expand=True, padx=SPACE_XXL, pady=SPACE_XL)

        # Заголовок
        title = ctk.CTkLabel(
            main_container,
            text="Загрузка ZIP архива",
            font=(CTK_FONT_FAMILY, 32, "bold"),
            text_color=TEXT_PRIMARY
        )
        title.pack(pady=(0, SPACE_XS))

        # Подзаголовок
        subtitle = ctk.CTkLabel(
            main_container,
            text="Массовая регистрация учеников",
            font=(CTK_FONT_FAMILY, 16),
            text_color=TEXT_SECONDARY
        )
        subtitle.pack(pady=(0, SPACE_XXL))

        # Зона выбора файла
        self.create_file_selection_area(main_container)

        # Инструкции
        self.create_instructions_section(main_container)

        # Кнопки действий
        self.create_action_buttons(main_container)

        # Loading overlay
        self.loading_overlay = LoadingOverlay(self)

    def create_file_selection_area(self, parent):
        """Создать зону выбора файла"""
        # Контейнер для зоны выбора
        selection_area = ctk.CTkFrame(
            parent,
            fg_color=SURFACE_RAISED,
            corner_radius=12,
            height=200
        )
        selection_area.pack(fill="x", pady=(0, SPACE_LG))

        # Внутренний контент
        content = ctk.CTkFrame(selection_area, fg_color="transparent")
        content.place(relx=0.5, rely=0.5, anchor="center")

        # Иконка
        icon_label = ctk.CTkLabel(
            content,
            text="",
            font=(CTK_FONT_FAMILY, 48)
        )
        icon_label.pack(pady=(0, SPACE_MD))

        # Текст статуса
        self.file_status_label = ctk.CTkLabel(
            content,
            text="Файл не выбран",
            font=(CTK_FONT_FAMILY, 16),
            text_color=TEXT_SECONDARY
        )
        self.file_status_label.pack(pady=(0, SPACE_MD))

        # Кнопка выбора файла
        select_button = ctk.CTkButton(
            content,
            text="Выбрать ZIP файл",
            height=48,
            corner_radius=12,
            fg_color=ACCENT_PRIMARY,
            hover_color=ACCENT_HOVER,
            font=(CTK_FONT_FAMILY, 16, "bold"),
            command=self.select_zip_file
        )
        select_button.pack()

        # Подсказка о drag and drop
        hint = ctk.CTkLabel(
            content,
            text="или перетащите ZIP файл сюда",
            font=(CTK_FONT_FAMILY, 13),
            text_color=TEXT_TERTIARY
        )
        hint.pack(pady=(SPACE_SM, 0))

    def create_instructions_section(self, parent):
        """Создать секцию с инструкциями"""
        instructions_frame = ctk.CTkFrame(
            parent,
            fg_color=SURFACE_RAISED,
            corner_radius=12
        )
        instructions_frame.pack(fill="x", pady=(0, SPACE_LG))

        # Заголовок инструкций
        inst_title = ctk.CTkLabel(
            instructions_frame,
            text="Требования к структуре архива:",
            font=(CTK_FONT_FAMILY, 16, "bold"),
            text_color=TEXT_PRIMARY
        )
        inst_title.pack(anchor="w", padx=SPACE_LG, pady=(SPACE_LG, SPACE_SM))

        # Текст инструкций
        instructions_text = (
            "- Формат: ZIP архив\n"
            "- Структура: Город/Школа/Класс/MESH_ID/фотографии\n"
            "- Количество фото на ученика: ровно 3 штуки\n"
            "- Форматы фото: JPG, JPEG, PNG\n"
            "- Требование: на каждом фото должно быть одно лицо\n"
            "- MESH ID должен существовать в реестре МЭШ"
        )

        inst_content = ctk.CTkLabel(
            instructions_frame,
            text=instructions_text,
            font=(CTK_FONT_FAMILY, 14),
            text_color=TEXT_SECONDARY,
            justify="left"
        )
        inst_content.pack(anchor="w", padx=SPACE_LG, pady=(0, SPACE_LG))

    def create_action_buttons(self, parent):
        """Создать кнопки действий"""
        buttons_frame = ctk.CTkFrame(parent, fg_color="transparent")
        buttons_frame.pack(fill="x")

        # Кнопка обработки (изначально неактивна)
        self.process_button = ctk.CTkButton(
            buttons_frame,
            text="Загрузить и обработать",
            height=56,
            corner_radius=12,
            fg_color=ACCENT_PRIMARY,
            hover_color=ACCENT_HOVER,
            font=(CTK_FONT_FAMILY, 18, "bold"),
            command=self.process_zip_archive,
            state="disabled"
        )
        self.process_button.pack(side="left", expand=True, fill="x", padx=(0, SPACE_MD))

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

    def select_zip_file(self):
        """Открыть диалог выбора ZIP файла"""
        file_path = filedialog.askopenfilename(
            title="Выберите ZIP архив",
            filetypes=[
                ("ZIP архивы", "*.zip"),
                ("Все файлы", "*.*")
            ]
        )

        if file_path:
            self.selected_zip_path = file_path
            filename = os.path.basename(file_path)

            # Обновить UI
            self.file_status_label.configure(
                text=f"Выбран файл: {filename}",
                text_color=TEXT_PRIMARY
            )
            self.process_button.configure(state="normal")

    def process_zip_archive(self):
        """Обработать ZIP архив и зарегистрировать учеников"""
        if not self.selected_zip_path:
            messagebox.showerror("Ошибка", "Файл не выбран")
            return

        # Показать loading overlay
        self.loading_overlay.update_message("Обработка ZIP архива...\nЭто может занять несколько минут")
        self.loading_overlay.show()
        self.update_idletasks()

        try:
            # [OK] КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ: Перезагружаем модель перед обработкой
            # Это гарантирует что мы используем текущую модель из Settings, а не кешированную
            # (на случай если пользователь изменил модель после открытия экрана)
            current_model = settings.get("model_name", "buffalo_l")
            if self.model is None or (hasattr(self, '_loaded_model_name') and self._loaded_model_name != current_model):
                logger.info(f"Reloading model before ZIP processing: {current_model}")
                self._load_model()
            self._loaded_model_name = current_model

            # Обработка архива
            results = self.process_zip_file(self.selected_zip_path)

            # Скрыть loading
            self.loading_overlay.hide()

            # Показать результаты
            self.show_results_screen(results)

        except Exception as e:
            self.loading_overlay.hide()
            logger.error(f"Ошибка при обработке архива: {e}", exc_info=True)
            messagebox.showerror("Ошибка", f"Ошибка при обработке архива:\n{str(e)}")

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
            raise

    def process_zip_file(self, zip_path):
        """
        Обработать ZIP файл и извлечь данные учеников

        Args:
            zip_path: путь к ZIP архиву

        Returns:
            dict: результаты обработки
        """
        results = {
            "success": [],
            "errors": []
        }

        # Множество для отслеживания обработанных MESH ID в текущей сессии
        processed_mesh_ids = set()

        from mesh.mesh_integration import MeshRegistry
        from database.identity_db import IdentityDatabase
        from config.encryption_config import get_passphrase
        from pathlib import Path

        try:
            mesh_registry = MeshRegistry()
        except Exception as e:
            logger.error(f"Ошибка загрузки МЭШ реестра: {e}")
            raise ValueError(f"Не удалось загрузить МЭШ реестр: {e}")

        # Загрузить текущую БД
        db = IdentityDatabase()
        db_path = "data/identities.npz"
        passphrase = get_passphrase()

        # Попытаться загрузить существующую БД
        encrypted_path = Path(db_path).with_suffix('.npz.enc')
        if encrypted_path.exists():
            db.load(db_path, passphrase=passphrase)
        elif Path(db_path).exists():
            db.load(db_path, passphrase=passphrase)

        with zipfile.ZipFile(zip_path, 'r') as zf:
            # Найти все папки учеников
            student_folders = self.find_student_folders(zf)
            total = len(student_folders)

            logger.info(f"Найдено {total} папок учеников в архиве")

            for idx, (folder_path, mesh_id) in enumerate(student_folders, 1):
                # Обновить прогресс
                self.loading_overlay.update_message(
                    f"Обработка {idx}/{total}: {mesh_id}"
                )
                self.update_idletasks()

                try:
                    # ПРОВЕРКА ДУБЛИКАТА - ПЕРВЫМ ДЕЛОМ
                    if mesh_id in processed_mesh_ids:
                        results["errors"].append({
                            "mesh_id": mesh_id,
                            "error": "Дубликат в архиве - найдено несколько папок с этим MESH ID"
                        })
                        continue

                    # Отметить как обработанный СРАЗУ (независимо от успеха)
                    processed_mesh_ids.add(mesh_id)

                    # Валидация 1: Проверить MESH ID в реестре
                    is_valid, student_data = mesh_registry.validate_mesh_id(mesh_id)
                    if not is_valid:
                        results["errors"].append({
                            "mesh_id": mesh_id,
                            "error": "MESH ID не найден в реестре МЭШ"
                        })
                        continue

                    # Валидация 2: Проверить что ученик еще не зарегистрирован
                    if mesh_id in db.list_identities():
                        results["errors"].append({
                            "mesh_id": mesh_id,
                            "error": "Ученик уже зарегистрирован в системе"
                        })
                        continue

                    # Получить список фотографий в папке
                    photo_files = self.get_photo_files_in_folder(zf, folder_path)

                    # Валидация 3: Проверить количество фото
                    if len(photo_files) != 3:
                        if len(photo_files) < 3:
                            error_msg = f"Недостаточно фотографий ({len(photo_files)}/3)"
                        else:
                            error_msg = f"Слишком много фотографий ({len(photo_files)}/3, требуется ровно 3)"

                        results["errors"].append({
                            "mesh_id": mesh_id,
                            "error": error_msg
                        })
                        continue

                    # Взять первые 3 фото
                    selected_photos = photo_files[:3]

                    # Валидация 4: Проверить лица на каждом фото
                    valid_photos = []
                    photo_errors = []

                    for photo_path in selected_photos:
                        # Извлечь изображение из ZIP
                        image_data = zf.read(photo_path)
                        image = self.decode_image(image_data)

                        # Валидация лица
                        is_valid_photo, error_msg = self.validate_photo(image)

                        if is_valid_photo:
                            valid_photos.append(image)
                        else:
                            photo_name = os.path.basename(photo_path)
                            photo_errors.append(f"{photo_name}: {error_msg}")

                    # Проверить что все 3 фото валидны
                    if len(valid_photos) < 3:
                        # Собрать информацию об ошибках
                        if photo_errors:
                            error_details = "; ".join(photo_errors)
                            error_msg = f"Проблемы с фотографиями ({len(valid_photos)}/3 валидных) - {error_details}"
                        else:
                            error_msg = f"Недостаточно фотографий ({len(valid_photos)}/3)"

                        results["errors"].append({
                            "mesh_id": mesh_id,
                            "error": error_msg
                        })
                        continue

                    # Генерация эмбеддингов
                    embeddings = []
                    for photo in valid_photos:
                        faces = self.model.get(photo)
                        if len(faces) > 0:
                            # [OK] КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ: Используем тот же метод нормализации что и в build_database.py
                            # Нормализуем с float64 для точности, потом конвертируем в float32
                            # Это обеспечивает совместимость embeddings для matching
                            embedding = faces[0].embedding / np.linalg.norm(faces[0].embedding)
                            embeddings.append(embedding.astype(np.float32))
                        else:
                            results["errors"].append({
                                "mesh_id": mesh_id,
                                "error": "Не удалось извлечь эмбеддинг"
                            })
                            continue

                    if len(embeddings) < 3:
                        continue

                    # Подготовить метаданные
                    metadata = {
                        "full_name": student_data["full_name"],
                        "class_name": student_data["class_name"],
                        "mesh_id": mesh_id,
                        "registration_method": "zip",
                        "photos_count": 3
                    }

                    # Сохранить в базу данных
                    db.add_identity(mesh_id, embeddings, metadata)

                    # Успех
                    results["success"].append(mesh_id)
                    logger.info(f"[OK] Зарегистрирован: {mesh_id} - {student_data['full_name']}")

                except Exception as e:
                    logger.error(f"Ошибка обработки {mesh_id}: {e}", exc_info=True)
                    results["errors"].append({
                        "mesh_id": mesh_id,
                        "error": f"Непредвиденная ошибка: {str(e)}"
                    })

        # Сохранить БД
        if len(results["success"]) > 0:
            # [OK] КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ: ВСЕГДА обновляем model_name при добавлении пользователей
            # Это гарантирует, что база данных отражает текущую модель из настроек
            current_model = settings.get("model_name", "buffalo_l")
            db_model = db.get_database_model_name()

            logger.info(f"=== ZIP REGISTRATION: MODEL METADATA UPDATE ===")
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
            logger.info(f"==============================================")

            db.save(db_path, passphrase=passphrase)
            logger.info(f"[OK] База данных сохранена с {len(results['success'])} новыми учениками")
            logger.info(f"[OK] Saved with model: {current_model}")

        return results

    def find_student_folders(self, zipfile_obj):
        """Найти все папки учеников в ZIP архиве"""

        student_folders = []

        # Получить список всех файлов в архиве
        all_files = zipfile_obj.namelist()

        # Группировать файлы по папкам
        folders = {}
        for file_path in all_files:
            if file_path.endswith('/'):
                continue

            parent_folder = os.path.dirname(file_path)
            if parent_folder not in folders:
                folders[parent_folder] = []
            folders[parent_folder].append(file_path)

        # Найти папки которые содержат фотографии
        for folder_path, files in folders.items():
            has_images = any(
                f.lower().endswith(('.jpg', '.jpeg', '.png'))
                for f in files
            )

            if has_images:
                # Валидация структуры: Город/Школа/Класс/MESH_ID/
                path_parts = folder_path.split('/')

                # Проверяем что у нас минимум 4 уровня вложенности
                if len(path_parts) < 4:
                    logger.warning(f"Пропуск папки {folder_path}: недостаточная вложенность")
                    continue

                # MESH ID должен быть на последнем уровне (4-й уровень от корня)
                mesh_id = path_parts[-1]

                # Игнорировать системные папки macOS
                if '__MACOSX' in path_parts:
                    logger.debug(f"Пропуск служебной папки macOS: {folder_path}")
                    continue

                # Дополнительная проверка: MESH ID должен быть числовым (7-10 цифр)
                if not mesh_id.isdigit() or not (7 <= len(mesh_id) <= 10):
                    logger.warning(f"Пропуск папки {folder_path}: '{mesh_id}' не является валидным MESH ID")
                    continue

                student_folders.append((folder_path, mesh_id))
        # В файле gui/screens/zip_registration.py
        # В методе find_student_folders в самом конце перед return добавить:

        # logger.info(f"=== НАЙДЕННЫЕ ПАПКИ СТУДЕНТОВ ===")
        # for folder_path, mesh_id in student_folders:
        #     logger.info(f"  MESH ID: {mesh_id} | Путь: {folder_path}")
        # logger.info(f"=== ВСЕГО: {len(student_folders)} папок ===")

        return student_folders

        return student_folders

    def get_photo_files_in_folder(self, zipfile_obj, folder_path):
        """Получить список файлов фотографий в папке"""
        photo_files = []

        for file_path in zipfile_obj.namelist():
            # Проверить что файл в нужной папке
            if not file_path.startswith(folder_path + '/'):
                continue

            # Проверить расширение
            if file_path.lower().endswith(('.jpg', '.jpeg', '.png')):
                # Игнорировать скрытые файлы macOS и других систем
                filename = os.path.basename(file_path)
                if not filename.startswith('.') and not filename.startswith('._'):
                    photo_files.append(file_path)

        # Сортировать по имени файла
        photo_files.sort()

        return photo_files

    def decode_image(self, image_data):
        """Декодировать изображение из байтов"""
        # Преобразовать bytes в numpy array
        nparr = np.frombuffer(image_data, np.uint8)

        # Декодировать изображение
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        return image

    def validate_photo(self, image):
        """Проверить наличие лица на фотографии"""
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

    def show_results_screen(self, results):
        """Показать экран с результатами обработки"""
        success_count = len(results["success"])
        error_count = len(results["errors"])

        message = f"Обработка завершена!\n\n"
        message += f"[OK] Успешно зарегистрировано: {success_count}\n"
        message += f"[ERROR] Ошибок: {error_count}"

        if error_count > 0:
            message += "\n\nПодробности об ошибках:\n"
            for i, error in enumerate(results["errors"][:5], 1):
                message += f"{i}. {error['mesh_id']}: {error['error']}\n"

            if error_count > 5:
                message += f"... и еще {error_count - 5} ошибок"

        messagebox.showinfo("Результаты обработки", message)

        # Показать toast
        if success_count > 0:
            show_toast(self, f"[OK] Зарегистрировано {success_count} учеников", "success")

        # Вернуться к выбору метода регистрации
        self.after(1000, self.go_back)

    def go_back(self):
        """Вернуться к выбору метода регистрации"""
        self.main_window.show_screen("registration_method")

    def cleanup(self):
        """Очистка ресурсов при скрытии экрана"""
        # Сброс состояния
        self.selected_zip_path = None
        if self.file_status_label.winfo_exists():
            self.file_status_label.configure(
                text="Файл не выбран",
                text_color=TEXT_SECONDARY
            )
        if self.process_button.winfo_exists():
            self.process_button.configure(state="disabled")
