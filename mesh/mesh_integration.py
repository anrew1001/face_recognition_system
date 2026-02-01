"""
МЭШ (Московская Электронная Школа) интеграция для системы распознавания лиц.
Обеспечивает валидацию MESH ID и получение данных учеников из реестра.
"""

import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional

logger = logging.getLogger(__name__)


class MeshRegistry:
    """
    Интерфейс для работы с МЭШ реестром.

    Предоставляет методы для валидации MESH ID, получения информации об учениках
    и поиска по базе данных реестра.

    Attributes:
        registry_path: Путь к файлу mesh_registry.json
        data: Загруженные данные из реестра
    """

    def __init__(self, registry_path: str = "mesh_registry.json"):
        """
        Инициализация интерфейса к МЭШ реестру.

        Args:
            registry_path: Путь к файлу mesh_registry.json

        Raises:
            FileNotFoundError: Если файл реестра не найден
            ValueError: Если файл реестра имеет некорректный формат
        """
        self.registry_path = Path(registry_path)
        self.data: Dict = {}
        self._load_registry()

    def _load_registry(self) -> None:
        """
        Загрузить данные из mesh_registry.json.

        Raises:
            FileNotFoundError: Если файл реестра не найден
            ValueError: Если JSON некорректен
        """
        if not self.registry_path.exists():
            raise FileNotFoundError(
                f"МЭШ реестр не найден: {self.registry_path}\n"
                "Запустите mesh_cli.py для создания реестра."
            )

        try:
            with open(self.registry_path, 'r', encoding='utf-8') as f:
                self.data = json.load(f)

            # Валидация структуры
            if "students" not in self.data:
                raise ValueError("Файл реестра не содержит поле 'students'")

            student_count = len(self.data.get("students", {}))
            logger.info(
                f"МЭШ реестр загружен: {student_count} учеников из {self.registry_path}"
            )

        except json.JSONDecodeError as e:
            raise ValueError(f"Ошибка парсинга JSON реестра: {e}")
        except Exception as e:
            raise ValueError(f"Ошибка загрузки реестра: {e}")

    def reload(self) -> None:
        """
        Перезагрузить данные из файла реестра.

        Полезно если файл был изменен внешней программой (mesh_cli.py).
        """
        self._load_registry()
        logger.info("МЭШ реестр перезагружен")

    def validate_mesh_id(self, mesh_id: str) -> Tuple[bool, Optional[Dict]]:
        """
        Проверить существование MESH ID в реестре.

        Args:
            mesh_id: MESH ID для проверки

        Returns:
            tuple: (is_valid, student_data или None)
                - is_valid: True если ID найден в реестре
                - student_data: словарь с данными ученика или None если не найден

        Examples:
            >>> is_valid, student = mesh_registry.validate_mesh_id("1234567")
            >>> if is_valid:
            ...     print(f"Найден: {student['full_name']}")
            ... else:
            ...     print("MESH ID не найден")
        """
        if not mesh_id or not isinstance(mesh_id, str):
            return False, None

        mesh_id = mesh_id.strip()

        if mesh_id in self.data.get("students", {}):
            student_data = self.data["students"][mesh_id].copy()
            return True, student_data

        return False, None

    def get_student_info(self, mesh_id: str) -> Optional[Dict]:
        """
        Получить информацию об ученике по MESH ID.

        Args:
            mesh_id: MESH ID ученика

        Returns:
            Словарь с данными ученика или None если не найден

        Examples:
            >>> student = mesh_registry.get_student_info("1234567")
            >>> if student:
            ...     print(student['full_name'])  # "Иванов Иван Иванович"
        """
        is_valid, student_data = self.validate_mesh_id(mesh_id)
        if is_valid:
            return student_data
        return None

    def get_all_students(self) -> Dict[str, Dict]:
        """
        Получить словарь всех учеников.

        Returns:
            Словарь {mesh_id: student_data}

        Examples:
            >>> all_students = mesh_registry.get_all_students()
            >>> for mesh_id, student in all_students.items():
            ...     print(f"{mesh_id}: {student['full_name']}")
        """
        return self.data.get("students", {}).copy()

    def get_students_list(self) -> List[Dict]:
        """
        Получить список всех учеников с их MESH ID.

        Returns:
            Список словарей с данными учеников (включая mesh_id)

        Examples:
            >>> students = mesh_registry.get_students_list()
            >>> for student in students:
            ...     print(f"{student['mesh_id']}: {student['full_name']}")
        """
        students = self.data.get("students", {})
        students_list = []

        for mesh_id, student_data in students.items():
            student = student_data.copy()
            # Убедимся что mesh_id присутствует в данных
            if 'mesh_id' not in student:
                student['mesh_id'] = mesh_id
            students_list.append(student)

        # Сортировка по классу и имени
        students_list.sort(key=lambda x: (x.get('class_name', ''), x.get('full_name', '')))

        return students_list

    def search_students(self, query: str) -> List[Dict]:
        """
        Поиск учеников по имени или классу.

        Args:
            query: Поисковый запрос (часть имени или класса)

        Returns:
            Список найденных учеников с их MESH ID

        Examples:
            >>> results = mesh_registry.search_students("Иван")
            >>> for student in results:
            ...     print(f"{student['mesh_id']}: {student['full_name']}")

            >>> results = mesh_registry.search_students("10А")
            >>> # Найдет всех учеников из класса 10А
        """
        if not query:
            return []

        results = []
        query_lower = query.lower()

        for mesh_id, student in self.data.get("students", {}).items():
            # Поиск в полном имени
            if query_lower in student.get("full_name", "").lower():
                student_copy = student.copy()
                if 'mesh_id' not in student_copy:
                    student_copy['mesh_id'] = mesh_id
                results.append(student_copy)
                continue

            # Поиск в классе
            if query_lower in student.get("class_name", "").lower():
                student_copy = student.copy()
                if 'mesh_id' not in student_copy:
                    student_copy['mesh_id'] = mesh_id
                results.append(student_copy)
                continue

            # Поиск по самому MESH ID
            if query_lower in mesh_id.lower():
                student_copy = student.copy()
                if 'mesh_id' not in student_copy:
                    student_copy['mesh_id'] = mesh_id
                results.append(student_copy)

        # Сортировка результатов
        results.sort(key=lambda x: (x.get('class_name', ''), x.get('full_name', '')))

        return results

    def get_students_by_class(self, class_name: str) -> List[Dict]:
        """
        Получить всех учеников из указанного класса.

        Args:
            class_name: Название класса (например "10А")

        Returns:
            Список учеников из этого класса

        Examples:
            >>> students = mesh_registry.get_students_by_class("10А")
            >>> for student in students:
            ...     print(student['full_name'])
        """
        results = []

        for mesh_id, student in self.data.get("students", {}).items():
            if student.get("class_name", "").lower() == class_name.lower():
                student_copy = student.copy()
                if 'mesh_id' not in student_copy:
                    student_copy['mesh_id'] = mesh_id
                results.append(student_copy)

        # Сортировка по имени
        results.sort(key=lambda x: x.get('full_name', ''))

        return results

    def get_statistics(self) -> Dict:
        """
        Получить статистику реестра.

        Returns:
            Словарь со статистикой:
                - total_students: общее количество учеников
                - total_classes: количество классов
                - students_by_class: распределение по классам

        Examples:
            >>> stats = mesh_registry.get_statistics()
            >>> print(f"Всего учеников: {stats['total_students']}")
            >>> print(f"Классов: {stats['total_classes']}")
        """
        students = self.data.get("students", {})

        # Подсчет по классам
        classes = {}
        for student in students.values():
            class_name = student.get("class_name", "Неизвестно")
            classes[class_name] = classes.get(class_name, 0) + 1

        return {
            'total_students': len(students),
            'total_classes': len(classes),
            'students_by_class': classes,
            'last_updated': self.data.get('last_updated', 'Неизвестно')
        }


# Глобальный экземпляр для использования во всем приложении
# Инициализируется при первом импорте модуля
try:
    mesh_registry = MeshRegistry()
except FileNotFoundError as e:
    logger.warning(f"МЭШ реестр не найден: {e}")
    logger.warning("Запустите mesh_cli.py для создания реестра")
    # Создаем фиктивный объект чтобы избежать ImportError
    mesh_registry = None
except Exception as e:
    logger.error(f"Ошибка инициализации МЭШ реестра: {e}")
    mesh_registry = None