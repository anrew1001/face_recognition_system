#!/usr/bin/env python3
"""
MESH Registry CLI - Command Line Interface for Managing Student Registry
Phase 1: Foundation for Face Recognition System Integration

This CLI manages the МЭШ (Moscow Electronic School) student registry,
which will be used as the source of truth for mesh_id in Phase 2.
"""

import json
import os
import re
import csv
from datetime import datetime
from typing import Dict, List, Optional


# Constants
REGISTRY_FILE = "mesh_registry.json"
BACKUP_DIR = "data/backups"


class MeshRegistry:
    """Manages the MESH student registry with CRUD operations."""

    def __init__(self, registry_file: str = REGISTRY_FILE):
        self.registry_file = registry_file
        self.students: Dict[str, dict] = {}
        self.load_registry()

    def load_registry(self) -> bool:
        """Load the registry from JSON file."""
        try:
            if os.path.exists(self.registry_file):
                with open(self.registry_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.students = data.get('students', {})
                return True
            else:
                # Initialize empty registry
                self.students = {}
                self.save_registry()
                return True
        except json.JSONDecodeError as e:
            print(f"[ERROR] ОШИБКА: Файл реестра поврежден: {e}")
            return False
        except Exception as e:
            print(f"[ERROR] ОШИБКА при загрузке реестра: {e}")
            return False

    def save_registry(self) -> bool:
        """Save the registry to JSON file."""
        try:
            # Ensure directory exists
            os.makedirs(os.path.dirname(self.registry_file) if os.path.dirname(self.registry_file) else '.', exist_ok=True)

            data = {
                'last_updated': datetime.now().isoformat(),
                'total_students': len(self.students),
                'students': self.students
            }

            with open(self.registry_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

            return True
        except Exception as e:
            print(f"[ERROR] ОШИБКА при сохранении реестра: {e}")
            return False

    def validate_mesh_id(self, mesh_id: str) -> bool:
        """Validate MESH ID format (only digits, 7-10 characters)."""
        if not mesh_id:
            return False
        # MESH ID should be numeric and 7-10 digits
        return bool(re.match(r'^\d{7,10}$', mesh_id))

    def mesh_id_exists(self, mesh_id: str) -> bool:
        """Check if MESH ID already exists in registry."""
        return mesh_id in self.students

    def add_student(self, mesh_id: str, full_name: str, class_name: str, notes: str = "") -> bool:
        """Add a new student to the registry."""
        # Validate MESH ID format
        if not self.validate_mesh_id(mesh_id):
            print("[ERROR] ОШИБКА: MESH ID должен содержать только цифры (7-10 символов)")
            return False

        # Check if already exists
        if self.mesh_id_exists(mesh_id):
            print(f"[ERROR] ОШИБКА: Ученик с MESH ID {mesh_id} уже существует в реестре")
            return False

        # Validate name
        if not full_name or len(full_name.strip()) < 3:
            print("[ERROR] ОШИБКА: ФИО должно содержать минимум 3 символа")
            return False

        # Validate class
        if not class_name or len(class_name.strip()) < 1:
            print("[ERROR] ОШИБКА: Класс обязателен для заполнения")
            return False

        # Add student
        self.students[mesh_id] = {
            'mesh_id': mesh_id,
            'full_name': full_name.strip(),
            'class_name': class_name.strip(),
            'date_added': datetime.now().isoformat(),
            'notes': notes.strip()
        }

        if self.save_registry():
            print(f"[OK] УСПЕХ: Ученик {full_name} (MESH ID: {mesh_id}) добавлен в реестр")
            return True

        return False

    def get_student(self, mesh_id: str) -> Optional[dict]:
        """Get student information by MESH ID."""
        return self.students.get(mesh_id)

    def update_student(self, mesh_id: str, full_name: str = None, class_name: str = None, notes: str = None) -> bool:
        """Update student information."""
        if not self.mesh_id_exists(mesh_id):
            print(f"[ERROR] ОШИБКА: Ученик с MESH ID {mesh_id} не найден")
            return False

        student = self.students[mesh_id]

        if full_name is not None:
            if len(full_name.strip()) < 3:
                print("[ERROR] ОШИБКА: ФИО должно содержать минимум 3 символа")
                return False
            student['full_name'] = full_name.strip()

        if class_name is not None:
            if len(class_name.strip()) < 1:
                print("[ERROR] ОШИБКА: Класс обязателен для заполнения")
                return False
            student['class_name'] = class_name.strip()

        if notes is not None:
            student['notes'] = notes.strip()

        student['last_modified'] = datetime.now().isoformat()

        if self.save_registry():
            print(f"[OK] УСПЕХ: Данные ученика {student['full_name']} обновлены")
            return True

        return False

    def delete_student(self, mesh_id: str) -> bool:
        """Delete student from registry."""
        if not self.mesh_id_exists(mesh_id):
            print(f"[ERROR] ОШИБКА: Ученик с MESH ID {mesh_id} не найден")
            return False

        student = self.students[mesh_id]
        del self.students[mesh_id]

        if self.save_registry():
            print(f"[OK] УСПЕХ: Ученик {student['full_name']} удален из реестра")
            return True

        return False

    def get_all_students(self) -> List[dict]:
        """Get all students sorted by class and name."""
        students_list = list(self.students.values())
        return sorted(students_list, key=lambda x: (x['class_name'], x['full_name']))

    def import_from_csv(self, csv_file: str) -> tuple[int, int]:
        """Import students from CSV file. Returns (success_count, error_count)."""
        if not os.path.exists(csv_file):
            print(f"[ERROR] ОШИБКА: Файл {csv_file} не найден")
            return (0, 0)

        success_count = 0
        error_count = 0

        try:
            with open(csv_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)

                # Validate headers
                required_fields = {'mesh_id', 'full_name', 'class_name'}
                if not required_fields.issubset(set(reader.fieldnames or [])):
                    print(f"[ERROR] ОШИБКА: CSV должен содержать поля: mesh_id, full_name, class_name")
                    print(f"   Найдены поля: {', '.join(reader.fieldnames or [])}")
                    return (0, 0)

                for row_num, row in enumerate(reader, start=2):  # Start at 2 (1 is header)
                    mesh_id = row.get('mesh_id', '').strip()
                    full_name = row.get('full_name', '').strip()
                    class_name = row.get('class_name', '').strip()
                    notes = row.get('notes', '').strip()

                    if not mesh_id or not full_name or not class_name:
                        print(f"WARNING: Строка {row_num}: Пропущена (пустые обязательные поля)")
                        error_count += 1
                        continue

                    if not self.validate_mesh_id(mesh_id):
                        print(f"WARNING: Строка {row_num}: Неверный формат MESH ID: {mesh_id}")
                        error_count += 1
                        continue

                    if self.mesh_id_exists(mesh_id):
                        print(f"WARNING: Строка {row_num}: MESH ID {mesh_id} уже существует")
                        error_count += 1
                        continue

                    # Add student without printing success message for each
                    self.students[mesh_id] = {
                        'mesh_id': mesh_id,
                        'full_name': full_name,
                        'class_name': class_name,
                        'date_added': datetime.now().isoformat(),
                        'notes': notes
                    }
                    success_count += 1

                # Save once at the end
                if success_count > 0:
                    self.save_registry()

            return (success_count, error_count)

        except Exception as e:
            print(f"[ERROR] ОШИБКА при импорте: {e}")
            return (success_count, error_count)

    def export_to_csv(self, csv_file: str) -> bool:
        """Export all students to CSV file."""
        try:
            # Ensure directory exists
            os.makedirs(os.path.dirname(csv_file) if os.path.dirname(csv_file) else '.', exist_ok=True)

            students = self.get_all_students()

            with open(csv_file, 'w', encoding='utf-8', newline='') as f:
                if students:
                    fieldnames = ['mesh_id', 'full_name', 'class_name', 'date_added', 'notes']
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()

                    for student in students:
                        writer.writerow({
                            'mesh_id': student['mesh_id'],
                            'full_name': student['full_name'],
                            'class_name': student['class_name'],
                            'date_added': student.get('date_added', ''),
                            'notes': student.get('notes', '')
                        })

            return True
        except Exception as e:
            print(f"[ERROR] ОШИБКА при экспорте: {e}")
            return False

    def get_statistics(self) -> dict:
        """Get registry statistics."""
        students = self.get_all_students()

        # Count by class
        classes = {}
        for student in students:
            class_name = student['class_name']
            classes[class_name] = classes.get(class_name, 0) + 1

        return {
            'total_students': len(students),
            'total_classes': len(classes),
            'students_by_class': classes
        }


def print_separator(char='=', length=70):
    """Print a visual separator."""
    print(char * length)


def print_header(text: str):
    """Print a formatted header."""
    print_separator()
    print(f"  {text}")
    print_separator()


def print_student_info(student: dict, detailed: bool = True):
    """Print formatted student information."""
    print(f"\n  MESH ID:    {student['mesh_id']}")
    print(f"  ФИО:        {student['full_name']}")
    print(f"  Класс:      {student['class_name']}")

    if detailed:
        date_added = student.get('date_added', 'Н/Д')
        if date_added != 'Н/Д':
            try:
                dt = datetime.fromisoformat(date_added)
                date_added = dt.strftime('%d.%m.%Y %H:%M')
            except:
                pass

        print(f"  Добавлен:   {date_added}")

        if student.get('notes'):
            print(f"  Заметки:    {student['notes']}")


def view_all_students(registry: MeshRegistry):
    """Display all students in the registry."""
    print_header("ПРОСМОТР ВСЕХ УЧЕНИКОВ")

    students = registry.get_all_students()

    if not students:
        print("\n  Реестр пуст. Добавьте учеников для начала работы.\n")
        return

    print(f"\n  Всего учеников: {len(students)}\n")

    current_class = None
    for student in students:
        if current_class != student['class_name']:
            current_class = student['class_name']
            print(f"\n  {'-' * 68}")
            print(f"  КЛАСС: {current_class}")
            print(f"  {'-' * 68}")

        print(f"  {student['mesh_id']:12} | {student['full_name']}")

    print()


def add_new_student(registry: MeshRegistry):
    """Add a new student to the registry."""
    print_header("ДОБАВЛЕНИЕ НОВОГО УЧЕНИКА")

    print("\n  Введите данные ученика:\n")

    # Get MESH ID
    mesh_id = input("  MESH ID (7-10 цифр): ").strip()
    if not mesh_id:
        print("\n[ERROR] Отмена: MESH ID не может быть пустым\n")
        return

    # Get full name
    full_name = input("  ФИО: ").strip()
    if not full_name:
        print("\n[ERROR] Отмена: ФИО не может быть пустым\n")
        return

    # Get class
    class_name = input("  Класс (например, 9А): ").strip()
    if not class_name:
        print("\n[ERROR] Отмена: Класс не может быть пустым\n")
        return

    # Get notes (optional)
    notes = input("  Заметки (опционально): ").strip()

    # Confirm
    print("\n  Подтвердите добавление:")
    print_student_info({
        'mesh_id': mesh_id,
        'full_name': full_name,
        'class_name': class_name,
        'notes': notes
    }, detailed=False)

    confirm = input("\n  Добавить этого ученика? (да/нет): ").strip().lower()
    if confirm not in ['да', 'yes', 'y', 'д']:
        print("\n[ERROR] Добавление отменено\n")
        return

    print()
    registry.add_student(mesh_id, full_name, class_name, notes)
    print()


def find_student(registry: MeshRegistry):
    """Find and display student by MESH ID."""
    print_header("ПОИСК УЧЕНИКА ПО MESH ID")

    mesh_id = input("\n  Введите MESH ID: ").strip()

    if not mesh_id:
        print("\n[ERROR] MESH ID не может быть пустым\n")
        return

    student = registry.get_student(mesh_id)

    if not student:
        print(f"\n[ERROR] Ученик с MESH ID {mesh_id} не найден\n")
        return

    print("\n  НАЙДЕН:")
    print_student_info(student)
    print()


def update_student_info(registry: MeshRegistry):
    """Update student information."""
    print_header("ОБНОВЛЕНИЕ ДАННЫХ УЧЕНИКА")

    mesh_id = input("\n  Введите MESH ID ученика: ").strip()

    if not mesh_id:
        print("\n[ERROR] MESH ID не может быть пустым\n")
        return

    student = registry.get_student(mesh_id)

    if not student:
        print(f"\n[ERROR] Ученик с MESH ID {mesh_id} не найден\n")
        return

    print("\n  ТЕКУЩИЕ ДАННЫЕ:")
    print_student_info(student)

    print("\n  Введите новые данные (Enter = оставить без изменений):\n")

    new_name = input(f"  ФИО [{student['full_name']}]: ").strip()
    new_class = input(f"  Класс [{student['class_name']}]: ").strip()
    new_notes = input(f"  Заметки [{student.get('notes', '')}]: ").strip()

    # Build update dict
    updates = {}
    if new_name:
        updates['full_name'] = new_name
    if new_class:
        updates['class_name'] = new_class
    if new_notes or new_notes == '':  # Allow clearing notes
        updates['notes'] = new_notes

    if not updates:
        print("\nWARNING: Изменения не внесены\n")
        return

    # Confirm
    confirm = input("\n  Подтвердить изменения? (да/нет): ").strip().lower()
    if confirm not in ['да', 'yes', 'y', 'д']:
        print("\n[ERROR] Обновление отменено\n")
        return

    print()
    registry.update_student(
        mesh_id,
        full_name=updates.get('full_name'),
        class_name=updates.get('class_name'),
        notes=updates.get('notes')
    )
    print()


def delete_student(registry: MeshRegistry):
    """Delete student from registry."""
    print_header("WARNING: УДАЛЕНИЕ УЧЕНИКА ИЗ РЕЕСТРА")

    mesh_id = input("\n  Введите MESH ID ученика для удаления: ").strip()

    if not mesh_id:
        print("\n[ERROR] MESH ID не может быть пустым\n")
        return

    student = registry.get_student(mesh_id)

    if not student:
        print(f"\n[ERROR] Ученик с MESH ID {mesh_id} не найден\n")
        return

    print("\n  БУДЕТ УДАЛЕН:")
    print_student_info(student, detailed=False)

    print("\n  WARNING: ВНИМАНИЕ: Это действие нельзя отменить!")
    confirm = input("  Удалить этого ученика? (да/нет): ").strip().lower()

    if confirm not in ['да', 'yes', 'y', 'д']:
        print("\n[ERROR] Удаление отменено\n")
        return

    # Double confirmation
    confirm2 = input("  Вы уверены? Введите 'УДАЛИТЬ' для подтверждения: ").strip()

    if confirm2 != 'УДАЛИТЬ':
        print("\n[ERROR] Удаление отменено\n")
        return

    print()
    registry.delete_student(mesh_id)
    print()


def import_from_csv(registry: MeshRegistry):
    """Import students from CSV file."""
    print_header("ИМПОРТ ИЗ CSV ФАЙЛА")

    print("\n  Формат CSV файла:")
    print("  mesh_id,full_name,class_name,notes")
    print("  1234567,Иванов Иван Иванович,9А,Отличник\n")

    csv_file = input("  Путь к CSV файлу: ").strip()

    if not csv_file:
        print("\n[ERROR] Путь не может быть пустым\n")
        return

    print(f"\n  Импорт из {csv_file}...\n")

    success, errors = registry.import_from_csv(csv_file)

    print_separator('-')
    print(f"  [OK] Успешно импортировано: {success}")
    print(f"  [ERROR] Ошибок: {errors}")
    print_separator('-')
    print()


def export_to_csv(registry: MeshRegistry):
    """Export students to CSV file."""
    print_header("ЭКСПОРТ В CSV ФАЙЛ")

    students = registry.get_all_students()

    if not students:
        print("\n[ERROR] Реестр пуст. Нечего экспортировать.\n")
        return

    default_filename = f"mesh_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    csv_file = input(f"\n  Имя файла [{default_filename}]: ").strip()

    if not csv_file:
        csv_file = default_filename

    if not csv_file.endswith('.csv'):
        csv_file += '.csv'

    print(f"\n  Экспорт {len(students)} учеников в {csv_file}...")

    if registry.export_to_csv(csv_file):
        print(f"  [OK] УСПЕХ: Экспортировано {len(students)} учеников\n")
    else:
        print("\n")


def show_statistics(registry: MeshRegistry):
    """Display registry statistics."""
    print_header("СТАТИСТИКА РЕЕСТРА")

    stats = registry.get_statistics()

    print(f"\n  Всего учеников:  {stats['total_students']}")
    print(f"  Всего классов:   {stats['total_classes']}")

    if stats['students_by_class']:
        print(f"\n  {'-' * 68}")
        print("  РАСПРЕДЕЛЕНИЕ ПО КЛАССАМ:")
        print(f"  {'-' * 68}\n")

        # Sort classes naturally
        sorted_classes = sorted(stats['students_by_class'].items(),
                               key=lambda x: (int(''.join(filter(str.isdigit, x[0])) or '0'), x[0]))

        for class_name, count in sorted_classes:
            print(f"  {class_name:15} {count:3} учеников")

    print()


def print_main_menu():
    """Display the main menu."""
    print_separator('=')
    print("  МЭШ РЕГИСТР - Система Управления Учениками")
    print_separator('=')
    print()
    print("  1. Просмотр всех учеников")
    print("  2. Добавить нового ученика")
    print("  3. Найти ученика по MESH ID")
    print("  4. Обновить данные ученика")
    print("  5. Удалить ученика")
    print("  6. Импорт из CSV файла")
    print("  7. Экспорт в CSV файл")
    print("  8. Статистика")
    print("  0. Выход")
    print()
    print_separator('-')


def main():
    """Main application loop."""
    print("\n")
    print_header("МЭШ РЕГИСТР v1.0 - Phase 1")
    print("\n  Загрузка реестра...")

    registry = MeshRegistry()

    print(f"  [OK] Загружено учеников: {len(registry.students)}")
    print(f"   Файл: {registry.registry_file}\n")

    while True:
        print_main_menu()

        choice = input("  Выберите действие (0-8): ").strip()
        print()

        if choice == '1':
            view_all_students(registry)
        elif choice == '2':
            add_new_student(registry)
        elif choice == '3':
            find_student(registry)
        elif choice == '4':
            update_student_info(registry)
        elif choice == '5':
            delete_student(registry)
        elif choice == '6':
            import_from_csv(registry)
        elif choice == '7':
            export_to_csv(registry)
        elif choice == '8':
            show_statistics(registry)
        elif choice == '0':
            print_header("ВЫХОД ИЗ ПРОГРАММЫ")
            print("\n  Сохранение данных...")
            registry.save_registry()
            print("  [OK] Данные сохранены")
            print("  До свидания!\n")
            break
        else:
            print("[ERROR] Неверный выбор. Пожалуйста, выберите действие от 0 до 8.\n")

        input("  Нажмите Enter для продолжения...")
        print("\n" * 2)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n  WARNING: Программа прервана пользователем")
        print("  До свидания!\n")
    except Exception as e:
        print(f"\n\n  [ERROR] КРИТИЧЕСКАЯ ОШИБКА: {e}")
        print("  Пожалуйста, сообщите об этой ошибке разработчику.\n")