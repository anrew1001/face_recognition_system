import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from insightface.app import FaceAnalysis
from database import IdentityDatabase
from PIL import Image
import cv2
import numpy as np
from recognition.types import EmbeddingResult, FaceDetection
from config.encryption_config import get_passphrase


def build_from_known(known_dir: str, output_path: str, model_name: str = "buffalo_l"):
    known_path = Path(known_dir)
    # 1. Инициализация модели
    print(f"\n{'='*70}")
    print(f"  BUILDING DATABASE WITH MODEL: {model_name}")
    print(f"{'='*70}")
    print(f" Загрузка модели InsightFace: {model_name}")
    model = FaceAnalysis(name=model_name, allowed_modules=['detection', 'recognition'])
    model.prepare(ctx_id=-1, det_size=(640, 640))
    print(f"[OK] Модель {model_name} успешно загружена")

    # 2. Создать базу данных
    db = IdentityDatabase(max_embeddings_per_identity=5)

    # 3. [OK] ЗАГРУЗИТЬ СУЩЕСТВУЮЩУЮ БАЗУ (если есть)
    output_file = Path(output_path)
    encrypted_path = output_file.with_suffix(output_file.suffix + '.enc')

    # Получить пароль
    passphrase = os.getenv("FACE_DB_PASSPHRASE")
    if not passphrase:
        passphrase = get_passphrase()

    # Попытка загрузить существующую базу
    if encrypted_path.exists() or output_file.exists():
        try:
            db.load(output_path, passphrase=passphrase)
            existing_count = len(db.list_identities())
            print(f"[OK] Loaded existing database: {existing_count} identities")
            if existing_count > 0:
                print(f"  Existing people: {', '.join(db.list_identities().keys())}")
        except Exception as e:
            print(f"WARNING Could not load existing database: {e}")
            print(f"  Creating new database...")
    else:
        print("No existing database found, creating new one")

    # 4. Добавить НОВЫЕ записи из known/
    added_count = 0
    for person_dir in known_path.iterdir():
        if not person_dir.is_dir():
            continue

        # Читаем имя из файла метаданных (если существует)
        name_file = person_dir / "name.txt"
        if name_file.exists():
            try:
                with open(name_file, 'r', encoding='utf-8') as f:
                    name = f.read().strip()
                print(f"[OK] Found name file: {name}")
            except Exception as e:
                print(f"WARNING Could not read name file: {e}, using folder name")
                name = person_dir.name
        else:
            # Fallback: используем имя папки
            name = person_dir.name
            print(f"WARNING No name file found, using folder name: {name}")

        images = list(person_dir.glob("*.jpg")) + list(person_dir.glob("*.png"))

        if not images:
            continue

        # Collect embeddings for this person
        embeddings = []
        for img_path in images[:5]:
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            # InsightFace get() возвращает список лиц
            faces = model.get(img)
            if not faces:
                continue

            face = faces[0]  # Первое лицо

            # Normalize embedding
            emb = face.embedding / np.linalg.norm(face.embedding)
            embeddings.append(emb.astype(np.float32))

            added_count += 1
            print(f"[OK] Processed {name}: {img_path.name}")

        # Add person with all embeddings and metadata
        if embeddings:
            # Add metadata for simple registrations to make them consistent with MESH registrations
            metadata = {
                "name": name,
                "registration_method": "simple",
                "photos_count": len(embeddings)
            }
            db.add_identity(name, embeddings, metadata=metadata)
            print(f"[OK] Added identity '{name}' with {len(embeddings)} embeddings")

    # 5. Статистика
    final_count = len(db.list_identities())
    print(f"\n{'='*60}")
    print(f"DATABASE SUMMARY")
    print(f"{'='*60}")
    print(f"Photos processed: {added_count}")
    print(f"Total identities: {final_count}")
    if final_count > 0:
        print(f"People in database:")
        for name, count in db.list_identities().items():
            print(f"  - {name}: {count} embedding(s)")
    print(f"{'='*60}\n")

    # 5.5. Установить глобальные метаданные
    from datetime import datetime
    print(f"\n{'='*70}")
    print(f"  SETTING DATABASE METADATA")
    print(f"{'='*70}")
    db.set_global_metadata("model_name", model_name)
    db.set_global_metadata("created_at", datetime.now().isoformat())
    db.set_global_metadata("total_identities", str(final_count))
    print(f"[OK] Установлена модель БД: {model_name}")
    print(f"[OK] Дата создания: {datetime.now().isoformat()}")
    print(f"[OK] Всего идентификаторов: {final_count}")
    print(f"{'='*70}")

    # 6. Сохранить
    print(f"\n{'='*70}")
    print(f"  SAVING DATABASE")
    print(f"{'='*70}")
    if passphrase:
        db.save(output_path, passphrase=passphrase)
        encrypted_path = Path(output_path).with_suffix(Path(output_path).suffix + '.enc')
        print(f"[OK] Encrypted database saved: {encrypted_path}")
        print(f"  Model in database: {model_name}")
    else:
        db.save(output_path)
        print(f"[OK] Unencrypted database saved: {output_path}")
        print(f"  Model in database: {model_name}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Построение базы данных лиц из фотографий')
    parser.add_argument('--model', type=str, default='buffalo_l',
                       choices=['buffalo_sc', 'buffalo_s', 'buffalo_l'],
                       help='Модель InsightFace для использования (по умолчанию: buffalo_l)')
    args = parser.parse_args()

    script_dir = Path(__file__).parent.parent  # корень проекта
    known_dir = script_dir / "known"
    output_path = script_dir / "data" / "identities.npz"
    build_from_known(str(known_dir), str(output_path), model_name=args.model)