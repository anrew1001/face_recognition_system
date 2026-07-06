#!/usr/bin/env python3
"""
Регенерация embeddings для существующей БД с новой моделью
Требуются оригинальные фотографии пользователей!
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from insightface.app import FaceAnalysis
from database import IdentityDatabase
from config.encryption_config import get_passphrase
import cv2
import numpy as np

def regenerate_embeddings(photos_dir: str, model_name: str = "buffalo_s"):
    """
    Регенерирует embeddings из папки с фотографиями.

    Структура photos_dir:
    photos/
        андрей/
            photo1.jpg
            photo2.jpg
            photo3.jpg
        3456789/  # MESH ID
            photo1.jpg
            ...
    """
    photos_path = Path(photos_dir)

    # Загрузить модель
    print(f"Загрузка модели {model_name}...")
    model = FaceAnalysis(allowed_modules=['detection', 'recognition'])
    model.prepare(ctx_id=-1, det_size=(640, 640))
    print(f"[OK] Модель загружена")

    # Загрузить существующую БД (для метаданных)
    db = IdentityDatabase()
    db_path = "data/identities.npz"
    passphrase = get_passphrase()

    try:
        db.load(db_path, passphrase=passphrase)
        print(f"[OK] Загружена существующая БД: {len(db.list_identities())} идентичностей")
    except:
        print("WARNING БД не найдена, создается новая")

    # Создать новую БД для регенерированных embeddings
    new_db = IdentityDatabase()

    # Обработать каждого пользователя
    for user_dir in photos_path.iterdir():
        if not user_dir.is_dir():
            continue

        name = user_dir.name
        photos = list(user_dir.glob("*.jpg")) + list(user_dir.glob("*.png"))

        if not photos:
            print(f"WARNING Нет фото для {name}")
            continue

        print(f"\n Обработка: {name}")
        embeddings = []

        for photo_path in photos[:5]:  # Максимум 5 фото
            img = cv2.imread(str(photo_path))
            if img is None:
                continue

            faces = model.get(img)
            if not faces:
                print(f"  WARNING Лицо не найдено: {photo_path.name}")
                continue

            face = faces[0]
            emb = face.embedding / np.linalg.norm(face.embedding)
            embeddings.append(emb.astype(np.float32))
            print(f"  [OK] {photo_path.name}")

        if embeddings:
            # Получить старые metadata если есть
            old_metadata = db.get_metadata(name)

            # Создать новые metadata
            metadata = old_metadata if old_metadata else {
                "name": name,
                "registration_method": "regenerated",
                "photos_count": len(embeddings)
            }

            new_db.add_identity(name, embeddings, metadata)
            print(f"  [OK] Добавлено {len(embeddings)} embeddings")

    # Сохранить новую БД
    new_db.save(db_path, passphrase=passphrase)
    print(f"\n[OK] БД сохранена: {len(new_db.list_identities())} пользователей")
    print(f"   Модель: {model_name}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("photos_dir", help="Папка с фотографиями (photos/)")
    parser.add_argument("--model", default="buffalo_s", help="Модель (buffalo_sc/buffalo_s/buffalo_l)")

    args = parser.parse_args()
    regenerate_embeddings(args.photos_dir, args.model)
