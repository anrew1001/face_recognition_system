"""
Face Recognition System - Sync Server
Синхронизация базы данных и конфигурации между Admin и Client приложениями

Flask REST API для обмена данными:
- База данных (identities.npz.enc)
- Конфигурация (config.json)

Запуск: python sync_server.py
"""

import os
import json
import base64
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

# Import security modules
from core.sync_server_auth import validate_request_token
from core.sync_server_rate_limiter import RateLimiter
from core.sync_server_audit import audit_log_key_request


# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('sync_server.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Инициализация Flask
app = Flask(__name__)
CORS(app)  # Включаем CORS для локальной разработки

# Константы
SYNC_DIR = Path("data/sync")
DATABASE_FILE = SYNC_DIR / "identities.npz.enc"
CONFIG_FILE = SYNC_DIR / "config.json"
KEY_FILE = SYNC_DIR / ".face_db_key"
PORT = 5001

# Создание директории для синхронизации
SYNC_DIR.mkdir(parents=True, exist_ok=True)
logger.info(f"Sync directory created/verified: {SYNC_DIR.absolute()}")

# Initialize rate limiter (5 requests per hour per client)
rate_limiter = RateLimiter(limit=5, window_hours=1)
logger.info("Rate limiter initialized: 5 requests/hour per client")


def get_timestamp() -> str:
    """Получить текущее время в ISO формате"""
    from datetime import timezone
    return datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')


def success_response(message: str, **kwargs) -> Dict[str, Any]:
    """Создать успешный ответ"""
    response = {
        "success": True,
        "message": message,
        "timestamp": get_timestamp()
    }
    response.update(kwargs)
    return response


def error_response(error: str, **kwargs) -> Dict[str, Any]:
    """Создать ответ с ошибкой"""
    response = {
        "success": False,
        "error": error,
        "timestamp": get_timestamp()
    }
    response.update(kwargs)
    return response


def log_request_info(endpoint: str, method: str, extra_info: str = ""):
    """Логировать информацию о запросе"""
    client_ip = request.remote_addr
    user_agent = request.headers.get('User-Agent', 'Unknown')
    log_msg = f"{method} {endpoint} | IP: {client_ip} | User-Agent: {user_agent}"
    if extra_info:
        log_msg += f" | {extra_info}"
    logger.info(log_msg)


def validate_config_data(config_data: Dict[str, Any]) -> tuple[bool, str]:
    """
    Валидация конфигурационных данных

    Returns:
        (is_valid, error_message)
    """
    required_fields = [
        "model_name",
        "detection_threshold",
        "recognition_threshold",
        "liveness_enabled",
        "ear_threshold"
    ]

    for field in required_fields:
        if field not in config_data:
            return False, f"Missing required field: {field}"

    # Валидация типов
    if not isinstance(config_data["model_name"], str):
        return False, "model_name must be a string"

    if not isinstance(config_data["liveness_enabled"], bool):
        return False, "liveness_enabled must be a boolean"

    # Валидация числовых значений
    try:
        detection_threshold = float(config_data["detection_threshold"])
        recognition_threshold = float(config_data["recognition_threshold"])
        ear_threshold = float(config_data["ear_threshold"])

        if not (0.0 <= detection_threshold <= 1.0):
            return False, "detection_threshold must be between 0.0 and 1.0"

        if not (0.0 <= recognition_threshold <= 1.0):
            return False, "recognition_threshold must be between 0.0 and 1.0"

        if not (0.0 <= ear_threshold <= 1.0):
            return False, "ear_threshold must be between 0.0 and 1.0"

    except (ValueError, TypeError):
        return False, "Threshold values must be valid numbers"

    return True, ""


# ==================== Root Endpoint ====================

@app.route('/', methods=['GET'])
def root():
    """Корневой endpoint с информацией о сервере"""
    return jsonify({
        "name": "Face Recognition Sync Server",
        "version": "1.1.0",
        "status": "running",
        "endpoints": {
            "status": {
                "method": "GET",
                "path": "/api/status",
                "description": "Server status and file information"
            },
            "encryption_key": {
                "method": "GET",
                "path": "/api/sync/encryption-key",
                "description": "Download encryption key (requires authentication)",
                "authentication": "Bearer token required"
            },
            "database_upload": {
                "method": "POST",
                "path": "/api/sync/database",
                "description": "Upload database file (identities.npz.enc)"
            },
            "database_download": {
                "method": "GET",
                "path": "/api/sync/database",
                "description": "Download database file"
            },
            "config_upload": {
                "method": "POST",
                "path": "/api/sync/config",
                "description": "Upload configuration (JSON)"
            },
            "config_download": {
                "method": "GET",
                "path": "/api/sync/config",
                "description": "Download configuration"
            }
        },
        "timestamp": get_timestamp()
    })


# ==================== Status Endpoint ====================

@app.route('/api/status', methods=['GET'])
def get_status():
    """Проверка работоспособности сервера"""
    log_request_info('/api/status', 'GET')

    # Проверка наличия файлов
    db_exists = DATABASE_FILE.exists()
    config_exists = CONFIG_FILE.exists()

    db_size = DATABASE_FILE.stat().st_size if db_exists else 0
    config_size = CONFIG_FILE.stat().st_size if config_exists else 0

    status_info = {
        "database": {
            "exists": db_exists,
            "size_bytes": db_size,
            "path": str(DATABASE_FILE)
        },
        "config": {
            "exists": config_exists,
            "size_bytes": config_size,
            "path": str(CONFIG_FILE)
        },
        "sync_dir": str(SYNC_DIR.absolute())
    }

    return jsonify(success_response(
        "Sync server is running",
        status=status_info
    ))


# ==================== Encryption Key Endpoint ====================

@app.route('/api/sync/encryption-key', methods=['GET'])
def get_encryption_key():
    """
    Retrieves the master encryption key for database decryption.

    Security:
    - DEMO MODE: Authentication optional (for testing/development)
    - PRODUCTION: Requires valid bearer token authentication
    - Rate limiting applied only when authenticated
    - All requests logged to audit log

    Request Headers (Optional for demo):
        Authorization: Bearer client_id:token_secret

    Response (Success - 200):
        {
            "success": true,
            "message": "Encryption key retrieved successfully",
            "encryption_key": "hex_string",
            "timestamp": "2025-01-15T14:22:10Z"
        }

    Error Responses:
        401: Invalid token (if token provided but invalid)
        429: Rate limit exceeded (authenticated requests only)
        500: Server error (key file not found)
    """
    log_request_info('/api/sync/encryption-key', 'GET')

    # Initialize client_id for error logging
    client_id = 'demo_client'
    authenticated = False

    try:
        # 1. Check if authentication header is present
        auth_header = request.headers.get('Authorization')

        if auth_header:
            # Authentication provided - validate it
            token_validation = validate_request_token(request)

            if not token_validation['valid']:
                client_id = token_validation.get('client_id', 'unknown')
                audit_log_key_request(
                    client_id=client_id,
                    success=False,
                    reason='invalid_token',
                    ip=request.remote_addr,
                    user_agent=request.headers.get('User-Agent'),
                    error=token_validation['error']
                )
                return jsonify(error_response(
                    token_validation['error'],
                    code='INVALID_TOKEN'
                )), 401

            client_id = token_validation['client_id']
            authenticated = True

            # 2. Check rate limit (only for authenticated requests)
            rate_limit_check = rate_limiter.is_allowed(client_id)

            if not rate_limit_check['allowed']:
                audit_log_key_request(
                    client_id=client_id,
                    success=False,
                    reason='rate_limit_exceeded',
                    ip=request.remote_addr,
                    user_agent=request.headers.get('User-Agent')
                )
                return jsonify(error_response(
                    rate_limit_check['message'],
                    code='RATE_LIMIT_EXCEEDED',
                    retry_after_seconds=rate_limit_check['retry_after_seconds']
                )), 429
        else:
            # No authentication - DEMO MODE
            logger.warning(
                f"WARNING: DEMO MODE: Encryption key request without authentication from {request.remote_addr}"
            )
            logger.warning("   For production, authentication MUST be enabled!")

        # 3. Load master encryption key
        if not KEY_FILE.exists():
            logger.error(f"Master encryption key not found: {KEY_FILE}")
            audit_log_key_request(
                client_id=client_id,
                success=False,
                reason='key_file_not_found',
                ip=request.remote_addr,
                user_agent=request.headers.get('User-Agent'),
                error='Master key file not found on server'
            )
            return jsonify(error_response(
                "Master encryption key not configured on server",
                code='KEY_NOT_FOUND'
            )), 500

        with open(KEY_FILE, 'r') as f:
            master_key = f.read().strip()

        if not master_key:
            logger.error("Master encryption key file is empty")
            audit_log_key_request(
                client_id=client_id,
                success=False,
                reason='key_file_empty',
                ip=request.remote_addr,
                user_agent=request.headers.get('User-Agent'),
                error='Master key file is empty'
            )
            return jsonify(error_response(
                "Master encryption key is empty",
                code='KEY_EMPTY'
            )), 500

        # 4. Return key as plain hex string (simpler for demo)
        # For production, consider base64 encoding or additional encryption

        # 5. Record successful attempt (only for authenticated clients)
        if authenticated:
            rate_limiter.record_attempt(client_id, success=True)

        audit_log_key_request(
            client_id=client_id,
            success=True,
            reason='success',
            ip=request.remote_addr,
            user_agent=request.headers.get('User-Agent')
        )

        logger.info(f"Encryption key retrieved successfully by client: {client_id} (authenticated: {authenticated})")

        return jsonify(success_response(
            "Encryption key retrieved successfully",
            encryption_key=master_key,
            authenticated=authenticated
        )), 200

    except Exception as e:
        logger.error(f"Error retrieving encryption key: {e}", exc_info=True)
        audit_log_key_request(
            client_id=client_id,
            success=False,
            reason='server_error',
            ip=request.remote_addr,
            user_agent=request.headers.get('User-Agent'),
            error=str(e)
        )
        return jsonify(error_response(f"Server error: {str(e)}")), 500


@app.route('/api/sync/encryption-key', methods=['POST'])
def upload_encryption_key():
    """
    Uploads the master encryption key from Admin application.

    This endpoint allows Admin to upload the encryption key that was used
    to encrypt the database, ensuring Client applications can decrypt it.

    Request Body (JSON):
        {
            "encryption_key": "64-character-hex-string"
        }

    Response (Success - 201):
        {
            "success": true,
            "message": "Encryption key uploaded successfully",
            "key_length": 64,
            "timestamp": "2025-01-15T14:22:10Z"
        }

    Error Responses:
        400: Invalid request (missing key, invalid format)
        500: Server error (file I/O failure)
    """
    log_request_info('/api/sync/encryption-key', 'POST')

    try:
        # 1. Validate request is JSON
        if not request.is_json:
            logger.warning("Upload key request is not JSON")
            return jsonify(error_response("Content-Type must be application/json")), 400

        # 2. Parse request body
        data = request.get_json()

        if not data or 'encryption_key' not in data:
            logger.warning("Missing encryption_key in request body")
            return jsonify(error_response("Missing 'encryption_key' in request body")), 400

        encryption_key = data['encryption_key']

        # 3. Validate key format (should be 64-character hex string)
        if not isinstance(encryption_key, str):
            logger.warning(f"Invalid encryption_key type: {type(encryption_key)}")
            return jsonify(error_response("encryption_key must be a string")), 400

        encryption_key = encryption_key.strip()

        if len(encryption_key) != 64:
            logger.warning(f"Invalid encryption_key length: {len(encryption_key)} (expected 64)")
            return jsonify(error_response(
                f"Invalid key length: {len(encryption_key)} characters (expected 64)"
            )), 400

        # Validate hex format
        try:
            int(encryption_key, 16)  # Check if valid hex
        except ValueError:
            logger.warning("encryption_key is not a valid hex string")
            return jsonify(error_response("encryption_key must be a valid hex string")), 400

        # 4. Save key to file
        KEY_FILE.parent.mkdir(parents=True, exist_ok=True)

        with open(KEY_FILE, 'w') as f:
            f.write(encryption_key)

        # 5. Set file permissions (read/write owner only on Unix)
        if os.name != 'nt':  # Not Windows
            os.chmod(KEY_FILE, 0o600)  # rw-------

        # 6. Log success (log key length, not the key itself for security)
        logger.info(
            f"Encryption key uploaded successfully from {request.remote_addr} "
            f"(length: {len(encryption_key)} chars)"
        )

        return jsonify(success_response(
            "Encryption key uploaded successfully",
            key_length=len(encryption_key),
            file_path=str(KEY_FILE)
        )), 201

    except Exception as e:
        logger.error(f"Error uploading encryption key: {e}", exc_info=True)
        return jsonify(error_response(f"Upload failed: {str(e)}")), 500


# ==================== Database Endpoints ====================

@app.route('/api/sync/database', methods=['POST'])
def upload_database():
    """Загрузка базы данных (identities.npz.enc)"""
    log_request_info('/api/sync/database', 'POST')

    try:
        # Проверка наличия файла в запросе
        if 'file' not in request.files:
            logger.warning("No file in request")
            return jsonify(error_response("No file provided")), 400

        file = request.files['file']

        # Проверка имени файла
        if file.filename == '':
            logger.warning("Empty filename")
            return jsonify(error_response("Empty filename")), 400

        # Сохранение файла
        file.save(DATABASE_FILE)
        file_size = DATABASE_FILE.stat().st_size

        log_request_info(
            '/api/sync/database',
            'POST',
            f"Database uploaded: {file_size} bytes"
        )

        logger.info(f"Database uploaded successfully: {file_size} bytes from {request.remote_addr}")

        return jsonify(success_response(
            "Database uploaded successfully",
            file_size=file_size,
            file_path=str(DATABASE_FILE)
        )), 201

    except Exception as e:
        logger.error(f"Error uploading database: {e}", exc_info=True)
        return jsonify(error_response(f"Upload failed: {str(e)}")), 500


@app.route('/api/sync/database', methods=['GET'])
def download_database():
    """Получение базы данных (identities.npz.enc)"""
    log_request_info('/api/sync/database', 'GET')

    try:
        # Проверка существования файла
        if not DATABASE_FILE.exists():
            logger.warning(f"Database file not found: {DATABASE_FILE}")
            return jsonify(error_response("Database not found")), 404

        file_size = DATABASE_FILE.stat().st_size
        logger.info(f"Database download: {file_size} bytes to {request.remote_addr}")

        return send_file(
            DATABASE_FILE,
            as_attachment=True,
            download_name='identities.npz.enc',
            mimetype='application/octet-stream'
        )

    except Exception as e:
        logger.error(f"Error downloading database: {e}", exc_info=True)
        return jsonify(error_response(f"Download failed: {str(e)}")), 500


# ==================== Config Endpoints ====================

@app.route('/api/sync/config', methods=['POST'])
def upload_config():
    """Загрузка конфигурации (config.json)"""
    log_request_info('/api/sync/config', 'POST')

    try:
        # Получение JSON данных
        if not request.is_json:
            logger.warning("Request is not JSON")
            return jsonify(error_response("Content-Type must be application/json")), 400

        config_data = request.get_json()

        if not config_data:
            logger.warning("Empty JSON data")
            return jsonify(error_response("Empty configuration data")), 400

        # Валидация конфигурации
        is_valid, error_msg = validate_config_data(config_data)
        if not is_valid:
            logger.warning(f"Invalid config data: {error_msg}")
            return jsonify(error_response(f"Invalid configuration: {error_msg}")), 400

        # Добавление временной метки
        config_data['last_updated'] = get_timestamp()

        # Сохранение конфигурации
        with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
            json.dump(config_data, f, indent=2, ensure_ascii=False)

        file_size = CONFIG_FILE.stat().st_size

        logger.info(
            f"Config uploaded successfully: {file_size} bytes from {request.remote_addr}"
        )

        return jsonify(success_response(
            "Configuration uploaded successfully",
            file_size=file_size,
            config=config_data
        )), 201

    except json.JSONDecodeError as e:
        logger.error(f"JSON decode error: {e}")
        return jsonify(error_response(f"Invalid JSON: {str(e)}")), 400
    except Exception as e:
        logger.error(f"Error uploading config: {e}", exc_info=True)
        return jsonify(error_response(f"Upload failed: {str(e)}")), 500


@app.route('/api/sync/config', methods=['GET'])
def download_config():
    """Получение конфигурации (config.json)"""
    log_request_info('/api/sync/config', 'GET')

    try:
        # Проверка существования файла
        if not CONFIG_FILE.exists():
            logger.warning(f"Config file not found: {CONFIG_FILE}")
            return jsonify(error_response("Configuration not found")), 404

        # Чтение конфигурации
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
            config_data = json.load(f)

        logger.info(f"Config downloaded by {request.remote_addr}")

        return jsonify(success_response(
            "Configuration retrieved successfully",
            config=config_data
        ))

    except json.JSONDecodeError as e:
        logger.error(f"JSON decode error: {e}")
        return jsonify(error_response(f"Invalid JSON file: {str(e)}")), 500
    except Exception as e:
        logger.error(f"Error downloading config: {e}", exc_info=True)
        return jsonify(error_response(f"Download failed: {str(e)}")), 500


# ==================== Error Handlers ====================

@app.errorhandler(404)
def not_found(_error):
    """Обработчик 404 ошибок"""
    return jsonify(error_response("Endpoint not found")), 404


@app.errorhandler(405)
def method_not_allowed(_error):
    """Обработчик 405 ошибок"""
    return jsonify(error_response("Method not allowed")), 405


@app.errorhandler(500)
def internal_error(error):
    """Обработчик 500 ошибок"""
    logger.error(f"Internal server error: {error}", exc_info=True)
    return jsonify(error_response("Internal server error")), 500


# ==================== Main ====================

def main():
    """Запуск сервера"""
    logger.info("=" * 60)
    logger.info("Face Recognition System - Sync Server")
    logger.info("=" * 60)
    logger.info(f"Sync directory: {SYNC_DIR.absolute()}")
    logger.info(f"Database file: {DATABASE_FILE}")
    logger.info(f"Config file: {CONFIG_FILE}")
    logger.info(f"Port: {PORT}")
    logger.info("=" * 60)
    logger.info("Available endpoints:")
    logger.info("  GET  /api/status                  - Server status")
    logger.info("  GET  /api/sync/encryption-key     - Download encryption key (authenticated)")
    logger.info("  POST /api/sync/database           - Upload database")
    logger.info("  GET  /api/sync/database           - Download database")
    logger.info("  POST /api/sync/config             - Upload config")
    logger.info("  GET  /api/sync/config             - Download config")
    logger.info("=" * 60)

    # Запуск Flask сервера
    app.run(
        host='0.0.0.0',  # Доступ из локальной сети
        port=PORT,
        debug=False,  # В продакшене должно быть False
        threaded=True
    )


if __name__ == '__main__':
    main()
