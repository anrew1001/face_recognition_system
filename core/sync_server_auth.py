"""
Sync Server Authentication Module
Handles client token validation and authorization for secure key distribution
"""

import hashlib
import hmac
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger(__name__)

AUTHORIZED_CLIENTS_FILE = Path("data/sync/authorized_clients.json")


class TokenValidator:
    """Validates client authentication tokens for secure API access."""

    def __init__(self, clients_file: Path = AUTHORIZED_CLIENTS_FILE):
        """Initialize token validator.

        Args:
            clients_file: Path to authorized clients JSON file
        """
        self.clients_file = clients_file
        self._clients_cache = None
        self._cache_mtime = None
        self._load_clients()

    def _load_clients(self) -> None:
        """Load authorized clients from file with caching."""
        if not self.clients_file.exists():
            logger.warning(f"Authorized clients file not found: {self.clients_file}")
            self._clients_cache = {}
            return

        # Check if file modified since last load (caching optimization)
        current_mtime = self.clients_file.stat().st_mtime
        if self._cache_mtime == current_mtime and self._clients_cache is not None:
            return  # Use cached data

        try:
            with open(self.clients_file, 'r') as f:
                data = json.load(f)
                self._clients_cache = data.get('clients', {})
                self._cache_mtime = current_mtime
                logger.info(f"Loaded {len(self._clients_cache)} authorized clients")
        except Exception as e:
            logger.error(f"Failed to load authorized clients: {e}")
            self._clients_cache = {}

    def validate_token(self, auth_header: Optional[str]) -> Dict[str, any]:
        """Validate bearer token from Authorization header.

        Args:
            auth_header: Authorization header value (e.g., "Bearer client_id:token_secret")

        Returns:
            Dictionary with validation result:
            {
                'valid': bool,
                'client_id': str (if valid),
                'error': str (if invalid),
                'permissions': list (if valid)
            }
        """
        # Reload clients (with caching)
        self._load_clients()

        # Check header presence
        if not auth_header:
            return {
                'valid': False,
                'error': 'Missing Authorization header'
            }

        # Parse bearer token format: "Bearer <token>"
        parts = auth_header.split(' ')
        if len(parts) != 2 or parts[0].lower() != 'bearer':
            return {
                'valid': False,
                'error': 'Invalid Authorization header format. Expected: Bearer client_id:token'
            }

        token = parts[1]

        # Parse client_id:token_secret format
        if ':' not in token:
            return {
                'valid': False,
                'error': 'Invalid token format. Expected: client_id:token_secret'
            }

        client_id, token_secret = token.split(':', 1)

        # Check client exists
        if client_id not in self._clients_cache:
            logger.warning(f"Unknown client_id attempted access: {client_id}")
            return {
                'valid': False,
                'error': f'Unknown client: {client_id}'
            }

        client_data = self._clients_cache[client_id]

        # Check if enabled
        if not client_data.get('enabled', True):
            logger.warning(f"Disabled client attempted access: {client_id}")
            return {
                'valid': False,
                'error': f'Client access disabled: {client_id}'
            }

        # Validate token hash using constant-time comparison
        stored_hash = client_data.get('token_hash', '')
        if not stored_hash.startswith('sha256:'):
            logger.error(f"Invalid token hash format for client: {client_id}")
            return {
                'valid': False,
                'error': 'Server configuration error'
            }

        stored_hash = stored_hash[7:]  # Remove 'sha256:' prefix
        computed_hash = hashlib.sha256(token_secret.encode()).hexdigest()

        # Constant-time comparison (prevents timing attacks)
        if not hmac.compare_digest(stored_hash, computed_hash):
            logger.warning(f"Invalid token for client: {client_id}")
            return {
                'valid': False,
                'error': 'Invalid authentication token'
            }

        # Token valid - authentication successful
        logger.info(f"Token validated successfully for client: {client_id}")

        return {
            'valid': True,
            'client_id': client_id,
            'permissions': client_data.get('permissions', []),
            'description': client_data.get('description', '')
        }


def validate_request_token(request) -> Dict[str, any]:
    """Validate token from Flask request object.

    Args:
        request: Flask request object

    Returns:
        Validation result dictionary from TokenValidator.validate_token()
    """
    validator = TokenValidator()
    auth_header = request.headers.get('Authorization')

    result = validator.validate_token(auth_header)

    # Update last_used timestamp if valid
    if result['valid']:
        update_client_last_used(result['client_id'])

    return result


def update_client_last_used(client_id: str) -> None:
    """Update the last_used timestamp for a client.

    Args:
        client_id: Client identifier
    """
    try:
        if not AUTHORIZED_CLIENTS_FILE.exists():
            return

        with open(AUTHORIZED_CLIENTS_FILE, 'r') as f:
            data = json.load(f)

        if client_id in data.get('clients', {}):
            data['clients'][client_id]['last_used'] = datetime.now(timezone.utc).isoformat()

            with open(AUTHORIZED_CLIENTS_FILE, 'w') as f:
                json.dump(data, f, indent=2)

    except Exception as e:
        logger.error(f"Failed to update last_used for {client_id}: {e}")
