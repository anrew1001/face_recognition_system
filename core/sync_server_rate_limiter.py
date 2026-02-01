"""
Sync Server Rate Limiter
File-based rate limiting with sliding window algorithm to prevent abuse
"""

import json
import logging
import threading
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger(__name__)

RATE_LIMITS_FILE = Path("data/sync/rate_limits.json")


class RateLimiter:
    """
    File-based rate limiter with sliding window algorithm.

    Features:
    - Configurable limit and time window
    - Sliding window algorithm (fair distribution over time)
    - File persistence (survives server restarts)
    - Thread-safe operations with locks
    - Automatic cleanup of old attempts
    - Lockout mechanism after exceeding limit
    """

    def __init__(
        self,
        limit: int = 5,
        window_hours: int = 1,
        data_file: Path = RATE_LIMITS_FILE
    ):
        """Initialize rate limiter.

        Args:
            limit: Maximum number of requests allowed in the time window
            window_hours: Time window in hours (default: 1 hour)
            data_file: Path to rate limits data file
        """
        self.limit = limit
        self.window_seconds = window_hours * 3600
        self.data_file = data_file
        self._lock = threading.Lock()
        self._data: Dict[str, Dict] = {}
        self._load_from_disk()

    def _load_from_disk(self) -> None:
        """Load rate limit data from disk."""
        if not self.data_file.exists():
            logger.info(f"Rate limits file not found, starting fresh: {self.data_file}")
            self._data = {}
            return

        try:
            with open(self.data_file, 'r') as f:
                self._data = json.load(f)
            logger.info(f"Loaded rate limits for {len(self._data)} clients")
        except Exception as e:
            logger.error(f"Failed to load rate limits: {e}")
            self._data = {}

    def _save_to_disk(self) -> None:
        """Save rate limit data to disk."""
        try:
            self.data_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.data_file, 'w') as f:
                json.dump(self._data, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save rate limits: {e}")

    def _cleanup_old_attempts(self, client_id: str) -> None:
        """Remove attempts older than the time window.

        Args:
            client_id: Client identifier
        """
        if client_id not in self._data:
            return

        cutoff_time = datetime.now(timezone.utc) - timedelta(seconds=self.window_seconds)
        cutoff_iso = cutoff_time.isoformat()

        attempts = self._data[client_id].get('attempts', [])
        self._data[client_id]['attempts'] = [
            a for a in attempts
            if a['timestamp'] > cutoff_iso
        ]

    def is_allowed(self, client_id: str) -> Dict[str, any]:
        """Check if client is allowed to make a request.

        Args:
            client_id: Client identifier

        Returns:
            Dictionary with result:
            {
                'allowed': bool,
                'message': str (if not allowed),
                'retry_after_seconds': int (if not allowed),
                'remaining': int (requests remaining in window)
            }
        """
        with self._lock:
            # Initialize client data if needed
            if client_id not in self._data:
                self._data[client_id] = {
                    'attempts': [],
                    'lockout_until': None
                }

            client_data = self._data[client_id]

            # Check lockout
            if client_data.get('lockout_until'):
                lockout_time = datetime.fromisoformat(client_data['lockout_until'])
                now = datetime.now(timezone.utc)

                if now < lockout_time:
                    retry_after = int((lockout_time - now).total_seconds())
                    return {
                        'allowed': False,
                        'message': f'Rate limit exceeded. Locked out until {lockout_time.isoformat()}',
                        'retry_after_seconds': retry_after,
                        'remaining': 0
                    }
                else:
                    # Lockout expired, clear it
                    client_data['lockout_until'] = None
                    client_data['attempts'] = []

            # Cleanup old attempts (sliding window)
            self._cleanup_old_attempts(client_id)

            # Count attempts in current window
            attempts_count = len(client_data['attempts'])

            if attempts_count >= self.limit:
                # Exceeded limit, set lockout
                lockout_until = datetime.now(timezone.utc) + timedelta(seconds=self.window_seconds)
                client_data['lockout_until'] = lockout_until.isoformat()
                self._save_to_disk()

                return {
                    'allowed': False,
                    'message': f'Rate limit exceeded: {self.limit} requests per {self.window_seconds/3600:.0f} hour(s)',
                    'retry_after_seconds': self.window_seconds,
                    'remaining': 0
                }

            # Request allowed
            remaining = self.limit - attempts_count - 1  # -1 for current request
            return {
                'allowed': True,
                'remaining': remaining
            }

    def record_attempt(self, client_id: str, success: bool) -> None:
        """Record a request attempt.

        Args:
            client_id: Client identifier
            success: Whether the request was successful
        """
        with self._lock:
            if client_id not in self._data:
                self._data[client_id] = {
                    'attempts': [],
                    'lockout_until': None
                }

            self._data[client_id]['attempts'].append({
                'timestamp': datetime.now(timezone.utc).isoformat(),
                'success': success
            })

            self._save_to_disk()

    def reset_client(self, client_id: str) -> None:
        """Reset rate limit for a specific client (admin operation).

        Args:
            client_id: Client identifier to reset
        """
        with self._lock:
            if client_id in self._data:
                self._data[client_id] = {
                    'attempts': [],
                    'lockout_until': None
                }
                self._save_to_disk()
                logger.info(f"Reset rate limit for client: {client_id}")

    def get_client_status(self, client_id: str) -> Dict[str, any]:
        """Get current rate limit status for a client.

        Args:
            client_id: Client identifier

        Returns:
            Dictionary with client status:
            {
                'client_id': str,
                'attempts_count': int,
                'limit': int,
                'remaining': int,
                'is_locked_out': bool,
                'lockout_until': str (ISO timestamp if locked out)
            }
        """
        with self._lock:
            if client_id not in self._data:
                return {
                    'client_id': client_id,
                    'attempts_count': 0,
                    'limit': self.limit,
                    'remaining': self.limit,
                    'is_locked_out': False,
                    'lockout_until': None
                }

            client_data = self._data[client_id]
            self._cleanup_old_attempts(client_id)

            attempts_count = len(client_data['attempts'])
            remaining = max(0, self.limit - attempts_count)
            lockout_until = client_data.get('lockout_until')

            is_locked_out = False
            if lockout_until:
                lockout_time = datetime.fromisoformat(lockout_until)
                is_locked_out = datetime.now(timezone.utc) < lockout_time

            return {
                'client_id': client_id,
                'attempts_count': attempts_count,
                'limit': self.limit,
                'remaining': remaining,
                'is_locked_out': is_locked_out,
                'lockout_until': lockout_until if is_locked_out else None
            }
