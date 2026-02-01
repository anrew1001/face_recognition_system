"""
Sync Server Audit Logging
Comprehensive logging of all encryption key retrieval operations for security monitoring
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, List, Dict

logger = logging.getLogger(__name__)

AUDIT_LOG_FILE = Path("data/sync/key_audit.log")


def audit_log_key_request(
    client_id: str,
    success: bool,
    reason: str,
    ip: str,
    user_agent: Optional[str] = None,
    error: Optional[str] = None
) -> None:
    """Log encryption key retrieval attempt to audit log.

    Args:
        client_id: Client identifier
        success: Whether the request was successful
        reason: Reason code (success, invalid_token, rate_limit_exceeded, etc.)
        ip: Client IP address
        user_agent: Client User-Agent header (optional)
        error: Error message if applicable (optional)

    Log Format: JSON Lines (one JSON object per line) for easy parsing
    """
    try:
        # Create audit log entry
        entry = {
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'event_type': 'encryption_key_request',
            'client_id': client_id,
            'success': success,
            'reason': reason,
            'client_ip': ip,
            'user_agent': user_agent or 'unknown',
        }

        if error:
            entry['error'] = error

        # Ensure log directory exists
        AUDIT_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

        # Append to audit log (JSON Lines format - one JSON per line)
        with open(AUDIT_LOG_FILE, 'a') as f:
            f.write(json.dumps(entry) + '\n')

        # Also log to application logger for real-time monitoring
        log_msg = f"AUDIT: client={client_id} success={success} reason={reason} ip={ip}"
        if success:
            logger.info(log_msg)
        else:
            logger.warning(log_msg)

    except Exception as e:
        logger.error(f"Failed to write audit log: {e}", exc_info=True)


def get_audit_logs(
    limit: int = 100,
    client_id: Optional[str] = None,
    success_only: Optional[bool] = None
) -> List[Dict]:
    """Retrieve audit log entries with optional filtering.

    Args:
        limit: Maximum number of entries to return (most recent first)
        client_id: Filter by client ID (optional)
        success_only: Filter by success status (True/False/None for all)

    Returns:
        List of audit log entries (dictionaries)
    """
    if not AUDIT_LOG_FILE.exists():
        return []

    try:
        entries = []

        with open(AUDIT_LOG_FILE, 'r') as f:
            for line in f:
                try:
                    entry = json.loads(line.strip())

                    # Apply filters
                    if client_id and entry.get('client_id') != client_id:
                        continue

                    if success_only is not None and entry.get('success') != success_only:
                        continue

                    entries.append(entry)

                except json.JSONDecodeError:
                    # Skip malformed lines
                    continue

        # Return most recent first, limited to specified count
        return list(reversed(entries[-limit:]))

    except Exception as e:
        logger.error(f"Failed to read audit logs: {e}")
        return []


def get_audit_summary(hours: int = 24) -> Dict[str, any]:
    """Get audit log summary for the specified time period.

    Args:
        hours: Number of hours to summarize (default: 24)

    Returns:
        Dictionary with summary statistics:
        {
            'total_requests': int,
            'successful_requests': int,
            'failed_requests': int,
            'unique_clients': int,
            'failure_reasons': {reason: count},
            'requests_by_client': {client_id: count}
        }
    """
    if not AUDIT_LOG_FILE.exists():
        return {
            'total_requests': 0,
            'successful_requests': 0,
            'failed_requests': 0,
            'unique_clients': 0,
            'failure_reasons': {},
            'requests_by_client': {}
        }

    try:
        from datetime import timedelta

        cutoff_time = datetime.now(timezone.utc) - timedelta(hours=hours)
        cutoff_iso = cutoff_time.isoformat()

        total = 0
        successful = 0
        failed = 0
        clients = set()
        failure_reasons = {}
        requests_by_client = {}

        with open(AUDIT_LOG_FILE, 'r') as f:
            for line in f:
                try:
                    entry = json.loads(line.strip())

                    # Filter by time window
                    if entry.get('timestamp', '') < cutoff_iso:
                        continue

                    total += 1
                    client_id = entry.get('client_id', 'unknown')
                    clients.add(client_id)

                    # Count by client
                    requests_by_client[client_id] = requests_by_client.get(client_id, 0) + 1

                    # Count success/failure
                    if entry.get('success'):
                        successful += 1
                    else:
                        failed += 1
                        reason = entry.get('reason', 'unknown')
                        failure_reasons[reason] = failure_reasons.get(reason, 0) + 1

                except json.JSONDecodeError:
                    continue

        return {
            'total_requests': total,
            'successful_requests': successful,
            'failed_requests': failed,
            'unique_clients': len(clients),
            'failure_reasons': failure_reasons,
            'requests_by_client': requests_by_client
        }

    except Exception as e:
        logger.error(f"Failed to generate audit summary: {e}")
        return {
            'total_requests': 0,
            'successful_requests': 0,
            'failed_requests': 0,
            'unique_clients': 0,
            'failure_reasons': {},
            'requests_by_client': {}
        }


def rotate_audit_log(max_size_mb: int = 10) -> None:
    """Rotate audit log if it exceeds maximum size.

    Args:
        max_size_mb: Maximum log file size in megabytes before rotation
    """
    if not AUDIT_LOG_FILE.exists():
        return

    try:
        file_size_mb = AUDIT_LOG_FILE.stat().st_size / (1024 * 1024)

        if file_size_mb > max_size_mb:
            # Create backup with timestamp
            backup_name = f"key_audit_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.log"
            backup_path = AUDIT_LOG_FILE.parent / backup_name

            # Rename current log to backup
            AUDIT_LOG_FILE.rename(backup_path)

            logger.info(f"Audit log rotated: {backup_path} ({file_size_mb:.2f} MB)")

    except Exception as e:
        logger.error(f"Failed to rotate audit log: {e}")
