"""Auto-encryption configuration for standalone executable.

Automatically generates and stores encryption passphrase for database encryption.
The passphrase is generated once and stored in a local config file.
"""
import logging
import os
import secrets
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class EncryptionConfig:
    """Manages encryption passphrase for the application.

    For standalone executable:
    - Generates random passphrase on first run
    - Stores in local config file (.face_db_key)
    - Loads from config on subsequent runs

    For development:
    - Uses FACE_DB_PASSPHRASE environment variable if set
    - Otherwise generates and stores locally
    """

    CONFIG_FILE = ".face_db_key"  # Hidden file next to executable

    def __init__(self, config_dir: Optional[Path] = None):
        """Initialize encryption config.

        Args:
            config_dir: Directory to store config file.
                       If None, uses current working directory.
        """
        if config_dir is None:
            config_dir = Path.cwd()

        self.config_path = config_dir / self.CONFIG_FILE
        self._passphrase: Optional[str] = None

    def get_passphrase(self) -> Optional[str]:
        """Get encryption passphrase with context-aware behavior.

        This method implements simplified key management for demo/testing phase:

        Admin Application Context (project root with data/.face_db_key):
        - Generates key if not exists at data/.face_db_key
        - This is the primary key generator for the system

        Client Application Context (looks for pre-distributed key):
        - Checks multiple possible locations for existing key file
        - Returns None if no key found (does NOT auto-generate)
        - User must manually copy key from Admin application

        Priority:
        1. Environment variable FACE_DB_PASSPHRASE (development override)
        2. Admin location: data/.face_db_key (generate if not exists)
        3. Client locations: data/client/.face_db_key, client/.face_db_key, .face_db_key
        4. Default location from constructor (fallback)
        5. Return None if no key found in Client context

        Returns:
            Passphrase string or None if key not found in Client context
        """
        # Already loaded
        if self._passphrase is not None:
            return self._passphrase

        # 1. Check environment variable (development override)
        env_passphrase = os.getenv("FACE_DB_PASSPHRASE")
        if env_passphrase:
            logger.info("Using FACE_DB_PASSPHRASE from environment")
            self._passphrase = env_passphrase
            return self._passphrase

        # 2. Detect context and check appropriate locations
        # Define possible key locations in priority order
        admin_key_path = Path("data") / self.CONFIG_FILE
        client_key_paths = [
            Path("data/client") / self.CONFIG_FILE,  # Preferred client location
            Path("client") / self.CONFIG_FILE,       # Alternate client location
            Path(".") / self.CONFIG_FILE             # Fallback (current directory)
        ]

        # Check if we're in Admin context (data/.face_db_key exists or should be created)
        if admin_key_path.parent.exists():
            logger.info(f"Detected Admin context (data/ directory exists)")

            if admin_key_path.exists():
                try:
                    with open(admin_key_path, 'r') as f:
                        passphrase = f.read().strip()
                        if passphrase:
                            logger.info(f"[OK] Loaded Admin key from {admin_key_path}")
                            self._passphrase = passphrase
                            return self._passphrase
                except Exception as e:
                    logger.error(f"Failed to load Admin key from {admin_key_path}: {e}")
            else:
                # Admin context but no key exists - generate new one
                logger.info(f"Admin key not found at {admin_key_path}, generating new key...")
                self._passphrase = self._generate_passphrase()

                # Save to admin location
                try:
                    admin_key_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(admin_key_path, 'w') as f:
                        f.write(self._passphrase)
                    if os.name != 'nt':  # Not Windows
                        os.chmod(admin_key_path, 0o600)  # rw-------
                    logger.info(f"[OK] Generated and saved new Admin key to {admin_key_path}")
                except Exception as e:
                    logger.error(f"Failed to save Admin key: {e}")
                    raise

                return self._passphrase

        # Client context - check all possible client key locations
        logger.info("Detected Client context (searching for pre-distributed key)")

        for key_path in client_key_paths:
            logger.info(f"  Checking: {key_path}")
            if key_path.exists():
                try:
                    with open(key_path, 'r') as f:
                        passphrase = f.read().strip()
                        if passphrase:
                            logger.info(f"  [OK] Found and loaded Client key from {key_path}")
                            self._passphrase = passphrase
                            return self._passphrase
                except Exception as e:
                    logger.warning(f"  [ERROR] Failed to load key from {key_path}: {e}")
            else:
                logger.info(f"  [ERROR] Key file not found at {key_path}")

        # No key found in any Client location
        logger.warning("=" * 60)
        logger.warning("Encryption key not found in Client context!")
        logger.warning("The Client application requires a pre-distributed encryption key.")
        logger.warning("")
        logger.warning("To fix this, copy the key file from Admin application:")
        logger.warning(f"  cp data/.face_db_key {client_key_paths[0]}")
        logger.warning("")
        logger.warning("Or manually create the client directory and copy:")
        logger.warning(f"  mkdir -p {client_key_paths[0].parent}")
        logger.warning(f"  cp .face_db_key {client_key_paths[0]}")
        logger.warning("=" * 60)

        # Return None instead of generating (Client should not auto-generate keys)
        return None

    def _generate_passphrase(self) -> str:
        """Generate secure random passphrase.

        Returns:
            64-character hex string (256 bits of entropy)
        """
        return secrets.token_hex(32)  # 32 bytes = 64 hex chars

    def _save_passphrase(self, passphrase: str) -> None:
        """Save passphrase to config file.

        Args:
            passphrase: Passphrase to save
        """
        try:
            # Create parent directory if needed
            self.config_path.parent.mkdir(parents=True, exist_ok=True)

            # Write passphrase
            with open(self.config_path, 'w') as f:
                f.write(passphrase)

            # Make file read-only for security (Unix-like systems)
            if os.name != 'nt':  # Not Windows
                os.chmod(self.config_path, 0o600)  # rw-------

            logger.info(f"Saved passphrase to {self.config_path}")

        except Exception as e:
            logger.error(f"Failed to save passphrase: {e}")
            raise

    def is_encryption_enabled(self) -> bool:
        """Check if encryption is enabled.

        Returns:
            True if passphrase is available, False otherwise
        """
        return self.get_passphrase() is not None

    def reset_passphrase(self) -> str:
        """Generate and save new passphrase.

        WARNING: This will make old encrypted databases unreadable!

        Returns:
            New passphrase
        """
        logger.warning("Resetting encryption passphrase - old databases will be unreadable!")
        self._passphrase = self._generate_passphrase()
        self._save_passphrase(self._passphrase)
        return self._passphrase


# Global instance
_encryption_config = EncryptionConfig()


def get_passphrase() -> Optional[str]:
    """Get encryption passphrase (convenience function).

    Returns:
        Passphrase string or None if encryption disabled
    """
    return _encryption_config.get_passphrase()


def is_encryption_enabled() -> bool:
    """Check if encryption is enabled (convenience function).

    Returns:
        True if passphrase is available, False otherwise
    """
    return _encryption_config.is_encryption_enabled()
