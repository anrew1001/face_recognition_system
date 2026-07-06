#!/usr/bin/env python3
"""
Client Token Generator for Face Recognition Sync Server

Generates authentication tokens for client applications.
Tokens are stored in data/sync/authorized_clients.json

Usage:
    python tools/generate_client_token.py <client_id> [--description "Description"]

Example:
    python tools/generate_client_token.py reception-lab-01 --description "Main Reception Lab"
"""

import argparse
import hashlib
import json
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

AUTHORIZED_CLIENTS_FILE = Path("data/sync/authorized_clients.json")


def generate_token_secret(length: int = 32) -> str:
    """Generate secure random token secret.

    Args:
        length: Length in bytes (default: 32 bytes = 64 hex characters)

    Returns:
        Hex string token secret
    """
    return secrets.token_hex(length)


def hash_token(token_secret: str) -> str:
    """Generate SHA-256 hash of token secret.

    Args:
        token_secret: Token secret to hash

    Returns:
        Hash string with 'sha256:' prefix
    """
    return "sha256:" + hashlib.sha256(token_secret.encode()).hexdigest()


def load_clients() -> dict:
    """Load existing authorized clients.

    Returns:
        Dictionary with clients data structure
    """
    if not AUTHORIZED_CLIENTS_FILE.exists():
        return {
            "clients": {},
            "metadata": {
                "version": "1.0",
                "last_modified": datetime.now(timezone.utc).isoformat()
            }
        }

    try:
        with open(AUTHORIZED_CLIENTS_FILE, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading authorized clients file: {e}")
        print("Creating new file...")
        return {
            "clients": {},
            "metadata": {
                "version": "1.0",
                "last_modified": datetime.now(timezone.utc).isoformat()
            }
        }


def save_clients(data: dict) -> None:
    """Save authorized clients to file.

    Args:
        data: Clients data structure to save
    """
    AUTHORIZED_CLIENTS_FILE.parent.mkdir(parents=True, exist_ok=True)

    data['metadata']['last_modified'] = datetime.now(timezone.utc).isoformat()

    with open(AUTHORIZED_CLIENTS_FILE, 'w') as f:
        json.dump(data, f, indent=2)

    # Set secure file permissions (Unix-like systems)
    import os
    if os.name != 'nt':  # Not Windows
        os.chmod(AUTHORIZED_CLIENTS_FILE, 0o600)  # rw-------

    print(f"\n[OK] Saved to: {AUTHORIZED_CLIENTS_FILE}")


def generate_client_token(client_id: str, description: str = "") -> tuple:
    """Generate new client token.

    Args:
        client_id: Unique client identifier
        description: Human-readable description

    Returns:
        Tuple of (client_id, token_secret, full_token)
    """
    # Load existing clients
    data = load_clients()

    # Check if client already exists
    if client_id in data['clients']:
        print(f"\nWARNING: Client '{client_id}' already exists!")
        print(f"   Current description: {data['clients'][client_id].get('description', 'N/A')}")
        print(f"   Created at: {data['clients'][client_id].get('created_at', 'N/A')}")

        response = input("\nRegenerate token? This will invalidate the old token! (yes/no): ")
        if response.lower() != 'yes':
            print("Cancelled.")
            sys.exit(0)

        print("\nRegenerating token...")

    # Generate token secret (64 hex characters = 256 bits of entropy)
    token_secret = generate_token_secret()
    token_hash = hash_token(token_secret)
    full_token = f"{client_id}:{token_secret}"

    # Create client entry
    data['clients'][client_id] = {
        "token_hash": token_hash,
        "description": description or f"Client: {client_id}",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "created_by": "generate_client_token.py",
        "last_used": None,
        "enabled": True,
        "permissions": ["key_retrieval", "config_sync", "db_sync"]
    }

    # Save to file
    save_clients(data)

    return client_id, token_secret, full_token


def list_clients() -> None:
    """List all authorized clients."""
    data = load_clients()

    if not data['clients']:
        print("\nNo authorized clients found.")
        return

    print("\n" + "=" * 80)
    print("AUTHORIZED CLIENTS")
    print("=" * 80)

    for client_id, client_data in data['clients'].items():
        status = "[OK] Enabled" if client_data.get('enabled', True) else "[ERROR] Disabled"
        print(f"\n  Client ID: {client_id}")
        print(f"  Description: {client_data.get('description', 'N/A')}")
        print(f"  Status: {status}")
        print(f"  Created: {client_data.get('created_at', 'N/A')}")
        print(f"  Last Used: {client_data.get('last_used', 'Never')}")
        print(f"  Permissions: {', '.join(client_data.get('permissions', []))}")

    print("\n" + "=" * 80)
    print(f"Total clients: {len(data['clients'])}")
    print("=" * 80)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Generate client authentication tokens for Sync Server',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s reception-lab-01
  %(prog)s reception-lab-01 --description "Main Reception Lab"
  %(prog)s cafeteria-entrance --description "Cafeteria Entrance Scanner"
  %(prog)s --list
        """
    )

    parser.add_argument(
        'client_id',
        nargs='?',
        help='Unique client identifier (e.g., reception-lab-01)'
    )

    parser.add_argument(
        '--description', '-d',
        default='',
        help='Human-readable description of the client'
    )

    parser.add_argument(
        '--list', '-l',
        action='store_true',
        help='List all authorized clients'
    )

    args = parser.parse_args()

    # Handle --list command
    if args.list:
        list_clients()
        return

    # Validate client_id
    if not args.client_id:
        parser.print_help()
        sys.exit(1)

    client_id = args.client_id.strip()
    if not client_id:
        print("Error: client_id cannot be empty")
        sys.exit(1)

    # Generate token
    print(f"\nGenerating token for client: {client_id}")
    if args.description:
        print(f"Description: {args.description}")

    client_id, token_secret, full_token = generate_client_token(
        client_id,
        args.description
    )

    # Display results
    print("\n" + "=" * 80)
    print("CLIENT TOKEN GENERATED SUCCESSFULLY")
    print("=" * 80)
    print(f"\nClient ID: {client_id}")
    print(f"Full Token: {full_token}")
    print("\nIMPORTANT: Save this token securely!")
    print("   This is the ONLY time the token secret will be shown.")
    print("\n" + "=" * 80)
    print("\nCONFIGURATION INSTRUCTIONS:")
    print("-" * 80)
    print("\nOn the client machine, set the environment variable:")
    print(f"\n  export CLIENT_TOKEN='{full_token}'")
    print("\nOr add to client config file (data/client/config.json):")
    print(f"\n  \"client_token\": \"{full_token}\"")
    print("\n" + "=" * 80)


if __name__ == '__main__':
    main()
