#!/usr/bin/env python3
"""Benchmark AES-GCM and PBKDF2 latency using the existing crypto module."""

from __future__ import annotations

import argparse
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.crypto_storage import CryptoStorage
from scripts.benchmark_utils import (
    benchmark_scope,
    compute_stats,
    environment_snapshot,
    now_ns,
    elapsed_ms,
    print_json,
    print_table,
    save_csv_rows,
    save_json_result,
    summarize_bytes,
)


def benchmark_pbkdf2(crypto: CryptoStorage, passphrase: str, runs: int) -> dict[str, object]:
    timings_ms: list[float] = []
    for _ in range(runs):
        salt = secrets.token_bytes(crypto.SALT_SIZE)
        start_ns = now_ns()
        crypto._derive_key(passphrase, salt)
        end_ns = now_ns()
        timings_ms.append(elapsed_ms(start_ns, end_ns))

    result = {"operation": "pbkdf2_derive", "payload": "-"}
    result.update(compute_stats(timings_ms))
    return result


def benchmark_payload(
    crypto: CryptoStorage,
    payload_size: int,
    passphrase: str,
    runs: int,
) -> list[dict[str, object]]:
    plaintext = secrets.token_bytes(payload_size)

    encrypt_timings_ms: list[float] = []
    encrypted_blobs: list[bytes] = []
    for _ in range(runs):
        start_ns = now_ns()
        encrypted = crypto.encrypt_bytes(plaintext, passphrase)
        end_ns = now_ns()
        encrypt_timings_ms.append(elapsed_ms(start_ns, end_ns))
        encrypted_blobs.append(encrypted)

    decrypt_timings_ms: list[float] = []
    for encrypted in encrypted_blobs:
        start_ns = now_ns()
        decrypted = crypto.decrypt_bytes(encrypted, passphrase)
        end_ns = now_ns()
        if decrypted != plaintext:
            raise RuntimeError("Decrypted payload mismatch during crypto benchmark.")
        decrypt_timings_ms.append(elapsed_ms(start_ns, end_ns))

    encrypt_result = {"operation": "aes_gcm_encrypt", "payload": summarize_bytes(payload_size)}
    encrypt_result.update(compute_stats(encrypt_timings_ms))

    decrypt_result = {"operation": "aes_gcm_decrypt", "payload": summarize_bytes(payload_size)}
    decrypt_result.update(compute_stats(decrypt_timings_ms))
    return [encrypt_result, decrypt_result]


def parse_sizes(values: list[str]) -> list[int]:
    units = {"kb": 1024, "mb": 1024 * 1024}
    sizes: list[int] = []
    for value in values:
        normalized = value.strip().lower()
        for suffix, multiplier in units.items():
            if normalized.endswith(suffix):
                sizes.append(int(float(normalized[:-len(suffix)]) * multiplier))
                break
        else:
            sizes.append(int(normalized))
    return sizes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark the existing CryptoStorage AES-GCM and PBKDF2 implementations."
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        default=["100kb", "1mb", "5mb"],
        help="Payload sizes. Accepts raw bytes or values like 100kb / 1mb.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=10,
        help="Number of timed runs per payload size.",
    )
    parser.add_argument(
        "--passphrase",
        default="benchmark-passphrase",
        help="Passphrase used for benchmark operations.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON instead of table output.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sizes = parse_sizes(args.sizes)
    crypto = CryptoStorage()

    environment = environment_snapshot(
        {
            "pbkdf2_iterations": crypto.PBKDF2_ITERATIONS,
            "aes_key_size_bytes": crypto.KEY_SIZE,
            "sizes": [summarize_bytes(size) for size in sizes],
        }
    )
    scope = benchmark_scope(
        "synthetic payloads only, no GUI, no camera capture, no drawing, no database search"
    )

    results = [benchmark_pbkdf2(crypto, args.passphrase, args.runs)]
    for size in sizes:
        results.extend(benchmark_payload(crypto, size, args.passphrase, args.runs))
    csv_rows = [
        {
            "operation": result["operation"],
            "payload": result["payload"],
            "runs": result["runs"],
            "mean_ms": result["mean_ms"],
            "median_ms": result["median_ms"],
            "p95_ms": result["p95_ms"],
            "min_ms": result["min_ms"],
            "max_ms": result["max_ms"],
        }
        for result in results
    ]
    save_json_result("benchmark_crypto", {"environment": environment, **scope, "results": results})
    save_csv_rows("benchmark_crypto", csv_rows)

    if args.json:
        print_json({"environment": environment, **scope, "results": results})
        return 0

    print_json({"environment": environment, **scope})
    print_table("Crypto Benchmark", csv_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
