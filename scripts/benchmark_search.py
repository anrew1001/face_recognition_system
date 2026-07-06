#!/usr/bin/env python3
"""Benchmark embedding search latency using the current IdentityDatabase search algorithm."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from database.identity_db import IdentityDatabase
from scripts.benchmark_utils import compute_stats, environment_snapshot, now_ns, elapsed_ms, print_json, print_table
from scripts.benchmark_utils import benchmark_scope, save_csv_rows, save_json_result


def normalized_random_vectors(count: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    vectors = rng.standard_normal((count, dim), dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    return (vectors / norms).astype(np.float32)


def build_database(size: int, dim: int, rng: np.random.Generator) -> IdentityDatabase:
    db = IdentityDatabase(max_embeddings_per_identity=1)
    vectors = normalized_random_vectors(size, dim, rng)
    for index, vector in enumerate(vectors):
        db.add_identity(f"id_{index:05d}", [vector])
    return db


def benchmark_size(
    db_size: int,
    query_count: int,
    dim: int,
    threshold: float,
    seed: int,
) -> dict[str, object]:
    rng = np.random.default_rng(seed + db_size)
    db = build_database(db_size, dim, rng)
    queries = normalized_random_vectors(query_count, dim, rng)

    timings_ms: list[float] = []
    for query in queries:
        start_ns = now_ns()
        db.find_match(query, threshold=threshold)
        end_ns = now_ns()
        timings_ms.append(elapsed_ms(start_ns, end_ns))

    stats = compute_stats(timings_ms)
    total_seconds = sum(timings_ms) / 1000.0
    qps = query_count / total_seconds if total_seconds > 0 else None

    result = {"db_size": db_size, "queries": query_count, "qps": qps}
    result.update(stats)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark IdentityDatabase.find_match search latency on synthetic normalized embeddings."
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[100, 500, 3000, 10000],
        help="Database sizes to benchmark.",
    )
    parser.add_argument(
        "--queries",
        type=int,
        default=500,
        help="Number of query embeddings per database size.",
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=512,
        help="Embedding dimensionality.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=2.0,
        help="Threshold passed to find_match; use >1 to force full scan without matches.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON instead of table output.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    environment = environment_snapshot(
        {
            "embedding_dim": args.dim,
            "threshold": args.threshold,
            "max_embeddings_per_identity": 1,
            "seed": args.seed,
        }
    )
    scope = benchmark_scope(
        "synthetic embeddings only, no GUI, no camera capture, no drawing, no database search quality"
    )
    results = [
        benchmark_size(size, args.queries, args.dim, args.threshold, args.seed)
        for size in args.sizes
    ]
    csv_rows = [
        {
            "db_size": result["db_size"],
            "queries": result["queries"],
            "mean_ms": result["mean_ms"],
            "median_ms": result["median_ms"],
            "p95_ms": result["p95_ms"],
            "min_ms": result["min_ms"],
            "max_ms": result["max_ms"],
            "qps": result["qps"],
        }
        for result in results
    ]
    save_json_result("benchmark_search", {"environment": environment, **scope, "results": results})
    save_csv_rows("benchmark_search", csv_rows)

    if args.json:
        print_json({"environment": environment, **scope, "results": results})
        return 0

    print_json({"environment": environment, **scope})
    print_table("Search Benchmark", csv_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
