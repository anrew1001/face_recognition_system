#!/usr/bin/env python3
"""Benchmark InsightFace model loading time."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from scripts.benchmark_utils import (
    benchmark_scope,
    compute_stats,
    elapsed_ms,
    environment_snapshot,
    now_ns,
    print_json,
    print_table,
    save_csv_rows,
    save_json_result,
)


DEFAULT_MODELS = ["buffalo_sc", "buffalo_s", "buffalo_l"]


def benchmark_model(model_name: str, runs: int) -> dict[str, object]:
    from client.client_recognition import ClientRecognitionEngine

    timings_ms: list[float] = []

    for _ in range(runs):
        engine = ClientRecognitionEngine(model_name=model_name, liveness_enabled=False)
        start_ns = now_ns()
        ok = engine.load_model(model_name)
        end_ns = now_ns()
        if not ok:
            raise RuntimeError(f"Failed to load model: {model_name}")
        timings_ms.append(elapsed_ms(start_ns, end_ns))
        engine.cleanup()
        del engine
        gc.collect()

    result = {"model": model_name}
    result.update(compute_stats(timings_ms))
    result["all_runs_ms"] = timings_ms
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark InsightFace model load time for FRS."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        choices=DEFAULT_MODELS,
        help="Models to benchmark.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=5,
        help="Number of load attempts per model.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON instead of table output.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    import insightface
    from client.client_recognition import ClientRecognitionEngine

    environment = environment_snapshot(
        {
            "insightface": insightface.__version__,
            "ctx_id": ClientRecognitionEngine.CTX_ID,
            "det_size": list(ClientRecognitionEngine.DETECTION_SIZE),
            "det_thresh": ClientRecognitionEngine.DET_CONFIDENCE_THRESHOLD,
        }
    )
    scope = benchmark_scope(
        "headless model load only, no GUI, no camera capture, no drawing, no database search"
    )

    results = [benchmark_model(model_name, args.runs) for model_name in args.models]
    table_rows = [
        {
            "model": result["model"],
            "runs": result["runs"],
            "mean_ms": result["mean_ms"],
            "median_ms": result["median_ms"],
            "min_ms": result["min_ms"],
            "max_ms": result["max_ms"],
        }
        for result in results
    ]
    payload = {"environment": environment, **scope, "results": results}
    save_json_result("benchmark_model_load", payload)
    save_csv_rows("benchmark_model_load", table_rows)

    if args.json:
        print_json(payload)
        return 0

    print_json({"environment": environment, **scope})
    print_table("Model Load Benchmark", table_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
