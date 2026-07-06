#!/usr/bin/env python3
"""Shared utilities for benchmark scripts."""

from __future__ import annotations

import json
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def now_ns() -> int:
    return time.perf_counter_ns()


def elapsed_ms(start_ns: int, end_ns: int) -> float:
    return (end_ns - start_ns) / 1_000_000.0


def compute_stats(samples_ms: Sequence[float]) -> dict[str, float | int | None]:
    if not samples_ms:
        return {
            "runs": 0,
            "mean_ms": None,
            "median_ms": None,
            "p95_ms": None,
            "min_ms": None,
            "max_ms": None,
        }

    values = np.asarray(samples_ms, dtype=np.float64)
    return {
        "runs": int(values.size),
        "mean_ms": float(values.mean()),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "min_ms": float(values.min()),
        "max_ms": float(values.max()),
    }


def summarize_bytes(num_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB"]
    size = float(num_bytes)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            return f"{size:.1f}{unit}"
        size /= 1024.0
    return f"{num_bytes}B"


def print_json(data: dict) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def print_table(title: str, rows: Sequence[dict[str, object]]) -> None:
    print(f"\n{title}")
    if not rows:
        print("  no data")
        return

    headers = list(rows[0].keys())
    widths: list[int] = []
    for header in headers:
        widths.append(
            max(
                len(header),
                max(len(format_value(row.get(header))) for row in rows),
            )
        )

    header_line = "  " + " | ".join(
        header.ljust(width) for header, width in zip(headers, widths)
    )
    separator = "  " + "-+-".join("-" * width for width in widths)
    print(header_line)
    print(separator)
    for row in rows:
        print(
            "  "
            + " | ".join(
                format_value(row.get(header)).ljust(width)
                for header, width in zip(headers, widths)
            )
        )


def format_value(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def find_images(path: Path) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix.lower() in IMAGE_EXTENSIONS else []

    images = [p for p in sorted(path.rglob("*")) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    return images


def validate_image_paths(path: Path) -> list[Path]:
    images = find_images(path)
    if not images:
        raise FileNotFoundError(
            f"No images found under {path}. Provide local sample images or use ./known."
        )
    return images


def validate_video_path(path: Path) -> Path:
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported video extension for benchmark: {path.suffix}")
    return path


def load_bgr_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Failed to read image: {path}")
    return image


def anonymize_paths(paths: Iterable[Path]) -> dict[str, str]:
    return {f"sample_{index:03d}": path.name for index, path in enumerate(paths, start=1)}


def environment_snapshot(extra: dict[str, object] | None = None) -> dict[str, object]:
    snapshot: dict[str, object] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
    }
    if extra:
        snapshot.update(extra)
    return snapshot


def benchmark_scope(text: str) -> dict[str, str]:
    return {"benchmark_scope": text}


def timestamp_slug() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def results_dir(script_name: str) -> Path:
    path = Path("benchmarks") / "results" / script_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json_result(script_name: str, payload: dict[str, object]) -> Path:
    output_path = results_dir(script_name) / f"{timestamp_slug()}.json"
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def save_csv_rows(script_name: str, rows: Sequence[dict[str, object]]) -> Path:
    import csv

    output_path = results_dir(script_name) / f"{timestamp_slug()}.csv"
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        if rows:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        else:
            handle.write("")
    return output_path


def median_fps(frame_times_ms: Sequence[float]) -> float | None:
    if not frame_times_ms:
        return None
    seconds = [value / 1000.0 for value in frame_times_ms if value > 0]
    if not seconds:
        return None
    return statistics.median(1.0 / sec for sec in seconds)
