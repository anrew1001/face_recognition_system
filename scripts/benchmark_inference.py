#!/usr/bin/env python3
"""Benchmark headless inference latency and frame throughput."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from scripts.benchmark_utils import (
    benchmark_scope,
    anonymize_paths,
    compute_stats,
    elapsed_ms,
    environment_snapshot,
    load_bgr_image,
    median_fps,
    now_ns,
    print_json,
    print_table,
    save_csv_rows,
    save_json_result,
    validate_image_paths,
    validate_video_path,
)


def benchmark_images(
    engine,
    image_paths: list[Path],
    warmup: int,
    repeat: int,
) -> dict[str, object]:
    samples: list[dict[str, object]] = []
    total_times_ms: list[float] = []

    for image_index, image_path in enumerate(image_paths):
        frame = load_bgr_image(image_path)

        for _ in range(warmup):
            proc_frame, _ = engine._downscale_frame(frame)
            engine.model.get(proc_frame)

        for run_index in range(repeat):
            proc_frame, _ = engine._downscale_frame(frame)
            start_ns = now_ns()
            faces = engine.model.get(proc_frame)
            end_ns = now_ns()
            duration_ms = elapsed_ms(start_ns, end_ns)
            total_times_ms.append(duration_ms)

            sample_id = f"sample_{image_index + 1:03d}"
            samples.append(
                {
                    "sample_id": sample_id,
                    "source_name": image_path.name,
                    "run": run_index + 1,
                    "input_h": int(frame.shape[0]),
                    "input_w": int(frame.shape[1]),
                    "proc_h": int(proc_frame.shape[0]),
                    "proc_w": int(proc_frame.shape[1]),
                    "faces": len(faces),
                    "total_pipeline_ms": duration_ms,
                }
            )

    return {
        "sample_map": anonymize_paths(image_paths),
        "aggregate": compute_stats(total_times_ms),
        "samples": samples,
    }


def benchmark_video(
    engine,
    video_path: Path,
    frame_limit: int | None,
    warmup: int,
) -> dict[str, object]:
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    frame_index = 0
    frame_times_ms: list[float] = []
    frame_sizes: list[tuple[int, int, int, int]] = []

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_limit is not None and frame_index >= frame_limit:
                break

            proc_frame, _ = engine._downscale_frame(frame)
            if frame_index < warmup:
                engine.model.get(proc_frame)
                frame_index += 1
                continue

            start_ns = now_ns()
            _faces = engine.model.get(proc_frame)
            end_ns = now_ns()

            frame_times_ms.append(elapsed_ms(start_ns, end_ns))
            frame_sizes.append(
                (frame.shape[0], frame.shape[1], proc_frame.shape[0], proc_frame.shape[1])
            )
            frame_index += 1
    finally:
        capture.release()

    if not frame_times_ms:
        raise RuntimeError("No frames were benchmarked. Check video path or frame limit.")

    total_seconds = sum(frame_times_ms) / 1000.0
    fps = len(frame_times_ms) / total_seconds if total_seconds > 0 else None

    unique_sizes = sorted(set(frame_sizes))
    return {
        "video": str(video_path),
        "frames_processed": len(frame_times_ms),
        "warmup_frames": warmup,
        "aggregate": compute_stats(frame_times_ms),
        "avg_fps": fps,
        "median_fps": median_fps(frame_times_ms),
        "frame_sizes": [
            {
                "input_h": input_h,
                "input_w": input_w,
                "proc_h": proc_h,
                "proc_w": proc_w,
            }
            for input_h, input_w, proc_h, proc_w in unique_sizes
        ],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark detect+embedding latency for the current FRS InsightFace pipeline."
    )
    parser.add_argument(
        "--model",
        default="buffalo_sc",
        choices=["buffalo_sc", "buffalo_s", "buffalo_l"],
        help="InsightFace buffalo model to use.",
    )
    parser.add_argument(
        "--images",
        type=Path,
        help="Image file or directory with local sample images.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        help="Video file for headless FPS/frame-time benchmark.",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=3,
        help="Number of timed repeats per image.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Number of warmup passes before timed runs.",
    )
    parser.add_argument(
        "--frame-limit",
        type=int,
        default=None,
        help="Optional max frames to benchmark from video.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON instead of table output.",
    )
    args = parser.parse_args()
    if not args.images and not args.video:
        parser.error("At least one of --images or --video is required.")
    return args


def main() -> int:
    args = parse_args()
    import insightface
    from client.client_recognition import ClientRecognitionEngine

    engine = ClientRecognitionEngine(model_name=args.model, liveness_enabled=False)
    if not engine.load_model(args.model):
        raise RuntimeError(f"Failed to load model: {args.model}")

    environment = environment_snapshot(
        {
            "insightface": insightface.__version__,
            "model": args.model,
            "ctx_id": engine.CTX_ID,
            "det_size": list(engine.DETECTION_SIZE),
            "det_thresh": engine.DET_CONFIDENCE_THRESHOLD,
            "max_process_dim": engine.MAX_PROCESS_DIM,
        }
    )
    scope = benchmark_scope(
        "headless inference only, no GUI, no camera capture, no drawing, no database search"
    )

    results: dict[str, object] = {"environment": environment}

    try:
        if args.images:
            image_paths = validate_image_paths(args.images)
            results["images"] = benchmark_images(engine, image_paths, args.warmup, args.repeat)

        if args.video:
            video_path = validate_video_path(args.video)
            results["video"] = benchmark_video(engine, video_path, args.frame_limit, args.warmup)
    finally:
        engine.cleanup()

    payload = {**results, **scope}
    save_json_result("benchmark_inference", payload)

    if args.json:
        print_json(payload)
        return 0

    print_json({"environment": environment, **scope})
    if "images" in results:
        image_result = results["images"]
        assert isinstance(image_result, dict)
        aggregate = image_result["aggregate"]
        assert isinstance(aggregate, dict)
        image_rows = [
            {
                "samples": len(image_result["sample_map"]),
                "runs": aggregate["runs"],
                "mean_ms": aggregate["mean_ms"],
                "median_ms": aggregate["median_ms"],
                "p95_ms": aggregate["p95_ms"],
                "min_ms": aggregate["min_ms"],
                "max_ms": aggregate["max_ms"],
            }
        ]
        save_csv_rows("benchmark_inference_images", image_rows)
        print_table(
            "Image Inference Benchmark",
            image_rows,
        )

    if "video" in results:
        video_result = results["video"]
        assert isinstance(video_result, dict)
        aggregate = video_result["aggregate"]
        assert isinstance(aggregate, dict)
        video_rows = [
            {
                "frames": video_result["frames_processed"],
                "mean_ms": aggregate["mean_ms"],
                "median_ms": aggregate["median_ms"],
                "p95_ms": aggregate["p95_ms"],
                "min_ms": aggregate["min_ms"],
                "max_ms": aggregate["max_ms"],
                "avg_fps": video_result["avg_fps"],
                "median_fps": video_result["median_fps"],
            }
        ]
        save_csv_rows("benchmark_inference_video", video_rows)
        print_table(
            "Video/FPS Benchmark",
            video_rows,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
