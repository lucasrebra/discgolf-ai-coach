"""Per-frame pose latency on a real video. Decoding is timed separately."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ..config import PoseConfig
from ..video_processing.video_loader import VideoReader
from .mediapipe_estimator import MediaPipeEstimator


def benchmark_model(reader: VideoReader, cfg: PoseConfig, repeats: int = 1) -> dict[str, Any]:
    """Latency stats over ``repeats`` passes; the first frame of each pass (warm-up) is excluded."""
    latency_ms: list[float] = []
    warmup_ms: list[float] = []
    load_s: list[float] = []
    detected = frames = 0
    wall = 0.0
    for _ in range(repeats):
        t0 = time.perf_counter()
        with MediaPipeEstimator(cfg) as est:
            load_s.append(time.perf_counter() - t0)
            start = time.perf_counter()
            for i, fr in enumerate(reader):
                t = time.perf_counter()
                pose = est.process(fr)
                (latency_ms if i else warmup_ms).append((time.perf_counter() - t) * 1000)
                frames += 1
                detected += pose is not None
            wall += time.perf_counter() - start
    if not latency_ms:
        raise ValueError("benchmark needs a video with at least two decodable frames")
    arr = np.asarray(latency_ms)
    return {
        "model": cfg.model,
        "repeats": repeats,
        "frames_processed": frames,
        "detection_rate": detected / frames,
        "model_load_s": float(np.median(load_s)),
        "first_frame_ms": float(np.median(warmup_ms)),
        "latency_ms": {"mean": float(arr.mean()), "median": float(np.median(arr)),
                       "p95": float(np.percentile(arr, 95)), "max": float(arr.max())},
        "throughput_fps_including_decode": frames / wall,
    }
