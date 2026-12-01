"""Smoke test loading real YOLOX-Tiny + TwinLiteNet LiteRT models on PC."""

import pathlib

import numpy as np

from lanevision.core.pipeline import PerceptionPipeline
from lanevision.core.types import SpeedState

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent.parent
MODELS_DIR = ROOT_DIR / "models"


def test_real_litert_models_inference_smoke() -> None:
    yolox_path = MODELS_DIR / "yolox_tiny.tflite"
    twin_path = MODELS_DIR / "twinlite.tflite"
    assert yolox_path.exists()
    assert twin_path.exists()

    pipeline = PerceptionPipeline(yolox_path, twin_path, lane_every_n_frames=1)
    # Synthetic road-like 640x360 BGR image
    img = np.full((360, 640, 3), 90, dtype=np.uint8)
    img[:160, :, :] = [210, 200, 190]  # sky
    speed = SpeedState(speed_kmh=60.0, is_hold=False, is_braking=False, has_gps_fix=True, source="test")

    snap = pipeline.process_frame(img, speed, active_source="test")
    assert snap.diagnostics.yolo_ms > 0.0
    assert snap.diagnostics.lane_ms > 0.0
    assert snap.speed.speed_kmh == 60.0
    print(
        f"\n[PC Benchmark] YOLOX={snap.diagnostics.yolo_ms:.1f}ms, "
        f"TwinLite={snap.diagnostics.lane_ms:.1f}ms ({snap.diagnostics.backend})"
    )
