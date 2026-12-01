"""Smoke test for OpenVINO GPU/CPU InferenceEngine with UFLD + YOLO11n/YOLO11s."""

import pathlib

import numpy as np

from lanevision.core.pipeline import PerceptionPipeline
from lanevision.core.types import SpeedState

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent.parent
MODELS_DIR = ROOT_DIR / "models"


def test_ufld_and_yolo11_pipeline_smoke() -> None:
    ufld = MODELS_DIR / "ufld.tflite"
    y11s = MODELS_DIR / "yolo11s_640x384.onnx"
    y11n = MODELS_DIR / "yolo11n_640x384.onnx"
    assert ufld.exists()
    assert y11s.exists()
    assert y11n.exists()

    pipe = PerceptionPipeline(y11s, ufld, async_lane=False)
    try:
        img = np.full((360, 640, 3), 90, dtype=np.uint8)
        img[:160, :, :] = [210, 200, 190]
        spd = SpeedState(speed_kmh=60.0, is_hold=False, is_braking=False, has_gps_fix=True, source="test")
        snap = pipe.process_frame(img, spd, active_source="test")
        assert snap.diagnostics.yolo_ms > 0.0
        assert snap.diagnostics.lane_ms > 0.0
        assert "OpenVINO" in snap.diagnostics.backend

        # Switch to fast YOLO11n profile
        prof = pipe.switch_vehicle_model("fast")
        assert prof == "fast"
        snap2 = pipe.process_frame(img, spd, active_source="test")
        assert snap2.diagnostics.yolo_ms > 0.0
    finally:
        pipe.close()
