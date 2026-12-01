"""Unit and integration tests for automatic car dashboard / hood exclusion."""

import pathlib

import numpy as np

from lanevision.core.hood_detector import HoodMaskDetector
from lanevision.core.twinlite_detector import TwinLiteLaneDetector

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent.parent
MODELS_DIR = ROOT_DIR / "models"


def test_dark_dashboard_detected_immediately() -> None:
    det = HoodMaskDetector()
    # Bright sky + exterior road down to y=0.74, dark dashboard below y=0.74
    img = np.full((360, 640, 3), 175, dtype=np.uint8)
    img[:160, :, :] = [220, 200, 180]
    img[int(360 * 0.74) :, :, :] = [32, 34, 38]

    for _ in range(3):
        ratio = det.update(img, horizon_ratio=0.46)

    assert 0.68 <= ratio <= 0.77


def test_open_road_without_dashboard_not_masked() -> None:
    det = HoodMaskDetector()
    # Textured open road all the way to bottom (no dashboard)
    rng = np.random.default_rng(42)
    img = rng.integers(110, 155, size=(360, 640, 3), dtype=np.uint8)
    img[:160, :, :] = [215, 200, 185]

    for _ in range(5):
        ratio = det.update(img, horizon_ratio=0.46)

    assert ratio >= 0.94


def test_moving_road_with_static_hood_locks_on() -> None:
    det = HoodMaskDetector()
    rng = np.random.default_rng(7)
    base = np.full((360, 640, 3), 140, dtype=np.uint8)
    base[:160, :, :] = [210, 200, 190]
    base[270:, :, :] = [55, 58, 62]  # static hood below y=0.75

    for step in range(6):
        frame = base.copy()
        # Simulate moving road texture in y=[160..270]
        frame[160:270, :, :] = rng.integers(100, 190, size=(110, 640, 3), dtype=np.uint8)
        ratio = det.update(frame, horizon_ratio=0.46)

    assert 0.70 <= ratio <= 0.78


def test_twinlite_respects_hood_cutoff_mask() -> None:
    twin = TwinLiteLaneDetector(MODELS_DIR / "twinlite.tflite")
    img = np.full((360, 640, 3), 140, dtype=np.uint8)
    da_mask, ll_mask, _ = twin.segment(img, hood_cutoff_ratio=0.72)
    cut_y = int(round(360 * 0.72))
    assert not np.any(da_mask[cut_y:, :])
    assert not np.any(ll_mask[cut_y:, :])
