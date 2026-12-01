"""Unit tests for SpeedSensorFusion."""

from lanevision.core.speed_fusion import SpeedSensorFusion


def test_speed_fusion_and_hold_transition() -> None:
    fusion = SpeedSensorFusion()
    s1 = fusion.update(now_s=1.0, gps_speed_mps=15.0, accel_forward_mps2=0.0)
    assert s1.speed_kmh > 10.0
    assert s1.is_hold is False

    # Drop to 0 m/s for > 1.2s -> should engage HOLD
    fusion.update(now_s=2.0, gps_speed_mps=0.0, accel_forward_mps2=-2.5)
    fusion.update(now_s=2.5, gps_speed_mps=0.0, accel_forward_mps2=0.0)
    s_hold = fusion.update(now_s=4.5, gps_speed_mps=0.0, accel_forward_mps2=0.0)
    assert s_hold.is_hold is True
    assert s_hold.speed_kmh == 0.0
