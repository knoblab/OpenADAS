"""API & WebSocket tests for FastAPI LaneVision PC server."""

from fastapi.testclient import TestClient
import struct
import numpy as np

from lanevision.server import TARGET_FPS, TARGET_FRAME_INTERVAL_S, create_app


def test_server_fps_cap_constant() -> None:
    assert TARGET_FPS == 15.0
    assert abs(TARGET_FRAME_INTERVAL_S - (1.0 / 15.0)) < 1e-6


def test_static_vehicle_lvmesh_assets() -> None:
    app = create_app()
    with TestClient(app) as client:
        for asset in ("sedan_elantra_n.lvmesh", "suv_tucson.lvmesh"):
            r = client.get(f"/static/assets/{asset}")
            assert r.status_code == 200
            raw = r.content
            assert raw[:4] == b"LVM1"
            vert_count, idx_count, _ = struct.unpack("<III", raw[4:16])
            assert 1000 < vert_count < 65535
            assert idx_count % 3 == 0 and idx_count > 3000
            expected_len = 16 + vert_count * 7 * 4 + idx_count * 2
            assert len(raw) == expected_len
            verts = np.frombuffer(raw[16 : 16 + vert_count * 28], dtype="<f4").reshape(-1, 7)
            assert not np.isnan(verts).any() and not np.isinf(verts).any()
            assert -0.05 <= float(verts[:, 1].min()) <= 0.05
            head_z = verts[verts[:, 6] == 4.0, 2]
            tail_z = verts[verts[:, 6] == 2.0, 2]
            assert len(head_z) > 0 and float(head_z.max()) < -1.0
            assert len(tail_z) > 0 and float(tail_z.min()) > 1.0


def test_server_routes_and_ws_idle_default() -> None:
    app = create_app()
    with TestClient(app) as client:
        r_index = client.get("/")
        assert r_index.status_code == 200
        assert "LaneVision" in r_index.text

        r_phone = client.get("/phone-cam")
        assert r_phone.status_code == 200
        assert "ws/phone-ingest" in r_phone.text

        r_adb = client.get("/api/adb/status")
        assert r_adb.status_code == 200
        assert "adb_available" in r_adb.json()

        r_cal = client.post("/api/calibration", json={"horizon_ratio": 0.48, "manual_speed_kmh": 72.0})
        assert r_cal.status_code == 200
        assert r_cal.json()["calibration"]["horizon_ratio"] == 0.48

        with client.websocket_connect("/ws/scene") as ws:
            msg = ws.receive_json()
            assert "snapshot" in msg
            snap = msg["snapshot"]
            assert snap["diagnostics"]["active_source"] == "idle"
            assert snap["vehicles"] == []
            assert snap["lanes"] == []
            assert snap["speed"]["speed_kmh"] == 72.0
