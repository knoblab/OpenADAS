"""FastAPI backend orchestrating Demo, Video Upload, Webcam, and USB Phone sources."""

from __future__ import annotations

import asyncio
import base64
import json
import pathlib
import shutil
import threading
import time
from contextlib import asynccontextmanager
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from dataclasses import replace

from lanevision.core.auto_calibrator import default_hfov_for_source
from lanevision.core.demo_simulator import DemoHighwaySimulator
from lanevision.core.pipeline import PerceptionPipeline
from lanevision.core.speed_fusion import SpeedSensorFusion
from lanevision.core.types import (
    CalibrationConfig,
    DiagnosticsState,
    DrivingSceneSnapshot,
    ProximityLevel,
    SpeedState,
)
from lanevision.sources.adb_bridge import get_adb_status, setup_usb_reverse
from lanevision.sources.video_source import VideoFileSource
from lanevision.sources.webcam_source import WebcamSource, list_available_webcams

PC_DIR = pathlib.Path(__file__).resolve().parent.parent
ROOT_DIR = PC_DIR.parent
MODELS_DIR = ROOT_DIR / "models"
UPLOADS_DIR = PC_DIR / "uploads"
WEB_DIR = pathlib.Path(__file__).resolve().parent / "web"

TARGET_FPS = 15.0
TARGET_FRAME_INTERVAL_S = 1.0 / TARGET_FPS


class SourceRequest(BaseModel):
    mode: str  # "demo" | "video" | "webcam" | "usb_phone"
    camera_index: int = 0


class VideoControlRequest(BaseModel):
    action: str | None = None
    seek_ratio: float | None = None
    rate: float | None = None
    loop: bool | None = None


class CalibrationRequest(BaseModel):
    horizon_ratio: float | None = None
    mount_height_m: float | None = None
    hfov_deg: float | None = None
    horizontal_offset: float | None = None
    manual_speed_kmh: float | None = None
    clear_manual_speed: bool = False
    auto_hood_mask: bool | None = None
    hood_cutoff_ratio: float | None = None
    auto_calibrate: bool | None = None


class AdbConnectRequest(BaseModel):
    port: int = 8000
    launch_browser: bool = True


class ModelProfileRequest(BaseModel):
    profile: str  # "accurate" | "fast"


class AppEngine:
    """Thread-safe runtime state shared between FastAPI routes and worker loop."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.mode: str = "idle"
        self.calibration = CalibrationConfig()
        self.demo = DemoHighwaySimulator()
        self.video = VideoFileSource()
        self.webcam = WebcamSource()
        self.speed_fusion = SpeedSensorFusion()
        self._pipeline: PerceptionPipeline | None = None
        self._pipeline_error: str | None = None

        self.phone_frame_bgr: np.ndarray | None = None
        self.phone_frame_ts: float = 0.0
        self.phone_gps_mps: float | None = None
        self.phone_accel_mps2: float | None = None
        self.phone_connected: bool = False

        self.latest_snapshot: DrivingSceneSnapshot = self._idle_snapshot("idle")
        self.latest_snapshot_dict: dict[str, Any] = self.latest_snapshot.to_dict()
        self.latest_jpeg_b64: str | None = None
        self.snapshot_seq: int = 0
        self._last_video_frame_id: int | None = None
        self._cal_version: int = 0
        self._last_proc_cal_ver: int = -1
        self._last_jpeg_encode_s: float = 0.0
        self._last_webcam_ts_s: float | None = None
        self._last_phone_ts_s: float | None = None
        self._stop_worker = threading.Event()
        self._ws_views: dict[int, tuple[str, bool]] = {}  # id(ws) -> (view_mode, show_pip)

    def _idle_snapshot(self, source: str = "idle") -> DrivingSceneSnapshot:
        kmh = max(0.0, self.calibration.manual_speed_kmh) if self.calibration.manual_speed_kmh is not None else 0.0
        return DrivingSceneSnapshot(
            timestamp_ms=int(time.time() * 1000),
            speed=SpeedState(
                speed_kmh=round(kmh, 1),
                is_hold=kmh < 1.0,
                is_braking=False,
                has_gps_fix=False,
                source=source,
            ),
            vehicles=[],
            lanes=[],
            drivable_polygon=[],
            lead_distance_m=None,
            lead_proximity=ProximityLevel.SAFE,
            diagnostics=DiagnosticsState(
                pipeline_fps=0.0,
                yolo_ms=0.0,
                lane_ms=0.0,
                backend="Idle",
                active_source=source,
                thermal_hint="NORMAL",
            ),
            calibration=self.calibration,
        )

    def get_pipeline(self) -> PerceptionPipeline | None:
        if self._pipeline is None and self._pipeline_error is None:
            # Default to YOLO11n Fast (45-55+ FPS, SD865 equivalent); user can toggle YOLO11s Accurate
            v_path = MODELS_DIR / "yolo11n_640x384.onnx"
            if not v_path.exists():
                v_path = MODELS_DIR / "yolo11s_640x384.onnx"
            if not v_path.exists():
                v_path = MODELS_DIR / "yolox_tiny.tflite"

            l_path = MODELS_DIR / "ufld.tflite"
            if not l_path.exists():
                l_path = MODELS_DIR / "twinlite.tflite"

            if v_path.exists() and l_path.exists():
                self._pipeline = PerceptionPipeline(v_path, l_path, lane_every_n_frames=3)
                self._pipeline.update_calibration(self.calibration)
            else:
                self._pipeline_error = "Model files missing in models/"
        return self._pipeline

    def set_mode(self, mode: str, camera_index: int = 0) -> dict[str, Any]:
        if mode not in ("idle", "demo", "video", "webcam", "usb_phone"):
            raise ValueError(f"Unsupported mode: {mode}")
        if mode == "webcam":
            self.webcam.open(camera_index)
        else:
            self.webcam.close()

        with self.lock:
            self.mode = mode
            self.speed_fusion.reset()
            self._last_webcam_ts_s = None
            self._last_phone_ts_s = None
            self._last_video_frame_id = None
            self._cal_version += 1
            src_aspect = self.video.src_aspect_ratio if mode == "video" else (16.0 / 9.0)
            if self.calibration.auto_calibrate:
                self.calibration = replace(
                    self.calibration,
                    src_aspect_ratio=src_aspect,
                    hfov_deg=default_hfov_for_source(mode, src_aspect),
                )
            else:
                self.calibration = replace(self.calibration, src_aspect_ratio=src_aspect)

            if self._pipeline is not None:
                self._pipeline.reset_tracking()
                self._pipeline.update_calibration(self.calibration)
            if mode in ("idle", "usb_phone", "demo"):
                self.latest_jpeg_b64 = None
            if mode in ("idle", "usb_phone"):
                self.latest_snapshot = self._idle_snapshot(mode)
                self.latest_snapshot_dict = self.latest_snapshot.to_dict()
            self.snapshot_seq += 1
        return {"mode": self.mode, "video": self.video.metadata()}

    def update_calibration(self, req: CalibrationRequest) -> CalibrationConfig:
        with self.lock:
            c = self.calibration
            manual = None if req.clear_manual_speed else (
                req.manual_speed_kmh if req.manual_speed_kmh is not None else c.manual_speed_kmh
            )
            self.calibration = CalibrationConfig(
                horizon_ratio=req.horizon_ratio if req.horizon_ratio is not None else c.horizon_ratio,
                mount_height_m=req.mount_height_m if req.mount_height_m is not None else c.mount_height_m,
                hfov_deg=req.hfov_deg if req.hfov_deg is not None else c.hfov_deg,
                horizontal_offset=(
                    req.horizontal_offset if req.horizontal_offset is not None else c.horizontal_offset
                ),
                manual_speed_kmh=manual,
                auto_hood_mask=req.auto_hood_mask if req.auto_hood_mask is not None else c.auto_hood_mask,
                hood_cutoff_ratio=(
                    req.hood_cutoff_ratio if req.hood_cutoff_ratio is not None else c.hood_cutoff_ratio
                ),
                auto_calibrate=req.auto_calibrate if req.auto_calibrate is not None else c.auto_calibrate,
                src_aspect_ratio=c.src_aspect_ratio,
            )
            self._cal_version += 1
            if self._pipeline is not None:
                self._pipeline.update_calibration(self.calibration)
            if self.mode == "demo":
                self.latest_snapshot = self.demo.step(self.calibration)
                self.latest_snapshot_dict = self.latest_snapshot.to_dict()
            elif self.mode == "idle" or (self.mode == "usb_phone" and self.phone_frame_bgr is None):
                self.latest_snapshot = self._idle_snapshot(self.mode)
                self.latest_snapshot_dict = self.latest_snapshot.to_dict()
            self.snapshot_seq += 1
            return self.calibration

    def _desired_video_quality(self) -> tuple[str, int] | None:
        """Return None (skip JPEG), 'pip' (320x180), or 'full' (640x360) based on connected UIs."""
        if not self._ws_views:
            return None
        need_full = any(vm in ("ar", "split") for vm, _ in self._ws_views.values())
        if need_full:
            return ("full", 15)
        need_pip = any(pip for _, pip in self._ws_views.values())
        if need_pip:
            return ("pip", 12)
        return None

    def step_once(self) -> None:
        with self.lock:
            mode = self.mode
            cal = self.calibration
            cal_ver = self._cal_version
            vid_req = self._desired_video_quality()

        if mode == "idle":
            if self.latest_snapshot.diagnostics.active_source == "idle" and cal_ver == self._last_proc_cal_ver:
                return
            snap = self._idle_snapshot("idle")
            snap_dict = snap.to_dict()
            with self.lock:
                self.latest_snapshot = snap
                self.latest_snapshot_dict = snap_dict
                self.latest_jpeg_b64 = None
                self._last_proc_cal_ver = cal_ver
                self.snapshot_seq += 1
            return

        if mode == "demo":
            snap = self.demo.step(cal)
            snap_dict = snap.to_dict()
            with self.lock:
                self.latest_snapshot = snap
                self.latest_snapshot_dict = snap_dict
                self.latest_jpeg_b64 = None
                self.snapshot_seq += 1
            return

        frame_bgr: np.ndarray | None = None
        pipeline = self.get_pipeline() if mode in ("video", "webcam", "usb_phone") else None

        if mode == "video":
            frame_bgr = self.video.read_frame()
            frame_dt_s = self.video.last_frame_dt_s
            if (
                frame_bgr is not None
                and frame_dt_s == 0.0
                and id(frame_bgr) == self._last_video_frame_id
                and cal_ver == self._last_proc_cal_ver
                and (vid_req is None or self.latest_jpeg_b64 is not None)
            ):
                return
            if cal.manual_speed_kmh is not None:
                speed_state = self.speed_fusion.update(
                    manual_speed_kmh=cal.manual_speed_kmh, source_label="video"
                )
            elif frame_bgr is not None and pipeline is not None:
                vis_mps = pipeline.estimate_vision_speed_mps(frame_bgr, frame_dt_s)
                speed_state = self.speed_fusion.update(
                    gps_speed_mps=vis_mps, source_label="vision"
                )
            else:
                speed_state = self.speed_fusion.update(manual_speed_kmh=0.0, source_label="video")
        elif mode == "webcam":
            frame_bgr = self.webcam.read_frame()
            now_cam = time.monotonic()
            cam_dt = 0.067 if self._last_webcam_ts_s is None else max(0.01, min(0.25, now_cam - self._last_webcam_ts_s))
            self._last_webcam_ts_s = now_cam
            if cal.manual_speed_kmh is not None:
                speed_state = self.speed_fusion.update(
                    manual_speed_kmh=cal.manual_speed_kmh, source_label="webcam"
                )
            elif frame_bgr is not None and pipeline is not None:
                vis_mps = pipeline.estimate_vision_speed_mps(frame_bgr, cam_dt)
                speed_state = self.speed_fusion.update(
                    gps_speed_mps=vis_mps, source_label="vision"
                )
            else:
                speed_state = self.speed_fusion.update(manual_speed_kmh=0.0, source_label="webcam")
        elif mode == "usb_phone":
            with self.lock:
                frame_bgr = self.phone_frame_bgr
                gps = self.phone_gps_mps
                accel = self.phone_accel_mps2
            now_ph = time.monotonic()
            ph_dt = 0.067 if self._last_phone_ts_s is None else max(0.01, min(0.25, now_ph - self._last_phone_ts_s))
            self._last_phone_ts_s = now_ph
            if gps is None and cal.manual_speed_kmh is None and frame_bgr is not None and pipeline is not None:
                vis_mps = pipeline.estimate_vision_speed_mps(frame_bgr, ph_dt)
                speed_state = self.speed_fusion.update(
                    gps_speed_mps=vis_mps, accel_forward_mps2=accel, source_label="vision"
                )
            else:
                speed_state = self.speed_fusion.update(
                    gps_speed_mps=gps,
                    accel_forward_mps2=accel,
                    manual_speed_kmh=cal.manual_speed_kmh,
                    source_label="usb_phone",
                )
        else:
            speed_state = SpeedState(0.0, True, False, False, mode)

        if frame_bgr is None:
            snap = self._idle_snapshot(mode)
            snap_dict = snap.to_dict()
            with self.lock:
                self.latest_snapshot = snap
                self.latest_snapshot_dict = snap_dict
            return

        if pipeline is not None:
            snap = pipeline.process_frame(frame_bgr, speed_state, active_source=mode)
        else:
            snap = self._idle_snapshot(mode)
        snap_dict = snap.to_dict()

        now_s = time.monotonic()
        jpeg_b64: str | None = self.latest_jpeg_b64
        if vid_req is None:
            jpeg_b64 = None
        else:
            kind, max_hz = vid_req
            if now_s - self._last_jpeg_encode_s >= (1.0 / max_hz):
                if kind == "pip":
                    small = cv2.resize(frame_bgr, (320, 180), interpolation=cv2.INTER_AREA)
                    ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
                else:
                    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
                if ok:
                    jpeg_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
                    self._last_jpeg_encode_s = now_s

        with self.lock:
            self.latest_snapshot = snap
            self.latest_snapshot_dict = snap_dict
            self.latest_jpeg_b64 = jpeg_b64
            if mode == "video":
                self._last_video_frame_id = id(frame_bgr)
            self._last_proc_cal_ver = cal_ver
            self.snapshot_seq += 1


def create_app() -> FastAPI:
    engine = AppEngine()

    def perception_thread() -> None:
        while not engine._stop_worker.is_set():
            t0 = time.monotonic()
            try:
                engine.step_once()
            except Exception as exc:
                print(f"[LaneVision] worker error: {exc}")
            elapsed = time.monotonic() - t0
            if engine.mode in ("idle", "demo"):
                time.sleep(max(0.03, TARGET_FRAME_INTERVAL_S - elapsed))
            else:
                remaining = TARGET_FRAME_INTERVAL_S - elapsed
                if remaining > 0.001:
                    time.sleep(remaining)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        worker = threading.Thread(target=perception_thread, daemon=True)
        worker.start()
        try:
            yield
        finally:
            engine._stop_worker.set()
            worker.join(timeout=1.5)
            if engine._pipeline is not None:
                engine._pipeline.close()
            engine.video.close()
            engine.webcam.close()

    app = FastAPI(title="LaneVision PC", lifespan=lifespan)
    app.state.engine = engine

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/phone-cam")
    async def phone_cam() -> FileResponse:
        return FileResponse(WEB_DIR / "phone_cam.html")

    @app.get("/api/status")
    async def api_status() -> JSONResponse:
        with engine.lock:
            return JSONResponse(
                {
                    "mode": engine.mode,
                    "phone_connected": engine.phone_connected,
                    "video": engine.video.metadata(),
                    "snapshot": engine.latest_snapshot.to_dict(),
                }
            )

    @app.post("/api/source")
    async def api_set_source(req: SourceRequest) -> JSONResponse:
        try:
            res = await asyncio.to_thread(engine.set_mode, req.mode, req.camera_index)
            return JSONResponse({"ok": True, **res})
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/upload-video")
    async def api_upload_video(file: UploadFile = File(...)) -> JSONResponse:
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        safe_name = pathlib.Path(file.filename or "upload.mp4").name
        dest = UPLOADS_DIR / safe_name
        with dest.open("wb") as out:
            shutil.copyfileobj(file.file, out)
        meta = await asyncio.to_thread(engine.video.open, dest)
        await asyncio.to_thread(engine.set_mode, "video")
        return JSONResponse({"ok": True, "mode": "video", "video": meta})

    @app.post("/api/video/control")
    async def api_video_control(req: VideoControlRequest) -> JSONResponse:
        meta = await asyncio.to_thread(
            engine.video.control, req.action, req.seek_ratio, req.rate, req.loop
        )
        with engine.lock:
            engine._last_video_frame_id = None
            engine.snapshot_seq += 1
        return JSONResponse({"ok": True, "video": meta})

    @app.post("/api/calibration")
    async def api_calibration(req: CalibrationRequest) -> JSONResponse:
        cal = engine.update_calibration(req)
        return JSONResponse({"ok": True, "calibration": cal.__dict__})

    @app.post("/api/model-profile")
    async def api_model_profile(req: ModelProfileRequest) -> JSONResponse:
        p = engine.get_pipeline()
        if p is None:
            return JSONResponse({"ok": False, "error": "Pipeline not ready"}, status_code=400)
        prof = await asyncio.to_thread(p.switch_vehicle_model, req.profile)
        return JSONResponse({"ok": True, "profile": prof})

    @app.get("/api/webcams")
    async def api_webcams() -> JSONResponse:
        cams = await asyncio.to_thread(list_available_webcams)
        return JSONResponse({"webcams": cams})

    @app.get("/api/adb/status")
    async def api_adb_status() -> JSONResponse:
        status = await asyncio.to_thread(get_adb_status)
        return JSONResponse(status)

    @app.post("/api/adb/connect")
    async def api_adb_connect(req: AdbConnectRequest) -> JSONResponse:
        res = await asyncio.to_thread(setup_usb_reverse, req.port, req.launch_browser)
        if res.get("ok"):
            await asyncio.to_thread(engine.set_mode, "usb_phone")
        return JSONResponse(res)

    @app.websocket("/ws/scene")
    async def ws_scene(ws: WebSocket) -> None:
        await ws.accept()
        ws_id = id(ws)
        with engine.lock:
            engine._ws_views[ws_id] = ("3d", True)

        async def recv_loop() -> None:
            try:
                while True:
                    txt = await ws.receive_text()
                    data = json.loads(txt)
                    vm = str(data.get("view", "3d"))
                    pip = bool(data.get("pip", True))
                    with engine.lock:
                        engine._ws_views[ws_id] = (vm, pip)
            except Exception:
                return

        recv_task = asyncio.create_task(recv_loop())
        last_sent_seq = -1
        last_sent_video_meta: dict[str, Any] | None = None
        try:
            while True:
                payload = None
                with engine.lock:
                    seq = engine.snapshot_seq
                    video_meta = engine.video.metadata() if engine.mode == "video" else None
                    if seq != last_sent_seq or video_meta != last_sent_video_meta:
                        payload = {
                            "snapshot": engine.latest_snapshot_dict,
                            "frame_jpeg_b64": engine.latest_jpeg_b64,
                            "video": video_meta,
                            "phone_connected": engine.phone_connected,
                        }
                        last_sent_seq = seq
                        last_sent_video_meta = video_meta
                if payload is not None:
                    await ws.send_json(payload)
                await asyncio.sleep(0.064)
        except WebSocketDisconnect:
            return
        except Exception:
            return
        finally:
            recv_task.cancel()
            with engine.lock:
                engine._ws_views.pop(ws_id, None)

    @app.websocket("/ws/phone-ingest")
    async def ws_phone_ingest(ws: WebSocket) -> None:
        await ws.accept()
        with engine.lock:
            engine.phone_connected = True
        try:
            while True:
                msg = await ws.receive()
                if "bytes" in msg and msg["bytes"] is not None:
                    arr = np.frombuffer(msg["bytes"], dtype=np.uint8)
                    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if img is not None:
                        if img.shape[1] != 640 or img.shape[0] != 360:
                            img = cv2.resize(img, (640, 360), interpolation=cv2.INTER_LINEAR)
                        with engine.lock:
                            engine.phone_frame_bgr = img
                            engine.phone_frame_ts = time.monotonic()
                elif "text" in msg and msg["text"] is not None:
                    try:
                        data = json.loads(msg["text"])
                        with engine.lock:
                            if "speed_mps" in data and data["speed_mps"] is not None:
                                engine.phone_gps_mps = float(data["speed_mps"])
                            if "accel_z" in data and data["accel_z"] is not None:
                                engine.phone_accel_mps2 = float(data["accel_z"])
                    except Exception:
                        pass
        except WebSocketDisconnect:
            pass
        finally:
            with engine.lock:
                engine.phone_connected = False

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    return app


app = create_app()
