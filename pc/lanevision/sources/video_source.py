"""Thread-safe OpenCV video file reader with play/pause, seek, rate, and loop."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import threading
import time
from typing import Any

import cv2
import numpy as np


class VideoFileSource:
    """Streams resized 640x360 BGR frames from an uploaded or local video file."""

    TARGET_W = 640
    TARGET_H = 360

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cap: cv2.VideoCapture | None = None
        self._path: pathlib.Path | None = None
        self._fps: float = 30.0
        self._total_frames: int = 0
        self._current_frame: int = 0
        self._playing: bool = True
        self._loop: bool = True
        self._rate: float = 1.0
        self._last_read_s: float = 0.0
        self._last_frame_dt_s: float = 0.0
        self._last_bgr: np.ndarray | None = None
        self.src_aspect_ratio: float = 16.0 / 9.0

    @property
    def last_frame_dt_s(self) -> float:
        with self._lock:
            return self._last_frame_dt_s

    def open(self, path: str | pathlib.Path) -> dict[str, Any]:
        p = pathlib.Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Video not found: {p}")
        probe = cv2.VideoCapture(str(p))
        if not probe.isOpened():
            probe.release()
            raise RuntimeError(f"Failed to open video: {p}")
        orig_w = float(probe.get(cv2.CAP_PROP_FRAME_WIDTH) or 640.0)
        orig_h = float(probe.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360.0)
        aspect = orig_w / max(1.0, orig_h)
        probe.release()

        play_path = self._ensure_fast_proxy(p, orig_w)
        cap = cv2.VideoCapture(str(play_path))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open video: {play_path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = 30.0 if not fps or fps <= 1.0 or fps > 120.0 else float(fps)
        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
        ok, first = cap.read()
        first_resized = (
            cv2.resize(first, (self.TARGET_W, self.TARGET_H), interpolation=cv2.INTER_LINEAR)
            if ok and first is not None
            else np.zeros((self.TARGET_H, self.TARGET_W, 3), dtype=np.uint8)
        )
        with self._lock:
            if self._cap is not None:
                self._cap.release()
            self._cap = cap
            self._path = p
            self._fps = fps
            self._total_frames = total
            self._current_frame = 0
            self._playing = True
            self._last_read_s = time.monotonic()
            self._last_bgr = first_resized
            self.src_aspect_ratio = aspect
        return self.metadata()

    def _ensure_fast_proxy(self, src: pathlib.Path, orig_w: float) -> pathlib.Path:
        if orig_w <= 960.0:
            return src
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            return src
        proxy_dir = src.parent / ".proxy"
        proxy_dir.mkdir(parents=True, exist_ok=True)
        proxy = proxy_dir / f"{src.stem}_800x450.mp4"
        if proxy.exists() and proxy.stat().st_size > 10_000:
            return proxy
        tmp = proxy.with_suffix(".tmp.mp4")
        res = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(src),
                "-vf",
                "scale=800:450",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "22",
                "-an",
                str(tmp),
            ],
            capture_output=True,
            timeout=120,
            check=False,
        )
        if res.returncode == 0 and tmp.exists() and tmp.stat().st_size > 10_000:
            tmp.replace(proxy)
            return proxy
        tmp.unlink(missing_ok=True)
        return src

    def close(self) -> None:
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            self._last_bgr = None

    def control(
        self,
        action: str | None = None,
        seek_ratio: float | None = None,
        rate: float | None = None,
        loop: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if action == "play":
                self._playing = True
                self._last_read_s = time.monotonic()
            elif action == "pause":
                self._playing = False
            elif action == "toggle":
                self._playing = not self._playing
                self._last_read_s = time.monotonic()
            if rate is not None:
                self._rate = max(0.25, min(4.0, float(rate)))
            if loop is not None:
                self._loop = bool(loop)
            if seek_ratio is not None and self._cap is not None:
                ratio = max(0.0, min(1.0, float(seek_ratio)))
                target = int(ratio * max(0, self._total_frames - 1))
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                ok, frame = self._cap.read()
                if ok and frame is not None:
                    self._last_bgr = cv2.resize(
                        frame, (self.TARGET_W, self.TARGET_H), interpolation=cv2.INTER_LINEAR
                    )
                    self._current_frame = target
        return self.metadata()

    def read_frame(self) -> np.ndarray | None:
        with self._lock:
            if self._cap is None:
                self._last_frame_dt_s = 0.0
                return None
            if not self._playing:
                self._last_frame_dt_s = 0.0
                return self._last_bgr

            now = time.monotonic()
            frame_interval = 1.0 / (self._fps * self._rate)
            elapsed = now - self._last_read_s
            if elapsed < frame_interval and self._last_bgr is not None:
                self._last_frame_dt_s = 0.0
                return self._last_bgr

            advance = max(1, min(4, int(min(0.25, elapsed) / frame_interval)))
            self._last_read_s = now

            for _ in range(advance - 1):
                if not self._cap.grab():
                    if self._loop:
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    else:
                        self._playing = False
                        self._last_frame_dt_s = 0.0
                        return self._last_bgr

            ok, frame = self._cap.read()
            if not ok or frame is None:
                if self._loop:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = self._cap.read()
                    self._current_frame = 0
                else:
                    self._playing = False
                    self._last_frame_dt_s = 0.0
                    return self._last_bgr

            if ok and frame is not None:
                self._current_frame = int(self._cap.get(cv2.CAP_PROP_POS_FRAMES))
                if frame.shape[1] == self.TARGET_W and frame.shape[0] == self.TARGET_H:
                    self._last_bgr = frame
                else:
                    self._last_bgr = cv2.resize(
                        frame, (self.TARGET_W, self.TARGET_H), interpolation=cv2.INTER_LINEAR
                    )
                self._last_frame_dt_s = advance / max(1.0, self._fps)
            else:
                self._last_frame_dt_s = 0.0
            return self._last_bgr

    def metadata(self) -> dict[str, Any]:
        with self._lock:
            duration_s = self._total_frames / max(1.0, self._fps)
            current_s = self._current_frame / max(1.0, self._fps)
            return {
                "loaded": self._cap is not None,
                "filename": self._path.name if self._path else None,
                "fps": round(self._fps, 2),
                "total_frames": self._total_frames,
                "current_frame": self._current_frame,
                "duration_s": round(duration_s, 2),
                "current_s": round(current_s, 2),
                "progress": round(self._current_frame / max(1, self._total_frames), 4),
                "playing": self._playing,
                "loop": self._loop,
                "rate": self._rate,
                "src_aspect_ratio": round(self.src_aspect_ratio, 4),
            }
