"""UVC webcam capture source (supports PC webcams & Android 14+ USB Webcam mode)."""

from __future__ import annotations

import threading

import cv2
import numpy as np


def list_available_webcams(max_index: int = 5) -> list[dict[str, object]]:
    found: list[dict[str, object]] = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)
            found.append({"index": idx, "label": f"Camera #{idx} ({w}x{h})"})
        cap.release()
    return found


class WebcamSource:
    """Thread-safe UVC webcam reader outputting 640x360 BGR frames."""

    TARGET_W = 640
    TARGET_H = 360

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cap: cv2.VideoCapture | None = None
        self._index: int = 0

    def open(self, index: int = 0) -> None:
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Unable to open webcam index {index}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.TARGET_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.TARGET_H)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        with self._lock:
            if self._cap is not None:
                self._cap.release()
            self._cap = cap
            self._index = index

    def close(self) -> None:
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None

    def read_frame(self) -> np.ndarray | None:
        with self._lock:
            if self._cap is None:
                return None
            ok, frame = self._cap.read()
            if not ok or frame is None:
                return None
            if frame.shape[1] != self.TARGET_W or frame.shape[0] != self.TARGET_H:
                return cv2.resize(frame, (self.TARGET_W, self.TARGET_H), interpolation=cv2.INTER_LINEAR)
            return frame
