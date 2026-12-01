"""TwinLiteNet LiteRT drivable-area & lane-line segmentation detector."""

from __future__ import annotations

import pathlib
from typing import Any

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter


class TwinLiteLaneDetector:
    """Runs TwinLiteNet [1, 3, 360, 640] RGB x/255 -> (drivable_mask, lane_mask)."""

    WIDTH = 640
    HEIGHT = 360

    def __init__(self, model_path: str | pathlib.Path, num_threads: int = 4) -> None:
        self.model_path = pathlib.Path(model_path)
        self._interpreter = Interpreter(model_path=str(self.model_path), num_threads=num_threads)
        self._interpreter.allocate_tensors()
        self._in_detail: dict[str, Any] = self._interpreter.get_input_details()[0]
        outs = sorted(self._interpreter.get_output_details(), key=lambda o: o["index"])
        if len(outs) < 2:
            raise RuntimeError(f"Expected 2 output tensors from TwinLiteNet, got {len(outs)}")
        self._out_da_detail = outs[0]
        self._out_ll_detail = outs[1]
        self.backend_name = "LiteRT CPU (XNNPACK)"

        self._input_buf = np.empty((1, 3, self.HEIGHT, self.WIDTH), dtype=np.float32)

    def segment(
        self, frame_bgr: np.ndarray, hood_cutoff_ratio: float = 0.98
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run segmentation on BGR frame; masks out dashboard below hood_cutoff_ratio."""
        if frame_bgr.shape[1] != self.WIDTH or frame_bgr.shape[0] != self.HEIGHT:
            resized = cv2.resize(frame_bgr, (self.WIDTH, self.HEIGHT), interpolation=cv2.INTER_LINEAR)
        else:
            resized = frame_bgr

        frame_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        # Convert HWC uint8 [360, 640, 3] -> NCHW float32 [1, 3, 360, 640] normalized x/255
        np.multiply(frame_rgb.transpose(2, 0, 1), 1.0 / 255.0, out=self._input_buf[0], dtype=np.float32)

        self._interpreter.set_tensor(self._in_detail["index"], self._input_buf)
        self._interpreter.invoke()

        da_logits = self._interpreter.get_tensor(self._out_da_detail["index"])[0]  # [2, 360, 640]
        ll_logits = self._interpreter.get_tensor(self._out_ll_detail["index"])[0]  # [2, 360, 640]

        da_mask = da_logits[1] > da_logits[0]
        ll_mask = ll_logits[1] > ll_logits[0]
        cut_y = max(0, min(self.HEIGHT, int(round(self.HEIGHT * hood_cutoff_ratio))))
        if cut_y < self.HEIGHT:
            da_mask[cut_y:, :] = False
            ll_mask[cut_y:, :] = False
        return da_mask, ll_mask, frame_rgb
