"""Unified inference runtime: OpenVINO FP16 GPU + fused uint8 BGR preprocessing -> CPU -> LiteRT."""

from __future__ import annotations

import pathlib
import threading
from typing import Any

import numpy as np


class InferenceEngine:
    """Thread-safe inference wrapper preferring OpenVINO FP16 GPU with fused uint8 BGR->RGB/norm."""

    def __init__(
        self,
        model_path: str | pathlib.Path,
        prefer_gpu: bool = True,
        u8_bgr_preprocess: dict[str, Any] | None = None,
    ) -> None:
        self.model_path = pathlib.Path(model_path)
        self._lock = threading.Lock()
        self._ov_request: Any = None
        self._ov_input_name: str = ""
        self._ov_output_names: list[Any] = []
        self._litert: Any = None
        self._litert_in_idx: int = 0
        self._litert_out_details: list[dict[str, Any]] = []

        self.backend_name: str = "Unknown"
        self.accepts_u8_bgr: bool = False
        self.input_shape: tuple[int, ...] = ()
        self.output_shapes: list[tuple[int, ...]] = []

        self._init_engine(prefer_gpu, u8_bgr_preprocess)

    def _compile_ov(
        self,
        core: Any,
        ov_model: Any,
        dev: str,
        cache_dir: pathlib.Path,
    ) -> Any:
        cfg: dict[str, Any] = {
            "PERFORMANCE_HINT": "LATENCY",
            "CACHE_DIR": str(cache_dir),
        }
        if dev == "GPU":
            cfg["INFERENCE_PRECISION_HINT"] = "f16"
        return core.compile_model(ov_model, dev, cfg)

    def _init_engine(
        self,
        prefer_gpu: bool,
        u8_bgr_preprocess: dict[str, Any] | None,
    ) -> None:
        cache_dir = self.model_path.parent / ".ov_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)

        try:
            import openvino as ov
            from openvino.preprocess import ColorFormat, PrePostProcessor

            core = ov.Core()
            devices = core.available_devices
            order = ["GPU", "CPU"] if (prefer_gpu and "GPU" in devices) else ["CPU"]

            for dev in order:
                # 1) Try fused uint8 BGR NHWC GPU preprocessing first
                if u8_bgr_preprocess is not None:
                    try:
                        raw_model = core.read_model(str(self.model_path))
                        orig_shape = tuple(int(d) for d in raw_model.input(0).shape)
                        orig_is_nhwc = len(orig_shape) == 4 and orig_shape[-1] == 3
                        ppp = PrePostProcessor(raw_model)
                        ppp.input().tensor().set_element_type(ov.Type.u8).set_layout(
                            ov.Layout("NHWC")
                        ).set_color_format(ColorFormat.BGR)
                        prep = ppp.input().preprocess().convert_color(ColorFormat.RGB).convert_element_type(
                            ov.Type.f32
                        )
                        if "mean" in u8_bgr_preprocess:
                            prep = prep.mean(u8_bgr_preprocess["mean"])
                        if "scale" in u8_bgr_preprocess:
                            prep = prep.scale(u8_bgr_preprocess["scale"])
                        ppp.input().model().set_layout(
                            ov.Layout("NHWC" if orig_is_nhwc else "NCHW")
                        )
                        fused_model = ppp.build()
                        compiled = self._compile_ov(core, fused_model, dev, cache_dir)
                        self._ov_request = compiled.create_infer_request()
                        inp = compiled.input(0)
                        self._ov_input_name = inp.any_name
                        self.input_shape = tuple(int(d) for d in inp.shape)
                        self._ov_output_names = list(compiled.outputs)
                        self.output_shapes = [tuple(int(d) for d in o.shape) for o in compiled.outputs]
                        self.accepts_u8_bgr = True
                        self.backend_name = f"OpenVINO {dev} FP16" if dev == "GPU" else f"OpenVINO {dev}"
                        return
                    except Exception:
                        pass

                # 2) Fallback: standard float32 input on OpenVINO
                try:
                    raw_model = core.read_model(str(self.model_path))
                    compiled = self._compile_ov(core, raw_model, dev, cache_dir)
                    self._ov_request = compiled.create_infer_request()
                    inp = compiled.input(0)
                    self._ov_input_name = inp.any_name
                    self.input_shape = tuple(int(d) for d in inp.shape)
                    self._ov_output_names = list(compiled.outputs)
                    self.output_shapes = [tuple(int(d) for d in o.shape) for o in compiled.outputs]
                    self.accepts_u8_bgr = False
                    self.backend_name = f"OpenVINO {dev} FP16" if dev == "GPU" else f"OpenVINO {dev}"
                    return
                except Exception:
                    continue
        except Exception:
            pass

        # 3) Final fallback: LiteRT CPU for .tflite models
        from ai_edge_litert.interpreter import Interpreter

        it = Interpreter(model_path=str(self.model_path), num_threads=4)
        it.allocate_tensors()
        in_d = it.get_input_details()[0]
        out_ds = sorted(it.get_output_details(), key=lambda o: o["index"])
        self._litert = it
        self._litert_in_idx = int(in_d["index"])
        self._litert_out_details = out_ds
        self.input_shape = tuple(int(d) for d in in_d["shape"])
        self.output_shapes = [tuple(int(d) for d in o["shape"]) for o in out_ds]
        self.accepts_u8_bgr = False
        self.backend_name = "LiteRT CPU (XNNPACK)"

    def infer(self, x: np.ndarray) -> list[np.ndarray]:
        with self._lock:
            if self._ov_request is not None:
                res = self._ov_request.infer({self._ov_input_name: x})
                return [np.asarray(res[out]) for out in self._ov_output_names]

            self._litert.set_tensor(self._litert_in_idx, x)
            self._litert.invoke()
            return [
                np.asarray(self._litert.get_tensor(d["index"]))
                for d in self._litert_out_details
            ]
