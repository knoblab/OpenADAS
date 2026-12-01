"""Export YOLO11n and YOLO11s to rectangular 640x384 ONNX for OpenVINO GPU & mobile."""

from __future__ import annotations

import pathlib
import shutil
import sys

from ultralytics import YOLO

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"


def export_variant(pt_name: str, out_name: str) -> None:
    dest = MODELS_DIR / out_name
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"[OK] {out_name} already exists ({dest.stat().st_size / 1_048_576:.2f} MB)")
        return

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[EXP] Exporting {pt_name} -> {out_name} (640x384) ...")
    model = YOLO(pt_name)
    exported = model.export(format="onnx", imgsz=[384, 640], opset=12, dynamic=False, simplify=True)
    src = pathlib.Path(str(exported))
    if not src.exists():
        raise RuntimeError(f"Expected exported ONNX at {src}")
    shutil.move(str(src), str(dest))
    # Clean up downloaded .pt weight in CWD if present
    pt_file = pathlib.Path(pt_name)
    if pt_file.exists():
        pt_file.unlink(missing_ok=True)
    print(f"[OK] Saved {out_name} ({dest.stat().st_size / 1_048_576:.2f} MB)")


def main() -> int:
    export_variant("yolo11n.pt", "yolo11n_640x384.onnx")
    export_variant("yolo11s.pt", "yolo11s_640x384.onnx")
    return 0


if __name__ == "__main__":
    sys.exit(main())
