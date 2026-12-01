"""Download and verify pre-converted LiteRT (.tflite) models for LaneVision."""

from __future__ import annotations

import pathlib
import sys
import urllib.request

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"

MODELS: dict[str, dict[str, object]] = {
    "yolox_tiny.tflite": {
        "url": "https://huggingface.co/litert-community/yolox-tiny-litert/resolve/main/yolox_tiny.tflite",
        "min_bytes": 5_000_000,
    },
    "twinlite.tflite": {
        "url": "https://huggingface.co/litert-community/TwinLiteNet-LiteRT/resolve/main/twinlite.tflite",
        "min_bytes": 1_500_000,
    },
    "ufld.tflite": {
        "url": "https://huggingface.co/litert-community/Ultra-Fast-Lane-Detection-LiteRT/resolve/main/ufld.tflite",
        "min_bytes": 100_000_000,
    },
}


def is_valid_tflite(path: pathlib.Path, min_bytes: int) -> bool:
    if not path.exists():
        return False
    size = path.stat().st_size
    if size < min_bytes:
        return False
    with path.open("rb") as f:
        header = f.read(8)
    return len(header) == 8 and header[4:8] == b"TFL3"


def download_model(name: str, url: str, min_bytes: int) -> pathlib.Path:
    dest = MODELS_DIR / name
    if is_valid_tflite(dest, min_bytes):
        print(f"[OK] {name} already valid ({dest.stat().st_size / 1_048_576:.2f} MB)")
        return dest

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tflite.tmp")
    print(f"[DL] Downloading {name} from {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "LaneVision-Downloader/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)

    if not is_valid_tflite(tmp, min_bytes):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file {name} failed TFL3 / size verification")

    tmp.replace(dest)
    print(f"[OK] Saved {name} ({dest.stat().st_size / 1_048_576:.2f} MB)")
    return dest


def main() -> int:
    for name, info in MODELS.items():
        download_model(name, str(info["url"]), int(info["min_bytes"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
