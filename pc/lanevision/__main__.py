"""Entrypoint for `python -m lanevision`."""

from __future__ import annotations

import socket

import uvicorn


def _find_free_port(preferred: int = 8000) -> int:
    for port in (preferred, 8001, 8080, 8800):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("0.0.0.0", port))
                return port
            except OSError:
                continue
    return preferred


def main() -> None:
    port = _find_free_port(8000)
    print(f"Starting LaneVision PC at http://localhost:{port} ...")
    uvicorn.run("lanevision.server:app", host="0.0.0.0", port=port, log_level="info")


if __name__ == "__main__":
    main()
