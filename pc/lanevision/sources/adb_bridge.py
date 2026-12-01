"""ADB USB bridge for connecting an Android phone's camera & GPS over USB."""

from __future__ import annotations

import shutil
import subprocess
from typing import Any


def _find_adb() -> str | None:
    return shutil.which("adb")


def get_adb_status() -> dict[str, Any]:
    adb = _find_adb()
    if adb is None:
        return {"adb_available": False, "devices": [], "error": "adb.exe not found in PATH"}
    try:
        res = subprocess.run(
            [adb, "devices", "-l"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        devices: list[dict[str, str]] = []
        for line in res.stdout.splitlines()[1:]:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            serial = parts[0]
            state = parts[1] if len(parts) > 1 else "unknown"
            model = ""
            for p in parts[2:]:
                if p.startswith("model:"):
                    model = p.split(":", 1)[1]
            devices.append({"serial": serial, "state": state, "model": model})
        return {"adb_available": True, "devices": devices, "error": None}
    except Exception as exc:
        return {"adb_available": True, "devices": [], "error": str(exc)}


def setup_usb_reverse(port: int = 8000, launch_browser: bool = True) -> dict[str, Any]:
    adb = _find_adb()
    if adb is None:
        return {"ok": False, "message": "adb not found in PATH"}

    status = get_adb_status()
    authorized = [d for d in status["devices"] if d["state"] == "device"]
    if not authorized:
        unauth = [d for d in status["devices"] if d["state"] == "unauthorized"]
        if unauth:
            return {
                "ok": False,
                "message": "USB debugging authorization pending on phone — tap 'Allow' on your phone screen.",
                "devices": status["devices"],
            }
        return {
            "ok": False,
            "message": "No authorized Android USB device found. Connect USB cable and enable USB Debugging.",
            "devices": status["devices"],
        }

    serial = authorized[0]["serial"]
    candidates = [port] + [p for p in (18080, 18081, 18888, 28080) if p != port]
    bound_phone_port: int | None = None
    last_err = ""

    for phone_port in candidates:
        subprocess.run(
            [adb, "-s", serial, "reverse", "--remove", f"tcp:{phone_port}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        rev = subprocess.run(
            [adb, "-s", serial, "reverse", f"tcp:{phone_port}", f"tcp:{port}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if rev.returncode == 0:
            bound_phone_port = phone_port
            break
        last_err = rev.stderr.strip() or rev.stdout.strip() or f"exit {rev.returncode}"

    if bound_phone_port is None:
        return {"ok": False, "message": f"adb reverse failed on all ports: {last_err}"}

    url = f"http://localhost:{bound_phone_port}/phone-cam"
    launched = False
    if launch_browser:
        am = subprocess.run(
            [
                adb,
                "-s",
                serial,
                "shell",
                "am",
                "start",
                "-a",
                "android.intent.action.VIEW",
                "-d",
                url,
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        launched = am.returncode == 0

    return {
        "ok": True,
        "serial": serial,
        "phone_port": bound_phone_port,
        "pc_port": port,
        "url": url,
        "launched": launched,
        "message": (
            f"USB tunnel ready (phone :{bound_phone_port} -> PC :{port})! Open {url} on phone."
            if not launched
            else f"USB tunnel ready (phone :{bound_phone_port} -> PC :{port}) & opened {url} on phone."
        ),
    }
