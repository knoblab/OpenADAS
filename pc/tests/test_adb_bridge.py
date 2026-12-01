"""Unit tests for ADB reverse port fallback when port 8000 is already in use."""

import subprocess

from lanevision.sources import adb_bridge


def test_adb_reverse_port_fallback(monkeypatch) -> None:
    monkeypatch.setattr(adb_bridge, "_find_adb", lambda: "adb")

    calls: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        calls.append(cmd)
        if "devices" in cmd:
            return subprocess.CompletedProcess(
                cmd, 0, stdout="List of devices attached\nR3CN90TY7MZ\tdevice model:SM_G981N\n", stderr=""
            )
        if "reverse" in cmd and "--remove" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if "reverse" in cmd and cmd[4] == "tcp:8000":
            return subprocess.CompletedProcess(
                cmd, 1, stdout="", stderr="adb.exe: error: cannot bind listener: Address already in use"
            )
        if "reverse" in cmd and cmd[4] == "tcp:18080":
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if "am" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="Starting: Intent", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(adb_bridge.subprocess, "run", fake_run)
    res = adb_bridge.setup_usb_reverse(port=8000, launch_browser=True)

    assert res["ok"] is True
    assert res["phone_port"] == 18080
    assert res["pc_port"] == 8000
    assert res["url"] == "http://localhost:18080/phone-cam"
    assert res["launched"] is True
    assert any("http://localhost:18080/phone-cam" in c for c in calls)
