"""Real cameras for recording, opened by their exact name (so the laptop's own camera is never opened).

Each camera is read by its own ffmpeg program, asked for the camera by name. (Going through a
camera number is not safe on macOS: OpenCV and ffmpeg number the cameras in different orders, so
asking for "Lemi" by number once gave us the wrist camera.) Each camera runs in its own thread and
keeps the newest frame, so a slow camera never holds up the arm.
"""
from __future__ import annotations

import re
import subprocess
import threading
import time

import numpy as np

NEVER = ("macbook", "facetime", "iphone", "capture screen")   # the laptop's/phone's own cameras, the screen


def list_cameras() -> list[str]:
    """Video device names in AVFoundation order (index = position in this list)."""
    out = subprocess.run(["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                         capture_output=True, text=True).stderr
    names, in_video = [], False
    for line in out.splitlines():
        if "video devices" in line:
            in_video = True
            continue
        if "audio devices" in line:
            break
        m = re.search(r"\] \[(\d+)\] (.+)$", line)
        if in_video and m:
            names.append(m.group(2).strip())
    return [n for n in names if not n.startswith("Capture screen")]


def find_camera(name_part: str, names: list[str] | None = None) -> int | None:
    names = list_cameras() if names is None else names
    for i, n in enumerate(names):
        if name_part.lower() in n.lower():
            return i
    return None


def _modes(name: str, width: int, height: int) -> list[str]:
    """Frame rates the camera offers at this size, as ffmpeg spells them (e.g. '30.000030')."""
    err = subprocess.run(["ffmpeg", "-hide_banner", "-f", "avfoundation", "-framerate", "1", "-video_size",
                          f"{width}x{height}", "-i", f"{name}:none", "-t", "0", "-f", "null", "-"],
                         capture_output=True, text=True, timeout=15).stderr
    return re.findall(rf"{width}x{height}@\[([\d.]+) [\d.]+\]fps", err)


class LatestCamera:
    """Reads one camera (by name) in a background thread; read() returns the newest RGB frame (or None)."""

    def __init__(self, name_part: str, width: int, height: int, fps: int, rotation_deg: int = 0):
        self.name_part, self.width, self.height, self.fps = name_part, width, height, fps
        self.rotation = rotation_deg % 360
        self.frame: np.ndarray | None = None
        self.stamp = 0.0
        self.error = ""
        self.name = None
        self._stop = threading.Event()
        self._thread = None
        self._proc = None

    def open(self) -> bool:
        names = list_cameras()
        self.name = next((n for n in names if self.name_part.lower() in n.lower()), None)
        if self.name is None:
            self.error = f"camera '{self.name_part}' not plugged in (cameras seen: {', '.join(names) or 'none'})"
            return False
        if any(w in self.name.lower() for w in NEVER):
            self.error = f"refusing to open '{self.name}': only the robot's USB cameras are used"
            self.name = None
            return False
        # Use the camera's own spelling of the frame rate closest to what we asked for.
        modes = _modes(self.name, self.width, self.height)
        if not modes:
            self.error = f"camera '{self.name}' has no {self.width}x{self.height} mode"
            return False
        rate = min(modes, key=lambda r: (float(r) < self.fps - 0.5, abs(float(r) - self.fps)))
        self._proc = subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-f", "avfoundation", "-framerate", rate,
             "-video_size", f"{self.width}x{self.height}", "-i", f"{self.name}:none",   # ':none' = no microphone
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"cam-{self.name_part}")
        self._thread.start()
        t0 = time.time()
        while self.frame is None and time.time() - t0 < 8:
            time.sleep(0.05)
        if self.frame is None:
            self.error = f"camera '{self.name}' opened but sends no pictures"
            return False
        return True

    def _read_exact(self, n: int) -> bytes | None:
        buf = bytearray()
        while len(buf) < n:
            chunk = self._proc.stdout.read(n - len(buf))
            if not chunk:
                return None
            buf += chunk
        return bytes(buf)

    def _run(self):
        k = {90: 3, 180: 2, 270: 1}.get(self.rotation, 0)   # np.rot90 turns counter-clockwise
        size = self.width * self.height * 3
        while not self._stop.is_set():
            buf = self._read_exact(size)
            if buf is None:
                if not self._stop.is_set():
                    self.error = f"camera '{self.name}' stopped sending pictures (unplugged?)"
                return
            img = np.frombuffer(buf, np.uint8).reshape(self.height, self.width, 3)
            if k:
                img = np.ascontiguousarray(np.rot90(img, k))
                if img.shape[:2] != (self.height, self.width):    # 90/270 turns swap width and height
                    import cv2
                    img = cv2.resize(img, (self.width, self.height))
            self.frame = img
            self.stamp = time.time()
            self.error = ""

    def read(self) -> np.ndarray | None:
        if self.frame is not None and time.time() - self.stamp > 1.0:
            self.error = f"camera '{self.name}' froze"
        return self.frame

    @property
    def ok(self) -> bool:
        return self.frame is not None and not self.error

    def restart(self) -> bool:
        """Close and reopen (the 'Reconnect cameras' button): fixes a stalled camera reader."""
        self.close()
        self._stop = threading.Event()
        self.error = ""
        return self.open()

    def close(self):
        self._stop.set()
        if self._proc is not None:
            self._proc.kill()
            self._proc.wait(timeout=2)
        if self._thread is not None:
            self._thread.join(timeout=1)
