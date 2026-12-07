"""Auto-adjust: keeps each camera's picture well exposed as the room's light changes.

The cameras already pick their own exposure time, but in a dark room they run out of range and the
picture goes nearly black. This adds a slow loop on top that changes the camera's own gain
(amplification) and gamma (lifts the dark parts), using uvc-util (tools/build_uvc_util.sh):

  - too dark:  raise gain first (real signal), then gamma (up to a cap; too much flattens the picture)
  - too bright, or too much blown to white: lower gamma first, then gain, then brightness (daylight)
  - blown-out areas are kept small, so the red laser dot stays red instead of turning white

It only adjusts between episodes. While recording it holds still (locked), so the picture never
changes brightness in the middle of a training example; each episode saves the settings it used.
"""
from __future__ import annotations

import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

from lekitten.config import REPO

UVC_UTIL = REPO / "tools" / "bin" / "uvc-util"


def _uvc(*args: str) -> str:
    return subprocess.run([str(UVC_UTIL), *args], capture_output=True, text=True, timeout=5).stdout


def read_control(cam: str, control: str) -> dict[str, int]:
    """{'min':.., 'max':.., 'default':.., 'current':..} for one camera setting."""
    out = _uvc("-N", cam, "-S", control)
    vals = {k: int(v) for k, v in re.findall(r"(minimum|maximum|default-value|current-value): (-?\d+)", out)}
    return {"min": vals.get("minimum"), "max": vals.get("maximum"),
            "default": vals.get("default-value"), "current": vals.get("current-value")}


def measure(frame: np.ndarray) -> tuple[float, float]:
    """(average brightness 0-255, fraction of the picture blown out to white)."""
    small = frame[::4, ::4].astype(np.float32)
    luma = small @ np.array([0.299, 0.587, 0.114], np.float32)
    return float(luma.mean()), float((luma > 250).mean())


class AutoTune:
    def __init__(self, cam_name: str, read: Callable[[], np.ndarray | None], label: str,
                 target: float = 110, tolerance: float = 15, max_blown: float = 0.06,
                 max_gamma: int | None = None, period_s: float = 2.0, night_lift: int = 0,
                 exposure: int | None = None):
        self.cam, self.read, self.label = cam_name, read, label
        self.target, self.tol, self.max_blown, self.period = target, tolerance, max_blown, period_s
        self.locked = False
        self.error = ""
        self.brightness = self.blown = None
        self._stop = threading.Event()
        self._thread = None
        if not UVC_UTIL.exists():
            self.error = "auto-adjust off: run tools/build_uvc_util.sh"
            return
        try:
            self.gain_c = read_control(cam_name, "gain")
            self.gamma_c = read_control(cam_name, "gamma")
            self.bright_c = read_control(cam_name, "brightness")
        except Exception as e:
            self.error = f"auto-adjust off: {e}"
            return
        if None in self.gain_c.values() or None in self.gamma_c.values():
            self.error = "auto-adjust off: this camera has no gain/gamma setting"
            return
        if exposure is not None:
            # Fixed shutter (units of 0.1 ms): 400 = 40 ms, the longest that still gives 25 frames a second.
            # The camera's own auto exposure is off, so the frame rate can't drop in the dark.
            try:
                self._set("auto-exposure-mode", 1)
                self._set("exposure-time-abs", int(exposure))
            except Exception:
                pass
        self.gain, self.gamma = self.gain_c["current"], self.gamma_c["current"]
        # Brightness (an offset) is the last resort for daylight, and only ever goes below factory.
        self.has_bright = None not in self.bright_c.values()
        self.bright = self.bright_c["current"] if self.has_bright else 0
        self.bright_hi = self.bright_c["default"] if self.has_bright else 0
        self.bright_lo = max(self.bright_c["min"], self.bright_hi - 40) if self.has_bright else 0
        # Night lift: in a dim room, after gain and gamma are maxed, brightness may go ABOVE factory
        # (a greyer picture, but the room and the dot are visible). Undone first when light returns.
        self.bright_night = min(self.bright_c["max"], self.bright_hi + night_lift) if self.has_bright else 0
        if self.has_bright and not (self.bright_lo <= self.bright <= self.bright_night):
            self._set("brightness", self.bright_hi)     # a leftover setting outside the allowed range: back to factory
            self.bright = self.bright_hi
        # Gamma stays between the factory value (natural look) and a cap (beyond it, dark areas
        # flatten into grey blobs: seen on the wrist camera at gamma 300).
        self.gamma_lo = self.gamma_c["default"]
        self.gamma_hi = min(self.gamma_c["max"], max_gamma or self.gamma_c["max"])
        self.gain_step = max(1, round((self.gain_c["max"] - self.gain_c["min"]) * 0.08))
        self.gamma_step = 20

    @property
    def active(self) -> bool:
        return not self.error

    def start(self) -> None:
        if self.active:
            self._thread = threading.Thread(target=self._run, daemon=True, name=f"tune-{self.label}")
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def settings(self) -> dict:
        if not self.active:
            return {"auto": False}
        return {"auto": True, "gain": self.gain, "gamma": self.gamma, "brightness_offset": self.bright,
                "brightness": None if self.brightness is None else round(self.brightness)}

    def summary(self) -> str:
        if not self.active:
            return self.error
        b = "" if self.brightness is None else f" · brightness {self.brightness:.0f}/255"
        off = f" · brightness offset {self.bright}" if self.bright != self.bright_hi else ""
        return f"auto: gain {self.gain} · gamma {self.gamma}{off}{b}" + (" · held while recording" if self.locked else "")

    def _set(self, control: str, value: int) -> None:
        _uvc("-N", self.cam, "-s", f"{control}={value}")

    def step(self) -> None:
        """One adjustment, if the picture needs it (public so tests can drive it)."""
        frame = self.read()
        if frame is None:
            return
        self.brightness, self.blown = measure(frame)
        if self.locked:
            return
        too_bright = self.blown > self.max_blown or self.brightness > self.target + self.tol
        too_dark = self.brightness < self.target - self.tol and self.blown < self.max_blown / 2
        g, gm, br = self.gain, self.gamma, self.bright
        if too_dark:
            if br < self.bright_hi:                      # undo any daylight darkening first
                br = min(self.bright_hi, br + 8)
            elif g < self.gain_c["max"]:
                g = min(self.gain_c["max"], g + self.gain_step)
            elif gm < self.gamma_hi:
                gm = min(self.gamma_hi, gm + self.gamma_step)
            elif br < self.bright_night:                 # night lift, last resort
                br = min(self.bright_night, br + 8)
        elif too_bright:
            if br > self.bright_hi:                      # undo the night lift first
                br = max(self.bright_hi, br - 8)
            elif gm > self.gamma_lo:
                gm = max(self.gamma_lo, gm - self.gamma_step)
            elif g > self.gain_c["min"]:
                g = max(self.gain_c["min"], g - self.gain_step)
            elif br > self.bright_lo:
                br = max(self.bright_lo, br - 8)
        if g != self.gain:
            self._set("gain", g)
            self.gain = g
        if gm != self.gamma:
            self._set("gamma", gm)
            self.gamma = gm
        if br != self.bright:
            self._set("brightness", br)
            self.bright = br

    def _run(self) -> None:
        while not self._stop.wait(self.period):   # the camera needs ~2 s to settle after a change
            try:
                self.step()
            except Exception as e:
                self.error = f"auto-adjust stopped: {e}"
                return
