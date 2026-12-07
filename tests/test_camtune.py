"""Auto-adjust logic with a pretend camera whose brightness follows gain and gamma."""
import numpy as np

from lekitten.teleop import camtune


def fake_camera(monkeypatch, start_gain=0, start_gamma=100):
    state = {"gain": start_gain, "gamma": start_gamma}
    state.setdefault("brightness", 0)
    ranges = {"gain": {"min": 0, "max": 100, "default": 0}, "gamma": {"min": 72, "max": 500, "default": 100},
              "brightness": {"min": -64, "max": 64, "default": 0}}
    monkeypatch.setattr(camtune, "UVC_UTIL", camtune.Path(__file__))   # "exists"
    monkeypatch.setattr(camtune, "read_control", lambda cam, c: {**ranges[c], "current": state[c]})
    monkeypatch.setattr(camtune.AutoTune, "_set", lambda self, c, v: state.__setitem__(c, v))

    def read():   # a dark room: brightness grows with gain and gamma
        level = max(0, min(255, 10 + state["gain"] * 0.9 + (state["gamma"] - 100) * 0.4 + state["brightness"] * 2))
        return np.full((48, 64, 3), level, np.uint8)
    return state, read


def test_brightens_a_dark_picture_gain_first(monkeypatch):
    state, read = fake_camera(monkeypatch)
    t = camtune.AutoTune("cam", read, "wrist", target=110, max_gamma=250)
    for _ in range(40):
        t.step()
    assert 95 <= t.brightness <= 125
    assert state["gamma"] == 100           # gain alone was enough, so gamma never moved


def test_uses_gamma_once_gain_is_maxed(monkeypatch):
    state, read = fake_camera(monkeypatch)
    t = camtune.AutoTune("cam", read, "wrist", target=150, max_gamma=250)
    for _ in range(40):
        t.step()
    assert state["gain"] == 100 and 100 < state["gamma"] <= 250
    assert 135 <= t.brightness <= 165


def test_holds_still_while_recording(monkeypatch):
    state, read = fake_camera(monkeypatch)
    t = camtune.AutoTune("cam", read, "wrist")
    t.locked = True
    for _ in range(10):
        t.step()
    assert state == {"gain": 0, "gamma": 100, "brightness": 0}


def test_backs_off_when_too_bright(monkeypatch):
    state, read = fake_camera(monkeypatch, start_gain=100, start_gamma=400)
    t = camtune.AutoTune("cam", read, "wrist", target=110, max_gamma=450)
    for _ in range(40):
        t.step()
    assert t.brightness <= 125
    assert state["gain"] == 100            # gamma comes down first; gain wasn't touched


def test_daylight_turns_brightness_down_last(monkeypatch):
    state, read = fake_camera(monkeypatch)
    state["base"] = 0
    t = camtune.AutoTune("cam", lambda: np.full((48, 64, 3), max(0, 200 + state["brightness"] * 2), np.uint8), "wrist")
    for _ in range(40):
        t.step()
    assert state["gain"] == 0 and state["gamma"] == 100   # already at the bottom
    assert state["brightness"] < 0 and t.brightness <= 125


def test_night_lift_raises_brightness_last_and_undoes_it_first(monkeypatch):
    state, read = fake_camera(monkeypatch)
    dim = {"on": True}
    # a very dim room: even max gain + gamma isn't enough without the brightness lift
    cam = lambda: np.full((48, 64, 3), max(0, min(255, (int(read()[0, 0, 0]) - 120) if dim["on"] else int(read()[0, 0, 0]) + 80)), np.uint8)
    t = camtune.AutoTune("cam", cam, "wrist", target=110, max_gamma=250, night_lift=64)
    for _ in range(60):
        t.step()
    assert state["gain"] == 100 and state["gamma"] == 250 and state["brightness"] > 0   # lifted, last
    dim["on"] = False                     # lights on
    for _ in range(60):
        t.step()
    assert state["brightness"] <= 0       # the lift came off (first)
