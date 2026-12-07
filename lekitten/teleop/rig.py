"""Build the Rig (sim or real) and the input source the engine drives.

Sim: the MuJoCo room, its overhead and wrist cameras, and a fake leader, so the whole recorder
can be tested without the robot. Real: the SO-101 follower and leader, the USB relay laser, and
both USB cameras found by name. Hardware libraries are only imported in the real branch.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from lekitten.aim import AIM_JOINTS, Aimer
from lekitten.config import REPO
from lekitten.safety import Safety

from .engine import Rig
from .inputs import ARM_JOINTS, FakeLeader, LeaderArm

SETTINGS = REPO / "calibration" / "teleop.json"   # reset pose + trigger direction (real arm; git-ignored)


def load_settings(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def saver(path: Path):
    def save(settings: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(settings, indent=2))
    return save


def _pose(q) -> dict[str, float]:
    return {**dict(zip(AIM_JOINTS, map(float, q))), "wrist_roll.pos": 0.0}


def make_table_guard(cfg: dict, room: str, real: bool = False):
    """What keeps the arm from hitting things. Real arm: its measured surroundings (real.workspace:
    shelf, window, power strip, camera clip, laser wire). Sim / no workspace: the desk from the room.
    Works with or without --no-pose-checks."""
    if real and cfg.get("real", {}).get("workspace"):
        from lekitten.workspace import WorkspaceGuard
        return WorkspaceGuard(cfg, room)
    if not cfg["shared"].get("table_guard", {}).get("enabled", True):
        return None
    from lekitten.table_guard import TableGuard
    return TableGuard(cfg, room)


def make_sim(cfg: dict, room: str, seed: int = 0):
    from backends.sim import make_sim_backend
    from backends.sim.camera import SimCamera

    cfg = {**cfg, "room": room}
    cam = cfg["shared"]["camera"]
    print("Preparing the sim room and aiming (a few seconds)...")
    aimer = Aimer(cfg)
    zone = np.array(cfg["rooms"][room]["play_zone"], float)
    mid = zone.mean(0)
    res = aimer.aim_at(float(mid[0]), float(mid[1]))
    reset = {j: round(res.joints[j], 2) for j in ARM_JOINTS} if res else _pose(aimer.lib_q[0])
    on_rug = [i for i, p in enumerate(aimer.lib_p) if p[2] < 0.03][:4000] or list(range(len(aimer.lib_q)))
    rng = np.random.default_rng(seed)
    poses = [_pose(aimer.lib_q[i]) for i in rng.choice(on_rug, size=min(200, len(on_rug)), replace=False)]
    safety = Safety(cfg, aimer.zones, aimer.kin)

    def aim(x, y, current):
        r = aimer.aim_at(x, y, current)
        return None if r is None else {j: r.joints[j] for j in ARM_JOINTS}

    def open_sim(rig: Rig) -> None:
        """Build the MuJoCo world and its cameras here, in the engine thread (macOS rendering rule)."""
        b = make_sim_backend(cfg, viewer=False, room=room, cat_seed=seed + 7)
        wrist = SimCamera(b.world, "wrist_cam", width=cam["width"], height=cam["height"])
        rig.arm, rig.laser, rig.read_overhead, rig.read_wrist = b.arm, b.laser, b.camera.read, wrist.read
        rig.wait = b.wait

        def close():
            # Close the renderers here, in the thread that made them; if they're left for Python
            # to clean up at exit (main thread), macOS deadlocks on the OpenGL context.
            for c in (wrist, b.camera):
                c._renderer.close()
            b.close()
        rig.close = close

    rig = Rig(name="sim", arm=None, laser=None, read_overhead=lambda: None, read_wrist=lambda: None,
              wait=lambda s: None, close=lambda: None, aim=aim, open=open_sim, table_guard=make_table_guard(cfg, room),
              checks=lambda: [{"part": p, "ok": True, "detail": "sim"} for p in
                              ("Follower arm", "Leader arm", "Laser + relay", "Overhead camera", "Arm camera")])
    source = FakeLeader([reset, *poses], seed=seed)
    settings_path = REPO / "outputs" / "teleop_sim_settings.json"
    settings = load_settings(settings_path)
    settings.setdefault("reset_pose", reset)
    return rig, source, safety, settings, saver(settings_path)


def make_real(cfg: dict, room: str, pose_checks: bool = True):
    from backends.real.arm import RealArm
    from backends.real.laser import RelayLaser

    from .cameras import LatestCamera

    r, t, cam = cfg["real"], cfg["shared"]["teleop"], cfg["shared"]["camera"]
    cfg = {**cfg, "room": room}
    settings = load_settings(SETTINGS)
    arm = RealArm(cfg)
    laser = RelayLaser(r.get("relay_port"), arm_port=r["arm_port"], exclude=(r.get("leader_port"),))
    over = LatestCamera(r["overhead_camera_name"], cam["width"], cam["height"], t["fps"], r.get("camera_rotation_deg", 0))
    wrist = LatestCamera(r["wrist_camera_name"], cam["width"], cam["height"], t["fps"], r.get("wrist_camera_rotation_deg", 0))
    over.open()
    wrist.open()
    tune = cfg["real"].get("camera_auto_adjust", {}) or {}
    tuners = {}
    fixed = cfg["real"].get("camera_fixed") or {}
    fixed_note = {}
    if fixed and not tune.get("enabled", True):
        # Fixed camera settings (picked by eye for the room's evening light), applied at every start.
        from .camtune import UVC_UTIL, _uvc
        for label, c in (("overhead", over), ("wrist", wrist)):
            if c.name and UVC_UTIL.exists():
                for control, value in (("auto-exposure-mode", 1), *fixed.items()):
                    _uvc("-N", c.name, "-s", f"{control.replace('_', '-')}={value}")
                fixed_note[label] = "fixed: " + " · ".join(f"{k.replace('_', ' ')} {v}" for k, v in fixed.items())
    if tune.get("enabled", True):
        from .camtune import AutoTune
        for label, c in (("overhead", over), ("wrist", wrist)):
            if c.name:
                tuners[label] = AutoTune(c.name, c.read, label, target=tune.get("target_brightness", 110),
                                         max_blown=tune.get("max_blown_pct", 6) / 100,
                                         max_gamma=(tune.get("max_gamma") or {}).get(label),
                                         night_lift=tune.get("night_lift", 0), exposure=tune.get("exposure"))
                tuners[label].start()

    def hold_cameras(hold: bool) -> None:
        for t in tuners.values():
            t.locked = hold

    def camera_settings() -> dict:   # saved with every episode
        if fixed_note:
            return {label: {"auto": False, **fixed} for label in fixed_note}
        return {label: t.settings() for label, t in tuners.items()}

    def cam_detail(label: str, c) -> str:
        t = tuners.get(label)
        return c.error or (c.name + (f" · {t.summary()}" if t else (f" · {fixed_note[label]}" if label in fixed_note else "")))
    safety = None
    if pose_checks:
        print("Preparing the beam checks (a few seconds)...")
        aimer = Aimer(cfg, library_size=2000)
        safety = Safety(cfg, aimer.zones, aimer.kin)

    health: dict[str, float | str | None] = {"Follower arm": None, "Leader arm": None}

    def refresh_health() -> None:
        """Engine thread only: read the lowest motor voltage on each arm."""
        for part, bus in (("Follower arm", getattr(arm.robot, "bus", None)),
                          ("Leader arm", getattr(getattr(source, "dev", None), "bus", None))):
            if bus is None:
                continue
            try:
                health[part] = min(bus.read("Present_Voltage", m, normalize=False) for m in bus.motors) / 10
            except Exception as e:
                health[part] = f"couldn't read the motors: {e}"

    def checks() -> list[dict]:
        out = []
        for part, need, hint in (("Follower arm", 10, "too low: are the power adapters swapped? 12 V goes to the follower"),
                                 ("Leader arm", 4, "too low: is the 5 V adapter plugged into the leader?")):
            v = health[part]
            if v is None:
                out.append({"part": part, "ok": False, "detail": "connecting…"})
            elif isinstance(v, str):
                out.append({"part": part, "ok": False, "detail": v})
            else:
                out.append({"part": part, "ok": v > need, "detail": f"{v:.1f} V" + ("" if v > need else f" — {hint}")})
        out.append({"part": "Laser + relay", "ok": laser.ser is not None, "detail": laser.ser.port if laser.ser else "not found"})
        out.append({"part": "Overhead camera", "ok": over.ok, "detail": cam_detail("overhead", over)})
        out.append({"part": "Arm camera", "ok": wrist.ok, "detail": cam_detail("wrist", wrist)})
        return out

    def close():
        for t in tuners.values():
            t.stop()
        laser.off()
        laser.close()
        over.close()
        wrist.close()

    source = LeaderArm(r["leader_port"], r["leader_id"], settings.get("trigger_open_is_high", True))
    rig = Rig(name="real", arm=arm, laser=laser, read_overhead=over.read, read_wrist=wrist.read,
              wait=lambda s: None, close=close, checks=checks, refresh_health=refresh_health,
              hold_cameras=hold_cameras, camera_settings=camera_settings, table_guard=make_table_guard(cfg, room, real=True),
              restart_cameras=lambda: (over.restart(), wrist.restart()))
    return rig, source, safety, settings, saver(SETTINGS)
