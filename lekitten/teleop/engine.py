"""The recorder's engine: one loop that drives the follower from an input source, applies the
safety rules, switches the laser, and records episodes. Web pages (local now, remote later) only
send it commands and read its state; they never touch the arm or the laser directly.

States
  idle       follower holds still, laser off
  practice   'Free drive' on the page: follower copies the input, nothing is recorded
  to_reset   follower glides to the reset pose by itself (not recorded)
  aligning   at the reset pose. Once the leader is roughly there too (align_near_deg), the follower
             glides to match the leader exactly; Start unlocks when they agree (align_tolerance_deg)
  recording  follower copies the input; every frame is saved; laser auto-on at the start
  ending     the dot holds still for end_hold_s, then the laser goes off and the episode is saved
  stopped    finished for the day (dataset finalized)

Commands: practice, idle, to_reset, start, end, redo, laser_off, save_reset_pose, invert_trigger, stop
"""
from __future__ import annotations

import math
import queue
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from lekitten.interfaces import JOINTS
from lekitten.safety import LaserGuard, Safety

from .inputs import ARM_JOINTS, Command, InputSource, max_gap, trigger_state
from .store import Store

MAX_LEAD_DEG = 15.0   # how far the commanded pose may run ahead of the real arm
NEAR_LEAD_DEG = 3.0   # ... when the real arm is close to something (so it can't be driven in by momentum)
START_ZONE_DEG = 20.0 # near the starting pose (the arm rests ~2 cm above the shelf there) the small limit applies
START_LIMIT_M = 0.015


@dataclass
class Rig:
    """The hardware (or sim) the engine drives, behind small functions."""
    name: str
    arm: object                                  # lekitten.interfaces.Arm
    laser: object                                # lekitten.interfaces.Laser
    read_overhead: Callable[[], np.ndarray | None]
    read_wrist: Callable[[], np.ndarray | None]
    wait: Callable[[float], None]                # sim: advance physics; real: nothing
    close: Callable[[], None]
    checks: Callable[[], list[dict]] = field(default=lambda: [])
    aim: Callable[[float, float, dict], dict | None] | None = None   # (x, y, current) -> joints, for dot targets
    open: Callable[["Rig"], None] = field(default=lambda rig: None)  # runs inside the engine thread first
    # Reads slow health values (motor voltages) over the arms' serial lines. Called only from the
    # engine thread, between moves, so it never talks over the arm commands.
    refresh_health: Callable[[], None] = field(default=lambda: None)
    # Camera auto-adjust: hold the camera settings still while recording; report them per episode.
    hold_cameras: Callable[[bool], None] = field(default=lambda hold: None)
    camera_settings: Callable[[], dict] = field(default=lambda: {})
    # 'Reconnect cameras' button: reopen the camera readers (real rig).
    restart_cameras: Callable[[], None] = field(default=lambda: None)
    # Keeps the arm off the desk it stands on (lekitten.table_guard.TableGuard), or None.
    table_guard: object | None = None


class Engine:
    def __init__(self, rig: Rig, source: InputSource, safety: Safety | None, store: Store, cfg: dict,
                 reset_pose: dict | None, save_settings: Callable[[dict], None], settings: dict):
        t = cfg["shared"]["teleop"]
        self.rig, self.source, self.safety, self.store = rig, source, safety, store
        self.fps = t["fps"]
        self.episode_s = t["episode_s"]
        self.align_tol = t["align_tolerance_deg"]
        self.align_near = t.get("align_near_deg", 25)
        self.near = (999.0, "")       # leader vs the reset pose
        self.following = False        # aligning: follower is matching the leader
        self.ready = False            # aligning: lined up once; stays true until the leader wanders off
        self.max_speed = t["max_joint_speed_deg_s"]
        self.reset_speed = t["reset_speed_deg_s"]
        self.end_hold = cfg["shared"]["safety"]["end_hold_s"]
        self.no_cat_timeout = cfg["shared"]["safety"]["no_cat_timeout_s"]
        self.reset_pose = reset_pose
        self.save_settings, self.settings = save_settings, settings
        self.cmds: queue.Queue = queue.Queue()
        self.state = "idle"
        self.message = "Ready. Press 'Go to start' to begin."
        self.error = ""
        self.meta = {"driver": "Felicia", "note": ""}
        self.lock = threading.Lock()
        self.jpeg: dict[str, bytes] = {}
        self.follower: dict[str, float] = {}
        self.cmd: Command | None = None
        self.laser_on = False
        self.laser_reason = "off"
        self.want_on = False
        self.trigger_open = True
        self.gap = (0.0, "")
        self.ep_t0 = 0.0
        self.end_t0 = 0.0
        self.sitting_seconds = 0.0
        self.last_saved: dict | None = None
        self.guard: LaserGuard | None = None
        self.gripper_hold = 0.0
        self.table_blocked = False    # the table guard stopped a move this tick
        # Calibrate tab: range of motion (-> joint limits) and desk touches (-> table guard)
        self.joint_limits = {j: tuple(v) for j, v in settings.get("joint_limits", {}).items()}
        self.rom: dict[str, list[float]] | None = None    # live min/max while the range check runs
        self.touches: list[dict] = []                     # this session's desk touches
        # Illegal poses: the robot won't move within `radius` degrees of these (desk, short wires, ...)
        self.illegal: list[dict] = list(settings.get("illegal_poses", []))
        self.pose_blocked: int | None = None              # which illegal pose stopped a move (0-based)
        desk = settings.get("desk")
        if desk and rig.table_guard is not None:
            rig.table_guard.set_desk(desk["top_z"], desk["front_edge_m"], source="measured")
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name="engine")

    # --- outside world -------------------------------------------------------------
    def start(self):
        self.thread.start()

    def send(self, action: str, **kw):
        self.cmds.put((action, kw))

    def snapshot(self) -> dict:
        with self.lock:
            rec_t = time.monotonic() - self.ep_t0 if self.state in ("recording", "ending") else 0.0
            return {
                "rig": self.rig.name, "input": self.source.kind, "state": self.state, "message": self.message,
                "error": self.error, "laser_on": self.laser_on, "laser_reason": self.laser_reason, "laser_wanted": bool(self.want_on),
                "trigger": None if self.cmd is None else self.cmd.trigger, "trigger_open": self.trigger_open,
                "trigger_open_is_high": self.settings.get("trigger_open_is_high", True),
                "gap_deg": round(self.gap[0], 1), "gap_joint": self.gap[1], "align_tol": self.align_tol,
                "near_deg": round(self.near[0], 1), "near_joint": self.near[1], "align_near": self.align_near,
                "following": self.following, "ready": self.ready, "table_blocked": self.table_blocked,
                "calib": self._calib_snapshot(), "pose_blocked": self.pose_blocked,
                "guard_reason": getattr(self.rig.table_guard, "last_reason", "the desk") if self.table_blocked else "",
                "episode_t": round(rec_t, 1), "episode_s": self.episode_s,
                "next_episode": self.store.next_index if self.store.ds is not None else None,
                "sitting_seconds": round(self.sitting_seconds, 1), "totals": self.store.totals(),
                "reset_pose_set": self.reset_pose is not None, "meta": dict(self.meta),
                "last_saved": self.last_saved, "fps": self.fps,
                "follower": {k: round(v, 1) for k, v in self.follower.items()},
            }

    def stop(self):
        self.send("stop")
        self.thread.join(timeout=30)

    # --- loop ----------------------------------------------------------------------
    def _run(self):
        dt = 1.0 / self.fps
        try:
            self.rig.open(self.rig)   # sim: renderers must be created in the thread that uses them (macOS)
            self.source.connect()
            self.rig.arm.connect()
            self.rig.laser.off()
            self.follower = self.rig.arm.read_joints()
            self.gripper_hold = self.follower.get("gripper.pos", 0.0)
            self.store.open()
            next_t = time.monotonic()
            frame_n = 0
            health_t = 0.0
            while not self._stop.is_set():
                now = time.monotonic()
                self._handle_commands(now)
                if self.state == "stopped":
                    break
                self._tick(now, dt)
                if self.state != "recording" and now - health_t > 5:   # never during a recording
                    health_t = now
                    try:
                        self.rig.refresh_health()
                    except Exception:
                        pass
                frame_n += 1
                if frame_n % max(1, round(self.fps / 10)) == 0:
                    self._encode_previews()
                self.rig.wait(dt)
                next_t += dt
                sleep = next_t - time.monotonic()
                if sleep > 0:
                    time.sleep(sleep)
                else:
                    next_t = time.monotonic()   # running late: don't try to catch up
        except Exception as e:   # any error: laser off first, then report
            self.error = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        finally:
            try:
                self.rig.laser.off()
            finally:
                self.laser_on = False
                if self.state in ("recording", "ending"):
                    try:
                        self.store.discard()
                    except Exception:
                        pass
                try:
                    self.store.finalize()
                except Exception:
                    traceback.print_exc()
                for f in (self.source.disconnect, self.rig.arm.disconnect, self.rig.close):
                    try:
                        f()
                    except Exception:
                        traceback.print_exc()
                with self.lock:
                    self.state = "stopped"
                    if not self.error:
                        self.message = "Stopped for today: robot released, recordings saved. Review still works, or press Start new sitting."

    def _set(self, state: str, message: str):
        with self.lock:
            if state != self.state:
                self.ready = False
            self.state, self.message = state, message
        self.rig.hold_cameras(state in ("recording", "ending"))

    def _handle_commands(self, now: float):
        while True:
            try:
                action, kw = self.cmds.get_nowait()
            except queue.Empty:
                return
            s = self.state
            if action == "stop":
                if s in ("recording", "ending"):
                    self._finish_episode(now)
                self._laser(False, now, force_off=True)
                self._set("stopped", "Stopping...")
                self._stop.set()
                return
            if action == "meta":
                with self.lock:
                    self.meta.update({k: str(v)[:200] for k, v in kw.items() if k in ("driver", "note")})
            elif action == "invert_trigger":
                self.settings["trigger_open_is_high"] = not self.settings.get("trigger_open_is_high", True)
                if hasattr(self.source, "open_high"):
                    self.source.open_high = self.settings["trigger_open_is_high"]
                self.save_settings(self.settings)
            elif action in ("laser_off", "laser_on", "laser_toggle"):
                # The page's laser button (and L). Works while driving: Practice, or during an episode.
                want = {"laser_off": False, "laser_on": True}.get(action, not self.want_on)
                if s not in ("practice", "recording"):
                    want = False
                if s == "recording" and self.want_on and not want:
                    self.ep_driver_offs += 1
                self.want_on = want
            elif action.startswith(("rom_", "touch_", "illegal_")):
                self._calib_command(action, s, kw)
            elif action == "practice" and s in ("idle", "aligning"):
                self._start_guard(now)
                self.want_on = False          # laser: Space / L / the page button
                self._set("practice", "Free drive: the robot copies the leader, nothing is recorded. Laser: press Space.")
            elif action == "idle" and s in ("practice", "aligning", "to_reset"):
                self._laser(False, now, force_off=True)
                self._set("idle", "Holding still.")
            elif action == "save_reset_pose" and s in ("practice", "idle", "aligning"):
                # The leader's pose: that's what the person holding it sets up. (Follower if no leader reading.)
                src = self.cmd.joints if (self.cmd is not None and self.cmd.joints) else self.follower
                self.reset_pose = self._within_limits({j: round(src[j], 2) for j in ARM_JOINTS})
                self.settings["reset_pose"] = self.reset_pose
                self.save_settings(self.settings)
                self.message = "Saved where the leader is now as the starting pose."
                if s == "aligning":
                    self._go_reset(now, "New starting pose saved. The robot is moving there.")
            elif action == "to_reset" and s in ("idle", "practice", "aligning", "to_reset"):
                self._go_reset(now)
            elif action == "start" and s == "aligning":
                if not self.ready:
                    self.message = ("Hold still a moment: the robot is still catching up with the leader." if self.following else
                                    f"Bring the leader closer to the starting pose: {self.near[1].removesuffix('.pos')} "
                                    f"is {self.near[0]:.0f}° away (needs {self.align_near}°).")
                    continue
                self._begin_episode(now)
            elif action == "end" and s == "recording":
                self._begin_ending(now)
            elif action == "redo" and s in ("recording", "ending"):
                self._laser(False, now, force_off=True)
                self.store.discard()
                self._go_reset(now, "Episode thrown away. Back to the starting pose to try again.")

    def _go_reset(self, now: float, message: str = "Going to the starting pose..."):
        if self.reset_pose is None:
            self.message = "No starting pose yet: use Free drive, aim the dot where episodes should start, then 'Use leader's pose as the start'."
            return
        self.reset_pose = self._within_limits(self.reset_pose)   # else the robot can never quite get there
        self._laser(False, now, force_off=True)
        self.want_on = False
        self.source.go_to(self.reset_pose)
        # Waypoints home: straight if that's clear, else a detour that folds the arm in a sensible order.
        start = {j: self.follower.get(j, self.reset_pose[j]) for j in ARM_JOINTS} if self.follower else dict(self.reset_pose)
        self.reset_path = self._plan_home(start, self.reset_pose)
        self._set("to_reset", message)

    def _start_guard(self, now: float, max_s: float = 3600):
        self.guard = LaserGuard(self.rig.laser, self.no_cat_timeout, max_s, clock=time.monotonic, supervised=True)
        self.guard.__enter__()

    def _begin_episode(self, now: float):
        self.store.begin()
        self._start_guard(now, max_s=self.episode_s + 15)
        self.source.release(now)
        self.ep_t0 = now
        self.want_on = True          # the laser comes on by itself at the start of every episode
        self.ep_driver_offs = 0     # times the driver switched the laser off (gripper or the Laser off button)
        self.ep_safety_frames = 0    # frames the driver wanted it on but a safety rule kept it off
        # Take the trigger as it is now, so only a later squeeze/release changes the laser.
        trig = self.cmd.trigger if self.cmd else None
        self.trigger_open = trigger_state(trig, True)
        self._set("recording", f"Recording episode {self.store.next_index + 1}.")   # shown counting from 1

    def _begin_ending(self, now: float):
        self.end_t0 = now
        self._set("ending", "Ending: the dot holds still, then the laser goes off.")

    def _finish_episode(self, now: float):
        self._laser(False, now, force_off=True)
        self._record(now)             # last frame: laser off
        row = self.store.save({"driver": self.meta["driver"], "input": self.source.kind, "rig": self.rig.name,
                               "note": self.meta["note"], "fps": self.fps,
                               # for filtering later, e.g. train only on episodes where the laser stayed on
                               "driver_offs": self.ep_driver_offs,
                               "safety_off_s": round(self.ep_safety_frames / self.fps, 1),
                               "cameras": self.rig.camera_settings()})
        self.sitting_seconds += row["seconds"]
        with self.lock:
            self.last_saved = row

    # --- one tick ------------------------------------------------------------------
    def _tick(self, now: float, dt: float):
        s = self.state
        self.cmd = self.source.read(now)
        self.follower = self.rig.arm.read_joints()
        if self.cmd.joints is None and self.cmd.target_xy is not None and self.rig.aim is not None:
            self.cmd.joints = self.rig.aim(*self.cmd.target_xy, self.follower)

        if self.rom is not None:
            for j in ARM_JOINTS:
                v = self.follower[j]
                lo_hi = self.rom.setdefault(j, [v, v])
                lo_hi[0], lo_hi[1] = min(lo_hi[0], v), max(lo_hi[1], v)

        if s == "idle":
            self._laser(False, now, force_off=True)
        elif s == "to_reset":
            path = getattr(self, "reset_path", None) or [self.reset_pose]
            if len(path) > 1:
                done, _ = max_gap(getattr(self, "_last_sent", None) or self.follower, path[0])
                if done < 0.5:
                    path.pop(0)            # reached this waypoint: on to the next
            target = self._step(path[0], dt, self.reset_speed)
            # Held up by the guard for over a second: plan again from where the arm really is.
            if self.table_blocked:
                self._reset_stuck = getattr(self, "_reset_stuck", 0) + dt
                if self._reset_stuck > 1.0:
                    self._reset_stuck = 0.0
                    self.reset_path = self._plan_home({j: self.follower[j] for j in ARM_JOINTS}, self.reset_pose)
            else:
                self._reset_stuck = 0.0
            gap, _ = max_gap(self.follower, self.reset_pose)
            told, _ = max_gap(target, self._within_limits(self.reset_pose))
            # Arrived once the command has reached the pose and the arm is close (gravity may leave it
            # a degree or two short; the motors keep pushing).
            if told < 0.5 and gap <= self.align_tol:
                self.following = False
                self._set("aligning", "At the starting pose. Hold the leader roughly the same way; the robot will match it.")
            self.rig.arm.send_joints(target)
        elif s == "aligning":
            leader = self.cmd.joints
            self.near = max_gap(leader, self.reset_pose) if leader else (999.0, "")
            # Roughly in the reset pose: the follower comes to the leader (slowly). A little slack
            # before letting go again, so it doesn't flip back and forth at the edge.
            self.following = self.near[0] <= self.align_near + (5 if self.following else 0)
            if self.following:
                self.gap = max_gap(leader, self.follower)
                if self.gap[0] <= self.align_tol:
                    self.ready = True     # latched: small wobbles of the leader don't lock Start again
            else:
                self.ready = False
            if self.following:
                self.rig.arm.send_joints(self._step(leader, dt, self.reset_speed))
            else:
                self.gap = self.near
                self.rig.arm.send_joints(self._step(self.reset_pose, dt, self.reset_speed))
        elif s in ("practice", "recording"):
            if self.cmd.joints is not None:
                self.rig.arm.send_joints(self._step(self.cmd.joints, dt, self.max_speed))
            # The laser is switched from the page (Space / L / button); the leader gripper no longer does it.
            self._laser(self.want_on, now)
            if s == "recording":
                if self.want_on and not self.laser_on:
                    self.ep_safety_frames += 1
                self._record(now)
                if now - self.ep_t0 >= self.episode_s:
                    self._begin_ending(now)
        elif s == "ending":
            self._laser(self.laser_on, now)  # the dot holds where it is
            self._record(now)
            if now - self.end_t0 >= self.end_hold:
                self._finish_episode(now)
                self._go_reset(now, "Saved. Going back to the starting pose.")

    def _clamp_joint(self, j: str, v: float) -> float:
        """Inside the limits saved by the range-of-motion check (and the model's, when safety is on)."""
        if j in self.joint_limits:
            lo, hi = self.joint_limits[j]
            v = min(max(v, lo), hi)
        if self.safety is not None and j in self.safety.limits:
            lo, hi = self.safety.limits[j]
            v = min(max(v, lo), hi)
        return v

    def _within_limits(self, pose: dict[str, float]) -> dict[str, float]:
        """The pose moved inside the robot's joint limits (a leader can go slightly past them)."""
        return {j: round(self._clamp_joint(j, v), 2) for j, v in pose.items()}

    # --- Calibrate tab ----------------------------------------------------------------
    ROM_MARGIN_DEG = 2.0      # saved limits sit this far inside what was shown

    ILLEGAL_RADIUS_DEG = 15.0

    # Wrist roll barely changes where the arm is, so it counts a quarter. An illegal pose marked
    # any_pan (e.g. "reaching down onto the shelf") applies whichever way the base is turned.
    ROLL_WEIGHT = 0.25

    def _illegal_distance(self, pose: dict[str, float], bad: dict) -> float:
        """Weighted joint-space distance (degrees) between a pose and an illegal pose."""
        total = 0.0
        for j in ARM_JOINTS:
            if j not in bad["joints"] or (j == "shoulder_pan.pos" and bad.get("any_pan")):
                continue
            w = self.ROLL_WEIGHT if j == "wrist_roll.pos" else 1.0
            total += (w * (pose[j] - bad["joints"][j])) ** 2
        return math.sqrt(total)

    def _illegal_hit(self, cur: dict[str, float], new: dict[str, float]) -> int | None:
        """Index of an illegal pose the move would get closer to while inside its radius, else None."""
        for i, bad in enumerate(self.illegal):
            r = bad.get("radius", self.ILLEGAL_RADIUS_DEG)
            d_new = self._illegal_distance(new, bad)
            if d_new < r and d_new < self._illegal_distance(cur, bad) - 1e-6:
                return i
        return None

    def _weights(self, bad: dict) -> dict[str, float]:
        return {j: (0.0 if (j == "shoulder_pan.pos" and bad.get("any_pan")) else
                    self.ROLL_WEIGHT if j == "wrist_roll.pos" else 1.0)
                for j in ARM_JOINTS if j in bad["joints"]}

    def _slide_past_illegal(self, cur: dict[str, float], out: dict[str, float]) -> dict[str, float]:
        """Remove the part of the step that heads into an illegal zone; keep the sideways part."""
        step = {j: out[j] - cur[j] for j in ARM_JOINTS}
        for _ in range(3):                         # a few passes, for zones that overlap
            changed = False
            for i, bad in enumerate(self.illegal):
                r = bad.get("radius", self.ILLEGAL_RADIUS_DEG)
                new = {j: cur[j] + step[j] for j in ARM_JOINTS}
                if self._illegal_distance(new, bad) >= r:
                    continue
                w = self._weights(bad)
                # outward direction at the current pose, in weighted joint space
                n = {j: w[j] * (cur[j] - bad["joints"][j]) for j in w}
                norm = math.sqrt(sum(v * v for v in n.values()))
                if norm < 1e-6:
                    continue
                inward = sum(w[j] * step[j] * n[j] for j in w) / norm
                if inward < 0:
                    for j in w:
                        if w[j] > 0:
                            step[j] -= inward * n[j] / norm / w[j]
                    self.pose_blocked = i
                    changed = True
            if not changed:
                break
        return {**out, **{j: cur[j] + step[j] for j in ARM_JOINTS}}

    # Orders to fold the arm home in when the straight line is blocked: elbow (and wrist) first, then
    # the shoulder, like folding it by hand. The shoulder never swings back with the elbow straight.
    HOME_ORDERS = (
        ("wrist_flex.pos", "wrist_roll.pos", "elbow_flex.pos", "shoulder_pan.pos", "shoulder_lift.pos"),
        ("wrist_flex.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_roll.pos", "shoulder_pan.pos"),
        ("elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "shoulder_pan.pos", "shoulder_lift.pos"),
        ("shoulder_pan.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "shoulder_lift.pos"),
        ("wrist_flex.pos", "elbow_flex.pos", "wrist_roll.pos", "shoulder_pan.pos", "shoulder_lift.pos"),
        ("elbow_flex.pos", "shoulder_pan.pos", "wrist_flex.pos", "wrist_roll.pos", "shoulder_lift.pos"),
    )

    def _path_clear(self, poses: list[dict[str, float]]) -> bool:
        """Every point along the straight segments between these poses avoids illegal zones and the desk."""
        guard = self.rig.table_guard
        for a, b in zip(poses, poses[1:]):
            span = max(abs(b[j] - a[j]) for j in ARM_JOINTS)
            n = max(2, int(span / 2.0) + 1)      # a check every ~2 degrees
            for k in range(n + 1):
                q = {j: a[j] + (b[j] - a[j]) * k / n for j in ARM_JOINTS}
                for bad in self.illegal:
                    if self._illegal_distance(q, bad) < bad.get("radius", self.ILLEGAL_RADIUS_DEG) and \
                            self._illegal_distance(q, bad) < self._illegal_distance(a, bad) - 1e-6:
                        return False
                if guard is not None:
                    lim = START_LIMIT_M if (self.reset_pose and max_gap(q, self.reset_pose)[0] < START_ZONE_DEG) else guard.clearance_m
                    cq = guard.clearance({**q, "gripper.pos": self.gripper_hold})
                    if cq < lim and cq < guard.clearance({**a, "gripper.pos": self.gripper_hold}) - 0.001:
                        return False
        return True

    def _plan_home(self, start: dict[str, float], goal: dict[str, float]) -> list[dict[str, float]]:
        """Waypoints from start to goal: straight if clear, else one joint group at a time."""
        goal = self._within_limits(goal)
        if (not self.illegal and self.rig.table_guard is None) or self._path_clear([start, goal]):
            return [goal]
        for order in self.HOME_ORDERS:
            poses, q = [start], dict(start)
            for j in order:
                if abs(goal[j] - q[j]) > 0.5:
                    q = {**q, j: goal[j]}
                    poses.append(dict(q))
            if self._path_clear(poses):
                return poses[1:]
        return [goal]                            # nothing clear: go straight and slide along the zones

    def _save_illegal(self) -> None:
        self.settings["illegal_poses"] = self.illegal
        self.save_settings(self.settings)

    def _calib_command(self, action: str, s: str, kw: dict | None = None) -> None:
        guard = self.rig.table_guard
        kw = kw or {}
        if action == "illegal_mark":
            pose = {j: round(self.follower[j], 1) for j in ARM_JOINTS}
            self.illegal.append({"joints": pose, "radius": self.ILLEGAL_RADIUS_DEG,
                                 "note": str(kw.get("note", ""))[:80], "marked_at": time.strftime("%Y-%m-%d %H:%M")})
            self._save_illegal()
            self.message = (f"Illegal pose {len(self.illegal)} saved. The robot won't come within "
                            f"{self.ILLEGAL_RADIUS_DEG:.0f}° of it. Move away from it now.")
            return
        if action == "illegal_delete":
            i = int(kw.get("index", -1))
            if 0 <= i < len(self.illegal):
                self.illegal.pop(i)
                self._save_illegal()
                self.message = f"Illegal pose {i + 1} removed."
            return
        if action == "illegal_clear":
            self.illegal = []
            self._save_illegal()
            self.message = "All illegal poses removed."
            return
        if action == "rom_start":
            if self.joint_limits:
                # widen the old limits away for the check, else the robot can't show a bigger range
                self.saved_limits_during_rom, self.joint_limits = self.joint_limits, {}
            self.rom = {}
            self.message = "Range check: in Free drive, move each joint slowly to its furthest safe point, both ways."
        elif action == "rom_cancel":
            self.rom = None
            self.joint_limits = getattr(self, "saved_limits_during_rom", None) or self.joint_limits
            self.message = "Range check cancelled; limits unchanged."
        elif action == "rom_save" and self.rom:
            m = self.ROM_MARGIN_DEG
            self.joint_limits = {j: (round(lo + m, 1), round(hi - m, 1)) for j, (lo, hi) in self.rom.items() if hi - lo > 2 * m}
            self.settings["joint_limits"] = {j: list(v) for j, v in self.joint_limits.items()}
            self.save_settings(self.settings)
            self.rom = None
            self.saved_limits_during_rom = None
            self.message = "Joint limits saved. The robot now stays inside them."
        elif action == "rom_clear":
            self.joint_limits = {}
            self.settings.pop("joint_limits", None)
            self.save_settings(self.settings)
            self.message = "Saved joint limits removed."
        elif action == "touch_record":
            if guard is None:
                self.message = "The table guard is off in config.yaml, so desk touches aren't used."
                return
            joints = dict(self.follower)
            pt = guard.lowest_point(joints)
            self.touches.append({"joints": {k: round(v, 2) for k, v in joints.items()},
                                 "point": [round(float(x), 4) for x in pt]})
            self.message = f"Touch {len(self.touches)} recorded."
        elif action == "touch_undo" and self.touches:
            self.touches.pop()
            self.message = f"Removed the last touch ({len(self.touches)} left)."
        elif action == "touch_save":
            if guard is None or len(self.touches) < 3:
                self.message = "Record at least 3 desk touches first (5 is better)."
                return
            top, front = guard.fit_touches([t["point"] for t in self.touches])
            guard.set_desk(top, front, source="measured")
            self.settings["desk"] = {"top_z": round(top, 4), "front_edge_m": round(front, 4),
                                     "touches": self.touches}
            self.save_settings(self.settings)
            self.touches = []
            self.message = (f"Desk saved: front edge {100 * front:.1f} cm in front of the base, "
                            f"top {100 * (top - guard.base[2]):+.1f} cm from the model's.")
        elif action == "touch_clear":
            self.settings.pop("desk", None)
            self.save_settings(self.settings)
            self.touches = []
            if guard is not None:
                guard.reset_desk()
            self.message = "Measured desk removed; using the room scan again."

    def _calib_snapshot(self) -> dict:
        guard = self.rig.table_guard
        out = {"rom_active": self.rom is not None,
               "rom": {j: [round(a, 1), round(b, 1)] for j, (a, b) in (self.rom or {}).items()},
               "limits": {j: list(v) for j, v in self.joint_limits.items()},
               "touches": [{"ahead_cm": round(100 * guard.ahead(t["point"]), 1),
                            "height_cm": round(100 * (t["point"][2] - guard.base[2]), 1)} for t in self.touches]
                          if guard is not None else [],
               "guard": None,
               "illegal": [{"joints": b["joints"], "radius": b.get("radius", self.ILLEGAL_RADIUS_DEG), "any_pan": bool(b.get("any_pan")),
                            "note": b.get("note", ""), "marked_at": b.get("marked_at", "")} for b in self.illegal]}
        if guard is not None:
            out["guard"] = {"source": guard.source, "clearance_cm": round(100 * guard.clearance_m, 1),
                            "now_cm": None if not math.isfinite(guard.last_clearance) else round(100 * guard.last_clearance, 1),
                            "reason": getattr(guard, "last_reason", "desk")}
        return out

    def _step(self, target: dict[str, float], dt: float, speed: float) -> dict[str, float]:
        """Speed- and limit-capped step toward target; the follower's gripper stays put."""
        # Step from where the arm was last TOLD to go, not where it is: under gravity the motors lag a
        # little, and stepping from the measured pose leaves them only a degree or two of push, so a
        # slow move (going back to the reset pose) could stall with the arm stretched out. The target
        # never runs more than MAX_LEAD_DEG ahead of the real arm, so a blocked arm isn't yanked.
        guard = self.rig.table_guard
        g = self.gripper_hold
        # Where the arm REALLY is matters too: a stretched-out arm sags / overshoots a little past its command.
        real_pose = {j: self.follower[j] for j in ARM_JOINTS}
        real_c = guard.clearance({**real_pose, "gripper.pos": g}) if guard is not None else math.inf
        near_start = self.reset_pose is not None and max_gap(real_pose, self.reset_pose)[0] < START_ZONE_DEG
        limit = None if guard is None else (START_LIMIT_M if near_start else guard.clearance_m)
        lead = NEAR_LEAD_DEG if (guard is not None and real_c < 2 * limit) else MAX_LEAD_DEG
        last = getattr(self, "_last_sent", None) or {}
        cur = {}
        for j in ARM_JOINTS:
            real = self.follower[j]
            base = last.get(j, real)
            cur[j] = min(max(base, real - lead), real + lead)
        goal = {j: self._clamp_joint(j, target[j]) for j in ARM_JOINTS}
        if self.safety is not None:
            saved = self.safety.max_speed
            self.safety.max_speed = speed
            out = self.safety.limit_speed(cur, goal, dt)
            self.safety.max_speed = saved
        else:
            out = {j: cur[j] + max(-speed * dt, min(speed * dt, goal[j] - cur[j])) for j in ARM_JOINTS}
        out["gripper.pos"] = self.gripper_hold
        # Illegal poses: slide along the edge of a zone instead of stopping dead (smooth, and the
        # robot can curve around a zone on its way back to the start).
        self.pose_blocked = None
        if self.illegal:
            out = self._slide_past_illegal(cur, out)
        # Table guard and anything still not allowed: go as far along the step as is allowed.
        self.table_blocked = False
        ok = lambda pose: ((guard is None or guard.allows({**cur, "gripper.pos": g}, {**pose, "gripper.pos": g}, limit))
                           and (not self.illegal or self._illegal_hit(cur, pose) is None))
        if not ok(out):
            self.table_blocked = guard is not None and not guard.allows({**cur, "gripper.pos": g}, {**out, "gripper.pos": g}, limit)
            lo, hi = 0.0, 1.0
            for _ in range(8):                      # largest fraction of the step that is allowed
                mid = (lo + hi) / 2
                if ok({j: cur[j] + mid * (out[j] - cur[j]) for j in ARM_JOINTS}):
                    lo = mid
                else:
                    hi = mid
            out = {j: cur[j] + lo * (out[j] - cur[j]) for j in ARM_JOINTS}
        if guard is not None:
            c_out = guard.clearance({**out, "gripper.pos": g})
            if c_out >= limit + 0.005:
                self._last_safe = {j: out[j] for j in ARM_JOINTS}      # comfortably clear: remember it
            elif real_c < limit and self.state in ("practice", "recording") and getattr(self, "_last_safe", None):
                # Only while a person drives. On its own way home (to_reset) the robot follows its planned
                # path instead; pushing back there fought the path and made the arm bob up and down.
                # The real arm has sagged in: ease back toward the last comfortably clear pose.
                back = self._last_safe
                step = self.reset_speed * dt
                out = {j: cur[j] + max(-step, min(step, back[j] - cur[j])) for j in ARM_JOINTS}
                self.table_blocked = True
        out["gripper.pos"] = g
        self._last_sent = out
        return out

    def _laser(self, want: bool, now: float, force_off: bool = False):
        if force_off or self.guard is None:
            if self.rig.laser.is_on:
                self.rig.laser.off()
            self.laser_on, self.laser_reason = False, "off"
            return
        verdict = None
        if want and self.safety is not None:
            verdict = self.safety.pose_ok({**self.follower}, cats=[])
        reason = self.guard.set(want, verdict)
        self.laser_on, self.laser_reason = self.rig.laser.is_on, reason or "on"

    def _record(self, now: float):
        over, wrist = self.rig.read_overhead(), self.rig.read_wrist()
        if over is None or wrist is None:
            raise RuntimeError("A camera stopped sending pictures; recording stopped and the episode was not saved.")
        laser = 1.0 if self.laser_on else 0.0
        sent = getattr(self, "_last_sent", self.follower)
        state = np.array([self.follower[j] for j in ARM_JOINTS] + [laser], np.float32)
        action = np.array([sent[j] for j in ARM_JOINTS] + [laser], np.float32)
        self.store.add(state, action, over, wrist)
        self._latest = (over, wrist)

    def _encode_previews(self):
        import cv2
        frames = getattr(self, "_latest", None) if self.state in ("recording", "ending") else None
        over, wrist = frames if frames else (self.rig.read_overhead(), self.rig.read_wrist())
        out = {}
        for name, img in (("overhead", over), ("wrist", wrist)):
            if img is not None:
                ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ok:
                    out[name] = buf.tobytes()
        with self.lock:
            self.jpeg.update(out)
