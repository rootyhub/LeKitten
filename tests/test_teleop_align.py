"""Lining up before an episode: the follower comes to the leader when the leader is roughly in the reset pose."""
import time

import numpy as np

from lekitten.config import load_config
from lekitten.teleop.engine import Engine, Rig
from lekitten.teleop.inputs import ARM_JOINTS, Command, InputSource

RESET = {"shoulder_pan.pos": 0.0, "shoulder_lift.pos": -90.0, "elbow_flex.pos": 90.0,
         "wrist_flex.pos": 30.0, "wrist_roll.pos": 0.0}


class FakeArm:
    def __init__(self):
        self.j = {**RESET, "gripper.pos": 50.0}
    def connect(self): ...
    def disconnect(self): ...
    def read_joints(self):
        return dict(self.j)
    def send_joints(self, j):
        self.j.update(j)


class FakeLaser:
    is_on = False
    def on(self): self.is_on = True
    def off(self): self.is_on = False


class HeldLeader(InputSource):
    kind = "test"
    def __init__(self, pose):
        self.pose = pose
    def read(self, now):
        return Command(joints=dict(self.pose), trigger=100.0)


def make(offset_deg):
    cfg = load_config()
    leader = HeldLeader({**RESET, "elbow_flex.pos": RESET["elbow_flex.pos"] + offset_deg})
    arm = FakeArm()
    rig = Rig(name="test", arm=arm, laser=FakeLaser(), read_overhead=lambda: None, read_wrist=lambda: None,
              wait=lambda s: None, close=lambda: None)
    e = Engine(rig, leader, None, store=None, cfg=cfg, reset_pose=dict(RESET), save_settings=lambda s: None, settings={})
    e.state = "aligning"
    return e, arm


def run(e, seconds):
    dt = 1 / e.fps
    for k in range(int(seconds * e.fps)):
        e._tick(k * dt, dt)


def test_leader_roughly_there_robot_comes_to_it():
    e, arm = make(15)              # leader's elbow 15 deg off the reset pose: close enough
    run(e, 2)
    assert e.following
    assert abs(arm.j["elbow_flex.pos"] - 105) < 1     # the robot moved to match the leader
    assert e.gap[0] <= e.align_tol                    # so Start is unlocked


def test_leader_far_off_robot_stays_at_reset():
    e, arm = make(40)              # too far: the robot must not chase it
    run(e, 2)
    assert not e.following
    assert abs(arm.j["elbow_flex.pos"] - 90) < 1e-6


def test_follow_speed_is_gentle():
    e, arm = make(20)
    run(e, 0.2)                    # 0.2 s at the reset speed (45 deg/s) is at most 9 deg
    assert arm.j["elbow_flex.pos"] - 90 <= 0.2 * e.reset_speed + 1e-6


def test_save_reset_pose_uses_the_leader():
    e, arm = make(15)
    e.cmd = e.source.read(0.0)
    e.send("save_reset_pose")
    e._handle_commands(0.0)
    assert e.reset_pose["elbow_flex.pos"] == 105.0       # the leader's elbow, not the robot's (90)


class SaggingArm(FakeArm):
    """A heavy arm: it only moves when told to go more than 3 degrees past where it is (like a motor under load)."""
    def send_joints(self, j):
        for k, v in j.items():
            if k in ARM_JOINTS and abs(v - self.j[k]) > 3:
                self.j[k] = v - 3 * np.sign(v - self.j[k])


def test_slow_return_doesnt_stall_under_load():
    e, _ = make(0)
    arm = SaggingArm()
    arm.j.update({"shoulder_lift.pos": 22.0, "elbow_flex.pos": 14.0})   # stretched out, like after an episode
    e.rig.arm = arm
    e.state = "to_reset"
    run(e, 6)
    assert e.state == "aligning" or abs(arm.j["shoulder_lift.pos"] - RESET["shoulder_lift.pos"]) < 4


def test_target_never_runs_far_ahead_of_a_blocked_arm():
    e, arm = make(0)
    arm.send_joints = lambda j: None            # arm can't move at all
    arm.j.update({"shoulder_lift.pos": 22.0})
    e.state = "to_reset"
    run(e, 3)
    assert abs(e._last_sent["shoulder_lift.pos"] - 22.0) <= 15.0 + 2.0


def test_start_stays_unlocked_through_small_wobbles():
    e, arm = make(10)
    run(e, 2)
    assert e.ready
    e.source.pose["elbow_flex.pos"] += 12          # leader wobbles: robot is now >5 deg behind for a moment
    e._tick(0, 1 / e.fps)
    assert e.gap[0] > e.align_tol and e.ready      # still unlocked
    e.source.pose["elbow_flex.pos"] = RESET["elbow_flex.pos"] + 60   # leader taken far away
    e._tick(0, 1 / e.fps)
    assert not e.ready


def test_illegal_pose_blocks_approach_but_not_retreat():
    e, arm = make(0)
    e.state = "practice"
    bad = {**RESET, "elbow_flex.pos": 60.0}
    e.illegal = [{"joints": bad, "radius": 15.0}]
    e.source.pose = dict(bad)                          # leader heads straight for the illegal pose
    run(e, 3)
    assert e._illegal_distance(arm.read_joints(), e.illegal[0]) >= 15.0 - 2.0   # stopped at the edge
    assert e.pose_blocked == 0
    e.source.pose = dict(RESET)                        # going back works
    run(e, 3)
    assert abs(arm.j["elbow_flex.pos"] - 90) < 1 and e.pose_blocked is None


def test_mark_illegal_pose_saves_it():
    saved = {}
    e, arm = make(0)
    e.save_settings = lambda s: saved.update(s)
    e.follower = arm.read_joints()
    e._calib_command("illegal_mark", "practice", {"note": "wire tight"})
    assert saved["illegal_poses"][0]["note"] == "wire tight"
    assert saved["illegal_poses"][0]["joints"]["elbow_flex.pos"] == 90.0


def test_any_pan_illegal_pose_blocks_at_every_base_angle():
    e, arm = make(0)
    bad = {"joints": {**RESET, "shoulder_pan.pos": -40.0, "elbow_flex.pos": 60.0}, "radius": 10.0, "any_pan": True}
    near_other_side = {**RESET, "shoulder_pan.pos": 50.0, "elbow_flex.pos": 62.0}
    assert e._illegal_distance(near_other_side, bad) < 10      # base angle ignored
    bad["any_pan"] = False
    assert e._illegal_distance(near_other_side, bad) > 10
