"""The arm camera sits between the gripper jaws: the real arm must never be told to close past the limit."""
import copy

import yaml

from backends.real.arm import RealArm

CFG = yaml.safe_load(open("config.yaml"))


def make(limit=24.0):
    cfg = copy.deepcopy(CFG)
    cfg["real"]["gripper_max_closed"] = limit
    return RealArm(cfg, dry_run=True)


def test_closing_past_the_limit_is_capped():
    arm = make()
    arm.send_joints({"gripper.pos": 100.0, "elbow_flex.pos": 10.0})
    assert arm.read_joints()["gripper.pos"] == 24.0
    assert arm.read_joints()["elbow_flex.pos"] == 10.0   # other joints untouched


def test_opening_is_always_allowed():
    arm = make()
    arm.send_joints({"gripper.pos": 5.0})
    assert arm.read_joints()["gripper.pos"] == 5.0


def test_config_has_the_limit():
    assert CFG["real"]["gripper_max_closed"] <= 100
