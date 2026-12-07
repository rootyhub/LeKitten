"""The table guard keeps the arm off the desk it stands on, and never traps it."""
import json
from pathlib import Path

import pytest

from lekitten.config import load_config
from lekitten.table_guard import TableGuard

CFG = load_config()
G = TableGuard(CFG, "living_room")
FOLDED = {"shoulder_pan.pos": -4.5, "shoulder_lift.pos": -100.9, "elbow_flex.pos": 97.0,
          "wrist_flex.pos": 44.0, "wrist_roll.pos": 3.0, "gripper.pos": 0.0}


def pose(lift, elbow, **kw):
    return {**FOLDED, "shoulder_lift.pos": lift, "elbow_flex.pos": elbow, **kw}


def test_folded_start_pose_is_allowed():
    assert G.clearance(FOLDED) >= G.clearance_m


def test_pushing_the_gripper_into_the_desk_is_refused():
    high, low = pose(0, 0), pose(40, 40)          # model: 40/40 puts the gripper ~8 cm into the desk
    assert G.clearance(low) < 0
    assert not G.allows(high, low)


def test_climbing_out_is_always_allowed():
    assert G.allows(pose(40, 40), pose(30, 30))


def test_a_normal_raised_pose_is_fine():
    assert G.allows(FOLDED, pose(-60, 60))


def test_desk_touches_move_the_desk():
    g = TableGuard(CFG, "living_room")
    # three touches 2 cm higher than the scan says, the furthest 30 cm out
    pts = [[g.base[0] + a, g.base[1], g.top + 0.02] for a in (0.10, 0.20, 0.30)]
    top, front = g.fit_touches(pts)
    g.set_desk(top, front)
    assert abs(g.top - (G.top + 0.02)) < 1e-9
    assert abs(g.front_edge() - 0.305) < 1e-6
    g.reset_desk()
    assert g.top == G.top and abs(g.front_edge() - G.front_edge()) < 1e-9
