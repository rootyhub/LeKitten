"""The real arm's measured surroundings (config real.workspace) keep it off the shelf, window,
power strip, camera clip, and stop it pulling the laser wire tight. Poses are real ones from 2026-11-28."""
from lekitten.config import load_config
from lekitten.workspace import WorkspaceGuard

G = WorkspaceGuard(load_config(), "living_room")
START = {"shoulder_pan.pos": -4.53, "shoulder_lift.pos": -100.92, "elbow_flex.pos": 98.02,
         "wrist_flex.pos": 44.0, "wrist_roll.pos": 3.03, "gripper.pos": 100.0}


def check(**kw):
    return G.check({**START, **kw})


def test_folded_start_pose_is_allowed():
    assert check()[0] >= 0.015      # the recorder uses 1.5 cm near the starting pose (it rests ~2 cm above the shelf)


def test_no_wire_limit_any_more():   # extension cable added 2026-11-28
    assert G.port is None


def test_reaching_down_at_the_front_edge_is_stopped():
    c, why = check(**{"shoulder_pan.pos": -28.3, "shoulder_lift.pos": 78.9, "elbow_flex.pos": -94.8, "wrist_flex.pos": 90.8})
    assert c < G.clearance_m and why in ("shelf top", "camera clip")


def test_a_normal_aiming_pose_is_fine():
    assert check(**{"shoulder_lift.pos": -60.0, "elbow_flex.pos": 60.0, "wrist_flex.pos": 60.0})[0] >= G.clearance_m


def test_backing_away_is_always_allowed():
    bad = {**START, "shoulder_pan.pos": -28.3, "shoulder_lift.pos": 78.9, "elbow_flex.pos": -94.8, "wrist_flex.pos": 90.8}
    back = {j: bad[j] + 0.1 * (START[j] - bad[j]) for j in bad}     # a tenth of the way home
    assert G.clearance(back) > G.clearance(bad)
    assert G.allows(bad, back)


def test_sideways_moves_allowed_when_already_close():
    # gripper reaching down at the front edge, already inside the keep-away distance:
    # turning the base a little (same height) must still work, not freeze the arm
    close = {**START, "shoulder_pan.pos": -28.3, "shoulder_lift.pos": 78.9, "elbow_flex.pos": -94.8, "wrist_flex.pos": 90.8}
    assert G.clearance(close) < G.clearance_m
    turned = {**close, "shoulder_pan.pos": -27.8}      # half a degree of base turn, a typical step
    assert G.allows(close, turned)


def test_way_home_from_a_wrist_down_pose_avoids_the_shelf():
    # 2026-11-28: an episode ended with the wrist bent down; the straight way home hit the shelf
    from lekitten.teleop.engine import Engine, Rig
    cfg = load_config()
    rig = Rig(name="t", arm=None, laser=None, read_overhead=lambda: None, read_wrist=lambda: None,
              wait=lambda s: None, close=lambda: None, table_guard=G)
    start = {k: v for k, v in START.items() if k != "gripper.pos"}
    e = Engine(rig, type("S", (), {"kind": "x"})(), None, None, cfg, start, lambda s: None, {})
    e.gripper_hold = 100.0
    stuck = {"shoulder_pan.pos": -2.1, "shoulder_lift.pos": -75.6, "elbow_flex.pos": 74.5,
             "wrist_flex.pos": 82.4, "wrist_roll.pos": 10.3}
    assert not e._path_clear([stuck, start])
    path = e._plan_home(stuck, start)
    assert len(path) > 1 and e._path_clear([stuck, *path])
