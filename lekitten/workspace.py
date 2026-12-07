"""Workspace guard: the real arm's surroundings, measured from photos, checked against the arm's 3D model.

Everything is in the ARM's frame, in metres from the centre of its base: x forward (toward the room),
y to the arm's left, z up from the surface it stands on. config.yaml real.workspace lists:
  boxes  solid things the arm must stay `clearance_m` away from (shelf top, window ledge, wall,
         power strip and its plugs)
  wire   the laser's cable: the laser may never be further than length_m - slack_m from the port

For every pose the guard finds the worst "clearance": the closest any moving part of the arm (upper
arm down to the gripper jaws and camera) comes to a box, or how much wire is left. A move is refused
if it would bring that below the limit, unless it improves things (so the arm can always back out).
Same interface as lekitten.table_guard.TableGuard, so the recorder uses either.
"""
from __future__ import annotations

import math

import numpy as np

from .kinematics import ArmKinematics
from .table_guard import MOVING_BODIES, VISUAL_GROUP


class WorkspaceGuard:
    def __init__(self, cfg: dict, room: str, kin: ArmKinematics | None = None):
        import mujoco

        w = cfg["real"]["workspace"]
        self.clearance_m = float(w.get("clearance_m", 0.015))
        self.boxes = [(b["name"], np.array(b["min"], float), np.array(b["max"], float)) for b in w["boxes"]]
        # Per-box safety distance; check() reports clearance minus (that - the general one), so one limit fits all.
        self.extra = {b["name"]: float(b.get("clearance_m", self.clearance_m)) - self.clearance_m for b in w["boxes"]}
        # Far rule: parts further than from_m (horizontally) from the base keep a bigger distance.
        self.far = {b["name"]: (float(b["far"]["from_m"]), float(b["far"]["clearance_m"]) - self.clearance_m)
                    for b in w["boxes"] if "far" in b}
        wire = w.get("wire")
        self.port = None if not wire else np.array(wire["port"], float)
        self.wire_max = None if not wire else float(wire["length_m"]) - float(wire.get("slack_m", 0.02))
        self.source = "photos"

        rcfg = cfg["rooms"][room]
        spot = rcfg["arm_spots"][rcfg["arm_spot"]]
        yaw = math.radians(spot.get("yaw_deg", 0))
        self.base = np.array(spot["xyz"], float)
        c, s = math.cos(yaw), math.sin(yaw)
        self.R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])    # room frame -> arm frame
        self.kin = kin or ArmKinematics(cfg, room, use_scene=False)
        m = self.kin.model
        self.geoms, self.verts = [], []
        for gi in range(m.ngeom):
            if (m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[gi] == VISUAL_GROUP
                    and m.body(m.geom_bodyid[gi]).name in MOVING_BODIES):
                mid = m.geom_dataid[gi]
                a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                self.geoms.append(gi)
                self.verts.append(np.asarray(m.mesh_vert[a:a + n][:: max(1, n // 400)]))
        self.last_clearance = math.inf
        self.last_reason = ""

    def _to_arm(self, p: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):      # macOS's maths library gives false warnings here
            return (p - self.base) @ self.R.T

    def arm_points(self, joints: dict[str, float]) -> np.ndarray:
        """All sample points of the moving parts, in the arm frame."""
        self.kin.set_joints(joints)
        d = self.kin.data
        pts = [d.geom_xpos[gi] + v @ d.geom_xmat[gi].reshape(3, 3).T for gi, v in zip(self.geoms, self.verts)]
        return self._to_arm(np.concatenate(pts))

    def laser_point(self, joints: dict[str, float]) -> np.ndarray:
        self.kin.set_joints(joints)
        o, _ = self.kin.beam.ray(self.kin.data)
        return self._to_arm(np.asarray(o, float))

    def check(self, joints: dict[str, float]) -> tuple[float, str]:
        """(worst clearance in metres, what it is). Negative = touching / wire over-stretched."""
        pts = self.arm_points(joints)
        worst, why = math.inf, ""
        for name, lo, hi in self.boxes:
            # distance from each point to the box (0 inside), and how deep inside it is
            out = np.maximum(np.maximum(lo - pts, pts - hi), 0.0)
            dist = np.linalg.norm(out, axis=1)
            inside = dist == 0
            if inside.any():   # inside the box: negative, by how deep
                dist[inside] = -np.min(np.minimum(pts[inside] - lo, hi - pts[inside]), axis=1)
            dist = dist - self.extra.get(name, 0.0)
            if name in self.far:
                reach, more = self.far[name]
                dist = dist - more * (np.hypot(pts[:, 0], pts[:, 1]) > reach)
            val = float(dist.min())
            if val < worst:
                worst, why = val, name
        if self.port is not None:
            slack = self.wire_max - float(np.linalg.norm(self.laser_point(joints) - self.port))
            if slack < worst:
                worst, why = slack, "laser wire"
        return worst, why

    def clearance(self, joints: dict[str, float]) -> float:
        return self.check(joints)[0]

    def allows(self, current: dict[str, float], new: dict[str, float], limit: float | None = None) -> bool:
        c_new, why = self.check(new)
        self.last_clearance, self.last_reason = c_new, why
        if c_new >= (self.clearance_m if limit is None else limit):
            return True
        # Already close: anything that doesn't get closer is fine (sideways moves, backing away).
        # 1 mm of give, so the model's own rounding doesn't freeze the arm.
        return c_new >= self.clearance(current) - 0.001
