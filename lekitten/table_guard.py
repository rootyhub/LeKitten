"""Table guard: keep the arm from hitting the surface it stands on.

Uses the shared 3D model of the SO-101 (lekitten.kinematics) to find the lowest point of the moving
parts (upper arm down to the gripper jaws and camera) that is over the desk, for any joint pose.
A move is refused if it would bring that point lower than `clearance_m` above the desk top, unless
the move goes upward (so the arm can always climb out). Beyond the desk's edge the arm may go lower.

Same code in sim and real. The desk is the room obstacle named in config (shared.table_guard.obstacle).
"""
from __future__ import annotations

import math

import numpy as np

from .kinematics import ArmKinematics

MOVING_BODIES = {"upper_arm", "lower_arm", "wrist", "gripper", "camera_mount", "moving_jaw_so101_v1"}
VISUAL_GROUP = 2      # the arm's real-shape meshes (not the simplified collision boxes)


class TableGuard:
    def __init__(self, cfg: dict, room: str, kin: ArmKinematics | None = None):
        import mujoco

        g = cfg["shared"].get("table_guard", {})
        self.clearance_m = float(g.get("clearance_m", 0.015))
        rcfg = cfg["rooms"][room]
        desk = next(o for o in rcfg["obstacles"] if o["name"] == g.get("obstacle", "desk"))
        (cx, cy, cz), (sx, sy, sz) = desk["center"], desk["size"]
        pad = float(g.get("edge_pad_m", 0.01))
        self.x0, self.x1 = cx - sx / 2 - pad, cx + sx / 2 + pad
        self.y0, self.y1 = cy - sy / 2 - pad, cy + sy / 2 + pad
        self.top = cz + sz / 2
        self.pad = pad
        spot = rcfg["arm_spots"][rcfg["arm_spot"]]
        yaw = math.radians(spot.get("yaw_deg", 0))
        self.base = np.array(spot["xyz"], float)
        self.forward = np.array([math.cos(yaw), math.sin(yaw)])
        self.source = "room scan"
        self._scan = (self.x0, self.x1, self.y0, self.y1, self.top)
        self.kin = kin or ArmKinematics(cfg, room, use_scene=False)
        m = self.kin.model
        self.geoms, self.verts = [], []
        for gi in range(m.ngeom):
            if (m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[gi] == VISUAL_GROUP
                    and m.body(m.geom_bodyid[gi]).name in MOVING_BODIES):
                mid = m.geom_dataid[gi]
                a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                v = m.mesh_vert[a:a + n]
                self.geoms.append(gi)
                self.verts.append(np.asarray(v[:: max(1, n // 400)]))   # ~400 points per part is plenty
        self.last_clearance = math.inf

    def lowest_point(self, joints: dict[str, float]) -> np.ndarray:
        """Room-frame (x, y, z) of the lowest point of the moving parts, anywhere (used for desk touches)."""
        self.kin.set_joints(joints)
        d = self.kin.data
        best = None
        for gi, v in zip(self.geoms, self.verts):
            p = d.geom_xpos[gi] + v @ d.geom_xmat[gi].reshape(3, 3).T
            i = int(np.argmin(p[:, 2]))
            if best is None or p[i, 2] < best[2]:
                best = p[i].copy()
        return best

    def ahead(self, point) -> float:
        """How far a room-frame point is in front of the arm's base centre (metres)."""
        return float(np.dot(np.asarray(point[:2]) - self.base[:2], self.forward))

    def front_edge(self) -> float:
        """Distance from the base centre to the desk's front edge, along the arm's forward direction."""
        f = self.forward
        if abs(f[0]) >= abs(f[1]):
            edge_x = (self.x1 if f[0] > 0 else self.x0) - math.copysign(self.pad, f[0])
            return (edge_x - self.base[0]) * math.copysign(1, f[0])
        edge_y = (self.y1 if f[1] > 0 else self.y0) - math.copysign(self.pad, f[1])
        return (edge_y - self.base[1]) * math.copysign(1, f[1])

    def set_desk(self, top: float, front_edge: float, source: str = "measured") -> None:
        """Use measured numbers: desk top height (room z) and front edge distance from the base centre."""
        self.top = float(top)
        f = self.forward
        if abs(f[0]) >= abs(f[1]):
            edge = self.base[0] + math.copysign(front_edge, f[0]) + math.copysign(self.pad, f[0])
            if f[0] > 0:
                self.x1 = edge
            else:
                self.x0 = edge
        else:
            edge = self.base[1] + math.copysign(front_edge, f[1]) + math.copysign(self.pad, f[1])
            if f[1] > 0:
                self.y1 = edge
            else:
                self.y0 = edge
        self.source = source

    def reset_desk(self) -> None:
        """Back to the desk from the room scan."""
        self.x0, self.x1, self.y0, self.y1, self.top = self._scan
        self.source = "room scan"

    def fit_touches(self, points: list) -> tuple[float, float]:
        """Desk top and front edge from the lowest points of poses that just touched the desk."""
        pts = np.asarray(points, float)
        top = float(np.median(pts[:, 2]))
        front = max(self.ahead(p) for p in pts) + 0.005   # the furthest touch was at (just inside) the edge
        return top, front

    def clearance(self, joints: dict[str, float]) -> float:
        """Metres between the desk top and the lowest moving part that is over the desk (inf if none)."""
        self.kin.set_joints(joints)
        d = self.kin.data
        best = math.inf
        for gi, v in zip(self.geoms, self.verts):
            p = d.geom_xpos[gi] + v @ d.geom_xmat[gi].reshape(3, 3).T
            over = (p[:, 0] > self.x0) & (p[:, 0] < self.x1) & (p[:, 1] > self.y0) & (p[:, 1] < self.y1)
            if over.any():
                best = min(best, float(p[over, 2].min()) - self.top)
        return best

    def allows(self, current: dict[str, float], new: dict[str, float], limit: float | None = None) -> bool:
        """May the arm go from `current` to `new`? Yes if it stays high enough, or if it's climbing."""
        c_new = self.clearance(new)
        self.last_clearance = c_new
        if c_new >= (self.clearance_m if limit is None else limit):
            return True
        # Already close: anything that doesn't get closer is fine (sideways moves, backing away).
        # 1 mm of give, so the model's own rounding doesn't freeze the arm.
        return c_new >= self.clearance(current) - 0.001
