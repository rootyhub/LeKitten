"""Clip-on holder for the overhead camera (Lemi fisheye module) on the front edge of a shelf.

    python hardware/overhead_camera_clip.py              # writes hardware/out/*.stl and a preview picture

Two parts:
  test_gauge.stl          ~10 min. Three clip gaps and four lens holes: find which fit best first.
  overhead_camera_clip.stl the holder. Edit the numbers below with what the test gauge showed.

Print both lying on their side (the flat side face down), PLA or PETG, 0.2 mm layers, 30% infill,
no supports. Coordinates: millimetres; shelf top at z=0, shelf front face at y=0, shelf goes +y.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from manifold3d import Manifold

# --- measurements (from the tape-measure photos; refine with the test gauge) -------------------
SHELF_EDGE = 16.0      # top of shelf to bottom of its front lip
GRIP = 0.3             # clip gap is this much smaller than the shelf edge, so it grips
LENS_D = 19.0          # lens ring diameter
BODY = 20.0            # square camera body behind the lens
TILT_DEG = 20          # how far the camera points down from horizontal. 20 centres the rug (it spans ~4-42 deg
                       # below level from the shelf edge); fisheye, so +-5 deg hardly matters
DROP = 6.0             # extra space between the shelf's underside and the camera holder

# --- design ---------------------------------------------------------------------------------
WALL = 3.0             # thickness of the clip
WIDTH = BODY + 0.6 + 2 * 2.4   # clip width = holder width
TOP_JAW = 22.0         # how far the clip reaches over the shelf top
HOOK = 6.0             # how far the bottom hook reaches behind the lip
RIM = 2.4              # camera pocket walls
POCKET_DEPTH = 9.0     # how deep the camera sits in its pocket (open at the back)
CABLE_SLOT = 9.0       # opening in the bottom wall for the cable block (cable points down)
OUT = Path(__file__).with_name("out")


def box(x0, x1, y0, y1, z0, z1) -> Manifold:
    return Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def lens_hole(d: float, length: float) -> Manifold:
    """A round hole along -y, with a pointed top (towards +x) so it prints without supports
    when the part lies on its side."""
    r = d / 2
    c = Manifold.cylinder(length, r, r, 64)
    tip = Manifold.cylinder(length, 0.05, 0.05, 8).translate([r * np.sqrt(2), 0, 0])
    return Manifold.hull(c + tip).rotate([90, 0, 0]).translate([0, length / 2, 0])


def clip(width: float, gap: float) -> Manifold:
    """C-shaped clip around the shelf's front edge (the shelf fills z in [-gap, 0], y > 0)."""
    top = box(0, width, -WALL, TOP_JAW, 0, WALL)
    front = box(0, width, -WALL, 0, -gap - WALL, WALL)
    hook = box(0, width, -WALL, HOOK, -gap - WALL, -gap)
    # small ridge at the tip of each jaw so it snaps on and holds
    ridge_t = box(0, width, TOP_JAW - 2, TOP_JAW, -0.6, 0)
    ridge_b = box(0, width, HOOK - 2, HOOK, -gap, -gap + 0.6)
    return top + front + hook + ridge_t + ridge_b


def camera_holder() -> Manifold:
    """Camera pocket looking along -y (before tilting), centred on x=0, z=0."""
    inner = BODY + 0.6
    outer = inner + 2 * RIM
    plate_t = 2.4
    shell = box(-outer / 2, outer / 2, -plate_t, POCKET_DEPTH, -outer / 2, outer / 2)
    pocket = box(-inner / 2, inner / 2, 0, POCKET_DEPTH + 1, -inner / 2, inner / 2)
    hole = lens_hole(LENS_D + 0.6, plate_t * 4).translate([0, 0, 0])
    cable = box(-CABLE_SLOT / 2, CABLE_SLOT / 2, 0, POCKET_DEPTH + 1, -outer / 2 - 1, -inner / 2 + 0.1)
    # zip-tie slots through the left and right walls, near the back: a tie goes round the camera's back
    ties = [box(sx * inner / 2 - 1 if sx > 0 else -outer / 2 - 1, sx * outer / 2 + 1 if sx > 0 else -inner / 2 + 1,
                POCKET_DEPTH - 5, POCKET_DEPTH - 2, -2.5, 2.5) for sx in (1, -1)]
    out = shell - pocket - hole - cable
    for t in ties:
        out = out - t
    return out


def holder_part() -> Manifold:
    gap = SHELF_EDGE - GRIP
    c = clip(WIDTH, gap)
    outer = BODY + 0.6 + 2 * RIM
    top_rim = box(-outer / 2, outer / 2, -2.4, POCKET_DEPTH, outer / 2 - RIM, outer / 2)
    h = camera_holder()
    # Tilt the lens forward and down, then hang the holder so the back of its top wall sits just
    # in front of the clip's front wall, DROP below the shelf's underside.
    t = np.radians(TILT_DEG)
    back_top = np.array([0, POCKET_DEPTH * np.cos(t) - outer / 2 * np.sin(t), POCKET_DEPTH * np.sin(t) + outer / 2 * np.cos(t)])
    move = [WIDTH / 2, -WALL - back_top[1], -gap - WALL - DROP - back_top[2]]
    h = h.rotate([TILT_DEG, 0, 0]).translate(move)
    top_rim = top_rim.rotate([TILT_DEG, 0, 0]).translate(move)
    global PLACE
    PLACE = lambda m: m.rotate([TILT_DEG, 0, 0]).translate(move)   # puts holder-frame parts in place
    # solid neck: everything between the clip's front wall and the holder's top wall
    neck = Manifold.hull(box(0, WIDTH, -WALL, 0, -gap - WALL - 1, -gap - WALL + 2) + top_rim)
    return c + neck + h


def camera_dummy() -> tuple[Manifold, Manifold]:
    """A rough stand-in for the camera and its cable, in place in the holder (for pictures only)."""
    holder_part()   # sets PLACE
    body = box(-BODY / 2, BODY / 2, 0.3, 10, -BODY / 2, BODY / 2)
    lens = Manifold.cylinder(7, LENS_D / 2, LENS_D / 2, 48).rotate([90, 0, 0]).translate([0, 0.3, 0])
    block = box(-3, 3, 1, 7, -BODY / 2 - 7, -BODY / 2)                       # where the cable leaves the body
    cable = Manifold.cylinder(45, 1.8, 1.8, 24).translate([0, 4, -BODY / 2 - 7 - 45])
    return PLACE(body + lens), PLACE(block + cable)


def on_side(m: Manifold) -> Manifold:
    """Turn a part so its x=0 side face lies on the print bed (z=0)."""
    return m.rotate([0, -90, 0])


def notches(n: int, x0: float, y0: float, z0: float, z1: float) -> Manifold:
    """n small notches in a row, so you can tell test pieces apart (1, 2, 3...)."""
    out = Manifold()
    for k in range(n):
        out += box(x0 + k * 2.4, x0 + k * 2.4 + 1.2, y0, y0 + 2, z0, z1)
    return out


GAUGE_GAPS = (-0.6, -0.3, 0.0)        # clip gaps vs SHELF_EDGE, test clips 1, 2, 3
GAUGE_HOLES = (-0.2, 0.4, 1.0, 1.6)   # lens holes vs LENS_D, holes 1, 2, 3, 4


def test_gauge() -> Manifold:
    """Three short test clips and a plate with four lens holes, laid out ready to print."""
    out = Manifold()
    for i, dg in enumerate(GAUGE_GAPS):
        c = clip(8, SHELF_EDGE + dg) - notches(i + 1, 1.5, TOP_JAW - 8, WALL - 0.8, WALL + 1)
        out += on_side(c).translate([0, i * 30, 0])
    plate = box(0, 4 * 25, 0, 26, 0, 2.4)
    for i, dd in enumerate(GAUGE_HOLES):
        d = LENS_D + dd
        plate -= Manifold.cylinder(5, d / 2, d / 2, 64).translate([12.5 + i * 25, 13, -1])
        plate -= notches(i + 1, 4 + i * 25, 0.5, 1.6, 3)
    return out + plate.translate([-60, 100, 0])


def save(m: Manifold, name: str):
    import trimesh
    mesh = m.to_mesh()
    tm = trimesh.Trimesh(vertices=mesh.vert_properties[:, :3], faces=mesh.tri_verts)
    OUT.mkdir(exist_ok=True)
    tm.export(OUT / f"{name}.stl")
    return tm


if __name__ == "__main__":
    a = save(on_side(holder_part()), "overhead_camera_clip")
    b = save(test_gauge(), "test_gauge")
    for n, t in (("overhead_camera_clip", a), ("test_gauge", b)):
        print(f"{n}.stl  {t.extents.round(1)} mm  watertight={t.is_watertight}  pieces={len(t.split(only_watertight=False))}  "
              f"volume={t.volume / 1000:.1f} cm3  lowest z={t.bounds[0][2]:.2f}")
