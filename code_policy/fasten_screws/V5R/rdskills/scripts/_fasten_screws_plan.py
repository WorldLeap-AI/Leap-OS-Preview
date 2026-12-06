"""Planning for scripts/fasten_screws.py (its private helper): which arm does what, grasps across a hex nut's flats, the carry to the end
of a threaded rod, relay spots between the arms.

Everything here works on measured quantities only: a nut's centre, the heading of one of its flat normals, its height (Part.h) and
width across the flats; a rod's axis (x, y) and the height of its end. The only priors are generic ones written where they are used
(a hex nut looks the same every 60 deg; a two-finger hand grips it across a pair of flats).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
import torch

from .. import calib
from ..motion import Line
from ._fasten_screws_twist import sym_headings, twist_window

TZ = calib.TABLE_Z
TCP_ABOVE_MID = 0.005  # TCP this far above the nut's mid-height when gripping (fingertips 12.6 mm below the TCP: ~2 mm above its bottom)
PRE_D = 0.07  # pre-grasp: TCP this far above the grasp
CARRY_CLEAR = (0.035, 0.025, 0.015)  # nut bottom this far above the highest rod end while carrying (lower ones when the arm cannot reach)
DROP_ABOVE = 0.002  # the nut is let go with its bottom this far above the rod's end (it drops onto the thread start and centres itself)
CROSS = 0.03  # a nut more than this past the table's middle (on the other arm's side) is brought by the other arm when it can


@dataclass
class Part:
    """A measured thing: centre (x, y), height of its top above the table (h), footprint long / short side, heading (yaw: for a nut a
    flat normal's heading, mod 60 deg), median Lab colour, the head mask, how it was measured."""

    kind: str  # "nut" (the thing with the hole) or "rod" (the threaded thing standing up)
    xy: np.ndarray
    h: float
    long: float
    short: float
    yaw: float
    lab: np.ndarray | None
    mask: np.ndarray | None = None
    score: float = 0.0
    prompt: str = ""
    src: str = ""
    info: dict = field(default_factory=dict)

    @property
    def top(self):
        return TZ + self.h

    def brief(self):
        return {"kind": self.kind, "xy": [round(float(self.xy[0]), 4), round(float(self.xy[1]), 4)], "h": round(float(self.h), 4),
                "size": [round(float(self.long), 4), round(float(self.short), 4)], "yaw": round(math.degrees(self.yaw), 1),
                "lab": None if self.lab is None else [int(v) for v in self.lab], "src": self.src}


def grip_offset(h):
    """TCP height above the nut's bottom when gripping a nut `h` tall."""
    return max(0.5 * h + TCP_ABOVE_MID, calib.TIP + 0.002)


def _np(x):
    return x.detach().cpu().numpy().astype(np.float64) if hasattr(x, "detach") else np.asarray(x, dtype=np.float64)


def pick_plan(arms, arm, nut: Part, q_near, lift_z, dest_xy=None, dest_bottom=None, headings=None, rod=None, prefer="room",
              edge_exit=False, parts=()):
    """Plans for taking `nut` straight down across a pair of flats with `arm` and carrying it (straight up to lift_z, straight across
    at lift_z, straight down) to dest_xy with its bottom at dest_bottom. One per usable heading (sym_headings), best first:
    rod given -> the most joint-6 room left for turning clockwise at the rod; else -> the least wrist turn.
    Every leg must be followable by the IK from the previous one (a separately solved end pose can be 2 pi away on joint 6, and a
    joint-space carry would swing the wrist round with the nut in it). -> [dict(a, R, q_pre, q_g, pre, g, up, over, dest, q_dest, room)]."""
    off = grip_offset(nut.h)
    g = np.array([nut.xy[0], nut.xy[1], TZ + off])
    pre = g + np.array([0.0, 0.0, PRE_D])
    if edge_exit:
        # [src:measured] At the reach boundary open fingertips only have to clear the measured nut before descending.
        pre[2] = TZ + nut.h + calib.TIP + DROP_ABOVE
        # [src:measured] Raise the nut by its own height before translating; continue rising on the way inboard.
        rise = min(lift_z, g[2] + nut.h)
        if not diagonal_clear(nut, dest_xy, rise-off, lift_z-off, parts):
            return []
    else:
        rise = lift_z
    out = []
    for a in (headings if headings is not None else sym_headings(nut.yaw, 6)):
        R = arms.rot_down(a)
        q_pre, ok = arms.solve(arm, pre, R, q_near, seeds=24, iters=60)
        if not ok:
            continue
        q_g, ok = arms.follow(arm, g, R, q_pre)
        if not ok:
            continue
        rec = {"a": a, "R": R, "q_pre": q_pre, "q_g": q_g, "pre": pre, "g": g, "room": 0.0}
        if dest_xy is not None:
            up = np.array([g[0], g[1], rise])
            over = np.array([dest_xy[0], dest_xy[1], lift_z])
            dest = np.array([dest_xy[0], dest_xy[1], dest_bottom + off])
            q, good = q_g, True
            for p0, p1 in ((g, up), (up, over), (over, dest)):
                m = Line(arms, arm, q, p0, p1, R, 0.0, v=0.02, lim=0.0)
                if not m.ok:
                    good = False
                    break
                q = m.goal_q
            if not good:
                continue
            rec.update(up=up, over=over, dest=dest, q_dest=q)
            if rod is not None:
                j6 = float(q[5])
                lo, hi = twist_window(j6, 6)
                rec["room"] = hi - j6
        out.append(rec)
    if rod is not None:
        out.sort(key=lambda r: -r["room"])
    else:
        out.sort(key=lambda r: abs(float(r["q_g"][5] - _np(q_near)[5])))
    return out


def lift_heights(rods):
    """Carry heights for the nut's bottom: CARRY_CLEAR above the highest rod end."""
    top = max([r.top for r in rods] + [TZ + 0.02])
    return [top + c for c in CARRY_CLEAR]


def plan_take(arms, arm, nut, q_near, rods, rod=None, dest_xy=None, dest_bottom=None, min_options=1):
    """The best pick-and-carry plan over the carry heights (highest first), if at least `min_options` grasp headings work there.
    -> (plan or None, lift bottom height)."""
    for lb in lift_heights(rods):
        lift_z = lb + grip_offset(nut.h)
        ps = pick_plan(arms, arm, nut, q_near, lift_z, dest_xy, dest_bottom, rod=rod)
        if len(ps) >= min_options:
            return ps[0], lb
    return None, None


def headings_around(yaw, fold=6, spread_deg=(0.0, 8.0, -8.0)):
    """Grasp headings across the flats, and a few degrees either side (the closing fingers turn a hex nut onto its flats)."""
    out = []
    for d in spread_deg:
        out += sym_headings(yaw + math.radians(d), fold)
    return out


def diagonal_clear(nut, destination, start_bottom, end_bottom, parts):
    """Check the rising nut clears every observed footprint, using the lowest point of the rising path over each one."""
    delta = np.asarray(destination)-nut.xy
    length = float(np.linalg.norm(delta))
    if not length:
        return False
    direction = delta/length
    # [src:measured] Circumscribed radii bound the measured footprints for any gripping heading.
    radius = 0.5 * math.hypot(nut.long,nut.short)
    for obj in parts:
        if obj is nut:
            continue
        separation = radius + 0.5*math.hypot(obj.long,obj.short)
        offset = obj.xy-nut.xy
        along = float(offset @ direction)
        perp2 = max(0.0, float(offset @ offset)-along**2)
        if perp2 >= separation**2:
            continue
        half = math.sqrt(separation**2-perp2)
        if along+half < 0 or along-half > length:
            continue
        entry = max(0.0, along-half)/length
        if start_bottom + entry*(end_bottom-start_bottom) <= obj.top + DROP_ABOVE:
            return False
    return True


def trip_plan(arms, arm, nut, q, rods, dest_xy, dest_bottom, parts, rod=None):
    """Pick and transfer using the measured flat heading first. Both delivery and tightening can use lower clearances and nearby headings."""
    for headings in (None, headings_around(nut.yaw)):
        for height in lift_heights(rods):
            candidates = pick_plan(arms, arm, nut, q, height+grip_offset(nut.h), dest_xy, dest_bottom, headings, rod)
            if candidates:
                return candidates[0]
    for height in lift_heights(rods):
        candidates = pick_plan(arms, arm, nut, q, height+grip_offset(nut.h), dest_xy, dest_bottom,
                               headings_around(nut.yaw), rod, edge_exit=True, parts=parts)
        if candidates:
            return candidates[0]
    return None


def reaches(arms, arm, xy, z, q_near):
    """Can `arm` reach (x, y, z) pointing straight down at some heading?"""
    for a in (0.0, math.pi / 3, -math.pi / 3, math.pi / 2):
        _, ok = arms.solve(arm, np.array([xy[0], xy[1], z]), arms.rot_down(a), q_near, seeds=16, iters=50)
        if ok:
            return True
    return False


def relay_spot(arms, q, giver, parts, used=(), clear=0.07, z=TZ + 0.015):
    """A table spot on the giver's side of the middle where both hands reach straight down, at least `clear` from every measured thing
    and from spots already used: candidates on a small grid between the arms, nearest the middle first. -> (x, y) or None."""
    side = -1.0 if giver == 0 else 1.0
    cands = []
    for dx in (0.05, 0.07, 0.09, 0.11):
        for y in (-0.30, -0.27, -0.33, -0.24, -0.21):
            cands.append((side * dx, y))
    others = [p.xy for p in parts] + [np.asarray(u) for u in used]
    for c in cands:
        if any(float(np.hypot(c[0] - o[0], c[1] - o[1])) < clear for o in others):
            continue
        if reaches(arms, 0, c, z + 0.02, q[0]) and reaches(arms, 1, c, z + 0.02, q[1]):
            return np.array(c)
    return None


def assign(arms, q, pairs, parts):
    """Which arm screws each rod (the one on its side), and whether it takes the nut itself or the other arm brings it to a relay spot.
    pairs: [(rod, nut)]. -> list of jobs dict(k, rod, nut, arm, giver or None, spot or None)."""
    jobs, used = [], []
    for k, (rod, nut) in enumerate(pairs):
        arm = 1 if rod.xy[0] > 0 else 0
        # take it directly only with some room to spare (the nut's heading is known only roughly yet: at least two headings must work)
        p, _ = plan_take(arms, arm, nut, q[arm], [r for r, _ in pairs], rod=rod, dest_xy=rod.xy, dest_bottom=rod.top + DROP_ABOVE, min_options=2)
        job = {"k": k, "rod": rod, "nut": nut, "arm": arm, "giver": None, "spot": None}
        side = 1.0 if arm == 1 else -1.0
        across = side * float(nut.xy[0]) < -CROSS  # well past the middle: the other hand brings it (reaching across is slow and fragile)
        if p is None or across:
            giver = 1 - arm
            spot = relay_spot(arms, q, giver, parts, used)
            if spot is not None:
                job.update(giver=giver, spot=spot)
                used.append(spot)
        jobs.append(job)
    return jobs
