"""Helpers of scripts/fill_pen_holder.py (only that script uses them; the general parts are filed in requests/fill_pen_holder.md).

Thin long things lying on the table ("sticks": pens, markers) are measured in one top-down wrist view: axis, length, width profile and
which end is the narrow one. Common sense used: a pen's writing end is its narrow, tapered end (the clip, the button and the cap's top are
at the other end), and it is the end that goes down in a pen holder.
A stick is grasped from above across its axis, a few cm past its middle towards the wide end, and stood up by turning the hand 90 deg
about the closing axis: a stick that turns with the fingers ends narrow end down, and one that pivots on the two finger contacts hangs
narrow end down, because more of it is below the contacts. An open container that the other hand holds up is filled from above with
the stick upright, the hand's lowest point just above the rim.
The container is taken deep into the open hand, the way the human demonstrations hold it: its near side against the palm, the fingers
along its sides, the wrist camera just above its near rim. A thing pinched only between the two pads turns about the line between
them like a hinge when a pen pushes on it; against the palm it cannot.
Nothing here knows a task, an asset or a layout: every size and position comes from the images and the robot model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os

import numpy as np
import torch

from .. import calib, grasp as G, objects as O, seg as Sg
from ..kin import hand_rot, side_rot

TZ = calib.TABLE_Z
TIP = calib.TIP

# writing instruments people call "pens" on a desk (common sense, not the scene): SAM 3 prompts for the noun in the instruction
SYNONYMS = {"pen": ("pen", "marker", "highlighter")}


def thing_prompts(noun):
    w = " ".join(str(noun).lower().split())
    sing = w[:-1] if w.endswith("s") and not w.endswith("ss") else w
    return list(SYNONYMS.get(sing, (sing,)))


# ---------------------------------------------------------------------- measuring sticks in a top view


@dataclass(eq=False)  # compared by identity (it holds arrays)
class Stick:
    centre: np.ndarray  # (2,) middle of the axis on the table
    d: np.ndarray  # (2,) unit axis, pointing at the narrow end (the end that goes down)
    length: float
    width: float  # median width across the axis, seen from above
    height: float = 0.015  # thickness (lying); from the head estimate when there is one
    conf: float = 0.0  # how clearly one end is the narrow one (0 = cannot tell)
    pts: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # footprint points (subsampled)
    score: float = 0.0
    info: dict = field(default_factory=dict)

    def at(self, s):
        """The axis point s metres from the middle towards the narrow end."""
        return self.centre + self.d * s

    def flip(self):
        self.d = -self.d
        self.info["flipped"] = not self.info.get("flipped", False)


def width_profile(s, t, lo, hi, px, step=0.002):
    """Width across the axis in bins along it: (bin centres, widths); empty bins get 0."""
    edges = np.arange(lo, hi + step, step)
    k = np.clip(((s - lo) / step).astype(int), 0, len(edges) - 2)
    wmax = np.full(len(edges) - 1, -np.inf)
    wmin = np.full(len(edges) - 1, np.inf)
    np.maximum.at(wmax, k, t)
    np.minimum.at(wmin, k, t)
    w = np.where(np.isfinite(wmax) & np.isfinite(wmin), wmax - wmin + px, 0.0)
    return 0.5 * (edges[:-1] + edges[1:]), w


def t_profile(s, t, lo, hi, step=0.002):
    """Per bin along the axis: (min t, max t) across it (the two side edges), NaN where empty."""
    edges = np.arange(lo, hi + step, step)
    k = np.clip(((s - lo) / step).astype(int), 0, len(edges) - 2)
    a = np.full(len(edges) - 1, np.inf)
    b = np.full(len(edges) - 1, -np.inf)
    np.minimum.at(a, k, t)
    np.maximum.at(b, k, t)
    a[~np.isfinite(a)] = np.nan
    b[~np.isfinite(b)] = np.nan
    return np.stack((a, b), 1)


def narrow_end(sc, w, lo, hi):
    """Which end of a width profile is the writing end. Common sense: a pen's writing end is its slim end - the front of a pen narrows
    to its tip or its cap, the bulk (grip, clip, barrel end, a highlighter's wide body) is towards the back. Cue: the front quarter
    (15-35 % of the length from that end) is slimmer than the back quarter, and the width-weighted (w^2) centre of the profile lies towards
    the back. (Held-out s101, 260 top-view measurements of 40 pens of 5 kinds, not cut by the image border: right 97.7 %; the end-taper
    alone 69 %.) -> (+1 for the `hi` end, -1 for the `lo` end, confidence, info)."""
    n = len(w)
    f = (sc - lo) / max(hi - lo, 1e-6)
    ok = w > 0.25 * max(float(np.median(w)), 1e-6)  # gaps (something on top of it) do not count
    mid = float(np.median(w[ok])) if ok.any() else 1e-3
    q = lambda a, b: float(w[(f >= a) & (f < b) & ok].mean()) if ((f >= a) & (f < b) & ok).any() else mid  # noqa: E731
    quarter = (q(0.15, 0.35) - q(0.65, 0.85)) / mid  # > 0: the lo quarter is wider, so hi is the slim end
    cw = float((f[ok] * w[ok] ** 2).sum() / max((w[ok] ** 2).sum(), 1e-12))
    bulk = -(cw - 0.5)  # > 0: the bulk is towards lo
    score = quarter + 2.0 * bulk
    seg = max(0.012, 0.12 * (hi - lo))
    end_w = (float(w[sc < lo + seg].mean()), float(w[sc > hi - seg].mean())) if n > 2 else (0.0, 0.0)
    return (1 if score > 0 else -1), abs(score), {"mid_w": round(mid, 4), "quarter": round(quarter, 3), "bulk": round(bulk, 3),
                                                 "end_w": [round(end_w[0], 4), round(end_w[1], 4)]}


def measure_stick(cam, mask, z_plane, min_px=60):
    """A stick's axis, length, width and narrow end from its mask in a (near) top-down view, on the horizontal plane z_plane. -> Stick or None."""
    vs, us = np.nonzero(mask)
    if len(us) < min_px:
        return None
    P = cam.to_plane(us + 0.5, vs + 0.5, z_plane)[:, :2]
    P = P[np.isfinite(P).all(1)]
    if len(P) < min_px:
        return None
    c = P.mean(0)
    ev, evec = np.linalg.eigh(np.cov((P - c).T))
    d = evec[:, int(np.argmax(ev))]
    n = np.array([-d[1], d[0]])
    s, t = (P - c) @ d, (P - c) @ n
    lo, hi = float(np.percentile(s, 0.3)), float(np.percentile(s, 99.7))
    dist = float(np.linalg.norm(cam.pos - np.array([c[0], c[1], z_plane])))
    px = cam.pixel_size_at(dist)
    if hi - lo < 0.02:
        return None
    sc, w = width_profile(s, t, lo, hi, px)
    width = float(np.median(w[w > 0])) if (w > 0).any() else 0.0
    sign, conf, info = narrow_end(sc, w, lo, hi)
    centre = c + d * 0.5 * (lo + hi)
    st = Stick(centre, d * sign, hi - lo + px, width, conf=conf, pts=P[:: max(1, len(P) // 400)], info=info)
    st.info.update(px_mm=round(1000 * px, 2), n_px=int(len(us)), d_raw=[round(float(d[0]), 4), round(float(d[1]), 4)], prof_raw=w, prof_s=sc,
                   tw=t_profile(s, t, lo, hi),
                   profile=[round(float(v), 4) for v in (w if sign > 0 else w[::-1])][::2])
    return st


def sticks_job(cam, rgb, prompts, self_mask, z_plane, min_len=0.06, max_len=0.30, max_w=0.05, min_aspect=2.5, threshold=0.12):
    """SAM 3 on a (near) top-down wrist image for the prompts -> [Stick] (elongated things only), best score first."""
    seg = Sg.segmenter()
    res = seg.many(rgb, list(prompts), threshold, 60)
    cands = []
    for text in prompts:
        sc, ms = res[text]
        for s_, m in zip(sc, ms):
            if self_mask is not None:
                m = m & ~self_mask
            if m.sum() < 60:
                continue
            cands.append((float(s_), m, text))
    cands = Sg.dedup(sorted(cands, key=lambda c: -c[0]), overlap=0.5)
    out = []
    for s_, m, text in cands:
        st = measure_stick(cam, m, z_plane)
        if st is None:
            continue
        border = bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())
        st.score = s_
        st.info.update(prompt=text, sam=round(s_, 3), border=border)
        if not (min_len <= st.length <= max_len and 0.003 <= st.width <= max_w and st.length >= min_aspect * st.width):
            continue
        out.append((st, m))
    return out


def same_stick(a: Stick, b: Stick, tol=0.025):
    """Whether two measurements are of the same thing: centres within tol of each other's axis segment, axes within 25 deg."""
    def seg_dist(p, st):
        v = p - st.centre
        s = float(np.clip(v @ st.d, -st.length / 2, st.length / 2))
        return float(np.linalg.norm(v - st.d * s))

    return min(seg_dist(a.centre, b), seg_dist(b.centre, a)) < tol and abs(float(a.d @ b.d)) > math.cos(math.radians(25))


# ---------------------------------------------------------------------- grasping a stick


TILTS = tuple(math.radians(v) for v in (0, 15, -15, 30, -30, 45, -45))
FT = 0.012  # finger thickness along the closing axis (gripper geometry)


def finger_room(g, u, d, half, others):
    """Smallest distance (m) from the two open fingers' footprints at grasp point g (closing axis u, stick axis d) to other things' table
    points (N, 2); +inf when there are none."""
    if others is None or len(others) == 0:
        return float("inf")
    best = float("inf")
    for sgn in (-1.0, 1.0):
        fc = g + u * sgn * (half + 0.5 * FT)
        v = others - fc
        du = np.clip(np.abs(v @ u) - (0.5 * FT + 0.002), 0, None)
        dd = np.clip(np.abs(v @ d) - 0.013, 0, None)
        best = min(best, float(np.sqrt(du ** 2 + dd ** 2).min()))
    return best


def stick_grasps(st: Stick, others, tip_z=0.003, offs=(0.04, 0.03, 0.05, 0.02, 0.06), margin=0.012):
    """Top-down grasps across the stick, the closing line `off` past the middle towards the wide end (fingers kept 1.8 cm in from that
    end), most room for the fingers first. The closing axis u = (d_y, -d_x): with hand_rot(ang) the hand's third axis is -d, so after
    the stand-up turn the wrist camera (on that axis) is above the hand, not below it. -> [grasp.Grasp]"""
    u = np.array([st.d[1], -st.d[0]])
    ang = math.atan2(u[1], u[0])
    half = float(np.clip(0.5 * st.width + margin, 0.012, 0.0445))
    out = []
    seen = []
    for k, off in enumerate(offs):
        off = min(off, 0.5 * st.length - 0.018)
        if off < 0.008 or any(abs(off - o) < 0.004 for o in seen):
            continue
        seen.append(off)
        g = st.at(-off)
        room = finger_room(g, u, st.d, half, others)
        if room < 0.002:
            continue
        cost = 0.01 * k + 0.03 * max(0.0, 0.012 - room) / 0.012
        gr = G.Grasp(np.array([g[0], g[1], TZ + tip_z + TIP]), ang, half, float(st.width), cost, tip_z, False, "stick", TILTS)
        gr.info.update(off=round(off, 4), room=round(min(room, 1.0), 4))
        out.append(gr)
    out.sort(key=lambda g_: g_.cost)
    return out


@dataclass
class StickPick:
    g: object
    R: torch.Tensor
    pos: np.ndarray
    pre: np.ndarray
    lift: np.ndarray
    q: torch.Tensor
    q_pre: torch.Tensor
    q_lift: torch.Tensor
    tilt: float
    total: float
    extra: dict = None

    @property
    def info(self):
        return {"tilt_deg": round(math.degrees(self.tilt), 1), "pos": np.round(self.pos, 4).tolist(), "ang_deg": round(math.degrees(self.g.ang), 1),
                "half": round(self.g.half, 4), "off": self.g.info.get("off"), "room": self.g.info.get("room"), "total": round(self.total, 4)}


def plan_stick_pick(arms, arm, cands, q_now, used=(), lift=0.05, pre_d=0.07, tilt_cost=0.004, obstacles=None, n_cands=6, check=None, n_check=6):
    """Like grasp.plan_pick, but only the hand orientation hand_rot(g.ang, tilt) (no flip: it decides where the wrist camera ends up
    after the stand-up turn). The grasp pose, the pre-grasp pre_d back along the approach and the lift pose on one IK branch.
    check(StickPick) -> extra dict or None: run on the best n_check options; the first that passes is returned with .extra set (else the
    best one with .extra None). -> StickPick or None."""
    cands = [g for g in cands if not G.similar(g, used)][:n_cands]
    options = []
    for g in cands:
        poses, combos = [], []
        for tilt in g.tilts:
            R = hand_rot(g.ang, tilt)
            a = R[:, 0].numpy().astype(np.float64)
            pos = g.pos.copy()
            low = pos[2] + a[2] * TIP - 0.011 * abs(math.sin(tilt))
            if low < TZ + g.zt:
                pos[2] += TZ + g.zt - low
            pre = pos - a * pre_d
            up = pos + np.array([0.0, 0.0, lift])
            combos.append((tilt, R, pos, pre, up, len(poses)))
            poses += [(pos, R), (pre, R), (up, R)]
        sol = arms.solve_many(arm, poses, q_now[arm])
        for tilt, R, pos, pre, up, k0 in combos:
            (q, ok), (qp, okp), (ql, okl) = sol[k0], sol[k0 + 1], sol[k0 + 2]
            if not (ok and okp and okl) or float((qp - q).abs().max()) > 1.2 or float((ql - q).abs().max()) > 1.2:
                continue
            if obstacles is not None and len(obstacles):
                # the pre-grasp clear of everything; the grasp pose clear of the obstacles (its fingertips are meant to be near the table)
                if not bool(arms.clear(arm, qp[None], obstacles=obstacles, obstacle_margin=0.01)[0]):
                    continue
                if not bool(arms.clear(arm, q[None], table_margin=-0.05, obstacles=obstacles, obstacle_margin=0.005, static=False)[0]):
                    continue
            move = float((qp - torch.as_tensor(q_now[arm], dtype=torch.float32)).abs().max())
            total = g.cost + tilt_cost * abs(math.degrees(tilt)) + 0.005 * move
            options.append(StickPick(g, R, pos, pre, up, q, qp, ql, tilt, total))
    if not options:
        return None
    options.sort(key=lambda o: o.total)
    if check is not None:
        for o in options[:n_check]:
            extra = check(o)
            if extra is not None:
                o.extra = extra
                return o
    options[0].extra = None
    return options[0]


def stick_estimate(st: Stick):
    """An objects.Estimate stand-in for a measured stick (skills.pick wants one): points along the axis at half its thickness."""
    s = np.linspace(-0.5 * st.length, 0.5 * st.length, 40)
    P = np.stack([st.at(v) for v in s])
    P = np.concatenate([np.c_[P, np.full(len(P), TZ + z)] for z in (0.002, 0.5 * st.height, st.height)])
    yaw = math.atan2(st.d[1], st.d[0])
    yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2
    return O.Estimate(P, 0.003, (float(st.centre[0]), float(st.centre[1])), (float(st.length), float(st.width)), yaw, float(st.height), 0.0, "stick")


# ---------------------------------------------------------------------- standing it up


def rotvec(v):
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def turn_rot(R, d_tip):
    """Hand rotation after turning 90 deg about the closing axis (R's 2nd column) so that the horizontal direction d_tip (from the grasp
    towards the narrow end) points straight down."""
    R = np.asarray(R, dtype=np.float64)
    u = R[:, 1]
    d3 = np.array([d_tip[0], d_tip[1], 0.0])
    s = float(np.cross(u, d3)[2])
    return rotvec(u * (math.pi / 2 if s < 0 else -math.pi / 2)) @ R


def plan_stand_up(arms, a, q_now, p, Rt, z_up):
    """The pose to stand a held stick up at: TCP straight above p at z_up, hand rotation Rt turned about the vertical by whatever the arm
    reaches (the stick hangs vertically under the hand, so any turn about the vertical is fine), preferring little turn and the hand
    pointing away from the arm's base. -> (R (3, 3), q) or None."""
    base = np.asarray(calib.ARM_BASE_POS[a][:2], dtype=np.float64)
    out = np.asarray(p[:2], dtype=np.float64) - base
    out /= np.linalg.norm(out) + 1e-9
    order = []
    for dpsi in np.radians(np.arange(-180, 180, 20)):
        R = rotz(dpsi) @ np.asarray(Rt, dtype=np.float64)
        ah = R[:2, 0] / (np.linalg.norm(R[:2, 0]) + 1e-9)
        order.append((abs(dpsi) / math.pi + 0.6 * (1.0 - float(ah @ out)), R))
    order.sort(key=lambda o: o[0])
    poses = [((p[0], p[1], z_up), torch.as_tensor(R, dtype=torch.float32)) for _, R in order]
    sol = arms.solve_many(a, poses, q_now, seeds=12, iters=45)
    for (q, ok), (_, R) in zip(sol, order):
        if ok and bool(arms.clear(a, q[None])[0]):
            return R, q
    return None


# ---------------------------------------------------------------------- the container


@dataclass
class Container:
    centre: np.ndarray  # (2,)
    bottom: float  # z of its base
    height: float
    r_in: float  # opening radius (the measured outline less the wall clearance: see container_of)
    r_out: float  # outer radius (measured outline)
    held: bool = False
    floor_dz: float = 0.008  # see FLOOR_DZ

    @property
    def top(self):
        return self.bottom + self.height

    @property
    def floor(self):
        return self.bottom + self.floor_dz  # where a pen's lower end is planned to stand: the measured base + the floor clearance

    def moved(self, dxyz):
        return Container(self.centre + np.asarray(dxyz[:2]), self.bottom + float(dxyz[2]), self.height, self.r_in, self.r_out, self.held, self.floor_dz)

    def points(self, step=0.015):
        """Sample points of its outer cylinder (obstacle points for the arms)."""
        out = []
        for z in np.arange(self.bottom, self.top + 1e-9, step):
            for a in np.linspace(0, 2 * math.pi, max(8, int(2 * math.pi * self.r_out / step)), endpoint=False):
                out.append((self.centre[0] + self.r_out * math.cos(a), self.centre[1] + self.r_out * math.sin(a), z))
        return np.array(out)


# [src:rl] placement corrections for the container, millimetre sizes the cameras do not measure. Set from exploration (fix_o3,
#   2026-11-18): code copy w2 with RDSK_PEN_EXPLORE=f1, one value of each per episode, dev seed 103 layouts 0-29 (30 episodes; the draws
#   were seeded by the env index, so 10 distinct values each); pens in per episode by thirds: floor 0-5.3 / 5.3-10.7 / 10.7-16 mm 3.17 /
#   3.78 / 3.33 (+- 0.15-0.37), wall 0-4 / 4-8 mm 3.22 / 3.67 (+- 0.14-0.27; 8-12 mm not drawn): no third better by 2 standard errors,
#   so the range's middle by the rule written before (REPORTS 2026-11-18 09:26) - the same values as V5R:
#   WALL     the opening's radius is the measured outline's inner reach less this (pens are aimed at least this far inside it)
#   FLOOR_DZ a pen's lower end is planned to stand this far above the container's measured base (the descent itself stops by feel)
WALL = 0.006
FLOOR_DZ = 0.008
EXPLORE = {"f1": {"wall": (0.0, 0.012), "floor": (0.0, 0.016)}}  # development only: RDSK_PEN_EXPLORE=f1 draws both once per episode


def explore(ctx):
    """The container corrections for this episode: {"wall", "floor"} = the constants above unless a development variable is set
    (RDSK_PEN_EXPLORE=f1: uniform in EXPLORE["f1"], seeded by RDSK_PEN_SEED and the env index)."""
    out = {"wall": WALL, "floor": FLOOR_DZ}
    spec = os.environ.get("RDSK_PEN_EXPLORE", "")
    if spec in EXPLORE:
        rng = np.random.default_rng(int(os.environ.get("RDSK_PEN_SEED", "0")) * 1000 + int(ctx.i))
        for k, (lo, hi) in EXPLORE[spec].items():
            out[k] = float(rng.uniform(lo, hi))
    return out


def container_of(est, corr=None):
    """Container geometry from its estimate. The opening: the largest circle about the centre that fits inside the outline near the
    top (the smallest reach of the outline over all directions; the footprint rectangle's short side is up to 5 mm more for an
    outline that is not a rectangle), less the wall clearance; the outer radius: the outline's largest reach (measured)."""
    corr = corr or {"wall": WALL, "floor": FLOOR_DZ}
    short = float(est.size[1])
    c = np.array(est.centre, dtype=np.float64)
    h = float(est.height)
    band = est.slice(0.6 * h, h)
    P = (band if len(band) >= 30 else est.points)[:, :2] - c
    reach = min(float((P @ np.array([math.cos(t), math.sin(t)])).max()) for t in np.radians(np.arange(0.0, 360.0, 10.0)))
    r_in = min(0.5 * short, reach) - float(corr["wall"])
    # [src:measured] the outline's largest reach + [src:hand-set] 4 mm clearance for the fingers (was 0.82 x the footprint's half
    #   diagonal, a shape prior)
    r_out = float(np.linalg.norm(P, axis=1).max()) + 0.004
    return Container(c, float(est.table_z), h, r_in, r_out, False, float(corr["floor"]))


def container_grasps(est, arm, n=14, all_sides=False):
    """Level side grasps of an upright container (grasp search on its hull), the hand coming from its own arm's side or from the robot's
    side (the other arm needs the far side and the top free); all_sides: from any side (a later attempt, when those did not work)."""
    s = 1.0 if arm == 1 else -1.0
    out = []
    for g in G.candidates(est, n=20 if all_sides else n, side=True):
        if not g.side:
            continue
        a = np.array([math.cos(g.ang), math.sin(g.ang)])
        if s * a[0] > 0.35 and not all_sides:  # the hand would be on the other arm's side
            continue
        g.cost += 0.03 * (1.0 + s * a[0])  # preferred: from the arm's outer side, so the other hand comes in from the opposite side
        # and high: the pads at about 6/7 of its height, well above the centre of mass of the container and what is put in it, so that
        # it hangs from the finger pads instead of balancing on them. A two-finger grip gives way by turning about the line between the
        # pads (held-out: the container tipped along the holding hand's approach, i.e. about that line); the higher that line above the
        # centre of mass, the more the weight pulls it back upright after a push. Held low (V2R) it tipped 15-50 deg as pens went in;
        # the human demonstrations hold it high (pads 9 cm up a 12 cm holder).
        g.cost += 0.6 * abs(g.zt - 0.86 * float(est.height))
        out.append(g)
    out.sort(key=lambda g_: g_.cost)
    return out


# ---------------------------------------------------------------------- the hand's own shape (robot model), holding deep


OPEN_HALF = 0.5 * calib.OPEN_GAP
# From the robot model's hand and finger shapes (TCP frame: x = approach, y = closing axis, z = the wrist camera's side):
PALM_NUB = 0.061  # the stop in the middle of the palm is this far behind the TCP (about 1 cm wide across, 3 cm tall)
PALM_FACE = 0.067  # the cross beam's front face beside it
PAD_BACK = 0.006  # the flat finger pads reach from the fingertip to this far behind the TCP ...
SHANK_SLOPE = 0.155  # ... further back the fingers' inner faces recede by this much per metre (the open hand is a shallow V)
CAM_HALF = (0.014, 0.046, 0.014)  # the wrist camera's body about its optical centre (half sizes along x, y, z)
CAM_LOW = 0.027  # the camera body's lowest part above the hand's mid plane (its front edge is pitched down)


def deep_grasps(est, arm, all_sides=False, push=0.008, cam_gap=0.003, step_deg=15):
    """Level side grasps that take an upright container deep into the open hand (the human demonstrations hold it like this): the hand
    goes in along its approach until the container's near side meets the palm (`push` further, so that it does meet it: the container
    slides that little on the table; with 3 mm it was left up to 5 mm short of the palm on held-out layouts, free to turn until it
    met it), then the fingers close along its two sides. The hand's mid plane is as high as the wrist camera
    (on the upper side of the hand, just behind the palm) allows: the camera body ends `cam_gap` above the near rim, which is also
    where the demonstrations hold (about 3/4 up). Held so, the palm stops the container turning about the line between the fingers
    both ways; pinched between the pads alone it turned 10-20 deg whenever a pen pushed on it or on the pens in it (held-out truth).
    Where the palm meets it comes from the perceived outline at that height and the hand's shape. -> [grasp.Grasp] (kind 'deep',
    info: depth = how far the TCP is past the container's centre along the approach when seated, lat = sideways offset)."""
    c = np.array(est.centre, dtype=np.float64)
    h = float(est.height)
    zt = h - (CAM_LOW + cam_gap)
    if zt < max(0.04, 0.45 * h):  # too low a thing for the camera to pass over its rim: not for this hold
        return []
    band = est.slice(zt - 0.03, min(h, zt + 0.03))
    P = (band if len(band) >= 30 else est.points)[:, :2] - c
    s = 1.0 if arm == 1 else -1.0
    out = []
    for ang in np.radians(np.arange(0.0, 360.0, step_deg)):
        a = np.array([math.cos(ang), math.sin(ang)])
        u = np.array([-a[1], a[0]])
        if s * a[0] > 0.35 and not all_sides:  # the hand would come from the other arm's side
            continue
        x, y = P @ a, P @ u
        lat = 0.5 * (float(y.max()) + float(y.min()))
        w = 0.5 * (float(y.max()) - float(y.min()))
        if w > OPEN_HALF - 0.003:  # does not pass between the open fingertips
            continue
        mid = np.abs(y - lat) <= 0.005 + est.res
        depth = float(x.min()) + PALM_FACE
        if mid.any():
            depth = min(depth, float(x[mid].min()) + PALM_NUB)
        if depth < 0.0:  # deeper than the hand: the fingers would close on its near half and squeeze it out
            continue
        cost = 0.03 * (1.0 + s * a[0]) + 6.0 * max(0.0, w - 0.036)  # from the arm's outer side; rather the narrow way between the fingers
        pos = np.r_[c + a * (depth + push) + u * lat, est.table_z + zt]
        g = G.Grasp(pos, float(ang), OPEN_HALF, 2.0 * w, cost, zt, True, "deep", (0.0,))
        g.info.update(depth=round(depth, 4), lat=round(lat, 4), w=round(w, 4), near=round(-float(x.min()), 4), far=round(float(x.max()), 4))
        out.append(g)
    out.sort(key=lambda g_: g_.cost)
    return out


def plan_deep_pick(arms, arm, cands, q_now, lift, used=(), back=0.008, rim_clear=0.015, n_cands=10):
    """Reachable deep grasp, the open hand coming DOWN over the container (fingers either side of it, palm `back` behind its near
    side), then forward against it. Needs no room behind the container, which a level approach from behind does (the pre-grasp
    10 cm back was out of reach for containers near the arm's base or far out: 3 of 10 held-out layouts).
    -> grasp.PickPlan (pre = where the hand comes down to, hover = above it, clear of the rim) or None."""
    cands = [g for g in cands if not G.similar(g, used)][:n_cands]
    best = None
    for g in cands:
        R = side_rot(g.ang, 0.0, False)  # level, wrist camera on the upper side
        a = np.array([math.cos(g.ang), math.sin(g.ang), 0.0])
        pos = np.asarray(g.pos, dtype=np.float64)
        low = pos - a * (back + 0.008)
        top = low + np.array([0.0, 0.0, 0.03 + 0.03 + rim_clear])  # the fingers' base blocks (3 cm below the mid plane) above the rim
        up = pos + np.array([0.0, 0.0, lift])
        sol = arms.solve_many(arm, [(pos, R), (low, R), (top, R), (up, R)], q_now[arm])
        (q, ok), (ql, okl), (qt, okt), (qu, oku) = sol
        if not (ok and okl and okt and oku):
            continue
        if max(float((ql - q).abs().max()), float((qt - ql).abs().max()), float((qu - q).abs().max())) > 1.2:  # one branch
            continue
        if not bool(arms.clear(arm, qt[None])[0]):
            continue
        move = float((qt - torch.as_tensor(q_now[arm], dtype=torch.float32)).abs().max())
        total = g.cost + 0.005 * move
        if best is None or total < best.total:
            best = G.PickPlan(arm, g, R, pos, low, up, q, ql, qu, 0.0, total, hover=top, q_hover=qt)
    return best


def seated_centre(plan):
    """Where a container taken with a deep grasp is once the hand has closed on it: against the palm, midway between the fingers."""
    g = plan.g
    R = np.asarray(plan.R.numpy() if hasattr(plan.R, "numpy") else plan.R, dtype=np.float64)
    a = R[:2, 0] / (np.linalg.norm(R[:2, 0]) + 1e-9)
    u = R[:2, 1] / (np.linalg.norm(R[:2, 1]) + 1e-9)
    return np.asarray(plan.pos[:2], dtype=np.float64) - a * float(g.info["depth"]) - u * float(g.info["lat"]) * float(np.sign(u @ np.array([-a[1], a[0]])))


def hand_model(arms, arm, q, half=None):
    """A closer model of one arm for two hands working within a few cm of each other (the library's Arms.body has 2 cm balls for the
    camera and the palm): points (K, 3) and radii (K,). Fingers at their actual half gap (inner faces: flat pads, then receding
    towards the palm), cross beam, wrist camera body as a row of balls of its real thickness, the mount behind it; links from
    Arms.body. -> (P, r, n_hand: the first n_hand points are the hand)."""
    q = torch.as_tensor(q, dtype=torch.float32)
    p, R = arms.fk(arm, q)
    p, R = p.numpy().astype(np.float64), R.numpy().astype(np.float64)
    hf = OPEN_HALF if half is None else float(half)
    pts, rad = [], []
    for sgn in (-1.0, 1.0):
        for x, r in ((TIP - 0.005, 0.005), (-0.006, 0.007), (-0.02, 0.009), (-0.035, 0.012), (-0.05, 0.014)):
            inner = hf + SHANK_SLOPE * max(0.0, -x - PAD_BACK)
            pts.append((x, sgn * (inner + r), 0.0))
            rad.append(r)
        for z in (-0.017, 0.017):  # the finger's base block
            pts.append((-0.064, sgn * (hf + 0.0085 + 0.014), z))
            rad.append(0.014)
    for y in (-0.07, -0.035, 0.0, 0.035, 0.07):  # cross beam
        for z in (-0.014, 0.014):
            pts.append((-0.082, y, z))
            rad.append(0.016)
    cx, cy, cz = (float(v) for v in arms.cam_in_tcp[arm][:3, 3])
    for y in (-0.032, -0.016, 0.0, 0.016, 0.032):  # camera body
        pts.append((cx, cy + y, cz))
        rad.append(CAM_HALF[0])
    pts += [(cx - 0.035, cy, cz - 0.015), (-calib.TCP_OFFSET[0], 0.0, 0.0), (-0.11, 0.0, 0.0)]
    rad += [0.025, 0.035, 0.03]
    Ph = p + np.asarray(pts) @ R.T
    Pl, rl = arms.body(arm, q[None])
    Pl, rl = Pl[0].numpy().astype(np.float64)[14:], rl.numpy().astype(np.float64)[14:]
    return np.concatenate((Ph, Pl)), np.concatenate((np.asarray(rad), rl)), len(pts)


def gap2(A, B):
    """Smallest surface gap between two hand_model results."""
    D = np.linalg.norm(A[0][:, None] - B[0][None], axis=-1) - A[1][:, None] - B[1][None]
    return float(D.min())


def hand_low2(M, centre, radius):
    """Lowest surface point of a hand_model's hand within `radius` (horizontal) of centre; +inf if none."""
    P, r = M[0][: M[2]], M[1][: M[2]]
    near = np.hypot(P[:, 0] - centre[0], P[:, 1] - centre[1]) < radius + r
    return float((P[near, 2] - r[near]).min()) if near.any() else float("inf")


# ---------------------------------------------------------------------- two arms: clearances


def body_np(arms, arm, q, half=None):
    """Arms.body points and radii (numpy); half: the fingers' real half gap (the model has them fully open), e.g. closed on a pen."""
    q = torch.as_tensor(q, dtype=torch.float32)[None]
    P, r = arms.body(arm, q)
    P, r = P[0].numpy().astype(np.float64), r.numpy().astype(np.float64)
    if half is not None:
        p, R, _ = arms.fk_batch(arm, q)
        hp = arms.hand_pts.numpy().astype(np.float64).copy()
        hp[0:4, 1] = np.sign(hp[0:4, 1]) * (half + 0.004)
        P[:4] = p[0].numpy() + hp[0:4] @ R[0].numpy().T
    return P, r


def gap(arms, a, qa, Pb, rb, half=None):
    """Smallest surface gap between arm a's body at qa (fingers at half gap `half`) and the body points (Pb, rb)."""
    Pa, ra = body_np(arms, a, qa, half)
    D = np.linalg.norm(Pa[:, None] - Pb[None], axis=-1) - ra[:, None] - rb[None]
    return float(D.min())


def hand_low(arms, a, q, centre, radius, half=None):
    """Lowest surface point of arm a's hand within `radius` (horizontal) of centre; +inf if none."""
    P, r = body_np(arms, a, q, half)
    P, r = P[:14], r[:14]
    near = np.hypot(P[:, 0] - centre[0], P[:, 1] - centre[1]) < radius + r
    return float((P[near, 2] - r[near]).min()) if near.any() else float("inf")


# ---------------------------------------------------------------------- where to hold the container, how to put a stick in


def hold_spot(arms, ha, pa, q, grasp_pos, R, box: Container, sticks_pts, lift, comfort, B_typ, above=0.07, half_h=None, over=0.045):
    """Where and how the holding arm holds the container up: the same grip moved (and turned about the container's vertical axis by up to
    90 deg), lifted `lift`, such that the other arm reaches over the opening with a level hand `over` above the rim (clear of the
    holding hand: its wrist camera is just above the near rim) and at the carry height (bottom of a held stick `above` over the rim),
    and the place is clear of the sticks still lying there. Candidates: the present place, then points towards `comfort` (in front of
    the robot on the holding arm's side: where the demonstrations hold it). Preferred: the holding hand pointing towards the other
    arm, so that the other hand comes in from the far side. -> dict(centre, p, R, q, n_ins, clear, k, dyaw_deg, cost) or None."""
    grasp_pos = np.asarray(grasp_pos, dtype=np.float64)
    R = np.asarray(R.numpy() if hasattr(R, "numpy") else R, dtype=np.float64)
    rel = grasp_pos[:2] - box.centre  # hand relative to the container's axis
    c0 = box.centre.copy()
    sx = 1.0 if comfort[0] >= 0 else -1.0
    cands = [c0] + [c0 + t * (comfort - c0) for t in (0.35, 0.7, 1.0)] + [comfort + np.array(v) for v in
                                                                          ((0.04 * sx, 0.0), (0.0, -0.04), (0.04 * sx, -0.04), (-0.03 * sx, 0.0), (0.08 * sx, 0.0), (0.06 * sx, 0.05))]
    yaws = np.radians([0, 30, -30, 60, -60, 90, -90])
    best = None
    q_now = q[ha]
    top = box.top + lift
    base_p = np.asarray(calib.ARM_BASE_POS[pa][:2], dtype=np.float64)
    for k, c in enumerate(cands):
        poses = []
        for d in yaws:
            Rz = rotz(d)
            p = np.r_[c + Rz[:2, :2] @ rel, grasp_pos[2] + lift]
            poses.append((p, torch.as_tensor(Rz @ R, dtype=torch.float32)))
        sol = arms.solve_many(ha, poses, q_now, seeds=10, iters=45)
        w = base_p - c
        w /= np.linalg.norm(w) + 1e-9
        for (qh, ok), d, (p, Rh) in zip(sol, yaws, poses):
            if not ok or float((qh - torch.as_tensor(q_now, dtype=torch.float32)).abs().max()) > 2.2:
                continue
            Mb = hand_model(arms, ha, qh, half_h)
            ins = [(np.array([c[0], c[1], top + over]), _side(psi)) for psi in np.radians(np.arange(0, 360, 30))]
            ins += [(np.array([c[0], c[1], top + above + B_typ]), _side(psi)) for psi in np.radians(np.arange(0, 360, 30))]
            s2 = arms.solve_many(pa, ins, q[pa], seeds=8, iters=40)
            n_rel = [okp and gap2(hand_model(arms, pa, qp, 0.012), Mb) > 0.008 for qp, okp in s2[:12]]
            n_hi = [okp for qp, okp in s2[12:]]
            n_ins = sum(a_ and b_ for a_, b_ in zip(n_rel, n_hi))
            clear = float(np.min(np.hypot(sticks_pts[:, 0] - c[0], sticks_pts[:, 1] - c[1]))) if len(sticks_pts) else 1.0
            ah = Rh.numpy().astype(np.float64)[:2, 0]
            ah /= np.linalg.norm(ah) + 1e-9
            # a place the other hand cannot come to is no place at all (a far-out container kept where it was with no way in, because
            # pens lay near every nearer place: every pen of that held-out layout failed); pens lying near are only in the way
            cost = (float(np.linalg.norm(c - c0)) + 0.3 * float(np.linalg.norm(c - comfort)) + 0.05 * abs(float(d)) + (0.0 if clear > box.r_out + 0.11 else 0.3)
                    + (0.0 if n_ins >= 2 else (0.6 if n_ins == 1 else 1.2)) - 0.01 * min(n_ins, 4) + 0.04 * (1.0 - float(ah @ w)))
            cand = {"centre": c, "p": p, "R": Rh.numpy().astype(np.float64), "q": qh, "n_ins": n_ins, "clear": round(clear, 3), "k": k,
                    "dyaw_deg": round(math.degrees(float(d)), 0), "cost": round(cost, 3)}
            if best is None or cost < best["cost"]:
                best = cand
        if best is not None and best["k"] == 0 and best["cost"] < 0.3:
            break
    return best


def _side(psi):
    a = np.array([math.cos(psi), math.sin(psi), 0.0])
    u = np.array([-math.sin(psi), math.cos(psi), 0.0])
    return torch.tensor(np.stack((a, u, np.cross(a, u)), 1), dtype=torch.float32)


def plan_insert(arms, a, q_a, R_now, v_h, B, box: Container, slot, b, q_b, hand_clear=0.010, margin=0.006, max_ik=24, half=0.012, keep=0.4, dpsis=None,
                above=0.03, floor_gap=0.006, slot_off=None, half_b=None, min_in=0.045, max_raise=0.05, stats=None):
    """A level-ish hand holding an upright stick (axis point = TCP + R v_h, its lower end B below that) over the container's opening:
    the turn about the vertical (any: the stick stays upright) that the arm reaches, its hand clear of the other arm (hand_model: the
    holding hand's wrist camera stands just above the near rim), preferring to face the holding hand across the container (its own
    body on the far side) and little turning. The release height is the lowest at which the hand clears the rim and the other hand;
    raised (in 5 mm steps, up to max_raise) where it does not, as long as the stick's lower end is still min_in inside.
    stats: a dict that gets counts of why turns were rejected (for the log when there is no way).
    -> dict(R, p_above, p_rel, q_above, q_rel, z_low, raised, tip_above_floor, ...) or None."""
    def count(key):
        if stats is not None:
            stats[key] = stats.get(key, 0) + 1

    R_now = np.asarray(R_now, dtype=np.float64)
    v_h = np.asarray(v_h, dtype=np.float64)
    Mb = hand_model(arms, b, q_b, half_b)
    _, Rb = arms.fk(b, torch.as_tensor(q_b, dtype=torch.float32))
    hb = Rb.numpy().astype(np.float64)[:2, 0]
    hb = hb / (np.linalg.norm(hb) + 1e-9)
    order = []
    for dpsi in (np.radians(np.arange(-180, 180, 15)) if dpsis is None else dpsis):
        R = rotz(dpsi) @ R_now
        ah = R[:2, 0]
        nh = float(np.linalg.norm(ah))
        face = 1.0 + (float(ah @ hb) / nh if nh > 0.3 else 0.0)  # 0: the two hands point at each other across the container
        order.append((face + keep * abs(dpsi) / math.pi, dpsi, R))
    order.sort(key=lambda x: x[0])
    tried, found = 0, []
    for pref, dpsi, R in order:
        if tried >= max_ik or (found and tried >= 8):
            break
        tried += 1
        v = R @ v_h
        if slot_off is not None:  # (along the hand's approach, along its closing axis), both horizontal once the stick stands
            ah = R[:2, 0] / (np.linalg.norm(R[:2, 0]) + 1e-9)
            uh = R[:2, 1] / (np.linalg.norm(R[:2, 1]) + 1e-9)
            slot = box.centre + ah * slot_off[0] + uh * slot_off[1]
        xy = np.asarray(slot, dtype=np.float64) - v[:2]
        z_min = max(box.top + hand_clear + 0.012, box.floor + B + floor_gap - v[2])  # later sticks: the floor is taken, let go higher
        z_above = max(z_min, box.top + B + above - v[2])
        Rt = torch.as_tensor(R, dtype=torch.float32)
        q_ab, ok = arms.solve(a, (xy[0], xy[1], z_above), Rt, q_a, seeds=16, iters=50)
        if not ok:
            count("ik_above")
            continue
        if gap2(hand_model(arms, a, q_ab, half), Mb) < margin:
            count("gap_above")
            continue
        got, last = None, "ik_rel"
        for raised in np.arange(0.0, max_raise + 1e-9, 0.005):
            z_rel = z_min + float(raised)
            if raised > 0 and z_rel + v[2] - B > box.top - min_in:  # the lower end would hardly be inside any more
                break
            q_rel, ok = arms.follow(a, (xy[0], xy[1], z_rel), Rt, q_ab, iters=40)
            if not ok:
                last = "ik_rel"
                continue
            Ma = hand_model(arms, a, q_rel, half)
            if hand_low2(Ma, box.centre, box.r_out + 0.01) < box.top + hand_clear:
                last = "rim"
                continue
            if gap2(Ma, Mb) < margin:
                last = "other_hand"
                continue
            got = (z_rel, q_rel, float(raised))
            break
        if got is None:
            count(last)
            continue
        z_rel, q_rel, raised = got
        z_above = max(z_above, z_rel)
        # how far a touch-stopped descent may go on: to the floor if the hand may be that low, else no lower than the release height
        z_low = z_rel
        z_floor = max(box.top + hand_clear + 0.012, box.floor + B + 0.004 - v[2])
        if raised == 0.0 and z_floor < z_rel - 1e-4:
            q_lo, ok = arms.follow(a, (xy[0], xy[1], z_floor), Rt, q_rel, iters=40)
            if ok:
                Ml = hand_model(arms, a, q_lo, half)
                if hand_low2(Ml, box.centre, box.r_out + 0.01) >= box.top + hand_clear and gap2(Ml, Mb) >= margin:
                    z_low = z_floor
        # a release raised by the hand's clearance lets the stick fall onto those already in: turning the hand about the vertical is
        # cheaper than that
        found.append((pref + 30.0 * raised, {"R": R, "p_above": np.array([xy[0], xy[1], z_above]), "p_rel": np.array([xy[0], xy[1], z_rel]), "q_above": q_ab,
                                            "z_low": z_low, "q_rel": q_rel, "dpsi_deg": round(math.degrees(dpsi), 1), "raised": round(raised, 4),
                                            "slot": np.round(slot, 4).tolist(), "face": round(pref - keep * abs(dpsi) / math.pi, 2),
                                            "tip_above_floor": round(z_rel + v[2] - B - box.floor, 4)}))
    return min(found, key=lambda f: f[0])[1] if found else None


def plan_upright(arms, a, q_now, R_grasp, p_grasp, axis_pt, d_tip, B, z_lift, box: Container, slot_off, st, b, q_b, above=0.03, n_try=8, floor_gap=0.008,
                 half_b=None):
    """For a stick about to be grasped (hand rotation R_grasp at TCP p_grasp, its axis point axis_pt, narrow end along d_tip, B from the
    fingers): the hand rotation that stands it up narrow end down AND goes over the container's opening with no further turn (the
    stand-up turn followed by a turn about the vertical), the one the arm reaches with the least joint motion. -> dict(R, q_up, z_up,
    ins, v_h) or None."""
    R_grasp = np.asarray(R_grasp, dtype=np.float64)
    v_h = R_grasp.T @ (np.asarray(axis_pt, dtype=np.float64) - np.asarray(p_grasp, dtype=np.float64))
    Rt = turn_rot(R_grasp, d_tip)
    opts = []
    for dpsi in np.radians(np.arange(-180, 180, 20)):
        R = rotz(dpsi) @ Rt
        v = R @ v_h
        z_up = max(z_lift + 0.02, box.top + B + above - v[2])
        opts.append((R, z_up, v))
    sol = arms.solve_many(a, [((p_grasp[0], p_grasp[1], z), torch.as_tensor(R, dtype=torch.float32)) for R, z, _ in opts], q_now, seeds=10, iters=40)
    ranked = []
    for (q, ok), (R, z, v) in zip(sol, opts):
        if ok:
            ranked.append((float((q - torch.as_tensor(q_now, dtype=torch.float32)).abs().max()), R, z, q))
    ranked.sort(key=lambda r: r[0])
    fallback = None
    for move, R, z, q in ranked[:n_try]:
        ins = plan_insert(arms, a, q, R, v_h, B, box, None, b, q_b, half=0.5 * st.width, dpsis=[0.0], above=above, max_ik=1, slot_off=slot_off,
                          floor_gap=floor_gap, half_b=half_b)
        if ins is None:
            continue
        got = {"R": R, "q_up": q, "z_up": z, "ins": ins, "v_h": v_h, "move": round(move, 3)}
        if ins["raised"] < 0.01:  # a turn that lets go low first
            return got
        fallback = fallback or got
    return fallback


def slot_offset(box: Container, k, st: Stick):
    """Where in the opening the k-th stick goes, in the inserting hand's frame (along its approach, along its closing axis). A held
    stick's thin side (its thickness lying) is along the approach, its wide side along the closing axis. The first two go side by side
    along the approach, either side of the middle (two wide ones fit next to each other on their thin sides); later ones to the sides
    along the closing axis, where the first two leave room. Never closer to the wall than the stick's half size + 3 mm."""
    th, wd = 0.5 * st.height, 0.5 * st.width
    if k % 4 in (0, 1):
        s = min(th + 0.001, max(0.0, box.r_in - th - 0.003))
        return (-s if k % 4 == 0 else s, 0.0)
    t = max(0.0, box.r_in - wd - 0.003)
    return (0.0, t if k % 4 == 2 else -t)


def slot_alternatives(box: Container, k, st: Stick):
    """Places in the opening to try in turn for the k-th stick when it is lowered by feel (same frame as slot_offset: along the
    inserting hand's approach, along its closing axis): slot_offset first; then, for a thin stick that goes beside the wide ones, the
    other side and the corners between (the side away from the holding hand first); for a wide one the other half and the middle."""
    first = slot_offset(box, k, st)
    th, wd = 0.5 * st.height, 0.5 * st.width
    if k % 4 in (0, 1):
        more = [(-first[0], 0.0), (0.0, 0.0)]
    else:
        t = max(0.0, box.r_in - wd - 0.003)
        d = 0.7 * t
        sg = 1.0 if first[1] >= 0 else -1.0
        more = [(0.0, -sg * t), (-d, sg * d), (-d, -sg * d), (-t, 0.0), (d, sg * d), (d, -sg * d)]
    out = [first]
    for c in more:
        if all(math.hypot(c[0] - o[0], c[1] - o[1]) > 0.004 for o in out):
            out.append(c)
    return out



def feel_places(box: Container, slot0, ah, uh, others, step=0.006):
    """Where to lower a stick by feel, in turn (world xy): the planned place; then, if it comes down on something there, places
    one and two steps around it - away from the middle first (the ends of the sticks that are in lean over the middle; the gaps are
    by the wall), then along the wall, then inwards; then the other places of the plan (`others`: offsets along the inserting
    hand's approach `ah` and closing axis `uh`)."""
    slot0 = np.asarray(slot0, dtype=np.float64)
    out = [slot0]
    rad = slot0 - box.centre
    n = float(np.linalg.norm(rad))
    rad = rad / n if n > 1e-4 else np.asarray(uh, dtype=np.float64)
    tan = np.array([-rad[1], rad[0]])
    for k in (1, 2):
        for d in (rad, tan, -tan, rad + tan, rad - tan, -rad, -rad + tan, -rad - tan):
            d = d / np.linalg.norm(d)
            out.append(slot0 + d * step * k)
    for off in others:
        out.append(box.centre + np.asarray(ah) * off[0] + np.asarray(uh) * off[1])
    return out
