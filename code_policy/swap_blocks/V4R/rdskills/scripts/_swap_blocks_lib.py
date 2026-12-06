"""Helpers for scripts/swap_blocks.py: exchange two look-alike things through an empty spot, pressing a button after every move.

Everything comes from the head / wrist RGB, the joints, the instruction and the robot model. Nothing here knows where the things
stand, how big they are or how far the button travels: the things are found with SAM 3 and measured with wrist looks, the spots are
circles fitted to the supports' outlines in the head image, the arm for each carry is chosen by the IK (how many radians a
centimetre costs there), and a carry no single arm does comfortably goes through a free spot on the table that both arms reach well.
The parts that other scripts could use are requested from the library (skills/requests/swap_blocks.md: press, free_spot,
transport with a slip check); they live here until they are merged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os

import cv2
import numpy as np
import torch

from .. import calib, grasp as G, objects as O, skills as S
from ..hull import circle_fit
from ..kin import hand_rot
from ..motion import Grip, Hold, JointMove, Line, line_or_move, safe_joint_move

TZ = calib.TABLE_Z
TIP = calib.TIP


def _env(name, default):
    return float(os.environ.get(name, default))


def act_of(ctx, name, default=None):
    """One entry of this carry's correction (ctx.mem['act']: decided once per carry by _swap_blocks_rl, from what the policy has
    measured itself; an entry that is not set leaves that part of the motion as the uncorrected script does it)."""
    v = (ctx.mem.get("act") or {}).get(name)
    return default if v is None else v


# ---------------------------------------------------------------------------------------------------------------- words -> prompts

# common synonyms of the instruction's nouns (language, not the scene)
SYN = {"block": ("cube",), "cube": ("block",), "brick": ("block",), "box": ("block",)}
# General English synonyms only (no words for how this scene's things look); which one works is decided by the SAM 3 scores on the
# image at run time. Held-out s100 head frames: "mat" 0.2-0.3 on the table top itself, "pad" / "placemat" / "trivet" nothing useful,
# "coaster" 0.88-0.91 on all three mats (the button 0.56-0.69 under it, taken out by its own mask); "button" alone 0.26-0.43 (still
# the best), "round button" 0.90; "block" 0.92, "cube" 0.92-0.94 (probe logs tasks_dev/swap_blocks/probe*.log).
FLAT = {"mat": ("mat", "pad", "coaster", "placemat", "trivet"), "pad": ("pad", "mat", "coaster", "placemat"), "coaster": ("coaster", "mat", "pad"),
        "placemat": ("placemat", "mat", "pad", "coaster")}
BUTTONS = {"button": ("button", "push button", "round button")}


def block_prompts(noun):
    n = noun.lower()
    return [n] + [s for s in SYN.get(n, ()) if s != n]


def mat_prompts(word):
    w = word.lower()
    return list(dict.fromkeys(FLAT.get(w, (w, "mat", "pad", "coaster"))))


def button_prompts(word):
    w = word.lower()
    return list(BUTTONS.get(w, (w, "round " + w)))


# ---------------------------------------------------------------------------------------------------------------- the first look

@dataclass
class Spot:
    """A flat support (mat) on the table: a circle in the table plane fitted to its outline in the head image."""

    xy: np.ndarray
    r: float
    score: float
    fit: str  # "circle" | "centroid"
    mask: np.ndarray = None
    info: dict = field(default_factory=dict)


def spot_of(cam, mask, occluders, z):
    """Centre and radius of a flat round thing from its head mask: the outline pixels that do not touch a nearer thing (the block
    standing on it hides part of it) cast onto its plane, a circle fitted to them (two rounds, the second without the points more
    than 4 mm off). Falls back to the centroid of the cast mask."""
    m = mask.astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # the outer outline only (a hole where the block stands is not the rim)
    edge = np.zeros(mask.shape, np.uint8)
    if cs:
        cv2.drawContours(edge, [max(cs, key=cv2.contourArea)], -1, 1, 1)
    edge = edge.astype(bool)
    if occluders is not None and occluders.any():
        edge &= ~cv2.dilate(occluders.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    P_all = cam.mask_points_on_plane(mask, z)[:, :2]
    P_all = P_all[np.isfinite(P_all).all(1)]
    c0 = np.median(P_all, 0) if len(P_all) else np.array([np.nan, np.nan])
    P = cam.mask_points_on_plane(edge, z)[:, :2]
    P = P[np.isfinite(P).all(1)]
    if len(P) >= 25:
        cx, cy, r = circle_fit(P)
        d = np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - r)
        keep = d < 0.004
        if keep.sum() >= 20:
            cx, cy, r = circle_fit(P[keep])
        span = np.ptp(np.arctan2(P[:, 1] - cy, P[:, 0] - cx))  # the outline must go round, not be one short arc
        if 0.015 < r < 0.2 and np.hypot(cx - c0[0], cy - c0[1]) < r and span > 2.5:
            return np.array([cx, cy]), float(r), "circle", int(keep.sum())
    r = math.sqrt(len(P_all) * 1e-6 / math.pi) if len(P_all) else 0.0  # crude, unused for targets
    return c0, float(r), "centroid", int(len(P))


def _iou(a, b):
    return float((a & b).sum()) / max(1, int((a | b).sum()))


def _inside(a, b):
    """Share of mask a's pixels that are in mask b."""
    return float((a & b).sum()) / max(1, int(a.sum()))


@dataclass
class World:
    blocks: list  # [Found] x 2
    button: object  # Found
    spots: list  # [Spot] all mat-like things
    on: list  # for each block, the Spot it stands on (or None)
    empty: Spot
    info: dict = field(default_factory=dict)


def survey(ctx, P, M, B, mat_z=0.0):
    """The first look (head camera, arms in the observation pose): the two blocks, the button, the mats; which mat each block stands
    on and which mat is empty. -> World or None (then ctx.result['fail'] says why)."""
    buttons = yield from S.see(ctx, B, consensus=True, threshold=0.1)
    blocks = yield from S.see(ctx, P, consensus=True, threshold=0.25)
    mats = yield from S.see(ctx, M, threshold=0.35)
    if not buttons:
        ctx.result["fail"] = "no button"
        return None
    # the button: the best "button" thing (button + round button: the button sums ~1.2, a block ~0.5); the blocks: the best "block"
    # things that are not it (block + cube: a block sums ~1.85, the button ~0.7)
    btn = buttons[0]
    blocks = [k for k in blocks if _iou(k.mask, btn.mask) < 0.3 and np.hypot(*(k.xy[:2] - btn.xy[:2])) > 0.03]
    if len(blocks) < 2:
        ctx.result["fail"] = f"blocks seen {len(blocks)}"
        return None
    blocks = blocks[:2]
    occl = blocks[0].mask | blocks[1].mask
    spots = []
    for f in mats:
        if _inside(f.mask, btn.mask) > 0.3 or _iou(f.mask, btn.mask) > 0.3:
            continue
        if any(_inside(f.mask, k.mask) > 0.5 for k in blocks):
            continue
        xy, r, fit, n = spot_of(ctx.head, f.mask, occl, TZ + mat_z)
        if not np.isfinite(xy).all():
            continue
        if np.hypot(*(xy - btn.xy[:2])) < 0.03:
            continue
        sp = Spot(xy, r, f.score, fit, f.mask, {"prompt": f.prompt, "n_edge": n})
        if any(np.hypot(*(xy - o.xy)) < 0.02 for o in spots):
            continue
        spots.append(sp)
    on = []
    for k in blocks:
        cands = [s for s in spots if np.hypot(*(k.xy[:2] - s.xy)) < max(s.r, 0.03)]
        on.append(min(cands, key=lambda s: np.hypot(*(k.xy[:2] - s.xy))) if cands else None)
    free = [s for s in spots if all(s is not o for o in on) and all(np.hypot(*(s.xy - k.xy[:2])) > max(s.r, 0.03) for k in blocks)]
    # the empty one looks like the ones the blocks stand on: colour (median Lab of the mask in the head image) and size
    rgb = ctx.rgb("cam_head")
    labs = {id(s): S.lab_of(rgb, s.mask) for s in spots}
    ref_lab = [labs[id(s)] for s in on if s is not None and labs[id(s)] is not None]
    if ref_lab:
        ref = np.median(np.array(ref_lab), 0)
        for s in spots:
            L = labs[id(s)]
            s.info["dlab"] = None if L is None else round(float(np.sqrt(((L[0] - ref[0]) / 3.0) ** 2 + (L[1] - ref[1]) ** 2 + (L[2] - ref[2]) ** 2)), 1)
        free = [s for s in free if s.info.get("dlab") is not None and s.info["dlab"] < 20.0] or free
    ref_r = [s.r for s in on if s is not None and s.fit == "circle"]
    # the empty one is round like the ones the blocks stand on (a loose mask somewhere else is not a mat)
    round_ = [s for s in free if s.fit == "circle" and (not ref_r or 0.6 * np.median(ref_r) < s.r < 1.6 * np.median(ref_r))]
    free = round_ or free
    ctx.note("survey", {"blocks": [(round(k.score, 2), np.round(k.xy[:2], 3).tolist()) for k in blocks],
                        "button": (round(btn.score, 2), np.round(btn.xy[:2], 3).tolist()),
                        "spots": [(round(s.score, 2), np.round(s.xy, 3).tolist(), round(s.r, 3), s.fit, s.info["prompt"], s.info.get("dlab")) for s in spots],
                        "on": [None if s is None else np.round(s.xy, 3).tolist() for s in on], "free": [np.round(s.xy, 3).tolist() for s in free]})
    if not free:
        ctx.result["fail"] = "no empty mat"
        return None
    empty = max(free, key=lambda s: s.score + (0.2 if s.fit == "circle" else 0.0))
    return World(blocks, btn, spots, on, empty)


def refit(cam, world, z):
    """The mats' circles fitted again on the plane z (their measured top) instead of the table plane the first look used. -> info."""
    occl = world.blocks[0].mask | world.blocks[1].mask
    moved = []
    for s in world.spots:
        xy, r, fit, n = spot_of(cam, s.mask, occl, z)
        if not np.isfinite(xy).all():
            continue
        moved.append(round(1000 * float(np.hypot(*(xy - s.xy))), 1))
        s.xy, s.r, s.fit = xy, r, fit
        s.info["n_edge"] = n
    return {"z": round(z - TZ, 4), "moved_mm": moved}


# ---------------------------------------------------------------------------------------------------------------- reach and the plan

def heading(R):
    """Heading of the hand's closing axis (rotation column 1) in the table plane."""
    R = R.numpy() if hasattr(R, "numpy") else np.asarray(R)
    return math.atan2(float(R[1, 1]), float(R[0, 1]))


YAWS = (0.0, math.pi / 4, math.pi / 2, -math.pi / 4)
OFFS = np.array([[0.01, 0.0, 0.0], [-0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, -0.01, 0.0]])


def comfort_many(arms, arm, pts, z, yaws=YAWS):
    """How well `arm` works at each table point (x, y) with the hand straight down at TCP height z: the largest joint change (rad) for a
    1 cm move in x or y (small = well conditioned; at the edge of the reach it is 0.1-0.3), best over a few hand headings; inf where
    there is no IK. Two batched IK calls for all points. -> np.array (len(pts),)"""
    pts = [np.asarray(p, dtype=np.float64)[:2] for p in pts]
    if not pts:
        return np.zeros(0)
    poses = [(np.array([p[0], p[1], z]), hand_rot(a)) for p in pts for a in yaws]
    sol = arms.solve_many(arm, poses, torch.zeros(6), seeds=10, iters=40)
    Q0, PB, RB = [], [], []
    for (p, R), (q, ok) in zip(poses, sol):
        for d in OFFS:
            pb, rb = arms._targets(arm, p + d, R)
            Q0.append(q)
            PB.append(pb)
            RB.append(rb)
    Q0 = torch.stack(Q0)
    q, pe, re = arms.kin.ik(Q0, torch.stack(PB), torch.stack(RB), arms.q_lo, arms.q_hi, iters=30)
    dq = (q - Q0).abs().amax(-1).view(len(poses), len(OFFS))
    good = ((pe < 0.003) & (re < 0.03)).view(len(poses), len(OFFS)).all(-1)
    out = np.full(len(poses), np.inf)
    for i, (_, ok) in enumerate(sol):
        if ok and bool(good[i]):
            out[i] = float(dq[i].max())
    return out.reshape(len(pts), len(yaws)).min(1)


RELAY = bool(int(_env("SWAP_RELAY", 0)))  # 1: moves no arm does comfortably go through a table spot (V1R); 0: one arm, like the demos
COMFORT = _env("SWAP_COMFORT", 0.09)  # rad per cm: above this an arm carrying a block risks whipping it out (old expert: 0.1-0.3 at the far side)


def _seg_dist(p, a, b):
    a, b, p = np.asarray(a, float), np.asarray(b, float), np.asarray(p, float)
    d = b - a
    t = 0.0 if float(d @ d) < 1e-12 else float(np.clip((p - a) @ d / (d @ d), 0.0, 1.0))
    return float(np.hypot(*(p - (a + t * d))))


def free_spot(arms, avoid, near_xy, z, clear=0.065, step=0.015, x_span=0.22, y_span=(-0.42, -0.02), static_margin=0.06, n_ik=24, ends=None,
              keep_off=(), off_dist=0.06):
    """A free table spot both arms reach comfortably (for putting a thing down and taking it with the other hand): a grid over the
    table in front of the robot, keeping `clear` + each obstacle's radius from everything seen (avoid: [(xy, r)]) and away from the rig's
    fixed structure; the best for the worse arm, then the nearest to near_xy. ends=(src, dst) with keep_off=[xy]: points the carries
    src -> spot -> dst should not pass over (a thing that falls out of the hand there does harm, e.g. onto a button).
    -> (xy, info) or (None, info)."""
    xs = np.arange(-x_span, x_span + 1e-9, step)
    ys = np.arange(y_span[0], y_span[1] + 1e-9, step)
    cands = []
    for x in xs:
        for y in ys:
            p = np.array([x, y])
            if any(np.hypot(*(p - np.asarray(c))) < r + clear for c, r in avoid):
                continue
            if any(lo[0] - static_margin < x < hi[0] + static_margin and lo[1] - static_margin < y < hi[1] + static_margin for lo, hi in calib.STAND_BOXES):
                continue
            cands.append(p)
    info = {"n_free": len(cands)}
    if not cands:
        return None, info
    # cheap first cut: distance from both bases (robot model), then the IK test on the best few
    bases = [np.asarray(b[:2]) for b in calib.ARM_BASE_POS]
    def pre(p):
        k = max(np.hypot(*(p - b)) for b in bases) + 0.3 * np.hypot(*(p - near_xy))
        if ends is not None and keep_off:
            k += 3.0 * max(0.0, off_dist - min(min(_seg_dist(q, ends[0], p), _seg_dist(q, p, ends[1])) for q in keep_off))
        return k

    cands.sort(key=pre)
    cands = cands[:n_ik]
    c = np.maximum(comfort_many(arms, 0, cands, z), comfort_many(arms, 1, cands, z))
    cost = c + 0.5 * np.array([np.hypot(*(p - near_xy)) for p in cands])
    if ends is not None and keep_off:
        for i, p in enumerate(cands):
            dmin = min(min(_seg_dist(k, ends[0], p), _seg_dist(k, p, ends[1])) for k in keep_off)
            cost[i] += 3.0 * max(0.0, off_dist - dmin)
    cost[c >= COMFORT] = np.inf
    k = int(np.argmin(cost))
    if not np.isfinite(cost[k]):
        return None, info
    info.update(comfort=round(float(c[k]), 3))
    return cands[k], info


@dataclass
class Leg:
    arm: int
    to: str  # "spot" (a mat) | "relay"
    xy: np.ndarray


@dataclass
class Move:
    block: int
    dst_xy: np.ndarray
    legs: list
    name: str


def legs_for(arms, src, dst, z, relay_fn, comf=None):
    """One arm if one arm works comfortably at both ends (the better of the two), else via a relay spot: the arm comfortable at the
    source puts it down there, the other takes it on. comf: {arm: (at src, at dst)} if already known. -> ([Leg], info)."""
    if comf is None:
        comf = {a: tuple(comfort_many(arms, a, [src, dst], z)) for a in (0, 1)}
    c = comf
    good = [a for a in (0, 1) if max(c[a]) < COMFORT]
    info = {"comfort": {a: [round(float(v), 3) for v in c[a]] for a in c}}
    if not RELAY:
        # one arm for every move, as RoboDojo's demos do (an arm reaches the far mat with the hand straight down): the arm that works
        # better at the pick end (a precise grasp matters more than a precise release); no table relay next to the button
        a = min((0, 1), key=lambda a: (not np.isfinite(max(c[a])), round(float(c[a][0]), 2), float(max(c[a]))))
        if np.isfinite(max(c[a])):
            return [Leg(a, "spot", np.asarray(dst))], info
    if good:
        a = min(good, key=lambda a: max(c[a]))
        return [Leg(a, "spot", np.asarray(dst))], info
    a0 = min((0, 1), key=lambda a: c[a][0])
    a1 = min((0, 1), key=lambda a: c[a][1])
    if a0 == a1:  # no arm good at both ends, but the same arm is the better one at both: still one arm (slow)
        return [Leg(a0, "spot", np.asarray(dst))], info
    r = relay_fn(src, dst)
    if r is None:
        return [Leg(a0, "spot", np.asarray(dst))], info
    info["relay"] = np.round(r, 3).tolist()
    return [Leg(a0, "relay", np.asarray(r)), Leg(a1, "spot", np.asarray(dst))], info


def plan_swap(arms, starts, targets, empty_xy, avoid, z, keep_off=()):
    """starts: the blocks' xy; targets: for each block the xy of the mat it stands on (where the other block must go); empty_xy.
    Plans 'A to the empty mat, B to A's mat, A to B's mat' for A = either block, legs per move, and keeps the one with fewer legs,
    then the one whose first move is one leg, then the more comfortable one. -> (moves, info)."""
    pts = [np.asarray(p) for p in (starts[0], starts[1], targets[0], targets[1], empty_xy)]
    cm = {a: comfort_many(arms, a, pts, z) for a in (0, 1)}
    idx = lambda p: min(range(len(pts)), key=lambda i: np.hypot(*(pts[i] - np.asarray(p))))  # noqa: E731
    relay_cache = {}

    def relay(src, dst):
        key = (round(src[0], 2), round(src[1], 2), round(dst[0], 2), round(dst[1], 2))
        if key not in relay_cache:
            relay_cache[key] = free_spot(arms, avoid, 0.5 * (np.asarray(src) + np.asarray(dst)), z, ends=(src, dst), keep_off=keep_off)[0]
        return relay_cache[key]

    best = None
    for a in (0, 1):
        b = 1 - a
        spec = [(a, starts[a], empty_xy, "A->empty"), (b, starts[b], targets[a], "B->A's"), (a, empty_xy, targets[b], "A->B's")]
        moves, infos = [], []
        for blk, src, dst, name in spec:
            comf = {r: (cm[r][idx(src)], cm[r][idx(dst)]) for r in (0, 1)}
            legs, inf = legs_for(arms, np.asarray(src), np.asarray(dst), z, relay, comf)
            moves.append(Move(blk, np.asarray(dst), legs, name))
            infos.append(inf)
        n = sum(len(m.legs) for m in moves)
        key = (n, len(moves[0].legs), sum(max(max(v) for v in inf["comfort"].values()) for inf in infos))
        if best is None or key < best[0]:
            best = (key, moves, infos, a)
    return best[1], {"first": best[3], "legs": [[(l.arm, l.to, np.round(l.xy, 3).tolist()) for l in m.legs] for m in best[1]], "why": best[2]}


def group_look_plan(rig, arm, target, q_near, d, obstacles=None):
    """A low oblique wrist view of a whole group of things from `arm`'s own outer side (so that both arms can look at once)."""
    return rig.plan_look(arm, target, q_near, dists=(d, d + 0.05, d - 0.03), elevs_deg=(35.0, 45.0, 28.0), azims_deg=(35.0, 20.0, 50.0, 0.0), obstacles=obstacles)


# ---------------------------------------------------------------------------------------------------------------- motions

def tcp(ctx, arm):
    p, R = ctx.arms.fk(arm, ctx.q[arm])
    return p.numpy().astype(np.float64), R


def rise_to(ctx, arm, z, grip=None, v=0.012):
    """Straight up to TCP height z (nothing below the hand is touched on the way; a joint-space move from low beside the button can press it)."""
    p, R = tcp(ctx, arm)
    if p[2] >= z - 0.003:
        return
    g = float(ctx.tg[arm]) if grip is None else grip
    m = Line(ctx.arms, arm, ctx.q[arm], p, np.array([p[0], p[1], z]), R, g, v=v, lim=0.08, cap=30, what="rise")
    yield from ctx.run({arm: m}, "rise")


def box_estimate(cx, cy, yaw, long, short, height, res=0.0025, source="top"):
    """An Estimate for an upright box seen from above: footprint rectangle (centre, sides, yaw) x height (above the table)."""
    a = np.arange(-long / 2 + res / 2, long / 2, res)
    b = np.arange(-short / 2 + res / 2, short / 2, res)
    z = np.arange(TZ + res / 2, TZ + height, res)
    A, Bv, Z = np.meshgrid(a, b, z, indexing="ij")
    c, s = math.cos(yaw), math.sin(yaw)
    P = np.stack((cx + c * A.ravel() - s * Bv.ravel(), cy + s * A.ravel() + c * Bv.ravel(), Z.ravel()), 1)
    return O.summarise(P, res, source=source, seen=1.0, mode="prism")


def top_measure(ctx, arm, est, prompts, look_height=0.15, max_shift=0.04):
    """Look at a thing from straight above with `arm`'s wrist camera on the way to grasping it (skills.plane_look: the footprint of an
    upright body of the measured height) and fit a rectangle to the footprint: centre to ~1 mm and the heading of its sides, which a
    hull from oblique views does not give for a small box (its hull comes out 5-2 cm too wide and the grasp lands on the corners).
    -> (box Estimate or None, info with the rectangle)."""
    _, R = tcp(ctx, arm)
    r, info = yield from S.plane_look(ctx, arm, np.array(est.centre), heading(R), prompts, float(est.height), look_height=look_height)
    if r is None or r.img.sum() < 50:
        return None, info
    P = r.points().astype(np.float32)
    (cx, cy), (w1, w2), ang = cv2.minAreaRect(P)
    long, short = max(w1, w2), min(w1, w2)
    yaw = math.radians(ang) if w1 >= w2 else math.radians(ang) + math.pi / 2
    info.update(rect=[round(float(cx), 4), round(float(cy), 4), round(float(long), 4), round(float(short), 4), round(math.degrees(yaw), 1)],
                shift_mm=round(1000 * math.hypot(cx - est.centre[0], cy - est.centre[1]), 1))
    if math.hypot(cx - est.centre[0], cy - est.centre[1]) > max_shift or long > 0.15 or short < 0.005:
        ctx.note("top look rejected", {k: v for k, v in info.items() if k != "mask"})
        return None, info
    box = box_estimate(float(cx), float(cy), yaw, float(long), float(short), float(est.height))
    box.info.update(top=info["rect"])
    ctx.note("top look", {k: v for k, v in info.items() if k != "mask"})
    if ctx.shell.hook:  # development records only (truth beside the estimate); never changes behaviour
        ctx.shell.hook("estimate", ctx, {"est": box, "found": None})
        ctx.shell.hook("pose", ctx, {"c": [float(cx), float(cy)], "yaw": yaw})
    return box, info


SLIP = 0.03  # gripper reading below this after closing on a block = nothing in the hand
EDGE = _env("SWAP_EDGE", 0.007)  # fingers stopped this much wider than the block's measured width: it is held on its edges


def grab(ctx, arm, est, cands, lift=0.02, reach=None, other_mask=None, width=None, regrips=2, pre_d=0.05, v_down=0.012, v_end=0.005):
    """skills.pick for a block that was just looked at from above: straight from the look pose to the pre-grasp, down, close; if the
    fingers stopped clearly wider than the block's measured width it is held across its edges (it turns out of such a hold when
    carried: every block lost in transit on held-out s101 had a reading of ~0.39 = 45 mm on a 35 mm block): let off and squeeze again
    (it squares up between the fingers; held-out s101: about 6 of 10 such holds became flat ones within two tries), then lift a
    little, watching for a slip. -> (skills.Held or None, why)."""
    arms = ctx.arms
    plan = yield from ctx.call(G.plan_pick, arms, cands, ctx.q.clone(), (arm,), (), pre_d=pre_d, lift=lift, cam=ctx.head, other_mask=other_mask,
                               reach=reach, pool="cpu")
    if plan is None:
        ctx.note("grab: no reachable grasp", len(cands))
        return None, "noplan"
    ctx.note("grab plan", plan.info)
    oc = G.open_cmd(plan.g.half)
    p0, R0 = tcp(ctx, arm)
    m = None
    if p0[2] > plan.pre[2] - 0.005 and float(np.hypot(*(p0[:2] - plan.pre[:2]))) < 0.12:
        m = Line(arms, arm, ctx.q[arm], p0, plan.pre, R0, oc, v=0.015, R1=plan.R, lim=0.08, cap=40, what="to_pre")
        if not m.ok:
            m = None
    if m is None:
        m = safe_joint_move(arms, arm, ctx.q[arm], plan.q_pre, oc, via=ctx.shell.q_wide[arm], v=0.13, tol=0.02, cap=70, what="to_pre")
    yield from ctx.run({arm: m}, "to_pre")
    yield from ctx.run({arm: line_or_move(arms, arm, ctx.q[arm], plan.pre, plan.pos, plan.R, oc, plan.q, v=v_down, lim=0.08, v_end=v_end, end_len=0.02,
                                          settle_tol=0.01, cap=40, what="down")}, "down")
    r = 0.0
    for k in range(regrips + 1):
        yield from ctx.run({arm: Grip(None, 0.0, min_t=3, cap=14, ramp=0.2, what="close")}, "close")
        yield from ctx.run({arm: Hold(None, 0.0, n=3, what="squeeze")}, "squeeze")
        r = float(ctx.grip[arm])
        gap = calib.gap_of_reading(r)
        if r < SLIP or width is None or gap < width + EDGE or k == regrips:
            break
        ctx.note("regrip", round(r, 3), "gap", round(gap, 4), "width", round(width, 4))
        yield from ctx.run({arm: Grip(None, calib.open_cmd(0.5 * (width + 0.008)), min_t=3, cap=10, ramp=0.15, what="ungrip")}, "ungrip")
    if r < SLIP:
        ctx.note("grab: missed", round(r, 3))
        yield from ctx.run({arm: Grip(None, 1.0, min_t=2, cap=8, ramp=0.25, what="open")}, "open")
        yield from rise_to(ctx, arm, float(plan.pre[2]) + 0.03, grip=1.0)
        return None, "missed"

    def slipped():
        return "slipped" if float(ctx.grip[arm]) < SLIP else None

    why = yield from ctx.run({arm: line_or_move(arms, arm, ctx.q[arm], plan.pos, plan.lift, plan.R, 0.0, plan.q_lift, v=0.010, lim=0.05, cap=30, what="lift")},
                             "lift", until=slipped)
    if why:
        ctx.note("grab: slipped", round(float(ctx.grip[arm]), 3))
        yield from ctx.run({arm: Grip(None, 1.0, min_t=2, cap=8, ramp=0.25, what="open")}, "open")
        yield from rise_to(ctx, arm, float(plan.pre[2]) + 0.03, grip=1.0)
        return None, "slipped"
    ctx.note("grab: holding", round(float(ctx.grip[arm]), 3), "gap", round(calib.gap_of_reading(float(ctx.grip[arm])), 4), "width", None if width is None else round(width, 4))
    return S.Held(arm, plan, est, float(ctx.grip[arm]), 1), "held"


FLAT_TIP = _env("SWAP_FLAT_TIP", 0.004)  # fingertips this far above what the block stands on (RoboDojo's own demos: 3 mm)
SMOOTH_CLOSE = bool(int(_env("SWAP_SMOOTH_CLOSE", 0)))
CLOSE_TO = _env("SWAP_CLOSE_TO", 0.0)  # gripper command the fingers are closed to and kept at while carrying
FLAT_RAMP = _env("SWAP_FLAT_RAMP", 0.11)  # gripper command change per step when closing (the demos close at ~0.11; 0.2 gave edge holds)


class _Grasped:
    """The parts of a grasp plan that skills.tcp_for and place() use (hand rotation, TCP at the grasp)."""

    def __init__(self, R, pos):
        self.R, self.pos = R, pos


TURNS = tuple(math.radians(v) for v in (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180))


def plan_flat_grasp(arms, arm, q_now, centre, face_yaw, z_grasp, z_carry, z_rel, target_xy, pre=0.05, lead=0.0, perp=0.0):
    """A grasp the way RoboDojo's demos take a block: hand straight down over its centre, closing axis along one of its face normals
    (headings face_yaw + k*90 deg), fingertips just above what it stands on. The hand stays vertical on the whole move but may turn
    about the vertical on the way (the demos turn it 30 deg on a side-to-side carry: at the far mat only some wrist headings are
    reachable); the block turns with it, which does not matter. Every pose - pre-grasp, grasp, carry height above it, carry height over
    the target, release - is solved, and the cheapest combination is kept (least joint motion, then least turn).
    lead (m): the hand stands this far off the block's centre against its own closing axis, so that the block is on the side of the
    finger whose joint the gripper reads (that finger then meets it first); the same offset is kept over the target. perp: cost per
    |cos| of the angle between the closing axis and the carry direction. Both 0: the plain demo-style grasp.
    -> dict(yaw, dyaw, R, q_pre, q_grasp, poses) or None."""
    c = np.asarray(centre, dtype=np.float64)[:2]
    t = np.asarray(target_xy, dtype=np.float64)[:2]
    q0 = torch.as_tensor(q_now, dtype=torch.float32)
    # a vertical hand reaches the far mat only up to a TCP height of ~0.84 m: carry as high as wanted, else as high as reachable
    # (never lower than 3 cm above the release: the block must clear what stands on the way)
    for zc in [z_carry - 0.01 * i for i in range(6) if z_carry - 0.01 * i >= z_rel + 0.03]:
        got = _flat_at(arms, arm, q0, c, t, face_yaw, z_grasp, zc, z_rel, pre, lead, perp)
        if got is not None:
            got["z_carry"] = zc
            return got
    return None


def _flat_at(arms, arm, q0, c, t, face_yaw, z_grasp, z_carry, z_rel, pre, lead=0.0, perp=0.0):
    q_now = q0
    best = None
    heading_carry = math.atan2(float(t[1] - c[1]), float(t[0] - c[0]))
    for k in range(4):
        yaw = face_yaw + k * math.pi / 2
        R = hand_rot(yaw)
        ck = c - lead * np.array([math.cos(yaw), math.sin(yaw)])  # hand_rot's closing axis is at heading yaw
        src = [np.r_[ck, z_grasp + pre], np.r_[ck, z_grasp], np.r_[ck, z_carry]]
        sol = arms.solve_many(arm, [(p, R) for p in src], q_now)
        if not all(ok for _, ok in sol):
            continue
        qs = [q for q, _ in sol]
        if float((qs[1] - qs[0]).abs().max()) > 1.0 or float((qs[2] - qs[1]).abs().max()) > 1.0:  # one branch: straight lines
            continue
        poses, dsts = [], []
        for d in TURNS:
            td = t - lead * np.array([math.cos(yaw + d), math.sin(yaw + d)])
            dst = [np.r_[td, z_carry], np.r_[td, z_rel]]
            dsts.append(dst)
            poses += [(p, hand_rot(yaw + d)) for p in dst]
        sd = arms.solve_many(arm, poses, qs[2])
        for j, d in enumerate(TURNS):
            (qa, oka), (qb, okb) = sd[2 * j], sd[2 * j + 1]
            if not (oka and okb) or float((qb - qa).abs().max()) > 1.0:
                continue
            cost = float((qs[0] - q0).abs().max()) + 0.3 * float((qa - qs[2]).abs().max()) + 0.05 * abs(d)
            if perp:
                cost += perp * abs(math.cos(yaw - heading_carry))
            if best is None or cost < best["cost"]:
                best = {"cost": cost, "yaw": yaw, "dyaw": d, "R": R, "q_pre": qs[0], "q_grasp": qs[1], "poses": src + dsts[j]}
    return best


REGRASPS = int(_env("SWAP_REGRASPS", 0))  # fresh re-grasps on an edge hold (held-out: the re-grasped holds dropped 25% vs 5%: off)


def approach_flat(ctx, arm, plan, v_down=0.012, v_end=0.005):
    """The hand to the planned flat grasp, fingers fully open: to the pre-grasp (a straight line when the hand is already above,
    after the top look), then straight down."""
    arms = ctx.arms
    R = plan["R"]
    pre, at = plan["poses"][0], plan["poses"][1]
    p0, R0 = tcp(ctx, arm)
    m = None
    if p0[2] > pre[2] - 0.005 and float(np.hypot(*(p0[:2] - pre[:2]))) < 0.15:
        m = Line(arms, arm, ctx.q[arm], p0, pre, R0, 1.0, v=0.015, R1=R, lim=0.12, cap=40, what="to_pre")
        if not m.ok:
            m = None
    if m is None:
        m = safe_joint_move(arms, arm, ctx.q[arm], plan["q_pre"], 1.0, via=ctx.shell.q_wide[arm], v=0.13, tol=0.02, cap=70, what="to_pre")
    yield from ctx.run({arm: m}, "to_pre")
    yield from ctx.run({arm: line_or_move(arms, arm, ctx.q[arm], pre, at, R, 1.0, plan["q_grasp"], v=v_down, lim=0.08, v_end=v_end, end_len=0.02,
                                          settle_tol=0.01, cap=40, what="down")}, "down")


def grab_flat(ctx, arm, est, plan, v_down=0.012, v_end=0.005, width=None, regrasps=None):
    """Take the block with the planned flat grasp: fingers fully open, to the pre-grasp (a straight line when the hand is already above,
    after the top look), straight down, close slowly (the block squares up between the pads instead of being caught on its edges).
    The lift is the carry's first leg. -> (skills.Held or None, why)."""
    arms = ctx.arms
    R = plan["R"]
    pre, at = plan["poses"][0], plan["poses"][1]
    yield from approach_flat(ctx, arm, plan, v_down, v_end)
    regrasps = REGRASPS if regrasps is None else regrasps
    for k in range(regrasps + 1):
        r = yield from _close_flat(ctx, arm, width)
        gap = calib.gap_of_reading(r)
        # a correction for a hold that came out one-sided (the read finger stopped clearly wider than half the block: the other
        # finger has shoved the block over and hardly presses): let off a little and close again, slowly, up to `fix` times
        for n_fix in range(int(act_of(ctx, "fix", 0))):
            if r < SLIP + CLOSE_TO or width is None or gap < width + EDGE:
                break
            ctx.note("reclose", round(r, 3), "gap", round(gap, 4), "width", round(width, 4), n_fix)
            r = yield from _reclose(ctx, arm, width)
            gap = calib.gap_of_reading(r)
        if r < SLIP + CLOSE_TO or width is None or gap < width + EDGE or k == regrasps:
            break
        # held across its edges (the fingers stopped ~1 cm wider than the block: such holds drop out in transit 6 times as often as
        # flat ones): let go completely, up 3 cm, straight down again and close afresh
        ctx.note("regrasp", round(r, 3), "gap", round(gap, 4), "width", round(width, 4))
        yield from ctx.run({arm: Grip(None, 1.0, min_t=2, cap=8, ramp=0.3, what="open")}, "open")
        up = np.asarray(at, dtype=np.float64) + np.array([0.0, 0.0, 0.03])
        yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], at, up, R, 1.0, v=0.012, lim=0.08, cap=12, what="up")}, "up")
        yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], up, at, R, 1.0, v=0.01, v_end=0.005, end_len=0.015, lim=0.08, settle_tol=0.01, cap=14,
                                      what="down")}, "down")
    r = float(ctx.grip[arm])
    if r < SLIP + CLOSE_TO:  # an empty hand stops at the command
        ctx.note("grab_flat: missed", round(r, 3))
        yield from ctx.run({arm: Grip(None, 1.0, min_t=2, cap=8, ramp=0.25, what="open")}, "open")
        yield from rise_to(ctx, arm, float(pre[2]) + 0.03, grip=1.0)
        return None, "missed"
    ctx.note("grab_flat: holding", round(r, 3), "yaw_deg", round(math.degrees(plan["yaw"]), 1))
    return S.Held(arm, _Grasped(R, np.asarray(at, dtype=np.float64)), est, r, 1), "held"


def _close_staged(ctx, arm, width, margin, ramp2, pre):
    """Close on a block of known width in three parts: quickly until the pads are `margin` m off its faces, then the command creeps on
    by `ramp2` per step until it is `pre` m inside the faces (the pads meet the block at a few cm/s instead of ~20 cm/s: whichever
    finger arrives first moves the block gently to the other one, and neither bounces off), then the full squeeze.
    -> the gripper reading."""
    half = 0.5 * width
    c1 = calib.open_cmd(half + margin)
    c2 = max(CLOSE_TO, calib.open_cmd(max(0.0, half - pre)))
    yield from ctx.run({arm: Grip(None, c1, min_t=3, cap=14, ramp=act_of(ctx, "ramp", FLAT_RAMP), what="close_to")}, "close_to")
    c = c1
    while c > c2 + 1e-9:
        c = max(c2, c - ramp2)
        yield from ctx.run({arm: Hold(None, c, n=1, what="close_slow")})
    yield from ctx.run({arm: Hold(None, c2, n=int(act_of(ctx, "touch", 2)), what="touch")}, "touch")
    yield from ctx.run({arm: Grip(None, CLOSE_TO, min_t=3, cap=14, ramp=act_of(ctx, "ramp3", FLAT_RAMP), what="close")}, "close")
    yield from ctx.run({arm: Hold(None, CLOSE_TO, n=int(act_of(ctx, "hold", 2)), what="squeeze")}, "squeeze")
    return float(ctx.grip[arm])


def _reclose(ctx, arm, width):
    """Let a one-sided hold off (the pads `re_open` m off the block's faces, counted from the finger that is read) and close again
    slowly. The block now stands on the read finger's side, so that finger meets it first. -> the gripper reading."""
    r = float(ctx.grip[arm])
    c_open = calib.open_cmd(0.5 * max(calib.gap_of_reading(r), width) + float(act_of(ctx, "re_open", 0.006)))
    yield from ctx.run({arm: Grip(None, c_open, min_t=3, cap=10, ramp=0.08, what="let_off")}, "let_off")
    yield from ctx.run({arm: Hold(None, c_open, n=int(act_of(ctx, "re_wait", 2)), what="let_off_wait")})
    # the command creeps back down from where the fingers are now
    c, c2 = c_open, max(CLOSE_TO, calib.open_cmd(max(0.0, 0.5 * width - float(act_of(ctx, "pre", 0.002)))))
    ramp2 = float(act_of(ctx, "re_ramp", act_of(ctx, "ramp2", 0.02)))
    while c > c2 + 1e-9:
        c = max(c2, c - ramp2)
        yield from ctx.run({arm: Hold(None, c, n=1, what="close_slow")})
    yield from ctx.run({arm: Hold(None, c2, n=int(act_of(ctx, "touch", 2)), what="touch")}, "touch")
    yield from ctx.run({arm: Grip(None, CLOSE_TO, min_t=3, cap=14, ramp=act_of(ctx, "ramp3", FLAT_RAMP), what="close")}, "close")
    yield from ctx.run({arm: Hold(None, CLOSE_TO, n=int(act_of(ctx, "hold", 2)), what="squeeze")}, "squeeze")
    return float(ctx.grip[arm])


def _close_flat(ctx, arm, width=None):
    """Close slowly on the block; -> the gripper reading."""
    slow = act_of(ctx, "slow")
    if slow is not None and width is not None:
        return (yield from _close_staged(ctx, arm, width, float(slow), float(act_of(ctx, "ramp2", 0.02)), float(act_of(ctx, "pre", 0.002))))
    if SMOOTH_CLOSE:
        # the command keeps falling at the same rate after the fingers have met the block (no jump to full squeeze on contact:
        # skills' Grip sets the command straight to its end value once the fingers stop, a jolt that can turn the block)
        c = 1.0
        while c > CLOSE_TO:
            c = max(CLOSE_TO, c - FLAT_RAMP)
            yield from ctx.run({arm: Hold(None, c, n=1, what="close")})
        yield from ctx.run({arm: Hold(None, CLOSE_TO, n=3, what="squeeze")}, "squeeze")
    else:
        yield from ctx.run({arm: Grip(None, CLOSE_TO, min_t=7, cap=18, ramp=act_of(ctx, "ramp", FLAT_RAMP), what="close")}, "close")
        yield from ctx.run({arm: Hold(None, CLOSE_TO, n=int(act_of(ctx, "hold", 2)), what="squeeze")}, "squeeze")
    return float(ctx.grip[arm])


DROP = _env("SWAP_DROP", 0.05)  # gripper reading below this with a block in the hand: it is gone (a 35-40 mm block reads ~0.3)


def place(ctx, held, target_xy, carry_bottom, release_bottom, ref_xy, v=0.012, v_down=0.012, v_end=0.005, lim=0.05, settle=3, rise=0.05, release_half=None,
          eased_up=False, dyaw=0.0, hold_cmd=0.0, v_up=None, eased_carry=True, lim_up=None, dwell=0):
    """skills.transport with a check that the thing is still in the hand on every leg and just before letting go (a press after a
    drop can never be undone). -> ('placed', reading before letting go) or ('dropped', reading)."""
    a, R, arms = held.arm, held.plan.R, ctx.arms
    R1 = None
    if abs(dyaw) > 1e-4:  # the hand turns about the vertical on the carry (the block with it)
        Rn = np.asarray(R.cpu().numpy() if hasattr(R, "cpu") else R, dtype=np.float64)
        c, s_ = math.cos(dyaw), math.sin(dyaw)
        R1 = torch.tensor(np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]]) @ Rn, dtype=torch.float32)
    p0, _ = tcp(ctx, a)
    over = S.tcp_for(held, target_xy, carry_bottom, ref_xy, dyaw)
    up = np.array([p0[0], p0[1], max(p0[2], over[2])])
    over[2] = up[2]
    rel = S.tcp_for(held, target_xy, release_bottom, ref_xy, dyaw)

    def gone():
        return "dropped" if float(ctx.grip[a]) < DROP + hold_cmd else None

    for name, pa, pb, vv in (("carry_up", p0, up, v if v_up is None else v_up), ("carry", up, over, v), ("lower", over, rel, v_down)):
        if np.linalg.norm(pb - pa) < 1e-4 and not (name == "carry" and R1 is not None):
            continue
        if name == "carry" and dwell:
            yield from ctx.run({a: Hold(None, hold_cmd, n=int(dwell), what="dwell")})
        Ra, Rb = (R, R1) if name == "carry" else ((R1 if R1 is not None else R) if name == "lower" else R, None)
        # brisk: the longer a block hangs between the fingers, the more of them slip out (held-out s101, same grasps: carried at
        # 0.012 m / 0.05 rad per step 3 of 38 were lost, at 0.010 / 0.035 with eased starts 69 of 263)
        m = Line(arms, a, ctx.q[a], pa, pb, Ra, hold_cmd, v=vv, lim=lim if (lim_up is None or name != "carry_up") else lim_up, R1=Rb,
                 eased=(name == "carry" and eased_carry) or (name == "carry_up" and eased_up), cap=200, what=name,
                 **({"v_end": v_end, "end_len": 0.02} if name == "lower" else {}))
        if not m.ok:
            qf, okf = arms.solve(a, tuple(pb), Rb if Rb is not None else Ra, ctx.q[a], seeds=24, iters=60)
            m = JointMove(qf, hold_cmd, v=lim, tol=0.02, cap=120, what=name + "_joint")
        why = yield from ctx.run({a: m}, name, until=gone)
        if why:
            return why, float(ctx.grip[a])
    reading = float(ctx.grip[a])
    if reading < DROP + hold_cmd:
        return "dropped", reading
    if release_half is None:  # [src:measured] half the gap between the fingers now (the gripper reading through the robot model: the
        #   block's width) + [src:hand-set] 15.5 mm each side (V3R's fixed 3.3 cm half opening for its 35 mm cubes)
        release_half = 0.5 * float(calib.gap_of_reading(reading)) + 0.0155
    oc = G.open_cmd(release_half)
    yield from ctx.run({a: Grip(None, oc, min_t=2, cap=8, ramp=0.3, what="let_go")}, "let_go")
    yield from ctx.steps(settle)
    p, _ = tcp(ctx, a)
    yield from ctx.run({a: Line(arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, rise]), R1 if R1 is not None else R, oc, 0.012, cap=25, what="rise")}, "rise")
    return "placed", reading


PRESS_DEPTH = _env("SWAP_PRESS_DEPTH", 0.012)  # fingertips this far below the measured top at most (stops earlier when the hand is held up)
PRESS_LAG = _env("SWAP_PRESS_LAG", 0.004)  # the hand this far above where it is sent: it is held up (the button has bottomed out)


def press(ctx, arm, xy, top_z, depth=None, hover=0.045, v=0.016, v_end=0.004, hold=3, up=0.06):
    """Press a button from above with closed fingers: straight up to a safe height, across to above it with the hand turned straight
    down, slowly down until the fingertips are `depth` below its top or the hand is held up (bottomed out), hold, straight up.
    Generic (requested as skills.press). -> info dict."""
    arms = ctx.arms
    depth = PRESS_DEPTH if depth is None else depth
    p0, R0 = tcp(ctx, arm)
    yaw0 = heading(R0)
    z_hover = top_z + TIP + hover
    yield from rise_to(ctx, arm, z_hover, grip=0.0)
    p0, R0 = tcp(ctx, arm)
    near = float(np.hypot(*(p0[:2] - np.asarray(xy[:2])))) < 0.2 and p0[2] < z_hover + 0.08
    above = np.array([xy[0], xy[1], max(p0[2], z_hover) if near else z_hover])
    low = np.array([xy[0], xy[1], top_z + TIP - depth])
    m, R1 = None, None
    # the hand straight down above the button: the present heading first, then turned (a heading the wrist cannot take there made
    # the press impossible: held-out s101 layouts 1 and 3)
    for yaw in (yaw0, yaw0 + math.pi / 2, yaw0 - math.pi / 2, yaw0 + math.pi, yaw0 + math.pi / 4, yaw0 - math.pi / 4):
        Rc = hand_rot(yaw)
        # from close by (just placed a block next to it): a straight line; from afar (the hand up and back): a joint move
        mc = Line(arms, arm, ctx.q[arm], p0, above, R0, 0.0, v=v, R1=Rc, lim=0.08, cap=60, what="to_button") if near else None
        if mc is None or not mc.ok:
            q, ok = arms.solve(arm, tuple(above), Rc, ctx.q[arm], seeds=24, iters=60)
            if not ok:
                continue
            mc = safe_joint_move(arms, arm, ctx.q[arm], q, 0.0, via=ctx.shell.q_wide[arm], v=0.13, tol=0.01, cap=60, what="to_button_joint")
        if not Line(arms, arm, mc.goal_q, above, low, Rc, 0.0, v=v, lim=0.08).ok:
            continue
        m, R1 = mc, Rc
        break
    if m is None:
        ctx.note("press: no pose above the button")
        return {"ok": False}
    yield from ctx.run({arm: m}, "to_button")
    p1, _ = tcp(ctx, arm)
    down = Line(arms, arm, ctx.q[arm], p1, low, R1, 0.0, v=v, v_end=v_end, end_len=0.02 + depth, lim=0.08, settle_tol=0.004, cap=40, what="press")
    # the slow part must start ~2 cm above the top: the lag measured there is the free-motion reference for 'held up' (with only
    # 1.2 cm the hand was still slowing down, 'held up' never fired and every press waited out the motion's cap, ~40 steps)
    if not down.ok:
        ctx.note("press: no straight way down")
        return {"ok": False}
    lag = {"max": 0.0, "free": 0.0}

    def held_up():
        # the measured hand is always a little behind the target it was sent (one step of motion): that lag in the free part of the
        # way down is the reference; PRESS_LAG more than it below the button's top = something holds the hand up (bottomed out)
        pq, _ = arms.fk(arm, ctx.q[arm])
        pt, _ = arms.fk(arm, ctx.tq[arm])
        d = float(pq[2] - pt[2])
        lag["max"] = max(lag["max"], d)
        if float(pt[2]) > top_z + TIP + 0.004:
            lag["free"] = d  # the latest one: the slow last part of the way (the fast part lags more)
            return None
        return "held_up" if d > lag["free"] + PRESS_LAG else None

    why = yield from ctx.run({arm: down}, "press", until=held_up)
    pz = float(tcp(ctx, arm)[0][2]) - TIP
    yield from ctx.steps(hold)
    p2, _ = tcp(ctx, arm)
    yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], p2, np.array([p2[0], p2[1], top_z + TIP + up]), R1, 0.0, v=v, lim=0.08, cap=40, what="unpress")}, "unpress")
    info = {"ok": True, "stopped": why, "tip_below_top_mm": round(1000 * (top_z - pz), 1), "lag_mm": round(1000 * lag["max"], 1), "free_lag_mm": round(1000 * lag["free"], 1)}
    ctx.note("pressed", info)
    return info
