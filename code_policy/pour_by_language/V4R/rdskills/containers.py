"""Open containers on the table (baskets, crates, trays, open boxes) and putting a held thing into one.

A container here is only what the images show: an outline on the table and a rim height. Nothing knows which containers a task has.
Typical use (skills = S):
    res = seg.segmenter().many(head_rgb, nouns + grouping.CONTAINER_WORDS, ...)        # or grouping.look_job for the whole first look
    found = grouping.containers(head_cam, res, nouns, n)                                # the n containers, left to right
    box = containers.box_of(est)                                                        # est: S.estimate_all / S.inspect of one of them
    xy = containers.slot_xy(box, k, n_in_this_box, obj_long, obj_short)                 # where the k-th thing goes inside
    out = yield from containers.put_in(ctx, held, box, xy)                              # held: what S.pick returned

What each piece needs and returns:
  Box                       dataclass: centre (xy), yaw (heading of the long side), long, short (outer sizes), rim (height above the table),
                            est, slots_used; .axes -> (u along the long side, w across), .inside(xy, margin) -> bool
  box_of(est, wall)         needs a visual-hull Estimate of the container (footprint rectangle + height). -> Box (sizes kept sane: at
                            least 8 x 6 cm, rim 2-25 cm; the hull of a hollow box seen from above is its outer shell)
  slot_xy(box, k, n, obj_long, obj_short, wall)
                            needs the Box and the thing's footprint sizes. -> xy of the k-th of n slots: spread along the long side
                            (long things, laid along it, are spread across), every slot the thing's half size + 1 cm from the inner walls
  reach_ok(arm, xy)         robot model only. -> whether `arm` reaches a low grasp at xy (a conservative rule fitted to the reach map)
  place_ok(arm, box)        -> whether `arm` can put things into that container (its centre on the arm's side or in the middle band)
  plan_jobs(objs, groups, boxes, k)
                            needs object positions [xy], their group labels (N,) and k Boxes. -> (map group -> box index,
                            jobs [(object index, box index, arm, relay)]): the one-to-one map with the least work; a thing whose
                            container its near arm cannot fill goes over a relay spot in the middle
  relay_spot(others, half)  needs the other things' centres. -> a free xy in the near middle that both arms reach
  turn_for(held, box, align)
                            -> turn (rad, about the vertical) that lays the held thing's long side along the container's long side
  plan_put(arms, a, R0, p_grasp, P, box, target_xy, turns, q_now, clear, drop, wall, margin, shifts)
                            needs the grasp pose (p_grasp, R0), the thing's hull points P as they were then, the Box and the slot.
                            Tries turn x hand lean (0, -15, -30, -45, 15, -60 deg: a far container is reached with the hand leaning
                            forward) x the slot shifted towards the arm; the thing's outline must lie inside the inner opening and the
                            over / release poses must solve on one IK branch. -> dict(R1, over, rel, turn, lean, shift, fits, overflow) or None
  put_in(ctx, held, box, target_xy, align=True, heavy=False, after_carry=None, ...)
                            the skill (a generator: `yield from`). Carries the thing over the slot with its bottom `clear` above the rim,
                            lowers it until its bottom is `drop` below the rim, lets go, rises. Watches the gripper reading all the way.
                            -> dict(ok: every leg followed its path, slipped: the leg where the thing left the hand or None, at: xy)
See also grouping.py (finding the containers and the things, grouping things by kind), fronts.py (which end of a thing is its front).

Merged 2026-11-11 from acct2-classify_objects's `_classify_objects_place.py`, unchanged (only this header and the import depth differ), after its held-out
validation in simulation: frozen V1R, in-process held-out s100 layouts 0-19: 19/20;
with the baskets moved (s120 10-19): 8/10. First of the 'put it in a container' implementations to be validated: the base for this skill.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math

import numpy as np
import torch

from . import calib, skills as S
from .motion import Grip, JointMove, Line

TZ = calib.TABLE_Z


@dataclass
class Box:
    """An open container seen on the table: footprint centre, long-side heading, outer long/short size, rim height above the table."""

    centre: np.ndarray
    yaw: float
    long: float
    short: float
    rim: float
    est: object = None
    slots_used: int = 0
    info: dict = field(default_factory=dict)

    @property
    def axes(self):
        u = np.array([math.cos(self.yaw), math.sin(self.yaw)])
        return u, np.array([-u[1], u[0]])

    def inside(self, xy, margin=0.0):
        u, w = self.axes
        d = np.asarray(xy[:2], dtype=np.float64) - self.centre
        return abs(d @ u) <= 0.5 * self.long - margin and abs(d @ w) <= 0.5 * self.short - margin


def box_of(est, wall=0.015):
    """A container from its estimate (visual hull): the outline rectangle and the top as the rim. Sizes are kept sane (a container a
    hand can put things into): the hull of a hollow box seen from above is its outer shell."""
    long, short = float(est.size[0]), float(est.size[1])
    return Box(np.array(est.centre, dtype=np.float64), float(est.yaw), max(long, 0.08), max(short, 0.06), float(np.clip(est.height, 0.02, 0.25)), est,
               info={"wall": wall, "source": est.source, "views": est.info.get("n_views")})


def slot_xy(box: Box, k, n, obj_long, obj_short, wall=0.02):
    """Where the k-th of n objects of a container goes: spread along the long side; long objects (laid along the long side) are spread
    across it instead. Every slot keeps the object's half size + 1 cm from the inner walls."""
    u, w = box.axes
    in_long, in_short = box.long - 2 * wall, box.short - 2 * wall
    lying_long = obj_long > 0.45 * in_long
    if lying_long:
        room = max(0.0, in_short - obj_short - 0.02)
        step = min(0.045, room / max(n - 1, 1))
        t = (k - 0.5 * (n - 1)) * step
        return box.centre + w * t
    room = max(0.0, in_long - obj_long - 0.02)
    step = min(0.08, room / max(n - 1, 1))
    s = (k - 0.5 * (n - 1)) * step
    return box.centre + u * s


# ---------------------------------------------------------------------- arms and reach (robot model: computed offline from the URDF IK)


def reach_ok(arm, xy):
    """Whether `arm` reaches a grasp low over the table point xy with several hand headings and leans (a conservative rule fitted to the
    reach map of the robot model: each arm reaches across the middle by 5 cm at y = -0.10 to 20 cm at y = -0.40, up to y = 0)."""
    x, y = float(xy[0]), float(xy[1])
    across = x if arm == 0 else -x  # how far past the middle, towards the other arm's side
    if y > 0.02 or y < -0.42:
        return False
    return across <= min(0.20, 0.05 + 0.5 * max(0.0, -0.10 - y))


def place_ok(arm, box: Box):
    """Whether `arm` can put things into the container (its centre within the arm's side or the middle band)."""
    x = float(box.centre[0])
    return (x <= 0.08) if arm == 0 else (x >= -0.08)


def plan_jobs(objs, groups, boxes, k):
    """Category -> container map with the least work (any one-to-one map scores): every object is picked by the arm that can put it
    into its container if that arm reaches it, else it goes over a relay spot (picked by the arm on its side, set down in the middle,
    picked up again). Cost: relays (1 each) + the busier arm's job count x 0.3 + carry distance.
    objs: [xy]; groups: (N,) labels 0..k-1; boxes: [Box] (k). -> (map group -> box index, jobs [(obj index, box index, arm, relay)])."""
    best = None
    for perm in itertools.permutations(range(len(boxes)), k):
        jobs, cost, load = [], 0.0, [0, 0]
        for i, xy in enumerate(objs):
            b = perm[int(groups[i])]
            box = boxes[b]
            arms = [a for a in (0, 1) if place_ok(a, box)]
            direct = [a for a in arms if reach_ok(a, xy)]
            if direct:
                a = min(direct, key=lambda a: abs(xy[0] - (-0.3 if a == 0 else 0.3)))
                jobs.append((i, b, a, False))
                load[a] += 1
                cost += 0.5 * float(np.linalg.norm(np.asarray(xy[:2]) - box.centre))
            else:
                a = arms[0] if arms else (0 if box.centre[0] < 0 else 1)
                jobs.append((i, b, a, True))
                load[a] += 1
                load[1 - a] += 1
                cost += 1.0
        cost += 0.3 * max(load)
        if best is None or cost < best[0]:
            best = (cost, perm, jobs)
    return {g: best[1][g] for g in range(k)}, best[2]


def relay_spot(others, half, cands=((0.0, -0.24), (0.0, -0.31), (-0.05, -0.27), (0.05, -0.27), (0.0, -0.17))):
    """A free spot both arms reach well (the middle of the near table): the candidate farthest from every other object's centre."""
    best = None
    for c in cands:
        c = np.array(c)
        d = min([float(np.linalg.norm(c - np.asarray(o[:2]))) for o in others] or [1.0])
        if best is None or d > best[0]:
            best = (d, c)
    return best[1]


# ---------------------------------------------------------------------- putting a held object into a container


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrap_half(a):
    """Angle to (-pi/2, pi/2] (a line has no direction)."""
    return (a + math.pi / 2) % math.pi - math.pi / 2


def turn_for(held, box: Box, align):
    """Turn (rad about vertical) that lays the held object's long side along the container's long side (0 if not `align`)."""
    if not align:
        return 0.0
    return wrap_half(box.yaw - float(held.est.yaw))


def _rot_axis(axis, ang):
    k = np.asarray(axis, dtype=np.float64)
    k = k / max(np.linalg.norm(k), 1e-9)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


LEANS = tuple(math.radians(v) for v in (0, -15, -30, -45, 15, -60))  # negative: the approach tips forward, away from the arm's base


def plan_put(arms, a, R0, p_grasp, P, box: Box, target_xy, turns, q_now, clear=0.045, drop=0.025, wall=0.012, margin=0.008,
             shifts=((0.0, 0.0), (0.0, 0.025), (0.0, 0.05), (0.04, 0.025), (0.06, 0.05))):
    """Where the hand goes to put the held object into the container. The object (hull points P, as they were when grasped with the hand
    at p_grasp, R0) moves rigidly with the hand. Tried in order: each turn about the vertical (`turns`), each extra lean of the hand
    about the horizontal axis across the arm's reach direction (a far container is reached with the hand leaning forward; the object
    tilts with it), the slot moved towards the arm by `shifts` (along the container's long side, across it). A pose counts if the object's outline lies inside the container's
    inner opening and the over / release poses have IK solutions on one branch. Release: the object's lowest point `drop` below the rim.
    -> dict(R1, over, rel, turn, lean, shift, fits) or None."""
    P = np.asarray(P, dtype=np.float64)
    if len(P) > 600:
        P = P[np.random.default_rng(0).choice(len(P), 600, replace=False)]
    rel0 = P - np.asarray(p_grasp, dtype=np.float64)
    base = np.asarray(calib.ARM_BASE_POS[a][:2], dtype=np.float64)
    reach_dir = np.asarray(target_xy, dtype=np.float64) - base
    axis = np.array([-reach_dir[1], reach_dir[0], 0.0])  # horizontal, across the reach direction
    u, w = box.axes
    to_arm = base - box.centre
    t_s = w if (w @ to_arm) > 0 else -w  # the container's short axis pointing towards the arm
    t_l = u if (u @ to_arm) > 0 else -u  # its long axis pointing towards the arm's side
    in_l, in_s = 0.5 * box.long - wall - margin, 0.5 * box.short - wall - margin
    cands = []
    for ti, d in enumerate(turns):
        for li, lean in enumerate(LEANS):
            for si, sh in enumerate(shifts):
                R1 = _rot_axis(axis, lean) @ _rz(d) @ R0
                M = R1 @ R0.T
                Q = rel0 @ M.T  # object points relative to the TCP at the new rotation
                c = np.asarray(target_xy, dtype=np.float64) + t_l * sh[0] + t_s * sh[1]
                p_xy = c - 0.5 * (Q[:, :2].min(0) + Q[:, :2].max(0))
                F = Q[:, :2] + p_xy - box.centre
                over_l = max(0.0, float(np.abs(F @ u).max()) - in_l)
                over_s = max(0.0, float(np.abs(F @ w).max()) - in_s)
                fits = over_l < 1e-6 and over_s < 1e-6
                zmin = float(Q[:, 2].min())
                over = np.array([p_xy[0], p_xy[1], TZ + box.rim + clear - zmin])
                rel = np.array([p_xy[0], p_xy[1], TZ + max(box.rim - drop, 0.012) - zmin])
                cands.append(((0 if fits else 1, ti, li, si), R1, over, rel, d, lean, sh, fits, over_l + over_s))
    cands.sort(key=lambda c: c[0])
    for i0 in range(0, len(cands), 12):
        chunk = cands[i0 : i0 + 12]
        sol = arms.solve_many(a, [(c[2], torch.tensor(c[1], dtype=torch.float32)) for c in chunk], q_now, seeds=12, iters=50)
        for c, (q_over, ok) in zip(chunk, sol):
            if not ok:
                continue
            q_rel, ok_rel = arms.solve(a, tuple(c[3]), torch.tensor(c[1], dtype=torch.float32), q_over, seeds=8, iters=50)
            if ok_rel and float((q_rel - q_over).abs().max()) < 1.0:
                return {"R1": c[1], "over": c[2], "rel": c[3], "turn": c[4], "lean": c[5], "shift": c[6], "fits": c[7], "overflow": round(c[8], 4)}
    return None


def put_in(ctx, held, box: Box, target_xy, align=True, v=0.016, v_down=0.012, lim=0.06, clear=0.045, drop=0.025, heavy=False, after_carry=None):
    """Carry the held object over target_xy in the container (its bottom `clear` above the rim, turned so that a long object lies
    along the container), lower it until its bottom is `drop` below the rim (inside the container), let go, rise, open.
    heavy: slower (big things slide in the fingers when the hand speeds up). The gripper reading is watched all the way: if it falls to
    nothing the object has slipped out, the hand opens and rises there. after_carry(): called once the hand is over the container.
    -> dict(ok: every leg followed, slipped: leg name or None, at: xy)."""
    a, R0, arms = held.arm, held.plan.R, ctx.arms
    R0 = np.asarray(R0.cpu().numpy() if hasattr(R0, "cpu") else R0, dtype=np.float64)
    dpsi = turn_for(held, box, align)
    turns = [dpsi, dpsi - math.copysign(math.pi, dpsi), 0.0] if abs(dpsi) > math.radians(8) else [0.0]  # the turn, the same line the other way round, none
    sol = yield from ctx.call(plan_put, arms, a, R0, held.plan.pos, held.est.points, box, target_xy, turns, ctx.q[a].clone(), clear, drop, pool="cpu")
    ok = sol is not None
    if sol is None:  # nothing reachable: over the container with the grasp rotation, let the joint fallbacks do their best
        z_off = held.plan.pos[2] - held.est.table_z
        off = held.plan.pos[:2] - np.asarray(held.est.centre, dtype=np.float64)
        sol = {"R1": R0, "over": np.array([target_xy[0] + off[0], target_xy[1] + off[1], TZ + box.rim + clear + z_off]),
               "rel": np.array([target_xy[0] + off[0], target_xy[1] + off[1], TZ + box.rim - drop + z_off]), "turn": 0.0, "lean": 0.0, "shift": 0.0, "fits": None}
    R1, over, rel, d = sol["R1"], sol["over"], sol["rel"], sol["turn"]
    carry_z = over[2]
    ctx.note("put_in", {"turn_deg": round(math.degrees(d), 1), "lean_deg": round(math.degrees(sol["lean"]), 1), "shift": sol["shift"], "fits": sol["fits"],
                        "over": np.round(over, 3).tolist(), "rim": round(box.rim, 3), "ik": ok})
    p0, _ = arms.fk(a, ctx.q[a])
    p0 = p0.numpy().astype(np.float64)
    up = np.array([p0[0], p0[1], max(p0[2], carry_z)])
    vv = 0.010 if heavy else v
    ref = float(held.reading)
    lost = min(0.012, 0.4 * ref)  # the fingers closed on nothing: the object has slipped out

    def slipped():
        return "slipped" if float(ctx.grip[a]) < lost else None

    legs = (("carry_up", p0, up, R0, R0, vv), ("carry", up, over, R0, R1, vv), ("lower", over, rel, R1, R1, v_down))
    for name, pa, pb, Ra, Rb, sp in legs:
        if np.linalg.norm(pb - pa) < 1e-4 and Ra is Rb:
            continue
        m = Line(arms, a, ctx.q[a], pa, pb, torch.tensor(Ra, dtype=torch.float32), 0.0, v=sp, R1=None if Rb is Ra else torch.tensor(Rb, dtype=torch.float32),
                 lim=0.035 if heavy else lim, eased=name == "carry", cap=0 if name == "lower" else 220, what=name)
        # lowering: at most 10 steps after the path ends (the object may rest on what is already in the container: the hand stops)
        if not m.ok:
            qf, okf = arms.solve(a, tuple(pb), torch.tensor(Rb, dtype=torch.float32), ctx.q[a], seeds=24, iters=60)
            ok &= bool(okf)
            m = JointMove(qf, 0.0, v=0.035 if heavy else lim, tol=0.02, cap=150, what=name + "_joint")
        why = yield from ctx.run({a: m}, name, until=slipped)
        if why:
            p, _ = arms.fk(a, ctx.q[a])
            p = p.numpy().astype(np.float64)
            ctx.note("put_in: slipped during", name, np.round(p, 3).tolist(), round(float(ctx.grip[a]), 3))
            yield from ctx.run({a: Grip(None, 1.0, min_t=2, cap=8, ramp=0.25, what="open")}, "open")
            yield from ctx.run({a: Line(arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, 0.05]), torch.tensor(Rb, dtype=torch.float32), 1.0, 0.015, cap=15,
                                        what="rise")}, "rise")
            return {"ok": False, "slipped": name, "at": p[:2]}
        if name == "carry" and after_carry is not None:  # the hand is over the container now (e.g. out of a shared place)
            after_carry()
    yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=10, ramp=0.15, what="let_go")}, "let_go")
    yield from ctx.steps(3)
    p, _ = arms.fk(a, ctx.q[a])
    p = p.numpy().astype(np.float64)
    yield from ctx.run({a: Line(arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, 0.06]), torch.tensor(R1, dtype=torch.float32), 1.0, 0.015, cap=20, what="rise")}, "rise")
    return {"ok": ok, "slipped": None, "at": np.asarray(rel[:2])}
