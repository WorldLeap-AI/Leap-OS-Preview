"""Grasp planning from a perceived shape (objects.Estimate: visual-hull points), no mesh.

`candidates` runs the two-finger grasp search (grasp_search: top-down grasps on lines near the centroid, level side grasps) on the hull;
`plan_pick` picks the best candidate x hand lean that the arm can reach with a straight approach and lift (batched IK), charging
fingers that would land on other things. Harvested from general_pickup's PickExpert (planning half), with the mesh inputs replaced by
the perceived shape. `rim_grasps` adds pinch grasps on the wall of an open container (bowls, cups), from stack_bowls.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
import torch

from . import calib, grasp_search as GS
from .kin import hand_rot, side_rot
from .objects import Estimate

TIP = calib.TIP
TABLE_Z = calib.TABLE_Z


@dataclass
class Grasp:
    pos: np.ndarray  # TCP position in the env frame
    ang: float  # heading of the closing axis (top grasps) or of the approach (side grasps)
    half: float  # finger half opening on approach
    cw: float  # width of the material between the fingers
    cost: float
    zt: float  # fingertip height above the table (top) / pad centre height (side)
    side: bool = False
    kind: str = "top"
    tilts: tuple = ()  # hand leans to try (rad); empty: the planner's default list
    info: dict = field(default_factory=dict)
    tilt_pref: float = 0.0  # the lean this kind of grasp works best with (rad, magnitude); leans are charged by their distance from it
    roll: float = 0.0  # top grasps: the closing axis (heading `ang`) dips by this angle below the horizontal (pads flat on a leaning wall)


def open_cmd(half, lo=0.2):
    """Gripper command for a fingertip half gap."""
    return float(min(1.0, max(lo, (half + 0.0095) / 0.054)))


def candidates(est: Estimate, n=10, side=True, max_points=12000, seed=0, aim=None, axis_yaw=None):
    """Grasp candidates for a perceived shape, best first (cost from the search: closing line near the centroid, deep contact, clearance).
    aim: a point (env frame) to grasp near instead of the centroid (a handle, the free part of a thing another hand holds).
    axis_yaw: the search's 10-degree grid of closing directions starts from this heading instead of the world x axis (pass est.yaw or
    the outline's principal axis: on parallel faces the grid is otherwise up to 5 deg askew, and the closing fingers turn the object
    by that much; from acct2-swap_T)."""
    L = est.local()
    if len(L) > max_points:
        L = L[np.random.default_rng(seed).choice(len(L), max_points, replace=False)]
    com = L.mean(0) if aim is None else np.asarray(aim, dtype=np.float64) - np.array([est.centre[0], est.centre[1], est.table_z])
    yaw0 = 0.0 if axis_yaw is None else float(axis_yaw)
    c0, s0 = math.cos(yaw0), math.sin(yaw0)
    if yaw0:  # search in a frame turned by yaw0, then turn the results back
        Rz = np.array([[c0, s0], [-s0, c0]])
        L = np.concatenate((L[:, :2] @ Rz.T, L[:, 2:]), 1)
        com = np.concatenate((Rz @ com[:2], com[2:]))
    cx, cy = est.centre

    def back(x, y):
        return cx + c0 * x - s0 * y, cy + s0 * x + c0 * y

    out = []
    for gx, gy, phi, zt, half, cw, depth, cost in GS.grasps(L, com)[: 2 * n]:
        x, y = back(gx, gy)
        out.append(Grasp(np.array([x, y, est.table_z + zt + TIP]), float(phi) + yaw0, float(half), float(cw), float(cost), float(zt), False, "top"))
    if side:
        for sx, sy, psi, zc, half, cw, tip, cost in GS.side_grasps(L, com)[:n]:
            x, y = back(sx, sy)
            out.append(Grasp(np.array([x, y, est.table_z + zc]), float(psi) + yaw0, float(half), float(cw), float(cost) + 0.06, float(zc), True, "side"))
    out.sort(key=lambda g: g.cost)
    return out


def finger_points(g: Grasp, pre=0.08):
    """Sample points of the two open fingers where they come down (top grasp: the lowest 3 cm; side grasp: their path in)."""
    if g.side:
        a = np.array([math.cos(g.ang), math.sin(g.ang), 0.0])
        u = np.array([-math.sin(g.ang), math.cos(g.ang), 0.0])
        tip = g.pos + a * TIP
        da, du, dz = np.meshgrid(np.linspace(-pre - 0.02, 0.0, 6), np.linspace(0.0, 0.012, 3), np.linspace(-0.011, 0.011, 3), indexing="ij")
        return np.concatenate([tip + da.reshape(-1, 1) * a + s * (g.half + du.reshape(-1, 1)) * u + dz.reshape(-1, 1) * np.array([0.0, 0.0, 1.0]) for s in (-1.0, 1.0)])
    u = np.array([math.cos(g.ang), math.sin(g.ang), 0.0])
    w = np.array([-math.sin(g.ang), math.cos(g.ang), 0.0])
    a, b, c = np.meshgrid(np.linspace(0.0, 0.012, 3), np.linspace(-0.011, 0.011, 5), np.linspace(0.0, 0.03, 4), indexing="ij")
    pts = []
    for s in (-1.0, 1.0):
        ctr = g.pos + s * (g.half + a.reshape(-1, 1)) * u
        pts.append(ctr + b.reshape(-1, 1) * w + np.stack((np.zeros(c.size), np.zeros(c.size), -TIP + c.reshape(-1)), 1))
    return np.concatenate(pts)


def clutter(g: Grasp, cam, other_mask):
    """Share of the open fingers that the camera sees on other objects (a mask of everything on the table that is not the target)."""
    if other_mask is None:
        return 0.0
    u, v, d = cam.project(finger_points(g))
    ok = (d > 0.02) & (u >= 0) & (u < other_mask.shape[1]) & (v >= 0) & (v < other_mask.shape[0])
    return float(other_mask[v[ok].astype(int), u[ok].astype(int)].mean()) if ok.any() else 0.0


@dataclass
class PickPlan:
    arm: int
    g: Grasp
    R: torch.Tensor
    pos: np.ndarray
    pre: np.ndarray
    lift: np.ndarray
    q: torch.Tensor
    q_pre: torch.Tensor
    q_lift: torch.Tensor
    tilt: float
    total: float
    hover: np.ndarray | None = None
    q_hover: torch.Tensor | None = None
    loaded_route: tuple | None = None
    beam_intrusion: float = 0.
    beam_report: tuple | None = None

    @property
    def info(self):
        return {"arm": self.arm, "kind": self.g.kind, "tilt_deg": round(math.degrees(self.tilt), 1), "roll_deg": round(math.degrees(self.g.roll), 1),
                "pos": np.round(self.pos, 4).tolist(),
                **({"swept_beam": self.beam_report} if self.beam_report is not None else {}),
                "ang_deg": round(math.degrees(self.g.ang), 1), "half": round(self.g.half, 4), "cw": round(self.g.cw, 4), "total": round(self.total, 4),
                "cost": round(self.g.cost, 4), "clutter": round(self.g.info.get("clutter", 0.0), 3)}


TILTS = tuple(math.radians(v) for v in (0, 15, -15, 30, -30, 45, -45, 60, -60))
SIDE_PITCH = tuple(math.radians(v) for v in (0, 15))


def similar(g: Grasp, used):
    for pos, ang in used:
        d = abs((g.ang - ang + math.pi / 2) % math.pi - math.pi / 2)
        if np.linalg.norm(g.pos[:2] - pos[:2]) < 0.015 and d < math.radians(25) and abs(g.pos[2] - pos[2]) < 0.015:
            return True
    return False


def plan_pick(arms, cands, q_now, arms_order=(0, 1), used=(), pre_d=0.08, lift=0.15, table_clear=0.003, tilt_cost=0.003, far_arm_cost=0.03,
              side_hover=0.10, n_cands=8, cam=None, other_mask=None, clutter_w=0.15, obstacles=None, compare_arms=True, reach=None,
              check_grasp=False, obstacle_margin=0.01, flips=(0.0, math.pi), accept=None):
    """The best reachable grasp: candidate x hand lean (x flip of the hand) for which the grasp pose, the pre-grasp `pre_d` back along the
    approach and the lift pose all have IK solutions on one branch. arms_order: preferred arm first.
    reach(pos) -> [TCP positions]: further places the hand must reach with the same rotation for a grasp at TCP `pos` (where the object
    will be carried and released), so that a grasp is not chosen from which the task cannot be finished. A reach that takes two
    arguments is called as reach(pos, R) (R: the grasp's hand rotation, numpy 3x3) and may return (position, rotation) pairs: places
    where the hand has turned (oriented placing: rotation = Rz(dyaw) @ R); they are solved in the same IK batch.
    obstacles: points (N, 3) the hand and forearm must stay `obstacle_margin` clear of at the pre-grasp (check_grasp: also at the grasp
    itself; for obstacles that are not what is being grasped, e.g. another hand holding it).
    flips: which of the hand's two half-turn variants to try (0, pi): pass one when what follows needs the wrist camera on a known
    side of the hand (e.g. standing a pen up afterwards; from acct2-fill_pen_holder).
    accept(g, R) -> bool: a filter on (grasp, hand rotation as numpy 3x3: columns = approach, closing axis, the wrist camera's side)
    applied before the IK, e.g. to keep the wrist and camera on the outer end of a thing that will be handed over (from
    acct2-put_bottles_into_dustbin). -> PickPlan or None."""
    cands = [g for g in cands if not similar(g, used)]
    reach_R = False
    if reach is not None:
        import inspect as _inspect

        try:
            reach_R = len(_inspect.signature(reach).parameters) >= 2
        except (TypeError, ValueError):
            reach_R = False
    for g in cands:
        g.info["clutter"] = clutter(g, cam, other_mask) if cam is not None else 0.0
    cands = sorted(cands, key=lambda g: g.cost + clutter_w * g.info["clutter"])[:n_cands]
    best = None
    for rank, arm in enumerate(arms_order):
        options = []
        for ci, g in enumerate(cands):
            combos, poses = [], []
            tilts = g.tilts or (SIDE_PITCH if g.side else TILTS)
            for tilt in tilts:
                for flip in flips:
                    R = side_rot(g.ang, tilt, bool(flip)) if g.side else hand_rot(g.ang + flip, tilt)
                    if g.roll and not g.side:  # turn the hand about the horizontal axis square to the closing axis
                        k = np.array([-math.sin(g.ang), math.cos(g.ang), 0.0])
                        K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
                        Rr = np.eye(3) + math.sin(g.roll) * K + (1.0 - math.cos(g.roll)) * (K @ K)
                        R = torch.tensor(Rr @ R.numpy().astype(np.float64), dtype=torch.float32)
                    if accept is not None and not accept(g, R.numpy().astype(np.float64)):
                        continue
                    a = R[:, 0].numpy().astype(np.float64)
                    pos = g.pos.copy()
                    low = pos[2] + a[2] * TIP - 0.011 * abs(math.sin(tilt))
                    need = TABLE_Z + (min(table_clear, g.zt) if not g.side else table_clear)
                    if low < need:
                        pos[2] += need - low
                    pre = pos - a * pre_d
                    up = pos + np.array([0.0, 0.0, lift])
                    more = []
                    if reach is not None:
                        for item in (reach(pos, R.numpy().astype(np.float64)) if reach_R else reach(pos)):
                            if isinstance(item, (tuple, list)) and len(item) == 2 and np.ndim(item[1]) == 2:
                                more.append((np.asarray(item[0], dtype=np.float64), torch.as_tensor(np.asarray(item[1]), dtype=torch.float32)))
                            else:
                                more.append((np.asarray(item, dtype=np.float64), R))
                    combos.append((tilt, R, pos, pre, up, len(poses), len(more)))
                    poses += [(pos, R), (pre, R), (up, R)] + more
            sol = arms.solve_many(arm, poses, q_now[arm])
            for tilt, R, pos, pre, up, k0, n_more in combos:
                (q, ok), (qp, okp), (ql, okl) = sol[k0], sol[k0 + 1], sol[k0 + 2]
                if not (ok and okp and okl):
                    continue
                if float((qp - q).abs().max()) > 1.2 or float((ql - q).abs().max()) > 1.2:  # one branch: straight lines between them
                    continue
                if any(not sol[k0 + 3 + j][1] or float((sol[k0 + 3 + j][0] - q).abs().max()) > 2.0 for j in range(n_more)):
                    continue
                if obstacles is not None and not bool(arms.clear(arm, qp[None], obstacles=obstacles, obstacle_margin=obstacle_margin)[0]):
                    continue
                if obstacles is not None and check_grasp and not bool(arms.clear(arm, q[None], obstacles=obstacles, obstacle_margin=obstacle_margin)[0]):
                    continue
                move = float((qp - torch.as_tensor(q_now[arm], dtype=torch.float32)).abs().max())
                total = (g.cost + clutter_w * g.info["clutter"] + (0.0 if g.side else tilt_cost * abs(math.degrees(abs(tilt) - g.tilt_pref)))
                         + 0.005 * move + far_arm_cost * rank)
                candidate=PickPlan(arm,g,R,pos,pre,up,q,qp,ql,tilt,total)
                neighbours=g.info.get("beam_neighbours")
                margins=[]
                if neighbours:
                    from .beam_clearance import spine_gaps
                    core=spine_gaps(pos,R.numpy(),neighbours,TABLE_Z,g.info["beam_res"],TIP,calib.FINGER_LEN,calib.BEAM_HALF,pre_d)
                    margins.append(float(np.min(core))-.012)  # [src:model] 原横梁外包络余量。
                sweep=g.info.get("release_sweep")
                if sweep is not None:
                    from .beam_clearance import spine_gaps
                    from .release_envelope import swept_gap
                    shift, release, drop, res, members, shapes=sweep
                    target=pos+np.r_[shift,release]
                    near=[(xy,r,h+drop) for xy,r,h in members if np.linalg.norm(xy-target[:2])<
                          sum(calib.BEAM_HALF)+calib.FINGER_LEN+calib.FINGER_THICK]
                    if near:
                        core=spine_gaps(target,R.numpy(),near,TABLE_Z-drop,res,TIP,calib.FINGER_LEN,calib.BEAM_HALF,0.)
                        margins.append(float(np.min(core))-.012)
                    # [src:measured] 相邻成员最近一次腕部实拍的同高外缘，与可达方案的入口及下放横梁比较。
                    box=(TIP,calib.FINGER_LEN,calib.BEAM_HALF,.012)
                    for start, finish in ((pre,pos),(target+[0.,0.,drop],target)):
                        margin=swept_gap(start,finish,R.numpy(),shapes,*box)
                        if margin is not None:
                            margins.append(margin)
                    from .finger_sweep import finger_gap
                    args=(TIP,calib.FINGER_LEN,calib.FINGER_THICK,res)
                    opened=g.half
                    closed=min(opened,.5*g.cw)
                    # [src:model] 入口张到本抓法开度；带载下降用腕量指间宽；松指到下发的开度。
                    finger_margins=[]
                    for a,b,h0,h1 in ((pre,pos,opened,opened),(pos,pos,opened,closed),
                                      (target+[0.,0.,drop],target,closed,closed),(target,target,closed,opened)):
                        fg=finger_gap(a,b,R.numpy(),shapes,h0,h1,*args)
                        if fg is not None:
                            finger_margins.append(fg)
                    if finger_margins:
                        margins.append(min(finger_margins))
                if margins:
                    candidate.beam_intrusion=max(0.,-min(margins))
                    candidate.beam_report=tuple(round(v,4) for v in margins)
                options.append((total,candidate))
        if options:
            cheapest=min(options,key=lambda o:o[0])[1]
            cand=min(options,key=lambda o:(o[1].beam_intrusion,o[0]))[1]
            if cand.beam_report is not None:
                cand.beam_report+=(cheapest.beam_report,cand is not cheapest,len(options))
            if best is None or (cand.beam_intrusion,cand.total)<(best.beam_intrusion,best.total):
                best = cand
            if not compare_arms:
                break
    if best is not None and best.g.side:  # a level hand low over the table: come down from above the pre-grasp
        hover = best.pre + np.array([0.0, 0.0, side_hover])
        qh, okh = arms.solve(best.arm, tuple(hover), best.R, best.q_pre, seeds=16, iters=50)
        if okh and float((qh - best.q_pre).abs().max()) < 1.2:
            best.hover, best.q_hover = hover, qh
    return best


def round_top_grasps(est: Estimate, angles_deg=(90.0, 60.0, 120.0), fracs=(0.45, 0.35, 0.55), half=None, tilts_deg=(0.0, 12.0, -12.0), frac_from="table"):
    """Top-down grasps through the footprint centre of an upright round thing (an upside-down cup, a can, a bottle): the hand straight
    down (leaning at most tilts_deg: what is held stays upright), the fingertips at each of `fracs` of the height (measured up from
    the table by default: a monocular height runs 2-22 mm low on upside-down cups and the ratio from the table is not sensitive to
    it; frac_from="top": down from the top), the closing axis at each of the given headings (default about 90 deg: the hand is 18 cm
    wide along its closing axis and 6 cm across it, so with the closing axis along y two hands can work 20 cm apart). The width is
    the shape's extent along the closing axis at the pad height. From acct2-cover_blocks. -> [Grasp], best first."""
    h = float(est.height)
    L = est.local()
    out = []
    for i, fr in enumerate(fracs):
        zt = max(0.003, fr * h if frac_from == "table" else h - max(0.012, fr * h))
        band = L[np.abs(L[:, 2] - (zt + 0.011)) < 0.012]
        for k, ang in enumerate(angles_deg):
            u = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
            w = float(np.ptp(band[:, :2] @ u)) if len(band) >= 8 else float(min(est.size))
            hf = min(0.5 * calib.OPEN_GAP - 0.002, 0.5 * w + 0.012) if half is None else half
            out.append(Grasp(np.array([est.centre[0], est.centre[1], est.table_z + zt + TIP]), math.radians(ang), float(hf), w, 0.005 * k + 0.01 * i, float(zt), False,
                             "round_top", tuple(math.radians(t) for t in tilts_deg)))
    return out


def rim_grasps(est: Estimate, depth=0.018, n_ang=12, wall=0.008, lean_deg=(45.0, 30.0, 55.0, 20.0), flare=None):
    """Pinch grasps on the wall of an open, round container (bowl, cup, pot): one finger inside, one outside, the closing axis along the
    wall's normal (radial, dipping by the wall's outward lean `flare` so that the pads lie flat on it; default: measured from the
    shape, objects.wall_flare), the hand leaning along the rim tangent (humans grasp bowls this way; stack_bowls). The rim circle is
    the top band of the perceived shape (centre, radius); `depth` = TCP below the rim along the wall; `wall` = assumed wall thickness
    for the opening. -> [Grasp] with ang = heading of the closing axis (radial), ordered around the rim starting from the robot's side (-y)."""
    from .objects import rim_circle, wall_flare

    c, r = rim_circle(est)
    if r < 0.02:
        return []
    f = wall_flare(est, c) if flare is None else float(flare)
    out = []
    step = 2 * math.pi / n_ang
    offs = [0] + [sgn * j for j in range(1, n_ang // 2 + 1) for sgn in (1, -1)][: n_ang - 1]
    tilts = tuple(math.radians(v) for v in lean_deg) + tuple(-math.radians(v) for v in lean_deg)
    for off in offs:
        psi = -math.pi / 2 + off * step
        rad = np.array([math.cos(psi), math.sin(psi)])
        rr = r - 0.5 * wall - depth * math.sin(f)  # down the wall from the rim: inwards by its lean
        p = np.array([c[0] + rr * rad[0], c[1] + rr * rad[1], est.top - depth * math.cos(f)])
        g = Grasp(p, psi, 0.5 * wall + 0.022, wall, 0.01 * abs(off), est.top - depth - est.table_z - TIP, False, "rim", tilts, tilt_pref=math.radians(lean_deg[0]), roll=f)
        g.info.update(rim_centre=c.tolist(), rim_radius=r, flare_deg=round(math.degrees(f), 1))
        out.append(g)
    return out
