"""'Pick up the <object>': which grasp to take, and what to do after a failed try, learned from tries.

`options` lists every reachable (candidate x hand lean x hand flip x arm) with the library planner's own total (grasp.plan_pick of
the frozen library: the same enumeration and the same IK calls), over the library's candidates plus further ones of the same search
spread over kinds (`extra_candidates`). `choose` takes one:
  base   the library planner's choice (lowest total among its first 8 candidates): exactly grasp.plan_pick
  model  the grasp critic (`Model`: boosted trees fitted on tens of thousands of grasp tries of every candidate from saved starts;
         simulator truth was the label in training only) rates every candidate with its cheapest reachable hand pose by the chance
         that the try lifts the object. The first try leaves the library's choice only when that one is rated poor and another
         clearly better; later tries take the best rated grasp not yet tried.
`pick` is skills.pick of the frozen library with that choice, and with what the tries taught about failures: after a try that closed
on nothing the object has usually been pushed (so it is looked at again, as after a slip), the grasps already tried move with it,
a third try is made while the steps last, and a held object is raised further (one held off its middle hangs below the hand).
Inputs: the perceived shape, the candidates, the robot model, the gripper reading."""

from __future__ import annotations

import math
import os

import numpy as np
import torch

from .. import calib, grasp as G, grasp_search as GS, skills as S
from ..kin import hand_rot, side_rot
from ..motion import Grip, Hold, Line, line_or_move, safe_joint_move

TIP = calib.TIP
TABLE_Z = calib.TABLE_Z
N_BASE = 8  # the library planner looks at its 8 best candidates
COLS = ("ci", "arm", "rank", "tilt", "flip", "total", "move", "px", "py", "pz", "ang", "half", "cw", "cost", "zt", "clutter", "kind")
KINDS = {"top": 0, "rim": 1, "side": 2}
PAD_HALF, PAD_H = 0.008, 0.022  # pad half width across the closing axis, contact zone above the fingertip (grasp_search)
OBJ = ("long", "short", "height", "vol", "area", "fill", "cx", "cy", "seen", "top_area", "n_opts", "n_cands")
OPT = ("ci", "rank", "tilt_abs", "tilt", "flip", "total", "move", "half", "cw", "clear", "cost", "zt", "clutter", "k_top", "k_rim", "k_side",
       "off_c", "off_com", "off_long", "off_short", "ang_rel", "depth", "zfrac", "n_zone", "w_zone", "w_below", "w_above", "len_across", "mass_side",
       "hand_y_out", "reach", "gy", "gx_abs", "try")
KNOBS = ("dz", "du", "wide", "squeeze", "v_lift")
C = {c: i for i, c in enumerate(COLS)}
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

# mode; candidates looked at (the library's + `extra` further ones; beyond the library's own 8 only the `n_more` the critic rates highest
# before a hand pose is known get the inverse kinematics); the critic's rule for the first try (score = bag mean - lam * std;
# leave the library's choice if it scores under `gate` and another scores more than `margin` higher); how many tries; whether a
# plain miss is looked at before the next try; how much further a held object is raised
# [src:rl] the values below come from general_pickup_rl's sweeps and critic fits on held-out layouts (its STATUS §6-9; REPORTS
#   2026-11-13 14:37 / 16:00); 'tries' is a count of grasp attempts, not a step budget
DEFAULT = {"mode": "model", "n_cands": 64, "extra": 30, "n_more": 8, "lam": 0.5, "gate": 0.8, "margin": 0.1, "tries": 3,
           "relook_missed": 1, "rise": 0.10}
_CFG = None


def config():
    """The constants above; RDSK_PICK_POLICY (comparisons only): "base" = the library planner's choice and retry rules, "k=v,k=v" = other values."""
    global _CFG
    if _CFG is None:
        cfg = dict(DEFAULT)
        for kv in [x for x in os.environ.get("RDSK_PICK_POLICY", "").split(",") if x]:
            if "=" in kv:
                k, v = kv.split("=", 1)
                cfg[k] = float(v)
            else:
                cfg["mode"] = kv
        _CFG = cfg
    return _CFG


def extra_candidates(est, base, k=30, max_points=12000, seed=0):
    """Further top grasps of the same search (grasp_search.grasps on the same points), spread over kinds instead of taken by cost:
    one per cell of (contact width, distance from the centroid, fingertip height) in turn, the cheapest of each cell first."""
    L = est.local()
    if len(L) > max_points:
        L = L[np.random.default_rng(seed).choice(len(L), max_points, replace=False)]
    com = L.mean(0)
    cx, cy = est.centre
    cells = {}
    for gx, gy, phi, zt, half, cw, depth, cost in GS.grasps(L, com, max_n=160):
        off = math.hypot(gx - com[0], gy - com[1])
        key = (int(np.digitize(cw, (0.015, 0.03, 0.05, 0.07))), int(np.digitize(off, (0.01, 0.03, 0.06))), int(np.digitize(zt, (0.01, 0.03, 0.06))))
        cells.setdefault(key, []).append((gx, gy, phi, zt, half, cw, cost))
    out, level = [], 0
    while len(out) < k and any(len(v) > level for v in cells.values()):
        for key in sorted(cells):
            if len(cells[key]) > level and len(out) < k:
                gx, gy, phi, zt, half, cw, cost = cells[key][level]
                g = G.Grasp(np.array([cx + gx, cy + gy, est.table_z + zt + TIP]), float(phi), float(half), float(cw), float(cost), float(zt), False, "top")
                if not any(float(np.linalg.norm(g.pos - h.pos)) < 1e-4 and abs(g.ang - h.ang) < 1e-4 for h in list(base) + out):
                    out.append(g)
        level += 1
    return out


def options(arms, cands, q_now, arms_order=(0, 1), used=(), pre_d=0.08, lift=0.15, table_clear=0.003, tilt_cost=0.003, far_arm_cost=0.03,
            n_cands=N_BASE, cam=None, other_mask=None, clutter_w=0.15, obstacles=None, extra=(), shortlist=None):
    """Every reachable grasp of the first n_cands candidates, on either arm. The first N_BASE are the library planner's own (its
    order: cost + clutter over `cands`); the others (the rest of `cands`, then `extra`) follow by the same key.
    -> (candidates in that order, [{"total", "plan", "ci", "flip", "rank", "move"}] in the planner's enumeration order)."""
    cands = [g for g in cands if not G.similar(g, used)]
    extra = [g for g in extra if not G.similar(g, used)]
    for g in cands + extra:
        g.info["clutter"] = G.clutter(g, cam, other_mask) if cam is not None else 0.0
    key = lambda g: g.cost + clutter_w * g.info["clutter"]  # noqa: E731
    cands = sorted(cands, key=key)
    rest = sorted(cands[N_BASE:] + extra, key=key)
    if shortlist is not None:  # the inverse kinematics is the slow part: only for the candidates worth it
        rest = shortlist(rest)
    cands = (cands[:N_BASE] + rest)[:n_cands]
    out = []
    for rank, arm in enumerate(arms_order):
        for ci, g in enumerate(cands):
            combos, poses = [], []
            tilts = g.tilts or (G.SIDE_PITCH if g.side else G.TILTS)
            for tilt in tilts:
                for flip in (0.0, math.pi):
                    R = side_rot(g.ang, tilt, bool(flip)) if g.side else hand_rot(g.ang + flip, tilt)
                    a = R[:, 0].numpy().astype(np.float64)
                    pos = g.pos.copy()
                    low = pos[2] + a[2] * TIP - 0.011 * abs(math.sin(tilt))
                    need = TABLE_Z + (min(table_clear, g.zt) if not g.side else table_clear)
                    if low < need:
                        pos[2] += need - low
                    pre = pos - a * pre_d
                    up = pos + np.array([0.0, 0.0, lift])
                    combos.append((tilt, flip, R, pos, pre, up, len(poses)))
                    poses += [(pos, R), (pre, R), (up, R)]
            sol = arms.solve_many(arm, poses, q_now[arm])
            for tilt, flip, R, pos, pre, up, k0 in combos:
                (q, ok), (qp, okp), (ql, okl) = sol[k0], sol[k0 + 1], sol[k0 + 2]
                if not (ok and okp and okl):
                    continue
                if float((qp - q).abs().max()) > 1.2 or float((ql - q).abs().max()) > 1.2:
                    continue
                if obstacles is not None and not bool(arms.clear(arm, qp[None], obstacles=obstacles, obstacle_margin=0.01)[0]):
                    continue
                move = float((qp - torch.as_tensor(q_now[arm], dtype=torch.float32)).abs().max())
                total = (g.cost + clutter_w * g.info["clutter"] + (0.0 if g.side else tilt_cost * abs(math.degrees(abs(tilt) - g.tilt_pref)))
                         + 0.005 * move + far_arm_cost * rank)
                out.append({"total": total, "plan": G.PickPlan(arm, g, R, pos, pre, up, q, qp, ql, tilt, total), "ci": ci, "flip": bool(flip), "rank": rank,
                            "move": move})
    return cands, out


def base_choice(opts, n_base=N_BASE):
    """Index of the library planner's choice: per arm the lowest total (first of equals), the second arm only if strictly lower."""
    best = None
    for rank in sorted({o["rank"] for o in opts}):
        idx = [k for k, o in enumerate(opts) if o["rank"] == rank and o["ci"] < n_base]
        if not idx:
            continue
        k = min(idx, key=lambda k: opts[k]["total"])
        if best is None or opts[k]["total"] < opts[best]["total"]:
            best = k
    return best


def table(opts):
    """The options as one float array (columns COLS) for the records."""
    rows = []
    for o in opts:
        p, g = o["plan"], o["plan"].g
        rows.append((o["ci"], p.arm, o["rank"], p.tilt, float(o["flip"]), o["total"], o["move"], p.pos[0], p.pos[1], p.pos[2], g.ang, g.half, g.cw, g.cost, g.zt,
                     g.info.get("clutter", 0.0), KINDS.get(g.kind, 3)))
    return np.asarray(rows, dtype=np.float32).reshape(-1, len(COLS))


def choose(arms, cands, q_now, arms_order, used, lift=0.15, cam=None, other_mask=None, obstacles=None, pre_d=0.08, side_hover=0.10, est=None, tries=0,
           extra=(), last=None):
    """-> (PickPlan or None, record of the choice; its "_opts" = (candidates, options) for the next try of the same estimate)."""
    cfg = config()
    mode = cfg.get("mode", "base")
    n_x = N_BASE if mode == "base" else int(cfg["n_cands"])
    short = None
    if mode == "model" and est is not None:
        model, n_more = Model.get(cfg), int(cfg["n_more"])

        def _short(rest):
            if len(rest) <= n_more:
                return rest
            s = model.pre_rate(rest, est, arms_order[0], len(cands) + len(extra))
            return [rest[j] for j in np.argsort(-s)[:n_more]]

        short = _short

    if last is not None:  # the estimate has not changed since the last try: the same options, without those like the ones tried
        cs, opts = last[0], [o for o in last[1] if not G.similar(o["plan"].g, used)]
    else:
        cs, opts = options(arms, cands, q_now, arms_order, used, pre_d=pre_d, lift=lift, n_cands=n_x, cam=cam, other_mask=other_mask, obstacles=obstacles,
                           extra=() if mode == "base" else extra, shortlist=short)
    rec = {"mode": mode, "n": len(opts), "base": None, "pick": None, "wide": 0.0, "squeeze": 3, "v_lift": 0.010,
           "relook_missed": int(cfg["relook_missed"]) if mode == "model" else 0, "rise": float(cfg["rise"]) if mode == "model" else 0.0}
    if not opts:
        return None, rec
    kb = base_choice(opts) if last is None else None  # a later try from the kept table: the library's own next choice is not looked up
    k = kb
    if mode == "model":
        k = Model.get(cfg).best(opts, cs, est, kb, tries, rec)
    if k is None:
        k = min(range(len(opts)), key=lambda j: opts[j]["total"])
    plan = opts[k]["plan"]
    if plan.g.side:  # a level hand low over the table: come down from above the pre-grasp (as the library planner)
        hover = plan.pre + np.array([0.0, 0.0, side_hover])
        qh, okh = arms.solve(plan.arm, tuple(hover), plan.R, plan.q_pre, seeds=16, iters=50)
        if okh and float((qh - plan.q_pre).abs().max()) < 1.2:
            plan.hover, plan.q_hover = hover, qh
    rec["base"], rec["pick"] = kb, k
    if mode == "model":
        rec["_opts"] = (cs, opts)
    return plan, rec


def obj_feats(est):
    P = np.asarray(est["points"], dtype=np.float64)
    res = float(est["res"])
    c = np.asarray(est["centre"], dtype=np.float64)
    L = P - np.array([c[0], c[1], est["table_z"]])
    ij = np.floor(L[:, :2] / res + 0.5).astype(np.int64)
    cols = len(np.unique(ij[:, 0] * 100003 + ij[:, 1]))
    h = float(est["height"])
    top = L[L[:, 2] > max(0.0, h - 0.01)]
    ijt = np.floor(top[:, :2] / res + 0.5).astype(np.int64)
    tcols = len(np.unique(ijt[:, 0] * 100003 + ijt[:, 1])) if len(top) else 0
    long, short = float(est["size"][0]), float(est["size"][1])
    vol = len(P) * res ** 3
    return L, {"long": long, "short": short, "height": h, "vol": vol, "area": cols * res * res, "fill": vol / max(long * short * max(h, res), 1e-9),
               "cx": float(c[0]), "cy": float(c[1]), "seen": float(est.get("height_seen", 0.0)), "top_area": tcols * res * res}


def opt_feats(L, est, o, tr):
    """Features of one option row o (COLS) for local points L (est centre / table frame)."""
    c = np.asarray(est["centre"], dtype=np.float64)
    g = np.array([o[C["px"]] - c[0], o[C["py"]] - c[1]])
    kind = int(o[C["kind"]])
    ang = float(o[C["ang"]])
    yaw = float(est["yaw"])
    if kind == 2:  # side grasp: ang is the approach heading; the closing axis is across it
        u = np.array([-math.sin(ang), math.cos(ang)])
    else:
        u = np.array([math.cos(ang), math.sin(ang)])
    v = np.array([-u[1], u[0]])
    el = np.array([math.cos(yaw), math.sin(yaw)])
    es = np.array([-el[1], el[0]])
    com = L[:, :2].mean(0)
    pu, pv = (L[:, :2] - g) @ u, (L[:, :2] - g) @ v
    zt = float(o[C["zt"]])
    half, cw = float(o[C["half"]]), float(o[C["cw"]])
    if kind == 2:
        zone = (np.abs(L[:, 2] - zt) < PAD_HALF) & (np.abs(pv) < 0.02)
        below = (L[:, 2] < zt - PAD_HALF) & (np.abs(pv) < 0.02)
        above = (L[:, 2] > zt + PAD_HALF) & (np.abs(pv) < 0.02)
        ztop_line = float(L[:, 2].max())
    else:
        pad = np.abs(pv) < PAD_HALF
        zone = pad & (L[:, 2] >= zt) & (L[:, 2] <= zt + PAD_H)
        below = pad & (L[:, 2] < zt) & (L[:, 2] > zt - 0.025)
        above = pad & (L[:, 2] > zt + PAD_H)
        ztop_line = float(L[pad, 2].max()) if pad.any() else 0.0
    inz = zone & (np.abs(pu) < half + 0.002)
    w_zone = float(pu[inz].max() - pu[inz].min()) if inz.sum() >= 3 else 0.0
    w_below = float(pu[below & (np.abs(pu) < half + 0.03)].max() - pu[below & (np.abs(pu) < half + 0.03)].min()) if (below & (np.abs(pu) < half + 0.03)).sum() >= 3 else 0.0
    w_above = float(pu[above & (np.abs(pu) < half + 0.03)].max() - pu[above & (np.abs(pu) < half + 0.03)].min()) if (above & (np.abs(pu) < half + 0.03)).sum() >= 3 else 0.0
    band = np.abs(pu) < max(half, 0.01)
    len_across = float(pv[band].max() - pv[band].min()) if band.sum() >= 3 else 0.0
    # share of the object's volume on the +v side of the closing line (0.5 = balanced)
    mass_side = float((pv > 0).mean())
    tilt = float(o[C["tilt"]])
    flip = float(o[C["flip"]])
    arm = int(o[C["arm"]])
    # does the hand's +y (read) finger point away from the robot (+y of the table)?
    uy = u[1] * (-1.0 if flip else 1.0)
    base_x = -0.3 if arm == 0 else 0.3
    return [o[C["ci"]], o[C["rank"]], abs(math.degrees(tilt)), math.degrees(tilt), flip, o[C["total"]], o[C["move"]], half, cw, half - 0.5 * cw, o[C["cost"]], zt,
            o[C["clutter"]], float(kind == 0), float(kind == 1), float(kind == 2),
            float(np.linalg.norm(g)), float(np.linalg.norm(g - com)), float(abs(g @ el)) / max(float(est["size"][0]), 1e-3),
            float(abs(g @ es)) / max(float(est["size"][1]), 1e-3), float(abs(u @ el)), ztop_line - zt, zt / max(float(est["height"]), 1e-3), float(inz.sum()),
            w_zone, w_below, w_above, len_across, abs(mass_side - 0.5), uy, float(np.hypot(o[C["px"]] - base_x, o[C["py"]] + 0.35)), float(o[C["py"]]),
            abs(float(o[C["px"]])), float(tr)]


class Model:
    """The grasp critic: a bag of boosted-tree models (data/pickup_critic_<b>.npz, flat arrays), each fitted on a bootstrap of the
    saved starts. score = mean - lam * std of their predicted chances: an option the models disagree on is trusted less."""

    _one = None

    @classmethod
    def get(cls, cfg):
        if cls._one is None:
            cls._one = cls(cfg)
        return cls._one

    def __init__(self, cfg):
        self.bag, self.names = [], None
        for f in sorted(os.listdir(DATA)):
            if f.startswith("pickup_critic_") and f.endswith(".npz"):
                z = np.load(os.path.join(DATA, f))
                self.bag.append({k: np.asarray(z[k]) for k in ("lr", "init", "off", "f", "t", "l", "r", "v")})
                self.names = [str(x) for x in z["names"]]
        allf = list(OBJ) + list(OPT) + list(KNOBS)
        self.cols = [allf.index(n) for n in self.names]
        self.lam, self.gate, self.margin = float(cfg["lam"]), float(cfg["gate"]), float(cfg["margin"])

    @staticmethod
    def _predict(m, X):
        out = np.full(len(X), float(m["init"]))
        rows = np.arange(len(X))
        off, lr = m["off"], float(m["lr"])
        for i in range(len(off) - 1):
            sl = slice(int(off[i]), int(off[i + 1]))
            f, th, lft, rgt, v = m["f"][sl], m["t"][sl], m["l"][sl], m["r"][sl], m["v"][sl]
            node = np.zeros(len(X), dtype=np.int64)
            for _ in range(64):
                leaf = lft[node] < 0
                if leaf.all():
                    break
                go_left = X[rows, np.maximum(f[node], 0)] <= th[node]
                node = np.where(leaf, node, np.where(go_left, lft[node], rgt[node]))
            out += lr * v[node]
        return 1.0 / (1.0 + np.exp(-out))

    def score(self, X):
        X = np.asarray(X, dtype=np.float64)[:, self.cols]
        P = np.stack([self._predict(m, X) for m in self.bag])
        return P.mean(0) - self.lam * P.std(0)

    def rate(self, opts, cands, est, tries, ks, knobs=(0.0, 0.0, 0.0, 3.0, 0.010)):
        """Score of each option index in ks."""
        tab = table(opts).astype(np.float64)
        e = {k: getattr(est, k) for k in ("points", "res", "centre", "size", "yaw", "height", "height_seen", "table_z")}
        L, of = obj_feats(e)
        of["n_opts"], of["n_cands"] = float(len(tab)), float(len(cands))
        o = [of[k] for k in OBJ]
        return self.score([o + opt_feats(L, e, tab[k], tries + 1) + list(knobs) for k in ks])

    def pre_rate(self, gs, est, arm, n_cands):
        """Score of candidate grasps before any hand pose is known: as if taken upright by the nearer arm."""
        e = {k: getattr(est, k) for k in ("points", "res", "centre", "size", "yaw", "height", "height_seen", "table_z")}
        L, of = obj_feats(e)
        of["n_opts"], of["n_cands"] = 0.0, float(n_cands)
        o = [of[k] for k in OBJ]
        rows = []
        for ci, g in enumerate(gs):
            total = g.cost + 0.15 * g.info.get("clutter", 0.0) + 0.005
            row = [ci, arm, 0, 0.0, 0.0, total, 1.0, g.pos[0], g.pos[1], g.pos[2], g.ang, g.half, g.cw, g.cost, g.zt, g.info.get("clutter", 0.0), KINDS.get(g.kind, 3)]
            rows.append(o + opt_feats(L, e, np.asarray(row, dtype=np.float64), 1) + [0.0, 0.0, 0.0, 3.0, 0.010])
        return self.score(rows)

    def best(self, opts, cands, est, kb, tries, rec):
        ks = []
        for ci in sorted({o["ci"] for o in opts}):  # every candidate with its cheapest reachable hand pose
            sub = [k for k, o in enumerate(opts) if o["ci"] == ci]
            ks.append(min(sub, key=lambda k: opts[k]["total"]))
        if kb is not None and kb not in ks:
            ks.append(kb)
        s = self.rate(opts, cands, est, tries, ks)
        j = int(np.argmax(s))
        sb = float(s[ks.index(kb)]) if kb is not None else -1.0
        rec["s_base"], rec["s_best"], rec["n_rated"] = round(sb, 3), round(float(s[j]), 3), len(ks)
        if tries == 0 and kb is not None and not (sb < self.gate and float(s[j]) - sb > self.margin):
            return kb
        return ks[j]


def moved_with(used, est, est2, turned_deg):
    """The grasps already tried, carried along with the object's motion on the table (footprint centre to footprint centre, turned)."""
    th = math.radians(turned_deg)
    c, sn = math.cos(th), math.sin(th)
    c1, c2 = np.asarray(est.centre, dtype=np.float64), np.asarray(est2.centre, dtype=np.float64)
    out = []
    for pos, ang in used:
        d = np.asarray(pos[:2], dtype=np.float64) - c1
        p = np.array([c2[0] + c * d[0] - sn * d[1], c2[1] + sn * d[0] + c * d[1], pos[2]])
        out.append((p, ang + th))
    return out


def rise_target(arms, plan, extra):
    """Where a held object is raised further, hand rotation kept: straight up `extra` if the arm reaches there, else up and back
    towards the robot (far grasps are at the end of the reach when the hand is 15 cm up), else a shorter rise.
    -> (TCP position, joints) or (None, None)."""
    for dz, dy in ((extra, 0.0), (extra, -0.08), (extra, -0.15), (0.6 * extra, 0.0), (0.6 * extra, -0.10)):
        top = plan.lift + np.array([0.0, dy, dz])
        qt, ok = arms.solve(plan.arm, tuple(top), plan.R, plan.q_lift, seeds=16, iters=50)
        if ok and float((qt - plan.q_lift).abs().max()) < 0.8:
            return top, qt
    return None, None


def attempt(ctx, plan, rl, close=0.0, v_move=0.13, v_down=0.012, v_end=0.005, lim_empty=0.08, lim_held=0.05):
    """One grasp try with a chosen plan: to the pre-grasp, down, close, squeeze, lift (skills.pick's motions and tests).
    -> (None if the hand holds something at the lift pose else "missed" / "slipped", the reading after the squeeze)."""
    arms = ctx.arms
    a, g = plan.arm, plan.g
    oc = G.open_cmd(g.half + rl["wide"])
    v_lift = rl["v_lift"]
    if plan.q_hover is not None:
        yield from ctx.run({a: safe_joint_move(arms, a, ctx.q[a], plan.q_hover, oc, via=ctx.shell.q_wide[a], v=v_move, tol=0.02, cap=70, what="to_hover")}, "to_hover")
        yield from ctx.run({a: line_or_move(arms, a, ctx.q[a], plan.hover, plan.pre, plan.R, oc, plan.q_pre, v=v_down, lim=lim_empty, cap=30, what="hover_down")}, "hover_down")
    else:
        yield from ctx.run({a: safe_joint_move(arms, a, ctx.q[a], plan.q_pre, oc, via=ctx.shell.q_wide[a], v=v_move, tol=0.02, cap=70, what="to_pre")}, "to_pre")
    yield from ctx.run({a: line_or_move(arms, a, ctx.q[a], plan.pre, plan.pos, plan.R, oc, plan.q, v=v_down, lim=lim_empty, v_end=v_end, end_len=0.02,
                                        settle_tol=0.01, cap=40, what="down")}, "down")
    yield from ctx.run({a: Grip(None, close, min_t=3, cap=14, ramp=0.2, what="close")}, "close")
    yield from ctx.run({a: Hold(None, close, n=int(rl["squeeze"]), what="squeeze")}, "squeeze")
    ref = float(ctx.grip[a])
    thin = g.cw <= 0.012
    if ref < (S.EMPTY_READ if thin else S.SLIP_READ):
        return "missed", ref

    def slipped(ref=ref, a=a, thin=thin):
        r = float(ctx.grip[a])
        if thin:
            return "slipped" if r < S.EMPTY_READ else None
        return "slipped" if ref > S.HELD_READ and r < S.SLIP_READ else None

    why = yield from ctx.run({a: line_or_move(arms, a, ctx.q[a], plan.pos, plan.lift, plan.R, close, plan.q_lift, v=v_lift, lim=lim_held, cap=60, what="lift")},
                             "lift", until=slipped)
    if not why and rl.get("rise"):
        # a thing held off its middle hangs lower in the fingers than the hand has risen: keep rising as far as the arm reaches
        top, qt = rise_target(arms, plan, float(rl["rise"]))
        if top is not None:
            why = yield from ctx.run({a: line_or_move(arms, a, ctx.q[a], plan.lift, top, plan.R, close, qt, v=v_lift, lim=lim_held, cap=40, what="rise")},
                                     "rise", until=slipped)
    return why, ref


def pick(ctx, est, arm=None, lift=0.15, retries=1, cands=None, other_mask=None, obstacles=None, close=0.0,
         v_move=0.13, v_down=0.012, v_end=0.005, lim_empty=0.08, lim_held=0.05, pre_d=0.08, relook=None, regrasp=None,
         relook_on=("missed", "slipped"), only_arm=False):
    """skills.pick of the frozen library with the grasp chosen by `choose` and, in model mode, this module's retry rules (the
    caller's retries / relook_on are the library's and apply in base mode). A new try follows a failed one whatever the step count,
    up to the number of tries. -> skills.Held or None."""
    arms = ctx.arms
    cfg = config()
    learned = cfg.get("mode") == "model"
    if learned:
        retries = int(cfg["tries"]) - 1
    if cands is None:
        cands = yield from ctx.call(G.candidates, est, pool="cpu")
    n_extra = int(cfg["extra"]) if learned else 0
    extra = (yield from ctx.call(extra_candidates, est, cands, n_extra, pool="cpu")) if n_extra else []
    used, tries, last = [], 0, None
    while True:
        order = (arm, 1 - arm) if arm is not None else ((1, 0) if est.centre[0] > 0 else (0, 1))
        if only_arm and arm is not None:
            order = (arm,)
        plan, rl = yield from ctx.call(choose, arms, cands, ctx.q.clone(), order, tuple(used), lift, ctx.head, other_mask, obstacles, pre_d, 0.10, est, tries,
                                       extra, last, pool="cpu")
        last = rl.pop("_opts", None)
        if plan is None:
            ctx.note("pick: no reachable grasp", len(cands), "candidates")
            return None
        a, g = plan.arm, plan.g
        used.append((g.pos, g.ang))
        tries += 1
        ctx.note("pick plan", plan.info)
        ctx.note("rl", {k: (v if not isinstance(v, float) else round(v, 4)) for k, v in rl.items()})
        why, _ = yield from attempt(ctx, plan, rl, close=close, v_move=v_move, v_down=v_down, v_end=v_end, lim_empty=lim_empty, lim_held=lim_held)
        if not why:
            ctx.note("pick: holding", round(float(ctx.grip[a]), 3), "tries", tries)
            return S.Held(a, plan, est, float(ctx.grip[a]), tries)
        ctx.note("pick:", why, round(float(ctx.grip[a]), 3))
        p, R = arms.fk(a, ctx.q[a])
        p = p.numpy().astype(np.float64)
        yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="open")}, "open")
        yield from ctx.run({a: Line(arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, 0.05]), R, 1.0, 0.012, cap=12, what="up")}, "up")
        if tries > retries:
            return None
        look = why in relook_on or (why == "missed" and rl.get("relook_missed"))
        if relook is not None and look:
            est2, rinfo = yield from S.track_estimate(ctx, est, a, relook)
            if rinfo.get("moved_mm") is not None and (rinfo["moved_mm"] > 3.0 or abs(rinfo["turned_deg"]) > 4.0):
                used = moved_with(used, est, est2, rinfo["turned_deg"]) if learned else []
                est, last = est2, None
                cands = regrasp(est) if regrasp is not None else (yield from ctx.call(G.candidates, est, pool="cpu"))
                extra = (yield from ctx.call(extra_candidates, est, cands, n_extra, pool="cpu")) if n_extra else []
