"""'Place all <pieces> onto the correct <pegs>.' (task play_stacking_toy, real-robot track V1R)

A peg toy: pieces of a few kinds lie on the table; a board with a row of upright pegs of different heights. Common sense about such a
toy: every peg takes one kind, and a taller peg holds more pieces, so the kind with the most pieces goes on the tallest peg, the next
on the next tallest, ... Everything comes from the images and the instruction:
1. observe pose, one head image: SAM 3 with the instruction's piece phrase (the pieces) and its peg noun (the pegs); the pieces are
   grouped by appearance (colour, size, outline) and counted per kind.
2. both wrist cameras look at the board from the front-left and front-right: each peg's axis is triangulated from its centre lines
   (head + two wrist views), its tip height from the tops of its masks; kinds sorted by count go to pegs sorted by height.
3. the two arms work at the same time (ctx.parallel), each on the pieces on its side: a close wrist look from above the piece (its
   footprint from that view and the head mask: centre = the hole in its middle, outline, thickness), a two-finger grasp across
   parallel faces, carried level, turned so that the fingers close across the peg row, lowered until its underside is just above the
   peg's tip with its centre on the axis, servoed onto that pose, let go: it drops onto the tip and slides down. Near the pegs: one
   hand at a time, or both when their pegs are far apart along the row, each on its own side, wrist cameras turned outwards.
4. the end (skills.work_until_done): the head camera looks for pieces not on a peg; if there are, both arms take them as above; when
   there are none, both hands go home.
"""

from __future__ import annotations

import math
import numpy as np
import torch

from .. import calib, objects as O, skills as S
from ..cameras import robot_mask
from ..ground import script
from ..motion import Grip, Hold, JointMove, safe_joint_move
from ..grasp import open_cmd
from . import _play_stacking_toy_motion as M
from . import _play_stacking_toy_vision as V

TZ = calib.TABLE_Z
WR = calib.WRIST_NAMES
PAR_GAP = 0.13  # both hands near the pegs at once only this far apart along the row (each on its own side, cameras turned out)


class SimpleNamespace:  # a record for the development hooks (they read .mask / .unknown)
    def __init__(self, **kw):
        self.__dict__.update(kw)
ZONE_R = 0.11  # a hand within this of the peg row works near the pegs: only with the lock
BIAS = 0.0005  # every hole this far off its peg's axis, the same way: the pieces of a peg rest against the same side of it


@script(r"place all (?P<desc>[a-z ]+?) onto the correct (?P<peg>[a-z]+?)s?\b")
def place_on_pegs(ctx, desc, peg):
    W = {"piece_p": [V.singular(desc)], "peg_p": [V.singular(peg)], "h": {}, "target": {0: None, 1: None}, "busy": {0: True, 1: True}, "zone": {0: None, 1: None}}
    nap = 8  # [src:hand-set] the pieces or the pegs not seen: look again after 8 steps, then 16, 32 ... (at most 200), never giving up
    while True:
        yield from S.observe_pose(ctx)
        yield from S.scene(ctx)  # the head's monocular depth map (rescaled to the table): the board's and the pieces' heights
        ok = yield from survey(ctx, W)
        if ok:
            ok = yield from look_pegs(ctx, W)
            if ok:
                break
            ctx.result["fail"] = "pegs"
        else:
            ctx.result["fail"] = "survey"
        yield from ctx.steps(nap)
        nap = min(2 * nap, 200)
    ctx.result.pop("fail", None)
    assign(ctx, W)
    yield from ctx.parallel(worker(ctx, W, 0), worker(ctx, W, 1))
    ctx.result["placed"] = sum(int(p["done"]) for p in W["pieces"])
    yield from S.work_until_done(ctx, lambda c: check(c, W), lambda c, loose: repair(c, W, loose))


# ---------------------------------------------------------------------- perception steps


def _head(ctx):
    return ctx.rgb("cam_head").copy(), robot_mask(ctx.head, ctx.arms, ctx.q)


def _survey_job(head, rgb, piece_p, peg_p, rm, depth, h_piece=None):
    """The head look. depth: the monocular depth map (rescaled to the table) or None. [src:measured] the board's top (its mask on the
    depth map) and the pieces' common thickness (median over their masks), both 0 (the table plane) without a depth map; h_piece given:
    that thickness (a later look keeps the first one's)."""
    r = V.head_job(head, rgb, piece_p, peg_p, rm)
    # the board: the median of its mask's depth points (the pegs standing on it would lift a high percentile)
    r["board_h"] = float(O.from_depth(head, r["board"], depth, pct=50.0).height) if depth is not None and r["board"] is not None else 0.0
    if h_piece is None:
        hs = [float(O.from_depth(head, m, depth).height) for _, m, _ in r["pieces"]] if depth is not None else []
        h_piece = float(np.median(hs)) if hs else 0.0
    r["h_piece"] = h_piece
    r["feats"] = [V.piece_features(head, rgb, m, h_piece) for _, m, _ in r["pieces"]]
    return r


def survey(ctx, W):
    """The head look: pieces (grouped into kinds) and the pegs' first guesses."""
    rgb, rm = _head(ctx)
    r = yield from ctx.call(_survey_job, ctx.head, rgb, W["piece_p"], W["peg_p"], rm, ctx.mem.get("depth_head"))
    W["board_h"], W["h_piece"] = r["board_h"], r["h_piece"]
    if ctx.shell.hook:
        ctx.shell.hook("see", ctx, {"rgb": rgb, "found": [SimpleNamespace(mask=m) for _, m, _ in r["pieces"]] + [SimpleNamespace(mask=m) for _, m in r["pegs"]],
                                    "prompts": W["piece_p"] + W["peg_p"]})
    groups = V.kinds(r["feats"])
    pieces = []
    for g_i, g in enumerate(groups):
        for k in g:
            s, m, _ = r["pieces"][k]
            f = r["feats"][k]
            pieces.append({"id": k, "kind": g_i, "mask": m, "score": s, "xy": np.asarray(f["xy"], dtype=np.float64), "lab": f["lab"], "area": f["area"],
                           "done": False, "taken": None, "tries": 0, "noreach": set()})
    W["pieces"], W["kinds"], W["feats"] = pieces, [len(g) for g in groups], r["feats"]
    W["kind_lab"] = [np.median([r["feats"][k]["lab"] for k in g if r["feats"][k]["lab"] is not None] or [np.zeros(3)], 0) for g in groups]
    W["head_excl"] = rm
    W["head_rgb"] = rgb
    W["board_lab"] = None if r["board"] is None else S.lab_of(rgb, r["board"])
    coarse = [V.peg_coarse(ctx.head, m, TZ + W["board_h"]) for _, m in r["pegs"]]
    W["peg_masks"] = [m for _, m in r["pegs"]]
    W["coarse"] = coarse
    ctx.note("survey", {"pieces": len(pieces), "kinds": W["kinds"], "kind_lab": [np.round(l, 0).tolist() for l in W["kind_lab"]], "pegs": len(coarse),
                        "coarse": [np.round(c, 3).tolist() for c in coarse], "board": r["board"] is not None, "board_h": round(W["board_h"], 4),
                        "h_piece": round(W["h_piece"], 4)})
    for p in pieces:
        ctx.note("piece", p["id"], "kind", p["kind"], np.round(p["xy"], 3).tolist(), round(p["score"], 2), round(p["area"] * 1e4, 1))
    return len(pieces) > 0 and len(coarse) >= 1


def _low_views(p):
    return sum(1 for t in p["info"].get("tips", []) if t[1] < 50)


def look_pegs(ctx, W):
    """Both wrist cameras look at the pegs from the front-left and front-right (at the same time); the axes and tips are triangulated.
    A peg that no low view showed well: a second pair of looks from other angles."""
    C = np.mean(np.array(W["coarse"]), 0)
    target = np.array([C[0], C[1], TZ + 0.035])
    views = [(ctx.head, W["head_rgb"], W["head_excl"], "head", W["peg_masks"])]
    looks = {}
    for rnd, (elevs, azims) in enumerate((((28.0, 35.0, 22.0, 42.0), (35.0, 50.0, 20.0, 65.0)), ((38.0, 20.0, 45.0), (10.0, 60.0, 75.0)))):
        plans = {}
        for a in (0, 1):
            plans[a] = yield from ctx.call(ctx.rig.plan_look, a, target, ctx.q[a].clone(), dists=(0.30, 0.26, 0.34), elevs_deg=elevs, azims_deg=azims, pool="cpu")
        ms = {a: safe_joint_move(ctx.arms, a, ctx.q[a], plans[a]["q"], 1.0, via=ctx.shell.q_wide[a], v=0.13, tol=0.012, cap=60, what="look_pegs")
              for a in (0, 1) if plans[a] is not None}
        if ms:
            yield from ctx.run(ms, "look_pegs")
            yield from ctx.steps(2)
        for a in ms:
            rgb = ctx.rgb(WR[a]).copy()
            cam = ctx.wrist_cam(a)
            views.append((cam, rgb, S.wrist_self_mask(ctx, a), f"{WR[a]}{rnd}", None))
            if ctx.shell.hook:
                ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": None, "kind": f"pegs{a}_{rnd}", "arm": a})
        looks[rnd] = {a: None if plans[a] is None else {k: plans[a][k] for k in ("dist", "elev", "azim")} for a in (0, 1)}
        allp = yield from ctx.call(V.pegs_job, views, W["coarse"], W["peg_p"], TZ + W["board_h"])
        if all(p["n"] >= 2 and _low_views(p) >= 1 for p in allp):
            break
        ctx.note("pegs: look again", [(p["n"], _low_views(p)) for p in allp])
    pegs = [p for p in allp if p["tip"] is not None and p["n"] >= 2 and _low_views(p) >= 1]
    ctx.note("pegs", [{"xy": np.round(p["xy"], 4).tolist(), "tip": round(p["tip"] - TZ, 4), "n": p["n"], "info": p["info"]} for p in pegs], "looks", looks)
    if not pegs:
        return False
    P = np.array([p["xy"] for p in pegs])
    if len(P) >= 2:
        _, _, vt = np.linalg.svd(P - P.mean(0))
        d = vt[0] if vt[0][0] >= 0 else -vt[0]
    else:
        d = np.array([1.0, 0.0])
    order = np.argsort((P - P.mean(0)) @ d)
    pegs = [pegs[i] for i in order]
    W["pegs"] = pegs
    W["row_dir"] = math.atan2(d[1], d[0])
    xs = np.array([p["xy"] for p in pegs])
    gaps = np.linalg.norm(np.diff(xs, axis=0), axis=1) if len(xs) > 1 else np.array([0.08])
    W["spacing"] = float(np.min(gaps))
    W["ext_max"] = 0.5 * W["spacing"] + 0.001
    W["carry_bottom"] = max(p["tip"] for p in pegs) + 0.035
    W["seg"] = (xs[0], xs[-1])
    W["split_x"] = float(xs.mean(0)[0])
    n = np.array([-d[1], d[0]])  # across the row, towards the robot
    if n[1] > 0:
        n = -n
    W["bias"] = tuple(BIAS * n)
    return True


def in_zone(W, xy, r=ZONE_R):
    a, b = W["seg"]
    ab = b - a
    t = float(np.clip((np.asarray(xy[:2]) - a) @ ab / max(ab @ ab, 1e-9), 0.0, 1.0))
    return float(np.linalg.norm(np.asarray(xy[:2]) - (a + t * ab))) < r


def row_s(W, xy):
    """Coordinate along the peg row (from its left end)."""
    a, b = W["seg"]
    d = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
    return float((np.asarray(xy[:2], dtype=np.float64) - a) @ d)


def zone_free(W, arm, xy, excl):
    o = W["zone"][1 - arm]
    if o is None:
        return True
    oxy, oexcl = o
    if excl or oexcl:
        return False
    gap = row_s(W, oxy) - row_s(W, xy) if arm == 0 else row_s(W, xy) - row_s(W, oxy)
    return gap >= PAR_GAP


def claim_zone(ctx, W, arm, xy, excl=True):
    """Wait until this hand may work near the pegs at xy, then take it (check and take in one step: the other sub-script cannot
    slip in between). excl: nobody else near the pegs meanwhile."""
    while not zone_free(W, arm, xy, excl):
        yield
    W["zone"][arm] = (np.asarray(xy[:2], dtype=np.float64), bool(excl))


def release_zone(W, arm):
    W["zone"][arm] = None


def assign(ctx, W):
    """Kinds by count (most first) to pegs by tip height (tallest first). More kinds than pegs: the most alike are one kind (merged)."""
    if len(W["kinds"]) > len(W["pegs"]):
        groups = V.kinds(W["feats"], n_max=len(W["pegs"]))
        g_of = {k: gi for gi, g in enumerate(groups) for k in g}
        for p in W["pieces"]:
            p["kind"] = g_of[p["id"]]
        W["kinds"] = [len(g) for g in groups]
        W["kind_lab"] = [np.median([W["feats"][k]["lab"] for k in g if W["feats"][k]["lab"] is not None] or [np.zeros(3)], 0) for g in groups]
        ctx.note("kinds merged to the number of pegs", W["kinds"])
    by_h = sorted(range(len(W["pegs"])), key=lambda k: -W["pegs"][k]["tip"])
    kinds = sorted(range(len(W["kinds"])), key=lambda g: -W["kinds"][g])
    W["assign"] = {g: by_h[i] for i, g in enumerate(kinds) if i < len(by_h)}
    ctx.note("assign", {int(g): int(k) for g, k in W["assign"].items()}, "counts", W["kinds"], "tips_mm", [round(1000 * (p["tip"] - TZ)) for p in W["pegs"]])


# ---------------------------------------------------------------------- the two arms


def choose(ctx, W, arm):
    free = [p for p in W["pieces"] if not p["done"] and p["taken"] is None and p["kind"] in W["assign"] and p["tries"] < 3 and arm not in p["noreach"]]
    if not free:
        return None, False
    tcp = S.tcp_xy(ctx, arm)
    other = W["target"][1 - arm]

    def clear(p):
        return other is None or float(np.linalg.norm(p["xy"] - other)) > 0.15

    mine = [p for p in free if (p["xy"][0] < W["split_x"]) == (arm == 0) or (1 - arm) in p["noreach"]]
    theirs = [p for p in free if p not in mine]
    pool = [p for p in mine if clear(p)]
    if not pool and theirs and (len(theirs) >= 2 or not W["busy"][1 - arm]):
        pool = [p for p in theirs if clear(p)]
    if not pool:
        return None, True  # something is left but not for now
    mid = 0.5 * row_s(W, W["seg"][1])

    def cost(p):  # nearest first; a piece for a peg on the other arm's half of the row costs more (the hands would cross)
        s = row_s(W, W["pegs"][W["assign"][p["kind"]]]["xy"])
        cross = (s > mid + 0.01) if arm == 0 else (s < mid - 0.01)
        return float(np.linalg.norm(p["xy"] - tcp)) + (0.08 if cross else 0.0)

    return min(pool, key=cost), True


def worker(ctx, W, arm):
    """One arm: its pieces one after the other (nearest first), then help with the other side's."""
    idle = 0
    while True:
        p, left = choose(ctx, W, arm)
        if p is None:
            if not left or idle > 150:
                break
            idle += 5
            yield from ctx.steps(5)
            continue
        idle = 0
        p["taken"] = arm
        ok = yield from do_piece(ctx, W, arm, p)
        W["target"][arm] = None
        if not ok:
            p["taken"] = None
            p["tries"] += 1
    W["busy"][arm] = False
    yield from M.run_until_out(ctx, arm, JointMove(ctx.shell.q_wide[arm], 1.0, v=0.13, tol=0.03, cap=60, what="done"), lambda xy: in_zone(W, xy),
                               lambda: release_zone(W, arm))


def _fail(ctx, arm, p, why):
    ctx.note("piece fail", p["id"], arm, why)
    return False


def _leave(ctx, W, arm):
    """Out of the pegs' zone towards the observation pose; the lock is let go as soon as the hand is out."""
    yield from M.run_until_out(ctx, arm, JointMove(ctx.shell.q_wide[arm], 1.0, v=0.13, tol=0.05, cap=40, what="leave"), lambda xy: in_zone(W, xy),
                               lambda: release_zone(W, arm), stop=True)


def do_piece(ctx, W, arm, p):
    """Close look, grasp, carry, drop on the peg of its kind. -> True when it was let go over the peg."""
    k_peg = W["assign"][p["kind"]]
    peg = W["pegs"][k_peg]
    W["target"][arm] = p["xy"]
    yield from S.wait_until(ctx, lambda: S.other_far(ctx, arm, p["xy"], 0.16), max_steps=60)
    near = in_zone(W, p["xy"], ZONE_R + 0.03)
    if near:
        yield from claim_zone(ctx, W, arm, p["xy"], True)
    hs = W["h"].get(p["kind"], [])
    h_known = float(np.median(hs)) if len(hs) >= 1 else None
    top = TZ + (h_known if h_known is not None else W["h_piece"])  # [src:measured] (was 1.5 cm before a piece of the kind was measured)
    hp = yield from ctx.call(M.hover_pose, ctx.arms, arm, ctx.q[arm].clone(), p["xy"], top, (math.pi / 2, -math.pi / 2, 0.0, math.pi), pool="cpu")
    if hp is None:
        p["noreach"].add(arm)
        if near:
            release_zone(W, arm)
        return _fail(ctx, arm, p, "no hover pose")
    q_h, ang_h, tcp_h = hp
    yield from ctx.run({arm: safe_joint_move(ctx.arms, arm, ctx.q[arm], q_h, 1.0, via=ctx.shell.q_wide[arm], v=0.13, tol=0.012, cap=60, what="hover")}, "hover")
    yield from ctx.steps(2)
    rgb = ctx.rgb(WR[arm]).copy()
    cam = ctx.wrist_cam(arm)
    r = yield from ctx.call(V.piece_job, cam, rgb, S.wrist_self_mask(ctx, arm), W["piece_p"] + ["toy"], ctx.head, p["mask"], W["head_excl"], p["xy"], h_known,
                            0.16, 0.0005, W["h_piece"])
    if ctx.shell.hook:
        ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": None if r is None else SimpleNamespace(mask=r["mask"], unknown=None), "kind": "piece", "arm": arm})
    if r is None:
        if near:
            yield from _leave(ctx, W, arm)
        return _fail(ctx, arm, p, "not seen close")
    # the thickness the views agree on, when the wrist camera looked from another side than the head (else the agreement says nothing)
    view_h = cam.view_dir[:2] / max(np.linalg.norm(cam.view_dir[:2]), 1e-9)
    if r["h_fit"] is not None and r["iou_fit"] is not None and r["iou_fit"] > 0.75 and abs(view_h[1]) < 0.6:
        W["h"].setdefault(p["kind"], []).append(r["h_fit"])
    centre = np.asarray(r["centre"], dtype=np.float64)
    if ctx.shell.hook:
        ctx.shell.hook("pose", ctx, {"c": centre})
    ctx.note("close look", p["id"], {"centre": np.round(centre, 4).tolist(), "moved_mm": round(1000 * float(np.linalg.norm(centre - p["xy"])), 1),
                                     "area_cm2": round(r["area"] * 1e4, 1), "h": round(r["h"], 4), "h_fit": r["h_fit"], "iou_fit": None if r["iou_fit"] is None else round(r["iou_fit"], 2),
                                     "iou": None if r["iou"] is None else round(r["iou"], 2), "views": r["n_views"], "sam": round(r["sam"], 2), "border": r["border"]})
    pts = r["raster"].points()
    if len(pts) > 4000:
        pts = pts[:: len(pts) // 4000 + 1]
    chords = M.chords(pts, centre, ext_max=W["ext_max"])
    if not chords:
        chords = M.chords(pts, centre, ext_max=None)
    others = np.zeros(calib.IMAGE_SHAPE, bool)
    for o in W["pieces"]:
        if o is not p and not o["done"]:
            others |= o["mask"]
    plan = yield from ctx.call(M.plan_piece, ctx.arms, arm, ctx.q[arm].clone(), centre, chords, r["h"], peg["xy"], peg["tip"], W["row_dir"], W["carry_bottom"],
                               other_mask=others, head=ctx.head, out_sign=-1.0 if arm == 0 else 1.0, bias=W["bias"], pool="cpu")
    if plan is None:
        p["noreach"].add(arm)
        if near:
            yield from _leave(ctx, W, arm)
        return _fail(ctx, arm, p, f"no plan ({len(chords)} chords)")
    ctx.note("plan", p["id"], "peg", k_peg, plan.info)
    # ---- grasp
    oc = open_cmd(plan.half, lo=0.3)
    arms = ctx.arms
    yield from ctx.run({arm: JointMove(plan.q_pre, oc, v=0.10, tol=0.012, cap=45, what="pre")}, "pre")
    yield from ctx.run({arm: M.line(arms, arm, ctx.q[arm], plan.pre, plan.tcp, plan.R, oc, v=0.012, v_end=0.005, end_len=0.02, settle_tol=0.01, cap=40, what="down")}, "down")
    yield from ctx.run({arm: Grip(None, 0.0, min_t=3, cap=14, ramp=0.2, what="close")}, "close")
    yield from ctx.run({arm: Hold(None, 0.0, n=3, what="squeeze")}, "squeeze")
    ref = float(ctx.grip[arm])
    if ref < 0.03:
        yield from _open_up(ctx, arm)
        if near:
            yield from _leave(ctx, W, arm)
        return _fail(ctx, arm, p, f"missed {ref:.3f}")

    def slipped():
        return "slipped" if float(ctx.grip[arm]) < 0.6 * ref and float(ctx.grip[arm]) < 0.03 else None

    why = yield from ctx.run({arm: M.line(arms, arm, ctx.q[arm], plan.tcp, plan.lift, plan.R, 0.0, v=0.013, cap=60, what="lift")}, "lift", until=slipped)
    if why:
        yield from _open_up(ctx, arm)
        p["xy"] = centre
        if near:
            yield from _leave(ctx, W, arm)
        return _fail(ctx, arm, p, why)
    p["xy"] = centre
    # ---- carry and drop
    W["target"][arm] = np.asarray(peg["xy"])
    if near:  # already alone near the pegs since the pick: keep it, now for the drop
        W["zone"][arm] = (np.asarray(peg["xy"][:2], dtype=np.float64), not plan.outward)
    else:
        yield from claim_zone(ctx, W, arm, peg["xy"], not plan.outward)
    if W["zone"][1 - arm] is None:
        yield from S.wait_until(ctx, lambda: S.other_far(ctx, arm, peg["xy"], 0.16), max_steps=30)
    why = yield from ctx.run({arm: M.line(arms, arm, ctx.q[arm], plan.lift, plan.over, plan.R, 0.0, R1=plan.Rp, v=0.015, lim=0.08, eased=True, cap=150, what="carry")}, "carry",
                             until=slipped)
    if why:
        yield from _open_up(ctx, arm)
        yield from _leave(ctx, W, arm)
        return _fail(ctx, arm, p, "dropped while carried")
    yield from ctx.run({arm: M.line(arms, arm, ctx.q[arm], plan.over, plan.drop, plan.Rp, 0.0, v=0.008, v_end=0.003, end_len=0.015, cap=60, what="lower")}, "lower")
    sv = M.Servo(plan.q_drop, 0.0)
    yield from ctx.run({arm: sv}, "servo")
    pf, _ = arms.fk(arm, ctx.q[arm])
    err = 1000 * (pf.numpy().astype(np.float64) - plan.drop)
    ctx.note("at drop", p["id"], {"err_mm": np.round(err, 1).tolist(), "servo_err": round(sv.err, 4), "grip": round(float(ctx.grip[arm]), 3), "why": why})
    yield from ctx.run({arm: Grip(None, open_cmd(plan.half + 0.004, lo=0.3), min_t=3, cap=10, ramp=0.25, what="let_go")}, "let_go")
    yield from ctx.steps(3)
    p0, R0 = arms.fk(arm, ctx.q[arm])
    p0 = p0.numpy().astype(np.float64)
    yield from ctx.run({arm: M.line(arms, arm, ctx.q[arm], p0, p0 + np.array([0.0, 0.0, 0.06]), plan.Rp, float(ctx.tg[arm]), v=0.012, cap=25, what="rise")}, "rise")
    p["done"] = True
    yield from _leave(ctx, W, arm)
    return True


def _open_up(ctx, arm):
    p, R = ctx.arms.fk(arm, ctx.q[arm])
    p = p.numpy().astype(np.float64)
    yield from ctx.run({arm: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="open")}, "open")
    yield from ctx.run({arm: M.line(ctx.arms, arm, ctx.q[arm], p, p + np.array([0.0, 0.0, 0.05]), R, 1.0, v=0.012, cap=15, what="up")}, "up")


# ---------------------------------------------------------------------- end of episode


def _on_peg(head, mask, pegs, r=0.02):
    """Whether a head mask's centre ray passes a peg's axis (within r) between the board and the tip: a piece on that peg."""
    vs, us = np.nonzero(mask)
    d = head.rays(np.array([us.mean() + 0.5]), np.array([vs.mean() + 0.5]))[0]
    o = head.pos
    for p in pegs:
        dh = d[:2]
        t = float((p["xy"] - o[:2]) @ dh / max(dh @ dh, 1e-9))
        q = o + t * d
        if np.linalg.norm(q[:2] - p["xy"]) < r and TZ < q[2] < p["tip"] + 0.01:
            return True
    return False


def check(ctx, W):
    """Done = the head camera sees no piece that is not on a peg. From where the hands are when the head camera sees the pegs and the
    places the pieces were taken from (robot model), else with both hands out of its view. -> (done, the loose pieces)."""
    pts = [np.r_[np.asarray(p["xy"], dtype=np.float64), TZ + W["h_piece"]] for p in W["pieces"]]
    pts += [np.r_[np.asarray(p["xy"], dtype=np.float64), p["tip"]] for p in W["pegs"]]
    ok, share = S.head_sees(ctx, np.array(pts))
    if not ok:
        ctx.note("check: head view blocked", round(share, 2))
        yield from S.observe_pose(ctx)
    rgb, rm = _head(ctx)
    r = yield from ctx.call(_survey_job, ctx.head, rgb, W["piece_p"], W["peg_p"], rm, None, W["h_piece"])
    loose = []
    for (s, m, _), f in zip(r["pieces"], r["feats"]):
        if _on_peg(ctx.head, m, W["pegs"]) or f["lab"] is None:
            continue
        dk = [V.colour_dist(f["lab"], l) for l in W["kind_lab"]]
        g = int(np.argmin(dk))
        if dk[g] > 20:
            continue
        loose.append({"id": 100 + len(loose), "kind": g, "mask": m, "score": s, "xy": np.asarray(f["xy"]), "lab": f["lab"], "area": f["area"], "done": False,
                      "taken": None, "tries": 0, "noreach": set()})
    ctx.note("check look", len(r["pieces"]), "pieces", len(loose), "loose", [(p["kind"], np.round(p["xy"], 3).tolist()) for p in loose])
    return (not loose), (loose, rm, rgb)


def repair(ctx, W, loose):
    """The pieces the check saw loose: both arms take them as in the first round."""
    loose, rm, rgb = loose
    if not loose:
        return False
    W["pieces"], W["head_excl"], W["head_rgb"] = loose, rm, rgb
    W["busy"] = {0: True, 1: True}
    yield from ctx.parallel(worker(ctx, W, 0), worker(ctx, W, 1))
    return True
